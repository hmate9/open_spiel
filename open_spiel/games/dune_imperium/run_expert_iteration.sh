#!/usr/bin/env bash

if [ -z "${BASH_VERSION:-}" ]; then
  if command -v bash >/dev/null 2>&1; then
    exec bash "$0" "$@"
  fi
  echo "run_expert_iteration.sh requires bash." >&2
  exit 1
fi

set -euo pipefail

# Runs the Dune: Imperium expert-iteration loop until interrupted.
#
# Workflow:
# 1. Configure and build the local repo in Release mode.
# 2. Generate a bootstrap ISMCTS dataset if no prior checkpoint exists.
# 3. Train a student checkpoint from a replay buffer of completed rounds.
# 4. Use that checkpoint to guide the next round's checkpoint-guided self-play.
# 5. Repeat forever, or until MAX_NEW_ROUNDS is reached.
#
# Common environment overrides:
#   WORK_ROOT=/tmp/dune_expert_iteration
#   BUILD_DIR=build-opt
#   BUILD_JOBS=12
#   OPEN_SPIEL_BUILD_WITH_LIBTORCH=ON
#   LIBTORCH_CMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
#   SELFPLAY_NUM_GAMES=1000
#   SELFPLAY_WORKERS=1
#   GAMES_PER_SHARD=100
#   BOOTSTRAP_MAX_SIMULATIONS=512
#   GUIDED_MAX_SIMULATIONS=64
#   GUIDED_BACKEND=cpp
#   GUIDED_SEARCH_MODE=batched
#   GUIDED_BATCH_SIZE=24
#   GUIDED_BATCH_WAIT_US=200
#   GUIDED_THREADS=1
#   GUIDED_CACHE_SHARDS=16
#   GUIDED_CONCURRENT_GAMES=24
#   GUIDED_EVALUATOR_CACHE_SIZE=0
#   MAX_WORLD_SAMPLES=16
#   BOOTSTRAP_EVALUATOR_TYPE=heuristic
#   VALUE_TARGET_STRATEGY=search_root
#   GUIDED_CHILD_SELECTION_POLICY=puct
#   BATCH_SIZE=1024
#   EPOCHS=50
#   MODEL_D_MODEL=256
#   MODEL_LAYERS=6
#   MODEL_HEADS=8
#   MODEL_FF_HIDDEN=1024
#   MODEL_DROPOUT=0.0
#   DEVICE=mps
#   SELFPLAY_DEVICE=mps
#   EVAL_DEVICE=mps
#   EVAL_STUDENT_DEVICE=cpu
#   TRAIN_DEVICE=mps
#   SELFPLAY_PROGRESS_SECONDS=30
#   CENTRAL_PROGRESS_SECONDS=30
#   EVAL_GAMES_PER_ROTATION=0
#   EVAL_CONCURRENT_GAMES=10
#   EVAL_COLLECT_DIAGNOSTICS=0
#   REPLAY_ROUNDS=0
#   MAX_NEW_ROUNDS=0

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

round_log() {
  local log_path="$1"
  shift
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "${log_path}"
}

ACTIVE_BACKGROUND_PIDS=()
SHUTDOWN_SIGNAL=""

register_background_pid() {
  local pid="$1"
  ACTIVE_BACKGROUND_PIDS+=("${pid}")
}

unregister_background_pid() {
  local target="$1"
  local pid
  local -a kept=()

  for pid in "${ACTIVE_BACKGROUND_PIDS[@]}"; do
    if [[ "${pid}" != "${target}" ]]; then
      kept+=("${pid}")
    fi
  done
  ACTIVE_BACKGROUND_PIDS=("${kept[@]}")
}

terminate_active_background_jobs() {
  local signal="$1"
  local pid

  for pid in "${ACTIVE_BACKGROUND_PIDS[@]}"; do
    kill -"${signal}" "${pid}" 2>/dev/null || true
    if command -v pkill >/dev/null 2>&1; then
      pkill -"${signal}" -P "${pid}" 2>/dev/null || true
    fi
  done
}

cleanup_background_jobs() {
  local exit_code="$?"

  trap - EXIT INT TERM HUP
  if ((${#ACTIVE_BACKGROUND_PIDS[@]} > 0)); then
    terminate_active_background_jobs TERM
    sleep 0.2
    terminate_active_background_jobs KILL
  fi
  return "${exit_code}"
}

handle_shutdown_signal() {
  local signal="$1"
  local exit_code="$2"

  if [[ -z "${SHUTDOWN_SIGNAL}" ]]; then
    SHUTDOWN_SIGNAL="${signal}"
    log "Received ${signal}; stopping active child processes"
  fi
  exit "${exit_code}"
}

trap cleanup_background_jobs EXIT
trap 'handle_shutdown_signal INT 130' INT
trap 'handle_shutdown_signal TERM 143' TERM
trap 'handle_shutdown_signal HUP 129' HUP

detect_build_jobs() {
  if command -v getconf >/dev/null 2>&1; then
    getconf _NPROCESSORS_ONLN 2>/dev/null || true
    return
  fi
  if command -v sysctl >/dev/null 2>&1; then
    sysctl -n hw.ncpu 2>/dev/null || true
    return
  fi
}

cmake_bool_enabled() {
  local normalized
  normalized="$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')"
  case "${normalized}" in
    1|ON|TRUE|YES)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

detect_torch_mps_available() {
  python3 - <<'PY'
try:
  import torch
except Exception:
  print("0")
  raise SystemExit(0)
print("1" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "0")
PY
}

default_torch_cmake_prefix_path() {
  python3 - <<'PY'
try:
  import torch
except Exception:
  raise SystemExit(0)
print(getattr(torch.utils, "cmake_prefix_path", ""))
PY
}

round_tag() {
  printf '%04d' "$1"
}

find_last_completed_round() {
  local last=0
  local dir base suffix numeric
  shopt -s nullglob
  for dir in "${WORK_ROOT}"/round_*; do
    [[ -d "${dir}" ]] || continue
    base="$(basename "${dir}")"
    suffix="${base#round_}"
    [[ "${suffix}" =~ ^[0-9]{4}$ ]] || continue
    if [[ -f "${dir}/policy.pt" ]]; then
      numeric=$((10#${suffix}))
      if (( numeric > last )); then
        last="${numeric}"
      fi
    fi
  done
  printf '%d\n' "${last}"
}

collect_training_dataset_dirs() {
  local target_round="$1"
  local first_round=1
  local round_num round_dir data_dir

  if (( REPLAY_ROUNDS > 0 && target_round >= REPLAY_ROUNDS )); then
    first_round=$((target_round - REPLAY_ROUNDS + 1))
  fi

  for ((round_num = first_round; round_num <= target_round; ++round_num)); do
    round_dir="${WORK_ROOT}/round_$(round_tag "${round_num}")"
    data_dir="${round_dir}/data"
    if (( round_num < target_round )); then
      if [[ ! -f "${round_dir}/policy.pt" || ! -d "${data_dir}" ]]; then
        continue
      fi
    elif [[ ! -d "${data_dir}" ]]; then
      log "Round $(round_tag "${round_num}"): missing training data directory ${data_dir}"
      return 1
    fi
    printf '%s\n' "${data_dir}"
  done
}

round_dataset_is_complete() {
  local round_dir="$1"
  local expected_games="$2"
  python3 - "${round_dir}" "${expected_games}" <<'PY'
from pathlib import Path
import sys

import numpy as np


round_dir = Path(sys.argv[1])
expected_games = int(sys.argv[2])
data_dir = round_dir / "data"

if expected_games < 0 or not data_dir.is_dir():
  sys.exit(1)

shard_paths = sorted(path for path in data_dir.rglob("shard_*.npz") if path.is_file())
if not shard_paths:
  sys.exit(1)

# A round is trainable only when every expected game id is covered by exactly
# one shard directory. That lets us recover from interrupted training without
# silently accepting partial or duplicated self-play output.
expected_ids = set(range(expected_games))
seen_ids = set()
duplicate_ids = set()
for shard_path in shard_paths:
  with np.load(shard_path) as shard:
    shard_game_ids = {
        int(game_id) for game_id in np.asarray(shard["game_id"]).reshape(-1).tolist()
    }
    duplicate_ids.update(seen_ids & shard_game_ids)
    seen_ids.update(shard_game_ids)

if seen_ids != expected_ids or duplicate_ids:
  missing_count = len(expected_ids - seen_ids)
  extra_count = len(seen_ids - expected_ids)
  duplicate_count = len(duplicate_ids)
  print(
      f"incomplete_dataset missing_game_ids={missing_count} "
      f"unexpected_game_ids={extra_count} "
      f"duplicated_game_ids={duplicate_count}",
      file=sys.stderr,
  )
  sys.exit(1)
PY
}

archive_partial_round_dir() {
  local round_dir="$1"
  local archive_dir timestamp

  timestamp="$(date '+%s')"
  archive_dir="${round_dir}.partial.${timestamp}"
  while [[ -e "${archive_dir}" ]]; do
    timestamp="$((timestamp + 1))"
    archive_dir="${round_dir}.partial.${timestamp}"
  done

  log "Archiving incomplete round directory to ${archive_dir}"
  mv "${round_dir}" "${archive_dir}"
}

summarize_selfplay_progress() {
  local requested_games="$1"
  shift
  python3 - "${requested_games}" "$@" <<'PY'
import json
import pathlib
import signal
import sys

signal.signal(signal.SIGPIPE, signal.SIG_DFL)

requested_games = int(sys.argv[1])
progress_files = sys.argv[2:]
completed = 0
assigned = 0
active = len(progress_files)

for file_name in progress_files:
  path = pathlib.Path(file_name)
  if not path.exists():
    continue
  data = json.loads(path.read_text())
  completed += int(data.get("completed_games", 0))
  assigned += int(data.get("assigned_games", 0))
  if data.get("finished", False):
    active -= 1

target = assigned if assigned > 0 else requested_games
print(f"{completed} {target} {active}")
PY
}

monitor_selfplay_progress() {
  local round_label="$1"
  local log_path="$2"
  local requested_games="$3"
  shift 3
  local -a progress_files=("$@")
  local completed target active

  while true; do
    read -r completed target active <<< "$(
      summarize_selfplay_progress "${requested_games}" "${progress_files[@]}"
    )"
    round_log \
      "${log_path}" \
      "${round_label} self-play progress: completed_games=${completed}/${target} active_workers=${active}"
    sleep "${CENTRAL_PROGRESS_SECONDS}"
  done
}

configure_release_build() {
  local -a cmake_args=(-DBUILD_TYPE=Release)
  local cache_path cached_source expected_source stale_build_dir

  if cmake_bool_enabled "${OPEN_SPIEL_BUILD_WITH_LIBTORCH}"; then
    if [[ -z "${LIBTORCH_CMAKE_PREFIX_PATH}" ]]; then
      LIBTORCH_CMAKE_PREFIX_PATH="$(default_torch_cmake_prefix_path)"
    fi
    cmake_args+=(-DOPEN_SPIEL_BUILD_WITH_LIBTORCH=ON)
    if [[ -n "${LIBTORCH_CMAKE_PREFIX_PATH}" ]]; then
      cmake_args+=(-DCMAKE_PREFIX_PATH="${LIBTORCH_CMAKE_PREFIX_PATH}")
      log "Using libtorch CMake prefix ${LIBTORCH_CMAKE_PREFIX_PATH}"
    fi
  else
    cmake_args+=(-DOPEN_SPIEL_BUILD_WITH_LIBTORCH=OFF)
  fi

  cache_path="${BUILD_DIR}/CMakeCache.txt"
  expected_source="${REPO_ROOT}/open_spiel"
  if [[ -f "${cache_path}" ]]; then
    cached_source="$(
      sed -n 's#^CMAKE_HOME_DIRECTORY:INTERNAL=##p' "${cache_path}" | head -n 1
    )"
    if [[ -n "${cached_source}" && "${cached_source}" != "${expected_source}" ]]; then
      stale_build_dir="${BUILD_DIR}.stale.$(date +%s)"
      log \
        "Archiving stale build directory ${BUILD_DIR} " \
        "(cached source ${cached_source}) to ${stale_build_dir}"
      mv "${BUILD_DIR}" "${stale_build_dir}"
    fi
  fi

  log "Configuring Release build in ${BUILD_DIR}"
  BUILD_TYPE=Release cmake -S open_spiel -B "${BUILD_DIR}" "${cmake_args[@]}"

  log "Building pyspiel and dune_imperium_test with ${BUILD_JOBS} jobs"
  cmake --build "${BUILD_DIR}" --config Release \
    --target pyspiel dune_imperium_test -j"${BUILD_JOBS}"

  if [[ "${RUN_TEST_BIN}" == "1" ]]; then
    log "Running dune_imperium_test sanity check"
    "./${BUILD_DIR}/games/dune_imperium_test"
  fi
}

verify_native_guided_backend() {
  if [[ "${GUIDED_BACKEND}" != "cpp" ]]; then
    return 0
  fi

  log "Verifying native guided backend support in ${BUILD_DIR}"
  PYTHONPATH="${BUILD_DIR}/python:." \
    python3 - <<'PY'
import pyspiel

if not hasattr(pyspiel, "dune_imperium_torchscript_enabled"):
  raise SystemExit("pyspiel lacks dune_imperium_torchscript_enabled().")
if not pyspiel.dune_imperium_torchscript_enabled():
  raise SystemExit(
      "guided_backend=cpp requires a pyspiel build with libtorch support."
  )
print("native_guided_backend=cpp")
PY
}

run_selfplay_workers() {
  local round_dir="$1"
  local round_seed="$2"
  shift 2
  local -a extra_args=("$@")
  local base_games extra_games next_game_offset
  local worker_index worker_games worker_seed worker_tag
  local worker_output_dir worker_log worker_progress_path
  local -a worker_pids=()
  local -a worker_progress_files=()
  local worker_count="${SELFPLAY_WORKERS}"
  local monitor_pid=""
  local status=0
  local main_log="${round_dir}/selfplay.log"
  local round_label

  round_label="$(basename "${round_dir}")"

  if (( worker_count < 1 )); then
    log "SELFPLAY_WORKERS must be at least 1, got ${worker_count}"
    return 1
  fi

  if (( worker_count == 1 )); then
    worker_games="${SELFPLAY_NUM_GAMES}"
    if (( worker_games == 0 )); then
      return 0
    fi

    worker_tag="00"
    worker_seed="${round_seed}"
    worker_output_dir="${round_dir}/data/worker_${worker_tag}"
    worker_log="${round_dir}/selfplay_worker_${worker_tag}.log"
    worker_progress_path="${round_dir}/selfplay_worker_${worker_tag}.progress.json"

    round_log \
      "${main_log}" \
      "Launching self-play worker ${worker_tag}: games=${worker_games} seed=${worker_seed} device=${SELFPLAY_DEVICE}"

    set -o pipefail
    PYTHONPATH="${BUILD_DIR}/python:." \
      python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
        --output_dir="${worker_output_dir}" \
        --num_games="${worker_games}" \
        --game_id_offset=0 \
        --games_per_shard="${GAMES_PER_SHARD}" \
        --max_world_samples="${MAX_WORLD_SAMPLES}" \
        --value_target_strategy="${VALUE_TARGET_STRATEGY}" \
        --progress_seconds="${SELFPLAY_PROGRESS_SECONDS}" \
        --progress_path="${worker_progress_path}" \
        --guided_threads="${GUIDED_THREADS}" \
        --seed="${worker_seed}" \
        "${extra_args[@]}" 2>&1 | tee -a "${worker_log}" "${main_log}"
    return 0
  fi

  base_games=$((SELFPLAY_NUM_GAMES / worker_count))
  extra_games=$((SELFPLAY_NUM_GAMES % worker_count))
  next_game_offset=0
  : > "${main_log}"

  for ((worker_index = 0; worker_index < worker_count; ++worker_index)); do
    worker_games="${base_games}"
    if (( worker_index < extra_games )); then
      worker_games=$((worker_games + 1))
    fi
    if (( worker_games == 0 )); then
      continue
    fi

    worker_tag="$(printf '%02d' "${worker_index}")"
    worker_seed=$((round_seed + worker_index * 100003))
    worker_output_dir="${round_dir}/data/worker_${worker_tag}"
    worker_log="${round_dir}/selfplay_worker_${worker_tag}.log"
    worker_progress_path="${round_dir}/selfplay_worker_${worker_tag}.progress.json"

    round_log \
      "${main_log}" \
      "Launching self-play worker ${worker_tag}: games=${worker_games} seed=${worker_seed} device=${SELFPLAY_DEVICE}"

    (
      set -o pipefail
      PYTHONPATH="${BUILD_DIR}/python:." \
        python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
          --output_dir="${worker_output_dir}" \
          --num_games="${worker_games}" \
          --game_id_offset="${next_game_offset}" \
          --games_per_shard="${GAMES_PER_SHARD}" \
          --max_world_samples="${MAX_WORLD_SAMPLES}" \
          --value_target_strategy="${VALUE_TARGET_STRATEGY}" \
          --progress_seconds="${SELFPLAY_PROGRESS_SECONDS}" \
          --progress_path="${worker_progress_path}" \
          --guided_threads="${GUIDED_THREADS}" \
          --seed="${worker_seed}" \
          "${extra_args[@]}" >> "${worker_log}" 2>&1
    ) &
    worker_pids+=("$!")
    worker_progress_files+=("${worker_progress_path}")
    register_background_pid "$!"
    next_game_offset=$((next_game_offset + worker_games))
  done

  if (( CENTRAL_PROGRESS_SECONDS > 0 )) && ((${#worker_progress_files[@]} > 0)); then
    monitor_selfplay_progress \
      "${round_label}" \
      "${main_log}" \
      "${SELFPLAY_NUM_GAMES}" \
      "${worker_progress_files[@]}" &
    monitor_pid="$!"
    register_background_pid "${monitor_pid}"
  fi

  for pid in "${worker_pids[@]}"; do
    if ! wait "${pid}"; then
      status=1
    fi
    unregister_background_pid "${pid}"
  done

  if [[ -n "${monitor_pid}" ]]; then
    kill "${monitor_pid}" 2>/dev/null || true
    wait "${monitor_pid}" 2>/dev/null || true
    unregister_background_pid "${monitor_pid}"
    read -r completed target active <<< "$(
      summarize_selfplay_progress "${SELFPLAY_NUM_GAMES}" "${worker_progress_files[@]}"
    )"
    round_log \
      "${main_log}" \
      "${round_label} self-play progress: completed_games=${completed}/${target} active_workers=${active}"
  fi

  if (( status != 0 )); then
    log "One or more self-play workers failed"
    return 1
  fi
}

run_round() {
  local round_num="$1"
  local previous_checkpoint="${2:-}"
  local tag round_dir data_dir checkpoint_path torchscript_path round_seed guided_concurrent_games
  local need_selfplay=1
  local replay_dirs_output replay_dir
  local -a train_dataset_dirs=()
  local -a train_dataset_args=()
  tag="$(round_tag "${round_num}")"
  round_dir="${WORK_ROOT}/round_${tag}"
  data_dir="${round_dir}/data"
  checkpoint_path="${round_dir}/policy.pt"
  torchscript_path="${round_dir}/policy.ts.pt"
  round_seed=$((SEED_BASE + round_num - 1))

  if [[ -e "${round_dir}" ]]; then
    if [[ ! -d "${round_dir}" ]]; then
      log "Refusing to reuse non-directory round path: ${round_dir}"
      exit 1
    fi
    if [[ -f "${checkpoint_path}" ]]; then
      log "Round ${tag}: checkpoint already exists at ${checkpoint_path}; skipping"
      return 0
    fi
    if round_dataset_is_complete "${round_dir}" "${SELFPLAY_NUM_GAMES}"; then
      log "Round ${tag}: found a complete self-play dataset; skipping directly to training"
      need_selfplay=0
    else
      archive_partial_round_dir "${round_dir}"
    fi
  fi
  if (( need_selfplay != 0 )); then
    mkdir -p "${round_dir}"
  fi

  if (( need_selfplay != 0 )); then
    if [[ -n "${previous_checkpoint}" ]]; then
      guided_concurrent_games=1
      if (( SELFPLAY_WORKERS == 1 )); then
        guided_concurrent_games="${GUIDED_CONCURRENT_GAMES}"
      fi
      log "Round ${tag}: checkpoint-guided self-play from ${previous_checkpoint}"
      log "Round ${tag}: guided config backend=${GUIDED_BACKEND} search_mode=${GUIDED_SEARCH_MODE} batch_size=${GUIDED_BATCH_SIZE} batch_wait_us=${GUIDED_BATCH_WAIT_US} threads=${GUIDED_THREADS} concurrent_games=${guided_concurrent_games} cache_size=${GUIDED_EVALUATOR_CACHE_SIZE} cache_shards=${GUIDED_CACHE_SHARDS}"
      run_selfplay_workers "${round_dir}" "${round_seed}" \
        --evaluator_type=checkpoint \
        --policy_checkpoint="${previous_checkpoint}" \
        --guided_backend="${GUIDED_BACKEND}" \
        --guided_search_mode="${GUIDED_SEARCH_MODE}" \
        --device="${SELFPLAY_DEVICE}" \
        --max_simulations="${GUIDED_MAX_SIMULATIONS}" \
        --evaluator_cache_size="${GUIDED_EVALUATOR_CACHE_SIZE}" \
        --guided_batch_size="${GUIDED_BATCH_SIZE}" \
        --guided_batch_wait_us="${GUIDED_BATCH_WAIT_US}" \
        --guided_cache_shards="${GUIDED_CACHE_SHARDS}" \
        --concurrent_games="${guided_concurrent_games}" \
        --guided_child_selection_policy="${GUIDED_CHILD_SELECTION_POLICY}"
    else
      log "Round ${tag}: bootstrap self-play with ${BOOTSTRAP_EVALUATOR_TYPE} ISMCTS"
      run_selfplay_workers "${round_dir}" "${round_seed}" \
        --evaluator_type="${BOOTSTRAP_EVALUATOR_TYPE}" \
        --max_simulations="${BOOTSTRAP_MAX_SIMULATIONS}" \
        --rollout_count="${ROLLOUT_COUNT}"
    fi
  fi

  replay_dirs_output="$(collect_training_dataset_dirs "${round_num}")"
  while IFS= read -r replay_dir; do
    [[ -n "${replay_dir}" ]] || continue
    train_dataset_dirs+=("${replay_dir}")
    train_dataset_args+=("--dataset_dirs=${replay_dir}")
  done <<< "${replay_dirs_output}"
  if ((${#train_dataset_dirs[@]} == 0)); then
    log "Round ${tag}: no training datasets found for replay"
    exit 1
  fi

  log "Round ${tag}: training checkpoint ${checkpoint_path} from ${#train_dataset_dirs[@]} round dataset(s)"
  PYTHONPATH="${BUILD_DIR}/python:." \
    python3 open_spiel/python/examples/dune_imperium_policy_train.py \
      "${train_dataset_args[@]}" \
      --output_path="${checkpoint_path}" \
      --torchscript_output_path="${torchscript_path}" \
      --batch_size="${BATCH_SIZE}" \
      --epochs="${EPOCHS}" \
      --model_d_model="${MODEL_D_MODEL}" \
      --model_layers="${MODEL_LAYERS}" \
      --model_heads="${MODEL_HEADS}" \
      --model_ff_hidden="${MODEL_FF_HIDDEN}" \
      --model_dropout="${MODEL_DROPOUT}" \
      --device="${TRAIN_DEVICE}" \
      --seed="${round_seed}" \
      2>&1 | tee "${round_dir}/train.log"

  ln -sfn "${checkpoint_path}" "${WORK_ROOT}/latest_policy.pt"
  printf '%d\n' "${round_num}" > "${WORK_ROOT}/latest_round.txt"

  if (( EVAL_GAMES_PER_ROTATION > 0 )); then
    local lineup
    lineup="guided:${checkpoint_path}:${EVAL_GUIDED_SIMULATIONS},ismcts:${EVAL_ISMCTS_SIMULATIONS},student:${checkpoint_path}"
    log "Round ${tag}: evaluating ${lineup}"
    PYTHONPATH="${BUILD_DIR}/python:." \
      python3 open_spiel/python/examples/dune_imperium_eval.py \
        --lineup="${lineup}" \
        --games_per_rotation="${EVAL_GAMES_PER_ROTATION}" \
        --device="${EVAL_DEVICE}" \
        --guided_device="${EVAL_DEVICE}" \
        --student_device="${EVAL_STUDENT_DEVICE}" \
        --guided_backend="${GUIDED_BACKEND}" \
        --guided_batch_size="${GUIDED_BATCH_SIZE}" \
        --guided_threads="${GUIDED_THREADS}" \
        --guided_cache_shards="${GUIDED_CACHE_SHARDS}" \
        --guided_child_selection_policy="${GUIDED_CHILD_SELECTION_POLICY}" \
        --concurrent_games="${EVAL_CONCURRENT_GAMES}" \
        --collect_diagnostics="$(cmake_bool_enabled "${EVAL_COLLECT_DIAGNOSTICS}" && printf true || printf false)" \
        2>&1 | tee "${round_dir}/eval.log"
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

BUILD_DIR="${BUILD_DIR:-build-opt}"
WORK_ROOT="${WORK_ROOT:-/tmp/dune_expert_iteration}"
OPEN_SPIEL_BUILD_WITH_LIBTORCH="${OPEN_SPIEL_BUILD_WITH_LIBTORCH:-ON}"
LIBTORCH_CMAKE_PREFIX_PATH="${LIBTORCH_CMAKE_PREFIX_PATH:-}"
if [[ -n "${DEVICE:-}" ]]; then
  DEVICE="${DEVICE}"
elif [[ "$(detect_torch_mps_available)" == "1" ]]; then
  DEVICE="mps"
else
  DEVICE="auto"
fi
SELFPLAY_WORKERS="${SELFPLAY_WORKERS:-1}"
if [[ -z "${SELFPLAY_DEVICE:-}" ]]; then
  if (( SELFPLAY_WORKERS > 1 )); then
    SELFPLAY_DEVICE="cpu"
  else
    SELFPLAY_DEVICE="${DEVICE}"
  fi
fi
TRAIN_DEVICE="${TRAIN_DEVICE:-${DEVICE}}"
EVAL_DEVICE="${EVAL_DEVICE:-${DEVICE}}"
EVAL_STUDENT_DEVICE="${EVAL_STUDENT_DEVICE:-cpu}"
SELFPLAY_NUM_GAMES="${SELFPLAY_NUM_GAMES:-1000}"
GAMES_PER_SHARD="${GAMES_PER_SHARD:-100}"
if [[ -n "${MAX_SIMULATIONS:-}" ]]; then
  BOOTSTRAP_MAX_SIMULATIONS="${BOOTSTRAP_MAX_SIMULATIONS:-${MAX_SIMULATIONS}}"
  GUIDED_MAX_SIMULATIONS="${GUIDED_MAX_SIMULATIONS:-${MAX_SIMULATIONS}}"
else
  BOOTSTRAP_MAX_SIMULATIONS="${BOOTSTRAP_MAX_SIMULATIONS:-512}"
  GUIDED_MAX_SIMULATIONS="${GUIDED_MAX_SIMULATIONS:-64}"
fi
MAX_WORLD_SAMPLES="${MAX_WORLD_SAMPLES:-16}"
BOOTSTRAP_EVALUATOR_TYPE="${BOOTSTRAP_EVALUATOR_TYPE:-heuristic}"
VALUE_TARGET_STRATEGY="${VALUE_TARGET_STRATEGY:-search_root}"
GUIDED_BACKEND="${GUIDED_BACKEND:-cpp}"
GUIDED_SEARCH_MODE="${GUIDED_SEARCH_MODE:-batched}"
GUIDED_CHILD_SELECTION_POLICY="${GUIDED_CHILD_SELECTION_POLICY:-puct}"
if [[ -n "${GUIDED_THREADS:-}" ]]; then
  GUIDED_THREADS="${GUIDED_THREADS}"
elif [[ "${GUIDED_SEARCH_MODE}" == "batched" && "${SELFPLAY_DEVICE}" == "cuda" ]]; then
  GUIDED_THREADS="0"
else
  GUIDED_THREADS="1"
fi
if [[ -n "${GUIDED_BATCH_SIZE:-}" ]]; then
  GUIDED_BATCH_SIZE="${GUIDED_BATCH_SIZE}"
elif [[ "${SELFPLAY_DEVICE}" == "mps" && "${SELFPLAY_WORKERS}" == "1" ]]; then
  GUIDED_BATCH_SIZE="24"
else
  GUIDED_BATCH_SIZE="8"
fi
if [[ -n "${GUIDED_BATCH_WAIT_US:-}" ]]; then
  GUIDED_BATCH_WAIT_US="${GUIDED_BATCH_WAIT_US}"
elif [[ "${SELFPLAY_DEVICE}" == "mps" ]]; then
  GUIDED_BATCH_WAIT_US="200"
else
  GUIDED_BATCH_WAIT_US="100"
fi
GUIDED_CACHE_SHARDS="${GUIDED_CACHE_SHARDS:-16}"
if [[ -n "${GUIDED_EVALUATOR_CACHE_SIZE:-}" ]]; then
  GUIDED_EVALUATOR_CACHE_SIZE="${GUIDED_EVALUATOR_CACHE_SIZE}"
elif [[ "${GUIDED_SEARCH_MODE}" == "batched" && ( "${SELFPLAY_DEVICE}" == "mps" || "${SELFPLAY_DEVICE}" == "cuda" ) ]]; then
  GUIDED_EVALUATOR_CACHE_SIZE="0"
else
  GUIDED_EVALUATOR_CACHE_SIZE="4096"
fi
if [[ -n "${GUIDED_CONCURRENT_GAMES:-}" ]]; then
  GUIDED_CONCURRENT_GAMES="${GUIDED_CONCURRENT_GAMES}"
elif [[ "${SELFPLAY_DEVICE}" == "mps" && "${SELFPLAY_WORKERS}" == "1" ]]; then
  GUIDED_CONCURRENT_GAMES="24"
else
  GUIDED_CONCURRENT_GAMES="12"
fi
ROLLOUT_COUNT="${ROLLOUT_COUNT:-1}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
EPOCHS="${EPOCHS:-50}"
MODEL_D_MODEL="${MODEL_D_MODEL:-256}"
MODEL_LAYERS="${MODEL_LAYERS:-6}"
MODEL_HEADS="${MODEL_HEADS:-8}"
MODEL_FF_HIDDEN="${MODEL_FF_HIDDEN:-1024}"
MODEL_DROPOUT="${MODEL_DROPOUT:-0.0}"
SEED_BASE="${SEED_BASE:-20260328}"
if [[ -n "${BUILD_JOBS:-}" ]]; then
  BUILD_JOBS="${BUILD_JOBS}"
else
  BUILD_JOBS="$(detect_build_jobs)"
  BUILD_JOBS="${BUILD_JOBS:-1}"
fi
RUN_TEST_BIN="${RUN_TEST_BIN:-1}"
SELFPLAY_PROGRESS_SECONDS="${SELFPLAY_PROGRESS_SECONDS:-30}"
CENTRAL_PROGRESS_SECONDS="${CENTRAL_PROGRESS_SECONDS:-${SELFPLAY_PROGRESS_SECONDS}}"
EVAL_GAMES_PER_ROTATION="${EVAL_GAMES_PER_ROTATION:-0}"
EVAL_CONCURRENT_GAMES="${EVAL_CONCURRENT_GAMES:-10}"
EVAL_COLLECT_DIAGNOSTICS="${EVAL_COLLECT_DIAGNOSTICS:-0}"
EVAL_ISMCTS_SIMULATIONS="${EVAL_ISMCTS_SIMULATIONS:-512}"
EVAL_GUIDED_SIMULATIONS="${EVAL_GUIDED_SIMULATIONS:-${GUIDED_MAX_SIMULATIONS}}"
REPLAY_ROUNDS="${REPLAY_ROUNDS:-0}"
MAX_NEW_ROUNDS="${MAX_NEW_ROUNDS:-0}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
OMP_THREAD_LIMIT="${OMP_THREAD_LIMIT:-1}"
MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

export OMP_NUM_THREADS
export OMP_THREAD_LIMIT
export MKL_NUM_THREADS
export OPENBLAS_NUM_THREADS
export VECLIB_MAXIMUM_THREADS
export NUMEXPR_NUM_THREADS
export OPEN_SPIEL_BUILD_WITH_LIBTORCH

mkdir -p "${WORK_ROOT}"

configure_release_build
verify_native_guided_backend

last_completed_round="$(find_last_completed_round)"
next_round=$((last_completed_round + 1))
new_rounds=0
previous_checkpoint=""

if (( last_completed_round > 0 )); then
  previous_checkpoint="${WORK_ROOT}/round_$(round_tag "${last_completed_round}")/policy.pt"
  log "Resuming from completed round $(round_tag "${last_completed_round}")"
else
  log "No completed rounds found under ${WORK_ROOT}; starting bootstrap round"
fi

while true; do
  if (( MAX_NEW_ROUNDS > 0 && new_rounds >= MAX_NEW_ROUNDS )); then
    log "Reached MAX_NEW_ROUNDS=${MAX_NEW_ROUNDS}; exiting"
    exit 0
  fi

  run_round "${next_round}" "${previous_checkpoint}"
  previous_checkpoint="${WORK_ROOT}/round_$(round_tag "${next_round}")/policy.pt"
  next_round=$((next_round + 1))
  new_rounds=$((new_rounds + 1))
done
