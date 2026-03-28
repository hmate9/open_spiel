#!/usr/bin/env bash
set -euo pipefail

# Runs the Dune: Imperium expert-iteration loop until interrupted.
#
# Workflow:
# 1. Configure and build the local repo in Release mode.
# 2. Generate a bootstrap ISMCTS dataset if no prior checkpoint exists.
# 3. Train a student checkpoint from the latest round's dataset.
# 4. Use that checkpoint to guide the next round's Python ISMCTS self-play.
# 5. Repeat forever, or until MAX_NEW_ROUNDS is reached.
#
# Common environment overrides:
#   WORK_ROOT=/tmp/dune_expert_iteration
#   BUILD_DIR=build-opt
#   SELFPLAY_NUM_GAMES=1000
#   SELFPLAY_WORKERS=4
#   GAMES_PER_SHARD=100
#   BOOTSTRAP_MAX_SIMULATIONS=512
#   GUIDED_MAX_SIMULATIONS=64
#   MAX_WORLD_SAMPLES=16
#   BOOTSTRAP_EVALUATOR_TYPE=heuristic
#   GUIDED_CHILD_SELECTION_POLICY=puct
#   BATCH_SIZE=1024
#   EPOCHS=50
#   DEVICE=auto
#   SELFPLAY_DEVICE=auto
#   TRAIN_DEVICE=auto
#   SELFPLAY_PROGRESS_SECONDS=30
#   CENTRAL_PROGRESS_SECONDS=30
#   EVAL_GAMES_PER_ROTATION=0
#   MAX_NEW_ROUNDS=0

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

round_log() {
  local log_path="$1"
  shift
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "${log_path}"
}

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
  log "Configuring Release build in ${BUILD_DIR}"
  BUILD_TYPE=Release cmake -S open_spiel -B "${BUILD_DIR}" -DBUILD_TYPE=Release

  log "Building pyspiel and dune_imperium_test with ${BUILD_JOBS} jobs"
  cmake --build "${BUILD_DIR}" --config Release \
    --target pyspiel dune_imperium_test -j"${BUILD_JOBS}"

  if [[ "${RUN_TEST_BIN}" == "1" ]]; then
    log "Running dune_imperium_test sanity check"
    "./${BUILD_DIR}/games/dune_imperium_test"
  fi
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
          --progress_seconds="${SELFPLAY_PROGRESS_SECONDS}" \
          --progress_path="${worker_progress_path}" \
          --seed="${worker_seed}" \
          "${extra_args[@]}" >> "${worker_log}" 2>&1
    ) &
    worker_pids+=("$!")
    worker_progress_files+=("${worker_progress_path}")
    next_game_offset=$((next_game_offset + worker_games))
  done

  if (( CENTRAL_PROGRESS_SECONDS > 0 )) && ((${#worker_progress_files[@]} > 0)); then
    monitor_selfplay_progress \
      "${round_label}" \
      "${main_log}" \
      "${SELFPLAY_NUM_GAMES}" \
      "${worker_progress_files[@]}" &
    monitor_pid="$!"
  fi

  for pid in "${worker_pids[@]}"; do
    if ! wait "${pid}"; then
      status=1
    fi
  done

  if [[ -n "${monitor_pid}" ]]; then
    kill "${monitor_pid}" 2>/dev/null || true
    wait "${monitor_pid}" 2>/dev/null || true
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
  local tag round_dir data_dir checkpoint_path round_seed
  tag="$(round_tag "${round_num}")"
  round_dir="${WORK_ROOT}/round_${tag}"
  data_dir="${round_dir}/data"
  checkpoint_path="${round_dir}/policy.pt"
  round_seed=$((SEED_BASE + round_num - 1))

  if [[ -e "${round_dir}" ]]; then
    log "Refusing to overwrite existing round directory: ${round_dir}"
    exit 1
  fi
  mkdir -p "${round_dir}"

  if [[ -n "${previous_checkpoint}" ]]; then
    log "Round ${tag}: checkpoint-guided self-play from ${previous_checkpoint}"
    run_selfplay_workers "${round_dir}" "${round_seed}" \
      --evaluator_type=checkpoint \
      --policy_checkpoint="${previous_checkpoint}" \
      --device="${SELFPLAY_DEVICE}" \
      --max_simulations="${GUIDED_MAX_SIMULATIONS}" \
      --guided_child_selection_policy="${GUIDED_CHILD_SELECTION_POLICY}"
  else
    log "Round ${tag}: bootstrap self-play with ${BOOTSTRAP_EVALUATOR_TYPE} ISMCTS"
    run_selfplay_workers "${round_dir}" "${round_seed}" \
      --evaluator_type="${BOOTSTRAP_EVALUATOR_TYPE}" \
      --max_simulations="${BOOTSTRAP_MAX_SIMULATIONS}" \
      --rollout_count="${ROLLOUT_COUNT}"
  fi

  log "Round ${tag}: training checkpoint ${checkpoint_path}"
  PYTHONPATH="${BUILD_DIR}/python:." \
    python3 open_spiel/python/examples/dune_imperium_policy_train.py \
      --dataset_dir="${data_dir}" \
      --output_path="${checkpoint_path}" \
      --batch_size="${BATCH_SIZE}" \
      --epochs="${EPOCHS}" \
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
        --device="${TRAIN_DEVICE}" \
        --guided_child_selection_policy="${GUIDED_CHILD_SELECTION_POLICY}" \
        2>&1 | tee "${round_dir}/eval.log"
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

BUILD_DIR="${BUILD_DIR:-build-opt}"
WORK_ROOT="${WORK_ROOT:-/tmp/dune_expert_iteration}"
DEVICE="${DEVICE:-auto}"
SELFPLAY_WORKERS="${SELFPLAY_WORKERS:-4}"
if [[ -z "${SELFPLAY_DEVICE:-}" ]]; then
  if (( SELFPLAY_WORKERS > 1 )); then
    SELFPLAY_DEVICE="cpu"
  else
    SELFPLAY_DEVICE="${DEVICE}"
  fi
fi
TRAIN_DEVICE="${TRAIN_DEVICE:-${DEVICE}}"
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
GUIDED_CHILD_SELECTION_POLICY="${GUIDED_CHILD_SELECTION_POLICY:-puct}"
ROLLOUT_COUNT="${ROLLOUT_COUNT:-1}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
EPOCHS="${EPOCHS:-50}"
SEED_BASE="${SEED_BASE:-20260328}"
BUILD_JOBS="${BUILD_JOBS:-$(detect_build_jobs)}"
BUILD_JOBS="${BUILD_JOBS:-4}"
RUN_TEST_BIN="${RUN_TEST_BIN:-1}"
SELFPLAY_PROGRESS_SECONDS="${SELFPLAY_PROGRESS_SECONDS:-30}"
CENTRAL_PROGRESS_SECONDS="${CENTRAL_PROGRESS_SECONDS:-${SELFPLAY_PROGRESS_SECONDS}}"
EVAL_GAMES_PER_ROTATION="${EVAL_GAMES_PER_ROTATION:-0}"
EVAL_ISMCTS_SIMULATIONS="${EVAL_ISMCTS_SIMULATIONS:-512}"
EVAL_GUIDED_SIMULATIONS="${EVAL_GUIDED_SIMULATIONS:-${GUIDED_MAX_SIMULATIONS}}"
MAX_NEW_ROUNDS="${MAX_NEW_ROUNDS:-0}"

mkdir -p "${WORK_ROOT}"

configure_release_build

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
