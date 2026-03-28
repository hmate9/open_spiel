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
#   GAMES_PER_SHARD=100
#   BOOTSTRAP_MAX_SIMULATIONS=512
#   GUIDED_MAX_SIMULATIONS=128
#   MAX_WORLD_SAMPLES=16
#   BOOTSTRAP_EVALUATOR_TYPE=heuristic
#   GUIDED_CHILD_SELECTION_POLICY=puct
#   BATCH_SIZE=1024
#   EPOCHS=50
#   DEVICE=auto
#   SELFPLAY_DEVICE=auto
#   TRAIN_DEVICE=auto
#   SELFPLAY_PROGRESS_SECONDS=30
#   EVAL_GAMES_PER_ROTATION=0
#   MAX_NEW_ROUNDS=0

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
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
    PYTHONPATH="${BUILD_DIR}/python:." \
      python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
        --output_dir="${data_dir}" \
        --evaluator_type=checkpoint \
        --policy_checkpoint="${previous_checkpoint}" \
        --device="${SELFPLAY_DEVICE}" \
        --num_games="${SELFPLAY_NUM_GAMES}" \
        --games_per_shard="${GAMES_PER_SHARD}" \
        --max_simulations="${GUIDED_MAX_SIMULATIONS}" \
        --max_world_samples="${MAX_WORLD_SAMPLES}" \
        --guided_child_selection_policy="${GUIDED_CHILD_SELECTION_POLICY}" \
        --progress_seconds="${SELFPLAY_PROGRESS_SECONDS}" \
        --seed="${round_seed}" \
        2>&1 | tee "${round_dir}/selfplay.log"
  else
    log "Round ${tag}: bootstrap self-play with ${BOOTSTRAP_EVALUATOR_TYPE} ISMCTS"
    PYTHONPATH="${BUILD_DIR}/python:." \
      python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
        --output_dir="${data_dir}" \
        --evaluator_type="${BOOTSTRAP_EVALUATOR_TYPE}" \
        --num_games="${SELFPLAY_NUM_GAMES}" \
        --games_per_shard="${GAMES_PER_SHARD}" \
        --max_simulations="${BOOTSTRAP_MAX_SIMULATIONS}" \
        --max_world_samples="${MAX_WORLD_SAMPLES}" \
        --rollout_count="${ROLLOUT_COUNT}" \
        --progress_seconds="${SELFPLAY_PROGRESS_SECONDS}" \
        --seed="${round_seed}" \
        2>&1 | tee "${round_dir}/selfplay.log"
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
SELFPLAY_DEVICE="${SELFPLAY_DEVICE:-${DEVICE}}"
TRAIN_DEVICE="${TRAIN_DEVICE:-${DEVICE}}"
SELFPLAY_NUM_GAMES="${SELFPLAY_NUM_GAMES:-1000}"
GAMES_PER_SHARD="${GAMES_PER_SHARD:-100}"
if [[ -n "${MAX_SIMULATIONS:-}" ]]; then
  BOOTSTRAP_MAX_SIMULATIONS="${BOOTSTRAP_MAX_SIMULATIONS:-${MAX_SIMULATIONS}}"
  GUIDED_MAX_SIMULATIONS="${GUIDED_MAX_SIMULATIONS:-${MAX_SIMULATIONS}}"
else
  BOOTSTRAP_MAX_SIMULATIONS="${BOOTSTRAP_MAX_SIMULATIONS:-512}"
  GUIDED_MAX_SIMULATIONS="${GUIDED_MAX_SIMULATIONS:-128}"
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
