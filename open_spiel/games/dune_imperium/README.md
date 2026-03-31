# Dune: Imperium

This directory contains the base-set Dune: Imperium implementation for
OpenSpiel plus the generator and immutable content tables it depends on.

What is included:

- A registered `dune_imperium` OpenSpiel game for the base game with 3-4
  players.
- Load-time leader selection through `leader_p0` ... `leader_p3`.
- `final_vp` terminal returns by default, with optional `win_loss` and
  `win_fast_vp` returns.
- A compact sampled-stochastic state machine covering setup, round start,
  agent turns, reveal turns, buying cards, conflict resolution, recall, and
  endgame scoring.
- Exact conflict tie-resolution for base-game 3-player and 4-player rewards,
  including third-place tie rewards and post-conflict `when you win a
  Conflict` intrigue timing.
- Corrected base-game leader/location rules for Duke Leto Atreides, Helena
  Richese, Count Ilban Richese, Countess Ariana Thorvald, Baron Vladimir
  Harkonnen, and the Mentat / High Council / Swordmaster spaces.
- Much broader base-game intrigue coverage, including exact costs for
  `Bypass Protocol`, `CHOAM Shares`, `Calculated Hire`, `Double Cross`,
  `Reinforcements`, `The Sleeper Must Awaken`, `Water Of Life`,
  `Allied Armada`, and `Private Army`, plus endgame scoring for
  `Corner the Market`, `Plans Within Plans`, and `Tiebreaker`.
- Corrected printed semantics for several high-impact Imperium / reserve
  cards including `Seek Allies`, `Foldspace`, `Imperial Spy`, `Carryall`,
  `Power Play`, `Firm Grip`, `Guild Ambassador`, `Fremen Camp`,
  `Smuggler's Thopter`, `Worm Riders`, `Opulence`, `Gurney Halleck`,
  `Reverend Mother Mohiam`, `Sietch Reverend Mother`, and
  `Bene Gesserit Sister`.
- Explicit pending decisions for all remaining modal and prompted base-game
  player choices, including `Kwisatz Haderach`, `Test of Humanity`,
  `Reverend Mother Mohiam`, Helena Richese row manipulation,
  `Bypass Protocol`, `Guild Ambassador`, `Firm Grip`, `Other Memory`,
  `Shifting Allegiances`, `Demand Respect`, and `Battle for Arrakeen`.
- Exact base-game 3-player and 4-player simulator coverage for the physical
  game loop, including setup, hidden information, combat intrigue timing,
  reveal-time modal effects, conflict rewards, endgame intrigue scoring, and
  official tiebreakers.
- Reproducible serialization and observation support for large-scale self-play.
- `ResampleFromInfostate` support for ISMCTS on the 3-player fixed-leader
  training setup.
- A generator that downloads the base-game card inventory from
  `https://dunecardshub.com`.
- OCR extraction for image-only base-game cards whose API payloads do not
  expose printed rules text directly.
- A generated C++ manifest with immutable base-game card records, flattened
  attribute data, and physical copy counts.
- A setup/content helper that materializes the 67-card Imperium deck, the
  40-card Intrigue deck, the Conflict tiers, the reserve stacks, the
  per-player starting deck template, and the recommended beginner leaders.
- Validation tests for the manifest, setup helper, and the playable game
  module.

Out of scope:

- House Hagal automation data or gameplay.
- Full solo / 2-player rules.

Within the supported scope of the 3-4 player base game, the simulator is
implemented as a rules-complete OpenSpiel module.

## Quick start

From the repo root:

```bash
cmake -S open_spiel -B build -DBUILD_TYPE=Release
cmake --build build --config Release --target dune_imperium_test -j4
./build/games/dune_imperium_test
```

Example parameterized load string:

```text
dune_imperium(players=4,return_mode=final_vp,leader_p0=paul-atreides,leader_p1=glossu-the-beast-rabban,leader_p2=earl-memnon-thorvald,leader_p3=count-ilban-richese)
```

Leader parameters accept three formats:

- Short slugs such as `paul-atreides`
- Full Dune Cards Hub slugs such as `dune-imperium-paul-atreides`
- Printed names such as `Paul Atreides`

## ISMCTS pipeline

The checked-in Python examples target the fixed 3-player beginner trio:

- `Paul Atreides`
- `Glossu "The Beast" Rabban`
- `Earl Memnon Thorvald`

The expert self-play and evaluation scripts default to this exact game string:

```text
dune_imperium(players=3,return_mode=win_fast_vp,leader_p0=paul-atreides,leader_p1=glossu-the-beast-rabban,leader_p2=earl-memnon-thorvald)
```

From the repo root:

```bash
cmake -S open_spiel -B build-opt -DBUILD_TYPE=Release
cmake --build build-opt --target pyspiel dune_imperium_test -j4
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
  --output_dir=/tmp/dune_imperium_ismcts \
  --num_games=1000 \
  --games_per_shard=100 \
  --max_simulations=512 \
  --max_world_samples=16
```

This default command uses the fast C++ ISMCTS bot with the Dune-specific
heuristic leaf evaluator. It is the intended bootstrap teacher for expert-data
generation because it is much faster than random-rollout leaves while keeping
the dataset format unchanged. By default, self-play now writes
`dataset_version=3` structured-feature shards whose `target_value` is the
root-player value estimate returned by the same ISMCTS search call that
produced the policy target. These shards are not backward compatible with the
older flat-observation student checkpoints; fresh retraining is required after
the structured-model upgrade. The expert scripts now default to
`--return_mode=win_fast_vp`, which implements the lexicographic objective
`win > faster finish > final VP`.
Override that with `--value_target_strategy=terminal_return` if you want
realized terminal-return supervision for the selected return mode, or pass
`--return_mode=final_vp` to recover legacy final-VP behavior.

Use `--evaluator_type=rollout` to compare against the old random-rollout
teacher, or `--evaluator_type=checkpoint --policy_checkpoint=/path/to.pt` to
run checkpoint-guided ISMCTS. When `pyspiel` is built with libtorch support,
the checkpoint-guided path now defaults to the native C++ backend and exports
`/path/to.ts.pt` automatically as a TorchScript sidecar when needed.

To enable the native guided backend, build `pyspiel` with libtorch:

```bash
OPEN_SPIEL_BUILD_WITH_LIBTORCH=ON cmake -S open_spiel -B build-opt \
  -DBUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build-opt --target pyspiel dune_imperium_test -j4
```

The Dune guided backend does not require a vendored `open_spiel/libtorch`
directory anymore. The recommended path is to point CMake at the locally
installed PyTorch package, as above.

Measure raw search throughput without writing shards:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_benchmark.py \
  --num_games=100 \
  --max_simulations=512 \
  --max_world_samples=16 \
  --evaluator_type=heuristic
```

The benchmark and self-play JSON summaries now include a `dune_perf_stats`
section with cumulative timings for `Clone`, `ResampleFromInfostate`,
`LegalActions`, `ApplyAction`, `ObservationHash`, `InformationStateHash`, and
`ObservationTensor`. That makes it possible to track where single-thread time
is actually going after each optimization pass instead of treating throughput as
one opaque number.

To collect 3-run medians plus a hotspot table and optional history file:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_perf_report.py \
  --mode=benchmark \
  --repeat=3 \
  --output_json=/tmp/dune_benchmark_perf.json \
  --output_markdown=/tmp/dune_benchmark_perf.md \
  --history_jsonl=/tmp/dune_benchmark_perf_history.jsonl \
  -- \
  --num_games=100 \
  --max_simulations=512 \
  --max_world_samples=16 \
  --evaluator_type=heuristic
```

For self-play runs, forward the usual self-play flags after `--`. The harness
will place each repeated run in its own output directory automatically.

Train a distilled student policy from the generated shards:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_policy_train.py \
  --dataset_dir=/tmp/dune_imperium_ismcts \
  --output_path=/tmp/dune_imperium_policy.pt \
  --batch_size=1024 \
  --epochs=50
```

The self-play writer now stores sparse legal-action targets instead of dense
`4096`-wide policy and mask tensors in every example. The training entrypoint
consumes that sparse format directly, which reduces shard size and speeds later
rounds without changing the policy loss. Validation splitting is done at whole
game scope rather than per decision record so positions from one self-play game
do not leak across train and validation. To replay several rounds at once,
repeat `--dataset_dirs=/path/to/round_data`; if you omit `--dataset_dirs`, the
trainer falls back to the single `--dataset_dir` root.

Training accepts both historical shards and the new search-root datasets. Old
shards with no dataset metadata are treated as
`value_target_source=terminal_return_legacy`; new shards record
`value_target_source=search_root` or `terminal_return`, and the trainer rejects
mixed target semantics inside one run.

Use a trained checkpoint to guide ISMCTS search for the next expert-data
round:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
  --output_dir=/tmp/dune_imperium_guided_round_2 \
  --evaluator_type=checkpoint \
  --policy_checkpoint=/tmp/dune_imperium_policy.pt \
  --guided_backend=cpp \
  --device=mps \
  --num_games=1000 \
  --games_per_shard=100 \
  --max_simulations=512 \
  --max_world_samples=16 \
  --guided_search_mode=batched \
  --guided_batch_size=24 \
  --guided_batch_wait_us=200 \
  --guided_threads=1 \
  --evaluator_cache_size=0 \
  --guided_cache_shards=16 \
  --concurrent_games=24 \
  --guided_child_selection_policy=puct
```

On the Apple M4 Pro development machine used for this repo, the fastest tested
checkpoint-guided self-play settings were:

- `--guided_backend=cpp`
- `--device=mps`
- `--guided_search_mode=batched`
- `--guided_batch_size=24`
- `--guided_batch_wait_us=200`
- `--guided_threads=1`
- `--evaluator_cache_size=0`
- `--guided_cache_shards=16`
- `--concurrent_games=24`
- `--model_d_model=256 --model_layers=6 --model_heads=8`
- `--model_ff_hidden=1024 --model_dropout=0.0` during training

Against the runner's previous `guided_batch_size=4`, `guided_cache_shards=8`,
`guided_concurrent_games=10` settings, the tuned `24/200us/16/24` batched
configuration improved measured `64`-simulation guided self-play throughput on
this machine from about `0.77` to `1.80` games/s, or `161.6` to `382.5`
decisions/s, while `guided_threads=2` was still slower on MPS. The current
batched native path keeps one shared TorchScript evaluator fed by several
in-flight searches and batches the guided root searches explicitly instead of
depending on Python threads to line up evaluator requests.

Export the best validation checkpoint directly as TorchScript during training:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_policy_train.py \
  --dataset_dir=/tmp/dune_imperium_ismcts \
  --output_path=/tmp/dune_imperium_policy.pt \
  --model_d_model=256 \
  --model_layers=6 \
  --model_heads=8 \
  --model_ff_hidden=1024 \
  --model_dropout=0.0 \
  --torchscript_output_path=/tmp/dune_imperium_policy.ts.pt
```

Evaluate any 3-player lineup with seat rotation:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_eval.py \
  --lineup=student:/tmp/dune_imperium_policy.pt,ismcts:128,random \
  --games_per_rotation=100
```

Evaluate a checkpoint-guided search bot directly:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_eval.py \
  --lineup=guided:/tmp/dune_imperium_policy.pt:512,ismcts:512,student:/tmp/dune_imperium_policy.pt \
  --games_per_rotation=100 \
  --concurrent_games=10 \
  --collect_diagnostics=false
```

By default, the evaluation entrypoint makes search bots act deterministically
from the root by using `--search_final_policy_type=max_visit_count`. That keeps
`guided` and plain `ismcts` comparable to greedy `student` checkpoints. If you
want the older stochastic visit-count sampling behavior, override it with
`--search_final_policy_type=normalized_visit_count`.

For a systematic five-part failure-analysis workflow covering teacher
strength, search budget, target semantics, action-space sparsity, and
evaluation quality, see `open_spiel/games/dune_imperium/DIAGNOSIS.md`.

The detailed evaluation diagnostics are useful when you want per-bot field
visit and VP-source breakdowns, but they serialize and parse the game state on
every move. For throughput-focused eval runs, disable them with
`--collect_diagnostics=false`. The evaluation entrypoint also supports
`--concurrent_games` so multiple games can share one native guided evaluator
and batch checkpoint inference the same way the optimized self-play path does.

Bot spec formats for `dune_imperium_eval.py`:

- `random`
- `ismcts:<simulations>`
- `rollout_ismcts:<simulations>`
- `student:/absolute/path/to/checkpoint.pt`
- `guided:/absolute/path/to/checkpoint.pt:<simulations>`

## Local web app

There is now a local web UI for playing the simulator against OpenSpiel bots.
It keeps the existing Dune implementation authoritative and uses the serialized
state plus legal actions to render a schematic browser board.

From the repo root:

```bash
python3 -m pip install -r requirements.txt
PYTHONPATH=build-opt/python:. python3 -m open_spiel.python.examples.dune_imperium_web.app
```

Then open `http://127.0.0.1:8000`.

For extra setup details, optional checkpoint bot configuration, and the browser
smoke script, see `open_spiel/python/examples/dune_imperium_web/README.md`.

## Expert iteration loop

One practical loop from the repo root is:

```bash
./open_spiel/games/dune_imperium/run_expert_iteration.sh
```

The runner above builds `Release`, resumes from the latest completed round under
`/tmp/dune_expert_iteration`, and keeps generating plus training new rounds
until interrupted. The runner is now tuned for a single MPS-backed self-play
process with native libtorch guidance, `guided_search_mode=batched`,
`guided_batch_size=24`, `guided_batch_wait_us=200`,
`guided_cache_shards=16`, and `guided_concurrent_games=24`, and
`model_d_model=256`, `model_layers=6`, `model_heads=8`,
`model_ff_hidden=1024`, and `model_dropout=0.0`, while still pinning BLAS /
OpenMP style
thread counts to `1` for the Python stages.
Each training round replays every completed round dataset by default so the
student sees both fresh expert targets and older positions instead of
forgetting earlier policy regions; set `REPLAY_ROUNDS` to keep only the most
recent `N` rounds if you need to cap training time or RAM.
In the default single-worker mode, self-play runs in the foreground so `Ctrl+C`
or an SSH hangup stops the active work instead of leaving background worker
processes behind. If the next round directory already exists, the runner checks
whether the self-play dataset is complete: completed datasets are reused for
retraining, while incomplete ones are archived to
`round_XXXX.partial.<unix_timestamp>` before that round is regenerated. The
training step now exports the next round's TorchScript sidecar immediately so
the following guided phase does not waste time re-exporting it. When evaluation
is enabled, the runner now defaults to
`EVAL_CONCURRENT_GAMES=10`, `EVAL_DEVICE=mps`, `EVAL_STUDENT_DEVICE=cpu`, and
`EVAL_COLLECT_DIAGNOSTICS=0` so the evaluation phase avoids the old
serialization-heavy path, keeps the student seat off the shared MPS device, and
only re-enables diagnostics if you explicitly ask for them.
Common overrides:

```bash
WORK_ROOT=/tmp/dune_iter BUILD_DIR=build-opt SELFPLAY_NUM_GAMES=2000 \
SELFPLAY_WORKERS=1 BUILD_JOBS=12 OPEN_SPIEL_BUILD_WITH_LIBTORCH=ON \
LIBTORCH_CMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
SELFPLAY_DEVICE=mps TRAIN_DEVICE=mps GUIDED_SEARCH_MODE=batched GUIDED_BATCH_SIZE=24 \
GUIDED_BATCH_WAIT_US=200 GUIDED_THREADS=1 GUIDED_EVALUATOR_CACHE_SIZE=0 \
GUIDED_CACHE_SHARDS=16 GUIDED_CONCURRENT_GAMES=24 \
MODEL_D_MODEL=256 MODEL_LAYERS=6 MODEL_HEADS=8 MODEL_FF_HIDDEN=1024 MODEL_DROPOUT=0.0 \
EVAL_DEVICE=mps EVAL_STUDENT_DEVICE=cpu EVAL_CONCURRENT_GAMES=10 EVAL_COLLECT_DIAGNOSTICS=0 \
BOOTSTRAP_MAX_SIMULATIONS=512 \
GUIDED_MAX_SIMULATIONS=64 SELFPLAY_PROGRESS_SECONDS=30 EPOCHS=25 \
REPLAY_ROUNDS=0 \
EVAL_GAMES_PER_ROTATION=50 \
./open_spiel/games/dune_imperium/run_expert_iteration.sh
```

If `SELFPLAY_WORKERS > 1` and you do not set `SELFPLAY_DEVICE`, the runner
defaults self-play to `cpu` so those workers can scale across cores.
`GUIDED_BATCH_WAIT_US` defaults to `200` on MPS and `100` elsewhere, and
`GUIDED_EVALUATOR_CACHE_SIZE` lets you override the native evaluator cache size.
The runner now defaults that cache to `0` for batched CUDA and MPS self-play
because the native search tree already memoizes expanded states, the extra
evaluator cache reduced measured throughput on the development machines, and
the batched CUDA path is currently unstable when that cache is enabled; other
modes keep the old `4096` default. Batched CUDA self-play also defaults
`GUIDED_THREADS=0` because the background evaluator worker path is currently
unstable there; MPS and CPU keep the old `1` thread default.

If you want the manual version instead, it is:

1. Bootstrap expert data with plain ISMCTS:

```bash
ROUND1_DATA=/tmp/dune_round_001_ismcts
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
  --output_dir="$ROUND1_DATA" \
  --evaluator_type=heuristic \
  --num_games=1000 \
  --games_per_shard=100 \
  --max_simulations=512 \
  --max_world_samples=16
```

2. Train the first checkpoint:

```bash
ROUND1_CKPT=/tmp/dune_round_001_policy.pt
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_policy_train.py \
  --dataset_dir="$ROUND1_DATA" \
  --output_path="$ROUND1_CKPT" \
  --batch_size=1024 \
  --epochs=50
```

3. Regenerate stronger data with checkpoint-guided ISMCTS:

```bash
ROUND2_DATA=/tmp/dune_round_002_guided
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
  --output_dir="$ROUND2_DATA" \
  --evaluator_type=checkpoint \
  --policy_checkpoint="$ROUND1_CKPT" \
  --guided_backend=cpp \
  --device=mps \
  --num_games=1000 \
  --games_per_shard=100 \
  --max_simulations=64 \
  --max_world_samples=16 \
  --guided_search_mode=batched \
  --guided_batch_size=24 \
  --guided_batch_wait_us=200 \
  --guided_threads=1 \
  --guided_cache_shards=16 \
  --concurrent_games=24 \
  --guided_child_selection_policy=puct
```

4. Train the next checkpoint:

```bash
ROUND2_CKPT=/tmp/dune_round_002_policy.pt
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_policy_train.py \
  --dataset_dirs="$ROUND1_DATA" \
  --dataset_dirs="$ROUND2_DATA" \
  --output_path="$ROUND2_CKPT" \
  --batch_size=1024 \
  --epochs=50
```

5. Repeat step 3 onward with the newest checkpoint, and keep appending each
new round's data directory to `--dataset_dirs` so training always replays the
available rounds.

Use a fresh `--output_dir` each round. The shard writer starts at
`shard_00000.npz`, so reusing a directory will overwrite older shards.

## Structure

- `dune_imperium.cc` / `dune_imperium.h`: game registration, state machine,
  observations, serialization, and core rules.
- `generate_base_data.py`: fetches and normalizes base-set content from
  Dune Cards Hub.
- `base_game_manifest.json`: checked-in normalized source manifest.
- `base_game_cards.{h,cc}`: generated immutable C++ tables.
- `base_game_setup.{h,cc}`: helpers for materialized base-game decks and
  leader defaults.
- `torchscript_evaluator.{h,cc}`: native TorchScript checkpoint evaluator with
  shared batching, cache stats, and per-stage timing instrumentation for the
  guided ISMCTS path.
- `open_spiel/python/examples/dune_imperium_policy_lib.py`: shared model,
  masking, structured feature batching, checkpoint, and bot helpers for the
  Dune learning pipeline.
- `open_spiel/python/examples/dune_imperium_ismcts_selfplay.py`: writes
  compressed structured ISMCTS expert shards for the fixed 3-player training
  setup, including the shared-evaluator concurrent native guided mode.
- `open_spiel/python/examples/dune_imperium_policy_train.py`: trains a
  structured Transformer policy/value network from the self-play shards.
- `open_spiel/python/examples/dune_imperium_eval.py`: runs seat-rotated
  3-player evaluation for random, ISMCTS, and distilled student bots.
- `open_spiel/games/dune_imperium/run_expert_iteration.sh`: end-to-end expert
  iteration loop with native guided-backend preflight checks and machine-tuned
  self-play defaults.
- `*_test.cc`: validation for content totals, setup helpers, and the game
  module.

## Regenerating the manifest

From the repo root:

```bash
python open_spiel/games/dune_imperium/generate_base_data.py
```

This script fetches the Dune Cards Hub API, filters to the `Dune: Imperium`
base set, flattens grouped attributes, OCRs cards without a textual
description, and rewrites:

- `open_spiel/games/dune_imperium/base_game_manifest.json`
- `open_spiel/games/dune_imperium/base_game_cards.cc`

## Base-set expectations

The generator validates the canonical base-set distinct-card totals:

- 43 `imperium`
- 34 `intrigue`
- 22 `location`
- 18 `conflict`
- 8 `leader`
- 10 `other`

These add up to 135 base-set entries.

The generated manifest also records the physical copy totals used by the base
game content:

- 67 imperium-deck cards
- 40 intrigue cards
- 18 conflict cards
- 64 `other` cards
  - 40 starting-deck cards across four player colors
  - 24 reserve cards
- 8 leaders
- 22 locations

## Rules authority

The physical Dune: Imperium rulebook is the source of truth for ambiguous
timing or setup rules. The scraped Dune Cards Hub data is used as the card
content source, then normalized into the generated manifest for runtime use.
