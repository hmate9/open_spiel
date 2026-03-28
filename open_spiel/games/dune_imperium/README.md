# Dune: Imperium

This directory contains the base-set Dune: Imperium implementation for
OpenSpiel plus the generator and immutable content tables it depends on.

What is included:

- A registered `dune_imperium` OpenSpiel game for the base game with 3-4
  players.
- Load-time leader selection through `leader_p0` ... `leader_p3`.
- `final_vp` terminal returns by default, with optional `win_loss` returns.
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

They use this exact game string:

```text
dune_imperium(players=3,return_mode=final_vp,leader_p0=paul-atreides,leader_p1=glossu-the-beast-rabban,leader_p2=earl-memnon-thorvald)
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
the dataset format unchanged.

Use `--evaluator_type=rollout` to compare against the old random-rollout
teacher, or `--evaluator_type=checkpoint --policy_checkpoint=/path/to.pt` to
run checkpoint-guided ISMCTS. When `pyspiel` is built with libtorch support,
the checkpoint-guided path now defaults to the native C++ backend and exports
`/path/to.ts.pt` automatically as a TorchScript sidecar when needed.

To enable the native guided backend, build `pyspiel` with libtorch:

```bash
OPEN_SPIEL_BUILD_WITH_LIBTORCH=ON cmake -S open_spiel -B build-opt -DBUILD_TYPE=Release
cmake --build build-opt --target pyspiel dune_imperium_test -j4
```

Measure raw search throughput without writing shards:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_benchmark.py \
  --num_games=100 \
  --max_simulations=512 \
  --max_world_samples=16 \
  --evaluator_type=heuristic
```

Train a distilled student policy from the generated shards:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_policy_train.py \
  --dataset_dir=/tmp/dune_imperium_ismcts \
  --output_path=/tmp/dune_imperium_policy.pt \
  --batch_size=1024 \
  --epochs=50
```

Use a trained checkpoint to guide ISMCTS search for the next expert-data
round:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_ismcts_selfplay.py \
  --output_dir=/tmp/dune_imperium_guided_round_2 \
  --evaluator_type=checkpoint \
  --policy_checkpoint=/tmp/dune_imperium_policy.pt \
  --guided_backend=auto \
  --device=auto \
  --num_games=1000 \
  --games_per_shard=100 \
  --max_simulations=512 \
  --max_world_samples=16 \
  --guided_child_selection_policy=puct
```

Export the best validation checkpoint directly as TorchScript during training:

```bash
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_policy_train.py \
  --dataset_dir=/tmp/dune_imperium_ismcts \
  --output_path=/tmp/dune_imperium_policy.pt \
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
  --games_per_rotation=100
```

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
until interrupted. It also fans self-play out across 4 worker processes by
default, and the trainer loads shard files recursively from those worker
subdirectories. The terminal output is centralized at the round level, so you
should see progress lines like `completed_games=312/1000` instead of per-worker
local counters. Common overrides:

```bash
WORK_ROOT=/tmp/dune_iter BUILD_DIR=build-opt SELFPLAY_NUM_GAMES=2000 \
SELFPLAY_WORKERS=4 SELFPLAY_DEVICE=cpu \
BOOTSTRAP_MAX_SIMULATIONS=512 GUIDED_MAX_SIMULATIONS=64 \
SELFPLAY_PROGRESS_SECONDS=30 EPOCHS=25 EVAL_GAMES_PER_ROTATION=50 \
./open_spiel/games/dune_imperium/run_expert_iteration.sh
```

If `SELFPLAY_WORKERS > 1` and you do not set `SELFPLAY_DEVICE`, the runner
defaults self-play to `cpu` so those workers can scale across cores.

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
  --device=auto \
  --num_games=1000 \
  --games_per_shard=100 \
  --max_simulations=64 \
  --max_world_samples=16 \
  --guided_child_selection_policy=puct
```

4. Train the next checkpoint:

```bash
ROUND2_CKPT=/tmp/dune_round_002_policy.pt
PYTHONPATH=build-opt/python:. python3 open_spiel/python/examples/dune_imperium_policy_train.py \
  --dataset_dir="$ROUND2_DATA" \
  --output_path="$ROUND2_CKPT" \
  --batch_size=1024 \
  --epochs=50
```

5. Repeat step 3 onward with the newest checkpoint.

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
- `open_spiel/python/examples/dune_imperium_policy_lib.py`: shared model,
  masking, checkpoint, and bot helpers for the Dune learning pipeline.
- `open_spiel/python/examples/dune_imperium_ismcts_selfplay.py`: writes
  compressed ISMCTS expert shards for the fixed 3-player training setup.
- `open_spiel/python/examples/dune_imperium_policy_train.py`: trains a
  policy/value network from the self-play shards.
- `open_spiel/python/examples/dune_imperium_eval.py`: runs seat-rotated
  3-player evaluation for random, ISMCTS, and distilled student bots.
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
