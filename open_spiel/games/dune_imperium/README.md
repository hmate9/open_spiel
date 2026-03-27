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
cmake -S open_spiel -B build
cmake --build build --target dune_imperium_test -j4
./build/games/dune_imperium_test
```

Example parameterized load string:

```text
dune_imperium(players=4,return_mode=final_vp,leader_p0=paul-atreides,leader_p1=glossu-the-beast-rabban,leader_p2=earl-memnon-thorvald,leader_p3=count-ilban-richese)
```

## Structure

- `dune_imperium.cc` / `dune_imperium.h`: game registration, state machine,
  observations, serialization, and core rules.
- `generate_base_data.py`: fetches and normalizes base-set content from
  Dune Cards Hub.
- `base_game_manifest.json`: checked-in normalized source manifest.
- `base_game_cards.{h,cc}`: generated immutable C++ tables.
- `base_game_setup.{h,cc}`: helpers for materialized base-game decks and
  leader defaults.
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
