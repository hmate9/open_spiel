# Dune Imperium Web App

This package contains a local-first browser UI for the existing
`dune_imperium` OpenSpiel implementation. The web app keeps the simulator
authoritative and turns the serialized game state plus legal actions into a
schematic board interface for one human versus two AI agents.

## What it does

- Runs a local FastAPI server with no database or multiplayer layer.
- Supports exactly one human seat and two AI seats on the existing 3-player
  beginner leader lineup.
- Auto-resolves setup chance and AI turns until the human must move again.
- Uses a board-style UI with clickable spaces, row cards, hand cards, and a
  fallback legal-actions rail for rare modal choices.

## Quick start

Build the Python bindings first if needed:

```bash
cmake -S open_spiel -B build-opt -DBUILD_TYPE=Release
cmake --build build-opt --target pyspiel -j4
```

Install the extra Python runtime packages for the web app:

```bash
python3 -m pip install -r requirements.txt
```

Run the app from the repo root:

```bash
PYTHONPATH=build-opt/python:. python3 -m open_spiel.python.examples.dune_imperium_web.app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Optional checkpoint bots

Built-in bot options always include `random`, `ISMCTS 128`, `ISMCTS 512`, and
`Rollout ISMCTS 128`.

To expose checkpoint-backed bots in the setup screen, pass a JSON config:

```json
{
  "bots": [
    {
      "key": "student-round-4",
      "label": "Student Round 4",
      "description": "Distilled policy checkpoint.",
      "type": "student",
      "checkpoint_path": "/absolute/path/to/policy.pt"
    },
    {
      "key": "guided-round-4",
      "label": "Guided Round 4 (512)",
      "description": "Checkpoint-guided Python ISMCTS.",
      "type": "guided",
      "checkpoint_path": "/absolute/path/to/policy.pt",
      "simulations": 512
    }
  ]
}
```

Run with:

```bash
PYTHONPATH=build-opt/python:. python3 -m open_spiel.python.examples.dune_imperium_web.app \
  --bot-config=/absolute/path/to/bot_config.json
```

## How the UI maps to the simulator

- The backend reads `state.serialize()` to get the full structured Dune state.
- Card ids are resolved through `open_spiel/games/dune_imperium/base_game_manifest.json`.
- Board space metadata is represented by a small static catalog that mirrors the
  simulator’s 22 base-game spaces.
- The UI never invents legality. Every button ultimately submits the original
  OpenSpiel action id returned by `state.legal_actions()`.
- Legal actions are normalized into stable UI kinds such as `play_agent`,
  `buy_row`, `buy_reserve`, `play_intrigue`, `choose_space`, `choose_faction`,
  `trash_card`, `discard_card`, `combat_deploy`, and `simple_button`.
