"""Static catalog helpers for the Dune: Imperium web app."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any


PHASE_LABELS = {
    0: "Setup",
    1: "Player Turns",
    2: "Reveal Turn",
    3: "Combat Intrigue",
    4: "Terminal",
}

PENDING_DECISION_LABELS = {
    0: "None",
    1: "Helena Manipulate Row",
    2: "Other Memory",
    3: "Bypass Protocol",
    4: "Guild Ambassador",
    5: "Firm Grip",
    6: "Shifting Allegiances Source",
    7: "Shifting Allegiances Target",
    8: "Demand Respect",
    9: "Test of Humanity",
    10: "The Voice Space",
    11: "Recall Own Agent Space",
    12: "Sell Melange Amount",
    13: "Combat Deploy",
    14: "Choose Faction Influence",
    15: "Choose Trash Card",
    16: "Choose Discard Card",
    17: "Kwisatz Source Space",
    18: "Test of Humanity Discard Card",
    19: "Modal Choice",
    20: "Count Choice",
    21: "Reward Choice",
    22: "Baron Faction",
}

FACTIONS = [
    {"id": 0, "name": "Emperor", "slug": "emperor", "accent": "var(--emperor)"},
    {
        "id": 1,
        "name": "Spacing Guild",
        "slug": "spacing-guild",
        "accent": "var(--spacing-guild)",
    },
    {
        "id": 2,
        "name": "Bene Gesserit",
        "slug": "bene-gesserit",
        "accent": "var(--bene-gesserit)",
    },
    {"id": 3, "name": "Fremen", "slug": "fremen", "accent": "var(--fremen)"},
]

CONTROL_SPACE_NAMES = ["Arrakeen", "Carthag", "Imperial Basin"]

BOARD_GROUPS = [
    {
        "name": "Emperor",
        "slug": "emperor",
        "accent": "var(--emperor)",
        "spaces": ["Conspire", "Wealth"],
    },
    {
        "name": "Spacing Guild",
        "slug": "spacing-guild",
        "accent": "var(--spacing-guild)",
        "spaces": ["Foldspace", "Heighliner"],
    },
    {
        "name": "Bene Gesserit",
        "slug": "bene-gesserit",
        "accent": "var(--bene-gesserit)",
        "spaces": ["Secrets", "Selective Breeding"],
    },
    {
        "name": "Fremen",
        "slug": "fremen",
        "accent": "var(--fremen)",
        "spaces": ["Hardy Warriors", "Stillsuits"],
    },
    {
        "name": "Landsraad",
        "slug": "landsraad",
        "accent": "var(--landsraad)",
        "spaces": [
            "High Council",
            "Mentat",
            "Rally Troops",
            "Hall of Oratory",
            "Swordmaster",
        ],
    },
    {
        "name": "City",
        "slug": "city",
        "accent": "var(--city)",
        "spaces": ["Arrakeen", "Carthag", "Research Station", "Sietch Tabr"],
    },
    {
        "name": "Spice Trade",
        "slug": "spice-trade",
        "accent": "var(--spice-trade)",
        "spaces": [
            "The Great Flat",
            "Hagga Basin",
            "Imperial Basin",
            "Secure Contract",
            "Sell Melange",
        ],
    },
]

BOARD_SPACES = [
    {
        "index": 0,
        "name": "Conspire",
        "group": "Emperor",
        "combat": False,
        "spice_cost": 4,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 1,
        "name": "Wealth",
        "group": "Emperor",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 2,
        "name": "Foldspace",
        "group": "Spacing Guild",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 3,
        "name": "Heighliner",
        "group": "Spacing Guild",
        "combat": True,
        "spice_cost": 6,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 4,
        "name": "Secrets",
        "group": "Bene Gesserit",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 5,
        "name": "Selective Breeding",
        "group": "Bene Gesserit",
        "combat": False,
        "spice_cost": 2,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 6,
        "name": "Hardy Warriors",
        "group": "Fremen",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 1,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 7,
        "name": "Stillsuits",
        "group": "Fremen",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 8,
        "name": "High Council",
        "group": "Landsraad",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 5,
        "once_per_game": True,
        "control_space": None,
    },
    {
        "index": 9,
        "name": "Mentat",
        "group": "Landsraad",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 2,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 10,
        "name": "Rally Troops",
        "group": "Landsraad",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 4,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 11,
        "name": "Hall of Oratory",
        "group": "Landsraad",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 12,
        "name": "Swordmaster",
        "group": "Landsraad",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 8,
        "once_per_game": True,
        "control_space": None,
    },
    {
        "index": 13,
        "name": "Arrakeen",
        "group": "City",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": "Arrakeen",
    },
    {
        "index": 14,
        "name": "Carthag",
        "group": "City",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": "Carthag",
    },
    {
        "index": 15,
        "name": "Research Station",
        "group": "City",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 2,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 16,
        "name": "Sietch Tabr",
        "group": "City",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 17,
        "name": "The Great Flat",
        "group": "Spice Trade",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 2,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 18,
        "name": "Hagga Basin",
        "group": "Spice Trade",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 1,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 19,
        "name": "Imperial Basin",
        "group": "Spice Trade",
        "combat": True,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": "Imperial Basin",
    },
    {
        "index": 20,
        "name": "Secure Contract",
        "group": "Spice Trade",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
    {
        "index": 21,
        "name": "Sell Melange",
        "group": "Spice Trade",
        "combat": False,
        "spice_cost": 0,
        "water_cost": 0,
        "solari_cost": 0,
        "once_per_game": False,
        "control_space": None,
    },
]

BUILT_IN_BOT_OPTIONS = [
    {
        "key": "random",
        "label": "Random",
        "description": "Uniform random legal actions.",
        "family": "builtin",
        "spec": "random",
    },
    {
        "key": "ismcts-128",
        "label": "ISMCTS 128",
        "description": "Heuristic C++ ISMCTS with 128 simulations.",
        "family": "builtin",
        "spec": "ismcts:128",
    },
    {
        "key": "ismcts-512",
        "label": "ISMCTS 512",
        "description": "Heuristic C++ ISMCTS with 512 simulations.",
        "family": "builtin",
        "spec": "ismcts:512",
    },
    {
        "key": "rollout-128",
        "label": "Rollout ISMCTS 128",
        "description": "C++ ISMCTS with random rollout leaves.",
        "family": "builtin",
        "spec": "rollout_ismcts:128",
    },
]


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[4]


def manifest_path() -> Path:
  return _repo_root() / "open_spiel" / "games" / "dune_imperium" / "base_game_manifest.json"


@lru_cache(maxsize=1)
def load_card_catalog() -> dict[str, Any]:
  raw_manifest = json.loads(manifest_path().read_text())
  cards: dict[int, dict[str, Any]] = {}
  by_name: dict[str, int] = {}
  by_slug: dict[str, int] = {}
  for card_id, card in enumerate(raw_manifest["cards"]):
    description = (card.get("description_text") or card.get("ocr_text") or "").strip()
    payload = {
        "id": card_id,
        "name": card["name"],
        "slug": card["slug"],
        "type": card["type"],
        "description": description,
        "base_count": card["base_count"],
        "image_path": card["image_path"],
        "display_type": card["display_type"],
    }
    cards[card_id] = payload
    by_name[payload["name"]] = card_id
    by_slug[payload["slug"]] = card_id
  return {
      "cards": cards,
      "by_name": by_name,
      "by_slug": by_slug,
      "manifest": raw_manifest,
  }


def card_payload(card_id: int | None) -> dict[str, Any] | None:
  if card_id is None or card_id < 0:
    return None
  card = load_card_catalog()["cards"].get(card_id)
  return dict(card) if card else None


def card_id_for_name(card_name: str) -> int:
  return int(load_card_catalog()["by_name"][card_name])


def public_bot_payload(bot_option: dict[str, Any]) -> dict[str, Any]:
  return {
      "key": bot_option["key"],
      "label": bot_option["label"],
      "description": bot_option["description"],
      "family": bot_option["family"],
  }


def load_bot_registry(config_path: str | None) -> dict[str, dict[str, Any]]:
  registry = {option["key"]: dict(option) for option in BUILT_IN_BOT_OPTIONS}
  if not config_path:
    return registry

  config = json.loads(Path(config_path).read_text())
  for entry in config.get("bots", []):
    key = entry["key"]
    family = entry.get("family", "checkpoint")
    checkpoint_path = entry.get("checkpoint_path")
    spec = entry.get("spec")
    if not spec:
      bot_type = entry.get("type")
      if bot_type == "student":
        spec = f"student:{checkpoint_path}"
      elif bot_type == "guided":
        simulations = int(entry.get("simulations", 512))
        spec = f"guided:{checkpoint_path}:{simulations}"
      else:
        raise ValueError(f"Unsupported bot config entry for key={key!r}.")
    registry[key] = {
        "key": key,
        "label": entry["label"],
        "description": entry["description"],
        "family": family,
        "spec": spec,
    }
  return registry


def board_catalog_payload() -> dict[str, Any]:
  return {
      "groups": BOARD_GROUPS,
      "spaces": BOARD_SPACES,
      "factions": FACTIONS,
      "control_spaces": CONTROL_SPACE_NAMES,
      "phases": PHASE_LABELS,
      "pending_decisions": PENDING_DECISION_LABELS,
  }
