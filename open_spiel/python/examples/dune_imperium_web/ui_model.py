"""Transforms Dune OpenSpiel states into UI-friendly session views."""

from __future__ import annotations

import json
import re
from typing import Any

from open_spiel.python.examples.dune_imperium_web import catalog
from open_spiel.python.examples.dune_imperium_web.session import GameSession


_PLAY_AGENT_RE = re.compile(r"^PlayAgent\[hand=(\d+),space=(.+)\]$")
_BUY_ROW_RE = re.compile(r"^BuyRow\[(\d+)\]$")
_PLAY_INTRIGUE_RE = re.compile(r"^(PlayPlotIntrigue|PlayCombatIntrigue)\[idx=(\d+),card=(.+)\]$")
_CHOOSE_FACTION_RE = re.compile(r"^ChooseFaction\[(.+)\]$")
_CHOOSE_SPACE_RE = re.compile(r"^(ChooseSpace|KwisatzSource)\[(.+)\]$")
_COUNT_CHOICE_RE = re.compile(r"^([A-Za-z]+)\[(\d+)(?: spice)?\]$")
_ZONE_CARD_RE = re.compile(r"^(TrashHand|TrashDiscard|TrashPlayed|DiscardHand|TestOfHumanityDiscard)\[(\d+):(.+)\]$")
_MODAL_RE = re.compile(r"^([A-Za-z]+)\[(.+)\]$")


def _safe_zone_card(player_state: dict[str, Any], zone_name: str, index: int) -> int | None:
  zone = player_state.get(zone_name, [])
  if 0 <= index < len(zone):
    return int(zone[index])
  return None


def normalize_action(
    *,
    action_id: int,
    label: str,
    raw_state: dict[str, Any],
) -> dict[str, Any]:
  current_player = raw_state.get("current_player", -1)
  player_state = (
      raw_state["players"][current_player]
      if 0 <= current_player < len(raw_state["players"])
      else {}
  )
  action = {
      "id": int(action_id),
      "label": label,
      "kind": "fallback",
      "choice_group": label.split("[", 1)[0],
  }

  if label in {"Reveal", "EndReveal", "CombatPass"}:
    action["kind"] = "simple_button"
    action["button"] = label.lower()
    return action

  match = _PLAY_AGENT_RE.match(label)
  if match:
    hand_index = int(match.group(1))
    action.update(
        {
            "kind": "play_agent",
            "hand_index": hand_index,
            "space": match.group(2),
            "card_id": _safe_zone_card(player_state, "hand", hand_index),
        }
    )
    return action

  match = _BUY_ROW_RE.match(label)
  if match:
    row_slot = int(match.group(1))
    action.update(
        {
            "kind": "buy_row",
            "row_slot": row_slot,
            "card_id": raw_state["imperium_row"][row_slot],
        }
    )
    return action

  reserve_by_name = {
      "BuyArrakisLiaison": "Arrakis Liaison",
      "BuySpiceMustFlow": "The Spice Must Flow",
      "BuyManipulatedCard": None,
  }
  if label in reserve_by_name:
    action["kind"] = "buy_reserve"
    action["reserve_name"] = label.removeprefix("Buy")
    card_name = reserve_by_name[label]
    if card_name is not None:
      action["card_id"] = catalog.card_id_for_name(card_name)
    return action

  match = _PLAY_INTRIGUE_RE.match(label)
  if match:
    intrigue_index = int(match.group(2))
    action.update(
        {
            "kind": "play_intrigue",
            "intrigue_index": intrigue_index,
            "intrigue_phase": "combat" if "Combat" in match.group(1) else "plot",
            "card_id": _safe_zone_card(player_state, "intrigue", intrigue_index),
        }
    )
    return action

  match = _CHOOSE_FACTION_RE.match(label)
  if match:
    action.update({"kind": "choose_faction", "faction": match.group(1)})
    return action

  match = _CHOOSE_SPACE_RE.match(label)
  if match:
    action.update(
        {
            "kind": "choose_space",
            "space": match.group(2),
            "choice_group": match.group(1),
        }
    )
    return action

  match = _ZONE_CARD_RE.match(label)
  if match:
    zone_prefix = match.group(1)
    card_index = int(match.group(2))
    if zone_prefix.startswith("Trash"):
      action["kind"] = "trash_card"
    else:
      action["kind"] = "discard_card"
    zone_lookup = {
        "TrashHand": "hand",
        "TrashDiscard": "discard",
        "TrashPlayed": "played_agent_cards",
        "DiscardHand": "hand",
        "TestOfHumanityDiscard": "hand",
    }
    action.update(
        {
            "zone": zone_lookup[zone_prefix],
            "zone_index": card_index,
            "card_id": _safe_zone_card(player_state, zone_lookup[zone_prefix], card_index),
        }
    )
    return action

  if label == "TrashCard[Skip]":
    action.update({"kind": "trash_card", "skip": True})
    return action

  match = _COUNT_CHOICE_RE.match(label)
  if match:
    choice_group = match.group(1)
    count = int(match.group(2))
    if choice_group == "CombatDeploy":
      action["kind"] = "combat_deploy"
    elif choice_group == "SellMelange":
      action["kind"] = "sell_melange"
    else:
      action["kind"] = "count_choice"
    action["choice_group"] = choice_group
    action["count"] = count
    return action

  match = _MODAL_RE.match(label)
  if match:
    action.update(
        {
            "kind": "modal_choice",
            "choice_group": match.group(1),
            "choice_value": match.group(2),
        }
    )
    return action

  return action


def _player_payload(
    *,
    seat: int,
    player_state: dict[str, Any],
    human_seat: int,
    controller: str,
) -> dict[str, Any]:
  payload = {
      "seat": seat,
      "controller": controller,
      "leader": catalog.card_payload(player_state["leader"]),
      "score": player_state["score"],
      "solari": player_state["solari"],
      "spice": player_state["spice"],
      "water": player_state["water"],
      "influence": [
          {
              "faction": faction["name"],
              "value": player_state["influence"][index],
              "vp_claimed": player_state["influence_vp_awarded"][index],
          }
          for index, faction in enumerate(catalog.FACTIONS)
      ],
      "controls": [
          name
          for index, name in enumerate(catalog.CONTROL_SPACE_NAMES)
          if player_state["controls"][index]
      ],
      "troops": {
          "supply": player_state["troops_supply"],
          "garrison": player_state["troops_garrison"],
          "conflict": player_state["troops_conflict"],
      },
      "combat_swords": player_state["combat_swords"],
      "reveal_persuasion": player_state["reveal_persuasion"],
      "agents_total": player_state["agents_total"],
      "agents_used": player_state["agents_used"],
      "high_council": player_state["high_council"],
      "swordmaster": player_state["swordmaster"],
      "has_mentat": player_state["has_mentat"],
      "revealed": player_state["revealed"],
      "hand_count": len(player_state["hand"]),
      "intrigue_count": len(player_state["intrigue"]),
      "deck_count": len(player_state["deck"]),
      "discard_count": len(player_state["discard"]),
      "played_agent_cards": [
          catalog.card_payload(card_id) for card_id in player_state["played_agent_cards"]
      ],
      "revealed_cards": [
          catalog.card_payload(card_id) for card_id in player_state["revealed_cards"]
      ],
  }
  if seat == human_seat:
    payload["private"] = {
        "hand": [catalog.card_payload(card_id) for card_id in player_state["hand"]],
        "intrigue": [
            catalog.card_payload(card_id) for card_id in player_state["intrigue"]
        ],
        "discard": [
            catalog.card_payload(card_id) for card_id in player_state["discard"]
        ],
    }
  return payload


def build_session_view(
    session: GameSession,
    *,
    bot_payloads: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
  raw_state = json.loads(session.state.serialize())
  terminal = session.state.is_terminal()
  current_player = session.state.current_player()
  legal_actions = []
  if not terminal and current_player == session.config.human_seat:
    legal_actions = [
        normalize_action(
            action_id=int(action_id),
            label=session.state.action_to_string(int(action_id)),
            raw_state=raw_state,
        )
        for action_id in session.state.legal_actions()
    ]

  players = []
  bot_label_lookup = {
      payload["key"]: payload["label"] for payload in (bot_payloads or [])
  }
  for seat, player_state in enumerate(raw_state["players"]):
    controller = (
        "human"
        if seat == session.config.human_seat
        else bot_label_lookup.get(session.config.ai_specs[seat], session.config.ai_specs[seat])
    )
    players.append(
        _player_payload(
            seat=seat,
            player_state=player_state,
            human_seat=session.config.human_seat,
            controller=controller,
        )
    )

  control_by_name = {
      name: raw_state["control_owner"][index]
      for index, name in enumerate(catalog.CONTROL_SPACE_NAMES)
  }
  board_spaces = []
  for space in catalog.BOARD_SPACES:
    board_spaces.append(
        {
            **space,
            "occupants": raw_state["space_agent_counts"][space["index"]][: len(players)],
            "control_owner": (
                control_by_name.get(space["control_space"])
                if space["control_space"] is not None
                else None
            ),
        }
    )

  return {
      "session": {
          "id": session.session_id,
          "human_seat": session.config.human_seat,
          "ai_specs": list(session.config.ai_specs),
          "seed": session.config.seed,
      },
      "status": {
          "round": raw_state["round"],
          "phase": raw_state["phase"],
          "phase_label": catalog.PHASE_LABELS.get(raw_state["phase"], "Unknown"),
          "current_player": current_player,
          "terminal": terminal,
          "returns": session.state.returns() if terminal else None,
          "first_player": raw_state["first_player"],
          "pending_decision": raw_state["pending_decision"],
          "pending_decision_label": catalog.PENDING_DECISION_LABELS.get(
              raw_state["pending_decision"], "Unknown"
          ),
      },
      "board": {
          "conflict": catalog.card_payload(raw_state["current_conflict"]),
          "imperium_row": [
              catalog.card_payload(card_id) for card_id in raw_state["imperium_row"]
          ],
          "alliances": [
              {
                  "faction": faction["name"],
                  "owner": raw_state["alliance_owner"][index],
              }
              for index, faction in enumerate(catalog.FACTIONS)
          ],
          "controls": [
              {
                  "space": name,
                  "owner": raw_state["control_owner"][index],
              }
              for index, name in enumerate(catalog.CONTROL_SPACE_NAMES)
          ],
          "maker_bonus_spice": raw_state["maker_bonus_spice"],
          "spaces": board_spaces,
      },
      "players": players,
      "legal_actions": legal_actions,
      "move_log": [
          {
              "actor": entry.actor,
              "action_label": entry.action_label,
              "round": entry.round,
              "phase": entry.phase,
          }
          for entry in session.move_log
      ],
      "available_bots": bot_payloads or [],
  }
