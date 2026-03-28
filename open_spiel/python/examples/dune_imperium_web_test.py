"""Tests for the Dune: Imperium local web app."""

from __future__ import annotations

import json

from absl.testing import absltest
from absl.testing import parameterized
from fastapi.testclient import TestClient
import pyspiel

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib
from open_spiel.python.examples.dune_imperium_web import catalog
from open_spiel.python.examples.dune_imperium_web.app import create_app
from open_spiel.python.examples.dune_imperium_web.session import GameSession
from open_spiel.python.examples.dune_imperium_web.session import SessionConfig
from open_spiel.python.examples.dune_imperium_web.session import SessionStore
from open_spiel.python.examples.dune_imperium_web.ui_model import build_session_view
from open_spiel.python.examples.dune_imperium_web.ui_model import normalize_action


def _initial_raw_state() -> dict:
  game = pyspiel.load_game(dune_lib.build_game_string())
  state = game.new_initial_state()
  state.apply_action(state.chance_outcomes()[0][0])
  return json.loads(state.serialize())


class DuneImperiumWebTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.bot_registry = catalog.load_bot_registry(None)
    self.store = SessionStore(self.bot_registry)
    self.bot_payloads = self.store.available_bot_payloads()

  @parameterized.named_parameters(
      ("play_agent", "PlayAgent[hand=0,space=Hagga Basin]", "play_agent"),
      ("buy_reserve", "BuyArrakisLiaison", "buy_reserve"),
      ("choose_faction", "ChooseFaction[Emperor]", "choose_faction"),
      ("trash_card", "TrashHand[0:Dagger]", "trash_card"),
      ("combat_deploy", "CombatDeploy[2]", "combat_deploy"),
      ("simple_button", "Reveal", "simple_button"),
  )
  def test_normalize_action_maps_known_shapes(self, label: str, expected_kind: str):
    action = normalize_action(action_id=7, label=label, raw_state=_initial_raw_state())
    self.assertEqual(action["kind"], expected_kind)

  def test_build_session_view_exposes_private_human_state(self):
    session = self.store.create_session(
        human_seat=0,
        ai_specs=["human", "random", "ismcts-128"],
        seed=123,
    )
    view = build_session_view(session, bot_payloads=self.bot_payloads)
    self.assertEqual(view["status"]["current_player"], 0)
    self.assertLen(view["board"]["spaces"], 22)
    self.assertIn("private", view["players"][0])
    self.assertNotIn("private", view["players"][1])
    self.assertNotEmpty(view["legal_actions"])

  def test_auto_advance_stops_on_nonzero_human_seat(self):
    session = self.store.create_session(
        human_seat=1,
        ai_specs=["random", "human", "random"],
        seed=456,
    )
    view = build_session_view(session, bot_payloads=self.bot_payloads)
    self.assertTrue(view["status"]["terminal"] or view["status"]["current_player"] == 1)

  def test_reset_preserves_session_identity_and_config(self):
    session = self.store.create_session(
        human_seat=2,
        ai_specs=["random", "ismcts-128", "human"],
        seed=999,
    )
    reset = self.store.reset(session.session_id)
    self.assertEqual(reset.session_id, session.session_id)
    self.assertEqual(reset.config.seed, session.config.seed)
    self.assertEqual(reset.config.human_seat, session.config.human_seat)
    self.assertNotEmpty(reset.move_log)

  def test_terminal_view_reports_returns(self):
    game = pyspiel.load_game(dune_lib.build_game_string())
    state = game.new_initial_state()
    state.apply_action(state.chance_outcomes()[0][0])
    raw_state = json.loads(state.serialize())
    raw_state["phase"] = 4
    raw_state["current_player"] = -2
    raw_state["players"][0]["score"] = 11
    raw_state["players"][1]["score"] = 5
    raw_state["players"][2]["score"] = 3
    terminal_state = game.deserialize_state(json.dumps(raw_state))
    session = GameSession(
        session_id="terminal",
        config=SessionConfig(
            human_seat=0,
            ai_specs=("human", "random", "ismcts-128"),
            seed=1,
        ),
        game=game,
        state=terminal_state,
        bots=[None, None, None],
    )
    view = build_session_view(session, bot_payloads=self.bot_payloads)
    self.assertTrue(view["status"]["terminal"])
    self.assertLen(view["status"]["returns"], 3)
    self.assertGreater(view["status"]["returns"][0], view["status"]["returns"][1])

  def test_api_round_trip_returns_next_human_decision(self):
    client = TestClient(create_app())
    response = client.post(
        "/api/sessions",
        json={
            "human_seat": 0,
            "ai_specs": ["human", "random", "ismcts-128"],
            "seed": 123,
        },
    )
    self.assertEqual(response.status_code, 200)
    session = response.json()
    action_id = session["legal_actions"][0]["id"]
    action_response = client.post(
        f"/api/sessions/{session['session']['id']}/actions",
        json={"action_id": action_id},
    )
    self.assertEqual(action_response.status_code, 200)
    body = action_response.json()
    self.assertTrue(
        body["status"]["terminal"] or
        body["status"]["current_player"] == body["session"]["human_seat"]
    )
    self.assertGreaterEqual(len(body["move_log"]), 2)


if __name__ == "__main__":
  absltest.main()
