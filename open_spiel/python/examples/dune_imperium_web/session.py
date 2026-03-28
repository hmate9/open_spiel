"""Session management and agent integration for the Dune web app."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import threading
import uuid

import pyspiel

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib


BotLike = object


@dataclass(frozen=True)
class SessionConfig:
  human_seat: int
  ai_specs: tuple[str, ...]
  seed: int


@dataclass
class MoveLogEntry:
  actor: str
  action_label: str
  round: int
  phase: int


@dataclass
class GameSession:
  session_id: str
  config: SessionConfig
  game: pyspiel.Game
  state: pyspiel.State
  bots: list[BotLike | None]
  move_log: list[MoveLogEntry] = field(default_factory=list)


@lru_cache(maxsize=32)
def _load_checkpoint_cached(path: str, device_name: str):
  device = dune_lib.resolve_device(device_name)
  return dune_lib.load_checkpoint(path, device)


def _build_bot(
    spec: str,
    *,
    game: pyspiel.Game,
    player_id: int,
    seed: int,
) -> BotLike:
  if spec == "random":
    return pyspiel.make_uniform_random_bot(player_id, seed)
  if spec.startswith("rollout_ismcts:"):
    max_simulations = int(spec.split(":", 1)[1])
    return dune_lib.create_cpp_ismcts_bot(
        game=game,
        player_id=player_id,
        seed=seed,
        uct_c=5.0,
        max_simulations=max_simulations,
        max_world_samples=16,
        evaluator_type="rollout",
        rollout_count=1,
    )
  if spec.startswith("ismcts:"):
    max_simulations = int(spec.split(":", 1)[1])
    return dune_lib.create_cpp_ismcts_bot(
        game=game,
        player_id=player_id,
        seed=seed,
        uct_c=5.0,
        max_simulations=max_simulations,
        max_world_samples=16,
        evaluator_type="heuristic",
        rollout_count=1,
    )
  if spec.startswith("student:"):
    checkpoint_path = spec.split(":", 1)[1]
    model, _, _ = _load_checkpoint_cached(checkpoint_path, "auto")
    return dune_lib.StudentPolicyBot(
        player_id=player_id,
        model=model,
        device=dune_lib.resolve_device("auto"),
        temperature=0.0,
    )
  if spec.startswith("guided:"):
    checkpoint_spec, simulations_spec = spec.rsplit(":", 1)
    checkpoint_path = checkpoint_spec.split(":", 1)[1]
    max_simulations = int(simulations_spec)
    model, metadata, _ = _load_checkpoint_cached(checkpoint_path, "auto")
    return dune_lib.create_guided_ismcts_bot(
        game=game,
        player_id=player_id,
        model=model,
        metadata=metadata,
        device=dune_lib.resolve_device("auto"),
        seed=seed,
        uct_c=5.0,
        max_simulations=max_simulations,
        max_world_samples=16,
        cache_size=4096,
        child_selection_policy="puct",
    )
  raise ValueError(f"Unsupported bot spec: {spec}")


class SessionStore:
  """Owns local-only in-memory game sessions."""

  def __init__(self, bot_registry: dict[str, dict]):
    self._bot_registry = bot_registry
    self._sessions: dict[str, GameSession] = {}
    self._lock = threading.Lock()

  def available_bot_payloads(self) -> list[dict]:
    return sorted(
        [
        {
            "key": option["key"],
            "label": option["label"],
            "description": option["description"],
            "family": option["family"],
        }
        for option in self._bot_registry.values()
        ],
        key=lambda item: (item["family"], item["label"]),
    )

  def create_session(self, *, human_seat: int, ai_specs: list[str], seed: int) -> GameSession:
    config = SessionConfig(
        human_seat=human_seat,
        ai_specs=tuple(ai_specs),
        seed=seed,
    )
    session = self._new_session(config)
    with self._lock:
      self._sessions[session.session_id] = session
    return session

  def get(self, session_id: str) -> GameSession:
    try:
      return self._sessions[session_id]
    except KeyError as exc:
      raise KeyError(f"Unknown session id: {session_id}") from exc

  def apply_human_action(self, session_id: str, action_id: int) -> GameSession:
    with self._lock:
      session = self.get(session_id)
      current_player = session.state.current_player()
      if current_player != session.config.human_seat:
        raise ValueError("It is not the human player's turn.")
      legal_actions = session.state.legal_actions()
      if action_id not in legal_actions:
        raise ValueError("Action is not legal in the current state.")
      self._apply_action(
          session,
          actor=current_player,
          action=int(action_id),
          label=session.state.action_to_string(int(action_id)),
      )
      self._auto_advance(session)
      return session

  def reset(self, session_id: str) -> GameSession:
    with self._lock:
      existing = self.get(session_id)
      session = self._new_session(existing.config, session_id=session_id)
      self._sessions[session_id] = session
      return session

  def _new_session(
      self, config: SessionConfig, *, session_id: str | None = None
  ) -> GameSession:
    self._validate_config(config)
    game = pyspiel.load_game(dune_lib.build_game_string())
    state = game.new_initial_state()
    bots = self._instantiate_bots(game, config)
    for bot in bots:
      if bot is not None:
        bot.restart_at(state)
    session = GameSession(
        session_id=session_id or str(uuid.uuid4()),
        config=config,
        game=game,
        state=state,
        bots=bots,
    )
    self._auto_advance(session)
    return session

  def _validate_config(self, config: SessionConfig) -> None:
    if config.human_seat not in (0, 1, 2):
      raise ValueError("human_seat must be 0, 1, or 2.")
    if len(config.ai_specs) != dune_lib.DEFAULT_PLAYERS:
      raise ValueError("ai_specs must contain exactly 3 entries.")
    for seat, key in enumerate(config.ai_specs):
      if seat == config.human_seat:
        continue
      if key not in self._bot_registry:
        raise ValueError(f"Unsupported bot key for seat {seat}: {key}")

  def _instantiate_bots(
      self, game: pyspiel.Game, config: SessionConfig
  ) -> list[BotLike | None]:
    bots: list[BotLike | None] = [None] * dune_lib.DEFAULT_PLAYERS
    for player_id in range(dune_lib.DEFAULT_PLAYERS):
      if player_id == config.human_seat:
        continue
      bot_key = config.ai_specs[player_id]
      bot_spec = self._bot_registry[bot_key]["spec"]
      bots[player_id] = _build_bot(
          bot_spec,
          game=game,
          player_id=player_id,
          seed=config.seed + player_id * 1009,
      )
    return bots

  def _auto_advance(self, session: GameSession) -> None:
    while not session.state.is_terminal():
      if session.state.is_chance_node():
        action = int(session.state.chance_outcomes()[0][0])
        self._apply_action(session, actor=pyspiel.PlayerId.CHANCE, action=action, label="setup")
        continue

      current_player = session.state.current_player()
      if current_player == session.config.human_seat:
        return

      bot = session.bots[current_player]
      if bot is None:
        raise RuntimeError(f"No bot configured for AI seat {current_player}.")
      action = int(bot.step(session.state))
      label = session.state.action_to_string(action)
      self._apply_action(session, actor=current_player, action=action, label=label)

  def _apply_action(
      self,
      session: GameSession,
      *,
      actor: int,
      action: int,
      label: str,
  ) -> None:
    state_snapshot = json.loads(session.state.serialize())
    for player_id, bot in enumerate(session.bots):
      if bot is None or player_id == actor:
        continue
      bot.inform_action(session.state, actor, int(action))
    session.move_log.append(
        MoveLogEntry(
            actor=self._actor_label(session, actor),
            action_label=label,
            round=int(state_snapshot.get("round", 0)),
            phase=int(state_snapshot.get("phase", 0)),
        )
    )
    session.state.apply_action(int(action))
    if len(session.move_log) > 200:
      session.move_log = session.move_log[-200:]

  def _actor_label(self, session: GameSession, actor: int) -> str:
    if actor == pyspiel.PlayerId.CHANCE:
      return "Chance"
    if actor == session.config.human_seat:
      controller = "Human"
    else:
      controller = self._bot_registry[session.config.ai_specs[actor]]["label"]
    return f"P{actor} {controller}"
