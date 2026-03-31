# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate Dune: Imperium expert data from ISMCTS self-play."""

from __future__ import annotations

from concurrent import futures
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time

from absl import app
from absl import flags
from absl import logging
import numpy as np
import pyspiel
import torch

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib


FLAGS = flags.FLAGS

DATASET_VERSION = 3
VALUE_TARGET_STRATEGY_AUTO = "auto"
VALUE_TARGET_SOURCE_SEARCH_ROOT = "search_root"
VALUE_TARGET_SOURCE_TERMINAL_RETURN = "terminal_return"

flags.DEFINE_string(
    "output_dir",
    "/tmp/dune_imperium_ismcts",
    "Directory where compressed dataset shards are written.",
)
flags.DEFINE_integer("num_games", 100, "Number of self-play games to generate.")
flags.DEFINE_integer(
    "game_id_offset",
    0,
    "Value added to each recorded game_id. Useful when multiple self-play "
    "workers write separate shard directories for the same training round.",
)
flags.DEFINE_integer(
    "games_per_shard", 100, "Maximum number of games stored per dataset shard."
)
flags.DEFINE_integer("seed", 20260328, "Top-level random seed.")
flags.DEFINE_string(
    "return_mode",
    dune_lib.EXPERT_RETURN_MODE,
    "Dune terminal-return objective: final_vp, win_loss, or win_fast_vp.",
)
flags.DEFINE_float("uct_c", 5.0, "UCT exploration constant.")
flags.DEFINE_integer(
    "max_simulations", 512, "Number of ISMCTS simulations per decision."
)
flags.DEFINE_integer(
    "max_world_samples",
    16,
    "Maximum hidden-state resamples per search. Use -1 for unlimited.",
)
flags.DEFINE_integer(
    "rollout_count", 1, "Number of random rollout evaluations per search leaf."
)
flags.DEFINE_string(
    "evaluator_type",
    "heuristic",
    "Leaf evaluator backend: heuristic, rollout, or checkpoint.",
)
flags.DEFINE_string(
    "policy_checkpoint",
    "",
    "Optional distilled checkpoint used to guide Python ISMCTS search. "
    "Leave empty to use the default C++ random-rollout ISMCTS teacher.",
)
flags.DEFINE_string(
    "device",
    "auto",
    "Device used when loading a policy checkpoint for guided search.",
)
flags.DEFINE_string(
    "guided_backend",
    "auto",
    "Guided checkpoint backend: auto, cpp, or python.",
)
flags.DEFINE_string(
    "policy_torchscript",
    "",
    "Optional TorchScript export path for the native guided backend.",
)
flags.DEFINE_integer(
    "evaluator_cache_size",
    0,
    "Maximum number of serialized states cached by the native guided "
    "evaluator. Batched guided search is typically faster with this cache "
    "disabled on MPS.",
)
flags.DEFINE_integer(
    "guided_batch_size",
    1,
    "Inference batch size for the native guided evaluator.",
)
flags.DEFINE_integer(
    "guided_threads",
    0,
    "Inference worker threads for the native guided evaluator.",
)
flags.DEFINE_integer(
    "guided_cache_shards",
    1,
    "Cache shards for the native guided evaluator.",
)
flags.DEFINE_integer(
    "guided_batch_wait_us",
    0,
    "Maximum microseconds the native guided evaluator waits for an inference "
    "batch to fill before running the current batch.",
)
flags.DEFINE_integer(
    "concurrent_games",
    1,
    "Number of in-flight self-play games to run in one process. Values above 1 "
    "are intended for checkpoint-guided C++ search so multiple searches can "
    "share one native evaluator and form real inference batches.",
)
flags.DEFINE_enum(
    "guided_search_mode",
    "batched",
    ["legacy", "batched"],
    "Native guided search scheduler: legacy keeps one native bot per game, "
    "batched runs several guided root searches in one native batched pass.",
)
flags.DEFINE_string(
    "guided_child_selection_policy",
    "puct",
    "Tree policy for checkpoint-guided Python ISMCTS: puct or uct.",
)
flags.DEFINE_float(
    "progress_seconds",
    30.0,
    "Emit time-based progress logs at most once every N seconds. "
    "Use 0 or a negative value to disable mid-run progress logging.",
)
flags.DEFINE_string(
    "progress_path",
    "",
    "Optional JSON file updated after each completed game so an external "
    "orchestrator can aggregate centralized progress.",
)
flags.DEFINE_bool(
    "profile_dune",
    False,
    "Enable native Dune hotspot counters for this run.",
)
flags.DEFINE_enum(
    "value_target_strategy",
    VALUE_TARGET_STRATEGY_AUTO,
    [
        VALUE_TARGET_STRATEGY_AUTO,
        VALUE_TARGET_SOURCE_SEARCH_ROOT,
        VALUE_TARGET_SOURCE_TERMINAL_RETURN,
    ],
    "How to supervise the value head: auto picks native search-root targets "
    "for supported C++ ISMCTS paths and falls back to terminal returns.",
)


def _supports_search_root_value_targets(
    *,
    evaluator_type: str,
    guided_backend: str,
) -> bool:
  evaluator_type = evaluator_type.strip().lower()
  if evaluator_type == "checkpoint":
    return guided_backend == "cpp"
  return True


def resolve_value_target_source(
    *,
    evaluator_type: str,
    guided_backend: str,
) -> str:
  requested = FLAGS.value_target_strategy.strip().lower()
  supported = _supports_search_root_value_targets(
      evaluator_type=evaluator_type,
      guided_backend=guided_backend,
  )
  if requested == VALUE_TARGET_STRATEGY_AUTO:
    return (
        VALUE_TARGET_SOURCE_SEARCH_ROOT
        if supported
        else VALUE_TARGET_SOURCE_TERMINAL_RETURN
    )
  if requested == VALUE_TARGET_SOURCE_SEARCH_ROOT and not supported:
    raise ValueError(
        "--value_target_strategy=search_root requires a native C++ ISMCTS "
        "backend for the selected self-play configuration."
    )
  return requested


def resolve_guided_search_mode(
    *,
    evaluator_type: str,
    guided_backend: str,
    concurrent_games: int,
) -> str:
  requested = FLAGS.guided_search_mode.strip().lower()
  if requested not in ("legacy", "batched"):
    raise ValueError(
        f"Unsupported guided_search_mode={FLAGS.guided_search_mode!r}."
    )
  if (
      requested == "batched"
      and evaluator_type.strip().lower() == "checkpoint"
      and guided_backend == "cpp"
      and concurrent_games > 1
  ):
    return "batched"
  return "legacy"


class DatasetWriter:
  """Writes self-play decisions as compressed NumPy shards."""

  def __init__(
      self,
      output_dir: Path,
      num_actions: int,
      *,
      dataset_version: int,
      value_target_source: str,
  ):
    self._output_dir = output_dir
    self._num_actions = num_actions
    self._dataset_version = int(dataset_version)
    self._value_target_source = value_target_source
    self._output_dir.mkdir(parents=True, exist_ok=True)
    self._reset()
    self._shard_id = 0

  def _reset(self) -> None:
    self._feature_columns = {
        key: [] for key in dune_lib.FEATURE_KEYS
    }
    self._target_policy_actions = []
    self._target_policy_probs = []
    self._target_policy_lengths = []
    self._target_values = []
    self._players = []
    self._plys = []
    self._game_ids = []
    self._seats = []
    self._actions = []
    self._returns = []

  def add_record(
      self,
      *,
      features: dict[str, np.ndarray],
      target_policy_actions: np.ndarray,
      target_policy_probs: np.ndarray,
      target_value: float,
      player: int,
      ply: int,
      game_id: int,
      seat: int,
      action_taken: int,
      returns: np.ndarray,
  ) -> None:
    for key in dune_lib.FEATURE_KEYS:
      self._feature_columns[key].append(np.asarray(features[key]))
    self._target_policy_actions.append(
        target_policy_actions.astype(np.int16, copy=False)
    )
    self._target_policy_probs.append(
        target_policy_probs.astype(np.float16, copy=False)
    )
    self._target_policy_lengths.append(np.int16(target_policy_actions.shape[0]))
    self._target_values.append(np.float32(target_value))
    self._players.append(np.int16(player))
    self._plys.append(np.int16(ply))
    self._game_ids.append(np.int32(game_id))
    self._seats.append(np.int8(seat))
    self._actions.append(np.int16(action_taken))
    self._returns.append(returns.astype(np.float32, copy=False))

  @property
  def num_records(self) -> int:
    return len(self._feature_columns["global_scalars"])

  @property
  def output_dir(self) -> Path:
    return self._output_dir

  def flush(self) -> int:
    if not self._feature_columns["global_scalars"]:
      return 0
    shard_path = self._output_dir / f"shard_{self._shard_id:05d}.npz"
    num_records = self.num_records
    max_policy_width = max(int(length) for length in self._target_policy_lengths)
    target_policy_actions = np.zeros(
        (num_records, max_policy_width), dtype=np.int16
    )
    target_policy_probs = np.zeros(
        (num_records, max_policy_width), dtype=np.float16
    )
    for row, (actions, probs, length) in enumerate(
        zip(
            self._target_policy_actions,
            self._target_policy_probs,
            self._target_policy_lengths,
            strict=True,
        )
    ):
      width = int(length)
      target_policy_actions[row, :width] = actions
      target_policy_probs[row, :width] = probs
    shard_payload = {
        "policy_actions": target_policy_actions,
        "policy_probs": target_policy_probs,
        "policy_lengths": np.asarray(self._target_policy_lengths, dtype=np.int16),
        "target_value": np.asarray(self._target_values, dtype=np.float32),
        "player": np.asarray(self._players, dtype=np.int16),
        "ply": np.asarray(self._plys, dtype=np.int16),
        "game_id": np.asarray(self._game_ids, dtype=np.int32),
        "seat": np.asarray(self._seats, dtype=np.int8),
        "action_taken": np.asarray(self._actions, dtype=np.int16),
        "returns": np.stack(self._returns),
        "num_actions": np.asarray([self._num_actions], dtype=np.int32),
        "dataset_version": np.asarray([self._dataset_version], dtype=np.int32),
        "value_target_source": np.asarray([self._value_target_source]),
    }
    for key in dune_lib.FEATURE_KEYS:
      shard_payload[key] = np.stack(self._feature_columns[key])
    np.savez_compressed(shard_path, **shard_payload)
    written = self.num_records
    self._shard_id += 1
    self._reset()
    return written

  def add_game_records(self, records: list[dict[str, object]]) -> None:
    for record in records:
      self.add_record(**record)


@dataclass(slots=True)
class DecisionRecord:
  """Compact per-decision payload kept in memory until game end."""

  features: dict[str, np.ndarray]
  target_policy_actions: np.ndarray
  target_policy_probs: np.ndarray
  player: int
  ply: int
  seat: int
  action_taken: int
  target_value: float | None = None


@dataclass(slots=True)
class ActiveSelfPlayGame:
  """Mutable state for one in-flight self-play game."""

  state: pyspiel.State
  rng: np.random.Generator
  game_id: int
  decision_records: list[DecisionRecord]
  decisions: int = 0


def append_game_records(
    writer: DatasetWriter,
    *,
    decisions: list[DecisionRecord],
    game_id: int,
    returns: np.ndarray,
) -> None:
  """Appends one game's finalized decisions to a dataset writer."""
  for decision in decisions:
    target_value = (
        float(decision.target_value)
        if decision.target_value is not None
        else float(returns[decision.player])
    )
    writer.add_record(
        features=decision.features,
        target_policy_actions=decision.target_policy_actions,
        target_policy_probs=decision.target_policy_probs,
        target_value=target_value,
        player=decision.player,
        ply=decision.ply,
        game_id=game_id,
        seat=decision.seat,
        action_taken=decision.action_taken,
        returns=returns,
    )


class ProgressReporter:
  """Throttles coarse-grained progress logs during long self-play runs."""

  def __init__(self, interval_seconds: float, start_time: float):
    self._interval_seconds = float(interval_seconds)
    self._start_time = float(start_time)
    self._last_log_time = self._start_time

  def _enabled(self) -> bool:
    return self._interval_seconds > 0.0

  def _should_log(self, now: float) -> bool:
    return self._enabled() and (now - self._last_log_time) >= self._interval_seconds

  def maybe_log_in_game(
      self,
      *,
      game_id: int,
      game_decisions: int,
      completed_games: int,
      completed_decisions: int,
      total_returns: np.ndarray,
  ) -> None:
    now = time.perf_counter()
    if not self._should_log(now):
      return
    elapsed = max(now - self._start_time, 1e-9)
    avg_returns = (
        np.round(total_returns / float(completed_games), 3).tolist()
        if completed_games > 0
        else []
    )
    logging.info(
        "In progress: completed_games=%d current_game=%d current_game_decisions=%d "
        "total_decisions=%d Games/s=%.2f Decisions/s=%.2f Avg returns=%s",
        completed_games,
        game_id + 1,
        game_decisions,
        completed_decisions + game_decisions,
        completed_games / elapsed,
        (completed_decisions + game_decisions) / elapsed,
        avg_returns,
    )
    self._last_log_time = now

  def maybe_log_completed(
      self,
      *,
      total_games: int,
      total_decisions: int,
      total_returns: np.ndarray,
  ) -> None:
    now = time.perf_counter()
    if not self._should_log(now):
      return
    elapsed = max(now - self._start_time, 1e-9)
    logging.info(
        "Games=%d Decisions=%d Games/s=%.2f Decisions/s=%.2f Avg returns=%s",
        total_games,
        total_decisions,
        total_games / elapsed,
        total_decisions / elapsed,
        np.round(total_returns / float(total_games), 3).tolist(),
    )
    self._last_log_time = now


class ProgressStateWriter:
  """Writes coarse worker progress to disk for centralized monitoring."""

  def __init__(
      self,
      progress_path: str,
      *,
      assigned_games: int,
      game_id_offset: int,
  ):
    self._progress_path = Path(progress_path) if progress_path else None
    self._assigned_games = int(assigned_games)
    self._game_id_offset = int(game_id_offset)

  def write(
      self,
      *,
      completed_games: int,
      total_decisions: int,
      total_returns: np.ndarray,
      finished: bool,
  ) -> None:
    if self._progress_path is None:
      return
    avg_returns = (
        np.round(total_returns / float(completed_games), 3).tolist()
        if completed_games > 0
        else []
    )
    payload = {
        "assigned_games": self._assigned_games,
        "average_returns": avg_returns,
        "completed_games": int(completed_games),
        "finished": bool(finished),
        "game_id_offset": self._game_id_offset,
        "timestamp_unix": time.time(),
        "total_decisions": int(total_decisions),
    }
    self._progress_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = self._progress_path.with_suffix(self._progress_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temp_path.replace(self._progress_path)


def create_ismcts_bots(
    game: pyspiel.Game,
    seed: int,
    model: dune_lib.DuneStructuredPolicyNet | None = None,
    metadata: dune_lib.CheckpointMetadata | None = None,
    device=None,
    native_evaluator=None,
    native_torchscript_path: str = "",
) -> tuple[list[pyspiel.Bot], str, object | None, str]:
  bots = []
  evaluator_type = FLAGS.evaluator_type.strip().lower()
  if evaluator_type == "checkpoint":
    if device is None:
      raise ValueError("--evaluator_type=checkpoint requires --policy_checkpoint.")
    resolved_backend = dune_lib.resolve_guided_backend(FLAGS.guided_backend)
    if resolved_backend == "cpp":
      torchscript_path = str(native_torchscript_path)
      evaluator = native_evaluator
      if evaluator is None:
        torchscript_path = str(
            dune_lib.ensure_torchscript_checkpoint(
                FLAGS.policy_checkpoint,
                FLAGS.policy_torchscript,
                device=torch.device("cpu"),
            )
        )
        evaluator = dune_lib.create_native_guided_evaluator(
            game=game,
            torchscript_path=torchscript_path,
            device=str(device),
            batch_size=FLAGS.guided_batch_size,
            threads=FLAGS.guided_threads,
            cache_size=FLAGS.evaluator_cache_size,
            cache_shards=FLAGS.guided_cache_shards,
            batch_wait_us=dune_lib.resolve_guided_batch_wait_us(
                device, FLAGS.guided_batch_wait_us
            ),
        )
      for player_id in range(dune_lib.DEFAULT_PLAYERS):
        bots.append(
            dune_lib.create_native_guided_ismcts_bot(
                evaluator=evaluator,
                player_id=player_id,
                seed=seed,
                uct_c=FLAGS.uct_c,
                max_simulations=FLAGS.max_simulations,
              max_world_samples=FLAGS.max_world_samples,
              child_selection_policy=FLAGS.guided_child_selection_policy,
          )
        )
      return bots, resolved_backend, evaluator, torchscript_path
    if model is None or metadata is None:
      raise ValueError("--evaluator_type=checkpoint requires --policy_checkpoint.")
    for player_id in range(dune_lib.DEFAULT_PLAYERS):
      bots.append(
          dune_lib.create_guided_ismcts_bot(
              game=game,
              player_id=player_id,
              model=model,
              metadata=metadata,
              device=device,
              seed=seed,
              uct_c=FLAGS.uct_c,
              max_simulations=FLAGS.max_simulations,
              max_world_samples=FLAGS.max_world_samples,
              cache_size=FLAGS.evaluator_cache_size,
              child_selection_policy=FLAGS.guided_child_selection_policy,
          )
      )
    return bots, resolved_backend, None, ""
  if model is not None and metadata is not None and device is not None:
    logging.warning(
        "Ignoring --policy_checkpoint because evaluator_type=%s.", evaluator_type
    )
  for player_id in range(dune_lib.DEFAULT_PLAYERS):
    bots.append(
        dune_lib.create_cpp_ismcts_bot(
            game=game,
            player_id=player_id,
            seed=seed,
            uct_c=FLAGS.uct_c,
            max_simulations=FLAGS.max_simulations,
            max_world_samples=FLAGS.max_world_samples,
            evaluator_type=evaluator_type,
            rollout_count=FLAGS.rollout_count,
        )
    )
  return bots, "", None, ""


def collect_game_records(
    game: pyspiel.Game,
    bots: list[pyspiel.Bot],
    rng: np.random.Generator,
    game_id: int,
    value_target_source: str,
    progress_reporter: ProgressReporter | None = None,
    completed_games: int = 0,
    completed_decisions: int = 0,
    total_returns: np.ndarray | None = None,
) -> tuple[int, np.ndarray, list[DecisionRecord]]:
  """Runs one self-play game and returns finalized decision payloads."""
  state = game.new_initial_state()
  for bot in bots:
    bot.restart_at(state)

  decisions = []
  ply = 0
  use_search_root_targets = (
      value_target_source == VALUE_TARGET_SOURCE_SEARCH_ROOT
  )
  if use_search_root_targets:
    for bot in bots:
      if not hasattr(bot, "step_with_policy_value"):
        raise ValueError(
            "Resolved search_root value targets, but the active bot does not "
            "support step_with_policy_value()."
        )

  while not state.is_terminal():
    if state.is_chance_node():
      outcomes, probs = zip(*state.chance_outcomes())
      action = int(rng.choice(outcomes, p=probs))
      for bot in bots:
        bot.inform_action(state, pyspiel.PlayerId.CHANCE, action)
      state.apply_action(action)
      continue

    current_player = state.current_player()
    features = dune_lib.structured_features(state, current_player)
    bot = bots[current_player]
    target_value = None
    if use_search_root_targets:
      policy, action, target_value = bot.step_with_policy_value(state)
      target_value = float(target_value)
    else:
      policy, action = bot.step_with_policy(state)
    policy_actions, policy_probs = dune_lib.sparse_policy_arrays(policy)
    decisions.append(
        DecisionRecord(
            features=features,
            target_policy_actions=policy_actions,
            target_policy_probs=policy_probs,
            player=current_player,
            ply=ply,
            seat=current_player,
            action_taken=int(action),
            target_value=target_value,
        )
    )
    for player_id, bot in enumerate(bots):
      if player_id != current_player:
        bot.inform_action(state, current_player, int(action))
    state.apply_action(int(action))
    ply += 1
    if progress_reporter is not None and total_returns is not None:
      progress_reporter.maybe_log_in_game(
          game_id=game_id,
          game_decisions=ply,
          completed_games=completed_games,
          completed_decisions=completed_decisions,
          total_returns=total_returns,
      )
  returns = np.asarray(state.returns(), dtype=np.float32)
  return ply, returns, decisions


def play_one_game(
    game: pyspiel.Game,
    bots: list[pyspiel.Bot],
    rng: np.random.Generator,
    game_id: int,
    writer: DatasetWriter,
    value_target_source: str,
    progress_reporter: ProgressReporter | None = None,
    completed_games: int = 0,
    completed_decisions: int = 0,
    total_returns: np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
  """Runs one self-play game and appends all player decisions."""
  decision_count, returns, decisions = collect_game_records(
      game,
      bots,
      rng,
      game_id,
      value_target_source,
      progress_reporter=progress_reporter,
      completed_games=completed_games,
      completed_decisions=completed_decisions,
      total_returns=total_returns,
  )
  append_game_records(
      writer,
      decisions=decisions,
      game_id=game_id,
      returns=returns,
  )
  return decision_count, returns


def play_one_game_with_shared_native_evaluator(
    *,
    game: pyspiel.Game,
    evaluator,
    guided_device: torch.device,
    torchscript_path: str,
    seed: int,
    game_id: int,
    value_target_source: str,
) -> tuple[int, np.ndarray, list[DecisionRecord]]:
  """Runs one native guided game using a shared evaluator instance."""
  bots, _, _, _ = create_ismcts_bots(
      game,
      seed,
      device=guided_device,
      native_evaluator=evaluator,
      native_torchscript_path=torchscript_path,
  )
  return collect_game_records(
      game,
      bots,
      np.random.default_rng(seed),
      game_id,
      value_target_source,
  )


def _new_active_selfplay_game(game: pyspiel.Game, game_index: int) -> ActiveSelfPlayGame:
  seed = FLAGS.seed + game_index * 100003
  return ActiveSelfPlayGame(
      state=game.new_initial_state(),
      rng=np.random.default_rng(seed),
      game_id=FLAGS.game_id_offset + game_index,
      decision_records=[],
  )


def run_batched_native_guided_selfplay(
    *,
    game: pyspiel.Game,
    writer: DatasetWriter,
    guided_evaluator,
    value_target_source: str,
    progress_reporter: ProgressReporter,
    progress_state_writer: ProgressStateWriter,
    start_time: float,
) -> tuple[int, np.ndarray]:
  """Runs native guided self-play with an explicit batched search scheduler."""
  max_active_games = min(max(1, FLAGS.concurrent_games), FLAGS.num_games)
  completed_games = 0
  total_decisions = 0
  total_returns = np.zeros(game.num_players(), dtype=np.float64)
  next_game_index = 0
  active_games: list[ActiveSelfPlayGame] = []

  while len(active_games) < max_active_games and next_game_index < FLAGS.num_games:
    active_games.append(_new_active_selfplay_game(game, next_game_index))
    next_game_index += 1

  while active_games:
    ready_games: list[ActiveSelfPlayGame] = []
    surviving_games: list[ActiveSelfPlayGame] = []
    for active_game in active_games:
      while True:
        if active_game.state.is_terminal():
          returns = np.asarray(active_game.state.returns(), dtype=np.float32)
          append_game_records(
              writer,
              decisions=active_game.decision_records,
              game_id=active_game.game_id,
              returns=returns,
          )
          completed_games += 1
          total_decisions += active_game.decisions
          total_returns += returns
          progress_state_writer.write(
              completed_games=completed_games,
              total_decisions=total_decisions,
              total_returns=total_returns,
              finished=False,
          )
          if completed_games % FLAGS.games_per_shard == 0:
            written = writer.flush()
            logging.info(
                "Wrote shard %d with %d records",
                (completed_games // FLAGS.games_per_shard) - 1,
                written,
            )
          log_completed_progress(
              completed_games=completed_games,
              total_decisions=total_decisions,
              total_returns=total_returns,
              start_time=start_time,
              progress_reporter=progress_reporter,
          )
          break
        if active_game.state.is_chance_node():
          outcomes, probs = zip(*active_game.state.chance_outcomes())
          action = int(active_game.rng.choice(outcomes, p=probs))
          active_game.state.apply_action(action)
          continue
        ready_games.append(active_game)
        surviving_games.append(active_game)
        break

    active_games = surviving_games
    while len(active_games) < max_active_games and next_game_index < FLAGS.num_games:
      active_games.append(_new_active_selfplay_game(game, next_game_index))
      next_game_index += 1
    if not ready_games:
      continue

    batched_states = [active_game.state for active_game in ready_games]
    decision_seeds = [
        int(active_game.rng.integers(0, np.iinfo(np.int32).max, dtype=np.int64))
        for active_game in ready_games
    ]
    current_players = [active_game.state.current_player() for active_game in ready_games]
    feature_rows = [
        dune_lib.structured_features(active_game.state, current_player)
        for active_game, current_player in zip(
            ready_games, current_players, strict=True
        )
    ]
    batched_results = dune_lib.batched_native_guided_step_with_policy_value(
        states=batched_states,
        evaluator=guided_evaluator,
        seeds=decision_seeds,
        uct_c=FLAGS.uct_c,
        max_simulations=FLAGS.max_simulations,
        max_world_samples=FLAGS.max_world_samples,
        child_selection_policy=FLAGS.guided_child_selection_policy,
    )
    for active_game, current_player, features, result in zip(
        ready_games, current_players, feature_rows, batched_results, strict=True
    ):
      policy, action, root_value, _root_value_count = result
      policy_actions, policy_probs = dune_lib.sparse_policy_arrays(policy)
      active_game.decision_records.append(
          DecisionRecord(
              features=features,
              target_policy_actions=policy_actions,
              target_policy_probs=policy_probs,
              player=current_player,
              ply=active_game.decisions,
              seat=current_player,
              action_taken=int(action),
              target_value=(
                  float(root_value)
                  if value_target_source == VALUE_TARGET_SOURCE_SEARCH_ROOT
                  else None
              ),
          )
      )
      active_game.state.apply_action(int(action))
      active_game.decisions += 1

  return total_decisions, total_returns


class ConcurrentProgressTracker:
  """Aggregates worker progress without serializing dataset payloads."""

  def __init__(
      self,
      *,
      num_players: int,
      progress_reporter: ProgressReporter,
      progress_state_writer: ProgressStateWriter,
      start_time: float,
  ):
    self._progress_reporter = progress_reporter
    self._progress_state_writer = progress_state_writer
    self._start_time = start_time
    self._lock = threading.Lock()
    self._completed_games = 0
    self._total_decisions = 0
    self._total_returns = np.zeros(num_players, dtype=np.float64)

  def record_completed_game(
      self,
      *,
      decisions: int,
      returns: np.ndarray,
  ) -> None:
    with self._lock:
      self._completed_games += 1
      self._total_decisions += decisions
      self._total_returns += returns
      self._progress_state_writer.write(
          completed_games=self._completed_games,
          total_decisions=self._total_decisions,
          total_returns=self._total_returns,
          finished=False,
      )
      log_completed_progress(
          completed_games=self._completed_games,
          total_decisions=self._total_decisions,
          total_returns=self._total_returns,
          start_time=self._start_time,
          progress_reporter=self._progress_reporter,
      )

  def totals(self) -> tuple[int, np.ndarray]:
    with self._lock:
      return self._total_decisions, self._total_returns.copy()


def run_native_guided_selfplay_worker(
    *,
    worker_index: int,
    game: pyspiel.Game,
    evaluator,
    guided_device: torch.device,
    torchscript_path: str,
    output_dir: Path,
    game_indices: list[int],
    progress_tracker: ConcurrentProgressTracker,
    value_target_source: str,
) -> None:
  """Processes one worker's assigned games while writing local shards."""
  worker_output_dir = output_dir / f"thread_{worker_index:02d}"
  writer = DatasetWriter(
      output_dir=worker_output_dir,
      num_actions=game.num_distinct_actions(),
      dataset_version=DATASET_VERSION,
      value_target_source=value_target_source,
  )
  local_games = 0
  for game_index in game_indices:
    seed = FLAGS.seed + game_index * 100003
    game_id = FLAGS.game_id_offset + game_index
    decision_count, returns, decisions = play_one_game_with_shared_native_evaluator(
        game=game,
        evaluator=evaluator,
        guided_device=guided_device,
        torchscript_path=torchscript_path,
        seed=seed,
        game_id=game_id,
        value_target_source=value_target_source,
    )
    append_game_records(
        writer,
        decisions=decisions,
        game_id=game_id,
        returns=returns,
    )
    local_games += 1
    if local_games % FLAGS.games_per_shard == 0:
      written = writer.flush()
      logging.info(
          "Worker %02d wrote shard %d with %d records",
          worker_index,
          (local_games // FLAGS.games_per_shard) - 1,
          written,
      )
    progress_tracker.record_completed_game(
        decisions=decision_count,
        returns=returns,
    )
  written = writer.flush()
  if written:
    logging.info(
        "Worker %02d wrote final shard with %d records",
        worker_index,
        written,
    )


def log_completed_progress(
    *,
    completed_games: int,
    total_decisions: int,
    total_returns: np.ndarray,
    start_time: float,
    progress_reporter: ProgressReporter,
) -> None:
  if completed_games % max(1, FLAGS.games_per_shard // 2) == 0:
    elapsed = max(time.perf_counter() - start_time, 1e-9)
    logging.info(
        "Games=%d Decisions=%d Games/s=%.2f Decisions/s=%.2f Avg returns=%s",
        completed_games,
        total_decisions,
        completed_games / elapsed,
        total_decisions / elapsed,
        np.round(total_returns / float(completed_games), 3).tolist(),
    )
  else:
    progress_reporter.maybe_log_completed(
        total_games=completed_games,
        total_decisions=total_decisions,
        total_returns=total_returns,
    )


def run_concurrent_native_guided_selfplay(
    *,
    game: pyspiel.Game,
    writer: DatasetWriter,
    guided_device: torch.device,
    guided_evaluator,
    torchscript_path: str,
    value_target_source: str,
    progress_reporter: ProgressReporter,
    progress_state_writer: ProgressStateWriter,
    start_time: float,
) -> tuple[int, np.ndarray]:
  """Runs native guided self-play with several in-flight games per process."""
  max_workers = min(max(1, FLAGS.concurrent_games), FLAGS.num_games)
  progress_tracker = ConcurrentProgressTracker(
      num_players=game.num_players(),
      progress_reporter=progress_reporter,
      progress_state_writer=progress_state_writer,
      start_time=start_time,
  )

  with futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
    worker_futures = []
    for worker_index in range(max_workers):
      game_indices = list(range(worker_index, FLAGS.num_games, max_workers))
      if not game_indices:
        continue
      worker_futures.append(
          executor.submit(
              run_native_guided_selfplay_worker,
              worker_index=worker_index,
              game=game,
              evaluator=guided_evaluator,
              guided_device=guided_device,
              torchscript_path=torchscript_path,
              output_dir=writer.output_dir,
              game_indices=game_indices,
              progress_tracker=progress_tracker,
              value_target_source=value_target_source,
          )
      )
    for future in futures.as_completed(worker_futures):
      future.result()

  return progress_tracker.totals()


def main(argv: list[str]) -> None:
  del argv
  if FLAGS.evaluator_type.strip().lower() == "checkpoint" and not FLAGS.policy_checkpoint:
    raise ValueError("--evaluator_type=checkpoint requires --policy_checkpoint.")
  output_dir = Path(FLAGS.output_dir)
  game_string = dune_lib.build_game_string(return_mode=FLAGS.return_mode)
  game = pyspiel.load_game(game_string)
  guided_device = None
  guided_model = None
  guided_metadata = None
  guided_backend = ""
  guided_search_mode = "legacy"
  guided_evaluator = None
  torchscript_path = ""
  effective_concurrent_games = max(1, FLAGS.concurrent_games)
  resolved_guided_batch_wait_us = int(FLAGS.guided_batch_wait_us)
  resolved_guided_threads = int(FLAGS.guided_threads)
  resolved_evaluator_cache_size = int(FLAGS.evaluator_cache_size)
  value_target_source = VALUE_TARGET_SOURCE_TERMINAL_RETURN
  if FLAGS.evaluator_type.strip().lower() == "checkpoint":
    guided_device = dune_lib.resolve_device(FLAGS.device)
    resolved_guided_batch_wait_us = dune_lib.resolve_guided_batch_wait_us(
        guided_device, FLAGS.guided_batch_wait_us
    )
    guided_backend = dune_lib.resolve_guided_backend(FLAGS.guided_backend)
    if guided_backend == "python":
      guided_model, guided_metadata, _ = dune_lib.load_checkpoint(
          FLAGS.policy_checkpoint, guided_device
      )
    else:
      torchscript_path = str(
          dune_lib.ensure_torchscript_checkpoint(
              FLAGS.policy_checkpoint,
              FLAGS.policy_torchscript,
              device=torch.device("cpu"),
          )
      )
    if effective_concurrent_games > 1 and guided_backend != "cpp":
      logging.warning(
          "--concurrent_games=%d requires the native guided backend; using 1.",
          effective_concurrent_games,
      )
      effective_concurrent_games = 1
  elif effective_concurrent_games > 1:
    logging.warning(
        "--concurrent_games=%d is only applied to checkpoint-guided native "
        "self-play; using 1.",
        effective_concurrent_games,
    )
    effective_concurrent_games = 1
  guided_search_mode = resolve_guided_search_mode(
      evaluator_type=FLAGS.evaluator_type,
      guided_backend=guided_backend,
      concurrent_games=effective_concurrent_games,
  )
  if (
      FLAGS.evaluator_type.strip().lower() == "checkpoint"
      and guided_backend == "cpp"
      and guided_search_mode == "batched"
      and guided_device is not None
      and guided_device.type in ("cuda", "mps")
      and resolved_evaluator_cache_size > 0
  ):
    logging.warning(
        "Disabling native evaluator cache for batched guided search on %s; "
        "--evaluator_cache_size=%d is currently unstable on this path.",
        guided_device.type,
        resolved_evaluator_cache_size,
    )
    resolved_evaluator_cache_size = 0
  if (
      FLAGS.evaluator_type.strip().lower() == "checkpoint"
      and guided_backend == "cpp"
      and guided_search_mode == "batched"
      and guided_device is not None
      and guided_device.type == "cuda"
      and resolved_guided_threads > 0
  ):
    logging.warning(
        "Disabling native evaluator worker threads for batched guided search "
        "on cuda; --guided_threads=%d is currently unstable on this path.",
        resolved_guided_threads,
    )
    resolved_guided_threads = 0
  if (
      FLAGS.evaluator_type.strip().lower() == "checkpoint"
      and guided_backend == "cpp"
  ):
    guided_evaluator = dune_lib.create_native_guided_evaluator(
        game=game,
        torchscript_path=torchscript_path,
        device=str(guided_device),
        batch_size=FLAGS.guided_batch_size,
        threads=resolved_guided_threads,
        cache_size=resolved_evaluator_cache_size,
        cache_shards=FLAGS.guided_cache_shards,
        batch_wait_us=resolved_guided_batch_wait_us,
    )
  value_target_source = resolve_value_target_source(
      evaluator_type=FLAGS.evaluator_type,
      guided_backend=guided_backend,
  )
  writer = DatasetWriter(
      output_dir=output_dir,
      num_actions=game.num_distinct_actions(),
      dataset_version=DATASET_VERSION,
      value_target_source=value_target_source,
  )
  feature_spec = dune_lib.structured_feature_spec()

  metadata = {
      "game_string": game_string,
      "leader_slugs": list(dune_lib.DEFAULT_LEADER_SLUGS),
      "players": dune_lib.DEFAULT_PLAYERS,
      "return_mode": FLAGS.return_mode,
      "uct_c": FLAGS.uct_c,
      "max_simulations": FLAGS.max_simulations,
      "max_world_samples": FLAGS.max_world_samples,
      "rollout_count": FLAGS.rollout_count,
      "evaluator_type": FLAGS.evaluator_type,
      "seed": FLAGS.seed,
      "game_id_offset": FLAGS.game_id_offset,
      "num_actions": game.num_distinct_actions(),
      "policy_checkpoint": FLAGS.policy_checkpoint,
      "policy_torchscript": "",
      "guided_backend_requested": FLAGS.guided_backend,
      "guided_backend_resolved": "",
      "guided_search_mode_requested": FLAGS.guided_search_mode,
      "guided_search_mode_resolved": guided_search_mode,
      "guided_child_selection_policy": FLAGS.guided_child_selection_policy,
      "guided_batch_size": FLAGS.guided_batch_size,
      "guided_batch_wait_us": resolved_guided_batch_wait_us,
      "guided_threads": resolved_guided_threads,
      "guided_evaluator_cache_size": resolved_evaluator_cache_size,
      "concurrent_games": effective_concurrent_games,
      "dataset_version": DATASET_VERSION,
      "model_arch": dune_lib.MODEL_ARCH,
      "feature_spec": feature_spec,
      "value_target_source": value_target_source,
      "value_target_strategy_requested": FLAGS.value_target_strategy,
      "value_target_strategy_resolved": value_target_source,
      "search_backend": {
          "heuristic": "cpp_ismcts_heuristic",
          "rollout": "cpp_ismcts_random_rollout",
          "checkpoint": "guided_ismcts_pending",
      }[FLAGS.evaluator_type.strip().lower()],
  }

  rng = np.random.default_rng(FLAGS.seed)
  bots = []
  if effective_concurrent_games == 1:
    bots, guided_backend, guided_evaluator, torchscript_path = create_ismcts_bots(
        game,
        FLAGS.seed,
        model=guided_model,
        metadata=guided_metadata,
        device=guided_device,
        native_evaluator=guided_evaluator,
        native_torchscript_path=torchscript_path,
    )
  dune_lib.set_dune_perf_enabled(FLAGS.profile_dune)
  dune_lib.reset_dune_perf_stats()
  if FLAGS.evaluator_type.strip().lower() == "checkpoint":
    metadata["guided_backend_resolved"] = guided_backend
    metadata["policy_torchscript"] = torchscript_path
    metadata["search_backend"] = {
        "cpp": (
            "cpp_batched_guided_ismcts"
            if guided_search_mode == "batched"
            else "cpp_ismcts_policy_guided"
        ),
        "python": "python_ismcts_policy_guided",
    }[guided_backend]
    logging.info(
        "Resolved guided self-play config: backend=%s search_mode=%s "
        "batch_size=%d batch_wait_us=%d threads=%d concurrent_games=%d "
        "cache_size=%d cache_shards=%d",
        guided_backend,
        guided_search_mode,
        FLAGS.guided_batch_size,
        resolved_guided_batch_wait_us,
        resolved_guided_threads,
        effective_concurrent_games,
        resolved_evaluator_cache_size,
        FLAGS.guided_cache_shards,
    )
    if guided_search_mode == "batched" and resolved_evaluator_cache_size > 0:
      logging.warning(
          "Batched guided search is typically faster with "
          "--evaluator_cache_size=0; cache_size=%d may reduce throughput.",
          resolved_evaluator_cache_size,
      )
  (output_dir / "metadata.json").write_text(
      json.dumps(metadata, indent=2, sort_keys=True) + "\n"
  )
  total_decisions = 0
  total_returns = np.zeros(game.num_players(), dtype=np.float64)
  start_time = time.perf_counter()
  progress_reporter = ProgressReporter(FLAGS.progress_seconds, start_time)
  progress_state_writer = ProgressStateWriter(
      FLAGS.progress_path,
      assigned_games=FLAGS.num_games,
      game_id_offset=FLAGS.game_id_offset,
  )
  progress_state_writer.write(
      completed_games=0,
      total_decisions=0,
      total_returns=total_returns,
      finished=False,
  )

  if effective_concurrent_games > 1:
    if guided_search_mode == "batched":
      total_decisions, total_returns = run_batched_native_guided_selfplay(
          game=game,
          writer=writer,
          guided_evaluator=guided_evaluator,
          value_target_source=value_target_source,
          progress_reporter=progress_reporter,
          progress_state_writer=progress_state_writer,
          start_time=start_time,
      )
    else:
      total_decisions, total_returns = run_concurrent_native_guided_selfplay(
          game=game,
          writer=writer,
          guided_device=guided_device,
          guided_evaluator=guided_evaluator,
          torchscript_path=torchscript_path,
          value_target_source=value_target_source,
          progress_reporter=progress_reporter,
          progress_state_writer=progress_state_writer,
          start_time=start_time,
      )
  else:
    for game_index in range(FLAGS.num_games):
      decisions, returns = play_one_game(
          game,
          bots,
          rng,
          FLAGS.game_id_offset + game_index,
          writer,
          value_target_source,
          progress_reporter=progress_reporter,
          completed_games=game_index,
          completed_decisions=total_decisions,
          total_returns=total_returns,
      )
      total_decisions += decisions
      total_returns += returns
      progress_state_writer.write(
          completed_games=game_index + 1,
          total_decisions=total_decisions,
          total_returns=total_returns,
          finished=False,
      )

      if (game_index + 1) % FLAGS.games_per_shard == 0:
        written = writer.flush()
        logging.info(
            "Wrote shard %d with %d records",
            game_index // FLAGS.games_per_shard,
            written,
        )

      log_completed_progress(
          completed_games=game_index + 1,
          total_decisions=total_decisions,
          total_returns=total_returns,
          start_time=start_time,
          progress_reporter=progress_reporter,
      )

  written = writer.flush()
  if written:
    logging.info("Wrote final shard with %d records", written)

  elapsed = max(time.perf_counter() - start_time, 1e-9)
  progress_state_writer.write(
      completed_games=FLAGS.num_games,
      total_decisions=total_decisions,
      total_returns=total_returns,
      finished=True,
  )
  summary = {
      "games": FLAGS.num_games,
      "decisions": total_decisions,
      "wall_time_seconds": elapsed,
      "games_per_second": FLAGS.num_games / elapsed,
      "decisions_per_second": total_decisions / elapsed,
      "simulations_per_second": (total_decisions * FLAGS.max_simulations) / elapsed,
      "average_returns": (total_returns / max(FLAGS.num_games, 1)).tolist(),
      "return_mode": FLAGS.return_mode,
      "guided_backend_requested": FLAGS.guided_backend,
      "guided_backend_resolved": guided_backend,
      "guided_search_mode_requested": FLAGS.guided_search_mode,
      "guided_search_mode_resolved": guided_search_mode,
      "guided_batch_wait_us": resolved_guided_batch_wait_us,
      "policy_torchscript": torchscript_path,
      "concurrent_games": effective_concurrent_games,
      "value_target_source": value_target_source,
      "dune_perf_enabled": FLAGS.profile_dune,
      "dune_perf_stats": (
          dune_lib.dune_perf_stats(elapsed) if FLAGS.profile_dune else {}
      ),
      "guided_evaluator_stats": dune_lib.native_guided_evaluator_stats(
          guided_evaluator
      ),
  }
  batch_stats = summary["guided_evaluator_stats"].get("batch_size", {})
  if (
      guided_search_mode == "batched"
      and batch_stats
      and FLAGS.guided_batch_size > 0
  ):
    avg_batch_size = float(batch_stats.get("avg", 0.0))
    if avg_batch_size < 0.75 * float(FLAGS.guided_batch_size):
      logging.warning(
          "Guided evaluator appears underfed: avg_batch_size=%.2f "
          "configured_batch_size=%d",
          avg_batch_size,
          FLAGS.guided_batch_size,
      )
  (output_dir / "run_summary.json").write_text(
      json.dumps(summary, indent=2, sort_keys=True) + "\n"
  )
  print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
  app.run(main)
