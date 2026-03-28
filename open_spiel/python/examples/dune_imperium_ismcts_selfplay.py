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

import json
from pathlib import Path
import time

from absl import app
from absl import flags
from absl import logging
import numpy as np
import pyspiel
import torch

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib


FLAGS = flags.FLAGS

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
    4096,
    "Maximum number of serialized states cached by the guided evaluator.",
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


class DatasetWriter:
  """Writes self-play decisions as compressed NumPy shards."""

  def __init__(self, output_dir: Path, num_actions: int, observation_size: int):
    self._output_dir = output_dir
    self._num_actions = num_actions
    self._observation_size = observation_size
    self._output_dir.mkdir(parents=True, exist_ok=True)
    self._reset()
    self._shard_id = 0

  def _reset(self) -> None:
    self._observations = []
    self._legal_masks = []
    self._target_policies = []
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
      observation: np.ndarray,
      legal_mask: np.ndarray,
      target_policy: np.ndarray,
      target_value: float,
      player: int,
      ply: int,
      game_id: int,
      seat: int,
      action_taken: int,
      returns: np.ndarray,
  ) -> None:
    self._observations.append(observation.astype(np.float32, copy=False))
    self._legal_masks.append(legal_mask.astype(np.uint8, copy=False))
    self._target_policies.append(target_policy.astype(np.float16, copy=False))
    self._target_values.append(np.float32(target_value))
    self._players.append(np.int16(player))
    self._plys.append(np.int16(ply))
    self._game_ids.append(np.int32(game_id))
    self._seats.append(np.int8(seat))
    self._actions.append(np.int16(action_taken))
    self._returns.append(returns.astype(np.float32, copy=False))

  @property
  def num_records(self) -> int:
    return len(self._observations)

  def flush(self) -> int:
    if not self._observations:
      return 0
    shard_path = self._output_dir / f"shard_{self._shard_id:05d}.npz"
    np.savez_compressed(
        shard_path,
        observation=np.stack(self._observations),
        legal_mask=np.stack(self._legal_masks),
        target_policy=np.stack(self._target_policies),
        target_value=np.asarray(self._target_values, dtype=np.float32),
        player=np.asarray(self._players, dtype=np.int16),
        ply=np.asarray(self._plys, dtype=np.int16),
        game_id=np.asarray(self._game_ids, dtype=np.int32),
        seat=np.asarray(self._seats, dtype=np.int8),
        action_taken=np.asarray(self._actions, dtype=np.int16),
        returns=np.stack(self._returns),
        num_actions=np.asarray([self._num_actions], dtype=np.int32),
        observation_size=np.asarray([self._observation_size], dtype=np.int32),
    )
    written = self.num_records
    self._shard_id += 1
    self._reset()
    return written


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
    model: dune_lib.DunePolicyNet | None = None,
    metadata: dune_lib.CheckpointMetadata | None = None,
    device=None,
) -> tuple[list[pyspiel.Bot], str, object | None, str]:
  bots = []
  evaluator_type = FLAGS.evaluator_type.strip().lower()
  if evaluator_type == "checkpoint":
    if device is None:
      raise ValueError("--evaluator_type=checkpoint requires --policy_checkpoint.")
    resolved_backend = dune_lib.resolve_guided_backend(FLAGS.guided_backend)
    if resolved_backend == "cpp":
      torchscript_path = dune_lib.ensure_torchscript_checkpoint(
          FLAGS.policy_checkpoint,
          FLAGS.policy_torchscript,
          device=torch.device("cpu"),
      )
      evaluator = dune_lib.create_native_guided_evaluator(
          game=game,
          torchscript_path=torchscript_path,
          device=str(device),
          batch_size=FLAGS.guided_batch_size,
          threads=FLAGS.guided_threads,
          cache_size=FLAGS.evaluator_cache_size,
          cache_shards=FLAGS.guided_cache_shards,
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
      return bots, resolved_backend, evaluator, str(torchscript_path)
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


def play_one_game(
    game: pyspiel.Game,
    bots: list[pyspiel.Bot],
    rng: np.random.Generator,
    game_id: int,
    writer: DatasetWriter,
    progress_reporter: ProgressReporter | None = None,
    completed_games: int = 0,
    completed_decisions: int = 0,
    total_returns: np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
  """Runs one self-play game and appends all player decisions."""
  state = game.new_initial_state()
  for bot in bots:
    bot.restart_at(state)

  num_actions = game.num_distinct_actions()
  decisions = []
  ply = 0

  while not state.is_terminal():
    if state.is_chance_node():
      outcomes, probs = zip(*state.chance_outcomes())
      action = int(rng.choice(outcomes, p=probs))
      for bot in bots:
        bot.inform_action(state, pyspiel.PlayerId.CHANCE, action)
      state.apply_action(action)
      continue

    current_player = state.current_player()
    observation = dune_lib.observation_tensor(state, current_player)
    legal_mask = dune_lib.legal_action_mask(state)
    policy, action = bots[current_player].step_with_policy(state)
    dense_policy = dune_lib.sparse_policy_to_dense(policy, num_actions)
    decisions.append(
        {
            "observation": observation,
            "legal_mask": legal_mask,
            "target_policy": dense_policy,
            "player": current_player,
            "ply": ply,
            "seat": current_player,
            "action_taken": int(action),
        }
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
  for decision in decisions:
    writer.add_record(
        observation=decision["observation"],
        legal_mask=decision["legal_mask"],
        target_policy=decision["target_policy"],
        target_value=float(returns[decision["player"]]),
        player=decision["player"],
        ply=decision["ply"],
        game_id=game_id,
        seat=decision["seat"],
        action_taken=decision["action_taken"],
        returns=returns,
    )
  return ply, returns


def main(argv: list[str]) -> None:
  del argv
  if FLAGS.evaluator_type.strip().lower() == "checkpoint" and not FLAGS.policy_checkpoint:
    raise ValueError("--evaluator_type=checkpoint requires --policy_checkpoint.")
  output_dir = Path(FLAGS.output_dir)
  game_string = dune_lib.build_game_string()
  game = pyspiel.load_game(game_string)
  guided_device = None
  guided_model = None
  guided_metadata = None
  guided_backend = ""
  guided_evaluator = None
  torchscript_path = ""
  if FLAGS.evaluator_type.strip().lower() == "checkpoint":
    guided_device = dune_lib.resolve_device(FLAGS.device)
    if dune_lib.resolve_guided_backend(FLAGS.guided_backend) == "python":
      guided_model, guided_metadata, _ = dune_lib.load_checkpoint(
          FLAGS.policy_checkpoint, guided_device
      )
  writer = DatasetWriter(
      output_dir=output_dir,
      num_actions=game.num_distinct_actions(),
      observation_size=game.observation_tensor_shape()[0],
  )

  metadata = {
      "game_string": game_string,
      "leader_slugs": list(dune_lib.DEFAULT_LEADER_SLUGS),
      "players": dune_lib.DEFAULT_PLAYERS,
      "return_mode": dune_lib.DEFAULT_RETURN_MODE,
      "uct_c": FLAGS.uct_c,
      "max_simulations": FLAGS.max_simulations,
      "max_world_samples": FLAGS.max_world_samples,
      "rollout_count": FLAGS.rollout_count,
      "evaluator_type": FLAGS.evaluator_type,
      "seed": FLAGS.seed,
      "game_id_offset": FLAGS.game_id_offset,
      "num_actions": game.num_distinct_actions(),
      "observation_size": game.observation_tensor_shape()[0],
      "policy_checkpoint": FLAGS.policy_checkpoint,
      "policy_torchscript": "",
      "guided_backend_requested": FLAGS.guided_backend,
      "guided_backend_resolved": "",
      "guided_child_selection_policy": FLAGS.guided_child_selection_policy,
      "guided_evaluator_cache_size": FLAGS.evaluator_cache_size,
      "search_backend": {
          "heuristic": "cpp_ismcts_heuristic",
          "rollout": "cpp_ismcts_random_rollout",
          "checkpoint": "guided_ismcts_pending",
      }[FLAGS.evaluator_type.strip().lower()],
  }

  rng = np.random.default_rng(FLAGS.seed)
  bots, guided_backend, guided_evaluator, torchscript_path = create_ismcts_bots(
      game,
      FLAGS.seed,
      model=guided_model,
      metadata=guided_metadata,
      device=guided_device,
  )
  if FLAGS.evaluator_type.strip().lower() == "checkpoint":
    metadata["guided_backend_resolved"] = guided_backend
    metadata["policy_torchscript"] = torchscript_path
    metadata["search_backend"] = {
        "cpp": "cpp_ismcts_policy_guided",
        "python": "python_ismcts_policy_guided",
    }[guided_backend]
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

  for game_id in range(FLAGS.num_games):
    decisions, returns = play_one_game(
        game,
        bots,
        rng,
        FLAGS.game_id_offset + game_id,
        writer,
        progress_reporter=progress_reporter,
        completed_games=game_id,
        completed_decisions=total_decisions,
        total_returns=total_returns,
    )
    total_decisions += decisions
    total_returns += returns
    progress_state_writer.write(
        completed_games=game_id + 1,
        total_decisions=total_decisions,
        total_returns=total_returns,
        finished=False,
    )

    if (game_id + 1) % FLAGS.games_per_shard == 0:
      written = writer.flush()
      logging.info("Wrote shard %d with %d records", game_id // FLAGS.games_per_shard,
                   written)

    if (game_id + 1) % max(1, FLAGS.games_per_shard // 2) == 0:
      elapsed = max(time.perf_counter() - start_time, 1e-9)
      logging.info(
          "Games=%d Decisions=%d Games/s=%.2f Decisions/s=%.2f Avg returns=%s",
          game_id + 1,
          total_decisions,
          (game_id + 1) / elapsed,
          total_decisions / elapsed,
          np.round(total_returns / float(game_id + 1), 3).tolist(),
      )
    else:
      progress_reporter.maybe_log_completed(
          total_games=game_id + 1,
          total_decisions=total_decisions,
          total_returns=total_returns,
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
      "guided_backend_requested": FLAGS.guided_backend,
      "guided_backend_resolved": guided_backend,
      "policy_torchscript": torchscript_path,
      "guided_evaluator_stats": dune_lib.native_guided_evaluator_stats(
          guided_evaluator
      ),
  }
  print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
  app.run(main)
