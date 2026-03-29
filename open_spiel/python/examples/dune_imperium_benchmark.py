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

"""Benchmarks Dune: Imperium ISMCTS throughput without writing dataset shards."""

from __future__ import annotations

import json
import time

from absl import app
from absl import flags
import numpy as np
import pyspiel
import torch

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib


FLAGS = flags.FLAGS

flags.DEFINE_integer("num_games", 100, "Number of games to benchmark.")
flags.DEFINE_integer("seed", 20260328, "Top-level benchmark seed.")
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
    "Optional distilled checkpoint used to guide Python ISMCTS search.",
)
flags.DEFINE_string("device", "auto", "Device used for checkpoint-guided search.")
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
    "Maximum number of serialized states cached by guided evaluators.",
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
flags.DEFINE_bool(
    "profile_dune",
    False,
    "Enable native Dune hotspot counters for this run.",
)
flags.DEFINE_string(
    "guided_child_selection_policy",
    "puct",
    "Tree policy for checkpoint-guided Python ISMCTS: puct or uct.",
)


def create_bots(game: pyspiel.Game):
  evaluator_type = FLAGS.evaluator_type.strip().lower()
  if evaluator_type == "checkpoint":
    resolved_backend = dune_lib.resolve_guided_backend(FLAGS.guided_backend)
    device = dune_lib.resolve_device(FLAGS.device)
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
      bots = [
          dune_lib.create_native_guided_ismcts_bot(
              evaluator=evaluator,
              player_id=player_id,
              seed=FLAGS.seed,
              uct_c=FLAGS.uct_c,
              max_simulations=FLAGS.max_simulations,
              max_world_samples=FLAGS.max_world_samples,
              child_selection_policy=FLAGS.guided_child_selection_policy,
          )
          for player_id in range(dune_lib.DEFAULT_PLAYERS)
      ]
      return bots, resolved_backend, evaluator, str(torchscript_path)
    model, metadata, _ = dune_lib.load_checkpoint(FLAGS.policy_checkpoint, device)
    bots = [
        dune_lib.create_guided_ismcts_bot(
            game=game,
            player_id=player_id,
            model=model,
            metadata=metadata,
            device=device,
            seed=FLAGS.seed,
            uct_c=FLAGS.uct_c,
            max_simulations=FLAGS.max_simulations,
            max_world_samples=FLAGS.max_world_samples,
            cache_size=FLAGS.evaluator_cache_size,
            child_selection_policy=FLAGS.guided_child_selection_policy,
        )
        for player_id in range(dune_lib.DEFAULT_PLAYERS)
    ]
    return bots, resolved_backend, None, ""
  bots = [
      dune_lib.create_cpp_ismcts_bot(
          game=game,
          player_id=player_id,
          seed=FLAGS.seed,
          uct_c=FLAGS.uct_c,
          max_simulations=FLAGS.max_simulations,
          max_world_samples=FLAGS.max_world_samples,
          evaluator_type=evaluator_type,
          rollout_count=FLAGS.rollout_count,
      )
      for player_id in range(dune_lib.DEFAULT_PLAYERS)
  ]
  return bots, "", None, ""


def play_one_game(game: pyspiel.Game, bots, rng: np.random.Generator):
  state = game.new_initial_state()
  for bot in bots:
    bot.restart_at(state)

  decisions = 0
  while not state.is_terminal():
    if state.is_chance_node():
      outcomes, probs = zip(*state.chance_outcomes())
      action = int(rng.choice(outcomes, p=probs))
      for bot in bots:
        bot.inform_action(state, pyspiel.PlayerId.CHANCE, action)
      state.apply_action(action)
      continue
    current_player = state.current_player()
    action = bots[current_player].step(state)
    for player_id, bot in enumerate(bots):
      if player_id != current_player:
        bot.inform_action(state, current_player, int(action))
    state.apply_action(int(action))
    decisions += 1
  return decisions, np.asarray(state.returns(), dtype=np.float32)


def main(argv: list[str]) -> None:
  del argv
  if FLAGS.evaluator_type.strip().lower() == "checkpoint" and not FLAGS.policy_checkpoint:
    raise ValueError("--evaluator_type=checkpoint requires --policy_checkpoint.")

  game = pyspiel.load_game(dune_lib.build_game_string())
  bots, guided_backend, guided_evaluator, torchscript_path = create_bots(game)
  rng = np.random.default_rng(FLAGS.seed)
  dune_lib.set_dune_perf_enabled(FLAGS.profile_dune)
  dune_lib.reset_dune_perf_stats()

  total_decisions = 0
  total_returns = np.zeros(game.num_players(), dtype=np.float64)
  start = time.perf_counter()
  for _ in range(FLAGS.num_games):
    decisions, returns = play_one_game(game, bots, rng)
    total_decisions += decisions
    total_returns += returns
  elapsed = max(time.perf_counter() - start, 1e-9)

  summary = {
      "game_string": dune_lib.build_game_string(),
      "evaluator_type": FLAGS.evaluator_type,
      "num_games": FLAGS.num_games,
      "max_simulations": FLAGS.max_simulations,
      "max_world_samples": FLAGS.max_world_samples,
      "rollout_count": FLAGS.rollout_count,
      "guided_backend_requested": FLAGS.guided_backend,
      "guided_backend_resolved": guided_backend,
      "policy_torchscript": torchscript_path,
      "dune_perf_enabled": FLAGS.profile_dune,
      "wall_time_seconds": elapsed,
      "games_per_second": FLAGS.num_games / elapsed,
      "decisions": total_decisions,
      "decisions_per_second": total_decisions / elapsed,
      "simulations_per_second": (total_decisions * FLAGS.max_simulations) / elapsed,
      "average_decisions_per_game": total_decisions / max(FLAGS.num_games, 1),
      "average_returns": (total_returns / max(FLAGS.num_games, 1)).tolist(),
      "dune_perf_stats": (
          dune_lib.dune_perf_stats(elapsed) if FLAGS.profile_dune else {}
      ),
      "guided_evaluator_stats": dune_lib.native_guided_evaluator_stats(
          guided_evaluator
      ),
  }
  print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
  app.run(main)
