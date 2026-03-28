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

"""Seat-rotated evaluation for Dune: Imperium bots."""

from __future__ import annotations

import json
from pathlib import Path
import time

from absl import app
from absl import flags
from absl import logging
import numpy as np
import pyspiel

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib


FLAGS = flags.FLAGS

flags.DEFINE_string(
    "lineup",
    "random,ismcts:128,ismcts:512",
    "Comma-separated 3-player lineup. Specs: random, ismcts:<sims>, "
    "rollout_ismcts:<sims>, student:/path/to/checkpoint.pt, "
    "guided:/path/to/checkpoint.pt:<sims>",
)
flags.DEFINE_integer(
    "games_per_rotation",
    100,
    "Number of games to run for each seat rotation of the lineup.",
)
flags.DEFINE_integer("seed", 20260328, "Top-level evaluation seed.")
flags.DEFINE_float("uct_c", 5.0, "UCT exploration constant for ISMCTS bots.")
flags.DEFINE_integer(
    "max_world_samples", 16, "Maximum hidden-state samples per ISMCTS decision."
)
flags.DEFINE_integer("rollout_count", 1, "Random rollouts per ISMCTS leaf.")
flags.DEFINE_string("device", "auto", "Device used for student checkpoints.")
flags.DEFINE_float(
    "student_temperature", 0.0, "Action sampling temperature for student bots."
)
flags.DEFINE_integer(
    "evaluator_cache_size",
    4096,
    "Maximum number of serialized states cached by guided evaluators.",
)
flags.DEFINE_string(
    "guided_child_selection_policy",
    "puct",
    "Tree policy for checkpoint-guided Python ISMCTS: puct or uct.",
)


def bot_label(spec: str) -> str:
  if spec.startswith("student:"):
    return f"student:{Path(spec.split(':', 1)[1]).stem}"
  if spec.startswith("guided:"):
    checkpoint_path, simulations = spec.rsplit(":", 1)
    checkpoint_stem = Path(checkpoint_path.split(":", 1)[1]).stem
    return f"guided:{checkpoint_stem}:{simulations}"
  if spec.startswith("rollout_ismcts:"):
    return f"rollout_ismcts_{spec.split(':', 1)[1]}"
  if spec.startswith("heuristic_ismcts:"):
    return f"heuristic_ismcts_{spec.split(':', 1)[1]}"
  if spec.startswith("ismcts:"):
    return f"ismcts_{spec.split(':', 1)[1]}"
  return spec


def build_bot_factory(spec: str, device: str, game: pyspiel.Game):
  if spec == "random":
    return lambda player_id, seed: pyspiel.make_uniform_random_bot(player_id, seed)
  if spec.startswith("rollout_ismcts:"):
    max_simulations = int(spec.split(":", 1)[1])
    def factory(player_id: int, seed: int):
      return dune_lib.create_cpp_ismcts_bot(
          game=game,
          player_id=player_id,
          seed=seed,
          uct_c=FLAGS.uct_c,
          max_simulations=max_simulations,
          max_world_samples=FLAGS.max_world_samples,
          evaluator_type="rollout",
          rollout_count=FLAGS.rollout_count,
      )
    return factory
  if spec.startswith("heuristic_ismcts:") or spec.startswith("ismcts:"):
    max_simulations = int(spec.split(":", 1)[1])
    def factory(player_id: int, seed: int):
      return dune_lib.create_cpp_ismcts_bot(
          game=game,
          player_id=player_id,
          seed=seed,
          uct_c=FLAGS.uct_c,
          max_simulations=max_simulations,
          max_world_samples=FLAGS.max_world_samples,
          evaluator_type="heuristic",
          rollout_count=FLAGS.rollout_count,
      )
    return factory
  if spec.startswith("student:"):
    checkpoint_path = spec.split(":", 1)[1]
    resolved_device = dune_lib.resolve_device(device)
    model, _, _ = dune_lib.load_checkpoint(checkpoint_path, resolved_device)
    return lambda player_id, seed: dune_lib.StudentPolicyBot(
        player_id=player_id,
        model=model,
        device=resolved_device,
        temperature=FLAGS.student_temperature,
    )
  if spec.startswith("guided:"):
    checkpoint_spec, simulations_spec = spec.rsplit(":", 1)
    checkpoint_path = checkpoint_spec.split(":", 1)[1]
    max_simulations = int(simulations_spec)
    resolved_device = dune_lib.resolve_device(device)
    model, metadata, _ = dune_lib.load_checkpoint(checkpoint_path, resolved_device)
    def factory(player_id: int, seed: int):
      return dune_lib.create_guided_ismcts_bot(
          game=game,
          player_id=player_id,
          model=model,
          metadata=metadata,
          device=resolved_device,
          seed=seed,
          uct_c=FLAGS.uct_c,
          max_simulations=max_simulations,
          max_world_samples=FLAGS.max_world_samples,
          cache_size=FLAGS.evaluator_cache_size,
          child_selection_policy=FLAGS.guided_child_selection_policy,
      )
    return factory
  raise ValueError(f"Unsupported bot spec: {spec}")


def play_game(game: pyspiel.Game, bot_specs: list[str],
              bot_factories, rng: np.random.Generator
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
  state = game.new_initial_state()
  bots = [
      bot_factories[spec](player_id, FLAGS.seed + player_id)
      for player_id, spec in enumerate(bot_specs)
  ]
  for bot in bots:
    bot.restart_at(state)

  # Count player decisions separately from the game round. Chance nodes are
  # excluded because they do not correspond to a bot/player taking a turn.
  decision_count = 0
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
    decision_count += 1

  returns = np.asarray(state.returns(), dtype=np.float32)
  ranks = dune_lib.average_tied_rank_desc(returns)
  first_place = dune_lib.first_place_share(returns)
  # The engine exposes the current Dune round through serialized state. At a
  # terminal state this is the final combat-card round reached by the game.
  round_count = int(json.loads(state.serialize())["round"])
  return returns, ranks, first_place, decision_count, round_count


def main(argv: list[str]) -> None:
  del argv
  lineup = [item.strip() for item in FLAGS.lineup.split(",") if item.strip()]
  if len(lineup) != dune_lib.DEFAULT_PLAYERS:
    raise ValueError(
        f"Expected exactly {dune_lib.DEFAULT_PLAYERS} bot specs, got {len(lineup)}."
    )

  game = pyspiel.load_game(dune_lib.build_game_string())
  rng = np.random.default_rng(FLAGS.seed)
  bot_factories = {
      spec: build_bot_factory(spec, FLAGS.device, game) for spec in set(lineup)
  }
  start_time = time.perf_counter()
  total_games = 0
  total_decisions = 0
  round_counts = []
  per_bot_stats = {}

  for rotation in range(len(lineup)):
    rotated = lineup[rotation:] + lineup[:rotation]
    logging.info("Rotation %d lineup=%s", rotation, rotated)
    for _ in range(FLAGS.games_per_rotation):
      returns, ranks, first_place, decision_count, round_count = play_game(
          game, rotated, bot_factories, rng
      )
      total_games += 1
      total_decisions += decision_count
      round_counts.append(round_count)
      for seat, spec in enumerate(rotated):
        label = bot_label(spec)
        stats = per_bot_stats.setdefault(
            label,
            {
                "games": 0,
                "return_sum": 0.0,
                "rank_sum": 0.0,
                "first_place_share_sum": 0.0,
            },
        )
        stats["games"] += 1
        stats["return_sum"] += float(returns[seat])
        stats["rank_sum"] += float(ranks[seat])
        stats["first_place_share_sum"] += float(first_place[seat])

  elapsed = max(time.perf_counter() - start_time, 1e-9)
  average_rounds_per_game = (
      float(np.mean(round_counts)) if round_counts else 0.0
  )
  median_rounds_per_game = (
      float(np.median(round_counts)) if round_counts else 0.0
  )
  summary = {
      "lineup": lineup,
      "games": total_games,
      "games_per_rotation": FLAGS.games_per_rotation,
      "decisions": total_decisions,
      "average_rounds_per_game": average_rounds_per_game,
      "median_rounds_per_game": median_rounds_per_game,
      "wall_time_seconds": elapsed,
      "games_per_second": total_games / elapsed,
      "decisions_per_second": total_decisions / elapsed,
      "per_bot": {},
  }
  for label, stats in sorted(per_bot_stats.items()):
    games = max(int(stats["games"]), 1)
    summary["per_bot"][label] = {
        "games": games,
        "average_final_vp": stats["return_sum"] / games,
        "average_rank": stats["rank_sum"] / games,
        "first_place_rate": stats["first_place_share_sum"] / games,
    }
  print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
  app.run(main)
