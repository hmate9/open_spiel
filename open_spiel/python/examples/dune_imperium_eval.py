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

from collections import defaultdict
from concurrent import futures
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

BOARD_SPACE_NAMES = (
    "Conspire",
    "Wealth",
    "Foldspace",
    "Heighliner",
    "Secrets",
    "Selective Breeding",
    "Hardy Warriors",
    "Stillsuits",
    "High Council",
    "Mentat",
    "Rally Troops",
    "Hall of Oratory",
    "Swordmaster",
    "Arrakeen",
    "Carthag",
    "Research Station",
    "Sietch Tabr",
    "The Great Flat",
    "Hagga Basin",
    "Imperial Basin",
    "Secure Contract",
    "Sell Melange",
)
COMBAT_PHASE = 3
INVALID_PLAYER = -1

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
flags.DEFINE_string(
    "return_mode",
    dune_lib.EXPERT_RETURN_MODE,
    "Dune terminal-return objective: final_vp, win_loss, or win_fast_vp.",
)
flags.DEFINE_float("uct_c", 5.0, "UCT exploration constant for ISMCTS bots.")
flags.DEFINE_integer(
    "max_world_samples", 16, "Maximum hidden-state samples per ISMCTS decision."
)
flags.DEFINE_integer("rollout_count", 1, "Random rollouts per ISMCTS leaf.")
flags.DEFINE_string("device", "auto", "Device used for student checkpoints.")
flags.DEFINE_string(
    "guided_device",
    "",
    "Optional separate device for guided checkpoint search. Defaults to "
    "--device when unset.",
)
flags.DEFINE_string(
    "student_device",
    "",
    "Optional separate device for student checkpoint inference. Defaults to "
    "cpu for concurrent MPS evaluation so guided search owns the accelerator.",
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
flags.DEFINE_float(
    "student_temperature", 0.0, "Action sampling temperature for student bots."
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
flags.DEFINE_string(
    "guided_child_selection_policy",
    "puct",
    "Tree policy for checkpoint-guided Python ISMCTS: puct or uct.",
)
flags.DEFINE_integer(
    "concurrent_games",
    1,
    "Number of evaluation games to keep in flight. Values above 1 are most "
    "useful when guided cpp bots share a native evaluator on one device.",
)
flags.DEFINE_enum(
    "search_final_policy_type",
    "max_visit_count",
    ["normalized_visit_count", "max_visit_count", "max_value"],
    "Final action selection rule for evaluation search bots. The default "
    "uses the root max-visit action so guided and plain ISMCTS are compared "
    "deterministically against greedy student checkpoints.",
)
flags.DEFINE_bool(
    "collect_diagnostics",
    True,
    "Collect detailed per-bot diagnostics. Disable this to avoid per-move "
    "state serialization during evaluation.",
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


def build_bot_labels(specs: list[str]) -> dict[str, str]:
  """Returns stable summary labels for each unique bot spec in the lineup.

  Most bots can use the short human-readable label from `bot_label`. When
  different specs collapse to the same short label, such as two distinct
  checkpoints both named `policy.pt`, the evaluator must keep them separate in
  `per_bot`. In those cases we fall back to the full spec string so the summary
  remains unambiguous and directly mappable back to `--lineup`.
  """
  short_label_to_specs = defaultdict(set)
  for spec in specs:
    short_label_to_specs[bot_label(spec)].add(spec)

  labels = {}
  for spec in specs:
    short_label = bot_label(spec)
    labels[spec] = (
        short_label
        if len(short_label_to_specs[short_label]) == 1
        else spec
    )
  return labels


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
          final_policy_type=FLAGS.search_final_policy_type,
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
          final_policy_type=FLAGS.search_final_policy_type,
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
    resolved_backend = dune_lib.resolve_guided_backend(FLAGS.guided_backend)
    if resolved_backend == "cpp":
      torchscript_path = dune_lib.ensure_torchscript_checkpoint(
          checkpoint_path,
          FLAGS.policy_torchscript,
          device=torch.device("cpu"),
      )
      evaluator = dune_lib.create_native_guided_evaluator(
          game=game,
          torchscript_path=torchscript_path,
          device=str(resolved_device),
          batch_size=FLAGS.guided_batch_size,
          threads=FLAGS.guided_threads,
          cache_size=FLAGS.evaluator_cache_size,
          cache_shards=FLAGS.guided_cache_shards,
      )
      def factory(player_id: int, seed: int):
        return dune_lib.create_native_guided_ismcts_bot(
            evaluator=evaluator,
            player_id=player_id,
            seed=seed,
            uct_c=FLAGS.uct_c,
            max_simulations=max_simulations,
            max_world_samples=FLAGS.max_world_samples,
            child_selection_policy=FLAGS.guided_child_selection_policy,
            final_policy_type=FLAGS.search_final_policy_type,
        )
      return factory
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
          final_policy_type=FLAGS.search_final_policy_type,
      )
    return factory
  raise ValueError(f"Unsupported bot spec: {spec}")


def resolve_guided_device_name() -> str:
  return FLAGS.guided_device.strip() or FLAGS.device


def resolve_student_device_name() -> str:
  if FLAGS.student_device.strip():
    return FLAGS.student_device.strip()
  if FLAGS.concurrent_games > 1:
    guided_device = dune_lib.resolve_device(resolve_guided_device_name())
    if guided_device.type == "mps":
      # Concurrently sharing one MPS-backed student module across eval threads
      # is unstable on this machine and also competes with guided search.
      return "cpu"
  return FLAGS.device


def new_game_diagnostics(num_players: int):
  return [
      {
          "field_visits": {space: 0 for space in BOARD_SPACE_NAMES},
          "conflict_points": 0.0,
          "faction_points": 0.0,
          "spice_must_flow_points": 0.0,
          "intrigue_points": 0.0,
          "swordmaster_round": None,
          "high_council_round": None,
      }
      for _ in range(num_players)
  ]


def extract_space_name(action_text: str) -> str | None:
  if not action_text.startswith("PlayAgent[") or not action_text.endswith("]"):
    return None
  marker = ",space="
  marker_index = action_text.find(marker)
  if marker_index < 0:
    return None
  return action_text[marker_index + len(marker):-1]


def faction_point_gains(prev_state_data, next_state_data) -> list[int]:
  # Faction VP is modeled explicitly in the serialized state via the one-time
  # 2-influence reward flags plus the current alliance owners.
  gains = [0] * len(prev_state_data["players"])
  for player_id, (prev_player, next_player) in enumerate(
      zip(prev_state_data["players"], next_state_data["players"])
  ):
    for prev_awarded, next_awarded in zip(
        prev_player["influence_vp_awarded"],
        next_player["influence_vp_awarded"],
    ):
      if not prev_awarded and next_awarded:
        gains[player_id] += 1

  for prev_owner, next_owner in zip(
      prev_state_data["alliance_owner"], next_state_data["alliance_owner"]
  ):
    if next_owner != prev_owner and next_owner != INVALID_PLAYER:
      gains[next_owner] += 1

  return gains


def new_bot_stats():
  return {
      "games": 0,
      "return_sum": 0.0,
      "rank_sum": 0.0,
      "first_place_share_sum": 0.0,
      "field_visit_sum": {space: 0.0 for space in BOARD_SPACE_NAMES},
      "conflict_points_sum": 0.0,
      "faction_points_sum": 0.0,
      "spice_must_flow_points_sum": 0.0,
      "intrigue_points_sum": 0.0,
      "swordmaster_round_sum": 0.0,
      "swordmaster_games": 0,
      "high_council_round_sum": 0.0,
      "high_council_games": 0,
  }


def play_game(
    game: pyspiel.Game,
    bot_specs: list[str],
    bot_factories,
    rng: np.random.Generator,
    collect_diagnostics: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, list[dict]]:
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
  state_data = json.loads(state.serialize()) if collect_diagnostics else None
  diagnostics = (
      new_game_diagnostics(len(bot_specs)) if collect_diagnostics else []
  )
  while not state.is_terminal():
    if state.is_chance_node():
      outcomes, probs = zip(*state.chance_outcomes())
      action = int(rng.choice(outcomes, p=probs))
      for bot in bots:
        bot.inform_action(state, pyspiel.PlayerId.CHANCE, action)
      state.apply_action(action)
      if collect_diagnostics:
        state_data = json.loads(state.serialize())
      continue

    current_player = state.current_player()
    action = int(bots[current_player].step(state))
    for player_id, bot in enumerate(bots):
      if player_id != current_player:
        bot.inform_action(state, current_player, action)

    action_text = ""
    prev_state_data = None
    if collect_diagnostics:
      prev_state_data = state_data
      current_round = int(prev_state_data["round"])
      action_text = state.action_to_string(current_player, action)
      space_name = extract_space_name(action_text)
      if space_name is not None:
        diagnostics[current_player]["field_visits"][space_name] += 1

    state.apply_action(action)
    decision_count += 1

    if not collect_diagnostics:
      continue

    state_data = json.loads(state.serialize())

    score_deltas = [
        next_player["score"] - prev_player["score"]
        for prev_player, next_player in zip(
            prev_state_data["players"], state_data["players"]
        )
    ]
    faction_gains = faction_point_gains(prev_state_data, state_data)
    for player_id, points_gained in enumerate(faction_gains):
      diagnostics[player_id]["faction_points"] += float(points_gained)

    current_player_diag = diagnostics[current_player]
    if (not prev_state_data["players"][current_player]["swordmaster"] and
        state_data["players"][current_player]["swordmaster"] and
        current_player_diag["swordmaster_round"] is None):
      current_player_diag["swordmaster_round"] = current_round
    if (not prev_state_data["players"][current_player]["high_council"] and
        state_data["players"][current_player]["high_council"] and
        current_player_diag["high_council_round"] is None):
      current_player_diag["high_council_round"] = current_round

    intrigue_points = 0.0
    if (action_text.startswith("PlayPlotIntrigue[") or
        action_text.startswith("PlayCombatIntrigue[")):
      intrigue_points = max(
          0.0, float(score_deltas[current_player] - faction_gains[current_player])
      )
      current_player_diag["intrigue_points"] += intrigue_points

    spice_must_flow_points = 0.0
    if action_text == "BuySpiceMustFlow":
      spice_must_flow_points = max(
          0.0, float(score_deltas[current_player] - faction_gains[current_player])
      )
      current_player_diag["spice_must_flow_points"] += spice_must_flow_points

    if prev_state_data["phase"] == COMBAT_PHASE:
      # Whatever positive VP remains during combat after removing faction VP and
      # direct intrigue VP is conflict reward VP.
      for player_id, score_delta in enumerate(score_deltas):
        residual_points = float(score_delta - faction_gains[player_id])
        if player_id == current_player:
          residual_points -= intrigue_points
          residual_points -= spice_must_flow_points
        if residual_points > 0.0:
          diagnostics[player_id]["conflict_points"] += residual_points

  if not collect_diagnostics:
    state_data = json.loads(state.serialize())
  returns = np.asarray(state.returns(), dtype=np.float32)
  ranks = dune_lib.average_tied_rank_desc(returns)
  first_place = dune_lib.first_place_share(returns)
  # The engine exposes the current Dune round through serialized state. At a
  # terminal state this is the final combat-card round reached by the game.
  round_count = int(state_data["round"])
  return returns, ranks, first_place, decision_count, round_count, diagnostics


def evaluate_one_game(
    game: pyspiel.Game,
    bot_specs: list[str],
    bot_factories,
    seed: int,
    collect_diagnostics: bool,
):
  rng = np.random.default_rng(seed)
  return play_game(
      game,
      bot_specs,
      bot_factories,
      rng,
      collect_diagnostics=collect_diagnostics,
  )


def main(argv: list[str]) -> None:
  del argv
  lineup = [item.strip() for item in FLAGS.lineup.split(",") if item.strip()]
  if len(lineup) != dune_lib.DEFAULT_PLAYERS:
    raise ValueError(
        f"Expected exactly {dune_lib.DEFAULT_PLAYERS} bot specs, got {len(lineup)}."
    )

  game = pyspiel.load_game(
      dune_lib.build_game_string(return_mode=FLAGS.return_mode)
  )
  guided_device_name = resolve_guided_device_name()
  student_device_name = resolve_student_device_name()
  bot_labels = build_bot_labels(lineup)
  bot_factories = {
      spec: build_bot_factory(
          spec,
          student_device_name if spec.startswith("student:") else guided_device_name,
          game,
      )
      for spec in set(lineup)
  }
  start_time = time.perf_counter()
  total_games = 0
  total_decisions = 0
  round_counts = []
  per_bot_stats = {}

  def accumulate_result(rotated, result) -> None:
    nonlocal total_games, total_decisions
    (returns,
     ranks,
     first_place,
     decision_count,
     round_count,
     diagnostics) = result
    total_games += 1
    total_decisions += decision_count
    round_counts.append(round_count)
    for seat, spec in enumerate(rotated):
      label = bot_labels[spec]
      stats = per_bot_stats.setdefault(label, new_bot_stats())
      stats["games"] += 1
      stats["return_sum"] += float(returns[seat])
      stats["rank_sum"] += float(ranks[seat])
      stats["first_place_share_sum"] += float(first_place[seat])
      if not FLAGS.collect_diagnostics:
        continue
      player_diag = diagnostics[seat]
      for space_name, count in player_diag["field_visits"].items():
        stats["field_visit_sum"][space_name] += float(count)
      stats["conflict_points_sum"] += player_diag["conflict_points"]
      stats["faction_points_sum"] += player_diag["faction_points"]
      stats["spice_must_flow_points_sum"] += player_diag["spice_must_flow_points"]
      stats["intrigue_points_sum"] += player_diag["intrigue_points"]
      if player_diag["swordmaster_round"] is not None:
        stats["swordmaster_round_sum"] += float(player_diag["swordmaster_round"])
        stats["swordmaster_games"] += 1
      if player_diag["high_council_round"] is not None:
        stats["high_council_round_sum"] += float(player_diag["high_council_round"])
        stats["high_council_games"] += 1

  total_requested_games = len(lineup) * FLAGS.games_per_rotation
  max_workers = min(max(1, FLAGS.concurrent_games), total_requested_games)
  if max_workers == 1:
    for rotation in range(len(lineup)):
      rotated = lineup[rotation:] + lineup[:rotation]
      logging.info("Rotation %d lineup=%s", rotation, rotated)
      for game_index in range(FLAGS.games_per_rotation):
        result = evaluate_one_game(
            game,
            rotated,
            bot_factories,
            seed=FLAGS.seed + rotation * 1000003 + game_index,
            collect_diagnostics=FLAGS.collect_diagnostics,
        )
        accumulate_result(rotated, result)
  else:
    with futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
      pending = {}
      for rotation in range(len(lineup)):
        rotated = lineup[rotation:] + lineup[:rotation]
        logging.info("Rotation %d lineup=%s", rotation, rotated)
        for game_index in range(FLAGS.games_per_rotation):
          future = executor.submit(
              evaluate_one_game,
              game,
              rotated,
              bot_factories,
              FLAGS.seed + rotation * 1000003 + game_index,
              FLAGS.collect_diagnostics,
          )
          pending[future] = rotated
      completed = 0
      for future in futures.as_completed(pending):
        accumulate_result(pending.pop(future), future.result())
        completed += 1
        if completed % max(1, FLAGS.games_per_rotation // 2) == 0:
          elapsed = max(time.perf_counter() - start_time, 1e-9)
          logging.info(
              "Completed %d/%d evaluation games. Games/s=%.2f Decisions/s=%.2f",
              completed,
              total_requested_games,
              completed / elapsed,
              total_decisions / elapsed,
          )

  elapsed = max(time.perf_counter() - start_time, 1e-9)
  average_rounds_per_game = (
      float(np.mean(round_counts)) if round_counts else 0.0
  )
  median_rounds_per_game = (
      float(np.median(round_counts)) if round_counts else 0.0
  )
  summary = {
      "lineup": lineup,
      "return_mode": FLAGS.return_mode,
      "games": total_games,
      "games_per_rotation": FLAGS.games_per_rotation,
      "concurrent_games": max_workers,
      "collect_diagnostics": FLAGS.collect_diagnostics,
      "guided_device": guided_device_name,
      "student_device": student_device_name,
      "search_final_policy_type": FLAGS.search_final_policy_type,
      "decisions": total_decisions,
      "average_rounds_per_game": average_rounds_per_game,
      "median_rounds_per_game": median_rounds_per_game,
      "wall_time_seconds": elapsed,
      "games_per_second": total_games / elapsed,
      "decisions_per_second": total_decisions / elapsed,
      "per_bot": {},
  }
  average_return_key = {
      "final_vp": "average_final_vp",
      "win_loss": "average_win_loss_return",
      "win_fast_vp": "average_lexicographic_return",
  }.get(FLAGS.return_mode, "average_return")
  for label, stats in sorted(per_bot_stats.items()):
    games = max(int(stats["games"]), 1)
    bot_summary = {
        "games": games,
        average_return_key: stats["return_sum"] / games,
        "average_rank": stats["rank_sum"] / games,
        "first_place_rate": stats["first_place_share_sum"] / games,
    }
    if FLAGS.collect_diagnostics:
      swordmaster_games = int(stats["swordmaster_games"])
      high_council_games = int(stats["high_council_games"])
      bot_summary["diagnostics"] = {
            "average_field_visits": {
                space: stats["field_visit_sum"][space] / games
                for space in BOARD_SPACE_NAMES
            },
            "average_conflict_vp_gained": stats["conflict_points_sum"] / games,
            "average_faction_vp_gained": stats["faction_points_sum"] / games,
            "average_spice_must_flow_vp_gained": (
                stats["spice_must_flow_points_sum"] / games
            ),
            "average_intrigue_vp_gained": stats["intrigue_points_sum"] / games,
            "games_bought_swordmaster": swordmaster_games,
            "average_round_bought_swordmaster": (
                stats["swordmaster_round_sum"] / swordmaster_games
                if swordmaster_games
                else None
            ),
            "games_took_high_council_seat": high_council_games,
            "average_round_took_high_council_seat": (
                stats["high_council_round_sum"] / high_council_games
                if high_council_games
                else None
            ),
        }
    summary["per_bot"][label] = bot_summary
  print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
  app.run(main)
