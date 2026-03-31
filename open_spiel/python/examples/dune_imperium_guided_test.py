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

"""Tests for the native guided Dune: Imperium ISMCTS path."""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from absl.testing import absltest
import numpy as np
import pyspiel
import torch

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib


def _make_checkpoint(
    tmpdir: Path,
) -> tuple[Path, dune_lib.DuneStructuredPolicyNet]:
  game = pyspiel.load_game(dune_lib.build_game_string())
  torch.manual_seed(7)
  model = dune_lib.create_model(
      dune_lib.default_model_config(
          num_actions=game.num_distinct_actions(),
          d_model=64,
          num_layers=2,
          num_heads=4,
          ff_hidden=128,
          dropout=0.0,
      )
  )
  checkpoint_path = tmpdir / "policy.pt"
  dune_lib.save_checkpoint(
      checkpoint_path,
      model,
      optimizer=None,
      epoch=0,
      value_mean=0.25,
      value_std=1.5,
  )
  return checkpoint_path, model


def _collect_decision_states(game: pyspiel.Game, num_states: int) -> list[pyspiel.State]:
  rng = np.random.default_rng(11)
  state = game.new_initial_state()
  result = []
  while not state.is_terminal() and len(result) < num_states:
    if state.is_chance_node():
      outcomes, probs = zip(*state.chance_outcomes())
      state.apply_action(int(rng.choice(outcomes, p=probs)))
      continue
    result.append(state.clone())
    legal_actions = state.legal_actions()
    state.apply_action(int(rng.choice(legal_actions)))
  return result


class DuneGuidedTest(absltest.TestCase):

  def test_structured_feature_shapes(self):
    game = pyspiel.load_game(dune_lib.build_game_string())
    state = _collect_decision_states(game, 1)[0]
    spec = dune_lib.structured_feature_spec()
    features = dune_lib.structured_features(state, state.current_player())

    self.assertEqual(
        features["global_scalars"].shape, (spec["global_scalar_count"],)
    )
    self.assertEqual(
        features["global_categories"].shape, (spec["global_category_count"],)
    )
    self.assertEqual(
        features["player_scalars"].shape,
        (spec["max_players"], spec["player_scalar_count"]),
    )
    self.assertEqual(
        features["player_categories"].shape,
        (spec["max_players"], spec["player_category_count"]),
    )
    self.assertEqual(
        features["board_counts"].shape,
        (spec["num_board_spaces"], spec["max_players"]),
    )
    self.assertEqual(features["row_cards"].shape, (spec["imperium_row_size"],))
    self.assertEqual(features["self_cards"].shape, (spec["self_card_count"],))
    self.assertEqual(
        features["self_card_mask"].shape, (spec["self_card_count"],)
    )
    self.assertEqual(features["public_cards"].shape, (spec["public_card_count"],))
    self.assertEqual(
        features["public_card_mask"].shape, (spec["public_card_count"],)
    )
    self.assertEqual(features["private_info"].shape, (spec["private_info_count"],))

  def test_structured_model_forward_shapes(self):
    game = pyspiel.load_game(dune_lib.build_game_string())
    states = _collect_decision_states(game, 1)
    state = states[0]
    feature_batch = dune_lib.stack_structured_features([
        dune_lib.structured_features(state, player_id)
        for player_id in range(game.num_players())
    ])
    model = dune_lib.create_model(
        dune_lib.default_model_config(
            num_actions=game.num_distinct_actions(),
            d_model=64,
            num_layers=2,
            num_heads=4,
            ff_hidden=128,
            dropout=0.0,
        )
    )
    logits, values = model(
        *dune_lib.feature_batch_to_torch_inputs(feature_batch, torch.device("cpu"))
    )
    self.assertEqual(logits.shape, (game.num_players(), game.num_distinct_actions()))
    self.assertEqual(values.shape, (game.num_players(),))

  def test_structured_model_forward_on_mps(self):
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
      self.skipTest("MPS is not available.")
    game = pyspiel.load_game(dune_lib.build_game_string())
    state = _collect_decision_states(game, 1)[0]
    feature_batch = dune_lib.stack_structured_features([
        dune_lib.structured_features(state, player_id)
        for player_id in range(game.num_players())
    ])
    device = torch.device("mps")
    model = dune_lib.create_model(
        dune_lib.default_model_config(
            num_actions=game.num_distinct_actions(),
            d_model=64,
            num_layers=2,
            num_heads=4,
            ff_hidden=128,
            dropout=0.0,
        )
    ).to(device)
    logits, values = model(
        *dune_lib.feature_batch_to_torch_inputs(feature_batch, device)
    )
    self.assertEqual(logits.shape, (game.num_players(), game.num_distinct_actions()))
    self.assertEqual(values.shape, (game.num_players(),))

  def test_dune_perf_stats_round_trip(self):
    dune_lib.set_dune_perf_enabled(True)
    self.addCleanup(lambda: dune_lib.set_dune_perf_enabled(False))
    dune_lib.reset_dune_perf_stats()
    game = pyspiel.load_game(dune_lib.build_game_string())
    state = _collect_decision_states(game, 1)[0]
    state_clone = state.clone()
    legal_actions = state_clone.legal_actions()
    dune_lib.observation_tensor(state_clone, state_clone.current_player())
    state_clone.apply_action(legal_actions[0])

    stats = dune_lib.dune_perf_stats()
    self.assertIn("metrics", stats)
    self.assertIn("hotspots", stats)
    self.assertGreaterEqual(stats["metrics"]["clone"]["calls"], 1)
    self.assertGreaterEqual(stats["metrics"]["legal_actions"]["calls"], 1)
    self.assertGreaterEqual(stats["metrics"]["observation_tensor"]["calls"], 1)
    self.assertGreaterEqual(stats["metrics"]["apply_action"]["calls"], 1)

  def test_torchscript_export_round_trip(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      checkpoint_path, _ = _make_checkpoint(tmpdir)
      torchscript_path = dune_lib.export_torchscript_checkpoint(checkpoint_path)
      self.assertTrue(torchscript_path.exists())
      module = torch.jit.load(str(torchscript_path))
      self.assertTrue(hasattr(module, "value_mean"))
      self.assertTrue(hasattr(module, "value_std"))

  def test_native_evaluator_matches_python_evaluator(self):
    if not dune_lib.torchscript_guided_enabled():
      self.skipTest("pyspiel was built without native TorchScript support.")
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      checkpoint_path, _ = _make_checkpoint(tmpdir)
      torchscript_path = dune_lib.export_torchscript_checkpoint(checkpoint_path)
      device = torch.device("cpu")
      model, metadata, _ = dune_lib.load_checkpoint(checkpoint_path, device)
      python_evaluator = dune_lib.PolicyValueEvaluator(
          model=model,
          device=device,
          value_mean=metadata.value_mean,
          value_std=metadata.value_std,
          cache_size=128,
      )
      game = pyspiel.load_game(dune_lib.build_game_string())
      native_evaluator = dune_lib.create_native_guided_evaluator(
          game=game,
          torchscript_path=torchscript_path,
          device="cpu",
          batch_size=1,
          threads=0,
          cache_size=128,
      )
      for state in _collect_decision_states(game, 3):
        python_prior = dict(python_evaluator.prior(state))
        native_prior = dict(native_evaluator.prior(state))
        for action in state.legal_actions():
          self.assertAlmostEqual(
              python_prior[action], native_prior[action], places=5
          )
        np.testing.assert_allclose(
            python_evaluator.evaluate(state),
            native_evaluator.evaluate(state),
            atol=1e-5,
        )
      cache_info = native_evaluator.cache_info()
      self.assertGreaterEqual(cache_info["hits"], 1)

  def test_native_evaluator_batched_inference_matches_scalar_queries(self):
    if not dune_lib.torchscript_guided_enabled():
      self.skipTest("pyspiel was built without native TorchScript support.")
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      checkpoint_path, _ = _make_checkpoint(tmpdir)
      torchscript_path = dune_lib.export_torchscript_checkpoint(checkpoint_path)
      game = pyspiel.load_game(dune_lib.build_game_string())
      native_evaluator = dune_lib.create_native_guided_evaluator(
          game=game,
          torchscript_path=torchscript_path,
          device="cpu",
          batch_size=8,
          threads=0,
          cache_size=128,
          batch_wait_us=50,
      )
      states = _collect_decision_states(game, 5)
      batched = native_evaluator.infer_batch(states)
      self.assertLen(batched, len(states))
      for state, (batched_policy, batched_values) in zip(states, batched, strict=True):
        scalar_policy = dict(native_evaluator.prior(state))
        scalar_values = native_evaluator.evaluate(state)
        self.assertEqual(set(scalar_policy), {action for action, _ in batched_policy})
        for action, probability in batched_policy:
          self.assertAlmostEqual(
              float(probability), float(scalar_policy[action]), places=5
          )
        np.testing.assert_allclose(
            np.asarray(batched_values, dtype=np.float32),
            np.asarray(scalar_values, dtype=np.float32),
            atol=1e-5,
        )

  def test_native_bot_matches_python_bot_policy(self):
    if not dune_lib.torchscript_guided_enabled():
      self.skipTest("pyspiel was built without native TorchScript support.")
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      checkpoint_path, _ = _make_checkpoint(tmpdir)
      torchscript_path = dune_lib.export_torchscript_checkpoint(checkpoint_path)
      device = torch.device("cpu")
      game = pyspiel.load_game(dune_lib.build_game_string())
      model, metadata, _ = dune_lib.load_checkpoint(checkpoint_path, device)
      native_evaluator = dune_lib.create_native_guided_evaluator(
          game=game,
          torchscript_path=torchscript_path,
          device="cpu",
          batch_size=1,
          threads=0,
          cache_size=128,
      )
      for index, state in enumerate(_collect_decision_states(game, 3)):
        max_simulations = 24
        python_bot = dune_lib.create_guided_ismcts_bot(
            game=game,
            player_id=state.current_player(),
            model=model,
            metadata=metadata,
            device=device,
            seed=100 + index,
            uct_c=5.0,
            max_simulations=max_simulations,
            max_world_samples=4,
            cache_size=128,
            child_selection_policy="puct",
        )
        native_bot = dune_lib.create_native_guided_ismcts_bot(
            evaluator=native_evaluator,
            player_id=state.current_player(),
            seed=100 + index,
            uct_c=5.0,
            max_simulations=max_simulations,
            max_world_samples=4,
            child_selection_policy="puct",
        )
        python_policy = dune_lib.sparse_policy_to_dense(
            python_bot.get_policy(state), game.num_distinct_actions()
        )
        native_policy = dune_lib.sparse_policy_to_dense(
            native_bot.get_policy(state), game.num_distinct_actions()
        )
        # The Python and C++ ISMCTS implementations can differ by a single
        # root visit when multiple actions are effectively tied, even when the
        # underlying evaluator outputs match exactly.
        np.testing.assert_allclose(python_policy.sum(), 1.0, atol=1e-6)
        np.testing.assert_allclose(native_policy.sum(), 1.0, atol=1e-6)
        self.assertLessEqual(
            float(np.abs(python_policy - native_policy).sum()),
            2.1 / max_simulations,
        )
        top_visit_mass = 1.1 / max_simulations
        python_near_top = set(
            np.flatnonzero(python_policy >= python_policy.max() - top_visit_mass)
        )
        native_near_top = set(
            np.flatnonzero(native_policy >= native_policy.max() - top_visit_mass)
        )
        self.assertTrue(python_near_top & native_near_top)

  def test_cpp_bot_step_with_policy_value_reports_root_stats(self):
    game = pyspiel.load_game(dune_lib.build_game_string())
    state = _collect_decision_states(game, 1)[0]
    max_simulations = 12
    bot = dune_lib.create_cpp_ismcts_bot(
        game=game,
        player_id=state.current_player(),
        seed=17,
        uct_c=5.0,
        max_simulations=max_simulations,
        max_world_samples=4,
        evaluator_type="heuristic",
        rollout_count=1,
    )
    policy, action, root_value = bot.step_with_policy_value(state)
    self.assertEqual(bot.root_value_count(), max_simulations)
    self.assertAlmostEqual(bot.root_value(), root_value)
    self.assertIn(int(action), state.legal_actions())
    np.testing.assert_allclose(
        sum(prob for _, prob in policy),
        1.0,
        atol=1e-6,
    )
    self.assertTrue(np.isfinite(root_value))

  def test_batched_guided_search_matches_legacy_native_search(self):
    if not dune_lib.torchscript_guided_enabled():
      self.skipTest("pyspiel was built without native TorchScript support.")
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      checkpoint_path, _ = _make_checkpoint(tmpdir)
      torchscript_path = dune_lib.export_torchscript_checkpoint(checkpoint_path)
      game = pyspiel.load_game(dune_lib.build_game_string())
      native_evaluator = dune_lib.create_native_guided_evaluator(
          game=game,
          torchscript_path=torchscript_path,
          device="cpu",
          batch_size=16,
          threads=0,
          cache_size=256,
          batch_wait_us=50,
      )
      states = _collect_decision_states(game, 50)
      seeds = [20260401 + index for index in range(len(states))]
      batched_results = dune_lib.batched_native_guided_step_with_policy_value(
          states=states,
          evaluator=native_evaluator,
          seeds=seeds,
          uct_c=5.0,
          max_simulations=32,
          max_world_samples=4,
          child_selection_policy="puct",
      )
      self.assertLen(batched_results, len(states))

      top_action_matches = 0
      total_variation_distances = []
      for index, (state, seed, result) in enumerate(
          zip(states, seeds, batched_results, strict=True)
      ):
        legacy_bot = dune_lib.create_native_guided_ismcts_bot(
            evaluator=native_evaluator,
            player_id=state.current_player(),
            seed=seed,
            uct_c=5.0,
            max_simulations=32,
            max_world_samples=4,
            child_selection_policy="puct",
        )
        legacy_policy, legacy_action, legacy_value = legacy_bot.step_with_policy_value(
            state
        )
        batched_policy, batched_action, batched_value, batched_value_count = result
        self.assertEqual(batched_value_count, 32)
        legacy_dense = dune_lib.sparse_policy_to_dense(
            legacy_policy, game.num_distinct_actions()
        )
        batched_dense = dune_lib.sparse_policy_to_dense(
            batched_policy, game.num_distinct_actions()
        )
        total_variation_distances.append(
            float(np.abs(legacy_dense - batched_dense).sum() / 2.0)
        )
        if int(np.argmax(legacy_dense)) == int(np.argmax(batched_dense)):
          top_action_matches += 1
        self.assertIn(int(batched_action), state.legal_actions())
        self.assertTrue(np.isfinite(float(batched_value)))
        self.assertTrue(np.isfinite(float(legacy_value)))
      self.assertGreaterEqual(top_action_matches, int(0.9 * len(states)))
      self.assertLessEqual(max(total_variation_distances), 0.15)

  def test_bootstrap_selfplay_writes_search_root_value_targets(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      selfplay_path = Path(__file__).with_name("dune_imperium_ismcts_selfplay.py")
      env = dict(os.environ)
      env["PYTHONPATH"] = os.environ.get("PYTHONPATH", "")
      output_dir = tmpdir / "bootstrap_selfplay"

      selfplay = subprocess.run(
          [
              sys.executable,
              str(selfplay_path),
              f"--output_dir={output_dir}",
              "--num_games=2",
              "--games_per_shard=1",
              "--max_simulations=8",
              "--max_world_samples=4",
              "--evaluator_type=heuristic",
              "--value_target_strategy=search_root",
          ],
          check=True,
          capture_output=True,
          env=env,
          text=True,
      )
      summary = json.loads(selfplay.stdout)
      metadata = json.loads((output_dir / "metadata.json").read_text())
      self.assertEqual(summary["return_mode"], "win_fast_vp")
      self.assertEqual(metadata["return_mode"], "win_fast_vp")
      self.assertEqual(summary["value_target_source"], "search_root")
      self.assertEqual(metadata["value_target_strategy_resolved"], "search_root")

      shard_paths = sorted(output_dir.rglob("shard_*.npz"))
      self.assertNotEmpty(shard_paths)
      with np.load(shard_paths[0]) as shard:
        self.assertEqual(int(shard["dataset_version"][0]), 3)
        self.assertEqual(
            str(np.asarray(shard["value_target_source"]).reshape(-1)[0]),
            "search_root",
        )
        players = shard["player"].astype(np.int64, copy=False)
        realized_returns = shard["returns"][
            np.arange(players.shape[0], dtype=np.int64), players
        ]
        self.assertTrue(
            np.any(
                np.abs(
                    shard["target_value"].astype(np.float32, copy=False)
                    - realized_returns.astype(np.float32, copy=False)
                )
                > 1e-5
            )
        )

  def test_python_guided_auto_falls_back_and_search_root_errors(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      checkpoint_path, _ = _make_checkpoint(tmpdir)
      selfplay_path = Path(__file__).with_name("dune_imperium_ismcts_selfplay.py")
      env = dict(os.environ)
      env["PYTHONPATH"] = os.environ.get("PYTHONPATH", "")

      auto_output_dir = tmpdir / "python_guided_auto"
      auto_run = subprocess.run(
          [
              sys.executable,
              str(selfplay_path),
              f"--output_dir={auto_output_dir}",
              "--num_games=1",
              "--games_per_shard=1",
              "--max_simulations=4",
              "--max_world_samples=2",
              "--evaluator_type=checkpoint",
              f"--policy_checkpoint={checkpoint_path}",
              "--guided_backend=python",
              "--value_target_strategy=auto",
              "--device=cpu",
          ],
          check=True,
          capture_output=True,
          env=env,
          text=True,
      )
      auto_summary = json.loads(auto_run.stdout)
      auto_metadata = json.loads((auto_output_dir / "metadata.json").read_text())
      self.assertEqual(auto_summary["value_target_source"], "terminal_return")
      self.assertEqual(
          auto_metadata["value_target_strategy_resolved"], "terminal_return"
      )

      error_output_dir = tmpdir / "python_guided_error"
      error_run = subprocess.run(
          [
              sys.executable,
              str(selfplay_path),
              f"--output_dir={error_output_dir}",
              "--num_games=1",
              "--games_per_shard=1",
              "--max_simulations=4",
              "--max_world_samples=2",
              "--evaluator_type=checkpoint",
              f"--policy_checkpoint={checkpoint_path}",
              "--guided_backend=python",
              "--value_target_strategy=search_root",
              "--device=cpu",
          ],
          check=False,
          capture_output=True,
          env=env,
          text=True,
      )
      self.assertNotEqual(error_run.returncode, 0)
      self.assertIn("search_root", error_run.stderr + error_run.stdout)

  def test_cpp_backend_entrypoints_smoke(self):
    if not dune_lib.torchscript_guided_enabled():
      self.skipTest("pyspiel was built without native TorchScript support.")
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      checkpoint_path, _ = _make_checkpoint(tmpdir)
      benchmark_path = Path(__file__).with_name("dune_imperium_benchmark.py")
      selfplay_path = Path(__file__).with_name("dune_imperium_ismcts_selfplay.py")
      eval_path = Path(__file__).with_name("dune_imperium_eval.py")
      env = dict(os.environ)
      env["PYTHONPATH"] = os.environ.get("PYTHONPATH", "")

      benchmark = subprocess.run(
          [
              sys.executable,
              str(benchmark_path),
              "--num_games=1",
              "--max_simulations=8",
              "--max_world_samples=4",
              "--evaluator_type=checkpoint",
              f"--policy_checkpoint={checkpoint_path}",
              "--guided_backend=cpp",
              "--device=cpu",
              "--profile_dune=true",
          ],
          check=True,
          capture_output=True,
          env=env,
          text=True,
      )
      benchmark_summary = json.loads(benchmark.stdout)
      self.assertEqual(benchmark_summary["guided_backend_resolved"], "cpp")
      self.assertIn("dune_perf_stats", benchmark_summary)

      output_dir = tmpdir / "selfplay"
      selfplay = subprocess.run(
          [
              sys.executable,
              str(selfplay_path),
              f"--output_dir={output_dir}",
              "--num_games=2",
              "--games_per_shard=1",
              "--max_simulations=8",
              "--max_world_samples=4",
              "--evaluator_type=checkpoint",
              f"--policy_checkpoint={checkpoint_path}",
              "--guided_backend=cpp",
              "--concurrent_games=2",
              "--device=cpu",
              "--profile_dune=true",
          ],
          check=True,
          capture_output=True,
          env=env,
          text=True,
      )
      summary = json.loads(selfplay.stdout)
      self.assertEqual(summary["return_mode"], "win_fast_vp")
      self.assertEqual(summary["guided_backend_resolved"], "cpp")
      self.assertEqual(summary["concurrent_games"], 2)
      self.assertEqual(summary["value_target_source"], "search_root")
      self.assertTrue((output_dir / "metadata.json").exists())
      self.assertTrue((output_dir / "run_summary.json").exists())
      self.assertIn("dune_perf_stats", summary)

      evaluation = subprocess.run(
          [
              sys.executable,
              str(eval_path),
              "--lineup="
              f"guided:{checkpoint_path}:8,heuristic_ismcts:8,student:{checkpoint_path}",
              "--games_per_rotation=1",
              "--guided_backend=cpp",
              "--concurrent_games=2",
              "--collect_diagnostics=false",
              "--device=cpu",
          ],
          check=True,
          capture_output=True,
          env=env,
          text=True,
      )
      eval_summary = json.loads(evaluation.stdout)
      self.assertEqual(eval_summary["return_mode"], "win_fast_vp")
      self.assertEqual(eval_summary["concurrent_games"], 2)
      self.assertFalse(eval_summary["collect_diagnostics"])

  def test_batched_and_legacy_selfplay_preserve_dataset_schema(self):
    if not dune_lib.torchscript_guided_enabled():
      self.skipTest("pyspiel was built without native TorchScript support.")
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      checkpoint_path, _ = _make_checkpoint(tmpdir)
      selfplay_path = Path(__file__).with_name("dune_imperium_ismcts_selfplay.py")
      env = dict(os.environ)
      env["PYTHONPATH"] = os.environ.get("PYTHONPATH", "")

      def run_selfplay(search_mode: str) -> tuple[dict[str, object], Path]:
        output_dir = tmpdir / search_mode
        completed = subprocess.run(
            [
                sys.executable,
                str(selfplay_path),
                f"--output_dir={output_dir}",
                "--num_games=2",
                "--games_per_shard=2",
                "--max_simulations=8",
                "--max_world_samples=4",
                "--evaluator_type=checkpoint",
                f"--policy_checkpoint={checkpoint_path}",
                "--guided_backend=cpp",
                f"--guided_search_mode={search_mode}",
                "--concurrent_games=2",
                "--device=cpu",
                "--progress_seconds=0",
            ],
            check=True,
            capture_output=True,
            env=env,
            text=True,
        )
        return json.loads(completed.stdout), output_dir

      legacy_summary, legacy_output_dir = run_selfplay("legacy")
      batched_summary, batched_output_dir = run_selfplay("batched")
      self.assertEqual(legacy_summary["value_target_source"], "search_root")
      self.assertEqual(batched_summary["value_target_source"], "search_root")
      self.assertEqual(legacy_summary["guided_search_mode_resolved"], "legacy")
      self.assertEqual(batched_summary["guided_search_mode_resolved"], "batched")

      for output_dir in (legacy_output_dir, batched_output_dir):
        shard_paths = sorted(output_dir.rglob("shard_*.npz"))
        self.assertNotEmpty(shard_paths)
        with np.load(shard_paths[0]) as shard:
          self.assertEqual(int(shard["dataset_version"][0]), 3)
          self.assertEqual(
              str(np.asarray(shard["value_target_source"]).reshape(-1)[0]),
              "search_root",
          )
          self.assertIn("game_id", shard)

  def test_search_root_selfplay_perf_regression_budget(self):
    if os.environ.get("DUNE_PERF_ACCEPTANCE") != "1":
      self.skipTest("Set DUNE_PERF_ACCEPTANCE=1 to run timing-sensitive checks.")

    selfplay_path = Path(__file__).with_name("dune_imperium_ismcts_selfplay.py")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.environ.get("PYTHONPATH", "")

    def run_selfplay(strategy: str, seed: int) -> float:
      with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp) / strategy
        completed = subprocess.run(
            [
                sys.executable,
                str(selfplay_path),
                f"--output_dir={output_dir}",
                "--num_games=4",
                "--games_per_shard=4",
                "--max_simulations=32",
                "--max_world_samples=4",
                "--evaluator_type=heuristic",
                f"--value_target_strategy={strategy}",
                "--progress_seconds=0",
                f"--seed={seed}",
            ],
            check=True,
            capture_output=True,
            env=env,
            text=True,
        )
        return float(json.loads(completed.stdout)["decisions_per_second"])

    baseline = [
        run_selfplay("terminal_return", seed)
        for seed in (20260329, 20260330, 20260331)
    ]
    search_root = [
        run_selfplay("search_root", seed)
        for seed in (20260329, 20260330, 20260331)
    ]
    baseline_median = statistics.median(baseline)
    search_root_median = statistics.median(search_root)
    self.assertGreaterEqual(
        search_root_median,
        baseline_median * 0.98,
        msg=(
            "search_root self-play throughput regressed beyond 2%: "
            f"baseline={baseline_median:.3f} decisions/s "
            f"search_root={search_root_median:.3f} decisions/s"
        ),
    )


if __name__ == "__main__":
  absltest.main()
