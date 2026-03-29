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
import subprocess
import sys
import tempfile

from absl.testing import absltest
import numpy as np
import pyspiel
import torch

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib


def _make_checkpoint(tmpdir: Path) -> tuple[Path, dune_lib.DunePolicyNet]:
  game = pyspiel.load_game(dune_lib.build_game_string())
  torch.manual_seed(7)
  model = dune_lib.DunePolicyNet(
      observation_size=game.observation_tensor_shape()[0],
      num_actions=game.num_distinct_actions(),
      hidden_sizes=(64, 64),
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
      self.assertEqual(summary["guided_backend_resolved"], "cpp")
      self.assertEqual(summary["concurrent_games"], 2)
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
      self.assertEqual(eval_summary["concurrent_games"], 2)
      self.assertFalse(eval_summary["collect_diagnostics"])


if __name__ == "__main__":
  absltest.main()
