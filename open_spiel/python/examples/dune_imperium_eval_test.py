"""Tests for Dune: Imperium evaluation summary labeling."""

from __future__ import annotations

from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
import torch

from open_spiel.python.examples import dune_imperium_eval


def _ensure_flags_parsed():
  if not dune_imperium_eval.FLAGS.is_parsed():
    dune_imperium_eval.FLAGS(["dune_imperium_eval_test"])


class DuneImperiumEvalTest(absltest.TestCase):

  def test_build_bot_labels_keeps_unique_short_labels(self):
    labels = dune_imperium_eval.build_bot_labels([
        "student:/tmp/round_0005/model_0005.pt",
        "ismcts:128",
        "student:/tmp/round_0004/model_0004.pt",
    ])

    self.assertEqual(labels["student:/tmp/round_0005/model_0005.pt"],
                     "student:model_0005")
    self.assertEqual(labels["ismcts:128"], "ismcts_128")
    self.assertEqual(labels["student:/tmp/round_0004/model_0004.pt"],
                     "student:model_0004")

  def test_build_bot_labels_disambiguates_colliding_checkpoint_stems(self):
    round_5 = "student:/tmp/dune_expert_iteration/round_0005/policy.pt"
    round_4 = "student:/tmp/dune_expert_iteration/round_0004/policy.pt"

    labels = dune_imperium_eval.build_bot_labels([
        round_5,
        "ismcts:128",
        round_4,
    ])

    self.assertEqual(labels[round_5], round_5)
    self.assertEqual(labels["ismcts:128"], "ismcts_128")
    self.assertEqual(labels[round_4], round_4)

  @flagsaver.flagsaver(search_final_policy_type="max_visit_count")
  def test_build_bot_factory_uses_deterministic_policy_for_ismcts_eval(self):
    _ensure_flags_parsed()
    game = object()
    with mock.patch.object(
        dune_imperium_eval.dune_lib, "create_cpp_ismcts_bot", return_value="bot"
    ) as create_bot:
      factory = dune_imperium_eval.build_bot_factory("ismcts:128", "cpu", game)
      result = factory(player_id=2, seed=17)

    self.assertEqual(result, "bot")
    create_bot.assert_called_once_with(
        game=game,
        player_id=2,
        seed=17,
        uct_c=dune_imperium_eval.FLAGS.uct_c,
        max_simulations=128,
        max_world_samples=dune_imperium_eval.FLAGS.max_world_samples,
        evaluator_type="heuristic",
        rollout_count=dune_imperium_eval.FLAGS.rollout_count,
        final_policy_type="max_visit_count",
    )

  @flagsaver.flagsaver(
      guided_backend="cpp",
      search_final_policy_type="max_visit_count",
  )
  def test_build_bot_factory_uses_deterministic_policy_for_guided_eval(self):
    _ensure_flags_parsed()
    game = object()
    device = torch.device("cpu")
    with mock.patch.object(
        dune_imperium_eval.dune_lib, "resolve_device", return_value=device
    ), mock.patch.object(
        dune_imperium_eval.dune_lib, "resolve_guided_backend", return_value="cpp"
    ), mock.patch.object(
        dune_imperium_eval.dune_lib,
        "ensure_torchscript_checkpoint",
        return_value="/tmp/policy.ts.pt",
    ), mock.patch.object(
        dune_imperium_eval.dune_lib,
        "create_native_guided_evaluator",
        return_value="evaluator",
    ), mock.patch.object(
        dune_imperium_eval.dune_lib,
        "create_native_guided_ismcts_bot",
        return_value="guided-bot",
    ) as create_guided_bot:
      factory = dune_imperium_eval.build_bot_factory(
          "guided:/tmp/policy.pt:64", "cuda", game
      )
      result = factory(player_id=1, seed=23)

    self.assertEqual(result, "guided-bot")
    create_guided_bot.assert_called_once_with(
        evaluator="evaluator",
        player_id=1,
        seed=23,
        uct_c=dune_imperium_eval.FLAGS.uct_c,
        max_simulations=64,
        max_world_samples=dune_imperium_eval.FLAGS.max_world_samples,
        child_selection_policy=dune_imperium_eval.FLAGS.guided_child_selection_policy,
        final_policy_type="max_visit_count",
    )


if __name__ == "__main__":
  absltest.main()
