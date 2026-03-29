"""Tests for Dune: Imperium evaluation summary labeling."""

from __future__ import annotations

from absl.testing import absltest

from open_spiel.python.examples import dune_imperium_eval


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


if __name__ == "__main__":
  absltest.main()
