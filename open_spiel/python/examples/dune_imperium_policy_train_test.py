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

"""Tests for Dune: Imperium policy-training dataset handling."""

from __future__ import annotations

from pathlib import Path
import tempfile

from absl.testing import absltest
from absl.testing import flagsaver
import numpy as np
import torch

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib
from open_spiel.python.examples import dune_imperium_policy_train


def _structured_feature_row(record_id: int, game_id: int) -> dict[str, np.ndarray]:
  """Builds one deterministic structured feature row for trainer tests."""
  spec = dune_lib.structured_feature_spec()
  global_scalars = np.zeros(spec["global_scalar_count"], dtype=np.float32)
  global_scalars[0] = float(record_id)
  global_categories = np.zeros(spec["global_category_count"], dtype=np.int32)
  global_categories[0] = 1

  player_scalars = np.zeros(
      (spec["max_players"], spec["player_scalar_count"]), dtype=np.float32
  )
  player_scalars[0, 0] = 1.0
  player_scalars[0, 1] = float(game_id)
  player_categories = np.zeros(
      (spec["max_players"], spec["player_category_count"]), dtype=np.int32
  )
  board_counts = np.zeros(
      (spec["num_board_spaces"], spec["max_players"]), dtype=np.float32
  )
  row_cards = np.zeros(spec["imperium_row_size"], dtype=np.int32)
  self_cards = np.zeros(spec["self_card_count"], dtype=np.int32)
  self_card_mask = np.zeros(spec["self_card_count"], dtype=np.uint8)
  public_cards = np.zeros(spec["public_card_count"], dtype=np.int32)
  public_card_mask = np.zeros(spec["public_card_count"], dtype=np.uint8)
  private_info = np.zeros(spec["private_info_count"], dtype=np.int32)

  self_cards[0] = record_id + 1
  self_card_mask[0] = 1
  public_cards[0] = game_id + 1
  public_card_mask[0] = 1

  return {
      "global_scalars": global_scalars,
      "global_categories": global_categories,
      "player_scalars": player_scalars,
      "player_categories": player_categories,
      "board_counts": board_counts,
      "row_cards": row_cards,
      "self_cards": self_cards,
      "self_card_mask": self_card_mask,
      "public_cards": public_cards,
      "public_card_mask": public_card_mask,
      "private_info": private_info,
  }


def _write_sparse_structured_shard(
    output_dir: Path,
    *,
    record_ids: list[int],
    game_ids: list[int],
    value_target_source: str = "search_root",
    dataset_version: int = 3,
) -> None:
  """Writes a minimal structured sparse-policy shard used by the trainer tests."""
  output_dir.mkdir(parents=True, exist_ok=True)
  feature_columns = {key: [] for key in dune_lib.FEATURE_KEYS}
  for record_id, game_id in zip(record_ids, game_ids, strict=True):
    row = _structured_feature_row(record_id, game_id)
    for key in dune_lib.FEATURE_KEYS:
      feature_columns[key].append(row[key])

  num_records = len(record_ids)
  shard = {
      key: np.stack(values) for key, values in feature_columns.items()
  }
  shard.update({
      "policy_actions": np.asarray(
          [[record_id % 8] for record_id in record_ids], dtype=np.int16
      ),
      "policy_probs": np.ones((num_records, 1), dtype=np.float32),
      "policy_lengths": np.ones(num_records, dtype=np.int16),
      "target_value": np.asarray(game_ids, dtype=np.float32),
      "player": np.zeros(num_records, dtype=np.int16),
      "ply": np.arange(num_records, dtype=np.int16),
      "game_id": np.asarray(game_ids, dtype=np.int32),
      "seat": np.zeros(num_records, dtype=np.int8),
      "action_taken": np.zeros(num_records, dtype=np.int16),
      "returns": np.zeros((num_records, 3), dtype=np.float32),
      "num_actions": np.asarray([8], dtype=np.int32),
      "dataset_version": np.asarray([dataset_version], dtype=np.int32),
      "value_target_source": np.asarray([value_target_source]),
  })
  np.savez_compressed(output_dir / "shard_00000.npz", **shard)


def _record_ids_from_loader(loader) -> set[int]:
  return {
      int(loader.dataset[index]["global_scalars"][0])
      for index in range(len(loader.dataset))
  }


class DuneImperiumPolicyTrainTest(absltest.TestCase):

  def test_load_shards_keeps_round_namespaces_distinct(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      round1_data = tmpdir / "round_0001" / "data" / "worker_00"
      round2_data = tmpdir / "round_0002" / "data" / "worker_00"
      _write_sparse_structured_shard(
          round1_data,
          record_ids=[10, 11, 12, 13],
          game_ids=[0, 0, 1, 1],
      )
      _write_sparse_structured_shard(
          round2_data,
          record_ids=[20, 21, 22, 23],
          game_ids=[0, 0, 1, 1],
      )

      replay_dataset = dune_imperium_policy_train.load_shards([
          tmpdir / "round_0001" / "data",
          tmpdir / "round_0002" / "data",
      ])
      aggregated_dataset = dune_imperium_policy_train.load_shards([tmpdir])

      self.assertLen(np.unique(replay_dataset["split_group"]), 4)
      self.assertLen(np.unique(aggregated_dataset["split_group"]), 4)

  def test_build_dataloaders_splits_by_whole_games(self):
    with tempfile.TemporaryDirectory() as tmp:
      data_dir = Path(tmp) / "data" / "worker_00"
      _write_sparse_structured_shard(
          data_dir,
          record_ids=[0, 1, 2, 3, 4, 5],
          game_ids=[0, 0, 1, 1, 2, 2],
      )

      dataset = dune_imperium_policy_train.load_shards([data_dir.parent])
      record_to_group = {
          int(record_id): int(group_id)
          for record_id, group_id in zip(
              dataset["global_scalars"][:, 0].astype(np.int64).tolist(),
              dataset["split_group"].tolist(),
              strict=True,
          )
      }

      with flagsaver.flagsaver(
          seed=7,
          train_fraction=0.5,
          batch_size=8,
          max_samples=0,
      ):
        train_loader, val_loader, _, _, split_stats = (
            dune_imperium_policy_train.build_dataloaders(
                dataset, torch.device("cpu")
            )
        )

      train_record_ids = _record_ids_from_loader(train_loader)
      val_record_ids = _record_ids_from_loader(val_loader)
      train_groups = {record_to_group[record_id] for record_id in train_record_ids}
      val_groups = {record_to_group[record_id] for record_id in val_record_ids}

      self.assertNotEmpty(train_groups)
      self.assertNotEmpty(val_groups)
      self.assertEmpty(train_groups & val_groups)
      self.assertEqual(split_stats["games"], 3)
      self.assertEqual(split_stats["train_examples"] + split_stats["val_examples"], 6)
      self.assertEqual(split_stats["train_games"] + split_stats["val_games"], 3)

  def test_max_samples_keeps_whole_games(self):
    with tempfile.TemporaryDirectory() as tmp:
      data_dir = Path(tmp) / "data" / "worker_00"
      _write_sparse_structured_shard(
          data_dir,
          record_ids=[0, 1, 2, 3, 4, 5],
          game_ids=[0, 0, 1, 1, 2, 2],
      )

      dataset = dune_imperium_policy_train.load_shards([data_dir.parent])
      group_to_record_ids: dict[int, set[int]] = {}
      for record_id, group_id in zip(
          dataset["global_scalars"][:, 0].astype(np.int64).tolist(),
          dataset["split_group"].tolist(),
          strict=True,
      ):
        group_to_record_ids.setdefault(int(group_id), set()).add(int(record_id))

      with flagsaver.flagsaver(
          seed=11,
          train_fraction=0.5,
          batch_size=8,
          max_samples=3,
      ):
        train_loader, val_loader, _, _, split_stats = (
            dune_imperium_policy_train.build_dataloaders(
                dataset, torch.device("cpu")
            )
        )

      selected_record_ids = _record_ids_from_loader(train_loader) | _record_ids_from_loader(
          val_loader
      )
      selected_groups = {
          group_id
          for group_id, record_ids in group_to_record_ids.items()
          if record_ids & selected_record_ids
      }
      expected_selected = set().union(
          *(group_to_record_ids[group_id] for group_id in selected_groups)
      )

      self.assertEqual(selected_record_ids, expected_selected)
      self.assertLessEqual(split_stats["examples"], 6)
      self.assertGreaterEqual(split_stats["games"], len(selected_groups))

  def test_load_shards_rejects_legacy_versions(self):
    with tempfile.TemporaryDirectory() as tmp:
      data_dir = Path(tmp) / "data" / "worker_00"
      _write_sparse_structured_shard(
          data_dir,
          record_ids=[0, 1],
          game_ids=[0, 0],
          dataset_version=2,
      )

      with self.assertRaisesRegex(ValueError, "dataset_version=3"):
        dune_imperium_policy_train.load_shards([data_dir.parent])


if __name__ == "__main__":
  absltest.main()
