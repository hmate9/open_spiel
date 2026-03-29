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

from open_spiel.python.examples import dune_imperium_policy_train


def _write_sparse_shard(
    output_dir: Path,
    *,
    record_ids: list[int],
    game_ids: list[int],
    value_target_source: str | None = None,
) -> None:
  """Writes a minimal sparse-policy shard used by the trainer tests."""
  output_dir.mkdir(parents=True, exist_ok=True)
  num_records = len(record_ids)
  observations = np.asarray(
      [[float(record_id), float(game_id)] for record_id, game_id in zip(
          record_ids, game_ids, strict=True
      )],
      dtype=np.float32,
  )
  policy_actions = np.asarray(
      [[record_id % 8] for record_id in record_ids], dtype=np.int16
  )
  policy_probs = np.ones((num_records, 1), dtype=np.float32)
  policy_lengths = np.ones(num_records, dtype=np.int16)
  target_value = np.asarray(game_ids, dtype=np.float32)
  player = np.zeros(num_records, dtype=np.int16)
  ply = np.arange(num_records, dtype=np.int16)
  seat = np.zeros(num_records, dtype=np.int8)
  action_taken = np.zeros(num_records, dtype=np.int16)
  returns = np.zeros((num_records, 3), dtype=np.float32)
  shard = {
      "observation": observations,
      "policy_actions": policy_actions,
      "policy_probs": policy_probs,
      "policy_lengths": policy_lengths,
      "target_value": target_value,
      "player": player,
      "ply": ply,
      "game_id": np.asarray(game_ids, dtype=np.int32),
      "seat": seat,
      "action_taken": action_taken,
      "returns": returns,
      "num_actions": np.asarray([8], dtype=np.int32),
      "observation_size": np.asarray([2], dtype=np.int32),
  }
  if value_target_source is not None:
    shard["dataset_version"] = np.asarray([2], dtype=np.int32)
    shard["value_target_source"] = np.asarray([value_target_source])
  np.savez_compressed(output_dir / "shard_00000.npz", **shard)


def _write_dense_shard(
    output_dir: Path,
    *,
    record_ids: list[int],
    game_ids: list[int],
    value_target_source: str | None = None,
) -> None:
  """Writes a minimal dense-policy shard used by the trainer tests."""
  output_dir.mkdir(parents=True, exist_ok=True)
  num_records = len(record_ids)
  observations = np.asarray(
      [[float(record_id), float(game_id)] for record_id, game_id in zip(
          record_ids, game_ids, strict=True
      )],
      dtype=np.float32,
  )
  legal_mask = np.zeros((num_records, 8), dtype=np.uint8)
  target_policy = np.zeros((num_records, 8), dtype=np.float32)
  for row, record_id in enumerate(record_ids):
    action = record_id % 8
    legal_mask[row, action] = 1
    target_policy[row, action] = 1.0
  target_value = np.asarray(game_ids, dtype=np.float32)
  player = np.zeros(num_records, dtype=np.int16)
  ply = np.arange(num_records, dtype=np.int16)
  seat = np.zeros(num_records, dtype=np.int8)
  action_taken = np.zeros(num_records, dtype=np.int16)
  returns = np.zeros((num_records, 3), dtype=np.float32)
  shard = {
      "observation": observations,
      "legal_mask": legal_mask,
      "target_policy": target_policy,
      "target_value": target_value,
      "player": player,
      "ply": ply,
      "game_id": np.asarray(game_ids, dtype=np.int32),
      "seat": seat,
      "action_taken": action_taken,
      "returns": returns,
      "num_actions": np.asarray([8], dtype=np.int32),
      "observation_size": np.asarray([2], dtype=np.int32),
  }
  if value_target_source is not None:
    shard["dataset_version"] = np.asarray([2], dtype=np.int32)
    shard["value_target_source"] = np.asarray([value_target_source])
  np.savez_compressed(output_dir / "shard_00000.npz", **shard)


def _record_ids_from_loader(loader) -> set[int]:
  observations = loader.dataset.tensors[0].numpy()
  return {int(record_id) for record_id in observations[:, 0].tolist()}


class DuneImperiumPolicyTrainTest(absltest.TestCase):

  def test_load_shards_keeps_round_namespaces_distinct(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmpdir = Path(tmp)
      round1_data = tmpdir / "round_0001" / "data" / "worker_00"
      round2_data = tmpdir / "round_0002" / "data" / "worker_00"
      _write_sparse_shard(
          round1_data,
          record_ids=[10, 11, 12, 13],
          game_ids=[0, 0, 1, 1],
      )
      _write_sparse_shard(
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
      _write_sparse_shard(
          data_dir,
          record_ids=[0, 1, 2, 3, 4, 5],
          game_ids=[0, 0, 1, 1, 2, 2],
      )

      dataset = dune_imperium_policy_train.load_shards([data_dir.parent])
      record_to_group = {
          int(record_id): int(group_id)
          for record_id, group_id in zip(
              dataset["observation"][:, 0].astype(np.int64).tolist(),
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
      _write_sparse_shard(
          data_dir,
          record_ids=[0, 1, 2, 3, 4, 5],
          game_ids=[0, 0, 1, 1, 2, 2],
      )

      dataset = dune_imperium_policy_train.load_shards([data_dir.parent])
      group_to_record_ids: dict[int, set[int]] = {}
      for record_id, group_id in zip(
          dataset["observation"][:, 0].astype(np.int64).tolist(),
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
        train_loader, val_loader, _, _, _ = (
            dune_imperium_policy_train.build_dataloaders(
                dataset, torch.device("cpu")
            )
        )

      selected_record_ids = _record_ids_from_loader(train_loader) | _record_ids_from_loader(
          val_loader
      )
      selected_groups = set()
      for group_id, record_ids in group_to_record_ids.items():
        if selected_record_ids & record_ids:
          selected_groups.add(group_id)
          self.assertTrue(record_ids <= selected_record_ids)
      self.assertLen(selected_groups, 2)

  def test_load_shards_defaults_legacy_value_target_source(self):
    with tempfile.TemporaryDirectory() as tmp:
      data_dir = Path(tmp) / "data" / "worker_00"
      _write_sparse_shard(
          data_dir,
          record_ids=[0, 1],
          game_ids=[0, 0],
      )

      dataset = dune_imperium_policy_train.load_shards([data_dir.parent])
      self.assertEqual(dataset["dataset_version"], 1)
      self.assertEqual(
          dataset["value_target_source"], "terminal_return_legacy"
      )

  def test_load_shards_accepts_search_root_value_target_source(self):
    with tempfile.TemporaryDirectory() as tmp:
      data_dir = Path(tmp) / "data" / "worker_00"
      _write_sparse_shard(
          data_dir,
          record_ids=[0, 1],
          game_ids=[0, 0],
          value_target_source="search_root",
      )

      dataset = dune_imperium_policy_train.load_shards([data_dir.parent])
      self.assertEqual(dataset["dataset_version"], 2)
      self.assertEqual(dataset["value_target_source"], "search_root")

  def test_load_shards_accepts_legacy_dense_policy_shards(self):
    with tempfile.TemporaryDirectory() as tmp:
      data_dir = Path(tmp) / "data" / "worker_00"
      _write_dense_shard(
          data_dir,
          record_ids=[0, 1],
          game_ids=[0, 0],
      )

      dataset = dune_imperium_policy_train.load_shards([data_dir.parent])
      self.assertEqual(dataset["policy_format"], "dense")
      self.assertEqual(
          dataset["value_target_source"], "terminal_return_legacy"
      )

  def test_load_shards_rejects_mixed_value_target_sources(self):
    with tempfile.TemporaryDirectory() as tmp:
      legacy_dir = Path(tmp) / "legacy" / "data" / "worker_00"
      search_root_dir = Path(tmp) / "search_root" / "data" / "worker_00"
      _write_sparse_shard(
          legacy_dir,
          record_ids=[0, 1],
          game_ids=[0, 0],
      )
      _write_sparse_shard(
          search_root_dir,
          record_ids=[2, 3],
          game_ids=[1, 1],
          value_target_source="search_root",
      )

      with self.assertRaisesRegex(ValueError, "Mixed value target sources"):
        dune_imperium_policy_train.load_shards(
            [legacy_dir.parent, search_root_dir.parent]
        )


if __name__ == "__main__":
  absltest.main()
