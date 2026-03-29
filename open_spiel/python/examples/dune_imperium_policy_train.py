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

"""Train a distilled Dune: Imperium policy/value network from ISMCTS data."""

from __future__ import annotations

import json
from pathlib import Path
import time

from absl import app
from absl import flags
from absl import logging
import numpy as np
import torch
from torch.utils import data

from open_spiel.python.examples import dune_imperium_policy_lib as dune_lib


FLAGS = flags.FLAGS
VALUE_TARGET_SOURCE_TERMINAL_RETURN_LEGACY = "terminal_return_legacy"

flags.DEFINE_string(
    "dataset_dir",
    "/tmp/dune_imperium_ismcts",
    "Directory containing `.npz` self-play shards.",
)
flags.DEFINE_multi_string(
    "dataset_dirs",
    [],
    "Optional repeatable dataset roots. When set, shards are loaded from all "
    "of them in order. This is useful for replaying multiple self-play rounds "
    "without folding archived or unrelated directories into the training set.",
)
flags.DEFINE_string(
    "output_path",
    "/tmp/dune_imperium_policy.pt",
    "Checkpoint path for the best validation model.",
)
flags.DEFINE_string(
    "torchscript_output_path",
    "",
    "Optional TorchScript export path for the best validation checkpoint.",
)
flags.DEFINE_integer("seed", 20260328, "Random seed for train/validation split.")
flags.DEFINE_string("device", "auto", "Training device: auto, cpu, cuda, or mps.")
flags.DEFINE_integer("batch_size", 1024, "Mini-batch size.")
flags.DEFINE_integer("epochs", 50, "Maximum number of training epochs.")
flags.DEFINE_string(
    "hidden_sizes",
    "1024,1024,1024,1024",
    "Comma-separated hidden layer sizes for the distilled policy net.",
)
flags.DEFINE_float("learning_rate", 3e-4, "AdamW learning rate.")
flags.DEFINE_float("weight_decay", 1e-4, "AdamW weight decay.")
flags.DEFINE_float("value_weight", 0.25, "Multiplier for the value loss.")
flags.DEFINE_float(
    "train_fraction",
    0.9,
    "Approximate fraction of examples assigned to training after grouped "
    "whole-game splitting.",
)
flags.DEFINE_integer(
    "patience", 5, "Number of bad validation epochs before early stopping."
)
flags.DEFINE_integer(
    "max_samples",
    0,
    "Optional approximate cap on the number of records loaded from disk. Use 0 "
    "for all. Sampling preserves whole games.",
)


def resolve_dataset_dirs() -> list[Path]:
  dataset_dirs = [Path(path) for path in FLAGS.dataset_dirs if path.strip()]
  if dataset_dirs:
    return dataset_dirs
  return [Path(FLAGS.dataset_dir)]


def _split_namespace(dataset_dir: Path, shard_path: Path) -> str:
  """Returns the round-level namespace used for grouped train/val splits."""
  current = shard_path.parent
  namespace_root = dataset_dir
  while True:
    if current.name == "data":
      namespace_root = current
      break
    if current == dataset_dir:
      break
    parent = current.parent
    if parent == current:
      break
    current = parent
  try:
    relative = namespace_root.relative_to(dataset_dir)
  except ValueError:
    return namespace_root.as_posix()
  if relative == Path("."):
    return "."
  return relative.as_posix()


def _shard_dataset_version(shard) -> int:
  if "dataset_version" not in shard.files:
    return 1
  return int(np.asarray(shard["dataset_version"]).reshape(-1)[0])


def _shard_value_target_source(shard) -> str:
  if "value_target_source" not in shard.files:
    return VALUE_TARGET_SOURCE_TERMINAL_RETURN_LEGACY
  return str(np.asarray(shard["value_target_source"]).reshape(-1)[0])


def load_shards(dataset_dirs: list[Path]) -> dict[str, np.ndarray]:
  if not dataset_dirs:
    raise ValueError("Expected at least one dataset directory.")

  observation = []
  legal_mask = []
  target_policy = []
  policy_actions = []
  policy_probs = []
  policy_lengths = []
  target_value = []
  player = []
  ply = []
  game_id = []
  split_group = []
  seat = []
  action_taken = []
  returns = []
  num_actions = None
  observation_size = None
  policy_format = None
  dataset_version = 1
  value_target_source = None
  namespace_ids: dict[tuple[int, str], int] = {}

  for dataset_index, dataset_dir in enumerate(dataset_dirs):
    shard_paths = sorted(
        path for path in dataset_dir.rglob("shard_*.npz") if path.is_file()
    )
    if not shard_paths:
      raise ValueError(f"No dataset shards found under {dataset_dir}.")
    for shard_path in shard_paths:
      namespace = _split_namespace(dataset_dir, shard_path)
      namespace_key = (dataset_index, namespace)
      namespace_id = namespace_ids.setdefault(namespace_key, len(namespace_ids))
      with np.load(shard_path) as shard:
        shard_dataset_version = _shard_dataset_version(shard)
        shard_value_target_source = _shard_value_target_source(shard)
        dataset_version = max(dataset_version, shard_dataset_version)
        if value_target_source is None:
          value_target_source = shard_value_target_source
        elif shard_value_target_source != value_target_source:
          raise ValueError(
              f"Mixed value target sources across shards: expected "
              f"{value_target_source}, got {shard_value_target_source} in "
              f"{shard_path}."
          )
        observation.append(shard["observation"].astype(np.float32, copy=False))
        shard_policy_format = (
            "sparse" if "policy_actions" in shard.files else "dense"
        )
        if policy_format is None:
          policy_format = shard_policy_format
        elif shard_policy_format != policy_format:
          raise ValueError(
              f"Mixed shard policy formats in {dataset_dir}: expected "
              f"{policy_format}, got {shard_policy_format} in {shard_path}."
          )
        if shard_policy_format == "sparse":
          policy_actions.append(
              shard["policy_actions"].astype(np.int16, copy=False)
          )
          policy_probs.append(
              shard["policy_probs"].astype(np.float32, copy=False)
          )
          policy_lengths.append(
              shard["policy_lengths"].astype(np.int16, copy=False)
          )
        else:
          legal_mask.append(shard["legal_mask"].astype(np.bool_, copy=False))
          target_policy.append(
              shard["target_policy"].astype(np.float32, copy=False)
          )
        target_value.append(shard["target_value"].astype(np.float32, copy=False))
        player.append(shard["player"].astype(np.int16, copy=False))
        ply.append(shard["ply"].astype(np.int16, copy=False))
        shard_game_ids = shard["game_id"].astype(np.int32, copy=False)
        game_id.append(shard_game_ids)
        # The namespace keeps rounds distinct when replay loads several datasets
        # whose per-round game_id ranges all start from zero.
        split_group.append(
            (np.int64(namespace_id) << 32)
            | (shard_game_ids.astype(np.int64, copy=False) & np.int64(0xFFFFFFFF))
        )
        seat.append(shard["seat"].astype(np.int8, copy=False))
        action_taken.append(shard["action_taken"].astype(np.int16, copy=False))
        returns.append(shard["returns"].astype(np.float32, copy=False))
        shard_num_actions = int(shard["num_actions"][0])
        shard_observation_size = int(shard["observation_size"][0])
        if num_actions is None:
          num_actions = shard_num_actions
          observation_size = shard_observation_size
        if (
            shard_num_actions != num_actions
            or shard_observation_size != observation_size
        ):
          raise ValueError(f"Incompatible shard metadata in {shard_path}.")

  result = {
      "observation": np.concatenate(observation, axis=0),
      "target_value": np.concatenate(target_value, axis=0),
      "player": np.concatenate(player, axis=0),
      "ply": np.concatenate(ply, axis=0),
      "game_id": np.concatenate(game_id, axis=0),
      "split_group": np.concatenate(split_group, axis=0),
      "seat": np.concatenate(seat, axis=0),
      "action_taken": np.concatenate(action_taken, axis=0),
      "returns": np.concatenate(returns, axis=0),
      "dataset_version": int(dataset_version),
      "num_actions": np.asarray([num_actions], dtype=np.int32),
      "observation_size": np.asarray([observation_size], dtype=np.int32),
      "policy_format": policy_format or "dense",
      "value_target_source": (
          value_target_source or VALUE_TARGET_SOURCE_TERMINAL_RETURN_LEGACY
      ),
  }
  if result["policy_format"] == "sparse":
    max_policy_width = max(actions.shape[1] for actions in policy_actions)
    padded_actions = []
    padded_probs = []
    for actions, probs in zip(policy_actions, policy_probs, strict=True):
      if actions.shape[1] == max_policy_width:
        padded_actions.append(actions)
        padded_probs.append(probs)
        continue
      pad_width = max_policy_width - actions.shape[1]
      padded_actions.append(
          np.pad(actions, ((0, 0), (0, pad_width)), constant_values=0)
      )
      padded_probs.append(
          np.pad(probs, ((0, 0), (0, pad_width)), constant_values=0.0)
      )
    result["policy_actions"] = np.concatenate(padded_actions, axis=0)
    result["policy_probs"] = np.concatenate(padded_probs, axis=0)
    result["policy_lengths"] = np.concatenate(policy_lengths, axis=0)
  else:
    result["legal_mask"] = np.concatenate(legal_mask, axis=0)
    result["target_policy"] = np.concatenate(target_policy, axis=0)
  return result


def _select_examples_by_group_limit(
    split_groups: np.ndarray,
    max_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
  """Samples whole games until the approximate record cap is reached."""
  unique_groups, inverse, counts = np.unique(
      split_groups, return_inverse=True, return_counts=True
  )
  selected_group_positions = []
  selected_examples = 0
  for group_position in rng.permutation(unique_groups.shape[0]):
    if selected_group_positions and selected_examples >= max_samples:
      break
    selected_group_positions.append(int(group_position))
    selected_examples += int(counts[group_position])
  selected_mask = np.isin(
      inverse, np.asarray(selected_group_positions, dtype=np.int64)
  )
  return np.flatnonzero(selected_mask)


def _group_train_val_split_indices(
    split_groups: np.ndarray,
    train_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
  """Splits a dataset by whole self-play games instead of decision records."""
  total_examples = split_groups.shape[0]
  unique_groups, inverse, counts = np.unique(
      split_groups, return_inverse=True, return_counts=True
  )
  total_groups = int(unique_groups.shape[0])
  if total_groups <= 1:
    logging.warning(
        "Only %d unique game(s) found; validation will reuse training data.",
        total_groups,
    )
    train_indices = np.arange(total_examples, dtype=np.int64)
    return train_indices, train_indices[:1], total_groups, total_groups, total_groups

  target_train_examples = max(1, int(total_examples * train_fraction))
  group_order = rng.permutation(total_groups)
  train_group_positions = []
  train_examples = 0
  for order_index, group_position in enumerate(group_order):
    groups_remaining = total_groups - order_index
    if train_group_positions and train_examples >= target_train_examples:
      break
    # Always leave at least one full game for validation.
    if groups_remaining == 1 and train_group_positions:
      break
    train_group_positions.append(int(group_position))
    train_examples += int(counts[group_position])
  if not train_group_positions:
    train_group_positions.append(int(group_order[0]))

  train_group_mask = np.zeros(total_groups, dtype=np.bool_)
  train_group_mask[np.asarray(train_group_positions, dtype=np.int64)] = True
  if train_group_mask.all():
    train_group_mask[int(group_order[-1])] = False
  val_group_mask = ~train_group_mask

  train_indices = np.flatnonzero(train_group_mask[inverse])
  val_indices = np.flatnonzero(val_group_mask[inverse])
  if val_indices.size == 0:
    val_indices = train_indices[:1]
  return (
      train_indices,
      val_indices,
      total_groups,
      int(train_group_mask.sum()),
      int(val_group_mask.sum()),
  )


def build_dataloaders(dataset: dict[str, np.ndarray], device: torch.device):
  del device  # Data is moved to the device per batch to keep host RAM simple.
  rng = np.random.default_rng(FLAGS.seed)
  policy_format = str(dataset.get("policy_format", "dense"))
  total_examples = dataset["observation"].shape[0]
  split_groups = dataset["split_group"]
  if FLAGS.max_samples > 0 and total_examples > FLAGS.max_samples:
    selected = _select_examples_by_group_limit(
        split_groups, FLAGS.max_samples, rng
    )
    for key, value in list(dataset.items()):
      if key in {
          "dataset_version",
          "num_actions",
          "observation_size",
          "policy_format",
          "value_target_source",
      }:
        continue
      dataset[key] = value[selected]
    total_examples = dataset["observation"].shape[0]
    split_groups = dataset["split_group"]

  (
      train_indices,
      val_indices,
      total_groups,
      train_group_count,
      val_group_count,
  ) = _group_train_val_split_indices(split_groups, FLAGS.train_fraction, rng)

  train_values = dataset["target_value"][train_indices]
  value_mean = float(train_values.mean())
  value_std = float(train_values.std())
  if value_std < 1e-6:
    value_std = 1.0

  def tensorize(indices: np.ndarray) -> data.TensorDataset:
    observations = torch.from_numpy(dataset["observation"][indices])
    target_values = torch.from_numpy(
        (dataset["target_value"][indices] - value_mean) / value_std
    )
    if policy_format == "sparse":
      return data.TensorDataset(
          observations,
          torch.from_numpy(dataset["policy_actions"][indices]),
          torch.from_numpy(dataset["policy_probs"][indices]),
          torch.from_numpy(dataset["policy_lengths"][indices]),
          target_values,
      )
    return data.TensorDataset(
        observations,
        torch.from_numpy(dataset["legal_mask"][indices]),
        torch.from_numpy(dataset["target_policy"][indices]),
        target_values,
    )

  train_loader = data.DataLoader(
      tensorize(train_indices),
      batch_size=FLAGS.batch_size,
      shuffle=True,
      drop_last=False,
  )
  val_loader = data.DataLoader(
      tensorize(val_indices),
      batch_size=FLAGS.batch_size,
      shuffle=False,
      drop_last=False,
  )
  split_stats = {
      "examples": total_examples,
      "games": total_groups,
      "train_examples": int(train_indices.size),
      "val_examples": int(val_indices.size),
      "train_games": train_group_count,
      "val_games": val_group_count,
      "policy_format": policy_format,
      "value_target_source": str(dataset["value_target_source"]),
  }
  return (
      train_loader,
      val_loader,
      value_mean,
      value_std,
      split_stats,
  )


def dense_policy_loss(
    logits: torch.Tensor,
    legal_masks: torch.Tensor,
    target_policies: torch.Tensor,
) -> torch.Tensor:
  masked_logits = dune_lib.apply_legal_mask(logits, legal_masks)
  normalized_targets = target_policies / target_policies.sum(
      dim=-1, keepdim=True
  ).clamp_min(1e-8)
  log_probs = torch.log_softmax(masked_logits, dim=-1)
  return -(normalized_targets * log_probs).sum(dim=-1).mean()


def sparse_policy_loss(
    logits: torch.Tensor,
    policy_actions: torch.Tensor,
    policy_probs: torch.Tensor,
    policy_lengths: torch.Tensor,
) -> torch.Tensor:
  gathered_logits = logits.gather(1, policy_actions.to(torch.int64))
  policy_lengths = policy_lengths.to(torch.int64)
  policy_probs = policy_probs.to(logits.dtype)
  action_positions = torch.arange(
      policy_actions.shape[1], device=logits.device
  ).unsqueeze(0)
  valid_mask = action_positions < policy_lengths.unsqueeze(1)
  masked_logits = gathered_logits.masked_fill(
      ~valid_mask, torch.finfo(logits.dtype).min
  )
  normalized_targets = policy_probs / policy_probs.sum(
      dim=-1, keepdim=True
  ).clamp_min(1e-8)
  log_probs = torch.log_softmax(masked_logits, dim=-1)
  return -(
      (normalized_targets * log_probs).masked_fill(~valid_mask, 0.0).sum(dim=-1)
  ).mean()


def evaluate_epoch(
    model: dune_lib.DunePolicyNet,
    loader: data.DataLoader,
    device: torch.device,
    policy_format: str,
) -> tuple[float, float, float]:
  total_policy_loss = 0.0
  total_value_loss = 0.0
  total_examples = 0
  model.eval()
  with torch.inference_mode():
    if policy_format == "sparse":
      for observations, policy_actions, policy_probs, policy_lengths, target_values in loader:
        observations = observations.to(device)
        policy_actions = policy_actions.to(device)
        policy_probs = policy_probs.to(device)
        policy_lengths = policy_lengths.to(device)
        target_values = target_values.to(device)

        logits, values = model(observations)
        policy_loss = sparse_policy_loss(
            logits, policy_actions, policy_probs, policy_lengths
        )
        value_loss = torch.mean((values - target_values) ** 2)

        batch_size = observations.shape[0]
        total_examples += batch_size
        total_policy_loss += float(policy_loss) * batch_size
        total_value_loss += float(value_loss) * batch_size
    else:
      for observations, legal_masks, target_policies, target_values in loader:
        observations = observations.to(device)
        legal_masks = legal_masks.to(device)
        target_policies = target_policies.to(device)
        target_values = target_values.to(device)

        logits, values = model(observations)
        policy_loss = dense_policy_loss(logits, legal_masks, target_policies)
        value_loss = torch.mean((values - target_values) ** 2)

        batch_size = observations.shape[0]
        total_examples += batch_size
        total_policy_loss += float(policy_loss) * batch_size
        total_value_loss += float(value_loss) * batch_size

  average_policy_loss = total_policy_loss / max(total_examples, 1)
  average_value_loss = total_value_loss / max(total_examples, 1)
  total_loss = average_policy_loss + FLAGS.value_weight * average_value_loss
  return total_loss, average_policy_loss, average_value_loss


def main(argv: list[str]) -> None:
  del argv
  device = dune_lib.resolve_device(FLAGS.device)
  dataset_dirs = resolve_dataset_dirs()
  output_path = Path(FLAGS.output_path)
  output_path.parent.mkdir(parents=True, exist_ok=True)

  dataset = load_shards(dataset_dirs)
  observation_size = int(dataset["observation_size"][0])
  num_actions = int(dataset["num_actions"][0])
  hidden_sizes = dune_lib.parse_hidden_sizes(FLAGS.hidden_sizes)
  (
      train_loader,
      val_loader,
      value_mean,
      value_std,
      split_stats,
  ) = build_dataloaders(dataset, device)
  policy_format = str(split_stats["policy_format"])
  value_target_source = str(split_stats["value_target_source"])

  torch.manual_seed(FLAGS.seed)
  model = dune_lib.DunePolicyNet(
      observation_size=observation_size,
      num_actions=num_actions,
      hidden_sizes=hidden_sizes,
  ).to(device)
  optimizer = torch.optim.AdamW(
      model.parameters(),
      lr=FLAGS.learning_rate,
      weight_decay=FLAGS.weight_decay,
  )
  total_steps = max(1, FLAGS.epochs * len(train_loader))
  best_val_loss = float("inf")
  best_epoch = -1
  bad_epochs = 0
  global_step = 0
  start_time = time.perf_counter()

  logging.info(
      "Loaded %d examples from %d dataset root(s) spanning %d games; "
      "train_examples=%d val_examples=%d train_games=%d val_games=%d "
      "observation_size=%d num_actions=%d parameters=%d",
      int(split_stats["examples"]),
      len(dataset_dirs),
      int(split_stats["games"]),
      int(split_stats["train_examples"]),
      int(split_stats["val_examples"]),
      int(split_stats["train_games"]),
      int(split_stats["val_games"]),
      observation_size,
      num_actions,
      dune_lib.count_parameters(model),
  )

  for epoch in range(FLAGS.epochs):
    model.train()
    epoch_policy_loss = 0.0
    epoch_value_loss = 0.0
    epoch_examples = 0

    if policy_format == "sparse":
      for observations, policy_actions, policy_probs, policy_lengths, target_values in train_loader:
        observations = observations.to(device)
        policy_actions = policy_actions.to(device)
        policy_probs = policy_probs.to(device)
        policy_lengths = policy_lengths.to(device)
        target_values = target_values.to(device)

        lr_scale = dune_lib.cosine_decay_multiplier(global_step, total_steps)
        for param_group in optimizer.param_groups:
          param_group["lr"] = FLAGS.learning_rate * lr_scale

        logits, values = model(observations)
        policy_loss = sparse_policy_loss(
            logits, policy_actions, policy_probs, policy_lengths
        )
        value_loss = torch.mean((values - target_values) ** 2)
        loss = policy_loss + FLAGS.value_weight * value_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = observations.shape[0]
        epoch_examples += batch_size
        epoch_policy_loss += float(policy_loss.detach()) * batch_size
        epoch_value_loss += float(value_loss.detach()) * batch_size
        global_step += 1
    else:
      for observations, legal_masks, target_policies, target_values in train_loader:
        observations = observations.to(device)
        legal_masks = legal_masks.to(device)
        target_policies = target_policies.to(device)
        target_values = target_values.to(device)

        lr_scale = dune_lib.cosine_decay_multiplier(global_step, total_steps)
        for param_group in optimizer.param_groups:
          param_group["lr"] = FLAGS.learning_rate * lr_scale

        logits, values = model(observations)
        policy_loss = dense_policy_loss(logits, legal_masks, target_policies)
        value_loss = torch.mean((values - target_values) ** 2)
        loss = policy_loss + FLAGS.value_weight * value_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = observations.shape[0]
        epoch_examples += batch_size
        epoch_policy_loss += float(policy_loss.detach()) * batch_size
        epoch_value_loss += float(value_loss.detach()) * batch_size
        global_step += 1

    train_policy_loss = epoch_policy_loss / max(epoch_examples, 1)
    train_value_loss = epoch_value_loss / max(epoch_examples, 1)
    train_total_loss = train_policy_loss + FLAGS.value_weight * train_value_loss
    val_total_loss, val_policy_loss, val_value_loss = evaluate_epoch(
        model, val_loader, device, policy_format
    )

    logging.info(
        "Epoch %d train_total=%.5f train_policy=%.5f train_value=%.5f "
        "val_total=%.5f val_policy=%.5f val_value=%.5f",
        epoch,
        train_total_loss,
        train_policy_loss,
        train_value_loss,
        val_total_loss,
        val_policy_loss,
        val_value_loss,
    )

    if val_total_loss < best_val_loss:
      best_val_loss = val_total_loss
      best_epoch = epoch
      bad_epochs = 0
      dune_lib.save_checkpoint(
          output_path,
          model,
          optimizer,
          epoch,
          value_mean=value_mean,
          value_std=value_std,
      )
    else:
      bad_epochs += 1
      if bad_epochs >= FLAGS.patience:
        logging.info("Early stopping after %d bad validation epochs", bad_epochs)
        break

  elapsed = time.perf_counter() - start_time
  dataset_dir_summary = str(dataset_dirs[0]) if len(dataset_dirs) == 1 else ""
  summary = {
      "dataset_dir": dataset_dir_summary,
      "dataset_dirs": [str(path) for path in dataset_dirs],
      "dataset_root_count": len(dataset_dirs),
      "output_path": str(output_path),
      "torchscript_output_path": "",
      "examples": int(split_stats["examples"]),
      "games": int(split_stats["games"]),
      "hidden_sizes": list(hidden_sizes),
      "parameter_count": dune_lib.count_parameters(model),
      "dataset_version": int(dataset["dataset_version"]),
      "policy_format": policy_format,
      "value_target_source": value_target_source,
      "best_epoch": best_epoch,
      "best_val_loss": best_val_loss,
      "train_examples": int(split_stats["train_examples"]),
      "train_games": int(split_stats["train_games"]),
      "val_examples": int(split_stats["val_examples"]),
      "val_games": int(split_stats["val_games"]),
      "value_mean": value_mean,
      "value_std": value_std,
      "wall_time_seconds": elapsed,
      "device": str(device),
  }
  if FLAGS.torchscript_output_path:
    torchscript_path = dune_lib.export_torchscript_checkpoint(
        output_path,
        FLAGS.torchscript_output_path,
        device=torch.device("cpu"),
    )
    summary["torchscript_output_path"] = str(torchscript_path)
  summary_path = output_path.with_suffix(output_path.suffix + ".json")
  summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
  print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
  app.run(main)
