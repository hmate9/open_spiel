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

flags.DEFINE_string(
    "dataset_dir",
    "/tmp/dune_imperium_ismcts",
    "Directory containing `.npz` self-play shards.",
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
    "train_fraction", 0.9, "Fraction of examples assigned to training."
)
flags.DEFINE_integer(
    "patience", 5, "Number of bad validation epochs before early stopping."
)
flags.DEFINE_integer(
    "max_samples",
    0,
    "Optional cap on the number of records loaded from disk. Use 0 for all.",
)


def load_shards(dataset_dir: Path) -> dict[str, np.ndarray]:
  shard_paths = sorted(
      path for path in dataset_dir.rglob("shard_*.npz") if path.is_file()
  )
  if not shard_paths:
    raise ValueError(f"No dataset shards found under {dataset_dir}.")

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
  seat = []
  action_taken = []
  returns = []
  num_actions = None
  observation_size = None
  policy_format = None

  for shard_path in shard_paths:
    with np.load(shard_path) as shard:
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
      game_id.append(shard["game_id"].astype(np.int32, copy=False))
      seat.append(shard["seat"].astype(np.int8, copy=False))
      action_taken.append(shard["action_taken"].astype(np.int16, copy=False))
      returns.append(shard["returns"].astype(np.float32, copy=False))
      shard_num_actions = int(shard["num_actions"][0])
      shard_observation_size = int(shard["observation_size"][0])
      if num_actions is None:
        num_actions = shard_num_actions
        observation_size = shard_observation_size
      if shard_num_actions != num_actions or shard_observation_size != observation_size:
        raise ValueError(f"Incompatible shard metadata in {shard_path}.")

  result = {
      "observation": np.concatenate(observation, axis=0),
      "target_value": np.concatenate(target_value, axis=0),
      "player": np.concatenate(player, axis=0),
      "ply": np.concatenate(ply, axis=0),
      "game_id": np.concatenate(game_id, axis=0),
      "seat": np.concatenate(seat, axis=0),
      "action_taken": np.concatenate(action_taken, axis=0),
      "returns": np.concatenate(returns, axis=0),
      "num_actions": np.asarray([num_actions], dtype=np.int32),
      "observation_size": np.asarray([observation_size], dtype=np.int32),
      "policy_format": policy_format or "dense",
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


def build_dataloaders(dataset: dict[str, np.ndarray], device: torch.device):
  del device  # Data is moved to the device per batch to keep host RAM simple.
  rng = np.random.default_rng(FLAGS.seed)
  policy_format = str(dataset.get("policy_format", "dense"))
  total_examples = dataset["observation"].shape[0]
  if FLAGS.max_samples > 0 and total_examples > FLAGS.max_samples:
    selected = rng.choice(total_examples, size=FLAGS.max_samples, replace=False)
    selected.sort()
    for key, value in list(dataset.items()):
      if key in {"num_actions", "observation_size", "policy_format"}:
        continue
      dataset[key] = value[selected]
    total_examples = FLAGS.max_samples

  permutation = rng.permutation(total_examples)
  train_count = max(1, int(total_examples * FLAGS.train_fraction))
  if train_count >= total_examples and total_examples > 1:
    train_count = total_examples - 1
  train_indices = permutation[:train_count]
  val_indices = permutation[train_count:]
  if val_indices.size == 0:
    val_indices = train_indices[:1]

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
  return (
      train_loader,
      val_loader,
      value_mean,
      value_std,
      total_examples,
      policy_format,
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
  dataset_dir = Path(FLAGS.dataset_dir)
  output_path = Path(FLAGS.output_path)
  output_path.parent.mkdir(parents=True, exist_ok=True)

  dataset = load_shards(dataset_dir)
  observation_size = int(dataset["observation_size"][0])
  num_actions = int(dataset["num_actions"][0])
  hidden_sizes = dune_lib.parse_hidden_sizes(FLAGS.hidden_sizes)
  (
      train_loader,
      val_loader,
      value_mean,
      value_std,
      total_examples,
      policy_format,
  ) = build_dataloaders(dataset, device)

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
      "Loaded %d examples with observation_size=%d num_actions=%d parameters=%d",
      total_examples,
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
  summary = {
      "dataset_dir": str(dataset_dir),
      "output_path": str(output_path),
      "torchscript_output_path": "",
      "examples": int(total_examples),
      "hidden_sizes": list(hidden_sizes),
      "parameter_count": dune_lib.count_parameters(model),
      "policy_format": policy_format,
      "best_epoch": best_epoch,
      "best_val_loss": best_val_loss,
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
