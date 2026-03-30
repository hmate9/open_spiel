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

"""Shared helpers for Dune: Imperium ISMCTS and policy training.

This module keeps the fixed 3-player beginner-leader training setup in one
place so the self-play, training, and evaluation entrypoints stay aligned.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pyspiel
import torch
from torch import nn
from open_spiel.python.algorithms import ismcts
from open_spiel.python.algorithms import mcts


DEFAULT_LEADER_SLUGS = (
    "paul-atreides",
    "glossu-the-beast-rabban",
    "earl-memnon-thorvald",
)

DEFAULT_PLAYERS = 3
DEFAULT_RETURN_MODE = "final_vp"
EXPERT_RETURN_MODE = "win_fast_vp"
DEFAULT_NUM_ACTIONS = 4096
SUPPORTED_GUIDED_BACKENDS = ("auto", "cpp", "python")
_DUNE_PERF_METRICS = (
    "clone",
    "resample_from_infostate",
    "legal_actions",
    "apply_action",
    "information_state_hash",
    "observation_hash",
    "observation_tensor",
)


def build_game_string(
    players: int = DEFAULT_PLAYERS,
    return_mode: str = DEFAULT_RETURN_MODE,
    leader_slugs: Sequence[str] = DEFAULT_LEADER_SLUGS,
) -> str:
  """Builds the canonical fixed-leader 3-player Dune game string."""
  if players != 3:
    raise ValueError(
        f"Only 3-player training is supported in this pipeline, got {players}."
    )
  if len(leader_slugs) != players:
    raise ValueError(
        f"Expected {players} leader slugs, received {len(leader_slugs)}."
    )
  parts = [f"players={players}", f"return_mode={return_mode}"]
  parts.extend(f"leader_p{i}={leader}" for i, leader in enumerate(leader_slugs))
  return f"dune_imperium({','.join(parts)})"


def load_default_game() -> pyspiel.Game:
  return pyspiel.load_game(build_game_string())


def create_cpp_ismcts_bot(
    *,
    game: pyspiel.Game,
    player_id: int,
    seed: int,
    uct_c: float,
    max_simulations: int,
    max_world_samples: int,
    evaluator_type: str = "heuristic",
    rollout_count: int = 1,
) -> pyspiel.Bot:
  """Builds a C++ ISMCTS bot using one of the supported Dune evaluators."""
  evaluator_mode = evaluator_type.strip().lower()
  if evaluator_mode == "heuristic":
    evaluator = pyspiel.make_dune_imperium_heuristic_evaluator()
  elif evaluator_mode == "rollout":
    evaluator = pyspiel.RandomRolloutEvaluator(
        int(rollout_count), seed + 1000 + player_id
    )
  else:
    raise ValueError(f"Unsupported evaluator_type={evaluator_type!r}.")
  return pyspiel.ISMCTSBot(
      seed + player_id,
      evaluator,
      uct_c,
      max_simulations,
      max_world_samples,
      pyspiel.ISMCTSFinalPolicyType.NORMALIZED_VISIT_COUNT,
      False,
      False,
  )


def torchscript_guided_enabled() -> bool:
  return bool(
      hasattr(pyspiel, "dune_imperium_torchscript_enabled")
      and pyspiel.dune_imperium_torchscript_enabled()
  )


def resolve_guided_backend(requested_backend: str) -> str:
  backend = requested_backend.strip().lower()
  if backend not in SUPPORTED_GUIDED_BACKENDS:
    raise ValueError(
        f"Unsupported guided backend {requested_backend!r}; expected one of "
        f"{', '.join(SUPPORTED_GUIDED_BACKENDS)}."
    )
  if backend == "auto":
    return "cpp" if torchscript_guided_enabled() else "python"
  if backend == "cpp" and not torchscript_guided_enabled():
    raise ValueError(
        "guided_backend=cpp requires a pyspiel build with libtorch support."
    )
  return backend


def default_torchscript_path(checkpoint_path: str | Path) -> Path:
  checkpoint_path = Path(checkpoint_path)
  return checkpoint_path.with_suffix(".ts.pt")


def legal_action_mask(state: pyspiel.State) -> np.ndarray:
  """Returns a dense legal-action mask for the current player."""
  mask = np.zeros(state.get_game().num_distinct_actions(), dtype=np.uint8)
  mask[np.asarray(state.legal_actions(), dtype=np.int32)] = 1
  return mask


def sparse_policy_to_dense(
    policy: Iterable[tuple[int, float]], num_actions: int
) -> np.ndarray:
  dense = np.zeros(num_actions, dtype=np.float32)
  for action, prob in policy:
    dense[action] = prob
  return dense


def sparse_policy_arrays(
    policy: Sequence[tuple[int, float]],
    *,
    action_dtype=np.int16,
    prob_dtype=np.float16,
) -> tuple[np.ndarray, np.ndarray]:
  """Returns compact action/probability arrays for a sparse policy list."""
  length = len(policy)
  actions = np.empty(length, dtype=action_dtype)
  probs = np.empty(length, dtype=prob_dtype)
  for index, (action, prob) in enumerate(policy):
    actions[index] = int(action)
    probs[index] = float(prob)
  return actions, probs


def observation_tensor(state: pyspiel.State, player: int) -> np.ndarray:
  return np.asarray(state.observation_tensor(player), dtype=np.float32)


def guided_evaluator_cache_key(state: pyspiel.State):
  """Returns the cheapest available cache key for guided evaluators."""
  if hasattr(pyspiel, "dune_imperium_guided_evaluator_cache_key"):
    return tuple(pyspiel.dune_imperium_guided_evaluator_cache_key(state))
  return state.serialize()


def average_tied_rank_desc(values: Sequence[float]) -> np.ndarray:
  """Returns average ranks where 1 is best and ties share averaged positions."""
  indexed = sorted(enumerate(values), key=lambda item: item[1], reverse=True)
  ranks = np.zeros(len(values), dtype=np.float32)
  position = 1
  index = 0
  while index < len(indexed):
    end = index + 1
    while end < len(indexed) and indexed[end][1] == indexed[index][1]:
      end += 1
    average_rank = (position + (position + (end - index) - 1)) / 2.0
    for tied_index in range(index, end):
      ranks[indexed[tied_index][0]] = average_rank
    position += end - index
    index = end
  return ranks


def first_place_share(values: Sequence[float]) -> np.ndarray:
  """Returns fractional first-place credit for top-tied players."""
  top_score = max(values)
  winners = [i for i, value in enumerate(values) if value == top_score]
  share = 1.0 / len(winners)
  result = np.zeros(len(values), dtype=np.float32)
  for winner in winners:
    result[winner] = share
  return result


def resolve_device(device_name: str) -> torch.device:
  if device_name == "auto":
    if torch.cuda.is_available():
      return torch.device("cuda")
    if torch.backends.mps.is_available():
      return torch.device("mps")
    return torch.device("cpu")
  return torch.device(device_name)


def resolve_guided_batch_wait_us(device: str | torch.device, requested: int) -> int:
  """Resolves the native guided evaluator batch wait for the target device."""
  if requested > 0:
    return int(requested)
  resolved_device = device if isinstance(device, torch.device) else torch.device(device)
  return 200 if resolved_device.type == "mps" else 100


def parse_hidden_sizes(spec: str | Sequence[int]) -> tuple[int, ...]:
  """Parses a comma-separated hidden-size spec into a validated tuple."""
  if isinstance(spec, str):
    tokens = [token.strip() for token in spec.split(",") if token.strip()]
  else:
    tokens = [str(size).strip() for size in spec]
  if not tokens:
    raise ValueError("Expected at least one hidden layer size.")
  hidden_sizes = tuple(int(token) for token in tokens)
  if any(size <= 0 for size in hidden_sizes):
    raise ValueError(f"Hidden sizes must be positive, got {hidden_sizes}.")
  return hidden_sizes


def apply_legal_mask(logits: torch.Tensor,
                     legal_mask: torch.Tensor) -> torch.Tensor:
  """Masks illegal actions with a large negative logit."""
  return logits.masked_fill(~legal_mask, torch.finfo(logits.dtype).min)


class DunePolicyNet(nn.Module):
  """Small policy/value MLP for the fixed Dune observation tensor."""

  def __init__(
      self,
      observation_size: int,
      num_actions: int,
      hidden_sizes: Sequence[int] = (1024, 1024, 1024, 1024),
  ):
    super().__init__()
    self.observation_size = observation_size
    self.num_actions = num_actions
    self.hidden_sizes = tuple(hidden_sizes)

    layers = []
    input_size = observation_size
    for hidden_size in self.hidden_sizes:
      layers.append(nn.Linear(input_size, hidden_size))
      layers.append(nn.LayerNorm(hidden_size))
      layers.append(nn.GELU())
      input_size = hidden_size
    self.trunk = nn.Sequential(*layers)
    self.policy_head = nn.Linear(input_size, num_actions)
    self.value_head = nn.Linear(input_size, 1)

  def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    features = self.trunk(observation)
    logits = self.policy_head(features)
    value = self.value_head(features).squeeze(-1)
    return logits, value


@dataclass(frozen=True)
class CheckpointMetadata:
  observation_size: int
  num_actions: int
  hidden_sizes: tuple[int, ...]
  value_mean: float
  value_std: float


def save_checkpoint(
    path: str | Path,
    model: DunePolicyNet,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    value_mean: float,
    value_std: float,
) -> None:
  checkpoint = {
      "model_state_dict": model.state_dict(),
      "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
      "epoch": epoch,
      "observation_size": model.observation_size,
      "num_actions": model.num_actions,
      "hidden_sizes": list(model.hidden_sizes),
      "value_mean": float(value_mean),
      "value_std": float(value_std),
  }
  torch.save(checkpoint, path)


def load_checkpoint(
    path: str | Path, device: torch.device
) -> tuple[DunePolicyNet, CheckpointMetadata, dict]:
  checkpoint = torch.load(path, map_location=device)
  model = DunePolicyNet(
      observation_size=int(checkpoint["observation_size"]),
      num_actions=int(checkpoint["num_actions"]),
      hidden_sizes=tuple(checkpoint["hidden_sizes"]),
  )
  model.load_state_dict(checkpoint["model_state_dict"])
  model.to(device)
  model.eval()
  metadata = CheckpointMetadata(
      observation_size=model.observation_size,
      num_actions=model.num_actions,
      hidden_sizes=model.hidden_sizes,
      value_mean=float(checkpoint.get("value_mean", 0.0)),
      value_std=float(checkpoint.get("value_std", 1.0)),
  )
  return model, metadata, checkpoint


class TorchScriptPolicyModule(nn.Module):
  """Wraps the distilled policy net with metadata for native inference."""

  def __init__(
      self,
      model: DunePolicyNet,
      *,
      value_mean: float,
      value_std: float,
  ):
    super().__init__()
    self.model = model
    self.register_buffer(
        "value_mean", torch.tensor(float(value_mean), dtype=torch.float32)
    )
    self.register_buffer(
        "value_std", torch.tensor(float(value_std), dtype=torch.float32)
    )

  def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return self.model(observation)


def export_torchscript_model(
    path: str | Path,
    model: DunePolicyNet,
    *,
    value_mean: float,
    value_std: float,
) -> Path:
  """Exports a distilled checkpoint as a TorchScript artifact for C++ search."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  export_model = DunePolicyNet(
      observation_size=model.observation_size,
      num_actions=model.num_actions,
      hidden_sizes=model.hidden_sizes,
  )
  export_model.load_state_dict(model.state_dict())
  export_model.eval()
  scripted = torch.jit.script(
      TorchScriptPolicyModule(
          export_model,
          value_mean=value_mean,
          value_std=value_std,
      )
  )
  scripted.save(str(path))
  return path


def export_torchscript_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path | None = None,
    device: torch.device | None = None,
) -> Path:
  """Exports a `.pt` checkpoint to a TorchScript artifact consumed by C++."""
  checkpoint_path = Path(checkpoint_path)
  if output_path is None:
    output_path = default_torchscript_path(checkpoint_path)
  output_path = Path(output_path)
  if device is None:
    device = torch.device("cpu")
  model, metadata, _ = load_checkpoint(checkpoint_path, device)
  return export_torchscript_model(
      output_path,
      model,
      value_mean=metadata.value_mean,
      value_std=metadata.value_std,
  )


def ensure_torchscript_checkpoint(
    checkpoint_path: str | Path,
    torchscript_path: str | Path | None = None,
    *,
    device: torch.device | None = None,
) -> Path:
  """Creates or refreshes the TorchScript sidecar for a Python checkpoint."""
  checkpoint_path = Path(checkpoint_path)
  if torchscript_path is None or str(torchscript_path).strip() == "":
    torchscript_path = default_torchscript_path(checkpoint_path)
  torchscript_path = Path(torchscript_path)
  if (
      not torchscript_path.exists()
      or torchscript_path.stat().st_mtime < checkpoint_path.stat().st_mtime
  ):
    export_torchscript_checkpoint(
        checkpoint_path,
        torchscript_path,
        device=device or torch.device("cpu"),
    )
  return torchscript_path


class StudentPolicyBot:
  """Simple inference bot backed by a trained policy network."""

  def __init__(
      self,
      player_id: int,
      model: DunePolicyNet,
      device: torch.device,
      temperature: float = 0.0,
  ):
    self._player_id = player_id
    self._model = model
    self._device = device
    self._temperature = temperature
    self._rng = np.random.default_rng(player_id)

  def restart(self) -> None:
    pass

  def restart_at(self, state: pyspiel.State) -> None:
    del state

  def inform_action(
      self, state: pyspiel.State, player: int, action: int
  ) -> None:
    del state, player, action

  def step(self, state: pyspiel.State) -> int:
    _, action = self.step_with_policy(state)
    return action

  def step_with_policy(
      self, state: pyspiel.State
  ) -> tuple[list[tuple[int, float]], int]:
    legal_actions = state.legal_actions()
    mask_np = legal_action_mask(state)
    obs = torch.from_numpy(observation_tensor(state, self._player_id)).unsqueeze(0)
    mask = torch.from_numpy(mask_np.astype(np.bool_)).unsqueeze(0)
    obs = obs.to(self._device)
    mask = mask.to(self._device)

    with torch.inference_mode():
      logits, _ = self._model(obs)
      masked_logits = apply_legal_mask(logits, mask)
      probs = torch.softmax(masked_logits, dim=-1).squeeze(0).cpu().numpy()

    if self._temperature > 0.0:
      legal_probs = np.asarray([probs[action] for action in legal_actions],
                               dtype=np.float64)
      legal_probs = np.power(legal_probs, 1.0 / self._temperature)
      if legal_probs.sum() == 0.0:
        legal_probs[:] = 1.0
      legal_probs /= legal_probs.sum()
      action = int(self._rng.choice(legal_actions, p=legal_probs))
    else:
      action = max(legal_actions, key=lambda legal_action: probs[legal_action])
    policy = [(action_id, float(probs[action_id])) for action_id in legal_actions]
    return policy, int(action)


class PolicyValueEvaluator(mcts.Evaluator):
  """Policy/value evaluator backed by a distilled Dune checkpoint."""

  def __init__(
      self,
      model: DunePolicyNet,
      device: torch.device,
      value_mean: float,
      value_std: float,
      cache_size: int = 4096,
  ):
    self._model = model
    self._device = device
    self._value_mean = float(value_mean)
    self._value_std = float(value_std)
    self._cache_size = max(int(cache_size), 0)
    self._cache = {}

  def _normalize_legal_probs(
      self, probs: np.ndarray, legal_actions: Sequence[int]
  ) -> list[tuple[int, float]]:
    legal_probs = np.asarray([probs[action] for action in legal_actions],
                             dtype=np.float64)
    total = float(legal_probs.sum())
    if not np.isfinite(total) or total <= 0.0:
      legal_probs.fill(1.0 / max(len(legal_actions), 1))
    else:
      legal_probs /= total
    return [
        (int(action), float(prob))
        for action, prob in zip(legal_actions, legal_probs)
    ]

  def _compute_outputs(
      self, state: pyspiel.State
  ) -> tuple[list[tuple[int, float]], np.ndarray]:
    key = guided_evaluator_cache_key(state)
    if key in self._cache:
      return self._cache[key]

    num_players = state.get_game().num_players()
    observations = np.stack(
        [observation_tensor(state, player_id) for player_id in range(num_players)],
        axis=0,
    )
    observations_t = torch.from_numpy(observations).to(self._device)
    current_player = state.current_player()
    legal_actions = state.legal_actions()
    legal_mask_t = torch.from_numpy(
        legal_action_mask(state).astype(np.bool_, copy=False)
    ).unsqueeze(0).to(self._device)

    with torch.inference_mode():
      logits_t, values_t = self._model(observations_t)
      current_logits_t = logits_t[current_player].unsqueeze(0)
      masked_logits_t = apply_legal_mask(current_logits_t, legal_mask_t)
      probs = torch.softmax(masked_logits_t, dim=-1).squeeze(0).cpu().numpy()
      values = values_t.cpu().numpy().astype(np.float32, copy=False)

    priors = self._normalize_legal_probs(probs, legal_actions)
    denormalized_values = values * self._value_std + self._value_mean
    outputs = (priors, denormalized_values.astype(np.float32, copy=False))
    if self._cache_size:
      if len(self._cache) >= self._cache_size:
        self._cache.pop(next(iter(self._cache)))
      self._cache[key] = outputs
    return outputs

  def evaluate(self, state: pyspiel.State) -> np.ndarray:
    _, values = self._compute_outputs(state)
    return values

  def prior(self, state: pyspiel.State) -> list[tuple[int, float]]:
    priors, _ = self._compute_outputs(state)
    return priors


def guided_child_selection_policy_enum(policy_name: str):
  policy = policy_name.strip().lower()
  if policy == "puct":
    return ismcts.ChildSelectionPolicy.PUCT
  if policy == "uct":
    return ismcts.ChildSelectionPolicy.UCT
  raise ValueError(f"Unsupported child_selection_policy={policy_name!r}.")


def guided_child_selection_policy_pyspiel(policy_name: str):
  policy = policy_name.strip().lower()
  if policy == "puct":
    return pyspiel.ChildSelectionPolicy.PUCT
  if policy == "uct":
    return pyspiel.ChildSelectionPolicy.UCT
  raise ValueError(f"Unsupported child_selection_policy={policy_name!r}.")


class GuidedISMCTSBot:
  """Small adapter that makes Python ISMCTS match the local bot protocol."""

  def __init__(self, search_bot: ismcts.ISMCTSBot):
    self._search_bot = search_bot

  def restart(self) -> None:
    self._search_bot.reset()

  def restart_at(self, state: pyspiel.State) -> None:
    del state
    self._search_bot.reset()

  def inform_action(
      self, state: pyspiel.State, player: int, action: int
  ) -> None:
    del state, player, action

  def step(self, state: pyspiel.State) -> int:
    return int(self._search_bot.step(state))

  def step_with_policy(
      self, state: pyspiel.State
  ) -> tuple[list[tuple[int, float]], int]:
    policy, action = self._search_bot.step_with_policy(state)
    return policy, int(action)

  def get_policy(self, state: pyspiel.State) -> list[tuple[int, float]]:
    return self._search_bot.get_policy(state)


def create_guided_ismcts_bot(
    *,
    game: pyspiel.Game,
    player_id: int,
    model: DunePolicyNet,
    metadata: CheckpointMetadata,
    device: torch.device,
    seed: int,
    uct_c: float,
    max_simulations: int,
    max_world_samples: int,
    cache_size: int = 4096,
    child_selection_policy: str = "puct",
) -> GuidedISMCTSBot:
  """Builds a Python ISMCTS bot guided by a distilled policy/value net."""
  selection_policy = guided_child_selection_policy_enum(
      child_selection_policy
  )
  evaluator = PolicyValueEvaluator(
      model=model,
      device=device,
      value_mean=metadata.value_mean,
      value_std=metadata.value_std,
      cache_size=cache_size,
  )
  return GuidedISMCTSBot(
      ismcts.ISMCTSBot(
          game=game,
          evaluator=evaluator,
          uct_c=uct_c,
          max_simulations=max_simulations,
          max_world_samples=max_world_samples,
          random_state=np.random.RandomState(seed + player_id),
          final_policy_type=ismcts.ISMCTSFinalPolicyType.NORMALIZED_VISITED_COUNT,
          use_observation_string=False,
          allow_inconsistent_action_sets=False,
          child_selection_policy=selection_policy,
      )
  )


def create_native_guided_evaluator(
    *,
    game: pyspiel.Game,
    torchscript_path: str | Path,
    device: str,
    batch_size: int,
    threads: int,
    cache_size: int,
    cache_shards: int = 1,
    batch_wait_us: int = 0,
):
  """Builds the native TorchScript-backed evaluator for guided C++ ISMCTS."""
  if not torchscript_guided_enabled():
    raise ValueError(
        "Native guided evaluator requested, but pyspiel lacks libtorch support."
    )
  return pyspiel.make_dune_imperium_torchscript_evaluator(
      game,
      str(torchscript_path),
      device,
      int(batch_size),
      int(threads),
      int(cache_size),
      int(cache_shards),
      int(batch_wait_us),
  )


def create_native_guided_ismcts_bot(
    *,
    evaluator,
    player_id: int,
    seed: int,
    uct_c: float,
    max_simulations: int,
    max_world_samples: int,
    child_selection_policy: str = "puct",
) -> pyspiel.Bot:
  """Builds the native C++ ISMCTS bot backed by a shared TorchScript evaluator."""
  return pyspiel.make_dune_imperium_guided_ismcts_bot(
      seed + player_id,
      evaluator,
      uct_c,
      max_simulations,
      max_world_samples,
      pyspiel.ISMCTSFinalPolicyType.NORMALIZED_VISIT_COUNT,
      guided_child_selection_policy_pyspiel(child_selection_policy),
  )


def batched_native_guided_step_with_policy_value(
    *,
    states: Sequence[pyspiel.State],
    evaluator,
    seeds: Sequence[int],
    uct_c: float,
    max_simulations: int,
    max_world_samples: int,
    child_selection_policy: str = "puct",
) -> list[tuple[list[tuple[int, float]], int, float, int]]:
  """Runs several guided ISMCTS root searches in one native batched pass."""
  if len(states) != len(seeds):
    raise ValueError(
        f"Expected one seed per state, got {len(states)} states and "
        f"{len(seeds)} seeds."
    )
  return list(
      pyspiel.dune_imperium_batched_guided_step_with_policy_value(
          states,
          evaluator,
          [int(seed) for seed in seeds],
          float(uct_c),
          int(max_simulations),
          int(max_world_samples),
          pyspiel.ISMCTSFinalPolicyType.NORMALIZED_VISIT_COUNT,
          guided_child_selection_policy_pyspiel(child_selection_policy),
      )
  )


def native_guided_evaluator_stats(evaluator) -> dict[str, object]:
  """Returns cache and batching stats for the native guided evaluator."""
  if evaluator is None or not hasattr(evaluator, "cache_info"):
    return {}
  stats = {
      "cache": dict(evaluator.cache_info()),
  }
  if hasattr(evaluator, "batch_size_stats"):
    stats["batch_size"] = dict(evaluator.batch_size_stats())
  if hasattr(evaluator, "timing_stats"):
    stats["timing"] = dict(evaluator.timing_stats())
  return stats


def reset_dune_perf_stats() -> None:
  """Clears cumulative native Dune engine counters when available."""
  if hasattr(pyspiel, "reset_dune_imperium_perf_stats"):
    pyspiel.reset_dune_imperium_perf_stats()


def set_dune_perf_enabled(enabled: bool) -> None:
  """Toggles native Dune engine perf counters when available."""
  if hasattr(pyspiel, "set_dune_imperium_perf_enabled"):
    pyspiel.set_dune_imperium_perf_enabled(bool(enabled))


def dune_perf_enabled() -> bool:
  """Returns whether native Dune perf counters are currently enabled."""
  if hasattr(pyspiel, "dune_imperium_perf_enabled"):
    return bool(pyspiel.dune_imperium_perf_enabled())
  return False


def dune_perf_stats(wall_time_seconds: float | None = None) -> dict[str, object]:
  """Returns structured native Dune engine timings for the current process."""
  if not hasattr(pyspiel, "get_dune_imperium_perf_stats"):
    return {}

  raw_stats = dict(pyspiel.get_dune_imperium_perf_stats())
  metrics = {}
  hotspots = []
  total_accounted_seconds = 0.0
  for metric_name in _DUNE_PERF_METRICS:
    metric = dict(raw_stats.get(metric_name, {}))
    normalized = {
        "calls": int(metric.get("calls", 0)),
        "total_seconds": float(metric.get("total_seconds", 0.0)),
        "average_microseconds": float(metric.get("average_microseconds", 0.0)),
    }
    if wall_time_seconds is not None and wall_time_seconds > 0.0:
      normalized["wall_fraction"] = (
          normalized["total_seconds"] / float(wall_time_seconds)
      )
    metrics[metric_name] = normalized
    total_accounted_seconds += normalized["total_seconds"]
    hotspots.append({"name": metric_name, **normalized})

  hotspots.sort(key=lambda item: item["total_seconds"], reverse=True)
  result = {
      "metrics": metrics,
      "hotspots": hotspots,
      "total_accounted_seconds": total_accounted_seconds,
  }
  if wall_time_seconds is not None and wall_time_seconds > 0.0:
    result["accounted_wall_fraction"] = (
        total_accounted_seconds / float(wall_time_seconds)
    )
  return result


def count_parameters(model: nn.Module) -> int:
  return sum(parameter.numel() for parameter in model.parameters())


def cosine_decay_multiplier(step: int, total_steps: int) -> float:
  if total_steps <= 1:
    return 1.0
  progress = min(max(step / float(total_steps - 1), 0.0), 1.0)
  return 0.5 * (1.0 + math.cos(math.pi * progress))
