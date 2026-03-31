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

"""Shared helpers for Dune: Imperium self-play, training, and evaluation.

This module keeps the fixed 3-player beginner-leader training setup in one
place so the self-play, training, and evaluation entrypoints stay aligned.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
from typing import Iterable
from typing import Mapping
from typing import Sequence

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
SUPPORTED_ISMCTS_FINAL_POLICY_TYPES = (
    "normalized_visit_count",
    "normalized_visited_count",
    "max_visit_count",
    "max_value",
)
MODEL_ARCH = "dune_structured_transformer_v1"
DATASET_VERSION = 3
_DUNE_PERF_METRICS = (
    "clone",
    "resample_from_infostate",
    "legal_actions",
    "apply_action",
    "information_state_hash",
    "observation_hash",
    "observation_tensor",
)

ACTION_REVEAL_TURN = 1
ACTION_END_REVEAL = 2
ACTION_COMBAT_PASS = 3
ACTION_PLAY_AGENT_BASE = 16
MAX_HAND_ACTIONS = 64
NUM_BOARD_SPACES = 22
ACTION_BUY_BASE = ACTION_PLAY_AGENT_BASE + MAX_HAND_ACTIONS * NUM_BOARD_SPACES
BUY_ARRAKIS_LIAISON = ACTION_BUY_BASE + 5
BUY_SPICE_MUST_FLOW = ACTION_BUY_BASE + 6
BUY_MANIPULATED_CARD = ACTION_BUY_BASE + 7
ACTION_PLAY_PLOT_INTRIGUE_BASE = 1500
ACTION_PLAY_COMBAT_INTRIGUE_BASE = ACTION_PLAY_PLOT_INTRIGUE_BASE + 32
ACTION_CHOOSE_FACTION_BASE = 1600
ACTION_CHOOSE_FIRM_GRIP_SKIP = 1604
ACTION_CHOOSE_FIRM_GRIP_GUILD = 1605
ACTION_CHOOSE_FIRM_GRIP_BENE = 1606
ACTION_CHOOSE_FIRM_GRIP_FREMEN = 1607
ACTION_CHOOSE_GUILD_AMBASSADOR_INFLUENCE = 1608
ACTION_CHOOSE_GUILD_AMBASSADOR_SPICE = 1609
ACTION_CHOOSE_OTHER_MEMORY_DRAW = 1610
ACTION_CHOOSE_OTHER_MEMORY_DISCARD_BASE = 1611
ACTION_CHOOSE_ROW_SLOT_BASE = 1680
ACTION_CHOOSE_BYPASS_PROTOCOL_BASE = 1690
ACTION_CHOOSE_SHIFTING_SKIP = 1710
ACTION_CHOOSE_SHIFTING_SOURCE_BASE = 1711
ACTION_CHOOSE_DEMAND_RESPECT_BASE = 1720
ACTION_CHOOSE_TEST_OF_HUMANITY_DISCARD = 1730
ACTION_CHOOSE_TEST_OF_HUMANITY_LOSE_TROOP = 1731
ACTION_CHOOSE_BOARD_SPACE_BASE = 1740
ACTION_CHOOSE_SELL_MELANGE_BASE = 1770
ACTION_CHOOSE_COMBAT_DEPLOY_BASE = 1780
MAX_TROOP_CHOICE_COUNT = 64
ACTION_CHOOSE_MODAL_A = ACTION_CHOOSE_COMBAT_DEPLOY_BASE + MAX_TROOP_CHOICE_COUNT
ACTION_CHOOSE_MODAL_B = ACTION_CHOOSE_MODAL_A + 1
ACTION_CHOOSE_MODAL_C = ACTION_CHOOSE_MODAL_A + 2
ACTION_CHOOSE_TRASH_SKIP = ACTION_CHOOSE_MODAL_A + 3
ACTION_CHOOSE_TRASH_HAND_BASE = ACTION_CHOOSE_MODAL_A + 4
ACTION_CHOOSE_TRASH_DISCARD_BASE = ACTION_CHOOSE_TRASH_HAND_BASE + MAX_HAND_ACTIONS
ACTION_CHOOSE_TRASH_PLAYED_BASE = (
    ACTION_CHOOSE_TRASH_DISCARD_BASE + MAX_HAND_ACTIONS
)
ACTION_CHOOSE_DISCARD_HAND_BASE = (
    ACTION_CHOOSE_TRASH_PLAYED_BASE + MAX_HAND_ACTIONS
)

FEATURE_KEYS = (
    "global_scalars",
    "global_categories",
    "player_scalars",
    "player_categories",
    "board_counts",
    "row_cards",
    "self_cards",
    "self_card_mask",
    "public_cards",
    "public_card_mask",
    "private_info",
)
FLOAT_FEATURE_KEYS = ("global_scalars", "player_scalars", "board_counts")
INT_FEATURE_KEYS = (
    "global_categories",
    "player_categories",
    "row_cards",
    "self_cards",
    "public_cards",
    "private_info",
)
MASK_FEATURE_KEYS = ("self_card_mask", "public_card_mask")
MODEL_INPUT_KEYS = FEATURE_KEYS

_STRUCTURED_FEATURE_SPEC_CACHE: dict[str, Any] | None = None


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
    final_policy_type: str = "normalized_visit_count",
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
      ismcts_final_policy_type_pyspiel(final_policy_type),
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


def structured_feature_spec() -> dict[str, Any]:
  """Returns the fixed structured feature schema shared with C++."""
  global _STRUCTURED_FEATURE_SPEC_CACHE
  if _STRUCTURED_FEATURE_SPEC_CACHE is None:
    if not hasattr(pyspiel, "dune_imperium_structured_feature_spec"):
      raise ValueError(
          "pyspiel lacks dune_imperium_structured_feature_spec(); rebuild "
          "OpenSpiel after the Dune structured feature upgrade."
      )
    raw = dict(pyspiel.dune_imperium_structured_feature_spec())
    _STRUCTURED_FEATURE_SPEC_CACHE = {
        "card_count": int(raw["card_count"]),
        "global_scalar_count": int(raw["global_scalar_count"]),
        "global_category_count": int(raw["global_category_count"]),
        "player_scalar_count": int(raw["player_scalar_count"]),
        "player_category_count": int(raw["player_category_count"]),
        "hand_cards": int(raw["hand_cards"]),
        "intrigue_cards": int(raw["intrigue_cards"]),
        "discard_cards": int(raw["discard_cards"]),
        "played_cards": int(raw["played_cards"]),
        "revealed_cards": int(raw["revealed_cards"]),
        "self_card_count": int(raw["self_card_count"]),
        "public_card_count": int(raw["public_card_count"]),
        "private_info_count": int(raw["private_info_count"]),
        "max_players": int(raw["max_players"]),
        "num_board_spaces": int(raw["num_board_spaces"]),
        "imperium_row_size": int(raw["imperium_row_size"]),
        "self_zone_lengths": tuple(int(value) for value in raw["self_zone_lengths"]),
    }
  return dict(_STRUCTURED_FEATURE_SPEC_CACHE)


def structured_features(state: pyspiel.State, player: int) -> dict[str, np.ndarray]:
  """Returns named structured feature arrays for one player view."""
  if not hasattr(pyspiel, "dune_imperium_structured_features"):
    raise ValueError(
        "pyspiel lacks dune_imperium_structured_features(); rebuild "
        "OpenSpiel after the Dune structured feature upgrade."
    )
  raw = dict(pyspiel.dune_imperium_structured_features(state, player))
  features = {}
  for key in FLOAT_FEATURE_KEYS:
    features[key] = np.asarray(raw[key], dtype=np.float32)
  for key in INT_FEATURE_KEYS:
    features[key] = np.asarray(raw[key], dtype=np.int32)
  for key in MASK_FEATURE_KEYS:
    features[key] = np.asarray(raw[key], dtype=np.uint8)
  return features


def stack_structured_features(
    feature_rows: Sequence[Mapping[str, np.ndarray]]
) -> dict[str, np.ndarray]:
  """Stacks several structured feature dicts into one batch dict."""
  if not feature_rows:
    raise ValueError("Expected at least one structured feature row to stack.")
  batch = {}
  for key in FEATURE_KEYS:
    batch[key] = np.stack([np.asarray(row[key]) for row in feature_rows], axis=0)
  return batch


def feature_batch_to_torch_inputs(
    feature_batch: Mapping[str, np.ndarray | torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
  """Casts a structured feature batch to the tensor tuple expected by the model."""
  tensors = []
  for key in MODEL_INPUT_KEYS:
    value = feature_batch[key]
    if isinstance(value, torch.Tensor):
      tensor = value
    else:
      tensor = torch.from_numpy(np.asarray(value))
    if key in FLOAT_FEATURE_KEYS:
      tensor = tensor.to(device=device, dtype=torch.float32)
    elif key in MASK_FEATURE_KEYS:
      tensor = tensor.to(device=device, dtype=torch.bool)
    else:
      tensor = tensor.to(device=device, dtype=torch.int64)
    tensors.append(tensor)
  return tuple(tensors)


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
  resolved_device = (
      device if isinstance(device, torch.device) else torch.device(device)
  )
  return 200 if resolved_device.type == "mps" else 100


def apply_legal_mask(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
  """Masks illegal actions with a large negative logit."""
  return logits.masked_fill(~legal_mask, torch.finfo(logits.dtype).min)


@dataclass(frozen=True)
class DuneModelConfig:
  """Architecture config for the structured Dune student model."""

  card_count: int
  num_actions: int = DEFAULT_NUM_ACTIONS
  d_model: int = 256
  num_layers: int = 6
  num_heads: int = 8
  ff_hidden: int = 1024
  dropout: float = 0.0


def default_model_config(
    *,
    num_actions: int = DEFAULT_NUM_ACTIONS,
    d_model: int = 256,
    num_layers: int = 6,
    num_heads: int = 8,
    ff_hidden: int = 1024,
    dropout: float = 0.0,
) -> DuneModelConfig:
  spec = structured_feature_spec()
  return DuneModelConfig(
      card_count=int(spec["card_count"]),
      num_actions=int(num_actions),
      d_model=int(d_model),
      num_layers=int(num_layers),
      num_heads=int(num_heads),
      ff_hidden=int(ff_hidden),
      dropout=float(dropout),
  )


class ActionScorer(nn.Module):
  """Small MLP scorer used across structured action families."""

  def __init__(self, d_model: int):
    super().__init__()
    self.norm = nn.LayerNorm(d_model)
    self.fc1 = nn.Linear(d_model, d_model)
    self.fc2 = nn.Linear(d_model, 1)

  def forward(self, features: torch.Tensor) -> torch.Tensor:
    hidden = torch.nn.functional.gelu(self.fc1(self.norm(features)))
    return self.fc2(hidden).squeeze(-1)


class DuneStructuredPolicyNet(nn.Module):
  """Structured Transformer policy/value network for Dune: Imperium."""

  def __init__(self, config: DuneModelConfig):
    super().__init__()
    spec = structured_feature_spec()
    self.config = config
    self.num_actions = int(config.num_actions)
    self.card_vocab_size = int(config.card_count) + 1
    self.max_players = int(spec["max_players"])
    self.num_board_spaces = int(spec["num_board_spaces"])
    self.row_size = int(spec["imperium_row_size"])
    self.hand_slots = int(spec["hand_cards"])
    self.intrigue_slots = int(spec["intrigue_cards"])
    self.discard_slots = int(spec["discard_cards"])
    self.played_slots = int(spec["played_cards"])
    self.revealed_slots = int(spec["revealed_cards"])
    self.self_card_count = int(spec["self_card_count"])
    self.public_card_count = int(spec["public_card_count"])

    self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
    self.global_scalar_proj = nn.Linear(
        int(spec["global_scalar_count"]), config.d_model
    )
    self.player_scalar_proj = nn.Linear(
        int(spec["player_scalar_count"]), config.d_model
    )
    self.board_proj = nn.Linear(self.max_players, config.d_model)

    self.card_embedding = nn.Embedding(
        self.card_vocab_size, config.d_model, padding_idx=0
    )
    self.leader_embedding = nn.Embedding(
        self.card_vocab_size, config.d_model, padding_idx=0
    )
    self.relative_seat_embedding = nn.Embedding(self.max_players + 1, config.d_model)
    self.phase_embedding = nn.Embedding(5, config.d_model)
    self.pending_decision_embedding = nn.Embedding(23, config.d_model)
    self.pending_continuation_embedding = nn.Embedding(6, config.d_model)
    self.control_space_embedding = nn.Embedding(4, config.d_model)
    self.blocked_space_embedding = nn.Embedding(self.num_board_spaces + 1, config.d_model)
    self.faction_embedding = nn.Embedding(5, config.d_model)
    self.board_space_embedding = nn.Embedding(self.num_board_spaces, config.d_model)
    self.row_slot_embedding = nn.Embedding(self.row_size, config.d_model)
    self.zone_embedding = nn.Embedding(7, config.d_model)
    self.slot_embedding = nn.Embedding(self.discard_slots, config.d_model)
    self.action_embedding = nn.Embedding(self.num_actions, config.d_model)

    encoder_layer = nn.TransformerEncoderLayer(
        d_model=config.d_model,
        nhead=config.num_heads,
        dim_feedforward=config.ff_hidden,
        dropout=config.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
    self.final_norm = nn.LayerNorm(config.d_model)

    self.scalar_action_scorer = ActionScorer(config.d_model)
    self.single_token_action_scorer = ActionScorer(config.d_model)
    self.pair_token_action_scorer = ActionScorer(config.d_model)
    self.count_action_scorer = ActionScorer(config.d_model)
    self.value_head = nn.Sequential(
        nn.LayerNorm(config.d_model),
        nn.Linear(config.d_model, config.d_model),
        nn.GELU(),
        nn.Linear(config.d_model, 1),
    )

    self._register_feature_layout_buffers()
    self._register_action_layout_buffers()

  def _register_feature_layout_buffers(self) -> None:
    seat_ids = torch.arange(self.max_players, dtype=torch.int64)
    row_slot_ids = torch.arange(self.row_size, dtype=torch.int64)

    self_zone_ids = []
    self_slot_ids = []
    zone_id = 0
    for zone_length in (
        self.hand_slots,
        self.intrigue_slots,
        self.discard_slots,
        self.played_slots,
        self.revealed_slots,
    ):
      self_zone_ids.extend([zone_id] * zone_length)
      self_slot_ids.extend(list(range(zone_length)))
      zone_id += 1

    public_zone_ids = []
    public_slot_ids = []
    public_seat_ids = []
    for seat in range(self.max_players):
      public_zone_ids.extend([5] * self.played_slots)
      public_slot_ids.extend(list(range(self.played_slots)))
      public_seat_ids.extend([seat] * self.played_slots)
      public_zone_ids.extend([6] * self.revealed_slots)
      public_slot_ids.extend(list(range(self.revealed_slots)))
      public_seat_ids.extend([seat] * self.revealed_slots)

    self.register_buffer("player_token_seat_ids", seat_ids, persistent=False)
    self.register_buffer("row_slot_ids", row_slot_ids, persistent=False)
    self.register_buffer(
        "self_zone_ids", torch.tensor(self_zone_ids, dtype=torch.int64), persistent=False
    )
    self.register_buffer(
        "self_slot_ids", torch.tensor(self_slot_ids, dtype=torch.int64), persistent=False
    )
    self.register_buffer(
        "public_zone_ids",
        torch.tensor(public_zone_ids, dtype=torch.int64),
        persistent=False,
    )
    self.register_buffer(
        "public_slot_ids",
        torch.tensor(public_slot_ids, dtype=torch.int64),
        persistent=False,
    )
    self.register_buffer(
        "public_seat_ids",
        torch.tensor(public_seat_ids, dtype=torch.int64),
        persistent=False,
    )

  def _register_action_layout_buffers(self) -> None:
    play_agent_ids = []
    for hand_index in range(self.hand_slots):
      for space in range(self.num_board_spaces):
        play_agent_ids.append(
            ACTION_PLAY_AGENT_BASE + hand_index * self.num_board_spaces + space
        )
    self.register_buffer(
        "play_agent_action_ids",
        torch.tensor(play_agent_ids, dtype=torch.int64).reshape(
            self.hand_slots, self.num_board_spaces
        ),
        persistent=False,
    )
    self.register_buffer(
        "buy_row_action_ids",
        torch.arange(ACTION_BUY_BASE, ACTION_BUY_BASE + self.row_size, dtype=torch.int64),
        persistent=False,
    )
    self.register_buffer(
        "plot_intrigue_action_ids",
        torch.arange(
            ACTION_PLAY_PLOT_INTRIGUE_BASE,
            ACTION_PLAY_PLOT_INTRIGUE_BASE + self.intrigue_slots,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "combat_intrigue_action_ids",
        torch.arange(
            ACTION_PLAY_COMBAT_INTRIGUE_BASE,
            ACTION_PLAY_COMBAT_INTRIGUE_BASE + self.intrigue_slots,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "choose_faction_action_ids",
        torch.arange(
            ACTION_CHOOSE_FACTION_BASE,
            ACTION_CHOOSE_FACTION_BASE + 4,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "other_memory_discard_action_ids",
        torch.arange(
            ACTION_CHOOSE_OTHER_MEMORY_DISCARD_BASE,
            ACTION_CHOOSE_OTHER_MEMORY_DISCARD_BASE + self.discard_slots,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "choose_row_slot_action_ids",
        torch.arange(
            ACTION_CHOOSE_ROW_SLOT_BASE,
            ACTION_CHOOSE_ROW_SLOT_BASE + self.row_size,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "bypass_row_action_ids",
        torch.arange(
            ACTION_CHOOSE_BYPASS_PROTOCOL_BASE,
            ACTION_CHOOSE_BYPASS_PROTOCOL_BASE + 10,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "shifting_source_action_ids",
        torch.arange(
            ACTION_CHOOSE_SHIFTING_SOURCE_BASE,
            ACTION_CHOOSE_SHIFTING_SOURCE_BASE + 4,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "demand_respect_action_ids",
        torch.arange(
            ACTION_CHOOSE_DEMAND_RESPECT_BASE,
            ACTION_CHOOSE_DEMAND_RESPECT_BASE + 8,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "choose_board_space_action_ids",
        torch.arange(
            ACTION_CHOOSE_BOARD_SPACE_BASE,
            ACTION_CHOOSE_BOARD_SPACE_BASE + self.num_board_spaces,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "sell_melange_action_ids",
        torch.arange(
            ACTION_CHOOSE_SELL_MELANGE_BASE,
            ACTION_CHOOSE_SELL_MELANGE_BASE + 6,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "combat_deploy_action_ids",
        torch.arange(
            ACTION_CHOOSE_COMBAT_DEPLOY_BASE,
            ACTION_CHOOSE_COMBAT_DEPLOY_BASE + MAX_TROOP_CHOICE_COUNT,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "trash_hand_action_ids",
        torch.arange(
            ACTION_CHOOSE_TRASH_HAND_BASE,
            ACTION_CHOOSE_TRASH_HAND_BASE + self.hand_slots,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "trash_discard_action_ids",
        torch.arange(
            ACTION_CHOOSE_TRASH_DISCARD_BASE,
            ACTION_CHOOSE_TRASH_DISCARD_BASE + self.discard_slots,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "trash_played_action_ids",
        torch.arange(
            ACTION_CHOOSE_TRASH_PLAYED_BASE,
            ACTION_CHOOSE_TRASH_PLAYED_BASE + self.played_slots,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    self.register_buffer(
        "discard_hand_action_ids",
        torch.arange(
            ACTION_CHOOSE_DISCARD_HAND_BASE,
            ACTION_CHOOSE_DISCARD_HAND_BASE + self.hand_slots,
            dtype=torch.int64,
        ),
        persistent=False,
    )
    scalar_action_ids = [
        ACTION_REVEAL_TURN,
        ACTION_END_REVEAL,
        ACTION_COMBAT_PASS,
        BUY_ARRAKIS_LIAISON,
        BUY_SPICE_MUST_FLOW,
        BUY_MANIPULATED_CARD,
        ACTION_CHOOSE_FIRM_GRIP_SKIP,
        ACTION_CHOOSE_FIRM_GRIP_GUILD,
        ACTION_CHOOSE_FIRM_GRIP_BENE,
        ACTION_CHOOSE_FIRM_GRIP_FREMEN,
        ACTION_CHOOSE_GUILD_AMBASSADOR_INFLUENCE,
        ACTION_CHOOSE_GUILD_AMBASSADOR_SPICE,
        ACTION_CHOOSE_OTHER_MEMORY_DRAW,
        ACTION_CHOOSE_BYPASS_PROTOCOL_BASE + 10,
        ACTION_CHOOSE_BYPASS_PROTOCOL_BASE + 11,
        ACTION_CHOOSE_BYPASS_PROTOCOL_BASE + 12,
        ACTION_CHOOSE_BYPASS_PROTOCOL_BASE + 13,
        ACTION_CHOOSE_SHIFTING_SKIP,
        ACTION_CHOOSE_TEST_OF_HUMANITY_DISCARD,
        ACTION_CHOOSE_TEST_OF_HUMANITY_LOSE_TROOP,
        ACTION_CHOOSE_MODAL_A,
        ACTION_CHOOSE_MODAL_B,
        ACTION_CHOOSE_MODAL_C,
        ACTION_CHOOSE_TRASH_SKIP,
    ]
    self.register_buffer(
        "scalar_action_ids", torch.tensor(scalar_action_ids, dtype=torch.int64), persistent=False
    )

  def _sum_global_category_embeddings(
      self, global_categories: torch.Tensor
  ) -> torch.Tensor:
    result = self.phase_embedding(global_categories[:, 0])
    result = result + self.relative_seat_embedding(global_categories[:, 1])
    result = result + self.relative_seat_embedding(global_categories[:, 2])
    result = result + self.pending_decision_embedding(global_categories[:, 3])
    result = result + self.pending_continuation_embedding(global_categories[:, 4])
    result = result + self.card_embedding(global_categories[:, 5])
    result = result + self.control_space_embedding(global_categories[:, 6])
    result = result + self.relative_seat_embedding(global_categories[:, 7])
    result = result + self.relative_seat_embedding(global_categories[:, 8])
    result = result + self.relative_seat_embedding(global_categories[:, 9])
    result = result + self.relative_seat_embedding(global_categories[:, 10])
    result = result + self.relative_seat_embedding(global_categories[:, 11])
    result = result + self.relative_seat_embedding(global_categories[:, 12])
    result = result + self.relative_seat_embedding(global_categories[:, 13])
    result = result + self.relative_seat_embedding(global_categories[:, 14])
    return result

  def _sum_private_info_embeddings(self, private_info: torch.Tensor) -> torch.Tensor:
    return (
        self.card_embedding(private_info[:, 0])
        + self.faction_embedding(private_info[:, 1])
        + self.faction_embedding(private_info[:, 2])
    )

  def _encode_tokens(
      self,
      global_scalars: torch.Tensor,
      global_categories: torch.Tensor,
      player_scalars: torch.Tensor,
      player_categories: torch.Tensor,
      board_counts: torch.Tensor,
      row_cards: torch.Tensor,
      self_cards: torch.Tensor,
      self_card_mask: torch.Tensor,
      public_cards: torch.Tensor,
      public_card_mask: torch.Tensor,
      private_info: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = global_scalars.shape[0]
    cls_token = self.cls_token.expand(batch_size, -1, -1)

    global_token = self.global_scalar_proj(global_scalars)
    global_token = global_token + self._sum_global_category_embeddings(global_categories)
    global_token = global_token + self._sum_private_info_embeddings(private_info)
    global_token = global_token.unsqueeze(1)

    player_tokens = self.player_scalar_proj(player_scalars)
    player_tokens = player_tokens + self.relative_seat_embedding(
        self.player_token_seat_ids
    ).unsqueeze(0)
    player_tokens = player_tokens + self.leader_embedding(player_categories[:, :, 0])
    player_tokens = player_tokens + self.card_embedding(player_categories[:, :, 1])
    player_tokens = player_tokens + self.blocked_space_embedding(
        player_categories[:, :, 2]
    )

    board_tokens = self.board_proj(board_counts)
    board_tokens = board_tokens + self.board_space_embedding.weight.unsqueeze(0)

    row_tokens = self.card_embedding(row_cards)
    row_tokens = row_tokens + self.row_slot_embedding(self.row_slot_ids).unsqueeze(0)

    self_tokens = self.card_embedding(self_cards)
    self_tokens = self_tokens + self.zone_embedding(self.self_zone_ids).unsqueeze(0)
    self_tokens = self_tokens + self.slot_embedding(self.self_slot_ids).unsqueeze(0)

    public_tokens = self.card_embedding(public_cards)
    public_tokens = public_tokens + self.zone_embedding(self.public_zone_ids).unsqueeze(0)
    public_tokens = public_tokens + self.slot_embedding(self.public_slot_ids).unsqueeze(0)
    public_tokens = public_tokens + self.relative_seat_embedding(
        self.public_seat_ids + 1
    ).unsqueeze(0)

    tokens = torch.cat(
        (
            cls_token,
            global_token,
            player_tokens,
            board_tokens,
            row_tokens,
            self_tokens,
            public_tokens,
        ),
        dim=1,
    )
    always_visible = torch.zeros(
        (batch_size, 1 + 1 + self.max_players + self.num_board_spaces + self.row_size),
        dtype=torch.bool,
        device=global_scalars.device,
    )
    padding_mask = torch.cat(
        (
            always_visible,
            torch.eq(self_card_mask, 0),
            torch.eq(public_card_mask, 0),
        ),
        dim=1,
    )
    encoded = self.final_norm(self.encoder(tokens, src_key_padding_mask=padding_mask))
    return encoded, padding_mask

  def _index_copy_columns(
      self, logits: torch.Tensor, action_ids: torch.Tensor, values: torch.Tensor
  ) -> torch.Tensor:
    # MPS does not implement index_copy for this 2-D write pattern. Scatter keeps
    # the same semantics for our disjoint action families and works on CPU, CUDA,
    # MPS, and TorchScript.
    action_index = action_ids.unsqueeze(0).expand(logits.shape[0], action_ids.shape[0])
    return logits.scatter(1, action_index, values)

  def _score_scalar_actions(
      self, cls_token: torch.Tensor, action_ids: torch.Tensor
  ) -> torch.Tensor:
    features = cls_token.unsqueeze(1) + self.action_embedding(action_ids).unsqueeze(0)
    return self.scalar_action_scorer(features)

  def _score_single_token_actions(
      self, cls_token: torch.Tensor, tokens: torch.Tensor, action_ids: torch.Tensor
  ) -> torch.Tensor:
    features = (
        cls_token.unsqueeze(1)
        + tokens
        + self.action_embedding(action_ids).unsqueeze(0)
    )
    return self.single_token_action_scorer(features)

  def _score_pair_actions(
      self,
      cls_token: torch.Tensor,
      first_tokens: torch.Tensor,
      second_tokens: torch.Tensor,
      action_ids: torch.Tensor,
  ) -> torch.Tensor:
    pair_features = (
        cls_token[:, None, None, :]
        + first_tokens[:, :, None, :]
        + second_tokens[:, None, :, :]
        + self.action_embedding(action_ids).unsqueeze(0)
    )
    return self.pair_token_action_scorer(pair_features)

  def forward(
      self,
      global_scalars: torch.Tensor,
      global_categories: torch.Tensor,
      player_scalars: torch.Tensor,
      player_categories: torch.Tensor,
      board_counts: torch.Tensor,
      row_cards: torch.Tensor,
      self_cards: torch.Tensor,
      self_card_mask: torch.Tensor,
      public_cards: torch.Tensor,
      public_card_mask: torch.Tensor,
      private_info: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    encoded, _ = self._encode_tokens(
        global_scalars,
        global_categories,
        player_scalars,
        player_categories,
        board_counts,
        row_cards,
        self_cards,
        self_card_mask,
        public_cards,
        public_card_mask,
        private_info,
    )

    batch_size = encoded.shape[0]
    logits = encoded.new_full((batch_size, self.num_actions), -1.0e9)

    cls_token = encoded[:, 0, :]
    board_start = 1 + 1 + self.max_players
    row_start = board_start + self.num_board_spaces
    self_start = row_start + self.row_size

    player_tokens = encoded[:, 2 : 2 + self.max_players, :]
    board_tokens = encoded[:, board_start:row_start, :]
    row_tokens = encoded[:, row_start:self_start, :]

    hand_end = self_start + self.hand_slots
    intrigue_end = hand_end + self.intrigue_slots
    discard_end = intrigue_end + self.discard_slots
    played_end = discard_end + self.played_slots
    revealed_end = played_end + self.revealed_slots
    hand_tokens = encoded[:, self_start:hand_end, :]
    intrigue_tokens = encoded[:, hand_end:intrigue_end, :]
    discard_tokens = encoded[:, intrigue_end:discard_end, :]
    played_tokens = encoded[:, discard_end:played_end, :]

    logits = self._index_copy_columns(
        logits,
        self.scalar_action_ids,
        self._score_scalar_actions(cls_token, self.scalar_action_ids),
    )
    logits = self._index_copy_columns(
        logits,
        self.buy_row_action_ids,
        self._score_single_token_actions(cls_token, row_tokens, self.buy_row_action_ids),
    )
    logits = self._index_copy_columns(
        logits,
        self.plot_intrigue_action_ids,
        self._score_single_token_actions(
            cls_token, intrigue_tokens, self.plot_intrigue_action_ids
        ),
    )
    logits = self._index_copy_columns(
        logits,
        self.combat_intrigue_action_ids,
        self._score_single_token_actions(
            cls_token, intrigue_tokens, self.combat_intrigue_action_ids
        ),
    )
    logits = self._index_copy_columns(
        logits,
        self.choose_faction_action_ids,
        self._score_scalar_actions(cls_token, self.choose_faction_action_ids),
    )
    logits = self._index_copy_columns(
        logits,
        self.other_memory_discard_action_ids,
        self._score_single_token_actions(
            cls_token, discard_tokens, self.other_memory_discard_action_ids
        ),
    )
    logits = self._index_copy_columns(
        logits,
        self.choose_row_slot_action_ids,
        self._score_single_token_actions(
            cls_token, row_tokens, self.choose_row_slot_action_ids
        ),
    )
    bypass_row_tokens = row_tokens.repeat(1, 2, 1)
    logits = self._index_copy_columns(
        logits,
        self.bypass_row_action_ids,
        self._score_single_token_actions(
            cls_token, bypass_row_tokens, self.bypass_row_action_ids
        ),
    )
    logits = self._index_copy_columns(
        logits,
        self.shifting_source_action_ids,
        self._score_scalar_actions(cls_token, self.shifting_source_action_ids),
    )
    logits = self._index_copy_columns(
        logits,
        self.demand_respect_action_ids,
        self._score_scalar_actions(cls_token, self.demand_respect_action_ids),
    )
    logits = self._index_copy_columns(
        logits,
        self.choose_board_space_action_ids,
        self._score_single_token_actions(
            cls_token, board_tokens, self.choose_board_space_action_ids
        ),
    )
    logits = self._index_copy_columns(
        logits,
        self.sell_melange_action_ids,
        self._score_scalar_actions(cls_token, self.sell_melange_action_ids),
    )
    count_features = cls_token.unsqueeze(1) + self.action_embedding(
        self.combat_deploy_action_ids
    ).unsqueeze(0)
    logits = self._index_copy_columns(
        logits,
        self.combat_deploy_action_ids,
        self.count_action_scorer(count_features),
    )
    logits = self._index_copy_columns(
        logits,
        self.trash_hand_action_ids,
        self._score_single_token_actions(
            cls_token, hand_tokens, self.trash_hand_action_ids
        ),
    )
    logits = self._index_copy_columns(
        logits,
        self.trash_discard_action_ids,
        self._score_single_token_actions(
            cls_token, discard_tokens, self.trash_discard_action_ids
        ),
    )
    logits = self._index_copy_columns(
        logits,
        self.trash_played_action_ids,
        self._score_single_token_actions(
            cls_token, played_tokens, self.trash_played_action_ids
        ),
    )
    logits = self._index_copy_columns(
        logits,
        self.discard_hand_action_ids,
        self._score_single_token_actions(
            cls_token, hand_tokens, self.discard_hand_action_ids
        ),
    )
    play_agent_scores = self._score_pair_actions(
        cls_token,
        hand_tokens,
        board_tokens,
        self.play_agent_action_ids,
    )
    logits = self._index_copy_columns(
        logits,
        self.play_agent_action_ids.reshape(-1),
        play_agent_scores.reshape(batch_size, -1),
    )

    value_features = cls_token + player_tokens[:, 0, :]
    values = self.value_head(value_features).squeeze(-1)
    return logits, values


@dataclass(frozen=True)
class CheckpointMetadata:
  model_arch: str
  model_config: DuneModelConfig
  value_mean: float
  value_std: float


def create_model(config: DuneModelConfig) -> DuneStructuredPolicyNet:
  return DuneStructuredPolicyNet(config)


def save_checkpoint(
    path: str | Path,
    model: DuneStructuredPolicyNet,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    value_mean: float,
    value_std: float,
) -> None:
  checkpoint = {
      "model_arch": MODEL_ARCH,
      "model_config": asdict(model.config),
      "model_state_dict": model.state_dict(),
      "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
      "epoch": int(epoch),
      "value_mean": float(value_mean),
      "value_std": float(value_std),
  }
  torch.save(checkpoint, path)


def load_checkpoint(
    path: str | Path, device: torch.device
) -> tuple[DuneStructuredPolicyNet, CheckpointMetadata, dict[str, Any]]:
  checkpoint = torch.load(path, map_location=device)
  model_arch = str(checkpoint.get("model_arch", ""))
  if model_arch != MODEL_ARCH:
    raise ValueError(
        "Legacy Dune checkpoints are incompatible with the structured "
        f"student model ({MODEL_ARCH}). Fresh retraining is required."
    )
  if "model_config" not in checkpoint:
    raise ValueError(
        f"Checkpoint {path} is missing model_config; retraining is required."
    )
  model_config = DuneModelConfig(**dict(checkpoint["model_config"]))
  model = create_model(model_config)
  model.load_state_dict(checkpoint["model_state_dict"])
  model.to(device)
  model.eval()
  metadata = CheckpointMetadata(
      model_arch=model_arch,
      model_config=model_config,
      value_mean=float(checkpoint.get("value_mean", 0.0)),
      value_std=float(checkpoint.get("value_std", 1.0)),
  )
  return model, metadata, checkpoint


class TorchScriptPolicyModule(nn.Module):
  """Wraps the distilled policy net with metadata for native inference."""

  def __init__(
      self,
      model: DuneStructuredPolicyNet,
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

  def forward(
      self,
      global_scalars: torch.Tensor,
      global_categories: torch.Tensor,
      player_scalars: torch.Tensor,
      player_categories: torch.Tensor,
      board_counts: torch.Tensor,
      row_cards: torch.Tensor,
      self_cards: torch.Tensor,
      self_card_mask: torch.Tensor,
      public_cards: torch.Tensor,
      public_card_mask: torch.Tensor,
      private_info: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return self.model(
        global_scalars,
        global_categories,
        player_scalars,
        player_categories,
        board_counts,
        row_cards,
        self_cards,
        self_card_mask,
        public_cards,
        public_card_mask,
        private_info,
    )


def export_torchscript_model(
    path: str | Path,
    model: DuneStructuredPolicyNet,
    *,
    value_mean: float,
    value_std: float,
) -> Path:
  """Exports a distilled checkpoint as a TorchScript artifact for C++ search."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  export_model = create_model(model.config)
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
      model: DuneStructuredPolicyNet,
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
    feature_batch = stack_structured_features(
        [structured_features(state, self._player_id)]
    )
    mask = torch.from_numpy(mask_np.astype(np.bool_)).unsqueeze(0).to(self._device)
    model_inputs = feature_batch_to_torch_inputs(feature_batch, self._device)

    with torch.inference_mode():
      logits, _ = self._model(*model_inputs)
      masked_logits = apply_legal_mask(logits, mask)
      probs = torch.softmax(masked_logits, dim=-1).squeeze(0).cpu().numpy()

    if self._temperature > 0.0:
      legal_probs = np.asarray(
          [probs[action] for action in legal_actions], dtype=np.float64
      )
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
      model: DuneStructuredPolicyNet,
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
    legal_probs = np.asarray(
        [probs[action] for action in legal_actions], dtype=np.float64
    )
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
    feature_rows = [structured_features(state, player_id) for player_id in range(num_players)]
    feature_batch = stack_structured_features(feature_rows)
    model_inputs = feature_batch_to_torch_inputs(feature_batch, self._device)
    current_player = state.current_player()
    legal_actions = state.legal_actions()
    legal_mask_t = torch.from_numpy(
        legal_action_mask(state).astype(np.bool_, copy=False)
    ).unsqueeze(0).to(self._device)

    with torch.inference_mode():
      logits_t, values_t = self._model(*model_inputs)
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


def ismcts_final_policy_type_enum(policy_name: str):
  policy = policy_name.strip().lower()
  if policy in ("normalized_visit_count", "normalized_visited_count"):
    return ismcts.ISMCTSFinalPolicyType.NORMALIZED_VISITED_COUNT
  if policy == "max_visit_count":
    return ismcts.ISMCTSFinalPolicyType.MAX_VISIT_COUNT
  if policy == "max_value":
    return ismcts.ISMCTSFinalPolicyType.MAX_VALUE
  raise ValueError(
      f"Unsupported final_policy_type={policy_name!r}; expected one of "
      f"{', '.join(SUPPORTED_ISMCTS_FINAL_POLICY_TYPES)}."
  )


def ismcts_final_policy_type_pyspiel(policy_name: str):
  policy = policy_name.strip().lower()
  if policy in ("normalized_visit_count", "normalized_visited_count"):
    return pyspiel.ISMCTSFinalPolicyType.NORMALIZED_VISIT_COUNT
  if policy == "max_visit_count":
    return pyspiel.ISMCTSFinalPolicyType.MAX_VISIT_COUNT
  if policy == "max_value":
    return pyspiel.ISMCTSFinalPolicyType.MAX_VALUE
  raise ValueError(
      f"Unsupported final_policy_type={policy_name!r}; expected one of "
      f"{', '.join(SUPPORTED_ISMCTS_FINAL_POLICY_TYPES)}."
  )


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
    model: DuneStructuredPolicyNet,
    metadata: CheckpointMetadata,
    device: torch.device,
    seed: int,
    uct_c: float,
    max_simulations: int,
    max_world_samples: int,
    cache_size: int = 4096,
    child_selection_policy: str = "puct",
    final_policy_type: str = "normalized_visit_count",
) -> GuidedISMCTSBot:
  """Builds a Python ISMCTS bot guided by a distilled policy/value net."""
  selection_policy = guided_child_selection_policy_enum(child_selection_policy)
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
          final_policy_type=ismcts_final_policy_type_enum(final_policy_type),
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
    final_policy_type: str = "normalized_visit_count",
) -> pyspiel.Bot:
  """Builds the native C++ ISMCTS bot backed by a shared TorchScript evaluator."""
  return pyspiel.make_dune_imperium_guided_ismcts_bot(
      seed + player_id,
      evaluator,
      uct_c,
      max_simulations,
      max_world_samples,
      ismcts_final_policy_type_pyspiel(final_policy_type),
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
