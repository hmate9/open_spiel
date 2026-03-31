// Copyright 2026 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "open_spiel/games/dune_imperium/torchscript_evaluator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <future>  // NOLINT
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/container/flat_hash_map.h"
#include "open_spiel/abseil-cpp/absl/hash/hash.h"
#include "open_spiel/abseil-cpp/absl/synchronization/mutex.h"
#include "open_spiel/abseil-cpp/absl/time/clock.h"
#include "open_spiel/abseil-cpp/absl/time/time.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/thread.h"
#include "open_spiel/utils/threaded_queue.h"

#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
#include <torch/script.h>
#include <torch/torch.h>
#endif

namespace open_spiel {
namespace dune_imperium {

namespace {

struct CacheKey {
  uint64_t hi;
  uint64_t lo;

  bool operator==(const CacheKey& other) const {
    return hi == other.hi && lo == other.lo;
  }

  template <typename H>
  friend H AbslHashValue(H h, const CacheKey& key) {
    return H::combine(std::move(h), key.hi, key.lo);
  }
};

}  // namespace

struct DuneImperiumTorchScriptEvaluator::Impl {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  using InferenceOutputs = DuneImperiumTorchScriptOutputs;

  struct InferenceInputs {
    CacheKey key;
    int current_player;
    std::vector<Action> legal_actions;
    std::vector<DuneStructuredFeatures> features;
  };

  struct BatchScratch {
    std::vector<float> global_scalars;
    std::vector<int64_t> global_categories;
    std::vector<float> player_scalars;
    std::vector<int64_t> player_categories;
    std::vector<float> board_counts;
    std::vector<int64_t> row_cards;
    std::vector<int64_t> self_cards;
    std::vector<uint8_t> self_card_mask;
    std::vector<int64_t> public_cards;
    std::vector<uint8_t> public_card_mask;
    std::vector<int64_t> private_info;
    std::vector<int64_t> policy_rows;
    std::vector<int64_t> legal_action_lengths;
    std::vector<int64_t> padded_legal_actions;
    std::vector<uint8_t> legal_action_mask;
  };

  struct TimingStatsSnapshot {
    BasicStats cache_lookup_hit;
    BasicStats cache_lookup_miss;
    BasicStats inflight_wait;
    BasicStats input_build;
    BasicStats queue_wait;
    BasicStats batch_observation_pack;
    BasicStats model_forward;
    BasicStats policy_postprocess;
  };

  struct QueueItem {
    InferenceInputs inputs;
    absl::Time enqueue_time;
    std::promise<InferenceOutputs>* promise;
  };

  Impl(const Game& game, const std::string& torchscript_path,
       const std::string& device, int batch_size, int threads, int cache_size,
       int cache_shards, int batch_wait_us)
      : game(game),
        num_players(game.NumPlayers()),
        batch_size(std::max(1, batch_size)),
        queue(std::max(4, std::max(1, batch_size) * std::max(1, threads) * 4)),
        batch_size_hist(std::max(2, batch_size + 1)) {
    SPIEL_CHECK_GE(num_players, 2);
    const int effective_cache_size = std::max(0, cache_size);
    if (effective_cache_size > 0) {
      cache_shards = std::max(1, cache_shards);
      cache.reserve(cache_shards);
      for (int i = 0; i < cache_shards; ++i) {
        cache.push_back(std::make_unique<LRUCache<CacheKey, InferenceOutputs>>(
            effective_cache_size / cache_shards));
      }
    }

    torch_device = torch::Device(device);
    this->batch_wait_us = batch_wait_us > 0
                              ? batch_wait_us
                              : (torch_device.type() == c10::DeviceType::MPS
                                     ? 200
                                     : 100);
    thread_count = batch_size > 1 ? std::max(0, threads) : 0;
    // The direct batched path shares the evaluator with the background
    // single-state queue. Keep one extra module copy reserved for direct
    // batch evaluation so CUDA inference never races on the same module.
    const int model_copies = std::max(1, thread_count + 1);
    modules.reserve(model_copies);
    for (int i = 0; i < model_copies; ++i) {
      torch::jit::script::Module module = torch::jit::load(torchscript_path);
      module.to(torch_device);
      module.eval();
      modules.push_back(std::move(module));
    }
    value_mean = ReadScalar(modules[0], "value_mean");
    value_std = std::max(1e-6, ReadScalar(modules[0], "value_std"));

    for (int i = 0; i < thread_count; ++i) {
      inference_threads.emplace_back([this, i]() { this->Runner(i); });
    }
  }

  ~Impl() {
    stop.Stop();
    queue.BlockNewValues();
    queue.Clear();
    for (auto& thread : inference_threads) {
      thread.join();
    }
  }

  static double ReadScalar(const torch::jit::script::Module& module,
                           const char* attr_name) {
    if (!module.hasattr(attr_name)) {
      return 0.0;
    }
    torch::Tensor tensor = module.attr(attr_name).toTensor().cpu();
    return tensor.item<double>();
  }

  static CacheKey KeyForState(const DuneImperiumState& state) {
    const std::array<uint64_t, 2> key = state.GuidedEvaluatorCacheKey();
    return CacheKey{key[0], key[1]};
  }

  void AddTimingStat(BasicStats* stats, absl::Duration duration) {
    absl::MutexLock lock(&stats_mu);
    stats->Add(absl::ToDoubleMilliseconds(duration) / 1000.0);
  }

  TimingStatsSnapshot TimingStats() {
    absl::MutexLock lock(&stats_mu);
    return timing_stats;
  }

  InferenceInputs BuildInputs(const State& state) const {
    const auto* dune_state = dynamic_cast<const DuneImperiumState*>(&state);
    SPIEL_CHECK_TRUE(dune_state != nullptr);
    SPIEL_CHECK_FALSE(state.IsChanceNode());
    SPIEL_CHECK_FALSE(state.IsTerminal());

    InferenceInputs inputs;
    inputs.key = KeyForState(*dune_state);
    inputs.current_player = state.CurrentPlayer();
    inputs.legal_actions = state.LegalActions();
    inputs.features.reserve(num_players);
    for (int player = 0; player < num_players; ++player) {
      inputs.features.push_back(dune_state->StructuredFeatures(player));
    }
    return inputs;
  }

  std::vector<InferenceOutputs> EvaluateBatchVector(
      torch::jit::script::Module& module,
      const std::vector<InferenceInputs>& batch_inputs,
      BatchScratch* scratch) {
    SPIEL_CHECK_FALSE(batch_inputs.empty());
    const int batch_states = batch_inputs.size();
    const int total_rows = batch_states * num_players;
    SPIEL_CHECK_TRUE(scratch != nullptr);
    absl::Time pack_start = absl::Now();
    scratch->global_scalars.clear();
    scratch->global_scalars.reserve(total_rows * kStructuredGlobalScalarCount);
    scratch->global_categories.clear();
    scratch->global_categories.reserve(total_rows * kStructuredGlobalCategoryCount);
    scratch->player_scalars.clear();
    scratch->player_scalars.reserve(total_rows * kMaxPlayers *
                                    kStructuredPlayerScalarCount);
    scratch->player_categories.clear();
    scratch->player_categories.reserve(total_rows * kMaxPlayers *
                                       kStructuredPlayerCategoryCount);
    scratch->board_counts.clear();
    scratch->board_counts.reserve(total_rows * kNumBoardSpaces * kMaxPlayers);
    scratch->row_cards.clear();
    scratch->row_cards.reserve(total_rows * kImperiumRowSize);
    scratch->self_cards.clear();
    scratch->self_cards.reserve(total_rows * kStructuredSelfCardCount);
    scratch->self_card_mask.clear();
    scratch->self_card_mask.reserve(total_rows * kStructuredSelfCardCount);
    scratch->public_cards.clear();
    scratch->public_cards.reserve(total_rows * kStructuredPublicCardCount);
    scratch->public_card_mask.clear();
    scratch->public_card_mask.reserve(total_rows * kStructuredPublicCardCount);
    scratch->private_info.clear();
    scratch->private_info.reserve(total_rows * kStructuredPrivateInfoCount);
    scratch->policy_rows.clear();
    scratch->policy_rows.reserve(batch_states);
    scratch->legal_action_lengths.clear();
    scratch->legal_action_lengths.reserve(batch_states);

    auto append_int32_array = [](const auto& source, std::vector<int64_t>* dest) {
      for (const auto value : source) {
        dest->push_back(static_cast<int64_t>(value));
      }
    };
    auto append_uint8_array = [](const auto& source, std::vector<uint8_t>* dest) {
      dest->insert(dest->end(), source.begin(), source.end());
    };
    auto append_float_array = [](const auto& source, std::vector<float>* dest) {
      dest->insert(dest->end(), source.begin(), source.end());
    };

    int max_legal_actions = 0;
    for (const InferenceInputs& input : batch_inputs) {
      SPIEL_CHECK_EQ(input.features.size(), num_players);
      for (const DuneStructuredFeatures& features : input.features) {
        append_float_array(features.global_scalars, &scratch->global_scalars);
        append_int32_array(features.global_categories, &scratch->global_categories);
        append_float_array(features.player_scalars, &scratch->player_scalars);
        append_int32_array(features.player_categories, &scratch->player_categories);
        append_float_array(features.board_counts, &scratch->board_counts);
        append_int32_array(features.row_cards, &scratch->row_cards);
        append_int32_array(features.self_cards, &scratch->self_cards);
        append_uint8_array(features.self_card_mask, &scratch->self_card_mask);
        append_int32_array(features.public_cards, &scratch->public_cards);
        append_uint8_array(features.public_card_mask, &scratch->public_card_mask);
        append_int32_array(features.private_info, &scratch->private_info);
      }
      scratch->policy_rows.push_back(
          static_cast<int64_t>(scratch->policy_rows.size() * num_players +
                               input.current_player));
      const int legal_count = input.legal_actions.size();
      scratch->legal_action_lengths.push_back(legal_count);
      max_legal_actions = std::max(max_legal_actions, legal_count);
    }

    scratch->padded_legal_actions.assign(batch_states * max_legal_actions, 0);
    scratch->legal_action_mask.assign(batch_states * max_legal_actions, 0);
    for (int batch_index = 0; batch_index < batch_states; ++batch_index) {
      const InferenceInputs& input = batch_inputs[batch_index];
      for (int legal_index = 0; legal_index < input.legal_actions.size();
           ++legal_index) {
        const int offset = batch_index * max_legal_actions + legal_index;
        scratch->padded_legal_actions[offset] =
            static_cast<int64_t>(input.legal_actions[legal_index]);
        scratch->legal_action_mask[offset] = 1;
      }
    }

    torch::Tensor global_scalars_tensor = torch::from_blob(
        scratch->global_scalars.data(),
        {total_rows, kStructuredGlobalScalarCount}, torch::kFloat32);
    torch::Tensor global_categories_tensor = torch::from_blob(
        scratch->global_categories.data(),
        {total_rows, kStructuredGlobalCategoryCount},
        torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor player_scalars_tensor = torch::from_blob(
        scratch->player_scalars.data(),
        {total_rows, kMaxPlayers, kStructuredPlayerScalarCount}, torch::kFloat32);
    torch::Tensor player_categories_tensor = torch::from_blob(
        scratch->player_categories.data(),
        {total_rows, kMaxPlayers, kStructuredPlayerCategoryCount},
        torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor board_counts_tensor = torch::from_blob(
        scratch->board_counts.data(),
        {total_rows, kNumBoardSpaces, kMaxPlayers}, torch::kFloat32);
    torch::Tensor row_cards_tensor = torch::from_blob(
        scratch->row_cards.data(), {total_rows, kImperiumRowSize},
        torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor self_cards_tensor = torch::from_blob(
        scratch->self_cards.data(), {total_rows, kStructuredSelfCardCount},
        torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor self_card_mask_tensor = torch::from_blob(
        scratch->self_card_mask.data(), {total_rows, kStructuredSelfCardCount},
        torch::TensorOptions().dtype(torch::kUInt8))
            .to(torch::kBool);
    torch::Tensor public_cards_tensor = torch::from_blob(
        scratch->public_cards.data(), {total_rows, kStructuredPublicCardCount},
        torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor public_card_mask_tensor = torch::from_blob(
        scratch->public_card_mask.data(),
        {total_rows, kStructuredPublicCardCount},
        torch::TensorOptions().dtype(torch::kUInt8))
            .to(torch::kBool);
    torch::Tensor private_info_tensor = torch::from_blob(
        scratch->private_info.data(), {total_rows, kStructuredPrivateInfoCount},
        torch::TensorOptions().dtype(torch::kInt64));
    if (!torch_device.is_cpu()) {
      global_scalars_tensor = global_scalars_tensor.to(torch_device);
      global_categories_tensor = global_categories_tensor.to(torch_device);
      player_scalars_tensor = player_scalars_tensor.to(torch_device);
      player_categories_tensor = player_categories_tensor.to(torch_device);
      board_counts_tensor = board_counts_tensor.to(torch_device);
      row_cards_tensor = row_cards_tensor.to(torch_device);
      self_cards_tensor = self_cards_tensor.to(torch_device);
      self_card_mask_tensor = self_card_mask_tensor.to(torch_device);
      public_cards_tensor = public_cards_tensor.to(torch_device);
      public_card_mask_tensor = public_card_mask_tensor.to(torch_device);
      private_info_tensor = private_info_tensor.to(torch_device);
    }
    AddTimingStat(&timing_stats.batch_observation_pack, absl::Now() - pack_start);

    absl::Time forward_start = absl::Now();
    c10::InferenceMode guard;
    torch::IValue result = module.forward({global_scalars_tensor,
                                           global_categories_tensor,
                                           player_scalars_tensor,
                                           player_categories_tensor,
                                           board_counts_tensor,
                                           row_cards_tensor,
                                           self_cards_tensor,
                                           self_card_mask_tensor,
                                           public_cards_tensor,
                                           public_card_mask_tensor,
                                           private_info_tensor});
    AddTimingStat(&timing_stats.model_forward, absl::Now() - forward_start);

    absl::Time postprocess_start = absl::Now();
    auto tuple = result.toTuple();
    SPIEL_CHECK_EQ(tuple->elements().size(), 2);
    torch::Tensor logits_tensor = tuple->elements()[0].toTensor();
    torch::Tensor values_tensor = tuple->elements()[1].toTensor();
    torch::Tensor row_indices_tensor =
        torch::from_blob(scratch->policy_rows.data(), {batch_states},
                         torch::TensorOptions().dtype(torch::kInt64))
            .clone();
    torch::Tensor legal_index_tensor =
        torch::from_blob(scratch->padded_legal_actions.data(),
                         {batch_states, max_legal_actions},
                         torch::TensorOptions().dtype(torch::kInt64))
            .clone();
    torch::Tensor legal_mask_tensor =
        torch::from_blob(scratch->legal_action_mask.data(),
                         {batch_states, max_legal_actions},
                         torch::TensorOptions().dtype(torch::kUInt8))
            .to(torch::kBool)
            .clone();
    if (!logits_tensor.device().is_cpu()) {
      row_indices_tensor = row_indices_tensor.to(logits_tensor.device());
      legal_index_tensor = legal_index_tensor.to(logits_tensor.device());
      legal_mask_tensor = legal_mask_tensor.to(logits_tensor.device());
    }
    torch::Tensor current_player_logits =
        logits_tensor.index_select(0, row_indices_tensor);
    torch::Tensor gathered_legal_logits =
        current_player_logits.gather(/*dim=*/1, legal_index_tensor);
    torch::Tensor masked_legal_logits = gathered_legal_logits.masked_fill(
        ~legal_mask_tensor, std::numeric_limits<float>::lowest());
    torch::Tensor legal_probability_tensor =
        torch::softmax(masked_legal_logits, /*dim=*/1);
    torch::Tensor reshaped_values_tensor =
        values_tensor.reshape({batch_states, num_players});
    reshaped_values_tensor =
        reshaped_values_tensor * value_std + value_mean;
    if (!legal_probability_tensor.device().is_cpu()) {
      legal_probability_tensor = legal_probability_tensor.to(torch::kCPU);
    }
    if (!reshaped_values_tensor.device().is_cpu()) {
      reshaped_values_tensor = reshaped_values_tensor.to(torch::kCPU);
    }
    legal_probability_tensor = legal_probability_tensor.contiguous();
    reshaped_values_tensor = reshaped_values_tensor.contiguous();

    auto legal_probabilities = legal_probability_tensor.accessor<float, 2>();
    auto values = reshaped_values_tensor.accessor<float, 2>();

    std::vector<InferenceOutputs> outputs(batch_states);
    for (int batch_index = 0; batch_index < batch_states; ++batch_index) {
      InferenceOutputs& output = outputs[batch_index];
      output.values.resize(num_players);
      for (int player = 0; player < num_players; ++player) {
        output.values[player] = values[batch_index][player];
      }
      const InferenceInputs& input = batch_inputs[batch_index];
      if (input.legal_actions.empty()) {
        continue;
      }
      output.policy.reserve(input.legal_actions.size());
      for (int legal_index = 0; legal_index < input.legal_actions.size();
           ++legal_index) {
        output.policy.push_back(
            {input.legal_actions[legal_index],
             legal_probabilities[batch_index][legal_index]});
      }
    }
    AddTimingStat(&timing_stats.policy_postprocess,
                  absl::Now() - postprocess_start);
    return outputs;
  }

  InferenceOutputs Inference(const State& state) {
    const auto* dune_state = dynamic_cast<const DuneImperiumState*>(&state);
    SPIEL_CHECK_TRUE(dune_state != nullptr);
    CacheKey key = KeyForState(*dune_state);
    if (!cache.empty()) {
      absl::Time cache_lookup_start = absl::Now();
      const int cache_shard = key.hi % cache.size();
      absl::optional<const InferenceOutputs> cached = cache[cache_shard]->Get(key);
      if (cached) {
        AddTimingStat(&timing_stats.cache_lookup_hit,
                      absl::Now() - cache_lookup_start);
    return *cached;
      }
      AddTimingStat(&timing_stats.cache_lookup_miss,
                    absl::Now() - cache_lookup_start);
    }

    std::shared_future<InferenceOutputs> inflight_future;
    std::promise<InferenceOutputs> inflight_promise;
    bool owns_inflight = false;
    {
      absl::MutexLock lock(&inflight_mu);
      auto [iter, inserted] =
          inflight.try_emplace(key, std::shared_future<InferenceOutputs>());
      if (inserted) {
        inflight_future = inflight_promise.get_future().share();
        iter->second = inflight_future;
        owns_inflight = true;
      } else {
        inflight_future = iter->second;
      }
    }
    if (!owns_inflight) {
      absl::Time inflight_wait_start = absl::Now();
      const InferenceOutputs& shared_outputs = inflight_future.get();
      AddTimingStat(&timing_stats.inflight_wait,
                    absl::Now() - inflight_wait_start);
      return shared_outputs;
    }

    absl::Time input_build_start = absl::Now();
    InferenceInputs inputs = BuildInputs(state);
    AddTimingStat(&timing_stats.input_build, absl::Now() - input_build_start);
    InferenceOutputs outputs;
    try {
      if (thread_count == 0) {
        BatchScratch scratch;
        outputs = EvaluateBatchVector(modules[0], std::vector{std::move(inputs)},
                                      &scratch)[0];
      } else {
        std::promise<InferenceOutputs> promise;
        std::future<InferenceOutputs> future = promise.get_future();
        queue.Push(QueueItem{std::move(inputs), absl::Now(), &promise});
        outputs = future.get();
      }
      if (!cache.empty()) {
        const int cache_shard = key.hi % cache.size();
        cache[cache_shard]->Set(key, outputs);
      }
      inflight_promise.set_value(outputs);
    } catch (...) {
      inflight_promise.set_exception(std::current_exception());
      {
        absl::MutexLock lock(&inflight_mu);
        inflight.erase(key);
      }
      throw;
    }
    {
      absl::MutexLock lock(&inflight_mu);
      inflight.erase(key);
    }
    return outputs;
  }

  void Runner(int thread_index) {
    torch::jit::script::Module& module = modules[thread_index];
    std::vector<InferenceInputs> batch_inputs;
    std::vector<absl::Time> enqueue_times;
    std::vector<std::promise<InferenceOutputs>*> promises;
    BatchScratch scratch;
    batch_inputs.reserve(batch_size);
    enqueue_times.reserve(batch_size);
    promises.reserve(batch_size);
    while (!stop.StopRequested()) {
      {
        absl::MutexLock lock(inference_queue_mu);
        absl::Time deadline = absl::InfiniteFuture();
        for (int i = 0; i < batch_size; ++i) {
          absl::optional<QueueItem> item = queue.Pop(deadline);
          if (!item) {
            break;
          }
          if (batch_inputs.empty()) {
            deadline = absl::Now() + absl::Microseconds(batch_wait_us);
          }
          batch_inputs.push_back(std::move(item->inputs));
          enqueue_times.push_back(item->enqueue_time);
          promises.push_back(item->promise);
        }
      }
      if (batch_inputs.empty()) {
        continue;
      }

      absl::Time eval_start = absl::Now();
      {
        absl::MutexLock lock(&stats_mu);
        batch_size_stats.Add(batch_inputs.size());
        batch_size_hist.Add(batch_inputs.size());
        for (const absl::Time enqueue_time : enqueue_times) {
          timing_stats.queue_wait.Add(
              absl::ToDoubleMilliseconds(eval_start - enqueue_time) / 1000.0);
        }
      }

      std::vector<InferenceOutputs> outputs =
          EvaluateBatchVector(module, batch_inputs, &scratch);
      for (int i = 0; i < promises.size(); ++i) {
        promises[i]->set_value(outputs[i]);
      }
      batch_inputs.clear();
      enqueue_times.clear();
      promises.clear();
    }
  }

  const Game& game;
  const int num_players;
  int batch_size;
  int batch_wait_us = 100;
  int thread_count = 0;
  torch::Device torch_device = torch::kCPU;
  double value_mean = 0.0;
  double value_std = 1.0;
  std::vector<torch::jit::script::Module> modules;
  std::vector<std::unique_ptr<LRUCache<CacheKey, InferenceOutputs>>> cache;
  absl::flat_hash_map<CacheKey, std::shared_future<InferenceOutputs>> inflight;
  ThreadedQueue<QueueItem> queue;
  StopToken stop;
  std::vector<Thread> inference_threads;
  absl::Mutex direct_eval_mu;
  absl::Mutex inference_queue_mu;
  absl::Mutex inflight_mu;
  absl::Mutex stats_mu;
  BasicStats batch_size_stats;
  HistogramNumbered batch_size_hist;
  TimingStatsSnapshot timing_stats;
#else
  Impl() = default;
#endif  // OPEN_SPIEL_BUILD_WITH_LIBTORCH
};

DuneImperiumTorchScriptEvaluator::DuneImperiumTorchScriptEvaluator(
    const Game& game, const std::string& torchscript_path,
    const std::string& device, int batch_size, int threads, int cache_size,
    int cache_shards, int batch_wait_us) {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  impl_ = std::make_unique<Impl>(game, torchscript_path, device, batch_size,
                                 threads, cache_size, cache_shards,
                                 batch_wait_us);
#else
  (void)game;
  (void)torchscript_path;
  (void)device;
  (void)batch_size;
  (void)threads;
  (void)cache_size;
  (void)cache_shards;
  (void)batch_wait_us;
  impl_ = std::make_unique<Impl>();
#endif
}

DuneImperiumTorchScriptEvaluator::~DuneImperiumTorchScriptEvaluator() = default;

std::vector<double> DuneImperiumTorchScriptEvaluator::Evaluate(
    const State& state) {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  if (state.IsTerminal()) {
    return state.Returns();
  }
  return impl_->Inference(state).values;
#else
  SpielFatalError(
      "Dune TorchScript evaluator requires OPEN_SPIEL_BUILD_WITH_LIBTORCH.");
  return {};
#endif
}

ActionsAndProbs DuneImperiumTorchScriptEvaluator::Prior(const State& state) {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  if (state.IsChanceNode()) {
    return state.ChanceOutcomes();
  }
  if (state.IsTerminal()) {
    return {};
  }
  return impl_->Inference(state).policy;
#else
  SpielFatalError(
      "Dune TorchScript evaluator requires OPEN_SPIEL_BUILD_WITH_LIBTORCH.");
  return {};
#endif
}

std::vector<DuneImperiumTorchScriptOutputs>
DuneImperiumTorchScriptEvaluator::EvaluatePriorBatch(
    absl::Span<const State* const> states) {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  std::vector<DuneImperiumTorchScriptOutputs> outputs(states.size());
  if (states.empty()) {
    return outputs;
  }

  std::vector<Impl::InferenceInputs> batch_inputs;
  std::vector<CacheKey> batch_keys;
  absl::flat_hash_map<CacheKey, int> pending_by_key;
  batch_inputs.reserve(states.size());
  batch_keys.reserve(states.size());

  for (int state_index = 0; state_index < states.size(); ++state_index) {
    const State* state = states[state_index];
    SPIEL_CHECK_TRUE(state != nullptr);
    if (state->IsTerminal()) {
      outputs[state_index].values = state->Returns();
      continue;
    }
    if (state->IsChanceNode()) {
      outputs[state_index].policy = state->ChanceOutcomes();
      continue;
    }

    const auto* dune_state =
        dynamic_cast<const DuneImperiumState*>(state);
    SPIEL_CHECK_TRUE(dune_state != nullptr);
    const CacheKey key = Impl::KeyForState(*dune_state);
    if (!impl_->cache.empty()) {
      absl::Time cache_lookup_start = absl::Now();
      const int cache_shard = key.hi % impl_->cache.size();
      absl::optional<const Impl::InferenceOutputs> cached =
          impl_->cache[cache_shard]->Get(key);
      if (cached) {
        impl_->AddTimingStat(&impl_->timing_stats.cache_lookup_hit,
                             absl::Now() - cache_lookup_start);
        outputs[state_index] = *cached;
        continue;
      }
      impl_->AddTimingStat(&impl_->timing_stats.cache_lookup_miss,
                           absl::Now() - cache_lookup_start);
    }

    auto [pending_it, inserted] =
        pending_by_key.try_emplace(key, batch_inputs.size());
    if (inserted) {
      absl::Time input_build_start = absl::Now();
      batch_inputs.push_back(impl_->BuildInputs(*state));
      batch_keys.push_back(key);
      impl_->AddTimingStat(&impl_->timing_stats.input_build,
                           absl::Now() - input_build_start);
    }
  }

  if (!batch_inputs.empty()) {
    Impl::BatchScratch scratch;
    std::vector<Impl::InferenceOutputs> batch_outputs;
    {
      absl::MutexLock lock(&impl_->direct_eval_mu);
      {
        absl::MutexLock stats_lock(&impl_->stats_mu);
        impl_->batch_size_stats.Add(batch_inputs.size());
        impl_->batch_size_hist.Add(batch_inputs.size());
      }
      batch_outputs =
          impl_->EvaluateBatchVector(impl_->modules.back(), batch_inputs,
                                     &scratch);
    }
    for (int batch_index = 0; batch_index < batch_outputs.size(); ++batch_index) {
      if (!impl_->cache.empty()) {
        const int cache_shard = batch_keys[batch_index].hi % impl_->cache.size();
        impl_->cache[cache_shard]->Set(batch_keys[batch_index],
                                       batch_outputs[batch_index]);
      }
    }
    for (int state_index = 0; state_index < states.size(); ++state_index) {
      const State* state = states[state_index];
      if (state == nullptr || state->IsTerminal() || state->IsChanceNode()) {
        continue;
      }
      const auto* dune_state =
          dynamic_cast<const DuneImperiumState*>(state);
      SPIEL_CHECK_TRUE(dune_state != nullptr);
      const CacheKey key = Impl::KeyForState(*dune_state);
      const int batch_index = pending_by_key.find(key)->second;
      outputs[state_index] = batch_outputs[batch_index];
    }
  }

  return outputs;
#else
  (void)states;
  SpielFatalError(
      "Dune TorchScript evaluator requires OPEN_SPIEL_BUILD_WITH_LIBTORCH.");
  return {};
#endif
}

void DuneImperiumTorchScriptEvaluator::ClearCache() {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  for (auto& shard : impl_->cache) {
    shard->Clear();
  }
#endif
}

LRUCacheInfo DuneImperiumTorchScriptEvaluator::CacheInfo() {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  LRUCacheInfo info;
  for (auto& shard : impl_->cache) {
    info += shard->Info();
  }
  return info;
#else
  return {};
#endif
}

void DuneImperiumTorchScriptEvaluator::ResetBatchSizeStats() {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  absl::MutexLock lock(&impl_->stats_mu);
  impl_->batch_size_stats.Reset();
  impl_->batch_size_hist.Reset();
#endif
}

BasicStats DuneImperiumTorchScriptEvaluator::BatchSizeStats() {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  absl::MutexLock lock(&impl_->stats_mu);
  return impl_->batch_size_stats;
#else
  return {};
#endif
}

HistogramNumbered DuneImperiumTorchScriptEvaluator::BatchSizeHistogram() {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  absl::MutexLock lock(&impl_->stats_mu);
  return impl_->batch_size_hist;
#else
  return HistogramNumbered(2);
#endif
}

std::vector<std::pair<std::string, BasicStats>>
DuneImperiumTorchScriptEvaluator::TimingStats() {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  const Impl::TimingStatsSnapshot stats = impl_->TimingStats();
  return {
      {"cache_lookup_hit_seconds", stats.cache_lookup_hit},
      {"cache_lookup_miss_seconds", stats.cache_lookup_miss},
      {"inflight_wait_seconds", stats.inflight_wait},
      {"input_build_seconds", stats.input_build},
      {"queue_wait_seconds", stats.queue_wait},
      {"batch_observation_pack_seconds", stats.batch_observation_pack},
      {"model_forward_seconds", stats.model_forward},
      {"policy_postprocess_seconds", stats.policy_postprocess},
  };
#else
  return {};
#endif
}

bool DuneImperiumTorchScriptEnabled() {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  return true;
#else
  return false;
#endif
}

std::shared_ptr<DuneImperiumTorchScriptEvaluator>
MakeDuneImperiumTorchScriptEvaluator(const Game& game,
                                     const std::string& torchscript_path,
                                     const std::string& device, int batch_size,
                                     int threads, int cache_size,
                                     int cache_shards, int batch_wait_us) {
  return std::make_shared<DuneImperiumTorchScriptEvaluator>(
      game, torchscript_path, device, batch_size, threads, cache_size,
      cache_shards, batch_wait_us);
}

}  // namespace dune_imperium
}  // namespace open_spiel
