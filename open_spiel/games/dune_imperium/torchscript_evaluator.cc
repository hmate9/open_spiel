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
  struct InferenceInputs {
    CacheKey key;
    int current_player;
    std::vector<Action> legal_actions;
    std::vector<float> observations;
  };

  struct InferenceOutputs {
    std::vector<double> values;
    ActionsAndProbs policy;
  };

  struct BatchScratch {
    std::vector<float> flat_observations;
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
       int cache_shards)
      : game(game),
        num_players(game.NumPlayers()),
        observation_size(game.ObservationTensorShape()[0]),
        batch_size(std::max(1, batch_size)),
        queue(std::max(4, std::max(1, batch_size) * std::max(1, threads) * 4)),
        batch_size_hist(std::max(2, batch_size + 1)) {
    SPIEL_CHECK_GE(num_players, 2);
    SPIEL_CHECK_GT(observation_size, 0);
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
    thread_count = batch_size > 1 ? std::max(0, threads) : 0;
    const int model_copies = std::max(1, thread_count);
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
    inputs.observations.reserve(num_players * observation_size);
    for (int player = 0; player < num_players; ++player) {
      std::vector<float> observation = state.ObservationTensor(player);
      SPIEL_CHECK_EQ(observation.size(), observation_size);
      inputs.observations.insert(inputs.observations.end(), observation.begin(),
                                 observation.end());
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
    scratch->flat_observations.clear();
    scratch->flat_observations.reserve(total_rows * observation_size);
    for (const InferenceInputs& input : batch_inputs) {
      scratch->flat_observations.insert(scratch->flat_observations.end(),
                                        input.observations.begin(),
                                        input.observations.end());
    }

    torch::Tensor observation_tensor =
        torch::from_blob(scratch->flat_observations.data(),
                         {total_rows, observation_size}, torch::kFloat32);
    if (!torch_device.is_cpu()) {
      observation_tensor = observation_tensor.to(torch_device);
    }
    AddTimingStat(&timing_stats.batch_observation_pack, absl::Now() - pack_start);

    absl::Time forward_start = absl::Now();
    c10::InferenceMode guard;
    torch::IValue result = module.forward({observation_tensor});
    AddTimingStat(&timing_stats.model_forward, absl::Now() - forward_start);

    absl::Time postprocess_start = absl::Now();
    auto tuple = result.toTuple();
    SPIEL_CHECK_EQ(tuple->elements().size(), 2);
    torch::Tensor logits_tensor = tuple->elements()[0].toTensor();
    torch::Tensor values_tensor = tuple->elements()[1].toTensor();
    std::vector<int64_t> policy_rows(batch_states);
    for (int batch_index = 0; batch_index < batch_states; ++batch_index) {
      policy_rows[batch_index] =
          static_cast<int64_t>(batch_index * num_players +
                               batch_inputs[batch_index].current_player);
    }
    torch::Tensor row_indices_tensor =
        torch::tensor(policy_rows, torch::TensorOptions().dtype(torch::kInt64));
    if (!logits_tensor.device().is_cpu()) {
      row_indices_tensor = row_indices_tensor.to(logits_tensor.device());
    }
    logits_tensor = logits_tensor.index_select(0, row_indices_tensor);
    if (!logits_tensor.device().is_cpu()) {
      logits_tensor = logits_tensor.to(torch::kCPU);
    }
    if (!values_tensor.device().is_cpu()) {
      values_tensor = values_tensor.to(torch::kCPU);
    }
    logits_tensor = logits_tensor.contiguous();
    values_tensor = values_tensor.contiguous();

    auto logits = logits_tensor.accessor<float, 2>();
    auto values = values_tensor.accessor<float, 1>();

    std::vector<InferenceOutputs> outputs(batch_states);
    for (int batch_index = 0; batch_index < batch_states; ++batch_index) {
      InferenceOutputs& output = outputs[batch_index];
      output.values.resize(num_players);
      const int row_offset = batch_index * num_players;
      for (int player = 0; player < num_players; ++player) {
        output.values[player] =
            values[row_offset + player] * value_std + value_mean;
      }
      const InferenceInputs& input = batch_inputs[batch_index];
      if (input.legal_actions.empty()) {
        continue;
      }
      std::vector<double> legal_logits;
      legal_logits.reserve(input.legal_actions.size());
      double max_logit = -std::numeric_limits<double>::infinity();
      for (Action action : input.legal_actions) {
        const double logit = logits[batch_index][action];
        legal_logits.push_back(logit);
        max_logit = std::max(max_logit, logit);
      }
      double total = 0.0;
      for (double& logit : legal_logits) {
        logit = std::exp(logit - max_logit);
        total += logit;
      }
      if (!std::isfinite(total) || total <= 0.0) {
        total = static_cast<double>(input.legal_actions.size());
        std::fill(legal_logits.begin(), legal_logits.end(), 1.0);
      }
      output.policy.reserve(input.legal_actions.size());
      for (int i = 0; i < input.legal_actions.size(); ++i) {
        output.policy.push_back(
            {input.legal_actions[i], legal_logits[i] / total});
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
            deadline = absl::Now() + absl::Microseconds(100);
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
  const int observation_size;
  int batch_size;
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
    int cache_shards) {
#if OPEN_SPIEL_BUILD_WITH_LIBTORCH
  impl_ = std::make_unique<Impl>(game, torchscript_path, device, batch_size,
                                 threads, cache_size, cache_shards);
#else
  (void)game;
  (void)torchscript_path;
  (void)device;
  (void)batch_size;
  (void)threads;
  (void)cache_size;
  (void)cache_shards;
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
                                     int cache_shards) {
  return std::make_shared<DuneImperiumTorchScriptEvaluator>(
      game, torchscript_path, device, batch_size, threads, cache_size,
      cache_shards);
}

}  // namespace dune_imperium
}  // namespace open_spiel
