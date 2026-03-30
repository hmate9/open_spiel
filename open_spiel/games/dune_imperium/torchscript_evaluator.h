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

#ifndef OPEN_SPIEL_GAMES_DUNE_IMPERIUM_TORCHSCRIPT_EVALUATOR_H_
#define OPEN_SPIEL_GAMES_DUNE_IMPERIUM_TORCHSCRIPT_EVALUATOR_H_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/spiel.h"
#include "open_spiel/utils/lru_cache.h"
#include "open_spiel/utils/stats.h"

namespace open_spiel {
namespace dune_imperium {

struct DuneImperiumTorchScriptOutputs {
  std::vector<double> values;
  ActionsAndProbs policy;
};

// Evaluates Dune: Imperium states with a TorchScript-exported policy/value MLP.
//
// The evaluator is Dune-specific because it batches one observation tensor per
// player and caches outputs using a native Dune state cache key.
class DuneImperiumTorchScriptEvaluator : public algorithms::Evaluator {
 public:
  DuneImperiumTorchScriptEvaluator(const Game& game,
                                   const std::string& torchscript_path,
                                   const std::string& device, int batch_size,
                                   int threads, int cache_size,
                                   int cache_shards = 1,
                                   int batch_wait_us = 0);
  ~DuneImperiumTorchScriptEvaluator() override;

  std::vector<double> Evaluate(const State& state) override;
  ActionsAndProbs Prior(const State& state) override;

  std::vector<DuneImperiumTorchScriptOutputs> EvaluatePriorBatch(
      absl::Span<const State* const> states);

  void ClearCache();
  LRUCacheInfo CacheInfo();
  void ResetBatchSizeStats();
  BasicStats BatchSizeStats();
  HistogramNumbered BatchSizeHistogram();
  std::vector<std::pair<std::string, BasicStats>> TimingStats();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

bool DuneImperiumTorchScriptEnabled();

std::shared_ptr<DuneImperiumTorchScriptEvaluator>
MakeDuneImperiumTorchScriptEvaluator(const Game& game,
                                     const std::string& torchscript_path,
                                     const std::string& device, int batch_size,
                                     int threads, int cache_size,
                                     int cache_shards = 1,
                                     int batch_wait_us = 0);

}  // namespace dune_imperium
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_DUNE_IMPERIUM_TORCHSCRIPT_EVALUATOR_H_
