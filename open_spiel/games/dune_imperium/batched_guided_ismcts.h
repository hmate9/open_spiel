#ifndef OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BATCHED_GUIDED_ISMCTS_H_
#define OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BATCHED_GUIDED_ISMCTS_H_

#include <vector>

#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/algorithms/is_mcts.h"
#include "open_spiel/games/dune_imperium/torchscript_evaluator.h"
#include "open_spiel/spiel.h"

namespace open_spiel {
namespace dune_imperium {

struct BatchedGuidedStepResult {
  ActionsAndProbs policy;
  Action action;
  double root_value;
  int root_value_count;
};

std::vector<BatchedGuidedStepResult> BatchedGuidedStepWithPolicyValue(
    absl::Span<const State* const> root_states,
    DuneImperiumTorchScriptEvaluator* evaluator,
    absl::Span<const int> seeds,
    double uct_c,
    int max_simulations,
    int max_world_samples,
    algorithms::ISMCTSFinalPolicyType final_policy_type,
    algorithms::ChildSelectionPolicy child_selection_policy);

}  // namespace dune_imperium
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BATCHED_GUIDED_ISMCTS_H_
