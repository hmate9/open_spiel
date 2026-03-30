#include "open_spiel/games/dune_imperium/batched_guided_ismcts.h"

#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/container/flat_hash_map.h"
#include "open_spiel/abseil-cpp/absl/random/distributions.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_imperium {

namespace {

constexpr double kTieTolerance = 0.00001;
constexpr int kUnexpandedVisitCount = -1;

struct TraversalFrame {
  algorithms::ISMCTSNode* node;
  Action action;
  Player player;
};

class SearchContext {
 public:
  SearchContext(const State& root_state,
                DuneImperiumTorchScriptEvaluator* evaluator,
                int seed,
                double uct_c,
                int max_simulations,
                int max_world_samples,
                algorithms::ISMCTSFinalPolicyType final_policy_type,
                algorithms::ChildSelectionPolicy child_selection_policy)
      : root_state_(root_state),
        evaluator_(evaluator),
        rng_(seed),
        uct_c_(uct_c),
        max_simulations_(max_simulations),
        max_world_samples_(max_world_samples),
        final_policy_type_(final_policy_type),
        child_selection_policy_(child_selection_policy) {
    SPIEL_CHECK_TRUE(evaluator_ != nullptr);
    SPIEL_CHECK_FALSE(root_state_.IsTerminal());
    SPIEL_CHECK_FALSE(root_state_.IsChanceNode());
    root_player_ = root_state_.CurrentPlayer();
    nodes_.reserve(max_simulations_ + 1);
    node_pool_.reserve(max_simulations_ + 1);
    if (max_world_samples_ > 0) {
      root_samples_.reserve(max_world_samples_);
    }
    root_node_ = CreateNewNode(root_state_);
    SPIEL_CHECK_TRUE(root_node_ != nullptr);
    absl::Span<const Action> legal_actions = root_state_.LegalActionsView();
    if (legal_actions.size() == 1) {
      shortcut_action_ = legal_actions.front();
      shortcut_pending_ = true;
    }
  }

  bool Done() const {
    return shortcut_done_ || completed_simulations_ >= max_simulations_;
  }

  bool NeedsEvaluation() const {
    return shortcut_pending_ || pending_leaf_state_ != nullptr;
  }

  const State& PendingState() const {
    if (shortcut_pending_) {
      return root_state_;
    }
    SPIEL_CHECK_TRUE(pending_leaf_state_ != nullptr);
    return *pending_leaf_state_;
  }

  void AdvanceUntilEvaluationOrComplete() {
    if (Done() || NeedsEvaluation()) {
      return;
    }
    std::unique_ptr<State> state = SampleRootState(root_state_);
    pending_path_.clear();
    while (true) {
      if (state->IsTerminal()) {
        CompleteSimulation(state->Returns());
        return;
      }
      if (state->IsChanceNode()) {
        const Action chance_action =
            SampleAction(state->ChanceOutcomes(), RandomNumber()).first;
        state->ApplyAction(chance_action);
        continue;
      }

      absl::Span<const Action> legal_actions = state->LegalActionsView();
      algorithms::ISMCTSNode* node = LookupOrCreateNode(*state);
      SPIEL_CHECK_TRUE(node != nullptr);
      if (node->total_visits == kUnexpandedVisitCount) {
        node->total_visits = 0;
        node->child_info.reserve(legal_actions.size());
        pending_leaf_node_ = node;
        pending_leaf_state_ = std::move(state);
        return;
      }

      Action chosen_action = CheckExpand(node, legal_actions);
      if (chosen_action != kInvalidAction) {
        ExpandIfNecessary(*state, node, chosen_action);
      } else {
        chosen_action = SelectActionTreePolicy(*state, node, legal_actions);
      }

      auto child_it = node->child_info.find(chosen_action);
      SPIEL_CHECK_TRUE(child_it != node->child_info.end());
      const Player current_player = state->CurrentPlayer();
      node->total_visits++;
      child_it->second.visits++;
      pending_path_.push_back({node, chosen_action, current_player});
      state->ApplyAction(chosen_action);
    }
  }

  void CompletePendingEvaluation(
      const DuneImperiumTorchScriptOutputs& outputs) {
    if (shortcut_pending_) {
      shortcut_pending_ = false;
      shortcut_done_ = true;
      shortcut_result_.policy = {{shortcut_action_, 1.0}};
      shortcut_result_.action = shortcut_action_;
      shortcut_result_.root_value = outputs.values.at(root_player_);
      shortcut_result_.root_value_count = 1;
      return;
    }

    SPIEL_CHECK_TRUE(pending_leaf_node_ != nullptr);
    if (NeedsPriorMap()) {
      pending_leaf_node_->prior_map.clear();
      pending_leaf_node_->prior_map.reserve(outputs.policy.size());
      double total_probability = 0.0;
      for (const auto& [action, probability] : outputs.policy) {
        pending_leaf_node_->prior_map[action] = probability;
        total_probability += probability;
      }
      if (total_probability > 0.0) {
        for (auto& [action, probability] : pending_leaf_node_->prior_map) {
          probability /= total_probability;
        }
      }
    } else {
      pending_leaf_node_->prior_map.clear();
    }
    pending_leaf_node_ = nullptr;
    pending_leaf_state_.reset();
    CompleteSimulation(outputs.values);
  }

  BatchedGuidedStepResult Result() {
    if (shortcut_done_) {
      return shortcut_result_;
    }
    SPIEL_CHECK_GT(root_value_count_, 0);
    BatchedGuidedStepResult result;
    result.policy = GetFinalPolicy(root_state_, root_node_);
    result.action = SampleAction(result.policy, RandomNumber()).first;
    result.root_value =
        root_value_sum_ / static_cast<double>(root_value_count_);
    result.root_value_count = root_value_count_;
    return result;
  }

 private:
  double RandomNumber() { return absl::Uniform(rng_, 0.0, 1.0); }

  algorithms::ISMCTSStateKey GetStateKey(const State& state) const {
    return {state.CurrentPlayer(), state.InformationStateHash()};
  }

  std::unique_ptr<State> SampleRootState(const State& state) {
    if (max_world_samples_ == algorithms::kUnlimitedNumWorldSamples) {
      return state.ResampleFromInfostate(
          state.CurrentPlayer(), [this]() { return RandomNumber(); });
    }
    if (root_samples_.size() < max_world_samples_) {
      root_samples_.push_back(state.ResampleFromInfostate(
          state.CurrentPlayer(), [this]() { return RandomNumber(); }));
      return root_samples_.back()->Clone();
    }
    const int sample_index = absl::Uniform(rng_, 0u, root_samples_.size());
    return root_samples_[sample_index]->Clone();
  }

  algorithms::ISMCTSNode* CreateNewNode(const State& state) {
    const algorithms::ISMCTSStateKey infostate_key = GetStateKey(state);
    node_pool_.emplace_back();
    algorithms::ISMCTSNode* node = &node_pool_.back();
    nodes_.emplace(infostate_key, node);
    node->total_visits = kUnexpandedVisitCount;
    return node;
  }

  algorithms::ISMCTSNode* LookupOrCreateNode(const State& state) {
    const algorithms::ISMCTSStateKey infostate_key = GetStateKey(state);
    auto [it, inserted] = nodes_.try_emplace(infostate_key, nullptr);
    if (!inserted) {
      return it->second;
    }
    node_pool_.emplace_back();
    algorithms::ISMCTSNode* node = &node_pool_.back();
    node->total_visits = kUnexpandedVisitCount;
    it->second = node;
    return node;
  }

  void RepopulatePriorMap(const State& state, algorithms::ISMCTSNode* node) {
    node->prior_map.clear();
    for (const auto& [action, probability] : evaluator_->Prior(state)) {
      node->prior_map[action] = probability;
    }
    double total_probability = 0.0;
    for (const auto& [action, probability] : node->prior_map) {
      total_probability += probability;
    }
    if (total_probability <= 0.0) {
      return;
    }
    for (auto& [action, probability] : node->prior_map) {
      probability /= total_probability;
    }
  }

  bool NeedsPriorMap() const {
    return child_selection_policy_ == algorithms::ChildSelectionPolicy::PUCT;
  }

  void ExpandIfNecessary(const State& state,
                         algorithms::ISMCTSNode* node,
                         Action action) {
    auto [child_it, inserted] =
        node->child_info.try_emplace(action, algorithms::ChildInfo{0, 0.0, 0.0});
    if (!inserted) {
      return;
    }
    if (NeedsPriorMap() && node->prior_map.find(action) == node->prior_map.end()) {
      RepopulatePriorMap(state, node);
    }
    double prior = 0.0;
    auto prior_it = node->prior_map.find(action);
    if (prior_it != node->prior_map.end()) {
      prior = prior_it->second;
    }
    child_it->second.prior = prior;
  }

  Action CheckExpand(algorithms::ISMCTSNode* node,
                     absl::Span<const Action> legal_actions) {
    if (node->child_info.size() == legal_actions.size()) {
      return kInvalidAction;
    }
    Action selected_action = kInvalidAction;
    int num_candidates = 0;
    for (Action action : legal_actions) {
      if (node->child_info.find(action) == node->child_info.end()) {
        ++num_candidates;
        if (absl::Uniform(rng_, 0, num_candidates) == 0) {
          selected_action = action;
        }
      }
    }
    return selected_action;
  }

  Action SelectActionTreePolicy(const State& state,
                                algorithms::ISMCTSNode* node,
                                absl::Span<const Action> legal_actions) {
    (void)state;
    (void)legal_actions;
    return SelectAction(node);
  }

  Action SelectAction(algorithms::ISMCTSNode* node) {
    Action best_action = kInvalidAction;
    double best_value = -std::numeric_limits<double>::infinity();
    int num_best_actions = 0;
    const double log_total_visits =
        child_selection_policy_ == algorithms::ChildSelectionPolicy::UCT
            ? std::log(node->total_visits)
            : 0.0;
    const double sqrt_total_visits =
        child_selection_policy_ == algorithms::ChildSelectionPolicy::PUCT
            ? std::sqrt(static_cast<double>(node->total_visits))
            : 0.0;

    for (const auto& [action, child] : node->child_info) {
      SPIEL_CHECK_GT(child.visits, 0);
      double action_value = child.value();
      switch (child_selection_policy_) {
        case algorithms::ChildSelectionPolicy::UCT:
          action_value +=
              uct_c_ * std::sqrt(log_total_visits / child.visits);
          break;
        case algorithms::ChildSelectionPolicy::PUCT:
          action_value += uct_c_ * child.prior * sqrt_total_visits /
                          (1.0 + static_cast<double>(child.visits));
          break;
      }

      if (action_value > best_value + kTieTolerance) {
        best_value = action_value;
        best_action = action;
        num_best_actions = 1;
      } else if (action_value >= best_value - kTieTolerance) {
        ++num_best_actions;
        if (absl::Uniform(rng_, 0, num_best_actions) == 0) {
          best_action = action;
        }
      }
    }

    SPIEL_CHECK_NE(best_action, kInvalidAction);
    return best_action;
  }

  ActionsAndProbs GetFinalPolicy(const State& state,
                                 algorithms::ISMCTSNode* node) const {
    SPIEL_CHECK_TRUE(node != nullptr);
    ActionsAndProbs policy;
    switch (final_policy_type_) {
      case algorithms::ISMCTSFinalPolicyType::kNormalizedVisitCount: {
        SPIEL_CHECK_GT(node->total_visits, 0);
        policy.reserve(node->child_info.size());
        const double total_visits = static_cast<double>(node->total_visits);
        for (const auto& [action, child] : node->child_info) {
          policy.push_back({action, child.visits / total_visits});
        }
      } break;
      case algorithms::ISMCTSFinalPolicyType::kMaxVisitCount: {
        SPIEL_CHECK_GT(node->total_visits, 0);
        Action max_action = kInvalidAction;
        int max_visits = -std::numeric_limits<int>::infinity();
        for (const auto& [action, child] : node->child_info) {
          if (child.visits > max_visits) {
            max_visits = child.visits;
            max_action = action;
          }
        }
        SPIEL_CHECK_NE(max_action, kInvalidAction);
        for (const auto& [action, child] : node->child_info) {
          (void)child;
          policy.push_back({action, action == max_action ? 1.0 : 0.0});
        }
      } break;
      case algorithms::ISMCTSFinalPolicyType::kMaxValue: {
        SPIEL_CHECK_GT(node->total_visits, 0);
        Action max_action = kInvalidAction;
        double max_value = -std::numeric_limits<double>::infinity();
        for (const auto& [action, child] : node->child_info) {
          const double value = child.value();
          if (value > max_value) {
            max_value = value;
            max_action = action;
          }
        }
        SPIEL_CHECK_NE(max_action, kInvalidAction);
        for (const auto& [action, child] : node->child_info) {
          (void)child;
          policy.push_back({action, action == max_action ? 1.0 : 0.0});
        }
      } break;
    }

    if (policy.size() < state.LegalActionsView().size()) {
      for (Action action : state.LegalActionsView()) {
        if (node->child_info.find(action) == node->child_info.end()) {
          policy.push_back({action, 0.0});
        }
      }
    }
    return policy;
  }

  void CompleteSimulation(absl::Span<const double> returns) {
    for (auto path_it = pending_path_.rbegin(); path_it != pending_path_.rend();
         ++path_it) {
      auto child_it = path_it->node->child_info.find(path_it->action);
      SPIEL_CHECK_TRUE(child_it != path_it->node->child_info.end());
      child_it->second.return_sum += returns[path_it->player];
    }
    pending_path_.clear();
    root_value_sum_ += returns[root_player_];
    ++root_value_count_;
    ++completed_simulations_;
  }

  const State& root_state_;
  DuneImperiumTorchScriptEvaluator* evaluator_;
  std::mt19937 rng_;
  const double uct_c_;
  const int max_simulations_;
  const int max_world_samples_;
  const algorithms::ISMCTSFinalPolicyType final_policy_type_;
  const algorithms::ChildSelectionPolicy child_selection_policy_;

  Player root_player_ = kInvalidPlayer;
  double root_value_sum_ = 0.0;
  int root_value_count_ = 0;
  int completed_simulations_ = 0;
  Action shortcut_action_ = kInvalidAction;
  bool shortcut_pending_ = false;
  bool shortcut_done_ = false;
  BatchedGuidedStepResult shortcut_result_;

  algorithms::ISMCTSNode* root_node_ = nullptr;
  algorithms::ISMCTSNode* pending_leaf_node_ = nullptr;
  absl::flat_hash_map<algorithms::ISMCTSStateKey, algorithms::ISMCTSNode*,
                      algorithms::ISMCTSStateKeyHash>
      nodes_;
  std::vector<algorithms::ISMCTSNode> node_pool_;
  std::vector<std::unique_ptr<State>> root_samples_;
  std::vector<TraversalFrame> pending_path_;
  std::unique_ptr<State> pending_leaf_state_;
};

}  // namespace

std::vector<BatchedGuidedStepResult> BatchedGuidedStepWithPolicyValue(
    absl::Span<const State* const> root_states,
    DuneImperiumTorchScriptEvaluator* evaluator,
    absl::Span<const int> seeds,
    double uct_c,
    int max_simulations,
    int max_world_samples,
    algorithms::ISMCTSFinalPolicyType final_policy_type,
    algorithms::ChildSelectionPolicy child_selection_policy) {
  SPIEL_CHECK_TRUE(evaluator != nullptr);
  SPIEL_CHECK_EQ(root_states.size(), seeds.size());

  std::vector<SearchContext> contexts;
  contexts.reserve(root_states.size());
  for (int index = 0; index < root_states.size(); ++index) {
    SPIEL_CHECK_TRUE(root_states[index] != nullptr);
    contexts.emplace_back(*root_states[index], evaluator, seeds[index], uct_c,
                          max_simulations, max_world_samples, final_policy_type,
                          child_selection_policy);
  }

  while (true) {
    bool all_done = true;
    std::vector<const State*> pending_states;
    std::vector<int> pending_indices;
    pending_states.reserve(contexts.size());
    pending_indices.reserve(contexts.size());
    for (int index = 0; index < contexts.size(); ++index) {
      SearchContext& context = contexts[index];
      if (context.Done()) {
        continue;
      }
      all_done = false;
      context.AdvanceUntilEvaluationOrComplete();
      if (context.NeedsEvaluation()) {
        pending_states.push_back(&context.PendingState());
        pending_indices.push_back(index);
      }
    }
    if (all_done) {
      break;
    }
    if (pending_states.empty()) {
      continue;
    }
    const std::vector<DuneImperiumTorchScriptOutputs> pending_outputs =
        evaluator->EvaluatePriorBatch(pending_states);
    SPIEL_CHECK_EQ(pending_outputs.size(), pending_indices.size());
    for (int batch_index = 0; batch_index < pending_outputs.size();
         ++batch_index) {
      contexts[pending_indices[batch_index]].CompletePendingEvaluation(
          pending_outputs[batch_index]);
    }
  }

  std::vector<BatchedGuidedStepResult> results;
  results.reserve(contexts.size());
  for (SearchContext& context : contexts) {
    results.push_back(context.Result());
  }
  return results;
}

}  // namespace dune_imperium
}  // namespace open_spiel
