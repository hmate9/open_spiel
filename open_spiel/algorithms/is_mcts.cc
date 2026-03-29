// Copyright 2021 DeepMind Technologies Limited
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

#include "open_spiel/algorithms/is_mcts.h"

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "open_spiel/abseil-cpp/absl/random/discrete_distribution.h"
#include "open_spiel/abseil-cpp/absl/random/distributions.h"
#include "open_spiel/abseil-cpp/absl/time/time.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace algorithms {

constexpr double kTieTolerance = 0.00001;
constexpr int kUnexpandedVisitCount = -1;

ISMCTSBot::ISMCTSBot(int seed, std::shared_ptr<Evaluator> evaluator,
                     double uct_c, int max_simulations, int max_world_samples,
                     ISMCTSFinalPolicyType final_policy_type,
                     bool use_observation_string,
                     bool allow_inconsistent_action_sets,
                     ChildSelectionPolicy child_selection_policy)
    : rng_(seed),
      evaluator_(evaluator),
      uct_c_(uct_c),
      max_simulations_(max_simulations),
      max_world_samples_(max_world_samples),
      final_policy_type_(final_policy_type),
      use_observation_string_(use_observation_string),
      allow_inconsistent_action_sets_(allow_inconsistent_action_sets),
      child_selection_policy_(child_selection_policy) {}

double ISMCTSBot::RandomNumber() { return absl::Uniform(rng_, 0.0, 1.0); }

void ISMCTSBot::Reset() {
  nodes_.clear();
  node_pool_.clear();
  root_samples_.clear();
  root_node_ = nullptr;
  root_player_ = kInvalidPlayer;
  root_value_sum_ = 0.0;
  root_value_count_ = 0;
  nodes_.reserve(max_simulations_ + 1);
  node_pool_.reserve(max_simulations_ + 1);
  if (max_world_samples_ > 0) {
    root_samples_.reserve(max_world_samples_);
  }
}

ISMCTSStateKey ISMCTSBot::GetStateKey(const State& state) const {
  if (use_observation_string_) {
    return {state.CurrentPlayer(), state.ObservationHash()};
  } else {
    return {state.CurrentPlayer(), state.InformationStateHash()};
  }
}

ActionsAndProbs ISMCTSBot::RunSearch(const State& state) {
  Reset();
  SPIEL_CHECK_EQ(state.GetGame()->GetType().dynamics,
                 GameType::Dynamics::kSequential);
  SPIEL_CHECK_EQ(state.GetGame()->GetType().information,
                 GameType::Information::kImperfectInformation);
  root_player_ = state.CurrentPlayer();
  SPIEL_CHECK_GE(root_player_, 0);

  // Optimization in case of single legal action, and support for games which
  // do not support ResampleFromInfostate in certain specific (single action)
  // states.
  absl::Span<const Action> legal_actions = state.LegalActionsView();
  if (legal_actions.size() == 1) {
    const std::vector<double> root_values = evaluator_->Evaluate(state);
    SPIEL_CHECK_LT(static_cast<size_t>(root_player_), root_values.size());
    root_value_sum_ = root_values[root_player_];
    root_value_count_ = 1;
    return {{legal_actions[0], 1.0}};
  }

  root_node_ = CreateNewNode(state);
  SPIEL_CHECK_TRUE(root_node_ != nullptr);

  const ISMCTSStateKey root_infostate_key = GetStateKey(state);

  for (int sim = 0; sim < max_simulations_; ++sim) {
    std::unique_ptr<State> sampled_root_state = SampleRootState(state);
    SPIEL_CHECK_TRUE(sampled_root_state != nullptr);
#ifndef NDEBUG
    SPIEL_CHECK_TRUE(root_infostate_key == GetStateKey(*sampled_root_state));
#endif
    std::vector<double> returns = RunSimulation(sampled_root_state.get());
    SPIEL_CHECK_LT(static_cast<size_t>(root_player_), returns.size());
    root_value_sum_ += returns[root_player_];
    ++root_value_count_;
  }

  if (allow_inconsistent_action_sets_) {
    // Filter illegals for this state.
    absl::Span<const Action> legal_actions = state.LegalActionsView();
    ISMCTSNode temp_node = FilterIllegals(root_node_, legal_actions);
    SPIEL_CHECK_GT(temp_node.total_visits, 0);
    return GetFinalPolicy(state, &temp_node);
  } else {
    return GetFinalPolicy(state, root_node_);
  }
}

Action ISMCTSBot::Step(const State& state) {
  ActionsAndProbs policy = RunSearch(state);
  return SampleAction(policy, RandomNumber()).first;
}

ActionsAndProbs ISMCTSBot::GetPolicy(const State& state) {
  return RunSearch(state);
}

std::pair<ActionsAndProbs, Action> ISMCTSBot::StepWithPolicy(
    const State& state) {
  ActionsAndProbs policy = GetPolicy(state);
  Action sampled_action = SampleAction(policy, RandomNumber()).first;
  return {policy, sampled_action};
}

std::tuple<ActionsAndProbs, Action, double> ISMCTSBot::StepWithPolicyValue(
    const State& state) {
  ActionsAndProbs policy = GetPolicy(state);
  Action sampled_action = SampleAction(policy, RandomNumber()).first;
  return {policy, sampled_action, RootValue()};
}

double ISMCTSBot::RootValue() const {
  SPIEL_CHECK_GT(root_value_count_, 0);
  return root_value_sum_ / static_cast<double>(root_value_count_);
}

ActionsAndProbs ISMCTSBot::GetFinalPolicy(const State& state,
                                          ISMCTSNode* node) const {
  ActionsAndProbs policy;
  SPIEL_CHECK_FALSE(node == nullptr);

  switch (final_policy_type_) {
    case ISMCTSFinalPolicyType::kNormalizedVisitCount: {
      SPIEL_CHECK_GT(node->total_visits, 0);
      policy.reserve(node->child_info.size());
      double total_visits = static_cast<double>(node->total_visits);
      for (const auto& action_and_child : node->child_info) {
        policy.push_back({action_and_child.first,
                          action_and_child.second.visits / total_visits});
      }
    } break;

    case ISMCTSFinalPolicyType::kMaxVisitCount: {
      SPIEL_CHECK_GT(node->total_visits, 0);
      policy.reserve(node->child_info.size());
      Action max_action = kInvalidAction;
      int max_visits = -std::numeric_limits<int>::infinity();
      for (const auto& action_and_child : node->child_info) {
        if (action_and_child.second.visits > max_visits) {
          max_visits = action_and_child.second.visits;
          max_action = action_and_child.first;
        }
      }
      SPIEL_CHECK_NE(max_action, kInvalidAction);
      for (const auto& action_and_child : node->child_info) {
        policy.push_back({action_and_child.first,
                          action_and_child.first == max_action ? 1.0 : 0.0});
      }
    } break;

    case ISMCTSFinalPolicyType::kMaxValue: {
      SPIEL_CHECK_GT(node->total_visits, 0);
      policy.reserve(node->child_info.size());
      Action max_action = kInvalidAction;
      double max_value = -std::numeric_limits<double>::infinity();
      for (const auto& action_and_child : node->child_info) {
        double value = action_and_child.second.value();
        if (value > max_value) {
          max_value = value;
          max_action = action_and_child.first;
        }
      }
      SPIEL_CHECK_NE(max_action, kInvalidAction);
      for (const auto& action_and_child : node->child_info) {
        policy.push_back({action_and_child.first,
                          action_and_child.first == max_action ? 1.0 : 0.0});
      }
    }
  }

  // In case the search didn't cover all the legal moves, at zero probability
  // for all the remaining actions.
  int policy_size = policy.size();
  absl::Span<const Action> legal_actions = state.LegalActionsView();
  if (policy_size < legal_actions.size()) {
    for (Action action : legal_actions) {
      if (node->child_info.find(action) == node->child_info.end()) {
        // Legal action not found in the node's actions: assign probability 0.
        policy.push_back({action, 0.0});
      }
    }
  }
  return policy;
}

std::unique_ptr<State> ISMCTSBot::SampleRootState(const State& state) {
  if (max_world_samples_ == kUnlimitedNumWorldSamples) {
    return ResampleFromInfostate(state);
  } else if (root_samples_.size() < max_world_samples_) {
    root_samples_.push_back(ResampleFromInfostate(state));
    return root_samples_.back()->Clone();
  } else if (root_samples_.size() == max_world_samples_) {
    int idx = absl::Uniform(rng_, 0u, root_samples_.size());
    return root_samples_[idx]->Clone();
  } else {
    SpielFatalError("Case not handled (badly set max_world_samples..?)");
  }
}

std::unique_ptr<State> ISMCTSBot::ResampleFromInfostate(const State& state) {
  if (resampler_cb_) {
    return resampler_cb_(state, state.CurrentPlayer(),
                         [this]() { return RandomNumber(); });
  } else {
    // Try domain-specific implementation
    // (could be not implemented in some games).
    return state.ResampleFromInfostate(state.CurrentPlayer(),
                                       [this]() { return RandomNumber(); });
  }
}

ISMCTSNode* ISMCTSBot::CreateNewNode(const State& state) {
  ISMCTSStateKey infostate_key = GetStateKey(state);
  node_pool_.emplace_back();
  ISMCTSNode* node = &node_pool_.back();
  nodes_.emplace(infostate_key, node);
  node->total_visits = kUnexpandedVisitCount;
  return node;
}

ISMCTSNode* ISMCTSBot::LookupNode(const State& state) {
  auto iter = nodes_.find(GetStateKey(state));
  if (iter == nodes_.end()) {
    return nullptr;
  } else {
    return iter->second;
  }
}

ISMCTSNode* ISMCTSBot::LookupOrCreateNode(const State& state) {
  ISMCTSStateKey infostate_key = GetStateKey(state);
  auto [iter, inserted] = nodes_.try_emplace(infostate_key, nullptr);
  if (!inserted) {
    return iter->second;
  }
  node_pool_.emplace_back();
  ISMCTSNode* node = &node_pool_.back();
  node->total_visits = kUnexpandedVisitCount;
  iter->second = node;
  return node;
}

ISMCTSNode ISMCTSBot::FilterIllegals(
    ISMCTSNode* node, absl::Span<const Action> legal_actions) const {
  ISMCTSNode new_node = *node;
  for (const auto& action_and_child : node->child_info) {
    if (std::find(legal_actions.begin(), legal_actions.end(),
                  action_and_child.first) == legal_actions.end()) {
      // Illegal action: mark for deletion.
      new_node.total_visits -= action_and_child.second.visits;
      new_node.child_info.erase(action_and_child.first);
    }
  }

  return new_node;
}

void ISMCTSBot::RepopulatePriorMap(const State& state, ISMCTSNode* node) const {
  node->prior_map.clear();
  ActionsAndProbs prior = evaluator_->Prior(state);
  node->prior_map.reserve(prior.size());
  for (const auto& action_and_prob : prior) {
    node->prior_map[action_and_prob.first] = action_and_prob.second;
  }
  double sum_probs = 0.0;
  for (const auto& action_and_prob : node->prior_map) {
    sum_probs += action_and_prob.second;
  }
  if (sum_probs <= 0.0) {
    return;
  }
  for (auto& action_and_prob : node->prior_map) {
    action_and_prob.second /= sum_probs;
  }
}

void ISMCTSBot::ExpandIfNecessary(const State& state, ISMCTSNode* node,
                                  Action action) const {
  auto [child_it, inserted] =
      node->child_info.try_emplace(action, ChildInfo{0, 0.0, 0.0});
  if (inserted) {
    if (NeedsPriorMap() && allow_inconsistent_action_sets_ &&
        node->prior_map.find(action) == node->prior_map.end()) {
      RepopulatePriorMap(state, node);
    }
    double prior = 0.0;
    auto prior_it = node->prior_map.find(action);
    if (prior_it != node->prior_map.end()) {
      prior = prior_it->second;
    }
    child_it->second.prior = prior;
  }
}

bool ISMCTSBot::NeedsPriorMap() const {
  return allow_inconsistent_action_sets_ ||
         child_selection_policy_ == ChildSelectionPolicy::PUCT;
}

Action ISMCTSBot::SelectActionTreePolicy(
    const State& state, ISMCTSNode* node, absl::Span<const Action> legal_actions) {
  // Check to see if we are allowing inconsistent action sets.
  if (allow_inconsistent_action_sets_) {
    // If so, it could mean that the node has actions with child info that are
    // not legal in this state, so we have to remove them.
    ISMCTSNode temp_node = FilterIllegals(node, legal_actions);
    if (temp_node.total_visits == 0) {
      // If we've filtered everything, return a random action.
      Action action =
          legal_actions[absl::Uniform(rng_, 0u, legal_actions.size())];
      ExpandIfNecessary(state, node, action);
      return action;
    } else {
      return SelectAction(&temp_node);
    }
  } else {
    return SelectAction(node);
  }
}

Action ISMCTSBot::SelectAction(ISMCTSNode* node) {
  Action best_action = kInvalidAction;
  double best_value = -std::numeric_limits<double>::infinity();
  int num_best_actions = 0;
  const double log_total_visits =
      child_selection_policy_ == ChildSelectionPolicy::UCT
          ? std::log(node->total_visits)
          : 0.0;
  const double sqrt_total_visits =
      child_selection_policy_ == ChildSelectionPolicy::PUCT
          ? std::sqrt(static_cast<double>(node->total_visits))
          : 0.0;

  for (const auto& action_and_child : node->child_info) {
    // Every child should have at least one visit because the child is only
    // created when the action took it in a simulation, which then increases
    // its visit count immediately.
    SPIEL_CHECK_GT(action_and_child.second.visits, 0);

    Action action = action_and_child.first;
    const ChildInfo& child = action_and_child.second;
    double action_value = child.value();
    switch (child_selection_policy_) {
      case ChildSelectionPolicy::UCT:
        action_value +=
            uct_c_ * std::sqrt(log_total_visits / child.visits);
        break;
      case ChildSelectionPolicy::PUCT:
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

Action ISMCTSBot::CheckExpand(ISMCTSNode* node,
                              absl::Span<const Action> legal_actions) {
  // Fast check in the common/default case.
  if (!allow_inconsistent_action_sets_ &&
      node->child_info.size() == legal_actions.size()) {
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

std::vector<double> ISMCTSBot::RunSimulation(State* state) {
  if (state->IsTerminal()) {
    return state->Returns();
  } else if (state->IsChanceNode()) {
    Action chance_action =
        SampleAction(state->ChanceOutcomes(), RandomNumber()).first;
    state->ApplyAction(chance_action);
    return RunSimulation(state);
  }

  absl::Span<const Action> legal_actions = state->LegalActionsView();
  Player cur_player = state->CurrentPlayer();
  ISMCTSNode* node = LookupOrCreateNode(*state);
  SPIEL_CHECK_TRUE(node != nullptr);

  if (node->total_visits == kUnexpandedVisitCount) {
    // Newly created node, so we've just stepped out of the tree.
    node->total_visits = 0;  // Expand the node.
    node->child_info.reserve(legal_actions.size());
    if (NeedsPriorMap()) {
      RepopulatePriorMap(*state, node);
    } else {
      node->prior_map.clear();
    }
    return evaluator_->Evaluate(*state);
  } else {
    // Apply tree policy.
    Action chosen_action = CheckExpand(node, legal_actions);
    if (chosen_action != kInvalidAction) {
      // Expand.
      ExpandIfNecessary(*state, node, chosen_action);
    } else {
      // No expansion, so use the tree policy to select.
      chosen_action = SelectActionTreePolicy(*state, node, legal_actions);
    }

    SPIEL_CHECK_NE(chosen_action, kInvalidAction);

    // Need to updates the visits before the recursive call. In games with
    // imperfect recall, a node could be expanded with zero visit counts, and
    // you might encounter the same (node, action) pair in the same simulation
    // and the denominator for the UCT formula would be 0.
    auto child_it = node->child_info.find(chosen_action);
    SPIEL_CHECK_TRUE(child_it != node->child_info.end());
    node->total_visits++;
    child_it->second.visits++;

    state->ApplyAction(chosen_action);
    std::vector<double> returns = RunSimulation(state);
    child_it->second.return_sum += returns[cur_player];
    return returns;
  }
}

}  // namespace algorithms
}  // namespace open_spiel
