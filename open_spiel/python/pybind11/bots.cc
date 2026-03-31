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

#include "open_spiel/python/pybind11/bots.h"

#include <stdint.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "open_spiel/algorithms/evaluate_bots.h"
#include "open_spiel/algorithms/is_mcts.h"
#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/bots/gin_rummy/simple_gin_rummy_bot.h"
#include "open_spiel/bots/uci/uci_bot.h"
#include "open_spiel/games/dune_imperium/batched_guided_ismcts.h"
#include "open_spiel/games/dune_imperium/dune_imperium.h"
#include "open_spiel/games/dune_imperium/torchscript_evaluator.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/python/pybind11/pybind11.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_bots.h"
#include "open_spiel/spiel_utils.h"
#include "pybind11/include/pybind11/cast.h"
#include "pybind11/include/pybind11/detail/common.h"
#include "pybind11/include/pybind11/numpy.h"
#include "pybind11/include/pybind11/pybind11.h"
#include "pybind11/include/pybind11/pytypes.h"

// Optional headers.
#if OPEN_SPIEL_BUILD_WITH_ROSHAMBO
#include "open_spiel/bots/roshambo/roshambo_bot.h"
#endif

namespace open_spiel {
namespace {

using ::open_spiel::algorithms::Evaluator;
using ::open_spiel::algorithms::SearchNode;

namespace py = ::pybind11;

template <typename T, size_t N>
py::array_t<T> MakeArray1(const std::array<T, N>& values) {
  py::array_t<T> result({static_cast<py::ssize_t>(N)});
  std::copy(values.begin(), values.end(), result.mutable_data());
  return result;
}

template <typename T, size_t Rows, size_t Cols>
py::array_t<T> MakeArray2(const std::array<T, Rows * Cols>& values) {
  py::array_t<T> result(
      {static_cast<py::ssize_t>(Rows), static_cast<py::ssize_t>(Cols)});
  std::copy(values.begin(), values.end(), result.mutable_data());
  return result;
}

}  // namespace

void init_pyspiel_bots(py::module& m) {
  py::classh<Bot, PyBot<Bot>> bot(m, "Bot");
  bot.def(py::init<>())
      .def("step", &Bot::Step)
      .def("step_verbose", &Bot::StepVerbose)
      .def("restart", &Bot::Restart)
      .def("restart_at", &Bot::RestartAt)
      .def("provides_force_action", &Bot::ProvidesForceAction)
      .def("force_action", &Bot::ForceAction)
      .def("inform_action", &Bot::InformAction)
      .def("inform_actions", &Bot::InformActions)
      .def("provides_policy", &Bot::ProvidesPolicy)
      .def("get_policy", &Bot::GetPolicy)
      .def("step_with_policy", &Bot::StepWithPolicy)
      .def("is_clonable", &Bot::IsClonable)
      .def("clone", &Bot::Clone);

  m.def(
      "load_bot",
      py::overload_cast<const std::string&, const std::shared_ptr<const Game>&,
                        Player>(&open_spiel::LoadBot),
      py::arg("bot_name"), py::arg("game"), py::arg("player"),
      "Returns a new bot object for the specified bot name using default "
      "parameters");
  m.def(
      "load_bot",
      py::overload_cast<const std::string&, const std::shared_ptr<const Game>&,
                        Player, const GameParameters&>(&open_spiel::LoadBot),
      py::arg("bot_name"), py::arg("game"), py::arg("player"),
      py::arg("params"),
      "Returns a new bot object for the specified bot name using given "
      "parameters");
  m.def("is_bot_registered", &IsBotRegistered,
        "Checks if a bot under the given name is registered.");
  m.def("registered_bots", &RegisteredBots,
        "Returns a list of registered bot names.");
  m.def(
      "bots_that_can_play_game",
      [](std::shared_ptr<const Game> game, int player) {
        return BotsThatCanPlayGame(*game, player);
      },
      py::arg("game"), py::arg("player"),
      "Returns a list of bot names that can play specified game for the "
      "given player.");
  m.def(
      "bots_that_can_play_game",
      [](std::shared_ptr<const Game> game) {
        return BotsThatCanPlayGame(*game);
      },
      py::arg("game"),
      "Returns a list of bot names that can play specified game for any "
      "player.");

  py::class_<algorithms::Evaluator, std::shared_ptr<algorithms::Evaluator>>
      mcts_evaluator(m, "Evaluator");
  mcts_evaluator.def("evaluate", &algorithms::Evaluator::Evaluate)
      .def("prior", &algorithms::Evaluator::Prior);
  py::class_<open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator,
             algorithms::Evaluator,
             std::shared_ptr<
                 open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator>>(
      m, "DuneImperiumTorchScriptEvaluator")
      .def(py::init([](std::shared_ptr<const Game> game,
                       const std::string& torchscript_path,
                       const std::string& device, int batch_size, int threads,
                       int cache_size, int cache_shards, int batch_wait_us) {
             return std::make_shared<
                 open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator>(
                 *game, torchscript_path, device, batch_size, threads,
                 cache_size, cache_shards, batch_wait_us);
           }),
           py::arg("game"), py::arg("torchscript_path"),
           py::arg("device") = "cpu", py::arg("batch_size") = 1,
           py::arg("threads") = 0, py::arg("cache_size") = 4096,
           py::arg("cache_shards") = 1, py::arg("batch_wait_us") = 0)
      .def("clear_cache",
           &open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator::
               ClearCache)
      .def("cache_info",
           [](open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator&
                  evaluator) {
             LRUCacheInfo info = evaluator.CacheInfo();
             py::dict out;
             out["hits"] = info.hits;
             out["misses"] = info.misses;
             out["size"] = info.size;
             out["max_size"] = info.max_size;
             out["hit_rate"] = info.HitRate();
             return out;
           })
      .def("reset_batch_size_stats",
           &open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator::
               ResetBatchSizeStats)
      .def("batch_size_stats",
           [](open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator&
                  evaluator) {
             BasicStats stats = evaluator.BatchSizeStats();
             py::dict out;
             out["num"] = stats.Num();
             out["min"] = stats.Min();
             out["max"] = stats.Max();
             out["avg"] = stats.Avg();
             out["std_dev"] = stats.StdDev();
             return out;
           })
      .def("timing_stats",
           [](open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator&
                  evaluator) {
             py::dict out;
             for (const auto& [name, stats] : evaluator.TimingStats()) {
               py::dict item;
               item["num"] = stats.Num();
               item["min"] = stats.Min();
               item["max"] = stats.Max();
               item["avg"] = stats.Avg();
               item["std_dev"] = stats.StdDev();
               out[py::str(name)] = item;
             }
             return out;
           })
      .def(
          "infer_batch",
          [](open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator&
                 evaluator,
             py::iterable states) {
            std::vector<const State*> roots;
            roots.reserve(py::len(states));
            for (py::handle item : states) {
              roots.push_back(&item.cast<const State&>());
            }
            std::vector<open_spiel::dune_imperium::DuneImperiumTorchScriptOutputs>
                outputs;
            {
              py::gil_scoped_release release;
              outputs = evaluator.EvaluatePriorBatch(roots);
            }
            py::list result;
            for (const auto& output : outputs) {
              result.append(py::make_tuple(output.policy, output.values));
            }
            return result;
          });
  py::class_<algorithms::RandomRolloutEvaluator, algorithms::Evaluator,
             std::shared_ptr<algorithms::RandomRolloutEvaluator>>(
      m, "RandomRolloutEvaluator")
      .def(py::init<int, int>(), py::arg("n_rollouts"), py::arg("seed"));
  m.def("make_dune_imperium_heuristic_evaluator",
        &open_spiel::dune_imperium::MakeDuneImperiumHeuristicEvaluator,
        "Creates the fast C++ heuristic evaluator for Dune: Imperium.");
  m.def("get_dune_imperium_perf_stats",
        []() {
          const auto counter_to_dict =
              [](const open_spiel::dune_imperium::DunePerfCounterSnapshot&
                     counter) {
                py::dict out;
                out["calls"] = counter.calls;
                out["total_seconds"] = counter.total_seconds;
                out["average_microseconds"] = counter.average_microseconds;
                return out;
              };
          const open_spiel::dune_imperium::DunePerfStatsSnapshot snapshot =
              open_spiel::dune_imperium::GetDuneImperiumPerfStats();
          py::dict out;
          out["clone"] = counter_to_dict(snapshot.clone);
          out["resample_from_infostate"] =
              counter_to_dict(snapshot.resample_from_infostate);
          out["legal_actions"] = counter_to_dict(snapshot.legal_actions);
          out["apply_action"] = counter_to_dict(snapshot.apply_action);
          out["information_state_hash"] =
              counter_to_dict(snapshot.information_state_hash);
          out["observation_hash"] =
              counter_to_dict(snapshot.observation_hash);
          out["observation_tensor"] =
              counter_to_dict(snapshot.observation_tensor);
          return out;
        },
        "Returns cumulative Dune: Imperium engine perf counters.");
  m.def("reset_dune_imperium_perf_stats",
        &open_spiel::dune_imperium::ResetDuneImperiumPerfStats,
        "Resets cumulative Dune: Imperium engine perf counters.");
  m.def("dune_imperium_perf_enabled",
        &open_spiel::dune_imperium::DuneImperiumPerfEnabled,
        "Returns whether native Dune perf counters are enabled.");
  m.def("set_dune_imperium_perf_enabled",
        &open_spiel::dune_imperium::SetDuneImperiumPerfEnabled,
        py::arg("enabled"),
        "Enables or disables native Dune perf counters.");
  m.def("dune_imperium_torchscript_enabled",
        &open_spiel::dune_imperium::DuneImperiumTorchScriptEnabled,
        "Returns whether pyspiel was built with Dune TorchScript support.");
  m.def(
      "dune_imperium_structured_feature_spec",
      []() {
        py::dict out;
        out["card_count"] = open_spiel::dune_imperium::DuneImperiumCardCount();
        out["global_scalar_count"] =
            open_spiel::dune_imperium::kStructuredGlobalScalarCount;
        out["global_category_count"] =
            open_spiel::dune_imperium::kStructuredGlobalCategoryCount;
        out["player_scalar_count"] =
            open_spiel::dune_imperium::kStructuredPlayerScalarCount;
        out["player_category_count"] =
            open_spiel::dune_imperium::kStructuredPlayerCategoryCount;
        out["hand_cards"] = open_spiel::dune_imperium::kStructuredHandCards;
        out["intrigue_cards"] =
            open_spiel::dune_imperium::kStructuredIntrigueCards;
        out["discard_cards"] =
            open_spiel::dune_imperium::kStructuredDiscardCards;
        out["played_cards"] = open_spiel::dune_imperium::kStructuredPlayedCards;
        out["revealed_cards"] =
            open_spiel::dune_imperium::kStructuredRevealedCards;
        out["self_card_count"] =
            open_spiel::dune_imperium::kStructuredSelfCardCount;
        out["public_card_count"] =
            open_spiel::dune_imperium::kStructuredPublicCardCount;
        out["private_info_count"] =
            open_spiel::dune_imperium::kStructuredPrivateInfoCount;
        out["max_players"] = open_spiel::dune_imperium::kMaxPlayers;
        out["num_board_spaces"] = open_spiel::dune_imperium::kNumBoardSpaces;
        out["imperium_row_size"] =
            open_spiel::dune_imperium::kImperiumRowSize;
        out["self_zone_lengths"] = py::make_tuple(
            open_spiel::dune_imperium::kStructuredHandCards,
            open_spiel::dune_imperium::kStructuredIntrigueCards,
            open_spiel::dune_imperium::kStructuredDiscardCards,
            open_spiel::dune_imperium::kStructuredPlayedCards,
            open_spiel::dune_imperium::kStructuredRevealedCards);
        return out;
      },
      "Returns the structured Dune feature schema used by training and search.");
  m.def(
      "dune_imperium_structured_features",
      [](const State& state, int player) {
        const open_spiel::dune_imperium::DuneStructuredFeatures features =
            open_spiel::dune_imperium::GetDuneImperiumStructuredFeatures(
                state, player);
        py::dict out;
        out["global_scalars"] = MakeArray1(features.global_scalars);
        out["global_categories"] = MakeArray1(features.global_categories);
        out["player_scalars"] = MakeArray2<
            float,
            open_spiel::dune_imperium::kMaxPlayers,
            open_spiel::dune_imperium::kStructuredPlayerScalarCount>(
            features.player_scalars);
        out["player_categories"] = MakeArray2<
            int32_t,
            open_spiel::dune_imperium::kMaxPlayers,
            open_spiel::dune_imperium::kStructuredPlayerCategoryCount>(
            features.player_categories);
        out["board_counts"] = MakeArray2<
            float,
            open_spiel::dune_imperium::kNumBoardSpaces,
            open_spiel::dune_imperium::kMaxPlayers>(features.board_counts);
        out["row_cards"] = MakeArray1(features.row_cards);
        out["self_cards"] = MakeArray1(features.self_cards);
        out["self_card_mask"] = MakeArray1(features.self_card_mask);
        out["public_cards"] = MakeArray1(features.public_cards);
        out["public_card_mask"] = MakeArray1(features.public_card_mask);
        out["private_info"] = MakeArray1(features.private_info);
        return out;
      },
      py::arg("state"), py::arg("player"),
      "Returns the structured Dune feature tensors for one player view.");
  m.def(
      "dune_imperium_guided_evaluator_cache_key",
      [](const State& state) {
        const auto* dune_state =
            dynamic_cast<const open_spiel::dune_imperium::DuneImperiumState*>(
                &state);
        SPIEL_CHECK_TRUE(dune_state != nullptr);
        const std::array<uint64_t, 2> key =
            dune_state->GuidedEvaluatorCacheKey();
        py::tuple out(2);
        out[0] = py::int_(key[0]);
        out[1] = py::int_(key[1]);
        return out;
      },
      py::arg("state"),
      "Returns the native Dune guided-evaluator cache key for a state.");
  m.def("make_dune_imperium_torchscript_evaluator",
        [](std::shared_ptr<const Game> game, const std::string& torchscript_path,
           const std::string& device, int batch_size, int threads,
           int cache_size, int cache_shards, int batch_wait_us) {
          return open_spiel::dune_imperium::MakeDuneImperiumTorchScriptEvaluator(
              *game, torchscript_path, device, batch_size, threads,
              cache_size, cache_shards, batch_wait_us);
        },
        py::arg("game"), py::arg("torchscript_path"),
        py::arg("device") = "cpu", py::arg("batch_size") = 1,
        py::arg("threads") = 0, py::arg("cache_size") = 4096,
        py::arg("cache_shards") = 1, py::arg("batch_wait_us") = 0,
        "Creates a shared TorchScript-guided evaluator for Dune: Imperium.");

  py::enum_<algorithms::ChildSelectionPolicy>(m, "ChildSelectionPolicy")
      .value("UCT", algorithms::ChildSelectionPolicy::UCT)
      .value("PUCT", algorithms::ChildSelectionPolicy::PUCT);

  py::class_<SearchNode> search_node(m, "SearchNode");
  search_node.def_readonly("action", &SearchNode::action)
      .def_readonly("prior", &SearchNode::prior)
      .def_readonly("player", &SearchNode::player)
      .def_readonly("explore_count", &SearchNode::explore_count)
      .def_readonly("total_reward", &SearchNode::total_reward)
      .def_readonly("outcome", &SearchNode::outcome)
      .def_readonly("children", &SearchNode::children)
      .def("best_child", &SearchNode::BestChild)
      .def("to_string", &SearchNode::ToString)
      .def("children_str", &SearchNode::ChildrenStr);

  py::classh<algorithms::MCTSBot, Bot>(m, "MCTSBot")
      .def(
          py::init([](std::shared_ptr<const Game> game,
                      std::shared_ptr<Evaluator> evaluator, double uct_c,
                      int max_simulations, int64_t max_memory_mb, bool solve,
                      int seed, bool verbose,
                      algorithms::ChildSelectionPolicy child_selection_policy) {
            return new algorithms::MCTSBot(
                *game, evaluator, uct_c, max_simulations, max_memory_mb, solve,
                seed, verbose, child_selection_policy);
          }),
          py::arg("game"), py::arg("evaluator"), py::arg("uct_c"),
          py::arg("max_simulations"), py::arg("max_memory_mb"),
          py::arg("solve"), py::arg("seed"), py::arg("verbose"),
          py::arg("child_selection_policy") =
              algorithms::ChildSelectionPolicy::UCT)
      .def("step", &algorithms::MCTSBot::Step)
      .def("mcts_search", &algorithms::MCTSBot::MCTSearch);

  py::enum_<algorithms::ISMCTSFinalPolicyType>(m, "ISMCTSFinalPolicyType")
      .value("NORMALIZED_VISIT_COUNT",
             algorithms::ISMCTSFinalPolicyType::kNormalizedVisitCount)
      .value("MAX_VISIT_COUNT",
             algorithms::ISMCTSFinalPolicyType::kMaxVisitCount)
      .value("MAX_VALUE", algorithms::ISMCTSFinalPolicyType::kMaxValue);

  py::classh<algorithms::ISMCTSBot, Bot>(m, "ISMCTSBot")
      .def(py::init<int, std::shared_ptr<Evaluator>, double, int, int,
                    algorithms::ISMCTSFinalPolicyType, bool, bool,
                    algorithms::ChildSelectionPolicy>(),
           py::arg("seed"), py::arg("evaluator"), py::arg("uct_c"),
           py::arg("max_simulations"),
           py::arg("max_world_samples") = algorithms::kUnlimitedNumWorldSamples,
           py::arg("final_policy_type") =
               algorithms::ISMCTSFinalPolicyType::kNormalizedVisitCount,
           py::arg("use_observation_string") = false,
           py::arg("allow_inconsistent_action_sets") = false,
           py::arg("child_selection_policy") =
               algorithms::ChildSelectionPolicy::UCT)
      .def("step", &algorithms::ISMCTSBot::Step,
           py::call_guard<py::gil_scoped_release>())
      .def("provides_policy", &algorithms::MCTSBot::ProvidesPolicy)
      .def("get_policy", &algorithms::ISMCTSBot::GetPolicy,
           py::call_guard<py::gil_scoped_release>())
      .def("step_with_policy", &algorithms::ISMCTSBot::StepWithPolicy,
           py::call_guard<py::gil_scoped_release>())
      .def("step_with_policy_value", &algorithms::ISMCTSBot::StepWithPolicyValue,
           py::call_guard<py::gil_scoped_release>())
      .def("root_value", &algorithms::ISMCTSBot::RootValue)
      .def("root_value_count", &algorithms::ISMCTSBot::RootValueCount)
      .def("inform_action", &algorithms::ISMCTSBot::InformAction,
           py::call_guard<py::gil_scoped_release>())
      .def("inform_actions", &algorithms::ISMCTSBot::InformActions,
           py::call_guard<py::gil_scoped_release>())
      .def("restart", &algorithms::ISMCTSBot::Restart,
           py::call_guard<py::gil_scoped_release>())
      .def("restart_at", &algorithms::ISMCTSBot::RestartAt,
           py::call_guard<py::gil_scoped_release>());
  m.def("make_dune_imperium_guided_ismcts_bot",
        [](int seed, std::shared_ptr<Evaluator> evaluator, double uct_c,
           int max_simulations, int max_world_samples,
           algorithms::ISMCTSFinalPolicyType final_policy_type,
           algorithms::ChildSelectionPolicy child_selection_policy) {
          return std::make_unique<algorithms::ISMCTSBot>(
              seed, std::move(evaluator), uct_c, max_simulations,
              max_world_samples, final_policy_type, false, false,
              child_selection_policy);
        },
        py::arg("seed"), py::arg("evaluator"), py::arg("uct_c"),
        py::arg("max_simulations"),
        py::arg("max_world_samples") = algorithms::kUnlimitedNumWorldSamples,
        py::arg("final_policy_type") =
            algorithms::ISMCTSFinalPolicyType::kNormalizedVisitCount,
        py::arg("child_selection_policy") =
            algorithms::ChildSelectionPolicy::PUCT,
        "Creates a native guided ISMCTS bot for Dune: Imperium.");
  m.def(
      "dune_imperium_batched_guided_step_with_policy_value",
      [](py::iterable states,
         std::shared_ptr<
             open_spiel::dune_imperium::DuneImperiumTorchScriptEvaluator>
             evaluator,
         const std::vector<int>& seeds, double uct_c, int max_simulations,
         int max_world_samples,
         algorithms::ISMCTSFinalPolicyType final_policy_type,
         algorithms::ChildSelectionPolicy child_selection_policy) {
        std::vector<const State*> root_states;
        root_states.reserve(py::len(states));
        for (py::handle item : states) {
          root_states.push_back(&item.cast<const State&>());
        }
        std::vector<open_spiel::dune_imperium::BatchedGuidedStepResult> results;
        {
          py::gil_scoped_release release;
          results = open_spiel::dune_imperium::BatchedGuidedStepWithPolicyValue(
              root_states, evaluator.get(), seeds, uct_c, max_simulations,
              max_world_samples, final_policy_type, child_selection_policy);
        }
        py::list output;
        for (const auto& result : results) {
          output.append(py::make_tuple(result.policy, result.action,
                                       result.root_value,
                                       result.root_value_count));
        }
        return output;
      },
      py::arg("states"), py::arg("evaluator"), py::arg("seeds"),
      py::arg("uct_c"), py::arg("max_simulations"),
      py::arg("max_world_samples") = algorithms::kUnlimitedNumWorldSamples,
      py::arg("final_policy_type") =
          algorithms::ISMCTSFinalPolicyType::kNormalizedVisitCount,
      py::arg("child_selection_policy") =
          algorithms::ChildSelectionPolicy::PUCT,
      "Runs several guided ISMCTS root searches in one native batched pass.");

  m.def("evaluate_bots",
        py::overload_cast<State*, const std::vector<Bot*>&, int>(
            open_spiel::EvaluateBots),
        py::arg("state"), py::arg("bots"), py::arg("seed"),
        "Plays a single game with the given bots and returns the final "
        "utilities.");

  m.def("make_uniform_random_bot", open_spiel::MakeUniformRandomBot,
        "A uniform random bot, for test purposes.");

  m.def("make_stateful_random_bot", open_spiel::MakeStatefulRandomBot,
        "A stateful random bot, for test purposes.");
  m.def(
      "make_policy_bot",
      [](std::shared_ptr<const Game> game, Player player_id, int seed,
         std::shared_ptr<Policy> policy) {
        return MakePolicyBot(*game, player_id, seed, policy);
      },
      "A bot that samples from a policy.");

  py::enum_<open_spiel::uci::SearchLimitType>(m, "SearchLimitType")
      .value("MOVETIME", open_spiel::uci::SearchLimitType::kMoveTime)
      .value("NODES", open_spiel::uci::SearchLimitType::kNodes)
      .value("DEPTH", open_spiel::uci::SearchLimitType::kDepth)
      .export_values();

#ifndef _WIN32
  m.def("make_uci_bot", open_spiel::uci::MakeUCIBot, py::arg("bot_binary_path"),
        py::arg("search_limit_value"), py::arg("ponder"), py::arg("options"),
        py::arg("search_limit_type") =
            open_spiel::uci::SearchLimitType::kMoveTime,
        py::arg("use_game_history_for_position") = false,
        "Bot that can play chess using UCI chess engine.");
#endif

#if OPEN_SPIEL_BUILD_WITH_ROSHAMBO
  m.attr("ROSHAMBO_NUM_THROWS") = py::int_(open_spiel::roshambo::kNumThrows);
  m.attr("ROSHAMBO_NUM_BOTS") = py::int_(open_spiel::roshambo::kNumBots);
  // no arguments; returns vector of strings
  m.def("roshambo_bot_names", open_spiel::roshambo::RoshamboBotNames);
  // args: player_int (int), bot name (string), num throws (int), returns bot
  m.def("make_roshambo_bot", open_spiel::roshambo::MakeRoshamboBot,
        py::arg("player_id"), py::arg("bot_name"),
        py::arg("num_throws") = open_spiel::roshambo::kNumThrows);
#endif

  m.def(
      "make_simple_gin_rummy_bot",
      [](const GameParameters& params,
         int player_id) -> std::unique_ptr<open_spiel::Bot> {
        return std::make_unique<gin_rummy::SimpleGinRummyBot>(params,
                                                              player_id);
      },
      py::arg("params"), py::arg("player_id"));
}
}  // namespace open_spiel
