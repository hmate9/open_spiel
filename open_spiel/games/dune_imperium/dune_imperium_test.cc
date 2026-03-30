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

#include "open_spiel/games/dune_imperium/dune_imperium.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/games/dune_imperium/base_game_cards.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/tests/basic_tests.h"

namespace open_spiel {
namespace dune_imperium {
namespace {

namespace testing = open_spiel::testing;

int FindCardIndex(const char* name, CardType type) {
  const BaseGameManifest& manifest = GetBaseGameManifest();
  for (int i = 0; i < manifest.cards.size(); ++i) {
    if (manifest.cards[i].type == type && std::string(manifest.cards[i].name) == name) {
      return i;
    }
  }
  SpielFatalError(absl::StrCat("Missing test card: ", name));
}

Action FindActionContaining(const State& state, const std::string& needle) {
  for (Action action : state.LegalActions()) {
    if (absl::StrContains(state.ActionToString(state.CurrentPlayer(), action), needle)) {
      return action;
    }
  }
  SpielFatalError(absl::StrCat("Missing action containing: ", needle));
}

void SyncStateForTest(DuneImperiumState* state) {
  state->RebuildDerivedStateCaches();
}

void SetupAndSerializationSmokeTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  auto* dune_game = open_spiel::down_cast<const DuneImperiumGame*>(game.get());
  SPIEL_CHECK_EQ(dune_game->players(), 3);
  SPIEL_CHECK_TRUE(dune_game->return_mode() == ReturnMode::kFinalVp);

  std::unique_ptr<State> state = game->NewInitialState();
  SPIEL_CHECK_EQ(state->CurrentPlayer(), kChancePlayerId);
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  SPIEL_CHECK_EQ(dune_state->round_, 1);
  SPIEL_CHECK_EQ(dune_state->players_.size(), 3);
  SPIEL_CHECK_EQ(dune_state->conflict_deck_.size(), 9);
  for (const DunePlayerState& player : dune_state->players_) {
    SPIEL_CHECK_EQ(player.hand.size(), 5);
    SPIEL_CHECK_EQ(player.deck.size(), 5);
  }

  std::string serialized = dune_state->Serialize();
  std::unique_ptr<State> restored = game->DeserializeState(serialized);
  SPIEL_CHECK_EQ(dune_state->ToString(), restored->ToString());
}

void WinFastVpReturnsRewardWinnerSpeedAndVpTest() {
  std::shared_ptr<const Game> game = LoadGame(
      "dune_imperium",
      {{"return_mode", GameParameter(std::string("win_fast_vp"))}});
  auto* dune_game = open_spiel::down_cast<const DuneImperiumGame*>(game.get());
  SPIEL_CHECK_TRUE(dune_game->return_mode() == ReturnMode::kWinFastVp);
  SPIEL_CHECK_FLOAT_EQ(dune_game->MaxUtility(), 111.0);

  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  dune_state->phase_ = Phase::kTerminal;
  dune_state->round_ = 8;
  dune_state->players_[0].score = 11;
  dune_state->players_[1].score = 10;
  dune_state->players_[2].score = 8;

  const std::vector<double> returns = state->Returns();
  SPIEL_CHECK_FLOAT_EQ(returns[0], 103.1);
  SPIEL_CHECK_FLOAT_EQ(returns[1], 1.0);
  SPIEL_CHECK_FLOAT_EQ(returns[2], 0.8);
}

void WinFastVpReturnsRespectOfficialTiebreakersTest() {
  std::shared_ptr<const Game> game = LoadGame(
      "dune_imperium",
      {{"return_mode", GameParameter(std::string("win_fast_vp"))}});
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  dune_state->phase_ = Phase::kTerminal;
  dune_state->round_ = 9;
  dune_state->players_[0].score = 10;
  dune_state->players_[1].score = 10;
  dune_state->players_[2].score = 7;
  dune_state->players_[0].spice = 5;
  dune_state->players_[1].spice = 4;

  const std::vector<double> returns = state->Returns();
  SPIEL_CHECK_FLOAT_EQ(returns[0], 102.0);
  SPIEL_CHECK_FLOAT_EQ(returns[1], 1.0);
  SPIEL_CHECK_FLOAT_EQ(returns[2], 0.7);
}

void HeuristicEvaluatorSmokeTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  std::shared_ptr<algorithms::Evaluator> evaluator =
      MakeDuneImperiumHeuristicEvaluator();
  const std::vector<double> values = evaluator->Evaluate(*state);
  SPIEL_CHECK_EQ(values.size(), game->NumPlayers());
  for (double value : values) {
    SPIEL_CHECK_TRUE(std::isfinite(value));
  }
  const ActionsAndProbs prior = evaluator->Prior(*state);
  SPIEL_CHECK_FALSE(prior.empty());
  double probability_sum = 0.0;
  for (const auto& [action, probability] : prior) {
    SPIEL_CHECK_GE(action, 0);
    SPIEL_CHECK_TRUE(std::isfinite(probability));
    probability_sum += probability;
  }
  SPIEL_CHECK_LT(std::abs(probability_sum - 1.0), 1e-9);
}

void DispatchEnvoyEnablesFactionSpacesTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int dispatch = FindCardIndex("Dispatch an Envoy", CardType::kIntrigue);
  const int signet_ring = FindCardIndex("Signet Ring", CardType::kOther);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].intrigue = {dispatch};
  dune_state->players_[0].hand = {signet_ring};
  dune_state->players_[0].deck.clear();
  dune_state->players_[0].discard.clear();
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  for (auto& counts : dune_state->space_agent_counts_) counts.fill(0);
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "PlayPlotIntrigue"));
  SPIEL_CHECK_TRUE(dune_state->players_[0].dispatch_envoy_active);
  const std::vector<Action> actions = state->LegalActions();
  SPIEL_CHECK_TRUE(std::any_of(actions.begin(), actions.end(), [&](Action action) {
    return absl::StrContains(state->ActionToString(state->CurrentPlayer(), action),
                             "space=Wealth");
  }));
}

void UrgentMissionRecallsAnAgentTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int urgent = FindCardIndex("Urgent Mission", CardType::kIntrigue);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].intrigue = {urgent};
  dune_state->players_[0].agents_used = 1;
  for (auto& counts : dune_state->space_agent_counts_) counts.fill(0);
  dune_state->space_agent_counts_[13][0] = 1;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "PlayPlotIntrigue"));
  state->ApplyAction(FindActionContaining(*state, "ChooseSpace[Arrakeen]"));
  SPIEL_CHECK_EQ(dune_state->players_[0].agents_used, 0);
  SPIEL_CHECK_EQ(dune_state->space_agent_counts_[13][0], 0);
}

void BypassProtocolAcquiresToDeckTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int bypass = FindCardIndex("Bypass Protocol", CardType::kIntrigue);
  const int chani = FindCardIndex("Chani", CardType::kImperium);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].intrigue = {bypass};
  dune_state->players_[0].spice = 2;
  dune_state->players_[0].deck.clear();
  dune_state->players_[0].discard.clear();
  dune_state->imperium_row_.fill(-1);
  dune_state->imperium_row_[0] = chani;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "PlayPlotIntrigue"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kBypassProtocol);
  state->ApplyAction(FindActionContaining(*state, "topdeck"));
  SPIEL_CHECK_EQ(dune_state->players_[0].deck.size(), 1);
  SPIEL_CHECK_EQ(dune_state->players_[0].deck.back(), chani);
  SPIEL_CHECK_EQ(dune_state->players_[0].spice, 0);
}

void ShiftingAllegiancesCanPickDifferentSourceAndTargetTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int shifting = FindCardIndex("Shifting Allegiances", CardType::kImperium);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {shifting};
  dune_state->players_[0].spice = 2;
  dune_state->players_[0].influence.fill(0);
  dune_state->players_[0].influence[static_cast<int>(Faction::kEmperor)] = 1;
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "space=Secure Contract"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ ==
                   PendingDecisionType::kShiftingAllegiancesSource);
  state->ApplyAction(FindActionContaining(*state, "ShiftingSource[Emperor]"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ ==
                   PendingDecisionType::kShiftingAllegiancesTarget);
  state->ApplyAction(FindActionContaining(*state, "ChooseFaction[Spacing Guild]"));
  SPIEL_CHECK_EQ(dune_state->players_[0].spice, 0);
  SPIEL_CHECK_EQ(dune_state->players_[0].influence[static_cast<int>(Faction::kEmperor)], 0);
  SPIEL_CHECK_EQ(
      dune_state->players_[0].influence[static_cast<int>(Faction::kSpacingGuild)], 2);
  SPIEL_CHECK_EQ(
      dune_state->alliance_owner_[static_cast<int>(Faction::kSpacingGuild)],
      kInvalidPlayer);
}

void AllianceRequiresFourInfluenceAfterLossTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int shifting = FindCardIndex("Shifting Allegiances", CardType::kImperium);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {shifting};
  dune_state->players_[0].spice = 2;
  dune_state->players_[0].influence.fill(0);
  dune_state->players_[0].influence[static_cast<int>(Faction::kEmperor)] = 4;
  dune_state->players_[0].score = 1;
  dune_state->alliance_owner_[static_cast<int>(Faction::kEmperor)] = 0;
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "space=Secure Contract"));
  state->ApplyAction(FindActionContaining(*state, "ShiftingSource[Emperor]"));
  state->ApplyAction(FindActionContaining(*state, "ChooseFaction[Spacing Guild]"));

  SPIEL_CHECK_EQ(
      dune_state->players_[0].influence[static_cast<int>(Faction::kEmperor)], 3);
  SPIEL_CHECK_EQ(dune_state->alliance_owner_[static_cast<int>(Faction::kEmperor)],
                 kInvalidPlayer);
}

void AllianceLossTiePromptsExplicitOwnerChoiceTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int shifting = FindCardIndex("Shifting Allegiances", CardType::kImperium);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {shifting};
  dune_state->players_[0].spice = 2;
  dune_state->players_[0].influence.fill(0);
  dune_state->players_[1].influence.fill(0);
  dune_state->players_[2].influence.fill(0);
  dune_state->players_[0].influence[static_cast<int>(Faction::kEmperor)] = 5;
  dune_state->players_[1].influence[static_cast<int>(Faction::kEmperor)] = 5;
  dune_state->players_[2].influence[static_cast<int>(Faction::kEmperor)] = 5;
  dune_state->players_[0].influence[static_cast<int>(Faction::kSpacingGuild)] = 2;
  dune_state->players_[1].influence[static_cast<int>(Faction::kSpacingGuild)] = 5;
  dune_state->players_[0].score = 1;
  dune_state->players_[1].score = 1;
  dune_state->alliance_owner_[static_cast<int>(Faction::kEmperor)] = 0;
  dune_state->alliance_owner_[static_cast<int>(Faction::kSpacingGuild)] = 1;
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "space=Secure Contract"));
  state->ApplyAction(FindActionContaining(*state, "ShiftingSource[Emperor]"));
  state->ApplyAction(FindActionContaining(*state, "ChooseFaction[Spacing Guild]"));

  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kRewardChoice);
  SPIEL_CHECK_EQ(dune_state->alliance_owner_[static_cast<int>(Faction::kEmperor)],
                 kInvalidPlayer);
  SPIEL_CHECK_EQ(dune_state->players_[0].score, 0);

  const std::vector<Action> actions = state->LegalActions();
  SPIEL_CHECK_EQ(actions.size(), 2);
  SPIEL_CHECK_TRUE(std::any_of(actions.begin(), actions.end(), [&](Action action) {
    return absl::StrContains(state->ActionToString(state->CurrentPlayer(), action),
                             "AllianceOwner[P1:");
  }));
  SPIEL_CHECK_TRUE(std::any_of(actions.begin(), actions.end(), [&](Action action) {
    return absl::StrContains(state->ActionToString(state->CurrentPlayer(), action),
                             "AllianceOwner[P2:");
  }));

  state->ApplyAction(FindActionContaining(*state, "AllianceOwner[P1:"));
  SPIEL_CHECK_EQ(dune_state->alliance_owner_[static_cast<int>(Faction::kEmperor)], 1);
  SPIEL_CHECK_EQ(dune_state->players_[1].score, 2);
}

void DemandRespectRequiresExplicitWinnerChoiceTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int demand_respect = FindCardIndex("Demand Respect", CardType::kIntrigue);
  dune_state->phase_ = Phase::kCombatIntrigue;
  dune_state->current_conflict_ = FindCardIndex("Desert Power", CardType::kConflict);
  dune_state->players_[0].intrigue = {demand_respect};
  dune_state->players_[0].spice = 2;
  dune_state->players_[0].troops_conflict = 2;
  dune_state->players_[1].troops_conflict = 1;
  dune_state->players_[2].troops_conflict = 0;
  SyncStateForTest(dune_state);

  dune_state->ResolveConflict();
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kDemandRespect);
  const int spice_after_conflict = dune_state->players_[0].spice;
  state->ApplyAction(FindActionContaining(*state, "DemandRespect[+2 Fremen]"));
  SPIEL_CHECK_TRUE(dune_state->players_[0].intrigue.empty());
  SPIEL_CHECK_EQ(dune_state->players_[0].spice, spice_after_conflict - 2);
  SPIEL_CHECK_EQ(dune_state->players_[0].influence[static_cast<int>(Faction::kFremen)], 2);
}

void TestOfHumanityPromptsOpponentsTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int test_of_humanity =
      FindCardIndex("Test of Humanity", CardType::kImperium);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {test_of_humanity};
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  dune_state->players_[1].hand = {FindCardIndex("Dagger", CardType::kOther)};
  dune_state->players_[1].troops_conflict = 0;
  dune_state->players_[2].hand.clear();
  dune_state->players_[2].troops_conflict = 1;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "space=Hall of Oratory"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kTestOfHumanity);
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 1);
  state->ApplyAction(FindActionContaining(*state, "TestOfHumanity[Discard]"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ ==
                   PendingDecisionType::kTestOfHumanityDiscardCard);
  state->ApplyAction(FindActionContaining(*state, "TestOfHumanityDiscard[0:Dagger]"));
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 2);
  state->ApplyAction(FindActionContaining(*state, "TestOfHumanity[LoseTroop]"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kNone);
  SPIEL_CHECK_TRUE(dune_state->players_[1].hand.empty());
  SPIEL_CHECK_EQ(dune_state->players_[2].troops_conflict, 0);
}

void TheVoiceChoosesBlockedSpaceTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int the_voice = FindCardIndex("The Voice", CardType::kImperium);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {the_voice};
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "space=Secure Contract"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kTheVoiceSpace);
  state->ApplyAction(FindActionContaining(*state, "ChooseSpace[Wealth]"));
  SPIEL_CHECK_EQ(dune_state->players_[1].next_agent_blocked_space, 1);
  SPIEL_CHECK_EQ(dune_state->players_[2].next_agent_blocked_space, 1);
}

void SellMelangeChoosesAmountTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int dune_card = FindCardIndex("Dune, The Desert Planet", CardType::kOther);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {dune_card};
  dune_state->players_[0].spice = 5;
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "space=Sell Melange"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ ==
                   PendingDecisionType::kSellMelangeAmount);
  state->ApplyAction(FindActionContaining(*state, "SellMelange[2 spice]"));
  SPIEL_CHECK_EQ(dune_state->players_[0].spice, 4);
  SPIEL_CHECK_EQ(dune_state->players_[0].solari, 4);
}

void CombatDeploymentIsExplicitChoiceTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int duncan = FindCardIndex("Duncan Idaho", CardType::kImperium);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {duncan};
  dune_state->players_[0].troops_garrison = 5;
  dune_state->players_[0].troops_conflict = 0;
  dune_state->players_[0].water = 0;
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "space=Arrakeen"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kCombatDeploy);
  state->ApplyAction(FindActionContaining(*state, "CombatDeploy[1]"));
  SPIEL_CHECK_EQ(dune_state->players_[0].troops_conflict, 1);
  SPIEL_CHECK_EQ(dune_state->players_[0].troops_garrison, 5);
}

void EmptyMandatoryTrashChoiceFallsBackToNoOpTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  dune_state->phase_ = Phase::kCombatIntrigue;
  dune_state->current_player_ = 0;
  dune_state->pending_decision_ = PendingDecisionType::kChooseTrashCard;
  dune_state->pending_continuation_ = PendingContinuation::kNone;
  dune_state->pending_arg0_ = 0;
  dune_state->pending_arg1_ = 0;
  dune_state->players_[0].hand.clear();
  dune_state->players_[0].discard.clear();
  dune_state->players_[0].played_agent_cards.clear();
  SyncStateForTest(dune_state);

  const std::vector<Action> actions = state->LegalActions();
  SPIEL_CHECK_EQ(actions.size(), 1);
  SPIEL_CHECK_EQ(state->ActionToString(state->CurrentPlayer(), actions[0]),
                 "TrashCard[Skip]");
  state->ApplyAction(actions[0]);
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kNone);
}

void HelenaIgnoresOnlyCityAndLandsraadOccupancyTest() {
  std::shared_ptr<const Game> game =
      LoadGame("dune_imperium",
               {{"leader_p0", GameParameter(std::string("Helena Richese"))}});
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int liaison = FindCardIndex("Arrakis Liaison", CardType::kOther);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {liaison};
  dune_state->players_[0].agents_used = 0;
  dune_state->players_[0].agents_total = 2;
  for (auto& counts : dune_state->space_agent_counts_) counts.fill(0);
  dune_state->space_agent_counts_[11][1] = 1;  // Hall of Oratory: Landsraad.
  dune_state->space_agent_counts_[20][1] = 1;  // Secure Contract: Spice Trade.
  SyncStateForTest(dune_state);

  const std::vector<Action> actions = state->LegalActions();
  const bool can_use_hall = std::any_of(actions.begin(), actions.end(), [&](Action action) {
    return absl::StrContains(state->ActionToString(state->CurrentPlayer(), action),
                             "space=Hall of Oratory");
  });
  const bool can_use_contract =
      std::any_of(actions.begin(), actions.end(), [&](Action action) {
        return absl::StrContains(state->ActionToString(state->CurrentPlayer(), action),
                                 "space=Secure Contract");
      });
  SPIEL_CHECK_TRUE(can_use_hall);
  SPIEL_CHECK_FALSE(can_use_contract);
}

void KwisatzMovesExistingAgentTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int kwisatz = FindCardIndex("Kwisatz Haderach", CardType::kImperium);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].hand = {kwisatz};
  dune_state->players_[0].agents_total = 2;
  dune_state->players_[0].agents_used = 2;
  dune_state->players_[0].spice = 0;
  dune_state->players_[0].solari = 0;
  dune_state->players_[0].water = 0;
  for (auto& counts : dune_state->space_agent_counts_) counts.fill(0);
  dune_state->space_agent_counts_[11][0] = 1;  // Hall of Oratory.
  dune_state->space_agent_counts_[20][0] = 1;  // Secure Contract.
  SyncStateForTest(dune_state);

  state->ApplyAction(FindActionContaining(*state, "space=Carthag"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ ==
                   PendingDecisionType::kKwisatzSourceSpace);
  state->ApplyAction(FindActionContaining(*state, "KwisatzSource[Secure Contract]"));
  SPIEL_CHECK_EQ(dune_state->space_agent_counts_[11][0], 1);
  SPIEL_CHECK_EQ(dune_state->space_agent_counts_[20][0], 0);
  SPIEL_CHECK_EQ(dune_state->space_agent_counts_[14][0], 1);
  SPIEL_CHECK_EQ(dune_state->players_[0].agents_used, 2);
}

void ConflictTieForSecondGetsThirdRewardTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  dune_state->current_conflict_ = FindCardIndex("Skirmish II", CardType::kConflict);
  for (auto& player : dune_state->players_) {
    player.spice = 0;
    player.solari = 0;
    player.troops_conflict = 0;
    player.combat_swords = 0;
  }
  dune_state->players_[0].troops_conflict = 2;
  dune_state->players_[1].troops_conflict = 1;
  dune_state->players_[2].troops_conflict = 1;
  SyncStateForTest(dune_state);

  dune_state->ResolveConflict();
  SPIEL_CHECK_EQ(dune_state->players_[1].spice, 1);
  SPIEL_CHECK_EQ(dune_state->players_[2].spice, 1);
}

void ToTheVictoryAutoPlaysForUniqueWinnerTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int to_the_victory = FindCardIndex("To The Victory...", CardType::kIntrigue);
  dune_state->players_[0].intrigue = {to_the_victory};
  dune_state->players_[0].spice = 0;
  dune_state->players_[0].troops_conflict = 2;
  dune_state->players_[1].troops_conflict = 1;
  dune_state->players_[2].troops_conflict = 0;
  SyncStateForTest(dune_state);

  dune_state->ResolveConflict();
  SPIEL_CHECK_TRUE(dune_state->players_[0].intrigue.empty());
  SPIEL_CHECK_GE(dune_state->players_[0].spice, 3);
}

void LeaderParamsAcceptShortSlugsAndNamesTest() {
  std::shared_ptr<const Game> game = LoadGame(
      "dune_imperium",
      {{"leader_p0", GameParameter(std::string("paul-atreides"))},
       {"leader_p1", GameParameter(std::string(
                         "dune-imperium-glossu-the-beast-rabban"))},
       {"leader_p2", GameParameter(std::string("Earl Memnon Thorvald"))}});
  auto* dune_game = open_spiel::down_cast<const DuneImperiumGame*>(game.get());
  SPIEL_CHECK_EQ(dune_game->leader_for_player(0),
                 FindCardIndex("Paul Atreides", CardType::kLeader));
  SPIEL_CHECK_EQ(dune_game->leader_for_player(1),
                 FindCardIndex("Glossu \"The Beast\" Rabban",
                               CardType::kLeader));
  SPIEL_CHECK_EQ(dune_game->leader_for_player(2),
                 FindCardIndex("Earl Memnon Thorvald", CardType::kLeader));
}

void ResamplePreservesInfoStateAndVariesHiddenStateTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 1;
  dune_state->players_[0].hand = {FindCardIndex("Dagger", CardType::kOther),
                                  FindCardIndex("Diplomacy", CardType::kOther)};
  dune_state->players_[0].deck = {FindCardIndex("Reconnaissance", CardType::kOther),
                                  FindCardIndex("Seek Allies", CardType::kOther),
                                  FindCardIndex("Convincing Argument",
                                                CardType::kOther)};
  dune_state->players_[2].hand = {FindCardIndex("Signet Ring", CardType::kOther)};
  dune_state->players_[2].deck = {FindCardIndex("Dune, The Desert Planet",
                                                CardType::kOther),
                                  FindCardIndex("Arrakis Liaison",
                                                CardType::kOther)};
  dune_state->players_[0].intrigue = {
      FindCardIndex("Dispatch an Envoy", CardType::kIntrigue)};
  dune_state->players_[2].intrigue = {
      FindCardIndex("Master Tactician", CardType::kIntrigue)};
  dune_state->intrigue_deck_ = {
      FindCardIndex("Guild Authorization", CardType::kIntrigue),
      FindCardIndex("Demand Respect", CardType::kIntrigue)};
  SyncStateForTest(dune_state);

  const std::string info_state = state->InformationStateString(1);
  const std::string observation = state->ObservationString(1);
  const std::vector<Action> legal_actions = state->LegalActions();
  std::unique_ptr<State> sampled_low =
      dune_state->ResampleFromInfostate(1, []() { return 0.0; });
  std::unique_ptr<State> sampled_high =
      dune_state->ResampleFromInfostate(1, []() { return 0.999999; });
  auto* low = open_spiel::down_cast<DuneImperiumState*>(sampled_low.get());
  auto* high = open_spiel::down_cast<DuneImperiumState*>(sampled_high.get());

  SPIEL_CHECK_EQ(sampled_low->InformationStateString(1), info_state);
  SPIEL_CHECK_EQ(sampled_high->InformationStateString(1), info_state);
  SPIEL_CHECK_EQ(sampled_low->ObservationString(1), observation);
  SPIEL_CHECK_EQ(sampled_high->ObservationString(1), observation);
  SPIEL_CHECK_EQ(sampled_low->LegalActions(), legal_actions);
  SPIEL_CHECK_EQ(sampled_high->LegalActions(), legal_actions);
  SPIEL_CHECK_EQ(low->players_[1].hand, dune_state->players_[1].hand);
  SPIEL_CHECK_EQ(low->players_[1].intrigue, dune_state->players_[1].intrigue);
  SPIEL_CHECK_EQ(high->players_[1].hand, dune_state->players_[1].hand);
  SPIEL_CHECK_EQ(high->players_[1].intrigue, dune_state->players_[1].intrigue);

  const bool hidden_state_changed =
      low->players_[0].hand != high->players_[0].hand ||
      low->players_[0].deck != high->players_[0].deck ||
      low->players_[2].hand != high->players_[2].hand ||
      low->players_[2].deck != high->players_[2].deck ||
      low->players_[0].intrigue != high->players_[0].intrigue ||
      low->players_[2].intrigue != high->players_[2].intrigue ||
      low->intrigue_deck_ != high->intrigue_deck_ ||
      low->imperium_deck_ != high->imperium_deck_ ||
      low->conflict_deck_ != high->conflict_deck_;
  SPIEL_CHECK_TRUE(hidden_state_changed);
}

void PaulTopDeckKnowledgeSurvivesResampleTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].deck = {FindCardIndex("Dagger", CardType::kOther),
                                  FindCardIndex("Diplomacy", CardType::kOther),
                                  FindCardIndex("Reconnaissance",
                                                CardType::kOther)};
  SyncStateForTest(dune_state);

  std::unique_ptr<State> sampled =
      dune_state->ResampleFromInfostate(0, []() { return 0.0; });
  auto* sampled_state = open_spiel::down_cast<DuneImperiumState*>(sampled.get());
  SPIEL_CHECK_EQ(sampled_state->players_[0].deck.back(),
                 FindCardIndex("Reconnaissance", CardType::kOther));
}

void BasicDuneImperiumTests() {
  SetupAndSerializationSmokeTest();
  WinFastVpReturnsRewardWinnerSpeedAndVpTest();
  WinFastVpReturnsRespectOfficialTiebreakersTest();
  HeuristicEvaluatorSmokeTest();
  DispatchEnvoyEnablesFactionSpacesTest();
  UrgentMissionRecallsAnAgentTest();
  BypassProtocolAcquiresToDeckTest();
  HelenaIgnoresOnlyCityAndLandsraadOccupancyTest();
  KwisatzMovesExistingAgentTest();
  ShiftingAllegiancesCanPickDifferentSourceAndTargetTest();
  AllianceRequiresFourInfluenceAfterLossTest();
  AllianceLossTiePromptsExplicitOwnerChoiceTest();
  ConflictTieForSecondGetsThirdRewardTest();
  ToTheVictoryAutoPlaysForUniqueWinnerTest();
  DemandRespectRequiresExplicitWinnerChoiceTest();
  TestOfHumanityPromptsOpponentsTest();
  TheVoiceChoosesBlockedSpaceTest();
  SellMelangeChoosesAmountTest();
  CombatDeploymentIsExplicitChoiceTest();
  EmptyMandatoryTrashChoiceFallsBackToNoOpTest();
  LeaderParamsAcceptShortSlugsAndNamesTest();
  ResamplePreservesInfoStateAndVariesHiddenStateTest();
  PaulTopDeckKnowledgeSurvivesResampleTest();
  testing::LoadGameTest("dune_imperium");
  testing::ChanceOutcomesTest(*LoadGame("dune_imperium"));
  testing::RandomSimTest(*LoadGame("dune_imperium"), 3);
  testing::RandomSimTest(
      *LoadGame("dune_imperium",
                {{"players", GameParameter(4)},
                 {"return_mode", GameParameter(std::string("final_vp"))}}),
      2);
}

}  // namespace
}  // namespace dune_imperium
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::dune_imperium::BasicDuneImperiumTests();
  return 0;
}
