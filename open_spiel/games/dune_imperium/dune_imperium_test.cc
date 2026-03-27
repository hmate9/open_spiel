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
#include <memory>
#include <string>
#include <vector>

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

  state->ApplyAction(FindActionContaining(*state, "space=Arrakeen"));
  SPIEL_CHECK_TRUE(dune_state->pending_decision_ == PendingDecisionType::kCombatDeploy);
  state->ApplyAction(FindActionContaining(*state, "CombatDeploy[1]"));
  SPIEL_CHECK_EQ(dune_state->players_[0].troops_conflict, 1);
  SPIEL_CHECK_EQ(dune_state->players_[0].troops_garrison, 5);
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

  dune_state->ResolveConflict();
  SPIEL_CHECK_TRUE(dune_state->players_[0].intrigue.empty());
  SPIEL_CHECK_GE(dune_state->players_[0].spice, 3);
}

void BasicDuneImperiumTests() {
  SetupAndSerializationSmokeTest();
  DispatchEnvoyEnablesFactionSpacesTest();
  UrgentMissionRecallsAnAgentTest();
  BypassProtocolAcquiresToDeckTest();
  HelenaIgnoresOnlyCityAndLandsraadOccupancyTest();
  KwisatzMovesExistingAgentTest();
  ShiftingAllegiancesCanPickDifferentSourceAndTargetTest();
  ConflictTieForSecondGetsThirdRewardTest();
  ToTheVictoryAutoPlaysForUniqueWinnerTest();
  DemandRespectRequiresExplicitWinnerChoiceTest();
  TestOfHumanityPromptsOpponentsTest();
  TheVoiceChoosesBlockedSpaceTest();
  SellMelangeChoosesAmountTest();
  CombatDeploymentIsExplicitChoiceTest();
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
