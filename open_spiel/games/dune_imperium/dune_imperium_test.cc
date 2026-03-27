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
  dune_state->space_occupant_.fill(kInvalidPlayer);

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
  dune_state->space_occupant_[13] = 0;

  state->ApplyAction(FindActionContaining(*state, "PlayPlotIntrigue"));
  SPIEL_CHECK_EQ(dune_state->players_[0].agents_used, 0);
  SPIEL_CHECK_EQ(dune_state->space_occupant_[13], kInvalidPlayer);
}

void BypassProtocolAcquiresToDeckTest() {
  std::shared_ptr<const Game> game = LoadGame("dune_imperium");
  std::unique_ptr<State> state = game->NewInitialState();
  state->ApplyAction(0);

  auto* dune_state = open_spiel::down_cast<DuneImperiumState*>(state.get());
  const int bypass = FindCardIndex("Bypass Protocol", CardType::kIntrigue);
  const int liaison = FindCardIndex("Arrakis Liaison", CardType::kOther);
  dune_state->phase_ = Phase::kPlayerTurns;
  dune_state->current_player_ = 0;
  dune_state->players_[0].intrigue = {bypass};
  dune_state->players_[0].deck.clear();
  dune_state->players_[0].discard.clear();
  dune_state->imperium_row_.fill(-1);

  state->ApplyAction(FindActionContaining(*state, "PlayPlotIntrigue"));
  SPIEL_CHECK_EQ(dune_state->players_[0].deck.size(), 1);
  SPIEL_CHECK_EQ(dune_state->players_[0].deck.back(), liaison);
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
  ToTheVictoryAutoPlaysForUniqueWinnerTest();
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
