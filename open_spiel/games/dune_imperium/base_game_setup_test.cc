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

#include "open_spiel/games/dune_imperium/base_game_setup.h"

#include <string>

#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_imperium {
namespace {

void CheckDeckSizes() {
  SPIEL_CHECK_EQ(GetBaseImperiumDeck().size(), 67);
  SPIEL_CHECK_EQ(GetBaseIntrigueDeck().size(), 40);
  SPIEL_CHECK_EQ(GetBaseConflictTier(ConflictTier::kI).size(), 4);
  SPIEL_CHECK_EQ(GetBaseConflictTier(ConflictTier::kII).size(), 10);
  SPIEL_CHECK_EQ(GetBaseConflictTier(ConflictTier::kIII).size(), 4);
}

void CheckStartingDeckTemplate() {
  const auto starting = GetStartingDeckTemplate();
  int total_cards = 0;
  for (const CardCopies& entry : starting) {
    total_cards += entry.copies;
  }
  SPIEL_CHECK_EQ(total_cards, 10);
}

void CheckReserveStacks() {
  const auto reserve = GetReserveStacks();
  int total_cards = 0;
  for (const CardCopies& entry : reserve) {
    total_cards += entry.copies;
  }
  SPIEL_CHECK_EQ(total_cards, 24);
}

void CheckRecommendedLeaders() {
  const auto leaders = GetRecommendedLeaders();
  SPIEL_CHECK_EQ(leaders.size(), 4);

  const BaseGameManifest& manifest = GetBaseGameManifest();
  SPIEL_CHECK_EQ(std::string(manifest.cards[leaders[0]].name), "Paul Atreides");
  SPIEL_CHECK_EQ(std::string(manifest.cards[leaders[1]].name),
                 "Glossu \"The Beast\" Rabban");
  SPIEL_CHECK_EQ(std::string(manifest.cards[leaders[2]].name),
                 "Earl Memnon Thorvald");
  SPIEL_CHECK_EQ(std::string(manifest.cards[leaders[3]].name),
                 "Count Ilban Richese");
}

}  // namespace
}  // namespace dune_imperium
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::dune_imperium::CheckDeckSizes();
  open_spiel::dune_imperium::CheckStartingDeckTemplate();
  open_spiel::dune_imperium::CheckReserveStacks();
  open_spiel::dune_imperium::CheckRecommendedLeaders();
  return 0;
}
