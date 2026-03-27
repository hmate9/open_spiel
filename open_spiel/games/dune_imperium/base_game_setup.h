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

#ifndef OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BASE_GAME_SETUP_H_
#define OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BASE_GAME_SETUP_H_

#include <cstdint>
#include <vector>

#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/games/dune_imperium/base_game_cards.h"

namespace open_spiel {
namespace dune_imperium {

enum class ConflictTier : uint8_t {
  kI = 0,
  kII = 1,
  kIII = 2,
};

struct CardCopies {
  int card_index;
  int copies;
};

// Returns the distinct-record index for the given base-set card name.
int FindBaseGameCardIndex(const char* card_name);

// Returns the full physical imperium deck as manifest indices repeated by copy
// count. This is the 67-card deck used to seed the Imperium Row and future row
// refills.
const std::vector<int>& GetBaseImperiumDeck();

// Returns the full 40-card intrigue deck as manifest indices repeated by copy
// count.
const std::vector<int>& GetBaseIntrigueDeck();

// Returns the conflict cards of the requested tier. These vectors contain one
// entry per physical card in the base set.
const std::vector<int>& GetBaseConflictTier(ConflictTier tier);

// Returns the per-player 10-card starting deck template.
absl::Span<const CardCopies> GetStartingDeckTemplate();

// Returns the reserve stacks: Arrakis Liaison, The Spice Must Flow, Foldspace.
absl::Span<const CardCopies> GetReserveStacks();

// Returns the beginner-friendly recommended leader order from the rulebook.
absl::Span<const int> GetRecommendedLeaders();

}  // namespace dune_imperium
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BASE_GAME_SETUP_H_
