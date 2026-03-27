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

#include <array>
#include <cstring>
#include <string>
#include <unordered_map>

#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_imperium {
namespace {

const std::unordered_map<std::string, int>& CardIndexByName() {
  static const std::unordered_map<std::string, int>* index = []() {
    const BaseGameManifest& manifest = GetBaseGameManifest();
    auto* result = new std::unordered_map<std::string, int>();
    result->reserve(manifest.cards.size());
    for (int i = 0; i < manifest.cards.size(); ++i) {
      result->emplace(manifest.cards[i].name, i);
    }
    return result;
  }();
  return *index;
}

int RequiredCardIndex(const char* card_name) {
  const auto& by_name = CardIndexByName();
  const auto iter = by_name.find(card_name);
  SPIEL_CHECK_TRUE(iter != by_name.end());
  return iter->second;
}

std::vector<int> BuildPhysicalDeck(CardType type) {
  const BaseGameManifest& manifest = GetBaseGameManifest();
  std::vector<int> deck;
  for (int i = 0; i < manifest.cards.size(); ++i) {
    const RawCardRecord& card = manifest.cards[i];
    if (card.type != type) continue;
    for (int copy = 0; copy < card.base_count; ++copy) {
      deck.push_back(i);
    }
  }
  return deck;
}

ConflictTier ParseConflictTier(const RawCardRecord& card) {
  if (std::strncmp(card.name, "Skirmish ", 9) == 0) {
    return ConflictTier::kI;
  }
  static const std::unordered_map<std::string, ConflictTier>* tiers = []() {
    auto* result = new std::unordered_map<std::string, ConflictTier>();
    for (const char* name : {"Desert Power", "Raid Stockpiles",
                             "Cloak And Dagger", "Machinations",
                             "Sort Through The Chaos", "Terrible Purpose",
                             "Guild Bank Raid", "Siege Of Arrakeen",
                             "Siege Of Carthag", "Secure Imperial Basin"}) {
      result->emplace(name, ConflictTier::kII);
    }
    for (const char* name : {"Battle For Imperial Basin", "Grand Vision",
                             "Battle For Carthag", "Battle For Arrakeen"}) {
      result->emplace(name, ConflictTier::kIII);
    }
    return result;
  }();
  const auto iter = tiers->find(card.name);
  if (iter != tiers->end()) {
    return iter->second;
  }
  SpielFatalError(
      absl::StrCat("Unable to determine conflict tier for ", card.name, "."));
}

std::vector<int> BuildConflictTier(ConflictTier tier) {
  const BaseGameManifest& manifest = GetBaseGameManifest();
  std::vector<int> deck;
  for (int i = 0; i < manifest.cards.size(); ++i) {
    const RawCardRecord& card = manifest.cards[i];
    if (card.type != CardType::kConflict) continue;
    if (ParseConflictTier(card) != tier) continue;
    for (int copy = 0; copy < card.base_count; ++copy) {
      deck.push_back(i);
    }
  }
  return deck;
}

}  // namespace

int FindBaseGameCardIndex(const char* card_name) {
  return RequiredCardIndex(card_name);
}

const std::vector<int>& GetBaseImperiumDeck() {
  static const std::vector<int>* deck =
      new std::vector<int>(BuildPhysicalDeck(CardType::kImperium));
  return *deck;
}

const std::vector<int>& GetBaseIntrigueDeck() {
  static const std::vector<int>* deck =
      new std::vector<int>(BuildPhysicalDeck(CardType::kIntrigue));
  return *deck;
}

const std::vector<int>& GetBaseConflictTier(ConflictTier tier) {
  static const std::array<std::vector<int>, 3>* tiers =
      new std::array<std::vector<int>, 3>{
          BuildConflictTier(ConflictTier::kI),
          BuildConflictTier(ConflictTier::kII),
          BuildConflictTier(ConflictTier::kIII),
      };
  return (*tiers)[static_cast<int>(tier)];
}

absl::Span<const CardCopies> GetStartingDeckTemplate() {
  static const std::array<CardCopies, 7>* cards = new std::array<CardCopies, 7>{
      CardCopies{RequiredCardIndex("Convincing Argument"), 2},
      CardCopies{RequiredCardIndex("Dagger"), 2},
      CardCopies{RequiredCardIndex("Diplomacy"), 1},
      CardCopies{RequiredCardIndex("Dune, The Desert Planet"), 2},
      CardCopies{RequiredCardIndex("Reconnaissance"), 1},
      CardCopies{RequiredCardIndex("Seek Allies"), 1},
      CardCopies{RequiredCardIndex("Signet Ring"), 1},
  };
  return absl::MakeConstSpan(*cards);
}

absl::Span<const CardCopies> GetReserveStacks() {
  static const std::array<CardCopies, 3>* cards = new std::array<CardCopies, 3>{
      CardCopies{RequiredCardIndex("Arrakis Liaison"), 8},
      CardCopies{RequiredCardIndex("The Spice Must Flow"), 10},
      CardCopies{RequiredCardIndex("Foldspace"), 6},
  };
  return absl::MakeConstSpan(*cards);
}

absl::Span<const int> GetRecommendedLeaders() {
  static const std::array<int, 4>* leaders = new std::array<int, 4>{
      RequiredCardIndex("Paul Atreides"),
      RequiredCardIndex("Glossu \"The Beast\" Rabban"),
      RequiredCardIndex("Earl Memnon Thorvald"),
      RequiredCardIndex("Count Ilban Richese"),
  };
  return absl::MakeConstSpan(*leaders);
}

}  // namespace dune_imperium
}  // namespace open_spiel
