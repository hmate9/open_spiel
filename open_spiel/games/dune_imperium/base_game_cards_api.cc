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

#include "open_spiel/games/dune_imperium/base_game_cards.h"

#include <ostream>

namespace open_spiel {
namespace dune_imperium {

extern const RawCardRecord kBaseGameCards[];
extern const FlatAttribute kBaseGameAttributes[];
extern const int kNumBaseGameCards;
extern const int kNumBaseGameAttributes;

const BaseGameManifest& GetBaseGameManifest() {
  static const BaseGameManifest* manifest = []() {
    static const BaseGameManifest kManifest{
        absl::MakeConstSpan(kBaseGameCards, kNumBaseGameCards),
        absl::MakeConstSpan(kBaseGameAttributes, kNumBaseGameAttributes)};
    return &kManifest;
  }();
  return *manifest;
}

const char* CardTypeToString(CardType type) {
  switch (type) {
    case CardType::kImperium:
      return "imperium";
    case CardType::kIntrigue:
      return "intrigue";
    case CardType::kLeader:
      return "leader";
    case CardType::kConflict:
      return "conflict";
    case CardType::kLocation:
      return "location";
    case CardType::kOther:
      return "other";
  }
  return "unknown";
}

std::ostream& operator<<(std::ostream& stream, CardType type) {
  return stream << CardTypeToString(type);
}

const char* CardSpecialRuleToString(CardSpecialRule special_rule) {
  switch (special_rule) {
    case CardSpecialRule::kNone:
      return "none";
    case CardSpecialRule::kFoldspace:
      return "foldspace";
    case CardSpecialRule::kKwisatzHaderach:
      return "kwisatz_haderach";
    case CardSpecialRule::kCarryall:
      return "carryall";
    case CardSpecialRule::kPowerPlay:
      return "power_play";
    case CardSpecialRule::kAssassinationMission:
      return "assassination_mission";
  }
  return "unknown";
}

std::ostream& operator<<(std::ostream& stream, CardSpecialRule special_rule) {
  return stream << CardSpecialRuleToString(special_rule);
}

}  // namespace dune_imperium
}  // namespace open_spiel
