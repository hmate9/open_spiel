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

#ifndef OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BASE_GAME_CARDS_H_
#define OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BASE_GAME_CARDS_H_

#include <cstdint>
#include <iosfwd>

#include "open_spiel/abseil-cpp/absl/types/span.h"

namespace open_spiel {
namespace dune_imperium {

enum class CardType : uint8_t {
  kImperium = 0,
  kIntrigue = 1,
  kLeader = 2,
  kConflict = 3,
  kLocation = 4,
  kOther = 5,
};

enum class CardSpecialRule : uint8_t {
  kNone = 0,
  kFoldspace = 1,
  kKwisatzHaderach = 2,
  kCarryall = 3,
  kPowerPlay = 4,
  kAssassinationMission = 5,
};

enum RuntimeEffectFlags : uint16_t {
  kEffectNone = 0,
  kEffectGainOneInfluence = 1 << 0,
  kEffectEmperorBump = 1 << 1,
  kEffectSpacingGuildBump = 1 << 2,
  kEffectBeneGesseritBump = 1 << 3,
  kEffectFremenBump = 1 << 4,
};

struct FlatAttribute {
  const char* group;
  const char* name;
  int value;
  bool has_value;
};

struct RawCardRecord {
  int source_id;
  const char* name;
  const char* slug;
  CardType type;
  int base_count;
  const char* display_type;
  const char* expansion_name;
  const char* description_text;
  const char* ocr_text;
  const char* image_path;
  uint8_t faction_mask;
  uint8_t space_group_mask;
  uint16_t runtime_effect_flags;
  CardSpecialRule special_rule;
  int attribute_offset;
  int attribute_count;
};

struct BaseGameManifest {
  absl::Span<const RawCardRecord> cards;
  absl::Span<const FlatAttribute> attributes;
};

// Returns the generated immutable manifest for the 2020 base set.
const BaseGameManifest& GetBaseGameManifest();

// Utility for tests and downstream tooling.
const char* CardTypeToString(CardType type);
std::ostream& operator<<(std::ostream& stream, CardType type);
const char* CardSpecialRuleToString(CardSpecialRule special_rule);
std::ostream& operator<<(std::ostream& stream, CardSpecialRule special_rule);

}  // namespace dune_imperium
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_DUNE_IMPERIUM_BASE_GAME_CARDS_H_
