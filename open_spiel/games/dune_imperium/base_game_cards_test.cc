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

#include <set>
#include <map>
#include <string>

#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_imperium {
namespace {

void CheckCounts() {
  const BaseGameManifest& manifest = GetBaseGameManifest();
  SPIEL_CHECK_EQ(manifest.cards.size(), 135);

  std::map<CardType, int> counts;
  std::map<CardType, int> copy_totals;
  for (const RawCardRecord& card : manifest.cards) {
    ++counts[card.type];
    copy_totals[card.type] += card.base_count;
  }

  SPIEL_CHECK_EQ(counts[CardType::kImperium], 43);
  SPIEL_CHECK_EQ(counts[CardType::kIntrigue], 34);
  SPIEL_CHECK_EQ(counts[CardType::kLocation], 22);
  SPIEL_CHECK_EQ(counts[CardType::kConflict], 18);
  SPIEL_CHECK_EQ(counts[CardType::kLeader], 8);
  SPIEL_CHECK_EQ(counts[CardType::kOther], 10);

  SPIEL_CHECK_EQ(copy_totals[CardType::kImperium], 67);
  SPIEL_CHECK_EQ(copy_totals[CardType::kIntrigue], 40);
  SPIEL_CHECK_EQ(copy_totals[CardType::kConflict], 18);
  SPIEL_CHECK_EQ(copy_totals[CardType::kLeader], 8);
  SPIEL_CHECK_EQ(copy_totals[CardType::kLocation], 22);
  SPIEL_CHECK_EQ(copy_totals[CardType::kOther], 64);
}

void CheckCoreCardsPresent() {
  const BaseGameManifest& manifest = GetBaseGameManifest();
  std::map<std::string, CardType> seen;
  for (const RawCardRecord& card : manifest.cards) {
    seen.emplace(card.name, card.type);
  }

  SPIEL_CHECK_EQ(seen.at("Arrakis Liaison"), CardType::kOther);
  SPIEL_CHECK_EQ(seen.at("The Spice Must Flow"), CardType::kOther);
  SPIEL_CHECK_EQ(seen.at("Paul Atreides"), CardType::kLeader);
  SPIEL_CHECK_EQ(seen.at("Battle For Arrakeen"), CardType::kConflict);
  SPIEL_CHECK_EQ(seen.at("Arrakeen"), CardType::kLocation);
  SPIEL_CHECK_EQ(seen.at("Duncan Idaho"), CardType::kImperium);
}

void CheckRepresentativeCounts() {
  const BaseGameManifest& manifest = GetBaseGameManifest();
  std::map<std::string, int> counts;
  for (const RawCardRecord& card : manifest.cards) {
    counts[card.name] = card.base_count;
  }

  SPIEL_CHECK_EQ(counts.at("Bene Gesserit Sister"), 3);
  SPIEL_CHECK_EQ(counts.at("Arrakis Recruiter"), 2);
  SPIEL_CHECK_EQ(counts.at("Ambush"), 2);
  SPIEL_CHECK_EQ(counts.at("Battle For Arrakeen"), 1);
  SPIEL_CHECK_EQ(counts.at("Convincing Argument"), 8);
  SPIEL_CHECK_EQ(counts.at("Arrakis Liaison"), 8);
  SPIEL_CHECK_EQ(counts.at("The Spice Must Flow"), 10);
}

void CheckExpectedTextCoverage() {
  const BaseGameManifest& manifest = GetBaseGameManifest();
  const std::set<std::string> kAllowedMissingText = {
      // Dune Cards Hub currently exposes neither API description nor OCR for
      // these two base-set cards.
      "Dagger",
      "Private Army",
  };
  for (const RawCardRecord& card : manifest.cards) {
    const bool missing_description =
        card.description_text == nullptr || card.description_text[0] == '\0';
    const bool missing_ocr = card.ocr_text == nullptr || card.ocr_text[0] == '\0';
    if (missing_description && missing_ocr) {
      SPIEL_CHECK_TRUE(kAllowedMissingText.find(card.name) !=
                       kAllowedMissingText.end());
    } else if (missing_description) {
      SPIEL_CHECK_TRUE(card.ocr_text != nullptr);
      SPIEL_CHECK_TRUE(card.ocr_text[0] != '\0');
    }
  }
}

void CheckRuntimeMetadata() {
  const BaseGameManifest& manifest = GetBaseGameManifest();
  std::map<std::string, const RawCardRecord*> cards_by_name;
  for (const RawCardRecord& card : manifest.cards) {
    cards_by_name[card.name] = &card;
  }

  SPIEL_CHECK_EQ(cards_by_name.at("Diplomacy")->space_group_mask, 0b00001111);
  SPIEL_CHECK_EQ(cards_by_name.at("Arrakis Liaison")->space_group_mask, 0b01110000);
  SPIEL_CHECK_EQ(cards_by_name.at("Guild Ambassador")->faction_mask, 0b00000010);
  SPIEL_CHECK_EQ(cards_by_name.at("Shifting Allegiances")->runtime_effect_flags,
                 kEffectGainOneInfluence);
  SPIEL_CHECK_TRUE(cards_by_name.at("Power Play")->special_rule ==
                   CardSpecialRule::kPowerPlay);
  SPIEL_CHECK_TRUE(cards_by_name.at("Kwisatz Haderach")->special_rule ==
                   CardSpecialRule::kKwisatzHaderach);
}

}  // namespace
}  // namespace dune_imperium
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::dune_imperium::CheckCounts();
  open_spiel::dune_imperium::CheckCoreCardsPresent();
  open_spiel::dune_imperium::CheckRepresentativeCounts();
  open_spiel::dune_imperium::CheckExpectedTextCoverage();
  open_spiel::dune_imperium::CheckRuntimeMetadata();
  return 0;
}
