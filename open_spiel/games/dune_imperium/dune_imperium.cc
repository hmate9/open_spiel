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
#include <array>
#include <limits>
#include <numeric>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>

#include "open_spiel/abseil-cpp/absl/strings/ascii.h"
#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/strings/str_join.h"
#include "open_spiel/abseil-cpp/absl/strings/string_view.h"
#include "open_spiel/games/dune_imperium/base_game_cards.h"
#include "open_spiel/games/dune_imperium/base_game_setup.h"
#include "open_spiel/json/include/nlohmann/json.hpp"
#include "open_spiel/observer.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace dune_imperium {
namespace {

using json = nlohmann::json;

enum class SpaceGroup {
  kEmperor = 0,
  kSpacingGuild = 1,
  kBeneGesserit = 2,
  kFremen = 3,
  kLandsraad = 4,
  kCity = 5,
  kSpiceTrade = 6,
};

enum SpaceId {
  kConspire = 0,
  kWealth = 1,
  kFoldspaceLocation = 2,
  kHeighliner = 3,
  kSecrets = 4,
  kSelectiveBreeding = 5,
  kHardyWarriors = 6,
  kStillsuits = 7,
  kHighCouncil = 8,
  kMentat = 9,
  kRallyTroops = 10,
  kHallOfOratory = 11,
  kSwordmaster = 12,
  kArrakeen = 13,
  kCarthag = 14,
  kResearchStation = 15,
  kSietchTabr = 16,
  kGreatFlat = 17,
  kHaggaBasin = 18,
  kImperialBasin = 19,
  kSecureContract = 20,
  kSellMelange = 21,
};

enum ControlSpaceId {
  kControlArrakeen = 0,
  kControlCarthag = 1,
  kControlImperialBasin = 2,
};

constexpr int kActionChance = 0;
constexpr int kActionRevealTurn = 1;
constexpr int kActionEndReveal = 2;
constexpr int kActionCombatPass = 3;
constexpr int kActionPlayAgentBase = 16;
constexpr int kMaxHandCardsForEncoding = 64;
constexpr int kActionBuyBase =
    kActionPlayAgentBase + kMaxHandCardsForEncoding * kNumBoardSpaces;
constexpr int kBuyImperiumRow0 = kActionBuyBase + 0;
constexpr int kBuyImperiumRow4 = kActionBuyBase + 4;
constexpr int kBuyArrakisLiaison = kActionBuyBase + 5;
constexpr int kBuySpiceMustFlow = kActionBuyBase + 6;
constexpr int kMaxIntrigueCardsForEncoding = 32;
constexpr int kActionPlayPlotIntrigueBase = 1500;
constexpr int kActionPlayCombatIntrigueBase =
    kActionPlayPlotIntrigueBase + kMaxIntrigueCardsForEncoding;
constexpr int kNumDistinctActions = 4096;

constexpr int kSetupChanceAction = 0;
constexpr int kDefaultSeed = 7;

const GameType kGameType{
    /*short_name=*/"dune_imperium",
    /*long_name=*/"Dune: Imperium",
    GameType::Dynamics::kSequential,
    GameType::ChanceMode::kSampledStochastic,
    GameType::Information::kImperfectInformation,
    GameType::Utility::kGeneralSum,
    GameType::RewardModel::kTerminal,
    /*max_num_players=*/4,
    /*min_num_players=*/3,
    /*provides_information_state_string=*/true,
    /*provides_information_state_tensor=*/false,
    /*provides_observation_string=*/true,
    /*provides_observation_tensor=*/true,
    /*parameter_specification=*/
    {
        {"players", GameParameter(3)},
        {"rng_seed", GameParameter(kDefaultSeed)},
        {"return_mode", GameParameter(std::string("final_vp"))},
        {"leader_p0", GameParameter(std::string(""))},
        {"leader_p1", GameParameter(std::string(""))},
        {"leader_p2", GameParameter(std::string(""))},
        {"leader_p3", GameParameter(std::string(""))},
    }};

struct SpaceSpec {
  const char* name;
  SpaceGroup group;
  bool combat;
  int spice_cost;
  int water_cost;
  int solari_cost;
  bool once_per_game;
  int min_fremen_influence;
  int maker_index;
  int control_space;
};

struct ConflictReward {
  int vp = 0;
  int intrigue = 0;
  int spice = 0;
  int solari = 0;
  int water = 0;
  int any_faction_influence = 0;
  int emperor_influence = 0;
  int guild_influence = 0;
  int bene_influence = 0;
  int fremen_influence = 0;
  int choose_two_factions = 0;
  int control_space = -1;
  bool trash_card = false;
  bool guaranteed_mentat = false;
};

const std::array<SpaceSpec, kNumBoardSpaces> kSpaceSpecs = {{
    {"Conspire", SpaceGroup::kEmperor, false, 4, 0, 0, false, 0, -1, -1},
    {"Wealth", SpaceGroup::kEmperor, false, 0, 0, 0, false, 0, -1, -1},
    {"Foldspace", SpaceGroup::kSpacingGuild, false, 0, 0, 0, false, 0, -1,
     -1},
    {"Heighliner", SpaceGroup::kSpacingGuild, true, 6, 0, 0, false, 0, -1,
     -1},
    {"Secrets", SpaceGroup::kBeneGesserit, false, 0, 0, 0, false, 0, -1, -1},
    {"Selective Breeding", SpaceGroup::kBeneGesserit, false, 2, 0, 0, false,
     0, -1, -1},
    {"Hardy Warriors", SpaceGroup::kFremen, true, 0, 1, 0, false, 0, -1, -1},
    {"Stillsuits", SpaceGroup::kFremen, true, 0, 0, 0, false, 0, -1, -1},
    {"High Council", SpaceGroup::kLandsraad, false, 0, 0, 5, true, 0, -1,
     -1},
    {"Mentat", SpaceGroup::kLandsraad, false, 0, 0, 2, false, 0, -1, -1},
    {"Rally Troops", SpaceGroup::kLandsraad, false, 0, 0, 4, false, 0, -1,
     -1},
    {"Hall of Oratory", SpaceGroup::kLandsraad, false, 0, 0, 0, false, 0, -1,
     -1},
    {"Swordmaster", SpaceGroup::kLandsraad, false, 0, 0, 8, true, 0, -1, -1},
    {"Arrakeen", SpaceGroup::kCity, true, 0, 0, 0, false, 0, -1,
     kControlArrakeen},
    {"Carthag", SpaceGroup::kCity, true, 0, 0, 0, false, 0, -1,
     kControlCarthag},
    {"Research Station", SpaceGroup::kCity, true, 0, 2, 0, false, 0, -1, -1},
    {"Sietch Tabr", SpaceGroup::kCity, true, 0, 0, 0, false, 2, -1, -1},
    {"The Great Flat", SpaceGroup::kSpiceTrade, true, 0, 2, 0, false, 0, 0,
     -1},
    {"Hagga Basin", SpaceGroup::kSpiceTrade, true, 0, 1, 0, false, 0, 1, -1},
    {"Imperial Basin", SpaceGroup::kSpiceTrade, true, 0, 0, 0, false, 0, 2,
     kControlImperialBasin},
    {"Secure Contract", SpaceGroup::kSpiceTrade, false, 0, 0, 0, false, 0, -1,
     -1},
    {"Sell Melange", SpaceGroup::kSpiceTrade, false, 0, 0, 0, false, 0, -1,
     -1},
}};

void ApplyRevealEffects(DuneImperiumState& state, int player, int card_index);
int ComputeCombatStrength(const DunePlayerState& player);
int NextPlayerCyclic(const DuneImperiumState& state, int player);
int NextUnrevealedPlayer(const DuneImperiumState& state, int player);

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  return std::shared_ptr<const Game>(new DuneImperiumGame(params));
}

REGISTER_SPIEL_GAME(kGameType, Factory);
RegisterSingleTensorObserver single_tensor(kGameType.short_name);

std::ostream& operator<<(std::ostream& stream, Phase phase) {
  return stream << static_cast<int>(phase);
}

const BaseGameManifest& Manifest() { return GetBaseGameManifest(); }

const RawCardRecord& Card(int card_index) { return Manifest().cards.at(card_index); }

std::string Lower(absl::string_view text) {
  return std::string(absl::AsciiStrToLower(text));
}

std::optional<int> AttrValue(int card_index, absl::string_view group,
                             absl::string_view name) {
  const RawCardRecord& card = Card(card_index);
  for (int i = 0; i < card.attribute_count; ++i) {
    const FlatAttribute& attr =
        Manifest().attributes[card.attribute_offset + i];
    if (group == attr.group && name == attr.name) {
      if (!attr.has_value) return std::nullopt;
      return attr.value;
    }
  }
  return std::nullopt;
}

int SumGroupValue(int card_index, absl::string_view group,
                  absl::string_view name) {
  int sum = 0;
  const RawCardRecord& card = Card(card_index);
  for (int i = 0; i < card.attribute_count; ++i) {
    const FlatAttribute& attr =
        Manifest().attributes[card.attribute_offset + i];
    if (group == attr.group && name == attr.name && attr.has_value) {
      sum += attr.value;
    }
  }
  return sum;
}

bool HasGroupAttr(int card_index, absl::string_view group,
                  absl::string_view name) {
  const RawCardRecord& card = Card(card_index);
  for (int i = 0; i < card.attribute_count; ++i) {
    const FlatAttribute& attr =
        Manifest().attributes[card.attribute_offset + i];
    if (group == attr.group && name == attr.name) {
      return true;
    }
  }
  return false;
}

int FindCardIndexByNameAndType(const char* name, CardType type) {
  const BaseGameManifest& manifest = Manifest();
  for (int i = 0; i < manifest.cards.size(); ++i) {
    if (manifest.cards[i].type == type && std::string(name) == manifest.cards[i].name) {
      return i;
    }
  }
  SpielFatalError(absl::StrCat("Missing Dune card: ", name));
}

std::array<int, 3> StartingLeaders() {
  std::array<int, 3> leaders{};
  absl::Span<const int> recommended = GetRecommendedLeaders();
  for (int i = 0; i < 3; ++i) leaders[i] = recommended[i];
  return leaders;
}

int ControlSpaceForName(absl::string_view card_name) {
  if (absl::StrContains(card_name, "Arrakeen")) return kControlArrakeen;
  if (absl::StrContains(card_name, "Carthag")) return kControlCarthag;
  if (absl::StrContains(card_name, "Imperial Basin")) return kControlImperialBasin;
  return -1;
}

bool IsFactionSpace(SpaceGroup group) {
  return group == SpaceGroup::kEmperor || group == SpaceGroup::kSpacingGuild ||
         group == SpaceGroup::kBeneGesserit || group == SpaceGroup::kFremen;
}

int FactionIndexForSpaceGroup(SpaceGroup group) {
  switch (group) {
    case SpaceGroup::kEmperor:
      return static_cast<int>(Faction::kEmperor);
    case SpaceGroup::kSpacingGuild:
      return static_cast<int>(Faction::kSpacingGuild);
    case SpaceGroup::kBeneGesserit:
      return static_cast<int>(Faction::kBeneGesserit);
    case SpaceGroup::kFremen:
      return static_cast<int>(Faction::kFremen);
    default:
      return -1;
  }
}

const char* FactionName(int faction) {
  switch (static_cast<Faction>(faction)) {
    case Faction::kEmperor:
      return "Emperor";
    case Faction::kSpacingGuild:
      return "Spacing Guild";
    case Faction::kBeneGesserit:
      return "Bene Gesserit";
    case Faction::kFremen:
      return "Fremen";
  }
  return "Unknown";
}

int TrackBonusForFactionSolari(int faction) {
  return faction == static_cast<int>(Faction::kSpacingGuild) ? 1 : 0;
}

int TrackBonusForFactionWater(int faction) {
  return faction == static_cast<int>(Faction::kFremen) ? 1 : 0;
}

int TrackBonusForFactionIntrigue(int faction) {
  return faction == static_cast<int>(Faction::kBeneGesserit) ? 1 : 0;
}

int TrackBonusForFactionTroops(int faction) {
  return faction == static_cast<int>(Faction::kEmperor) ? 2 : 0;
}

bool IsPlotIntrigue(const std::string& name) {
  static const std::set<std::string> kPlots = {
      "Bindu Suspension",      "Bribery",            "Bypass Protocol",
      "Calculated Hire",       "Charisma",           "CHOAM Shares",
      "Councilor's Dispensation", "Dispatch an Envoy", "Double Cross",
      "Favored Subject",       "Guild Authorization", "Infiltrate",
      "Know Their Ways",       "Poison Snooper",     "Rapid Mobilization",
      "Recruitment Mission",   "Refocus",            "Reinforcements",
      "Secret of the Sisterhood", "The Sleeper Must Awaken",
      "Urgent Mission",        "Water Of Life",      "Water Peddlers Union",
      "Windfall"};
  return kPlots.find(name) != kPlots.end();
}

bool IsCombatIntrigue(const std::string& name) {
  static const std::set<std::string> kCombat = {
      "Allied Armada", "Ambush", "Demand Respect", "Master Tactician",
      "Private Army",  "Staged Incident", "Tiebreaker"};
  return kCombat.find(name) != kCombat.end();
}

bool IsEndgameIntrigue(const std::string& name) {
  return name == "Corner The Market" || name == "Plans Within Plans" ||
         name == "Tiebreaker";
}

int ManualPersuasionCost(int card_index) {
  const std::string name = Card(card_index).name;
  if (name == "Arrakis Liaison") return 2;
  if (name == "The Spice Must Flow") return 9;
  if (name == "Foldspace" && Card(card_index).type == CardType::kOther) return 0;
  if (const auto cost = AttrValue(card_index, "general", "Persuasion cost");
      cost.has_value()) {
    return *cost;
  }
  return 0;
}

bool IsStarterOrReserveCard(int card_index, const char* name) {
  return Card(card_index).type == CardType::kOther && Card(card_index).name == name;
}

bool GivesImmediateVpOnAcquire(int card_index) {
  return IsStarterOrReserveCard(card_index, "The Spice Must Flow");
}

int ImmediateVpAmount(int card_index) {
  return GivesImmediateVpOnAcquire(card_index) ? 1 : 0;
}

std::vector<SpaceGroup> ManualSpaceGroups(int card_index) {
  const std::string name = Card(card_index).name;
  if (name == "Diplomacy" || name == "Seek Allies") {
    return {SpaceGroup::kEmperor, SpaceGroup::kSpacingGuild,
            SpaceGroup::kBeneGesserit, SpaceGroup::kFremen};
  }
  if (name == "Dune, The Desert Planet") return {SpaceGroup::kSpiceTrade};
  if (name == "Reconnaissance") return {SpaceGroup::kCity};
  if (name == "Signet Ring") return {SpaceGroup::kLandsraad};
  if (name == "Arrakis Liaison") {
    return {SpaceGroup::kLandsraad, SpaceGroup::kCity,
            SpaceGroup::kSpiceTrade};
  }
  return {};
}

std::vector<SpaceGroup> CardSpaceGroups(int card_index) {
  std::vector<SpaceGroup> groups;
  static const std::array<std::pair<const char*, SpaceGroup>, 7> kMap = {{
      {"Agent icon: Emperor", SpaceGroup::kEmperor},
      {"Agent icon: Spacing Guild", SpaceGroup::kSpacingGuild},
      {"Agent icon: Bene Gesserit", SpaceGroup::kBeneGesserit},
      {"Agent icon: Fremen", SpaceGroup::kFremen},
      {"Agent icon: Landsraad", SpaceGroup::kLandsraad},
      {"Agent icon: City", SpaceGroup::kCity},
      {"Agent icon: Spice Trade", SpaceGroup::kSpiceTrade},
  }};
  for (const auto& [name, group] : kMap) {
    if (HasGroupAttr(card_index, "on_play", name)) groups.push_back(group);
  }
  if (!groups.empty()) return groups;
  return ManualSpaceGroups(card_index);
}

bool CardCanGoToSpace(int card_index, SpaceId space) {
  const SpaceGroup target_group = kSpaceSpecs[space].group;
  for (SpaceGroup group : CardSpaceGroups(card_index)) {
    if (group == target_group) return true;
  }
  return false;
}

bool CardCanGoToSpaceWithModifiers(const DuneImperiumState& state, int player,
                                   int card_index, SpaceId space) {
  if (CardCanGoToSpace(card_index, space)) return true;
  if (!state.players_[player].dispatch_envoy_active) return false;
  return IsFactionSpace(kSpaceSpecs[space].group);
}

int ManualRevealPersuasion(int card_index) {
  const std::string name = Card(card_index).name;
  if (name == "Convincing Argument") return 2;
  if (name == "Diplomacy") return 1;
  if (name == "Dune, The Desert Planet") return 1;
  if (name == "Seek Allies") return 1;
  if (name == "Arrakis Liaison") return 2;
  if (name == "The Spice Must Flow") return 1;
  if (name == "Foldspace" && Card(card_index).type == CardType::kOther) return 1;
  return 0;
}

int ManualRevealSwords(int card_index) {
  const std::string name = Card(card_index).name;
  if (name == "Dagger") return 1;
  if (name == "Reconnaissance") return 1;
  return 0;
}

bool IsLeader(int card_index, const char* name) {
  return Card(card_index).type == CardType::kLeader && Card(card_index).name == name;
}

bool IsLeaderSlugOrName(const RawCardRecord& card, const std::string& value) {
  return Lower(card.name) == Lower(value) || Lower(card.slug) == Lower(value);
}

int ResolveLeaderParam(const std::string& value, int fallback_index) {
  if (value.empty()) return fallback_index;
  const BaseGameManifest& manifest = Manifest();
  for (int i = 0; i < manifest.cards.size(); ++i) {
    if (manifest.cards[i].type != CardType::kLeader) continue;
    if (IsLeaderSlugOrName(manifest.cards[i], value)) return i;
  }
  SpielFatalError(absl::StrCat("Unknown leader parameter: ", value));
}

void ShuffleVector(std::vector<int>* cards, std::mt19937* rng) {
  std::shuffle(cards->begin(), cards->end(), *rng);
}

std::string SerializeRng(const std::mt19937& rng) {
  std::ostringstream stream;
  stream << rng;
  return stream.str();
}

void DeserializeRng(absl::string_view rng_state, std::mt19937* rng) {
  if (rng_state.empty()) return;
  std::istringstream stream{std::string(rng_state)};
  stream >> *rng;
}

template <typename T>
std::string JoinInts(const std::vector<T>& values) {
  return absl::StrJoin(values, ",");
}

ConflictReward Reward(int vp = 0, int intrigue = 0, int spice = 0,
                      int solari = 0, int water = 0) {
  ConflictReward reward;
  reward.vp = vp;
  reward.intrigue = intrigue;
  reward.spice = spice;
  reward.solari = solari;
  reward.water = water;
  return reward;
}

std::array<ConflictReward, 3> ConflictRewardsFor(int conflict_card) {
  const std::string name = Card(conflict_card).name;
  if (name == "Skirmish I") {
    auto first = Reward(0, 0, 0, 2, 0);
    first.any_faction_influence = 1;
    return {first, Reward(0, 0, 0, 3, 0), Reward(0, 0, 0, 2, 0)};
  }
  if (name == "Skirmish II") {
    auto first = Reward(0, 0, 1, 0, 0);
    first.any_faction_influence = 1;
    return {first, Reward(0, 0, 2, 0, 0), Reward(0, 0, 1, 0, 0)};
  }
  if (name == "Skirmish III") {
    return {Reward(1, 0, 0, 0, 0), Reward(0, 0, 0, 0, 1),
            Reward(0, 0, 1, 0, 0)};
  }
  if (name == "Skirmish IIII") {
    return {Reward(1, 0, 0, 0, 0), Reward(0, 1, 0, 2, 0),
            Reward(0, 0, 0, 2, 0)};
  }
  if (name == "Desert Power") {
    return {Reward(1, 0, 0, 0, 1), Reward(0, 0, 1, 0, 1),
            Reward(0, 0, 1, 0, 0)};
  }
  if (name == "Raid Stockpiles") {
    return {Reward(0, 1, 3, 0, 0), Reward(0, 0, 2, 0, 0),
            Reward(0, 0, 1, 0, 0)};
  }
  if (name == "Cloak And Dagger") {
    auto first = Reward(0, 2, 0, 0, 0);
    first.any_faction_influence = 1;
    return {first, Reward(0, 1, 1, 0, 0), Reward(0, 1, 0, 0, 0)};
  }
  if (name == "Machinations") {
    auto first = Reward();
    first.choose_two_factions = 2;
    return {first, Reward(0, 0, 0, 2, 1), Reward(0, 0, 0, 0, 1)};
  }
  if (name == "Sort Through The Chaos") {
    auto first = Reward(0, 1, 0, 2, 0);
    first.guaranteed_mentat = true;
    return {first, Reward(0, 1, 0, 2, 0), Reward(0, 0, 0, 2, 0)};
  }
  if (name == "Terrible Purpose") {
    auto first = Reward(1, 0, 0, 0, 0);
    first.trash_card = true;
    return {first, Reward(0, 0, 1, 0, 1), Reward(0, 0, 1, 0, 0)};
  }
  if (name == "Guild Bank Raid") {
    return {Reward(0, 0, 0, 6, 0), Reward(0, 0, 0, 4, 0),
            Reward(0, 0, 0, 2, 0)};
  }
  if (name == "Siege Of Arrakeen") {
    auto first = Reward(1, 0, 0, 0, 0);
    first.control_space = kControlArrakeen;
    return {first, Reward(0, 0, 0, 4, 0), Reward(0, 0, 0, 2, 0)};
  }
  if (name == "Siege Of Carthag") {
    auto first = Reward(1, 0, 0, 0, 0);
    first.control_space = kControlCarthag;
    return {first, Reward(0, 1, 1, 0, 0), Reward(0, 0, 1, 0, 0)};
  }
  if (name == "Secure Imperial Basin") {
    auto first = Reward(1, 0, 0, 0, 0);
    first.control_space = kControlImperialBasin;
    return {first, Reward(0, 0, 0, 0, 2), Reward(0, 0, 0, 0, 1)};
  }
  if (name == "Battle For Imperial Basin") {
    auto first = Reward(2, 0, 0, 0, 0);
    first.control_space = kControlImperialBasin;
    return {first, Reward(0, 0, 0, 5, 0), Reward(0, 0, 0, 3, 0)};
  }
  if (name == "Battle For Carthag") {
    auto first = Reward(2, 0, 0, 0, 0);
    first.control_space = kControlCarthag;
    return {first, Reward(0, 1, 3, 0, 0), Reward(0, 0, 3, 0, 0)};
  }
  if (name == "Battle For Arrakeen") {
    auto first = Reward(2, 0, 0, 0, 0);
    first.control_space = kControlArrakeen;
    return {first, Reward(0, 1, 2, 0, 0), Reward(0, 1, 0, 2, 0)};
  }
  if (name == "Grand Vision") {
    auto first = Reward(0, 1, 0, 0, 0);
    first.any_faction_influence = 2;
    return {first, Reward(0, 1, 3, 0, 0), Reward(0, 0, 3, 0, 0)};
  }
  SpielFatalError(absl::StrCat("Missing conflict rewards for ", name));
}

int SellMelangeSolari(int spice_paid) {
  switch (spice_paid) {
    case 5:
      return 12;
    case 4:
      return 10;
    case 3:
      return 8;
    case 2:
      return 4;
    default:
      return 0;
  }
}

bool IsHelena(const DunePlayerState& player) {
  return IsLeader(player.leader, "Helena Richese");
}

bool IsPaul(const DunePlayerState& player) {
  return IsLeader(player.leader, "Paul Atreides");
}

bool IsGlossu(const DunePlayerState& player) {
  return IsLeader(player.leader, "Glossu \"The Beast\" Rabban");
}

bool IsCountIlban(const DunePlayerState& player) {
  return IsLeader(player.leader, "Count Ilban Richese");
}

bool IsCountessAriana(const DunePlayerState& player) {
  return IsLeader(player.leader, "Countess Ariana Thorvald");
}

bool IsDukeLeto(const DunePlayerState& player) {
  return IsLeader(player.leader, "Duke Leto Atreides");
}

bool IsEarlMemnon(const DunePlayerState& player) {
  return IsLeader(player.leader, "Earl Memnon Thorvald");
}

bool IsBaronVladimir(const DunePlayerState& player) {
  return IsLeader(player.leader, "Baron Vladimir Harkonnen");
}

int FactionScoreHeuristic(const DuneImperiumState& state, int player,
                          int faction) {
  const DunePlayerState& p = state.players_[player];
  int score = 0;
  if (p.influence[faction] == 1) score += 30;
  if (p.influence[faction] == 3) score += 25;
  if (state.alliance_owner_[faction] == kInvalidPlayer ||
      state.alliance_owner_[faction] == player) {
    score += 10;
  } else if (state.players_[state.alliance_owner_[faction]].influence[faction] ==
             p.influence[faction] + 1) {
    score += 20;
  }
  score += p.influence[faction];
  return score;
}

int SelectBestFaction(const DuneImperiumState& state, int player) {
  int best_faction = 0;
  int best_score = FactionScoreHeuristic(state, player, 0);
  for (int faction = 1; faction < kNumFactions; ++faction) {
    const int score = FactionScoreHeuristic(state, player, faction);
    if (score > best_score) {
      best_score = score;
      best_faction = faction;
    }
  }
  return best_faction;
}

std::array<int, 2> SelectTwoBestFactions(const DuneImperiumState& state,
                                         int player) {
  std::array<int, 2> result{{0, 1}};
  std::vector<std::pair<int, int>> scored;
  for (int faction = 0; faction < kNumFactions; ++faction) {
    scored.push_back({FactionScoreHeuristic(state, player, faction), faction});
  }
  std::sort(scored.begin(), scored.end(), std::greater<>());
  result[0] = scored[0].second;
  result[1] = scored[1].second;
  return result;
}

int CardTrashPriority(int card_index) {
  const std::string name = Card(card_index).name;
  if (name == "Dagger") return 100;
  if (name == "Convincing Argument") return 90;
  if (name == "Foldspace" && Card(card_index).type == CardType::kOther) return 80;
  if (name == "Arrakis Liaison") return 70;
  if (name == "Seek Allies" || name == "Diplomacy" ||
      name == "Dune, The Desert Planet" || name == "Reconnaissance") {
    return 60;
  }
  return 10 - ManualPersuasionCost(card_index);
}

int AcquireCardHeuristic(int card_index) {
  int score = 0;
  score += 100 * ImmediateVpAmount(card_index);
  score += 12 * ManualPersuasionCost(card_index);
  score += 6 * (ManualRevealPersuasion(card_index) +
                SumGroupValue(card_index, "on_reveal", "Persuasion on reveal"));
  score += 5 * (ManualRevealSwords(card_index) +
                SumGroupValue(card_index, "on_reveal", "Swords"));
  score += 6 * SumGroupValue(card_index, "on_play", "Troops");
  score += 5 * SumGroupValue(card_index, "on_play", "Draw card");
  score += 3 * SumGroupValue(card_index, "on_play", "Intrigue");
  score += 2 * (SumGroupValue(card_index, "on_play", "Solari") +
                SumGroupValue(card_index, "on_play", "Spice") +
                SumGroupValue(card_index, "on_play", "Water"));
  score -= CardTrashPriority(card_index);
  return score;
}

std::optional<std::pair<int, std::optional<int>>> SelectBypassProtocolCandidate(
    const DuneImperiumState& state) {
  std::optional<std::pair<int, std::optional<int>>> best;
  int best_score = std::numeric_limits<int>::min();
  auto consider = [&](int card_index, std::optional<int> row_slot) {
    if (card_index == -1 || ManualPersuasionCost(card_index) > 5) return;
    const int score = AcquireCardHeuristic(card_index);
    if (!best.has_value() || score > best_score ||
        (score == best_score && row_slot.has_value() && !best->second.has_value())) {
      best = std::make_pair(card_index, row_slot);
      best_score = score;
    }
  };

  for (int slot = 0; slot < kImperiumRowSize; ++slot) {
    consider(state.imperium_row_[slot], slot);
  }
  consider(FindCardIndexByNameAndType("Arrakis Liaison", CardType::kOther),
           std::nullopt);
  consider(FindCardIndexByNameAndType("Foldspace", CardType::kOther), std::nullopt);
  return best;
}

int ChooseRecallSpace(const DuneImperiumState& state, int player) {
  if (state.space_occupant_[kMentat] == player) return kMentat;
  for (int space = 0; space < kNumBoardSpaces; ++space) {
    if (space == kHallOfOratory) continue;
    if (state.space_occupant_[space] == player) return space;
  }
  return state.space_occupant_[kHallOfOratory] == player ? kHallOfOratory : -1;
}

bool DemandRespectPrefersInfluence(const DuneImperiumState& state, int player) {
  const DunePlayerState& p = state.players_[player];
  const int faction = SelectBestFaction(state, player);
  const int owner = state.alliance_owner_[faction];
  const bool gains_vp = p.influence[faction] == 1;
  const bool gains_track_bonus = p.influence[faction] == 3;
  const bool steals_alliance =
      owner != kInvalidPlayer && owner != player &&
      p.influence[faction] + 1 > state.players_[owner].influence[faction];
  if (gains_vp || gains_track_bonus || steals_alliance) return true;

  int strongest_other = 0;
  for (int opp = 0; opp < state.players_.size(); ++opp) {
    if (opp == player) continue;
    strongest_other =
        std::max(strongest_other, ComputeCombatStrength(state.players_[opp]));
  }
  const int current_strength = ComputeCombatStrength(p);
  if (current_strength <= strongest_other && current_strength + 2 > strongest_other) {
    return false;
  }
  return true;
}

}  // namespace

DuneImperiumState::DuneImperiumState(std::shared_ptr<const Game> game)
    : State(std::move(game)),
      parent_game_(open_spiel::down_cast<const DuneImperiumGame&>(*game_)),
      rng_(parent_game_.seed()) {
  imperium_row_.fill(-1);
  alliance_owner_.fill(kInvalidPlayer);
  control_owner_.fill(kInvalidPlayer);
  maker_bonus_spice_.fill(0);
  space_occupant_.fill(kInvalidPlayer);
}

double DuneImperiumGame::MinUtility() const {
  return return_mode_ == ReturnMode::kWinLoss ? -1.0 : -5.0;
}

double DuneImperiumGame::MaxUtility() const {
  return return_mode_ == ReturnMode::kWinLoss ? 1.0 : 20.0;
}

DuneImperiumGame::DuneImperiumGame(const GameParameters& params)
    : Game(kGameType, params),
      players_(ParameterValue<int>("players", 3)),
      return_mode_(Lower(ParameterValue<std::string>("return_mode", "final_vp")) ==
                           "win_loss"
                       ? ReturnMode::kWinLoss
                       : ReturnMode::kFinalVp),
      seed_(ParameterValue<int>("rng_seed", kDefaultSeed)) {
  SPIEL_CHECK_TRUE(players_ == 3 || players_ == 4);
  leader_for_player_.fill(-1);
  const absl::Span<const int> recommended = GetRecommendedLeaders();
  for (int p = 0; p < players_; ++p) {
    leader_for_player_[p] =
        ResolveLeaderParam(ParameterValue<std::string>(
                               absl::StrCat("leader_p", p), std::string("")),
                           recommended[p]);
  }
  std::set<int> unique_leaders;
  for (int p = 0; p < players_; ++p) {
    SPIEL_CHECK_TRUE(unique_leaders.insert(leader_for_player_[p]).second);
  }
}

int DuneImperiumGame::NumDistinctActions() const { return kNumDistinctActions; }

std::unique_ptr<State> DuneImperiumGame::NewInitialState() const {
  return std::unique_ptr<State>(new DuneImperiumState(shared_from_this()));
}

std::string DuneImperiumGame::GetRNGState() const { return std::to_string(seed_); }

void DuneImperiumGame::SetRNGState(const std::string& rng_state) const {
  if (rng_state.empty()) return;
  SPIEL_CHECK_TRUE(absl::SimpleAtoi(rng_state, &seed_));
}

namespace {

void DrawCardToHand(DuneImperiumState& state, int player) {
  DunePlayerState& p = state.players_[player];
  if (p.deck.empty() && !p.discard.empty()) {
    p.deck = p.discard;
    p.discard.clear();
    ShuffleVector(&p.deck, &state.rng());
  }
  if (!p.deck.empty()) {
    p.hand.push_back(p.deck.back());
    p.deck.pop_back();
  }
}

void DrawCardsToHand(DuneImperiumState& state, int player, int count) {
  for (int i = 0; i < count; ++i) DrawCardToHand(state, player);
}

void DrawCardToReveal(DuneImperiumState& state, int player) {
  DunePlayerState& p = state.players_[player];
  if (p.deck.empty() && !p.discard.empty()) {
    p.deck = p.discard;
    p.discard.clear();
    ShuffleVector(&p.deck, &state.rng());
  }
  if (p.deck.empty()) return;
  const int card = p.deck.back();
  p.deck.pop_back();
  p.revealed_cards.push_back(card);
  ApplyRevealEffects(state, player, card);
}

void DrawCardsForCurrentPhase(DuneImperiumState& state, int player, int count) {
  if (state.phase_ == Phase::kRevealTurn) {
    for (int i = 0; i < count; ++i) DrawCardToReveal(state, player);
  } else {
    DrawCardsToHand(state, player, count);
  }
}

void DrawIntrigue(DuneImperiumState& state, int player) {
  if (state.intrigue_deck_.empty() && !state.intrigue_discard_.empty()) {
    state.intrigue_deck_ = state.intrigue_discard_;
    state.intrigue_discard_.clear();
    ShuffleVector(&state.intrigue_deck_, &state.rng());
  }
  if (state.intrigue_deck_.empty()) return;
  state.players_[player].intrigue.push_back(state.intrigue_deck_.back());
  state.intrigue_deck_.pop_back();
}

void AwardTrackBonus(DuneImperiumState& state, int player, int faction) {
  DunePlayerState& p = state.players_[player];
  p.solari += TrackBonusForFactionSolari(faction);
  p.water += TrackBonusForFactionWater(faction);
  p.troops_garrison += TrackBonusForFactionTroops(faction);
  p.troops_supply = std::max(0, p.troops_supply - TrackBonusForFactionTroops(faction));
  for (int i = 0; i < TrackBonusForFactionIntrigue(faction); ++i) {
    DrawIntrigue(state, player);
  }
}

void RecomputeAlliance(DuneImperiumState& state, int faction) {
  int max_value = -1;
  std::vector<int> leaders;
  for (int p = 0; p < state.players_.size(); ++p) {
    if (state.players_[p].influence[faction] > max_value) {
      max_value = state.players_[p].influence[faction];
      leaders = {p};
    } else if (state.players_[p].influence[faction] == max_value) {
      leaders.push_back(p);
    }
  }
  int owner = state.alliance_owner_[faction];
  if (owner != kInvalidPlayer &&
      state.players_[owner].influence[faction] == max_value) {
    return;
  }
  const int new_owner = leaders.empty() ? kInvalidPlayer : leaders.front();
  if (owner != kInvalidPlayer && owner != new_owner) {
    state.players_[owner].score -= 1;
  }
  state.alliance_owner_[faction] = new_owner;
  if (new_owner != kInvalidPlayer && new_owner != owner) {
    state.players_[new_owner].score += 1;
  }
}

void ApplyInfluence(DuneImperiumState& state, int player, int faction,
                    int delta) {
  if (delta == 0) return;
  DunePlayerState& p = state.players_[player];
  const int old_value = p.influence[faction];
  const int new_value = std::max(0, old_value + delta);
  p.influence[faction] = new_value;
  if (old_value < 2 && new_value >= 2 && !p.influence_vp_awarded[faction]) {
    p.influence_vp_awarded[faction] = true;
    p.score += 1;
  } else if (old_value >= 2 && new_value < 2 && p.influence_vp_awarded[faction]) {
    p.influence_vp_awarded[faction] = false;
    p.score -= 1;
  }
  if (old_value < 4 && new_value >= 4) {
    AwardTrackBonus(state, player, faction);
  }
  RecomputeAlliance(state, faction);
}

void ApplyControl(DuneImperiumState& state, int player, int control_space) {
  if (control_space < 0) return;
  const int previous_owner = state.control_owner_[control_space];
  if (previous_owner == player) return;
  if (previous_owner != kInvalidPlayer) {
    state.players_[previous_owner].controls[control_space] = false;
  }
  state.control_owner_[control_space] = player;
  state.players_[player].controls[control_space] = true;
}

int CountFactionCardsInPlay(const DunePlayerState& player, int faction) {
  int count = 0;
  auto matches = [faction](int card) {
    switch (static_cast<Faction>(faction)) {
      case Faction::kEmperor:
        return HasGroupAttr(card, "general", "Faction: Emperor");
      case Faction::kSpacingGuild:
        return HasGroupAttr(card, "general", "Faction: Spacing Guild");
      case Faction::kBeneGesserit:
        return HasGroupAttr(card, "general", "Faction: Bene Geserit") ||
               HasGroupAttr(card, "general", "Faction: Bene Gesserit");
      case Faction::kFremen:
        return HasGroupAttr(card, "general", "Faction: Fremen");
    }
    return false;
  };
  for (int card : player.played_agent_cards) {
    if (matches(card)) ++count;
  }
  for (int card : player.revealed_cards) {
    if (matches(card)) ++count;
  }
  return count;
}

void TrashWorstCard(DuneImperiumState& state, int player) {
  DunePlayerState& p = state.players_[player];
  std::vector<std::pair<int, std::pair<int, int>>> options;
  for (int i = 0; i < p.hand.size(); ++i) {
    options.push_back({CardTrashPriority(p.hand[i]), {0, i}});
  }
  for (int i = 0; i < p.discard.size(); ++i) {
    options.push_back({CardTrashPriority(p.discard[i]), {1, i}});
  }
  for (int i = 0; i < p.played_agent_cards.size(); ++i) {
    options.push_back({CardTrashPriority(p.played_agent_cards[i]), {2, i}});
  }
  if (options.empty()) return;
  const auto best = std::max_element(options.begin(), options.end());
  const int zone = best->second.first;
  const int index = best->second.second;
  if (zone == 0) {
    p.hand.erase(p.hand.begin() + index);
  } else if (zone == 1) {
    p.discard.erase(p.discard.begin() + index);
  } else {
    p.played_agent_cards.erase(p.played_agent_cards.begin() + index);
  }
}

void MoveIntrigueToDiscard(DuneImperiumState& state, int player, int intrigue_index) {
  DunePlayerState& p = state.players_[player];
  SPIEL_CHECK_GE(intrigue_index, 0);
  SPIEL_CHECK_LT(intrigue_index, p.intrigue.size());
  state.intrigue_discard_.push_back(p.intrigue[intrigue_index]);
  p.intrigue.erase(p.intrigue.begin() + intrigue_index);
}

int CountAlliances(const DuneImperiumState& state, int player) {
  return std::count(state.alliance_owner_.begin(), state.alliance_owner_.end(), player);
}

int CountSpiceMustFlowCards(const DunePlayerState& player) {
  const int spice_must_flow =
      FindCardIndexByNameAndType("The Spice Must Flow", CardType::kOther);
  auto count_zone = [spice_must_flow](const std::vector<int>& zone) {
    return std::count(zone.begin(), zone.end(), spice_must_flow);
  };
  return count_zone(player.deck) + count_zone(player.discard) + count_zone(player.hand) +
         count_zone(player.played_agent_cards) + count_zone(player.revealed_cards);
}

int EndgameVictoryPoints(const DuneImperiumState& state, int player) {
  int bonus_vp = 0;
  const DunePlayerState& p = state.players_[player];
  for (int intrigue : p.intrigue) {
    const std::string name = Card(intrigue).name;
    if (name == "Plans Within Plans") {
      if (std::all_of(p.influence.begin(), p.influence.end(),
                      [](int influence) { return influence >= 3; })) {
        bonus_vp += 1;
      }
    } else if (name == "Corner The Marker" || name == "Corner The Market") {
      const int own_count = CountSpiceMustFlowCards(p);
      if (own_count == 0) continue;
      bool beats_everyone = true;
      for (int opp = 0; opp < state.players_.size(); ++opp) {
        if (opp == player) continue;
        if (CountSpiceMustFlowCards(state.players_[opp]) >= own_count) {
          beats_everyone = false;
          break;
        }
      }
      if (beats_everyone) bonus_vp += 1;
    }
  }
  return bonus_vp;
}

int EndgameSpiceBonus(const DuneImperiumState& state, int player) {
  int bonus_spice = 0;
  for (int intrigue : state.players_[player].intrigue) {
    if (Card(intrigue).name == "Tiebreaker") bonus_spice += 10;
  }
  return bonus_spice;
}

bool AnyPlayerHasMentat(const DuneImperiumState& state) {
  return std::any_of(state.players_.begin(), state.players_.end(),
                     [](const DunePlayerState& player) { return player.has_mentat; });
}

int StrongestOpponentWithTroops(const DuneImperiumState& state, int player) {
  int best_opp = -1;
  int best_strength = -1;
  for (int opp = 0; opp < state.players_.size(); ++opp) {
    if (opp == player || state.players_[opp].troops_conflict == 0) continue;
    const int strength = ComputeCombatStrength(state.players_[opp]);
    if (strength > best_strength) {
      best_strength = strength;
      best_opp = opp;
    }
  }
  return best_opp;
}

void DeployUpToLead(DuneImperiumState& state, int player) {
  DunePlayerState& p = state.players_[player];
  int strongest_other = 0;
  for (int opp = 0; opp < state.players_.size(); ++opp) {
    if (opp == player) continue;
    strongest_other =
        std::max(strongest_other, ComputeCombatStrength(state.players_[opp]));
  }
  const int current_strength = ComputeCombatStrength(p);
  if (current_strength > strongest_other) return;
  const int missing_strength = strongest_other - current_strength + 1;
  const int troops_needed = (missing_strength + 1) / 2;
  const int deploy = std::min(troops_needed, p.troops_garrison);
  p.troops_garrison -= deploy;
  p.troops_conflict += deploy;
}

bool IsSupportedPlotIntrigue(const DuneImperiumState& state, int player,
                             int card_index) {
  const std::string name = Card(card_index).name;
  if (!IsPlotIntrigue(name)) return false;
  const bool supported =
      name == "Bribery" || name == "Refocus" || name == "Poison Snooper" ||
      name == "Bindu Suspension" || name == "Bypass Protocol" ||
      name == "CHOAM Shares" || name == "Dispatch an Envoy" ||
      name == "Favored Subject" || name == "Urgent Mission" ||
      name == "Guild Authorization" || name == "Infiltrate" ||
      name == "Know Their Ways" || name == "Double Cross" ||
      name == "Councilor's Dispensation" || name == "Charisma" ||
      name == "Calculated Hire" || name == "Recruitment Mission" ||
      name == "Reinforcements" || name == "Secret of the Sisterhood" ||
      name == "Rapid Mobilization" || name == "Water Peddlers Union" ||
      name == "Windfall" || name == "Water Of Life";
  if (!supported) return false;
  if (name == "Bindu Suspension") {
    return state.phase_ == Phase::kPlayerTurns &&
           NextUnrevealedPlayer(state, player) != -1;
  }
  if (name == "Bribery") return state.players_[player].solari >= 2;
  if (name == "Bypass Protocol") {
    return SelectBypassProtocolCandidate(state).has_value();
  }
  if (name == "CHOAM Shares") return state.players_[player].solari >= 7;
  if (name == "Councilor's Dispensation") return state.players_[player].high_council;
  if (name == "Calculated Hire") {
    return !state.players_[player].has_mentat &&
           state.space_occupant_[kMentat] == kInvalidPlayer &&
           !AnyPlayerHasMentat(state);
  }
  if (name == "Dispatch an Envoy") {
    return state.phase_ == Phase::kPlayerTurns &&
           !state.players_[player].dispatch_envoy_active &&
           !state.players_[player].hand.empty();
  }
  if (name == "Double Cross") return StrongestOpponentWithTroops(state, player) != -1;
  if (name == "Infiltrate") return state.phase_ == Phase::kPlayerTurns;
  if (name == "Rapid Mobilization") return state.players_[player].troops_garrison > 0;
  if (name == "Urgent Mission") {
    return state.phase_ == Phase::kPlayerTurns &&
           ChooseRecallSpace(state, player) != -1;
  }
  return true;
}

bool IsSupportedCombatIntrigue(const DuneImperiumState& state, int player,
                               int card_index) {
  const std::string name = Card(card_index).name;
  if (!IsCombatIntrigue(name)) return false;
  if (state.players_[player].troops_conflict == 0) return false;
  if (name == "Staged Incident") return state.players_[player].troops_conflict >= 3;
  return true;
}

void ApplyAcquireBonus(DuneImperiumState& state, int player, int card_index) {
  const std::string name = Card(card_index).name;
  if (name == "CHOAM Directorship") {
    for (int faction = 0; faction < kNumFactions; ++faction) {
      ApplyInfluence(state, player, faction, 1);
    }
  } else if (name == "Chani") {
    state.players_[player].water += 1;
  } else if (name == "Lady Jessica") {
    ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
  } else if (name == "Liet Kynes") {
    ApplyInfluence(state, player, static_cast<int>(Faction::kEmperor), 1);
  }
}

void AcquireCardWithoutPayment(DuneImperiumState& state, int player, int card_index,
                               std::optional<int> row_slot, bool to_topdeck) {
  DunePlayerState& p = state.players_[player];
  if (to_topdeck) {
    p.deck.push_back(card_index);
  } else {
    p.discard.push_back(card_index);
  }
  p.score += ImmediateVpAmount(card_index);
  ApplyAcquireBonus(state, player, card_index);
  if (row_slot.has_value()) {
    state.imperium_row_[*row_slot] =
        state.imperium_deck_.empty() ? -1 : state.imperium_deck_.back();
    if (!state.imperium_deck_.empty()) state.imperium_deck_.pop_back();
  }
}

void ApplyRevealEffects(DuneImperiumState& state, int player, int card_index) {
  DunePlayerState& p = state.players_[player];
  p.reveal_persuasion +=
      SumGroupValue(card_index, "on_reveal", "Persuasion on reveal") +
      ManualRevealPersuasion(card_index);
  p.combat_swords +=
      SumGroupValue(card_index, "on_reveal", "Swords") + ManualRevealSwords(card_index);
  p.solari += SumGroupValue(card_index, "on_reveal", "Solari");
  p.spice += SumGroupValue(card_index, "on_reveal", "Spice");
  p.water += SumGroupValue(card_index, "on_reveal", "Water");
  const int intrigue_cards = SumGroupValue(card_index, "on_reveal", "Intrigue");
  for (int i = 0; i < intrigue_cards; ++i) DrawIntrigue(state, player);
  if (Card(card_index).name == "Guild Bankers") {
    p.spice_must_flow_discount = std::max(p.spice_must_flow_discount, 3);
  }
  if (Card(card_index).name == "Spice Hunter" &&
      CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen)) >= 2) {
    p.spice += 1;
  }
  if (Card(card_index).name == "Crysknife" &&
      CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen)) >= 2) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kFremen), 1);
  }
  if (Card(card_index).name == "Fedaykin Death Commando" &&
      CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen)) >= 2) {
    p.combat_swords += 3;
  }
  if (Card(card_index).name == "Liet Kynes") {
    p.reveal_persuasion +=
        2 * CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen));
  }
  if (Card(card_index).name == "Gun Thopter") {
    const int deploy = std::min(1, p.troops_garrison);
    p.troops_garrison -= deploy;
    p.troops_conflict += deploy;
  }
  if (Card(card_index).name == "Sardaukar Legion") {
    const int deploy = std::min(3, p.troops_garrison);
    p.troops_garrison -= deploy;
    p.troops_conflict += deploy;
  }
}

void TriggerSignetAbility(DuneImperiumState& state, int player, int recruited) {
  DunePlayerState& p = state.players_[player];
  if (IsPaul(p)) {
    DrawCardToHand(state, player);
  } else if (IsGlossu(p)) {
    const int gain = std::any_of(state.alliance_owner_.begin(),
                                 state.alliance_owner_.end(),
                                 [player](int owner) { return owner == player; })
                         ? 2
                         : 1;
    const int actual = std::min(gain, p.troops_supply);
    p.troops_supply -= actual;
    p.troops_garrison += actual;
  } else if (IsCountIlban(p)) {
    p.solari += 1;
  } else if (IsCountessAriana(p)) {
    p.water += 1;
  } else if (IsDukeLeto(p)) {
    if (p.spice > 0) {
      p.spice -= 1;
      ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
    }
  } else if (IsEarlMemnon(p)) {
    p.spice += 1;
  } else if (IsBaronVladimir(p)) {
    if (p.solari > 0) {
      p.solari -= 1;
      DrawIntrigue(state, player);
    }
  } else if (IsHelena(p)) {
    p.imperium_discount = std::max(p.imperium_discount, 1);
    if (state.imperium_row_[0] != -1) {
      p.discard.push_back(state.imperium_row_[0]);
      state.imperium_row_[0] =
          state.imperium_deck_.empty() ? -1 : state.imperium_deck_.back();
      if (!state.imperium_deck_.empty()) state.imperium_deck_.pop_back();
    }
  }
}

int ApplyCardOnPlay(DuneImperiumState& state, int player, int card_index,
                    SpaceId destination) {
  DunePlayerState& p = state.players_[player];
  int recruited = SumGroupValue(card_index, "on_play", "Troops");
  p.troops_supply = std::max(0, p.troops_supply - recruited);
  p.troops_garrison += recruited;
  p.solari += SumGroupValue(card_index, "on_play", "Solari");
  p.spice += SumGroupValue(card_index, "on_play", "Spice");
  p.water += SumGroupValue(card_index, "on_play", "Water");
  p.combat_swords += SumGroupValue(card_index, "on_play", "Swords");
  for (int i = 0; i < SumGroupValue(card_index, "on_play", "Intrigue"); ++i) {
    DrawIntrigue(state, player);
  }
  for (int i = 0; i < SumGroupValue(card_index, "on_play", "Draw card"); ++i) {
    DrawCardToHand(state, player);
  }
  ApplyInfluence(state, player, static_cast<int>(Faction::kEmperor),
                 SumGroupValue(card_index, "on_play", "Emperor bump"));
  ApplyInfluence(state, player, static_cast<int>(Faction::kSpacingGuild),
                 SumGroupValue(card_index, "on_play", "Spacing Guild bump"));
  ApplyInfluence(state, player, static_cast<int>(Faction::kBeneGesserit),
                 SumGroupValue(card_index, "on_play", "Bene Geserit bump"));
  ApplyInfluence(state, player, static_cast<int>(Faction::kFremen),
                 SumGroupValue(card_index, "on_play", "Freman bump"));
  if (HasGroupAttr(card_index, "on_play", "Gain one Influence")) {
    ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
  }
  if (HasGroupAttr(card_index, "on_play", "Lose one Influence")) {
    int faction = SelectBestFaction(state, player);
    if (state.players_[player].influence[faction] > 0) {
      ApplyInfluence(state, player, faction, -1);
    }
  }
  if (HasGroupAttr(card_index, "on_play", "Trash")) {
    TrashWorstCard(state, player);
  }

  const std::string name = Card(card_index).name;
  if (name == "Dune, The Desert Planet") {
    p.spice += 1;
  } else if (name == "Diplomacy") {
    const int gain = std::min(1, p.troops_supply);
    p.troops_supply -= gain;
    p.troops_garrison += gain;
    recruited += gain;
  } else if (name == "Reconnaissance") {
    DrawCardToHand(state, player);
  } else if (name == "Seek Allies") {
    ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
  } else if (name == "The Voice") {
    for (int opp = 0; opp < state.players_.size(); ++opp) {
      if (opp == player) continue;
      state.players_[opp].next_agent_blocked_space = kArrakeen;
    }
  } else if (name == "Duncan Idaho") {
    if (p.water > 0) {
      p.water -= 1;
      const int gain = std::min(1, p.troops_supply);
      p.troops_supply -= gain;
      p.troops_garrison += gain;
      recruited += gain;
      DrawCardToHand(state, player);
    }
  } else if (name == "Missionaria Protectiva" &&
             CountFactionCardsInPlay(p, static_cast<int>(Faction::kBeneGesserit)) >=
                 1) {
    ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
  } else if (name == "Spice Smugglers" && p.spice >= 2) {
    p.spice -= 2;
    ApplyInfluence(state, player, static_cast<int>(Faction::kSpacingGuild), 1);
    p.solari += 3;
  } else if (name == "Gene Manipulation") {
    TrashWorstCard(state, player);
    if (CountFactionCardsInPlay(p, static_cast<int>(Faction::kBeneGesserit)) >= 1) {
      p.spice += 2;
    }
  } else if (name == "Guild Administrator" || name == "Fedaykin Death Commando") {
    TrashWorstCard(state, player);
  } else if (name == "Imperial Spy") {
    if (p.intrigue.size() < 4) {
      DrawIntrigue(state, player);
    }
  } else if (name == "Crysknife") {
    p.solari += 1;
  }

  if (name == "Signet Ring") {
    TriggerSignetAbility(state, player, recruited);
  }
  return recruited;
}

void ApplyLocationEffect(DuneImperiumState& state, int player, SpaceId space,
                         int influence_multiplier, int* recruited) {
  DunePlayerState& p = state.players_[player];
  switch (space) {
    case kConspire:
      ApplyInfluence(state, player, static_cast<int>(Faction::kEmperor),
                     influence_multiplier);
      p.solari += 5;
      *recruited += 2;
      p.troops_supply = std::max(0, p.troops_supply - 2);
      p.troops_garrison += 2;
      DrawIntrigue(state, player);
      break;
    case kWealth:
      ApplyInfluence(state, player, static_cast<int>(Faction::kEmperor),
                     influence_multiplier);
      p.solari += 2;
      break;
    case kFoldspaceLocation:
      ApplyInfluence(state, player, static_cast<int>(Faction::kSpacingGuild),
                     influence_multiplier);
      p.discard.push_back(FindCardIndexByNameAndType("Foldspace", CardType::kOther));
      break;
    case kHeighliner:
      ApplyInfluence(state, player, static_cast<int>(Faction::kSpacingGuild),
                     influence_multiplier);
      p.water += 2;
      *recruited += 5;
      p.troops_supply = std::max(0, p.troops_supply - 5);
      p.troops_garrison += 5;
      break;
    case kSecrets:
      ApplyInfluence(state, player, static_cast<int>(Faction::kBeneGesserit),
                     influence_multiplier);
      DrawIntrigue(state, player);
      for (int opp = 0; opp < state.players_.size(); ++opp) {
        if (opp == player || state.players_[opp].intrigue.size() < 4) continue;
        std::uniform_int_distribution<int> dis(
            0, state.players_[opp].intrigue.size() - 1);
        const int index = dis(state.rng());
        p.intrigue.push_back(state.players_[opp].intrigue[index]);
        state.players_[opp].intrigue.erase(state.players_[opp].intrigue.begin() + index);
      }
      break;
    case kSelectiveBreeding:
      ApplyInfluence(state, player, static_cast<int>(Faction::kBeneGesserit),
                     influence_multiplier);
      TrashWorstCard(state, player);
      DrawCardToHand(state, player);
      DrawCardToHand(state, player);
      break;
    case kHardyWarriors:
      ApplyInfluence(state, player, static_cast<int>(Faction::kFremen),
                     influence_multiplier);
      *recruited += 2;
      p.troops_supply = std::max(0, p.troops_supply - 2);
      p.troops_garrison += 2;
      break;
    case kStillsuits:
      ApplyInfluence(state, player, static_cast<int>(Faction::kFremen),
                     influence_multiplier);
      p.water += 1;
      break;
    case kHighCouncil:
      p.high_council = true;
      state.high_council_seats_taken_ += 1;
      if (IsEarlMemnon(p)) {
        ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
      }
      break;
    case kMentat:
      DrawCardToHand(state, player);
      p.has_mentat = true;
      p.agents_total += 1;
      break;
    case kRallyTroops:
      *recruited += 4;
      p.troops_supply = std::max(0, p.troops_supply - 4);
      p.troops_garrison += 4;
      break;
    case kHallOfOratory:
      *recruited += 1;
      p.troops_supply = std::max(0, p.troops_supply - 1);
      p.troops_garrison += 1;
      break;
    case kSwordmaster:
      p.swordmaster = true;
      p.agents_total += 1;
      break;
    case kArrakeen:
      *recruited += 1;
      p.troops_supply = std::max(0, p.troops_supply - 1);
      p.troops_garrison += 1;
      DrawCardToHand(state, player);
      if (state.control_owner_[kControlArrakeen] != kInvalidPlayer) {
        state.players_[state.control_owner_[kControlArrakeen]].solari += 1;
      }
      break;
    case kCarthag:
      *recruited += 1;
      p.troops_supply = std::max(0, p.troops_supply - 1);
      p.troops_garrison += 1;
      DrawIntrigue(state, player);
      if (state.control_owner_[kControlCarthag] != kInvalidPlayer) {
        state.players_[state.control_owner_[kControlCarthag]].solari += 1;
      }
      break;
    case kResearchStation:
      DrawCardToHand(state, player);
      DrawCardToHand(state, player);
      DrawCardToHand(state, player);
      break;
    case kSietchTabr:
      *recruited += 1;
      p.troops_supply = std::max(0, p.troops_supply - 1);
      p.troops_garrison += 1;
      p.water += 1;
      break;
    case kGreatFlat:
      p.spice += 3 + state.maker_bonus_spice_[0];
      state.maker_bonus_spice_[0] = 0;
      if (IsCountessAriana(p) && p.spice > 0) {
        p.spice -= 1;
        DrawCardToHand(state, player);
      }
      break;
    case kHaggaBasin:
      p.spice += 2 + state.maker_bonus_spice_[1];
      state.maker_bonus_spice_[1] = 0;
      if (IsCountessAriana(p) && p.spice > 0) {
        p.spice -= 1;
        DrawCardToHand(state, player);
      }
      break;
    case kImperialBasin:
      p.spice += 1 + state.maker_bonus_spice_[2];
      state.maker_bonus_spice_[2] = 0;
      if (state.control_owner_[kControlImperialBasin] != kInvalidPlayer) {
        state.players_[state.control_owner_[kControlImperialBasin]].spice += 1;
      }
      if (IsCountessAriana(p) && p.spice > 0) {
        p.spice -= 1;
        DrawCardToHand(state, player);
      }
      break;
    case kSecureContract:
      p.solari += 3;
      break;
    case kSellMelange: {
      int spice_paid = std::min(5, p.spice);
      if (spice_paid < 2) break;
      p.spice -= spice_paid;
      p.solari += SellMelangeSolari(spice_paid);
      break;
    }
  }
}

int SpaceSolariCost(const DuneImperiumState& state, int player, SpaceId space) {
  int cost = kSpaceSpecs[space].solari_cost;
  if (cost > 0 && IsDukeLeto(state.players_[player])) {
    cost = std::max(0, cost - 1);
  }
  return cost;
}

bool CanAffordSpace(const DuneImperiumState& state, int player, SpaceId space) {
  const DunePlayerState& p = state.players_[player];
  return p.spice >= kSpaceSpecs[space].spice_cost &&
         p.water >= kSpaceSpecs[space].water_cost &&
         p.solari >= SpaceSolariCost(state, player, space);
}

bool IsSpaceAvailableToPlayer(const DuneImperiumState& state, int player,
                              int card_index, SpaceId space) {
  const DunePlayerState& p = state.players_[player];
  if (p.agents_used >= p.agents_total) return false;
  if (!CardCanGoToSpaceWithModifiers(state, player, card_index, space)) return false;
  if (state.space_occupant_[space] != kInvalidPlayer && !IsHelena(p) &&
      !p.ignore_agent_occupancy_this_turn) {
    return false;
  }
  if (p.next_agent_blocked_space == space) return false;
  if (!CanAffordSpace(state, player, space)) return false;
  if (space == kSietchTabr &&
      p.influence[static_cast<int>(Faction::kFremen)] < 2) {
    return false;
  }
  if (space == kHighCouncil &&
      (p.high_council || state.high_council_seats_taken_ >= 2)) {
    return false;
  }
  if (space == kSwordmaster && p.swordmaster) return false;
  if (space == kMentat && (p.has_mentat || AnyPlayerHasMentat(state))) return false;
  return true;
}

int ComputeCombatStrength(const DunePlayerState& player) {
  if (player.troops_conflict == 0) return 0;
  return player.troops_conflict * 2 + player.combat_swords;
}

void ApplySupportedPlotIntrigue(DuneImperiumState& state, int player,
                                int intrigue_index) {
  const int intrigue_card = state.players_[player].intrigue[intrigue_index];
  const std::string name = Card(intrigue_card).name;
  DunePlayerState& p = state.players_[player];
  MoveIntrigueToDiscard(state, player, intrigue_index);

  if (name == "Bribery") {
    SPIEL_CHECK_GE(p.solari, 2);
    p.solari -= 2;
    ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
    return;
  }
  if (name == "Bindu Suspension") {
    DrawCardsForCurrentPhase(state, player, 1);
    const int next = NextUnrevealedPlayer(state, player);
    if (next != -1) state.current_player_ = next;
    return;
  }
  if (name == "Bypass Protocol") {
    const auto candidate = SelectBypassProtocolCandidate(state);
    SPIEL_CHECK_TRUE(candidate.has_value());
    AcquireCardWithoutPayment(state, player, candidate->first, candidate->second,
                              /*to_topdeck=*/true);
    return;
  }
  if (name == "CHOAM Shares") {
    SPIEL_CHECK_GE(p.solari, 7);
    p.score += 1;
    return;
  }
  if (name == "Refocus") {
    if (!p.discard.empty()) {
      p.deck.insert(p.deck.end(), p.discard.begin(), p.discard.end());
      p.discard.clear();
      ShuffleVector(&p.deck, &state.rng());
    } else if (!p.deck.empty()) {
      ShuffleVector(&p.deck, &state.rng());
    }
    DrawCardsForCurrentPhase(state, player, 1);
    return;
  }
  if (name == "Poison Snooper") {
    if (p.deck.empty() && !p.discard.empty()) {
      p.deck = p.discard;
      p.discard.clear();
      ShuffleVector(&p.deck, &state.rng());
    }
    if (p.deck.empty()) return;
    const int top_card = p.deck.back();
    if (CardTrashPriority(top_card) <= 30) {
      p.deck.pop_back();
    } else {
      DrawCardsForCurrentPhase(state, player, 1);
    }
    return;
  }
  if (name == "Infiltrate") {
    p.ignore_agent_occupancy_this_turn = true;
    return;
  }
  if (name == "Dispatch an Envoy") {
    p.dispatch_envoy_active = true;
    return;
  }
  if (name == "Charisma") {
    if (state.phase_ == Phase::kRevealTurn) {
      p.reveal_persuasion += 2;
    } else {
      p.pending_reveal_persuasion_bonus += 2;
    }
    return;
  }
  if (name == "Calculated Hire") {
    p.has_mentat = true;
    p.agents_total += 1;
    return;
  }
  if (name == "Recruitment Mission") {
    if (state.phase_ == Phase::kRevealTurn) {
      p.reveal_persuasion += 1;
    } else {
      p.pending_reveal_persuasion_bonus += 1;
    }
    p.acquire_to_topdeck_this_reveal = true;
    return;
  }
  if (name == "Reinforcements") {
    const int troops = std::min(3, p.troops_supply);
    p.troops_supply -= troops;
    if (state.phase_ == Phase::kRevealTurn) {
      p.troops_conflict += troops;
    } else {
      p.troops_garrison += troops;
    }
    return;
  }
  if (name == "Rapid Mobilization") {
    DeployUpToLead(state, player);
    return;
  }
  if (name == "Urgent Mission") {
    const int recalled_space = ChooseRecallSpace(state, player);
    SPIEL_CHECK_NE(recalled_space, -1);
    state.space_occupant_[recalled_space] = kInvalidPlayer;
    p.agents_used = std::max(0, p.agents_used - 1);
    return;
  }
  if (name == "Double Cross") {
    const int target = StrongestOpponentWithTroops(state, player);
    if (target != -1) {
      state.players_[target].troops_conflict -= 1;
      state.players_[target].troops_supply += 1;
    }
    if (p.troops_supply > 0) {
      p.troops_supply -= 1;
      p.troops_conflict += 1;
    }
    return;
  }
  if (name == "Water Of Life") {
    DrawCardsForCurrentPhase(state, player, 3);
    return;
  }

  p.solari += SumGroupValue(intrigue_card, "on_play", "Solari");
  p.spice += SumGroupValue(intrigue_card, "on_play", "Spice");
  p.water += SumGroupValue(intrigue_card, "on_play", "Water");
  if (HasGroupAttr(intrigue_card, "on_play", "Emperor bump")) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kEmperor), 1);
  }
  if (HasGroupAttr(intrigue_card, "on_play", "Spacing Guild bump")) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kSpacingGuild), 1);
  }
  if (HasGroupAttr(intrigue_card, "on_play", "Bene Geserit bump")) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kBeneGesserit), 1);
  }
  if (HasGroupAttr(intrigue_card, "on_play", "Freman bump")) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kFremen), 1);
  }
  if (HasGroupAttr(intrigue_card, "on_play", "Gain one Influence")) {
    ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
  }
  for (int i = 0; i < SumGroupValue(intrigue_card, "on_play", "Draw card"); ++i) {
    DrawCardsForCurrentPhase(state, player, 1);
  }
}

void ApplySupportedCombatIntrigue(DuneImperiumState& state, int player,
                                  int intrigue_index) {
  const int intrigue_card = state.players_[player].intrigue[intrigue_index];
  const std::string name = Card(intrigue_card).name;
  DunePlayerState& p = state.players_[player];
  MoveIntrigueToDiscard(state, player, intrigue_index);

  if (name == "Staged Incident") {
    SPIEL_CHECK_GE(p.troops_conflict, 3);
    p.troops_conflict -= 3;
    p.troops_supply += 3;
    p.score += 1;
    return;
  }
  if (name == "Demand Respect") {
    if (DemandRespectPrefersInfluence(state, player)) {
      ApplyInfluence(state, player, SelectBestFaction(state, player), 1);
    } else {
      p.combat_swords += 2;
    }
    return;
  }

  p.combat_swords += SumGroupValue(intrigue_card, "on_play", "Swords");
}

}  // namespace

Player DuneImperiumState::CurrentPlayer() const {
  if (phase_ == Phase::kSetupChance) return kChancePlayerId;
  if (phase_ == Phase::kTerminal) return kTerminalPlayerId;
  return current_player_;
}

std::vector<std::pair<Action, double>> DuneImperiumState::ChanceOutcomes() const {
  SPIEL_CHECK_TRUE(phase_ == Phase::kSetupChance);
  return {{kSetupChanceAction, 1.0}};
}

std::string DuneImperiumState::ActionToString(Player player, Action action) const {
  if (player == kChancePlayerId) return "setup";
  if (action == kActionRevealTurn) return "Reveal";
  if (action == kActionEndReveal) return "EndReveal";
  if (action == kActionCombatPass) return "CombatPass";
  if (action >= kActionPlayAgentBase && action < kActionBuyBase) {
    const int encoded = action - kActionPlayAgentBase;
    const int hand_index = encoded / kNumBoardSpaces;
    const int space = encoded % kNumBoardSpaces;
    return absl::StrCat("PlayAgent[hand=", hand_index, ",space=",
                        kSpaceSpecs[space].name, "]");
  }
  if (action >= kActionBuyBase && action <= kBuySpiceMustFlow) {
    if (action <= kBuyImperiumRow4) {
      return absl::StrCat("BuyRow[", action - kActionBuyBase, "]");
    }
    if (action == kBuyArrakisLiaison) return "BuyArrakisLiaison";
    if (action == kBuySpiceMustFlow) return "BuySpiceMustFlow";
  }
  if (action >= kActionPlayPlotIntrigueBase &&
      action < kActionPlayPlotIntrigueBase + kMaxIntrigueCardsForEncoding) {
    const int intrigue_index = action - kActionPlayPlotIntrigueBase;
    if (intrigue_index < players_[player].intrigue.size()) {
      return absl::StrCat("PlayPlotIntrigue[idx=", intrigue_index, ",card=",
                          Card(players_[player].intrigue[intrigue_index]).name, "]");
    }
  }
  if (action >= kActionPlayCombatIntrigueBase &&
      action < kActionPlayCombatIntrigueBase + kMaxIntrigueCardsForEncoding) {
    const int intrigue_index = action - kActionPlayCombatIntrigueBase;
    if (intrigue_index < players_[player].intrigue.size()) {
      return absl::StrCat("PlayCombatIntrigue[idx=", intrigue_index, ",card=",
                          Card(players_[player].intrigue[intrigue_index]).name, "]");
    }
  }
  return absl::StrCat("a", action);
}

std::string DuneImperiumState::ToString() const {
  std::string out = absl::StrCat("Round ", round_, " Phase ",
                                 static_cast<int>(phase_), "\n");
  if (current_conflict_ != -1) {
    absl::StrAppend(&out, "Conflict: ", Card(current_conflict_).name, "\n");
  }
  absl::StrAppend(&out, "Row: ");
  for (int card : imperium_row_) {
    absl::StrAppend(&out, card == -1 ? "-" : Card(card).name, " | ");
  }
  absl::StrAppend(&out, "\n");
  for (int p = 0; p < players_.size(); ++p) {
    const DunePlayerState& player = players_[p];
    absl::StrAppend(
        &out, "P", p, " score=", player.score, " solari=", player.solari,
        " spice=", player.spice, " water=", player.water, " hand=",
        player.hand.size(), " intrigue=", player.intrigue.size(), " troops[g=",
        player.troops_garrison, ",c=", player.troops_conflict, "]",
        " agents=", player.agents_total - player.agents_used, "\n");
  }
  return out;
}

bool DuneImperiumState::IsTerminal() const { return phase_ == Phase::kTerminal; }

std::vector<double> DuneImperiumState::Returns() const {
  std::vector<double> returns(players_.size(), 0.0);
  if (!IsTerminal()) return returns;
  if (parent_game_.return_mode() == ReturnMode::kFinalVp) {
    for (int p = 0; p < players_.size(); ++p) {
      returns[p] = players_[p].score + EndgameVictoryPoints(*this, p);
    }
    return returns;
  }

  std::vector<int> ranking(players_.size());
  std::iota(ranking.begin(), ranking.end(), 0);
  std::sort(ranking.begin(), ranking.end(), [this](int lhs, int rhs) {
    const DunePlayerState& a = players_[lhs];
    const DunePlayerState& b = players_[rhs];
    const int lhs_score = a.score + EndgameVictoryPoints(*this, lhs);
    const int rhs_score = b.score + EndgameVictoryPoints(*this, rhs);
    if (lhs_score != rhs_score) return lhs_score > rhs_score;
    if (a.spice + EndgameSpiceBonus(*this, lhs) !=
        b.spice + EndgameSpiceBonus(*this, rhs)) {
      return a.spice + EndgameSpiceBonus(*this, lhs) >
             b.spice + EndgameSpiceBonus(*this, rhs);
    }
    if (a.solari != b.solari) return a.solari > b.solari;
    if (a.water != b.water) return a.water > b.water;
    if (a.troops_garrison != b.troops_garrison) {
      return a.troops_garrison > b.troops_garrison;
    }
    return lhs < rhs;
  });
  returns[ranking.front()] = 1.0;
  for (int i = 1; i < ranking.size(); ++i) returns[ranking[i]] = -1.0;
  return returns;
}

std::string DuneImperiumState::InformationStateString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, players_.size());
  std::string out = ObservationString(player);
  absl::StrAppend(&out, "\nPrivate hand: ");
  for (int card : players_[player].hand) {
    absl::StrAppend(&out, Card(card).name, ",");
  }
  absl::StrAppend(&out, "\nPrivate intrigue: ");
  for (int card : players_[player].intrigue) {
    absl::StrAppend(&out, Card(card).name, ",");
  }
  absl::StrAppend(&out, "\nLeader: ", Card(players_[player].leader).name);
  return out;
}

std::string DuneImperiumState::ObservationString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, players_.size());
  std::string out = absl::StrCat("round=", round_, " phase=", static_cast<int>(phase_),
                                 " current=", CurrentPlayer(), "\n");
  if (current_conflict_ != -1) {
    absl::StrAppend(&out, "conflict=", Card(current_conflict_).name, "\n");
  }
  absl::StrAppend(&out, "row=");
  for (int card : imperium_row_) {
    absl::StrAppend(&out, card == -1 ? "-" : Card(card).name, ",");
  }
  for (int p = 0; p < players_.size(); ++p) {
    const DunePlayerState& other = players_[p];
    absl::StrAppend(&out, "\nP", p, ":score=", other.score, ":solari=",
                    other.solari, ":spice=", other.spice, ":water=", other.water,
                    ":hand=", p == player ? other.hand.size() : -1,
                    ":intrigue=", p == player ? other.intrigue.size() : other.intrigue.size(),
                    ":garrison=", other.troops_garrison, ":conflict=",
                    other.troops_conflict);
  }
  return out;
}

void DuneImperiumState::ObservationTensor(Player player,
                                          absl::Span<float> values) const {
  SPIEL_CHECK_EQ(values.size(), kObservationTensorSize);
  std::fill(values.begin(), values.end(), 0.0f);
  values[player] = 1.0f;
  values[8 + static_cast<int>(phase_)] = 1.0f;
  int offset = 16;
  for (int p = 0; p < players_.size(); ++p) {
    const DunePlayerState& ps = players_[p];
    values[offset++] = ps.score;
    values[offset++] = ps.solari;
    values[offset++] = ps.spice;
    values[offset++] = ps.water;
    values[offset++] = ps.troops_garrison;
    values[offset++] = ps.troops_conflict;
    values[offset++] = ps.hand.size();
    values[offset++] = ps.intrigue.size();
    for (int faction = 0; faction < kNumFactions; ++faction) {
      values[offset++] = ps.influence[faction];
    }
  }
  for (int slot = 0; slot < kImperiumRowSize && offset < values.size(); ++slot) {
    const int card = imperium_row_[slot];
    if (card != -1) values[offset + slot] = static_cast<float>(card + 1);
  }
  offset += kImperiumRowSize;
  for (int card : players_[player].hand) {
    if (offset + card < values.size()) values[offset + card] = 1.0f;
  }
}

std::unique_ptr<State> DuneImperiumState::Clone() const {
  return std::unique_ptr<State>(new DuneImperiumState(*this));
}

namespace {

int NextPlayerCyclic(const DuneImperiumState& state, int player) {
  return (player + 1) % state.players_.size();
}

int NextUnrevealedPlayer(const DuneImperiumState& state, int player) {
  int next = player;
  for (int i = 0; i < state.players_.size(); ++i) {
    next = NextPlayerCyclic(state, next);
    if (!state.players_[next].revealed) return next;
  }
  return -1;
}

void DiscardRoundCards(DunePlayerState* player) {
  player->discard.insert(player->discard.end(), player->played_agent_cards.begin(),
                         player->played_agent_cards.end());
  player->discard.insert(player->discard.end(), player->revealed_cards.begin(),
                         player->revealed_cards.end());
  player->played_agent_cards.clear();
  player->revealed_cards.clear();
}

}  // namespace

std::vector<Action> DuneImperiumState::LegalActions() const {
  if (phase_ == Phase::kSetupChance) return {kSetupChanceAction};
  if (phase_ == Phase::kTerminal) return {};

  std::vector<Action> actions;
  const DunePlayerState& player = players_[current_player_];
  if (phase_ == Phase::kCombatIntrigue) {
    for (int intrigue_index = 0;
         intrigue_index < player.intrigue.size() &&
         intrigue_index < kMaxIntrigueCardsForEncoding;
         ++intrigue_index) {
      if (IsSupportedCombatIntrigue(*this, current_player_,
                                    player.intrigue[intrigue_index])) {
        actions.push_back(kActionPlayCombatIntrigueBase + intrigue_index);
      }
    }
    actions.push_back(kActionCombatPass);
    std::sort(actions.begin(), actions.end());
    return actions;
  }
  if (phase_ == Phase::kRevealTurn) {
    for (int slot = 0; slot < kImperiumRowSize; ++slot) {
      const int card = imperium_row_[slot];
      if (card == -1) continue;
      int cost = ManualPersuasionCost(card) - player.imperium_discount;
      if (cost <= player.reveal_persuasion) {
        actions.push_back(kActionBuyBase + slot);
      }
    }
    const int liaison = FindCardIndexByNameAndType("Arrakis Liaison", CardType::kOther);
    if (player.reveal_persuasion >= ManualPersuasionCost(liaison)) {
      actions.push_back(kBuyArrakisLiaison);
    }
    const int spice_must_flow =
        FindCardIndexByNameAndType("The Spice Must Flow", CardType::kOther);
    if (player.reveal_persuasion >=
        ManualPersuasionCost(spice_must_flow) - player.spice_must_flow_discount) {
      actions.push_back(kBuySpiceMustFlow);
    }
    for (int intrigue_index = 0;
         intrigue_index < player.intrigue.size() &&
         intrigue_index < kMaxIntrigueCardsForEncoding;
         ++intrigue_index) {
      if (IsSupportedPlotIntrigue(*this, current_player_,
                                  player.intrigue[intrigue_index])) {
        actions.push_back(kActionPlayPlotIntrigueBase + intrigue_index);
      }
    }
    actions.push_back(kActionEndReveal);
    std::sort(actions.begin(), actions.end());
    return actions;
  }

  SPIEL_CHECK_TRUE(phase_ == Phase::kPlayerTurns);
  actions.push_back(kActionRevealTurn);
  for (int intrigue_index = 0;
       intrigue_index < player.intrigue.size() &&
       intrigue_index < kMaxIntrigueCardsForEncoding;
       ++intrigue_index) {
    if (IsSupportedPlotIntrigue(*this, current_player_,
                                player.intrigue[intrigue_index])) {
      actions.push_back(kActionPlayPlotIntrigueBase + intrigue_index);
    }
  }
  for (int hand_index = 0;
       hand_index < player.hand.size() && hand_index < kMaxHandCardsForEncoding;
       ++hand_index) {
    const int card = player.hand[hand_index];
    for (int space = 0; space < kNumBoardSpaces; ++space) {
      if (IsSpaceAvailableToPlayer(*this, current_player_, card,
                                   static_cast<SpaceId>(space))) {
        actions.push_back(kActionPlayAgentBase + hand_index * kNumBoardSpaces + space);
      }
    }
  }
  std::sort(actions.begin(), actions.end());
  return actions;
}

std::string DuneImperiumState::Serialize() const {
  json j;
  j["phase"] = static_cast<int>(phase_);
  j["round"] = round_;
  j["first_player"] = first_player_;
  j["current_player"] = current_player_;
  j["current_conflict"] = current_conflict_;
  j["current_conflict_control_space"] = current_conflict_control_space_;
  j["high_council_seats_taken"] = high_council_seats_taken_;
  j["rng_state"] = SerializeRng(rng_);
  j["imperium_row"] = imperium_row_;
  j["alliance_owner"] = alliance_owner_;
  j["control_owner"] = control_owner_;
  j["maker_bonus_spice"] = maker_bonus_spice_;
  j["space_occupant"] = space_occupant_;
  j["imperium_deck"] = imperium_deck_;
  j["intrigue_deck"] = intrigue_deck_;
  j["intrigue_discard"] = intrigue_discard_;
  j["conflict_deck"] = conflict_deck_;
  j["players"] = json::array();
  for (const DunePlayerState& p : players_) {
    j["players"].push_back(
        {{"leader", p.leader},
         {"score", p.score},
         {"solari", p.solari},
         {"spice", p.spice},
         {"water", p.water},
         {"influence", p.influence},
         {"influence_vp_awarded", p.influence_vp_awarded},
         {"controls", p.controls},
         {"deck", p.deck},
         {"discard", p.discard},
         {"hand", p.hand},
         {"intrigue", p.intrigue},
         {"played_agent_cards", p.played_agent_cards},
         {"revealed_cards", p.revealed_cards},
         {"hidden_factions", p.hidden_factions},
         {"troops_supply", p.troops_supply},
         {"troops_garrison", p.troops_garrison},
         {"troops_conflict", p.troops_conflict},
         {"combat_swords", p.combat_swords},
         {"reveal_persuasion", p.reveal_persuasion},
         {"pending_reveal_persuasion_bonus", p.pending_reveal_persuasion_bonus},
         {"spice_must_flow_discount", p.spice_must_flow_discount},
         {"imperium_discount", p.imperium_discount},
         {"next_agent_blocked_space", p.next_agent_blocked_space},
         {"agents_total", p.agents_total},
         {"agents_used", p.agents_used},
         {"acquire_to_topdeck_this_reveal", p.acquire_to_topdeck_this_reveal},
         {"dispatch_envoy_active", p.dispatch_envoy_active},
         {"high_council", p.high_council},
         {"ignore_agent_occupancy_this_turn", p.ignore_agent_occupancy_this_turn},
         {"swordmaster", p.swordmaster},
         {"has_mentat", p.has_mentat},
         {"revealed", p.revealed},
         {"baron_bonus_revealed", p.baron_bonus_revealed},
         {"guaranteed_mentat_next_round", p.guaranteed_mentat_next_round}});
  }
  return j.dump();
}

std::unique_ptr<State> DuneImperiumGame::DeserializeState(
    const std::string& str) const {
  json j = json::parse(str);
  auto state = std::make_unique<DuneImperiumState>(shared_from_this());
  state->phase_ = static_cast<Phase>(j.at("phase").get<int>());
  state->round_ = j.at("round").get<int>();
  state->first_player_ = j.at("first_player").get<int>();
  state->current_player_ = j.at("current_player").get<int>();
  state->current_conflict_ = j.at("current_conflict").get<int>();
  state->current_conflict_control_space_ =
      j.at("current_conflict_control_space").get<int>();
  state->high_council_seats_taken_ = j.at("high_council_seats_taken").get<int>();
  DeserializeRng(j.at("rng_state").get_ref<const std::string&>(), &state->rng_);
  state->imperium_row_ = j.at("imperium_row").get<std::array<int, kImperiumRowSize>>();
  state->alliance_owner_ =
      j.at("alliance_owner").get<std::array<int, kNumFactions>>();
  state->control_owner_ =
      j.at("control_owner").get<std::array<int, kNumControlSpaces>>();
  state->maker_bonus_spice_ = j.at("maker_bonus_spice").get<std::array<int, 3>>();
  state->space_occupant_ =
      j.at("space_occupant").get<std::array<int, kNumBoardSpaces>>();
  state->imperium_deck_ = j.at("imperium_deck").get<std::vector<int>>();
  state->intrigue_deck_ = j.at("intrigue_deck").get<std::vector<int>>();
  state->intrigue_discard_ = j.at("intrigue_discard").get<std::vector<int>>();
  state->conflict_deck_ = j.at("conflict_deck").get<std::vector<int>>();
  state->players_.clear();
  for (const json& entry : j.at("players")) {
    DunePlayerState p;
    p.leader = entry.at("leader").get<int>();
    p.score = entry.at("score").get<int>();
    p.solari = entry.at("solari").get<int>();
    p.spice = entry.at("spice").get<int>();
    p.water = entry.at("water").get<int>();
    p.influence = entry.at("influence").get<std::array<int, kNumFactions>>();
    p.influence_vp_awarded =
        entry.at("influence_vp_awarded").get<std::array<bool, kNumFactions>>();
    p.controls = entry.at("controls").get<std::array<bool, kNumControlSpaces>>();
    p.deck = entry.at("deck").get<std::vector<int>>();
    p.discard = entry.at("discard").get<std::vector<int>>();
    p.hand = entry.at("hand").get<std::vector<int>>();
    p.intrigue = entry.at("intrigue").get<std::vector<int>>();
    p.played_agent_cards = entry.at("played_agent_cards").get<std::vector<int>>();
    p.revealed_cards = entry.at("revealed_cards").get<std::vector<int>>();
    p.hidden_factions = entry.at("hidden_factions").get<std::array<int, 2>>();
    p.troops_supply = entry.at("troops_supply").get<int>();
    p.troops_garrison = entry.at("troops_garrison").get<int>();
    p.troops_conflict = entry.at("troops_conflict").get<int>();
    p.combat_swords = entry.at("combat_swords").get<int>();
    p.reveal_persuasion = entry.at("reveal_persuasion").get<int>();
    p.pending_reveal_persuasion_bonus =
        entry.at("pending_reveal_persuasion_bonus").get<int>();
    p.spice_must_flow_discount = entry.at("spice_must_flow_discount").get<int>();
    p.imperium_discount = entry.at("imperium_discount").get<int>();
    p.next_agent_blocked_space = entry.at("next_agent_blocked_space").get<int>();
    p.agents_total = entry.at("agents_total").get<int>();
    p.agents_used = entry.at("agents_used").get<int>();
    p.acquire_to_topdeck_this_reveal =
        entry.at("acquire_to_topdeck_this_reveal").get<bool>();
    p.dispatch_envoy_active = entry.at("dispatch_envoy_active").get<bool>();
    p.high_council = entry.at("high_council").get<bool>();
    p.ignore_agent_occupancy_this_turn =
        entry.at("ignore_agent_occupancy_this_turn").get<bool>();
    p.swordmaster = entry.at("swordmaster").get<bool>();
    p.has_mentat = entry.at("has_mentat").get<bool>();
    p.revealed = entry.at("revealed").get<bool>();
    p.baron_bonus_revealed = entry.at("baron_bonus_revealed").get<bool>();
    p.guaranteed_mentat_next_round =
        entry.at("guaranteed_mentat_next_round").get<bool>();
    state->players_.push_back(std::move(p));
  }
  return state;
}

namespace {

void AddStartingDeck(DuneImperiumState& state, int player) {
  for (const CardCopies& copies : GetStartingDeckTemplate()) {
    for (int i = 0; i < copies.copies; ++i) {
      state.players_[player].deck.push_back(copies.card_index);
    }
  }
  ShuffleVector(&state.players_[player].deck, &state.rng());
}

}  // namespace

void DuneImperiumState::ApplySetupChance() {
  players_.assign(parent_game_.players(), {});
  first_player_ = std::uniform_int_distribution<int>(0, players_.size() - 1)(
      rng_);
  imperium_deck_ = GetBaseImperiumDeck();
  intrigue_deck_ = GetBaseIntrigueDeck();
  ShuffleVector(&imperium_deck_, &rng_);
  ShuffleVector(&intrigue_deck_, &rng_);

  std::vector<int> tier1 = GetBaseConflictTier(ConflictTier::kI);
  std::vector<int> tier2 = GetBaseConflictTier(ConflictTier::kII);
  std::vector<int> tier3 = GetBaseConflictTier(ConflictTier::kIII);
  ShuffleVector(&tier1, &rng_);
  ShuffleVector(&tier2, &rng_);
  ShuffleVector(&tier3, &rng_);
  conflict_deck_.clear();
  conflict_deck_.push_back(tier1.front());
  for (int i = 0; i < 5; ++i) conflict_deck_.push_back(tier2[i]);
  for (int i = 0; i < tier3.size(); ++i) conflict_deck_.push_back(tier3[i]);
  std::reverse(conflict_deck_.begin(), conflict_deck_.end());

  for (int p = 0; p < players_.size(); ++p) {
    DunePlayerState& player = players_[p];
    player.leader = parent_game_.leader_for_player(p);
    player.score = players_.size() == 4 ? 1 : 0;
    player.water = 1;
    player.solari = 0;
    player.spice = 0;
    player.influence.fill(0);
    player.influence_vp_awarded.fill(false);
    player.controls.fill(false);
    player.hidden_factions = {{-1, -1}};
    AddStartingDeck(*this, p);
    if (IsGlossu(player)) {
      player.spice += 1;
      player.solari += 1;
    } else if (IsBaronVladimir(player)) {
      std::array<int, 4> factions{{0, 1, 2, 3}};
      std::shuffle(factions.begin(), factions.end(), rng_);
      player.hidden_factions = {{factions[0], factions[1]}};
    }
  }
  for (int slot = 0; slot < kImperiumRowSize; ++slot) {
    imperium_row_[slot] = imperium_deck_.back();
    imperium_deck_.pop_back();
  }
  round_ = 1;
  StartRound();
}

void DuneImperiumState::StartRound() {
  space_occupant_.fill(kInvalidPlayer);
  high_council_seats_taken_ = 0;
  for (const DunePlayerState& p : players_) {
    if (p.high_council) ++high_council_seats_taken_;
  }
  current_conflict_ = conflict_deck_.back();
  conflict_deck_.pop_back();
  current_conflict_control_space_ = ControlSpaceForName(Card(current_conflict_).name);
  for (int p = 0; p < players_.size(); ++p) {
    DunePlayerState& player = players_[p];
    player.revealed = false;
    player.agents_total = player.swordmaster ? 3 : 2;
    if (player.guaranteed_mentat_next_round) {
      player.has_mentat = true;
      player.guaranteed_mentat_next_round = false;
    }
    if (player.has_mentat) player.agents_total += 1;
    player.agents_used = 0;
    player.reveal_persuasion = 0;
    player.pending_reveal_persuasion_bonus = 0;
    player.combat_swords = 0;
    player.spice_must_flow_discount = 0;
    player.imperium_discount = 0;
    player.next_agent_blocked_space = -1;
    player.acquire_to_topdeck_this_reveal = false;
    player.dispatch_envoy_active = false;
    player.ignore_agent_occupancy_this_turn = false;
    DrawCardsToHand(*this, p, 5);
    if (current_conflict_control_space_ != -1 &&
        control_owner_[current_conflict_control_space_] == p &&
        player.troops_supply > 0) {
      player.troops_supply -= 1;
      player.troops_conflict += 1;
    }
  }
  current_player_ = first_player_;
  phase_ = Phase::kPlayerTurns;
}

void DuneImperiumState::BeginRevealTurn(int player) {
  DunePlayerState& p = players_[player];
  p.revealed = true;
  p.reveal_persuasion = 0;
  p.combat_swords = 0;
  p.revealed_cards = p.hand;
  p.hand.clear();
  for (int card : p.revealed_cards) {
    ApplyRevealEffects(*this, player, card);
  }
  if (p.high_council) p.reveal_persuasion += 2;
  if (space_occupant_[kHallOfOratory] == player) p.reveal_persuasion += 1;
  p.reveal_persuasion += p.pending_reveal_persuasion_bonus;
  p.pending_reveal_persuasion_bonus = 0;
  p.dispatch_envoy_active = false;
  phase_ = Phase::kRevealTurn;
  current_player_ = player;
}

void DuneImperiumState::EndRevealTurn(int player) {
  players_[player].spice_must_flow_discount = 0;
  players_[player].imperium_discount = 0;
  players_[player].acquire_to_topdeck_this_reveal = false;
  players_[player].dispatch_envoy_active = false;
  players_[player].ignore_agent_occupancy_this_turn = false;
  const int next = NextUnrevealedPlayer(*this, player);
  if (next == -1) {
    EnterCombatPhase();
  } else {
    phase_ = Phase::kPlayerTurns;
    current_player_ = next;
  }
}

void DuneImperiumState::ResolveConflict() {
  std::vector<int> order(players_.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [this](int lhs, int rhs) {
    const int lhs_strength = ComputeCombatStrength(players_[lhs]);
    const int rhs_strength = ComputeCombatStrength(players_[rhs]);
    if (lhs_strength != rhs_strength) return lhs_strength > rhs_strength;
    const int lhs_distance =
        (lhs - first_player_ + players_.size()) % players_.size();
    const int rhs_distance =
        (rhs - first_player_ + players_.size()) % players_.size();
    return lhs_distance < rhs_distance;
  });
  const int top_strength =
      order.empty() ? 0 : ComputeCombatStrength(players_[order.front()]);
  bool unique_conflict_winner = top_strength > 0;
  if (unique_conflict_winner) {
    for (int i = 1; i < order.size(); ++i) {
      if (ComputeCombatStrength(players_[order[i]]) == top_strength) {
        unique_conflict_winner = false;
        break;
      }
    }
  }
  const std::array<ConflictReward, 3> rewards = ConflictRewardsFor(current_conflict_);
  for (int place = 0; place < 3 && place < order.size(); ++place) {
    const int player = order[place];
    if (ComputeCombatStrength(players_[player]) == 0) continue;
    const ConflictReward& reward = rewards[place];
    players_[player].score += reward.vp;
    players_[player].solari += reward.solari;
    players_[player].spice += reward.spice;
    players_[player].water += reward.water;
    for (int i = 0; i < reward.intrigue; ++i) DrawIntrigue(*this, player);
    ApplyInfluence(*this, player, static_cast<int>(Faction::kEmperor),
                   reward.emperor_influence);
    ApplyInfluence(*this, player, static_cast<int>(Faction::kSpacingGuild),
                   reward.guild_influence);
    ApplyInfluence(*this, player, static_cast<int>(Faction::kBeneGesserit),
                   reward.bene_influence);
    ApplyInfluence(*this, player, static_cast<int>(Faction::kFremen),
                   reward.fremen_influence);
    for (int i = 0; i < reward.any_faction_influence; ++i) {
      ApplyInfluence(*this, player, SelectBestFaction(*this, player), 1);
    }
    if (reward.choose_two_factions > 0) {
      const auto factions = SelectTwoBestFactions(*this, player);
      ApplyInfluence(*this, player, factions[0], 1);
      ApplyInfluence(*this, player, factions[1], 1);
    }
    if (reward.control_space != -1) {
      ApplyControl(*this, player, reward.control_space);
    }
    if (reward.trash_card) TrashWorstCard(*this, player);
    if (reward.guaranteed_mentat) {
      players_[player].guaranteed_mentat_next_round = true;
    }
    if (place == 0 && unique_conflict_winner) {
      DunePlayerState& winner = players_[player];
      for (int intrigue_index = 0; intrigue_index < winner.intrigue.size();
           ++intrigue_index) {
        if (std::string(Card(winner.intrigue[intrigue_index]).name) !=
            "To The Victory...") {
          continue;
        }
        // This "when you win a conflict" intrigue is strictly beneficial,
        // so v1 resolves it automatically to avoid another decision phase.
        winner.spice +=
            SumGroupValue(winner.intrigue[intrigue_index], "on_play", "Spice");
        MoveIntrigueToDiscard(*this, player, intrigue_index);
        break;
      }
    }
  }
}

void DuneImperiumState::RecallAndAdvanceRound() {
  for (int maker = 0; maker < 3; ++maker) {
    const SpaceId maker_space =
        maker == 0 ? kGreatFlat : maker == 1 ? kHaggaBasin : kImperialBasin;
    if (space_occupant_[maker_space] == kInvalidPlayer) {
      maker_bonus_spice_[maker] += 1;
    }
  }
  for (DunePlayerState& player : players_) {
    player.troops_garrison += player.troops_conflict;
    player.troops_conflict = 0;
    player.has_mentat = false;
    DiscardRoundCards(&player);
  }
  first_player_ = (first_player_ + 1) % players_.size();
  const bool reached_score =
      std::any_of(players_.begin(), players_.end(),
                  [](const DunePlayerState& p) { return p.score >= 10; });
  if (reached_score || conflict_deck_.empty()) {
    phase_ = Phase::kTerminal;
    return;
  }
  ++round_;
  StartRound();
}

void DuneImperiumState::AdvanceAfterDecision() {}

void DuneImperiumState::EnterCombatPhase() {
  phase_ = Phase::kCombatIntrigue;
  combat_priority_player_ = first_player_;
  current_player_ = first_player_;
  consecutive_combat_passes_ = 0;
}

void DuneImperiumState::MoveToNextCombatPlayer() {
  combat_priority_player_ = NextPlayerCyclic(*this, combat_priority_player_);
  current_player_ = combat_priority_player_;
}

void DuneImperiumState::DoApplyAction(Action action) {
  if (phase_ == Phase::kSetupChance) {
    SPIEL_CHECK_EQ(action, kSetupChanceAction);
    ApplySetupChance();
    return;
  }

  if (phase_ == Phase::kCombatIntrigue) {
    if (action == kActionCombatPass) {
      ++consecutive_combat_passes_;
      if (consecutive_combat_passes_ >= players_.size()) {
        ResolveConflict();
        RecallAndAdvanceRound();
      } else {
        MoveToNextCombatPlayer();
      }
      return;
    }
    SPIEL_CHECK_GE(action, kActionPlayCombatIntrigueBase);
    SPIEL_CHECK_LT(action, kActionPlayCombatIntrigueBase + kMaxIntrigueCardsForEncoding);
    const int intrigue_index = action - kActionPlayCombatIntrigueBase;
    SPIEL_CHECK_LT(intrigue_index, players_[current_player_].intrigue.size());
    SPIEL_CHECK_TRUE(IsSupportedCombatIntrigue(
        *this, current_player_, players_[current_player_].intrigue[intrigue_index]));
    ApplySupportedCombatIntrigue(*this, current_player_, intrigue_index);
    consecutive_combat_passes_ = 0;
    MoveToNextCombatPlayer();
    return;
  }

  if (phase_ == Phase::kRevealTurn) {
    DunePlayerState& player = players_[current_player_];
    if (action >= kActionPlayPlotIntrigueBase &&
        action < kActionPlayPlotIntrigueBase + kMaxIntrigueCardsForEncoding) {
      const int intrigue_index = action - kActionPlayPlotIntrigueBase;
      SPIEL_CHECK_LT(intrigue_index, player.intrigue.size());
      SPIEL_CHECK_TRUE(
          IsSupportedPlotIntrigue(*this, current_player_, player.intrigue[intrigue_index]));
      ApplySupportedPlotIntrigue(*this, current_player_, intrigue_index);
      return;
    }
    if (action == kActionEndReveal) {
      EndRevealTurn(current_player_);
      return;
    }
    if (action >= kActionBuyBase && action <= kBuySpiceMustFlow) {
      int card_index = -1;
      bool from_row = false;
      int row_slot = -1;
      int cost = 0;
      if (action <= kBuyImperiumRow4) {
        row_slot = action - kActionBuyBase;
        card_index = imperium_row_[row_slot];
        from_row = true;
        cost = std::max(0, ManualPersuasionCost(card_index) - player.imperium_discount);
        player.imperium_discount = 0;
      } else if (action == kBuyArrakisLiaison) {
        card_index = FindCardIndexByNameAndType("Arrakis Liaison", CardType::kOther);
        cost = ManualPersuasionCost(card_index);
      } else if (action == kBuySpiceMustFlow) {
        card_index =
            FindCardIndexByNameAndType("The Spice Must Flow", CardType::kOther);
        cost = std::max(0, ManualPersuasionCost(card_index) -
                               player.spice_must_flow_discount);
      }
      SPIEL_CHECK_TRUE(card_index != -1);
      SPIEL_CHECK_GE(player.reveal_persuasion, cost);
      player.reveal_persuasion -= cost;
      if (player.acquire_to_topdeck_this_reveal) {
        player.deck.push_back(card_index);
      } else {
        player.discard.push_back(card_index);
      }
      player.score += ImmediateVpAmount(card_index);
      ApplyAcquireBonus(*this, current_player_, card_index);
      if (from_row) {
        imperium_row_[row_slot] =
            imperium_deck_.empty() ? -1 : imperium_deck_.back();
        if (!imperium_deck_.empty()) imperium_deck_.pop_back();
      }
      return;
    }
    SpielFatalError(absl::StrCat("Illegal reveal action: ", action));
  }

  SPIEL_CHECK_TRUE(phase_ == Phase::kPlayerTurns);
  if (action >= kActionPlayPlotIntrigueBase &&
      action < kActionPlayPlotIntrigueBase + kMaxIntrigueCardsForEncoding) {
    const int intrigue_index = action - kActionPlayPlotIntrigueBase;
    SPIEL_CHECK_LT(intrigue_index, players_[current_player_].intrigue.size());
    SPIEL_CHECK_TRUE(IsSupportedPlotIntrigue(
        *this, current_player_, players_[current_player_].intrigue[intrigue_index]));
    ApplySupportedPlotIntrigue(*this, current_player_, intrigue_index);
    return;
  }
  if (action == kActionRevealTurn) {
    BeginRevealTurn(current_player_);
    return;
  }

  SPIEL_CHECK_GE(action, kActionPlayAgentBase);
  SPIEL_CHECK_LT(action, kActionBuyBase);
  const int encoded = action - kActionPlayAgentBase;
  const int hand_index = encoded / kNumBoardSpaces;
  const SpaceId space = static_cast<SpaceId>(encoded % kNumBoardSpaces);
  DunePlayerState& player = players_[current_player_];
  SPIEL_CHECK_LT(hand_index, player.hand.size());
  const int card = player.hand[hand_index];
  SPIEL_CHECK_TRUE(IsSpaceAvailableToPlayer(*this, current_player_, card, space));

  int solari_cost = SpaceSolariCost(*this, current_player_, space);
  player.solari -= solari_cost;
  player.spice -= kSpaceSpecs[space].spice_cost;
  player.water -= kSpaceSpecs[space].water_cost;
  if (solari_cost > 0 && IsCountIlban(player)) {
    DrawCardToHand(*this, current_player_);
  }

  player.played_agent_cards.push_back(card);
  player.hand.erase(player.hand.begin() + hand_index);
  player.agents_used += 1;
  space_occupant_[space] = current_player_;
  player.next_agent_blocked_space = -1;
  player.dispatch_envoy_active = false;
  player.ignore_agent_occupancy_this_turn = false;

  int influence_multiplier = Card(card).name == "Power Play" ? 2 : 1;
  int recruited = ApplyCardOnPlay(*this, current_player_, card, space);
  ApplyLocationEffect(*this, current_player_, space, influence_multiplier, &recruited);

  if (kSpaceSpecs[space].combat) {
    const int extra_from_garrison = std::min(2, player.troops_garrison - recruited);
    const int deploy = std::min(player.troops_garrison, recruited + std::max(0, extra_from_garrison));
    player.troops_garrison -= deploy;
    player.troops_conflict += deploy;
    if (IsBaronVladimir(player) && !player.baron_bonus_revealed && deploy >= 4) {
      player.baron_bonus_revealed = true;
      ApplyInfluence(*this, current_player_, player.hidden_factions[0], 1);
      ApplyInfluence(*this, current_player_, player.hidden_factions[1], 1);
    }
  }

  if (player.agents_used >= player.agents_total &&
      std::none_of(player.hand.begin(), player.hand.end(), [&](int hand_card) {
        for (int s = 0; s < kNumBoardSpaces; ++s) {
          if (IsSpaceAvailableToPlayer(*this, current_player_, hand_card,
                                       static_cast<SpaceId>(s))) {
            return true;
          }
        }
        return false;
      })) {
    BeginRevealTurn(current_player_);
    return;
  }

  const int next = NextUnrevealedPlayer(*this, current_player_);
  if (next != -1) {
    current_player_ = next;
  }
}

}  // namespace dune_imperium
}  // namespace open_spiel
