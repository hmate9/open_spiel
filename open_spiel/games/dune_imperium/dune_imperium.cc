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
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/abseil-cpp/absl/hash/hash.h"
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
template <typename H>
H AbslHashValue(H h, const DunePlayerState& player) {
  return H::combine(
      std::move(h), player.leader, player.score, player.solari, player.spice,
      player.water, player.influence, player.influence_vp_awarded,
      player.controls, player.deck, player.discard, player.hand,
      player.intrigue, player.played_agent_cards, player.revealed_cards,
      player.hidden_factions, player.troops_supply, player.troops_garrison,
      player.troops_conflict, player.combat_swords, player.reveal_persuasion,
      player.pending_reveal_persuasion_bonus, player.spice_must_flow_discount,
      player.imperium_discount, player.manipulated_card,
      player.next_agent_blocked_space, player.agents_total, player.agents_used,
      player.troops_deployed_this_turn, player.acquire_to_topdeck_this_reveal,
      player.dispatch_envoy_active, player.high_council,
      player.ignore_agent_occupancy_this_turn, player.swordmaster,
      player.has_mentat, player.revealed, player.baron_bonus_revealed,
      player.guaranteed_mentat_next_round);
}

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
constexpr int kBuyManipulatedCard = kActionBuyBase + 7;
constexpr int kMaxIntrigueCardsForEncoding = 32;
constexpr int kActionPlayPlotIntrigueBase = 1500;
constexpr int kActionPlayCombatIntrigueBase =
    kActionPlayPlotIntrigueBase + kMaxIntrigueCardsForEncoding;
constexpr int kActionChooseFactionBase = 1600;
constexpr int kActionChooseFirmGripSkip = 1604;
constexpr int kActionChooseFirmGripGuild = 1605;
constexpr int kActionChooseFirmGripBene = 1606;
constexpr int kActionChooseFirmGripFremen = 1607;
constexpr int kActionChooseGuildAmbassadorInfluence = 1608;
constexpr int kActionChooseGuildAmbassadorSpice = 1609;
constexpr int kActionChooseOtherMemoryDraw = 1610;
constexpr int kActionChooseOtherMemoryDiscardBase = 1611;
constexpr int kActionChooseRowSlotBase = 1680;
constexpr int kActionChooseBypassProtocolBase = 1690;
constexpr int kActionChooseShiftingSkip = 1710;
constexpr int kActionChooseShiftingSourceBase = 1711;
constexpr int kActionChooseDemandRespectBase = 1720;
constexpr int kActionChooseTestOfHumanityDiscard = 1730;
constexpr int kActionChooseTestOfHumanityLoseTroop = 1731;
constexpr int kActionChooseBoardSpaceBase = 1740;
constexpr int kActionChooseSellMelangeBase = 1770;
constexpr int kActionChooseCombatDeployBase = 1780;
// Count-choice actions encode troop counts directly as
// `kActionChooseCombatDeployBase + count`. Reserve enough room to represent
// every physically possible troop count without colliding with modal actions.
constexpr int kMaxTroopChoiceCount = 64;
constexpr int kActionChooseModalA =
    kActionChooseCombatDeployBase + kMaxTroopChoiceCount;
constexpr int kActionChooseModalB = kActionChooseModalA + 1;
constexpr int kActionChooseModalC = kActionChooseModalA + 2;
constexpr int kActionChooseTrashSkip = kActionChooseModalA + 3;
constexpr int kActionChooseTrashHandBase = kActionChooseModalA + 4;
constexpr int kActionChooseTrashDiscardBase =
    kActionChooseTrashHandBase + kMaxHandCardsForEncoding;
constexpr int kActionChooseTrashPlayedBase =
    kActionChooseTrashDiscardBase + kMaxHandCardsForEncoding;
constexpr int kActionChooseDiscardHandBase =
    kActionChooseTrashPlayedBase + kMaxHandCardsForEncoding;
constexpr int kNumDistinctActions = 4096;

constexpr int kSetupChanceAction = 0;
constexpr int kDefaultSeed = 7;
constexpr int kAllFactionsMask = (1 << kNumFactions) - 1;
using SpaceMask = uint32_t;

constexpr SpaceMask SpaceBit(SpaceId space) {
  return static_cast<SpaceMask>(1u) << static_cast<int>(space);
}

constexpr bool kCheckResampleInvariants =
#ifdef NDEBUG
    false;
#else
    true;
#endif

enum ModalChoiceContext {
  kModalBeneGesseritSister = 1,
  kModalPoisonSnooper = 2,
  kModalDuncanIdaho = 3,
  kModalImperialSpy = 4,
  kModalSpiceSmugglers = 5,
  kModalFremenCamp = 6,
  kModalGuildAmbassadorReveal = 7,
  kModalOpulenceReveal = 8,
  kModalMasterTactician = 9,
  kModalCloakAndDaggerThird = 10,
  kModalGurneyHalleckReveal = 11,
};

enum CountChoiceContext {
  kCountScoutRetreat = 1,
  kCountChaniRetreat = 2,
  kCountGunThopterDeploy = 3,
  kCountRapidMobilization = 4,
  kCountReinforcementsDeploy = 5,
  kCountGurneyDeploy = 6,
  kCountMasterTacticianRetreat = 7,
};

enum RewardChoiceContext {
  kRewardBattleForArrakeenSecond = 1,
};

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
int ApplyCardOnPlay(DuneImperiumState& state, int player, int card_index,
                    SpaceId destination);
void ApplyLocationEffect(DuneImperiumState& state, int player, SpaceId space,
                         int source_card, int influence_multiplier,
                         int* recruited);
int ComputeCombatStrength(const DunePlayerState& player);
int NextPlayerCyclic(const DuneImperiumState& state, int player);
int NextUnrevealedPlayer(const DuneImperiumState& state, int player);
bool HasAnyRemainingAgentPlacement(const DuneImperiumState& state, int player);
bool IsPaul(const DunePlayerState& player);
bool IsBaronVladimir(const DunePlayerState& player);
bool IsSpaceAvailableToPlayer(const DuneImperiumState& state, int player,
                              int card_index, SpaceId space);
void CompleteAgentAction(DuneImperiumState& state, int player, int card_index,
                         SpaceId space);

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

std::string CanonicalizeLeaderToken(absl::string_view text) {
  std::string lowered = Lower(text);
  std::string out;
  out.reserve(lowered.size());
  bool last_was_separator = false;
  for (char c : lowered) {
    if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
      out.push_back(c);
      last_was_separator = false;
    } else if (!out.empty() && !last_was_separator) {
      out.push_back('-');
      last_was_separator = true;
    }
  }
  while (!out.empty() && out.back() == '-') {
    out.pop_back();
  }
  constexpr char kPrefix[] = "dune-imperium-";
  if (out.rfind(kPrefix, 0) == 0) {
    out.erase(0, sizeof(kPrefix) - 1);
  }
  return out;
}

int TotalAgentsAtSpace(const DuneImperiumState& state, SpaceId space) {
  return std::accumulate(state.space_agent_counts_[space].begin(),
                         state.space_agent_counts_[space].end(), 0);
}

int PlayerAgentsAtSpace(const DuneImperiumState& state, int player, SpaceId space) {
  return state.space_agent_counts_[space][player];
}

bool HasEnemyAgentAtSpace(const DuneImperiumState& state, int player, SpaceId space) {
  for (int p = 0; p < state.players_.size(); ++p) {
    if (p != player && state.space_agent_counts_[space][p] > 0) return true;
  }
  return false;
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
  static const auto* lookup = []() {
    auto* table = new std::unordered_map<std::string, int>();
    const BaseGameManifest& manifest = Manifest();
    table->reserve(manifest.cards.size());
    for (int i = 0; i < manifest.cards.size(); ++i) {
      table->emplace(
          absl::StrCat(static_cast<int>(manifest.cards[i].type), ":",
                       manifest.cards[i].name),
          i);
    }
    return table;
  }();
  const auto it = lookup->find(absl::StrCat(static_cast<int>(type), ":", name));
  if (it != lookup->end()) return it->second;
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

bool IsLandsraadSpace(SpaceId space) {
  return kSpaceSpecs[space].group == SpaceGroup::kLandsraad;
}

bool IsHelenaOpenSpace(SpaceId space) {
  const SpaceGroup group = kSpaceSpecs[space].group;
  return group == SpaceGroup::kLandsraad || group == SpaceGroup::kCity;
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

bool HasPendingDecision(const DuneImperiumState& state) {
  return state.pending_decision_ != PendingDecisionType::kNone;
}

template <typename T>
void ShuffleWithSampler(std::vector<T>* items,
                        const std::function<double()>& rng) {
  for (int i = items->size() - 1; i > 0; --i) {
    int j = std::min(i, static_cast<int>(rng() * (i + 1)));
    std::swap((*items)[i], (*items)[j]);
  }
}

int RelativeSeat(const DuneImperiumState& state, int viewer, int player) {
  if (player == kInvalidPlayer) return -1;
  return (player - viewer + state.players_.size()) % state.players_.size();
}

int AbsoluteSeat(const DuneImperiumState& state, int viewer, int relative) {
  return (viewer + relative) % state.players_.size();
}

std::vector<int> SortedCards(std::vector<int> cards) {
  std::sort(cards.begin(), cards.end());
  return cards;
}

struct DuneObservedPlayerView {
  int relative_seat;
  const DunePlayerState* player;
};

template <typename H>
H AbslHashValue(H h, const DuneObservedPlayerView& view) {
  const DunePlayerState& player = *view.player;
  h = H::combine(
      std::move(h), view.relative_seat, player.leader, player.score,
      player.solari, player.spice, player.water, player.troops_supply,
      player.troops_garrison, player.troops_conflict, player.combat_swords,
      player.reveal_persuasion, player.spice_must_flow_discount,
      player.imperium_discount, player.manipulated_card,
      player.next_agent_blocked_space, player.agents_total, player.agents_used,
      player.hand.size(), player.intrigue.size(), player.deck.size(),
      player.discard.size(), player.influence, player.influence_vp_awarded,
      player.controls, player.acquire_to_topdeck_this_reveal,
      player.dispatch_envoy_active, player.high_council,
      player.ignore_agent_occupancy_this_turn, player.swordmaster,
      player.has_mentat, player.revealed, player.baron_bonus_revealed,
      player.guaranteed_mentat_next_round, player.played_agent_cards,
      player.revealed_cards);
  const bool reveals_hidden_factions =
      player.baron_bonus_revealed && player.hidden_factions[0] != -1 &&
      player.hidden_factions[1] != -1;
  h = H::combine(std::move(h), reveals_hidden_factions);
  if (reveals_hidden_factions) {
    h = H::combine(std::move(h), player.hidden_factions);
  }
  return h;
}

struct DuneObservationKeyView {
  const DuneImperiumState* state;
  int player;
};

template <typename H>
H AbslHashValue(H h, const DuneObservationKeyView& view) {
  const DuneImperiumState& state = *view.state;
  const int player = view.player;
  const int relative_current =
      state.current_player_ >= 0
          ? RelativeSeat(state, player, state.current_player_)
          : state.current_player_;
  h = H::combine(
      std::move(h), state.players_.size(), state.round_,
      static_cast<int>(state.phase_), relative_current,
      RelativeSeat(state, player, state.first_player_),
      static_cast<int>(state.pending_decision_),
      static_cast<int>(state.pending_continuation_), state.continuation_arg_,
      state.pending_arg0_, state.pending_arg1_, state.reveal_resolution_index_,
      state.current_conflict_, state.current_conflict_control_space_,
      state.high_council_seats_taken_, state.imperium_deck_.size(),
      state.intrigue_deck_.size(), state.conflict_deck_.size(),
      state.imperium_row_);
  std::array<int, kNumFactions> relative_alliance{};
  for (int faction = 0; faction < kNumFactions; ++faction) {
    relative_alliance[faction] =
        RelativeSeat(state, player, state.alliance_owner_[faction]);
  }
  std::array<int, kNumControlSpaces> relative_control{};
  for (int control = 0; control < kNumControlSpaces; ++control) {
    relative_control[control] =
        RelativeSeat(state, player, state.control_owner_[control]);
  }
  h = H::combine(std::move(h), relative_alliance, relative_control,
                 state.maker_bonus_spice_, state.intrigue_discard_);
  for (int space = 0; space < kNumBoardSpaces; ++space) {
    for (int rel = 0; rel < state.players_.size(); ++rel) {
      h = H::combine(std::move(h),
                     state.space_agent_counts_[space]
                                             [AbsoluteSeat(state, player, rel)]);
    }
  }
  for (int rel = 0; rel < state.players_.size(); ++rel) {
    const int actual = AbsoluteSeat(state, player, rel);
    h = H::combine(std::move(h),
                   DuneObservedPlayerView{rel, &state.players_[actual]});
  }
  return h;
}

struct DuneInformationKeyView {
  const DuneImperiumState* state;
  int player;
};

template <typename H>
H AbslHashValue(H h, const DuneInformationKeyView& view) {
  const DuneImperiumState& state = *view.state;
  const DunePlayerState& player = state.players_[view.player];
  std::vector<int> sorted_deck = player.deck;
  bool has_known_top_card = false;
  int top_card = -1;
  if (IsPaul(player) && !sorted_deck.empty()) {
    has_known_top_card = true;
    top_card = sorted_deck.back();
    sorted_deck.pop_back();
  }
  std::sort(sorted_deck.begin(), sorted_deck.end());
  h = H::combine(std::move(h), DuneObservationKeyView{&state, view.player},
                 player.hand, player.intrigue, player.discard, sorted_deck,
                 has_known_top_card, top_card);
  const bool reveals_hidden_factions =
      IsBaronVladimir(player) && player.hidden_factions[0] != -1 &&
      player.hidden_factions[1] != -1;
  h = H::combine(std::move(h), reveals_hidden_factions);
  if (reveals_hidden_factions) {
    h = H::combine(std::move(h), player.hidden_factions);
  }
  return h;
}

template <typename T, size_t N>
void AppendArray(std::string* out, absl::string_view label,
                 const std::array<T, N>& values) {
  absl::StrAppend(out, label, "=");
  for (int i = 0; i < N; ++i) {
    if (i > 0) absl::StrAppend(out, ",");
    absl::StrAppend(out, values[i]);
  }
}

void AppendVector(std::string* out, absl::string_view label,
                  const std::vector<int>& values) {
  absl::StrAppend(out, label, "=");
  for (int i = 0; i < values.size(); ++i) {
    if (i > 0) absl::StrAppend(out, ",");
    absl::StrAppend(out, values[i]);
  }
}

void AppendFlags(std::string* out, const DunePlayerState& player) {
  absl::StrAppend(out, "flags=",
                  player.acquire_to_topdeck_this_reveal ? "1" : "0",
                  player.dispatch_envoy_active ? "1" : "0",
                  player.high_council ? "1" : "0",
                  player.ignore_agent_occupancy_this_turn ? "1" : "0",
                  player.swordmaster ? "1" : "0",
                  player.has_mentat ? "1" : "0",
                  player.revealed ? "1" : "0",
                  player.baron_bonus_revealed ? "1" : "0",
                  player.guaranteed_mentat_next_round ? "1" : "0");
}

template <typename T, size_t N>
void AppendDenseArray(std::string* out, const std::array<T, N>& values) {
  for (int i = 0; i < N; ++i) {
    if (i > 0) out->push_back(',');
    absl::StrAppend(out, values[i]);
  }
}

template <size_t N>
void AppendDenseBoolArray(std::string* out, const std::array<bool, N>& values) {
  for (int i = 0; i < N; ++i) {
    if (i > 0) out->push_back(',');
    out->push_back(values[i] ? '1' : '0');
  }
}

void AppendDenseVector(std::string* out, const std::vector<int>& values) {
  for (int i = 0; i < values.size(); ++i) {
    if (i > 0) out->push_back(',');
    absl::StrAppend(out, values[i]);
  }
}

void AppendDenseFlags(std::string* out, const DunePlayerState& player) {
  out->push_back(player.acquire_to_topdeck_this_reveal ? '1' : '0');
  out->push_back(player.dispatch_envoy_active ? '1' : '0');
  out->push_back(player.high_council ? '1' : '0');
  out->push_back(player.ignore_agent_occupancy_this_turn ? '1' : '0');
  out->push_back(player.swordmaster ? '1' : '0');
  out->push_back(player.has_mentat ? '1' : '0');
  out->push_back(player.revealed ? '1' : '0');
  out->push_back(player.baron_bonus_revealed ? '1' : '0');
  out->push_back(player.guaranteed_mentat_next_round ? '1' : '0');
}

int TrashableCardCount(const DunePlayerState& player) {
  return static_cast<int>(player.hand.size() + player.discard.size() +
                          player.played_agent_cards.size());
}

int PackFactionChoiceData(int influence_amount, int remaining_choices) {
  return influence_amount + 16 * remaining_choices;
}

int UnpackFactionChoiceAmount(int packed) { return packed % 16; }

int UnpackFactionChoiceRemaining(int packed) { return packed / 16; }

void SetPendingDecision(DuneImperiumState& state, PendingDecisionType decision,
                        PendingContinuation continuation, int arg0 = 0,
                        int arg1 = 0) {
  state.pending_decision_ = decision;
  state.pending_continuation_ = continuation;
  state.continuation_arg_ = 0;
  state.pending_arg0_ = arg0;
  state.pending_arg1_ = arg1;
}

void ClearPendingDecision(DuneImperiumState& state) {
  state.pending_decision_ = PendingDecisionType::kNone;
  state.pending_continuation_ = PendingContinuation::kNone;
  state.continuation_arg_ = 0;
  state.pending_arg0_ = 0;
  state.pending_arg1_ = 0;
}

void EnqueueDecision(DuneImperiumState& state, int player,
                     PendingDecisionType decision,
                     PendingContinuation continuation, int arg0 = 0,
                     int arg1 = 0) {
  state.queued_decisions_.push_back({player, static_cast<int>(decision),
                                     static_cast<int>(continuation), arg0,
                                     arg1});
}

bool StartNextQueuedDecision(DuneImperiumState& state) {
  if (state.queued_decisions_.empty()) return false;
  const std::array<int, 5> item = state.queued_decisions_.front();
  state.queued_decisions_.erase(state.queued_decisions_.begin());
  state.current_player_ = item[0];
  SetPendingDecision(state, static_cast<PendingDecisionType>(item[1]),
                     static_cast<PendingContinuation>(item[2]), item[3],
                     item[4]);
  return true;
}

bool HasFactionAlliance(const DuneImperiumState& state, int player, int faction) {
  return state.alliance_owner_[faction] == player;
}

bool HasAnyAlliance(const DuneImperiumState& state, int player) {
  return std::any_of(state.alliance_owner_.begin(), state.alliance_owner_.end(),
                     [player](int owner) { return owner == player; });
}

int CountTracksAtOrAbove(const DunePlayerState& player, int threshold) {
  return std::count_if(player.influence.begin(), player.influence.end(),
                       [threshold](int influence) { return influence >= threshold; });
}

constexpr int SpaceGroupBit(SpaceGroup group) {
  return 1 << static_cast<int>(group);
}

constexpr int FactionBit(int faction) { return 1 << faction; }

bool IsHelena(const DunePlayerState& player);
bool AnyPlayerHasMentat(const DuneImperiumState& state);
bool CanAffordSpace(const DuneImperiumState& state, int player, SpaceId space);

SpaceMask FactionBoardSpaceMask() {
  static const SpaceMask mask = []() {
    SpaceMask value = 0;
    for (int space = 0; space < kNumBoardSpaces; ++space) {
      if (IsFactionSpace(kSpaceSpecs[space].group)) {
        value |= SpaceBit(static_cast<SpaceId>(space));
      }
    }
    return value;
  }();
  return mask;
}

SpaceMask CardBoardSpaceMask(int card_index) {
  static const std::vector<SpaceMask> masks = []() {
    std::vector<SpaceMask> result(Manifest().cards.size(), 0);
    for (int card = 0; card < Manifest().cards.size(); ++card) {
      SpaceMask mask = 0;
      for (int space = 0; space < kNumBoardSpaces; ++space) {
        const SpaceId space_id = static_cast<SpaceId>(space);
        if ((Card(card).space_group_mask &
             SpaceGroupBit(kSpaceSpecs[space_id].group)) != 0) {
          mask |= SpaceBit(space_id);
        }
      }
      result[card] = mask;
    }
    return result;
  }();
  return masks[card_index];
}

bool HasRuntimeEffectFlag(int card_index, RuntimeEffectFlags flag) {
  return (Card(card_index).runtime_effect_flags & flag) != 0;
}

bool HasSpecialRule(int card_index, CardSpecialRule special_rule) {
  return Card(card_index).special_rule == special_rule;
}

bool CardHasFactionTag(int card_index, int faction) {
  return (Card(card_index).faction_mask & FactionBit(faction)) != 0;
}

int BaseMakerSpice(SpaceId space) {
  switch (space) {
    case kGreatFlat:
      return 3;
    case kHaggaBasin:
      return 2;
    case kImperialBasin:
      return 1;
    default:
      return 0;
  }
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
  if (HasSpecialRule(card_index, CardSpecialRule::kFoldspace) &&
      Card(card_index).type == CardType::kOther) {
    return 0;
  }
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

bool CardCanGoToSpace(int card_index, SpaceId space) {
  return (CardBoardSpaceMask(card_index) & SpaceBit(space)) != 0;
}

bool CardCanGoToSpaceWithModifiers(const DuneImperiumState& state, int player,
                                   int card_index, SpaceId space) {
  if (CardCanGoToSpace(card_index, space)) return true;
  if (!state.players_[player].dispatch_envoy_active) return false;
  return IsFactionSpace(kSpaceSpecs[space].group);
}

bool HasMovableAgent(const DuneImperiumState& state, int player) {
  for (int space = 0; space < kNumBoardSpaces; ++space) {
    if (PlayerAgentsAtSpace(state, player, static_cast<SpaceId>(space)) > 0) {
      return true;
    }
  }
  return false;
}

SpaceMask AvailableSpaceMaskForPlayer(const DuneImperiumState& state, int player) {
  const DunePlayerState& p = state.players_[player];
  const bool mentat_unavailable = p.has_mentat || AnyPlayerHasMentat(state);
  SpaceMask mask = 0;
  for (int space = 0; space < kNumBoardSpaces; ++space) {
    const SpaceId space_id = static_cast<SpaceId>(space);
    if (p.next_agent_blocked_space == space_id) continue;
    if (PlayerAgentsAtSpace(state, player, space_id) > 0) continue;
    const bool ignore_occupancy =
        p.ignore_agent_occupancy_this_turn || (IsHelena(p) && IsHelenaOpenSpace(space_id));
    if (HasEnemyAgentAtSpace(state, player, space_id) && !ignore_occupancy) continue;
    if (!CanAffordSpace(state, player, space_id)) continue;
    if (space_id == kSietchTabr &&
        p.influence[static_cast<int>(Faction::kFremen)] < 2) {
      continue;
    }
    if (space_id == kHighCouncil &&
        (p.high_council || state.high_council_seats_taken_ >= 2)) {
      continue;
    }
    if (space_id == kSwordmaster && p.swordmaster) continue;
    if (space_id == kMentat && mentat_unavailable) continue;
    mask |= SpaceBit(space_id);
  }
  return mask;
}

SpaceMask PlayableSpaceMaskForCard(const DuneImperiumState& state, int player,
                                   int card_index,
                                   SpaceMask available_space_mask) {
  const DunePlayerState& p = state.players_[player];
  const bool is_kwisatz =
      HasSpecialRule(card_index, CardSpecialRule::kKwisatzHaderach);
  if (p.agents_used >= p.agents_total && !is_kwisatz) return 0;
  if (is_kwisatz && !HasMovableAgent(state, player)) return 0;
  SpaceMask card_mask = CardBoardSpaceMask(card_index);
  if (p.dispatch_envoy_active) card_mask |= FactionBoardSpaceMask();
  return available_space_mask & card_mask;
}

int ManualRevealPersuasion(int card_index) {
  const std::string name = Card(card_index).name;
  if (name == "Convincing Argument") return 2;
  if (name == "Diplomacy") return 1;
  if (name == "Dune, The Desert Planet") return 1;
  if (name == "Seek Allies") return 1;
  if (name == "Arrakis Liaison") return 2;
  if (name == "The Spice Must Flow") return 1;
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
  const std::string canonical_value = CanonicalizeLeaderToken(value);
  return CanonicalizeLeaderToken(card.name) == canonical_value ||
         CanonicalizeLeaderToken(card.slug) == canonical_value;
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
    return {first, Reward(0, 1, 1, 0, 0), Reward()};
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
    return {first, Reward(), Reward(0, 1, 0, 2, 0)};
  }
  if (name == "Grand Vision") {
    auto first = Reward(0, 1, 0, 0, 0);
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

struct AcquireCandidate {
  int card_index = -1;
  std::optional<int> row_slot;
  bool manipulated = false;
  bool to_topdeck = false;
  int spice_cost = 0;
};

struct BypassChoice {
  int action_code = -1;
  AcquireCandidate candidate;
};

std::vector<BypassChoice> BypassProtocolChoices(const DuneImperiumState& state,
                                                int player) {
  std::vector<BypassChoice> choices;
  auto maybe_add = [&](int action_code, int card_index,
                       std::optional<int> row_slot, bool manipulated,
                       bool to_topdeck, int spice_cost) {
    if (card_index == -1) return;
    if (HasSpecialRule(card_index, CardSpecialRule::kFoldspace)) return;
    const int max_cost = to_topdeck ? 5 : 3;
    if (ManualPersuasionCost(card_index) > max_cost) return;
    if (spice_cost > state.players_[player].spice) return;
    choices.push_back({action_code,
                       AcquireCandidate{card_index, row_slot, manipulated,
                                        to_topdeck, spice_cost}});
  };

  for (int slot = 0; slot < kImperiumRowSize; ++slot) {
    maybe_add(kActionChooseBypassProtocolBase + slot, state.imperium_row_[slot],
              slot, /*manipulated=*/false, /*to_topdeck=*/false,
              /*spice_cost=*/0);
    maybe_add(kActionChooseBypassProtocolBase + 5 + slot,
              state.imperium_row_[slot], slot, /*manipulated=*/false,
              /*to_topdeck=*/true, /*spice_cost=*/2);
  }
  const int liaison =
      FindCardIndexByNameAndType("Arrakis Liaison", CardType::kOther);
  maybe_add(kActionChooseBypassProtocolBase + 10, liaison, std::nullopt,
            /*manipulated=*/false, /*to_topdeck=*/false, /*spice_cost=*/0);
  maybe_add(kActionChooseBypassProtocolBase + 11, liaison, std::nullopt,
            /*manipulated=*/false, /*to_topdeck=*/true, /*spice_cost=*/2);
  if (state.players_[player].manipulated_card != -1) {
    maybe_add(kActionChooseBypassProtocolBase + 12,
              state.players_[player].manipulated_card, std::nullopt,
              /*manipulated=*/true, /*to_topdeck=*/false, /*spice_cost=*/0);
    maybe_add(kActionChooseBypassProtocolBase + 13,
              state.players_[player].manipulated_card, std::nullopt,
              /*manipulated=*/true, /*to_topdeck=*/true, /*spice_cost=*/2);
  }
  return choices;
}

bool HasBypassProtocolChoice(const DuneImperiumState& state, int player) {
  return !BypassProtocolChoices(state, player).empty();
}

bool HasManipulatableRowSlot(const DuneImperiumState& state) {
  for (int slot = 0; slot < kImperiumRowSize; ++slot) {
    if (state.imperium_row_[slot] != -1) return true;
  }
  return false;
}

bool HasRecallableAgent(const DuneImperiumState& state, int player) {
  for (int space = 0; space < kNumBoardSpaces; ++space) {
    if (PlayerAgentsAtSpace(state, player, static_cast<SpaceId>(space)) > 0) {
      return true;
    }
  }
  return false;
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
  for (auto& counts : space_agent_counts_) counts.fill(0);
}

DuneImperiumState::DuneImperiumState(const DuneImperiumState& other)
    : State(other),
      parent_game_(other.parent_game_),
      phase_(other.phase_),
      round_(other.round_),
      first_player_(other.first_player_),
      current_player_(other.current_player_),
      combat_priority_player_(other.combat_priority_player_),
      consecutive_combat_passes_(other.consecutive_combat_passes_),
      pending_decision_(other.pending_decision_),
      pending_continuation_(other.pending_continuation_),
      continuation_arg_(other.continuation_arg_),
      pending_arg0_(other.pending_arg0_),
      pending_arg1_(other.pending_arg1_),
      reveal_resolution_index_(other.reveal_resolution_index_),
      current_conflict_(other.current_conflict_),
      current_conflict_control_space_(other.current_conflict_control_space_),
      most_recent_reveal_player_(other.most_recent_reveal_player_),
      high_council_seats_taken_(other.high_council_seats_taken_),
      imperium_row_(other.imperium_row_),
      alliance_owner_(other.alliance_owner_),
      control_owner_(other.control_owner_),
      maker_bonus_spice_(other.maker_bonus_spice_),
      space_agent_counts_(other.space_agent_counts_),
      imperium_deck_(other.imperium_deck_),
      intrigue_deck_(other.intrigue_deck_),
      intrigue_discard_(other.intrigue_discard_),
      conflict_deck_(other.conflict_deck_),
      queued_decisions_(other.queued_decisions_),
      players_(other.players_),
      rng_(other.rng_),
      observation_hash_cache_valid_(other.observation_hash_cache_valid_),
      observation_hash_cache_(other.observation_hash_cache_),
      information_state_hash_cache_valid_(
          other.information_state_hash_cache_valid_),
      information_state_hash_cache_(other.information_state_hash_cache_) {}

void DuneImperiumState::InvalidateCachedViews() const {
  legal_actions_cache_valid_ = false;
  legal_actions_cache_.clear();
  observation_cache_valid_.fill(false);
  observation_hash_cache_valid_.fill(false);
  information_state_cache_valid_.fill(false);
  information_state_hash_cache_valid_.fill(false);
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
  auto matches = [faction](int card) { return CardHasFactionTag(card, faction); };
  for (int card : player.played_agent_cards) {
    if (matches(card)) ++count;
  }
  for (int card : player.revealed_cards) {
    if (matches(card)) ++count;
  }
  return count;
}

void HandleTrashedCard(DuneImperiumState& state, int player, int card_index) {
  if (HasSpecialRule(card_index, CardSpecialRule::kAssassinationMission)) {
    state.players_[player].solari += 4;
  }
}

void TrashCardFromZone(DuneImperiumState& state, int player, int zone, int index) {
  DunePlayerState& p = state.players_[player];
  int card_index = -1;
  if (zone == 0) {
    card_index = p.hand[index];
    p.hand.erase(p.hand.begin() + index);
  } else if (zone == 1) {
    card_index = p.discard[index];
    p.discard.erase(p.discard.begin() + index);
  } else {
    card_index = p.played_agent_cards[index];
    p.played_agent_cards.erase(p.played_agent_cards.begin() + index);
  }
  HandleTrashedCard(state, player, card_index);
}

void RetreatTroopsToGarrison(DuneImperiumState& state, int player, int count) {
  DunePlayerState& p = state.players_[player];
  const int retreat = std::min(count, p.troops_conflict);
  p.troops_conflict -= retreat;
  p.troops_garrison += retreat;
}

int CountSpiceMustFlowForEndgame(const DunePlayerState& player) {
  const int spice_must_flow =
      FindCardIndexByNameAndType("The Spice Must Flow", CardType::kOther);
  auto count_zone = [spice_must_flow](const std::vector<int>& zone) {
    return std::count(zone.begin(), zone.end(), spice_must_flow);
  };
  return count_zone(player.deck) + count_zone(player.discard);
}

bool FactionAllowed(int mask, int faction) { return (mask & (1 << faction)) != 0; }

int MaskWithoutFaction(int mask, int faction) { return mask & ~(1 << faction); }

int TrailingFactionMask(const DuneImperiumState& state, int player) {
  int mask = 0;
  for (int faction = 0; faction < kNumFactions; ++faction) {
    for (int opp = 0; opp < state.players_.size(); ++opp) {
      if (opp == player) continue;
      if (state.players_[opp].influence[faction] >
          state.players_[player].influence[faction]) {
        mask |= 1 << faction;
        break;
      }
    }
  }
  return mask;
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
      const int tracks = CountTracksAtOrAbove(p, 3);
      if (tracks >= 4) {
        bonus_vp += 2;
      } else if (tracks >= 3) {
        bonus_vp += 1;
      }
    } else if (name == "Corner The Marker" || name == "Corner The Market") {
      const int own_count = CountSpiceMustFlowForEndgame(p);
      if (own_count >= 2) bonus_vp += 1;
      bool beats_everyone = true;
      for (int opp = 0; opp < state.players_.size(); ++opp) {
        if (opp == player) continue;
        if (CountSpiceMustFlowForEndgame(state.players_[opp]) >= own_count) {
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

int NextOpponentWithHand(const DuneImperiumState& state, int actor,
                         int start_after) {
  int current = start_after;
  for (int checked = 0; checked < state.players_.size() - 1; ++checked) {
    current = (current + 1) % state.players_.size();
    if (current == actor) break;
    if (!state.players_[current].hand.empty()) return current;
  }
  return -1;
}

void MaybeRevealBaronBonus(DuneImperiumState& state, int player) {
  DunePlayerState& p = state.players_[player];
  if (!IsBaronVladimir(p) || p.baron_bonus_revealed ||
      p.hidden_factions[0] == -1 || p.hidden_factions[1] == -1 ||
      p.troops_deployed_this_turn < 4) {
    return;
  }
  p.baron_bonus_revealed = true;
  ApplyInfluence(state, player, p.hidden_factions[0], 1);
  ApplyInfluence(state, player, p.hidden_factions[1], 1);
}

void RecordTroopDeployment(DuneImperiumState& state, int player, int count) {
  if (count <= 0) return;
  state.players_[player].troops_deployed_this_turn += count;
  MaybeRevealBaronBonus(state, player);
}

int NextTestOfHumanityChooser(const DuneImperiumState& state, int actor,
                              int start_after) {
  int current = start_after;
  for (int checked = 0; checked < state.players_.size() - 1; ++checked) {
    current = (current + 1) % state.players_.size();
    if (current == actor) break;
    const DunePlayerState& opponent = state.players_[current];
    if (!opponent.hand.empty() || opponent.troops_conflict > 0) return current;
  }
  return -1;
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
      name == "Windfall" || name == "Water Of Life" ||
      name == "The Sleeper Must Awaken";
  if (!supported) return false;
  if (name == "Bindu Suspension") {
    return state.phase_ == Phase::kPlayerTurns &&
           NextUnrevealedPlayer(state, player) != -1;
  }
  if (name == "Bribery") return state.players_[player].solari >= 2;
  if (name == "Bypass Protocol") {
    return HasBypassProtocolChoice(state, player);
  }
  if (name == "CHOAM Shares") return state.players_[player].solari >= 7;
  if (name == "Councilor's Dispensation") return state.players_[player].high_council;
  if (name == "Calculated Hire") {
    return state.players_[player].spice >= 1 &&
           !state.players_[player].has_mentat &&
           TotalAgentsAtSpace(state, kMentat) == 0 &&
           !AnyPlayerHasMentat(state);
  }
  if (name == "Dispatch an Envoy") {
    return state.phase_ == Phase::kPlayerTurns &&
           !state.players_[player].dispatch_envoy_active &&
           !state.players_[player].hand.empty();
  }
  if (name == "Double Cross") {
    return state.players_[player].solari >= 1 &&
           StrongestOpponentWithTroops(state, player) != -1;
  }
  if (name == "Infiltrate") return state.phase_ == Phase::kPlayerTurns;
  if (name == "Rapid Mobilization") return state.players_[player].troops_garrison > 0;
  if (name == "Reinforcements") {
    return state.players_[player].solari >= 3 && state.players_[player].troops_supply > 0;
  }
  if (name == "Urgent Mission") {
    return state.phase_ == Phase::kPlayerTurns && HasRecallableAgent(state, player);
  }
  if (name == "Water Of Life") {
    return state.players_[player].water >= 1 && state.players_[player].spice >= 1;
  }
  if (name == "The Sleeper Must Awaken") return state.players_[player].spice >= 4;
  return true;
}

bool IsSupportedCombatIntrigue(const DuneImperiumState& state, int player,
                               int card_index) {
  const std::string name = Card(card_index).name;
  if (!IsCombatIntrigue(name)) return false;
  if (name == "Demand Respect") return false;
  if (state.players_[player].troops_conflict == 0) return false;
  if (name == "Allied Armada") {
    return HasAnyAlliance(state, player) && state.players_[player].spice >= 2;
  }
  if (name == "Private Army") return state.players_[player].spice >= 2;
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
    SetPendingDecision(state, PendingDecisionType::kChooseFactionInfluence,
                       PendingContinuation::kNone, kAllFactionsMask,
                       PackFactionChoiceData(/*influence_amount=*/1,
                                            /*remaining_choices=*/1));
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
  const std::string name = Card(card_index).name;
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
  if (name == "Guild Bankers") {
    p.spice_must_flow_discount = std::max(p.spice_must_flow_discount, 3);
  }
  if (name == "Bene Gesserit Sister") {
    p.reveal_persuasion -= 2;
    p.combat_swords -= 2;
    SetPendingDecision(state, PendingDecisionType::kModalChoice,
                       PendingContinuation::kContinueRevealResolution,
                       kModalBeneGesseritSister);
    return;
  }
  if (HasSpecialRule(card_index, CardSpecialRule::kFoldspace) &&
      Card(card_index).type == CardType::kOther) {
    DrawCardToReveal(state, player);
  }
  if (name == "Spice Hunter" &&
      CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen)) >= 2) {
    p.spice += 1;
  }
  if (name == "Crysknife" &&
      CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen)) >= 2) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kFremen), 1);
  }
  if (name == "Fedaykin Death Commando" &&
      CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen)) >= 2) {
    p.combat_swords += 3;
  }
  if (name == "Liet Kynes") {
    p.reveal_persuasion +=
        2 * CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen));
  }
  if (name == "Scout") {
    if (p.troops_conflict > 0) {
      SetPendingDecision(state, PendingDecisionType::kCountChoice,
                         PendingContinuation::kContinueRevealResolution,
                         kCountScoutRetreat, std::min(2, p.troops_conflict));
      return;
    }
  }
  if (name == "Chani") {
    if (p.troops_conflict > 0) {
      SetPendingDecision(state, PendingDecisionType::kCountChoice,
                         PendingContinuation::kContinueRevealResolution,
                         kCountChaniRetreat, p.troops_conflict);
      return;
    }
  }
  if (name == "Sietch Reverend Mother" &&
      CountFactionCardsInPlay(p, static_cast<int>(Faction::kFremen)) < 2) {
    p.reveal_persuasion -= 3;
    p.spice -= 1;
  }
  if (name == "Smuggler's Thopter" &&
      p.influence[static_cast<int>(Faction::kSpacingGuild)] >= 2) {
    DrawCardToReveal(state, player);
    DrawCardToReveal(state, player);
  }
  if (name == "Worm Riders") {
    p.combat_swords -= 6;
    if (p.influence[static_cast<int>(Faction::kFremen)] >= 2) {
      p.combat_swords += 4;
      if (HasFactionAlliance(state, player, static_cast<int>(Faction::kFremen))) {
        p.combat_swords += 2;
      }
    }
  }
  if (name == "Firm Grip" &&
      HasFactionAlliance(state, player, static_cast<int>(Faction::kEmperor))) {
    p.reveal_persuasion += 4;
  }
  if (name == "Guild Ambassador" &&
      HasFactionAlliance(state, player, static_cast<int>(Faction::kSpacingGuild)) &&
      p.spice >= 3) {
    SetPendingDecision(state, PendingDecisionType::kModalChoice,
                       PendingContinuation::kContinueRevealResolution,
                       kModalGuildAmbassadorReveal);
    return;
  }
  if (name == "Gurney Halleck" && p.solari >= 3 && p.troops_supply > 0) {
    SetPendingDecision(state, PendingDecisionType::kModalChoice,
                       PendingContinuation::kContinueRevealResolution,
                       kModalGurneyHalleckReveal);
    return;
  }
  if (name == "Opulence" && p.solari >= 6) {
    SetPendingDecision(state, PendingDecisionType::kModalChoice,
                       PendingContinuation::kContinueRevealResolution,
                       kModalOpulenceReveal);
    return;
  }
  if (name == "Gun Thopter") {
    if (p.troops_garrison > 0) {
      SetPendingDecision(state, PendingDecisionType::kCountChoice,
                         PendingContinuation::kContinueRevealResolution,
                         kCountGunThopterDeploy, 1);
      return;
    }
  }
  if (name == "Sardaukar Legion") {
    const int deploy = std::min(3, p.troops_garrison);
    p.troops_garrison -= deploy;
    p.troops_conflict += deploy;
    RecordTroopDeployment(state, player, deploy);
  }
}

void TriggerSignetAbility(DuneImperiumState& state, int player, int recruited) {
  DunePlayerState& p = state.players_[player];
  if (IsPaul(p)) {
    DrawCardToHand(state, player);
  } else if (IsGlossu(p)) {
    const int gain = HasAnyAlliance(state, player) ? 2 : 1;
    const int actual = std::min(gain, p.troops_supply);
    p.troops_supply -= actual;
    p.troops_garrison += actual;
  } else if (IsCountIlban(p)) {
    p.solari += 1;
  } else if (IsCountessAriana(p)) {
    p.water += 1;
  } else if (IsDukeLeto(p)) {
    const int mask = TrailingFactionMask(state, player);
    if (p.spice > 0 && mask != 0) {
      p.spice -= 1;
      SetPendingDecision(state, PendingDecisionType::kChooseFactionInfluence,
                         PendingContinuation::kFinishAgentAction, mask,
                         PackFactionChoiceData(/*influence_amount=*/1,
                                              /*remaining_choices=*/1));
      return;
    }
  } else if (IsEarlMemnon(p)) {
    p.spice += 1;
  } else if (IsBaronVladimir(p)) {
    if (p.solari > 0) {
      p.solari -= 1;
      DrawIntrigue(state, player);
    }
  } else if (IsHelena(p)) {
    if (HasManipulatableRowSlot(state)) {
      SetPendingDecision(state, PendingDecisionType::kHelenaManipulateRow,
                         PendingContinuation::kFinishAgentAction);
    }
  }
}

int ApplyCardOnPlay(DuneImperiumState& state, int player, int card_index,
                    SpaceId destination) {
  DunePlayerState& p = state.players_[player];
  const std::string name = Card(card_index).name;
  int recruited = SumGroupValue(card_index, "on_play", "Troops");
  int solari_gain = SumGroupValue(card_index, "on_play", "Solari");
  int spice_gain = SumGroupValue(card_index, "on_play", "Spice");
  int water_gain = SumGroupValue(card_index, "on_play", "Water");
  int intrigue_gain = SumGroupValue(card_index, "on_play", "Intrigue");
  int draw_cards = SumGroupValue(card_index, "on_play", "Draw card");
  int emperor_bump = HasRuntimeEffectFlag(card_index, kEffectEmperorBump) ? 1 : 0;
  int guild_bump =
      HasRuntimeEffectFlag(card_index, kEffectSpacingGuildBump) ? 1 : 0;
  int bene_bump =
      HasRuntimeEffectFlag(card_index, kEffectBeneGesseritBump) ? 1 : 0;
  int fremen_bump = HasRuntimeEffectFlag(card_index, kEffectFremenBump) ? 1 : 0;
  const bool gain_one_influence =
      HasRuntimeEffectFlag(card_index, kEffectGainOneInfluence);
  bool trash_self = false;

  if (name == "Imperial Spy") intrigue_gain = 0;
  if (name == "Other Memory") draw_cards = 0;
  if (name == "Duncan Idaho") {
    recruited = 0;
    draw_cards = 0;
  }
  if (name == "Missionaria Protectiva") {
    // This card only grants influence with another Bene Gesserit card in play.
    // The flattened manifest exposes the effect as unconditional, so override it.
    emperor_bump = guild_bump = bene_bump = fremen_bump = 0;
  }
  if (name == "Gene Manipulation") spice_gain = 0;
  if (name == "Spice Smugglers") {
    solari_gain = 0;
    guild_bump = 0;
  }
  if (name == "Smuggler's Thopter" &&
      p.influence[static_cast<int>(Faction::kSpacingGuild)] < 2) {
    draw_cards = 0;
  }
  if (name == "Fremen Camp") recruited = 0;
  if (name == "Firm Grip") {
    guild_bump = 0;
    bene_bump = 0;
    fremen_bump = 0;
  }
  if (name == "Guild Ambassador") {
    spice_gain = 0;
    guild_bump = 0;
  }

  p.troops_supply = std::max(0, p.troops_supply - recruited);
  p.troops_garrison += recruited;
  p.solari += solari_gain;
  p.spice += spice_gain;
  p.water += water_gain;
  p.combat_swords += SumGroupValue(card_index, "on_play", "Swords");
  for (int i = 0; i < intrigue_gain; ++i) {
    DrawIntrigue(state, player);
  }
  for (int i = 0; i < draw_cards; ++i) {
    DrawCardToHand(state, player);
  }
  ApplyInfluence(state, player, static_cast<int>(Faction::kEmperor), emperor_bump);
  ApplyInfluence(state, player, static_cast<int>(Faction::kSpacingGuild), guild_bump);
  ApplyInfluence(state, player, static_cast<int>(Faction::kBeneGesserit), bene_bump);
  ApplyInfluence(state, player, static_cast<int>(Faction::kFremen), fremen_bump);
  if (gain_one_influence && name != "Shifting Allegiances" &&
      name != "Power Play" && name != "Missionaria Protectiva") {
    SetPendingDecision(state, PendingDecisionType::kChooseFactionInfluence,
                       PendingContinuation::kFinishAgentAction, kAllFactionsMask,
                       PackFactionChoiceData(/*influence_amount=*/1,
                                            /*remaining_choices=*/1));
    return recruited;
  }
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
    trash_self = true;
  } else if (name == "The Voice") {
    SetPendingDecision(state, PendingDecisionType::kTheVoiceSpace,
                       PendingContinuation::kFinishAgentAction);
  } else if (name == "Duncan Idaho") {
    if (p.water > 0) {
      SetPendingDecision(state, PendingDecisionType::kModalChoice,
                         PendingContinuation::kFinishAgentActionWithCombatDeploy,
                         kModalDuncanIdaho);
    }
  } else if (name == "Missionaria Protectiva" &&
             CountFactionCardsInPlay(p, static_cast<int>(Faction::kBeneGesserit)) >= 2) {
    SetPendingDecision(state, PendingDecisionType::kChooseFactionInfluence,
                       PendingContinuation::kFinishAgentAction, kAllFactionsMask,
                       PackFactionChoiceData(/*influence_amount=*/1,
                                            /*remaining_choices=*/1));
  } else if (name == "Test of Humanity") {
    const int chooser = NextTestOfHumanityChooser(state, player, player);
    if (chooser != -1) {
      SetPendingDecision(state, PendingDecisionType::kTestOfHumanity,
                         PendingContinuation::kFinishAgentAction, player);
      state.current_player_ = chooser;
    }
  } else if (name == "Spice Smugglers" && p.spice >= 2) {
    SetPendingDecision(state, PendingDecisionType::kModalChoice,
                       PendingContinuation::kFinishAgentActionWithCombatDeploy,
                       kModalSpiceSmugglers);
  } else if (name == "Gene Manipulation") {
    SetPendingDecision(state, PendingDecisionType::kChooseTrashCard,
                       PendingContinuation::kFinishAgentActionWithCombatDeploy,
                       /*optional=*/1, /*effect=*/1);
  } else if (name == "Guild Administrator" || name == "Fedaykin Death Commando") {
    SetPendingDecision(state, PendingDecisionType::kChooseTrashCard,
                       PendingContinuation::kFinishAgentActionWithCombatDeploy,
                       /*optional=*/1, /*effect=*/0);
  } else if (name == "Imperial Spy") {
    if (p.intrigue.size() < 4 && !p.played_agent_cards.empty() &&
        p.played_agent_cards.back() == card_index) {
      SetPendingDecision(state, PendingDecisionType::kModalChoice,
                         PendingContinuation::kFinishAgentAction,
                         kModalImperialSpy);
    }
  } else if (name == "Gun Thopter") {
    for (int opp = 0; opp < state.players_.size(); ++opp) {
      if (opp == player || state.players_[opp].troops_garrison == 0) continue;
      state.players_[opp].troops_garrison -= 1;
      state.players_[opp].troops_supply += 1;
    }
  } else if (name == "Crysknife") {
    p.solari += 1;
  } else if (name == "Sietch Reverend Mother") {
    SetPendingDecision(state, PendingDecisionType::kChooseTrashCard,
                       PendingContinuation::kFinishAgentActionWithCombatDeploy,
                       /*optional=*/1, /*effect=*/0);
  } else if (name == "Shifting Allegiances") {
    if (p.spice >= 2 &&
        std::any_of(p.influence.begin(), p.influence.end(),
                    [](int influence) { return influence > 0; })) {
      SetPendingDecision(state, PendingDecisionType::kShiftingAllegiancesSource,
                         PendingContinuation::kFinishAgentAction);
    }
  } else if (name == "Firm Grip") {
    if (p.solari >= 2) {
      SetPendingDecision(state, PendingDecisionType::kFirmGrip,
                         PendingContinuation::kFinishAgentAction);
    }
  } else if (name == "Guild Ambassador") {
    SetPendingDecision(state, PendingDecisionType::kGuildAmbassador,
                       PendingContinuation::kFinishAgentAction);
  } else if (name == "Reverend Mother Mohiam" &&
             CountFactionCardsInPlay(p, static_cast<int>(Faction::kBeneGesserit)) >= 2) {
    const int chooser = NextOpponentWithHand(state, player, player);
    if (chooser != -1) {
      SetPendingDecision(state, PendingDecisionType::kChooseDiscardCard,
                         PendingContinuation::kFinishAgentAction, player,
                         std::min(2, static_cast<int>(state.players_[chooser].hand.size())));
      state.current_player_ = chooser;
    }
  } else if (name == "Fremen Camp") {
    if (p.spice >= 2) {
      SetPendingDecision(state, PendingDecisionType::kModalChoice,
                         PendingContinuation::kFinishAgentActionWithCombatDeploy,
                         kModalFremenCamp);
    }
  } else if (name == "Other Memory") {
    bool has_bg_discard = false;
    for (int discard_card : p.discard) {
      if (CardHasFactionTag(discard_card,
                            static_cast<int>(Faction::kBeneGesserit))) {
        has_bg_discard = true;
        break;
      }
    }
    if (has_bg_discard) {
      SetPendingDecision(state, PendingDecisionType::kOtherMemory,
                         PendingContinuation::kFinishAgentAction);
    } else {
      DrawCardToHand(state, player);
    }
  } else if (name == "Power Play") {
    trash_self = true;
  }

  if (name == "Signet Ring") {
    TriggerSignetAbility(state, player, recruited);
  }
  if (trash_self && !HasPendingDecision(state) && !p.played_agent_cards.empty() &&
      p.played_agent_cards.back() == card_index) {
    p.played_agent_cards.pop_back();
    HandleTrashedCard(state, player, card_index);
  }
  return recruited;
}

void ApplyLocationEffect(DuneImperiumState& state, int player, SpaceId space,
                         int source_card, int influence_multiplier,
                         int* recruited) {
  DunePlayerState& p = state.players_[player];
  const bool double_base_spice =
      HasSpecialRule(source_card, CardSpecialRule::kCarryall);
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
      SetPendingDecision(state, PendingDecisionType::kChooseTrashCard,
                         PendingContinuation::kFinishAgentAction,
                         /*optional=*/0, /*effect=*/2);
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
        SetPendingDecision(state, PendingDecisionType::kChooseFactionInfluence,
                           PendingContinuation::kFinishAgentAction,
                           kAllFactionsMask,
                           PackFactionChoiceData(/*influence_amount=*/1,
                                                /*remaining_choices=*/1));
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
      p.spice += BaseMakerSpice(kGreatFlat) + state.maker_bonus_spice_[0] +
                 (double_base_spice ? BaseMakerSpice(kGreatFlat) : 0);
      state.maker_bonus_spice_[0] = 0;
      if (IsCountessAriana(p) && p.spice > 0) {
        p.spice -= 1;
        DrawCardToHand(state, player);
      }
      break;
    case kHaggaBasin:
      p.spice += BaseMakerSpice(kHaggaBasin) + state.maker_bonus_spice_[1] +
                 (double_base_spice ? BaseMakerSpice(kHaggaBasin) : 0);
      state.maker_bonus_spice_[1] = 0;
      if (IsCountessAriana(p) && p.spice > 0) {
        p.spice -= 1;
        DrawCardToHand(state, player);
      }
      break;
    case kImperialBasin:
      p.spice += BaseMakerSpice(kImperialBasin) + state.maker_bonus_spice_[2] +
                 (double_base_spice ? BaseMakerSpice(kImperialBasin) : 0);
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
      if (p.spice >= 2) {
        SetPendingDecision(state, PendingDecisionType::kSellMelangeAmount,
                           PendingContinuation::kFinishAgentAction);
      }
      break;
    }
  }
}

void CompleteAgentAction(DuneImperiumState& state, int player, int card_index,
                         SpaceId space) {
  DunePlayerState& p = state.players_[player];
  state.space_agent_counts_[space][player] += 1;
  p.next_agent_blocked_space = -1;
  p.dispatch_envoy_active = false;
  p.ignore_agent_occupancy_this_turn = false;

  const int influence_multiplier =
      HasSpecialRule(card_index, CardSpecialRule::kPowerPlay) ? 2 : 1;
  int recruited = ApplyCardOnPlay(state, player, card_index, space);
  ApplyLocationEffect(state, player, space, card_index, influence_multiplier,
                      &recruited);

  if (kSpaceSpecs[space].combat) {
    if (HasPendingDecision(state)) {
      state.pending_continuation_ =
          PendingContinuation::kFinishAgentActionWithCombatDeploy;
      state.continuation_arg_ = recruited;
      return;
    }
    const int extra_from_garrison =
        std::min(2, std::max(0, p.troops_garrison - recruited));
    const int max_deploy =
        std::min(p.troops_garrison, recruited + extra_from_garrison);
    if (max_deploy > 0) {
      SetPendingDecision(state, PendingDecisionType::kCombatDeploy,
                         PendingContinuation::kFinishAgentAction, max_deploy);
      return;
    }
  }
  if (HasPendingDecision(state)) return;

  if (p.agents_used >= p.agents_total &&
      !HasAnyRemainingAgentPlacement(state, player)) {
    state.BeginRevealTurn(player);
    return;
  }

  p.troops_deployed_this_turn = 0;
  const int next = NextUnrevealedPlayer(state, player);
  if (next != -1) state.current_player_ = next;
}

int SpaceSolariCost(const DuneImperiumState& state, int player, SpaceId space) {
  int cost = kSpaceSpecs[space].solari_cost;
  if (cost > 0 && IsDukeLeto(state.players_[player]) && IsLandsraadSpace(space)) {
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
  const SpaceMask available = AvailableSpaceMaskForPlayer(state, player);
  return (PlayableSpaceMaskForCard(state, player, card_index, available) &
          SpaceBit(space)) != 0;
}

int ComputeCombatStrength(const DunePlayerState& player) {
  if (player.troops_conflict == 0) return 0;
  return player.troops_conflict * 2 + player.combat_swords;
}

double ConflictRewardHeuristicValue(const ConflictReward& reward) {
  double value = reward.vp;
  value += 0.45 * reward.intrigue;
  value += 0.22 * reward.spice;
  value += 0.18 * reward.solari;
  value += 0.28 * reward.water;
  value += 0.55 * reward.any_faction_influence;
  value += 0.55 * reward.emperor_influence;
  value += 0.55 * reward.guild_influence;
  value += 0.55 * reward.bene_influence;
  value += 0.55 * reward.fremen_influence;
  value += 0.50 * reward.choose_two_factions;
  if (reward.control_space != -1) value += 0.60;
  if (reward.trash_card) value += 0.30;
  if (reward.guaranteed_mentat) value += 0.35;
  return value;
}

double ConflictPositionHeuristic(const DuneImperiumState& state, int player) {
  if (state.current_conflict_ < 0) return 0.0;
  const std::array<ConflictReward, 3> rewards =
      ConflictRewardsFor(state.current_conflict_);
  std::array<double, 3> reward_values = {{
      ConflictRewardHeuristicValue(rewards[0]),
      ConflictRewardHeuristicValue(rewards[1]),
      ConflictRewardHeuristicValue(rewards[2]),
  }};

  std::vector<std::pair<int, int>> strengths;
  strengths.reserve(state.players_.size());
  for (int p = 0; p < state.players_.size(); ++p) {
    strengths.push_back({ComputeCombatStrength(state.players_[p]), p});
  }
  std::sort(strengths.begin(), strengths.end(),
            [](const auto& lhs, const auto& rhs) {
              if (lhs.first != rhs.first) return lhs.first > rhs.first;
              return lhs.second < rhs.second;
            });
  if (strengths.front().first == 0) return 0.0;

  std::array<double, kMaxPlayers> per_player_value{};
  int position = 0;
  for (int index = 0; index < strengths.size();) {
    int end = index + 1;
    while (end < strengths.size() && strengths[end].first == strengths[index].first) {
      ++end;
    }
    double group_value = 0.0;
    for (int offset = 0; offset < end - index; ++offset) {
      const int reward_slot = position + offset;
      group_value += reward_slot < reward_values.size() ? reward_values[reward_slot] : 0.0;
    }
    group_value /= static_cast<double>(end - index);
    for (int tied = index; tied < end; ++tied) {
      per_player_value[strengths[tied].second] = group_value;
    }
    position += end - index;
    index = end;
  }

  double phase_weight = 0.35;
  if (state.phase_ == Phase::kRevealTurn) {
    phase_weight = 0.45;
  } else if (state.phase_ == Phase::kCombatIntrigue) {
    phase_weight = 0.70;
  }
  return phase_weight * per_player_value[player];
}

double PlayerHeuristicValue(const DuneImperiumState& state, int player) {
  const DunePlayerState& p = state.players_[player];
  double value = p.score;

  value += 0.06 * p.solari;
  value += 0.08 * p.spice;
  value += 0.10 * p.water;
  value += 0.05 * p.hand.size();
  value += 0.08 * p.intrigue.size();
  value += 0.05 * p.reveal_persuasion;
  value += 0.03 * p.combat_swords;
  value += 0.04 * p.troops_garrison;
  value += 0.05 * p.troops_conflict;

  for (int faction = 0; faction < kNumFactions; ++faction) {
    const int influence = p.influence[faction];
    if (influence < 2) {
      value += 0.18 * influence;
    } else if (influence < 4) {
      value += 0.45 + 0.18 * (influence - 2);
    } else {
      value += 0.85 + 0.08 * (influence - 4);
    }
    if (state.alliance_owner_[faction] == player) value += 0.20;
  }

  for (bool controls_space : p.controls) {
    if (controls_space) value += 0.18;
  }
  if (p.high_council) value += 0.50;
  if (p.swordmaster) value += 0.70;
  if (p.has_mentat) value += 0.25;
  if (p.guaranteed_mentat_next_round) value += 0.20;
  if (p.dispatch_envoy_active) value += 0.08;
  if (p.acquire_to_topdeck_this_reveal) value += 0.10;

  value += ConflictPositionHeuristic(state, player);
  return std::clamp(value, state.GetGame()->MinUtility(), state.GetGame()->MaxUtility());
}

class DuneHeuristicEvaluator : public algorithms::Evaluator {
 public:
  std::vector<double> Evaluate(const State& state) override {
    if (state.IsTerminal()) return state.Returns();
    const auto* dune_state = dynamic_cast<const DuneImperiumState*>(&state);
    SPIEL_CHECK_TRUE(dune_state != nullptr);
    std::vector<double> values(dune_state->players_.size());
    for (int player = 0; player < dune_state->players_.size(); ++player) {
      values[player] = PlayerHeuristicValue(*dune_state, player);
    }
    return values;
  }

  ActionsAndProbs Prior(const State& state) override {
    if (state.IsChanceNode()) return state.ChanceOutcomes();
    std::vector<Action> legal_actions = state.LegalActions();
    ActionsAndProbs prior;
    prior.reserve(legal_actions.size());
    if (legal_actions.empty()) return prior;
    const double probability = 1.0 / legal_actions.size();
    for (Action action : legal_actions) {
      prior.emplace_back(action, probability);
    }
    return prior;
  }
};

void ApplySupportedPlotIntrigue(DuneImperiumState& state, int player,
                                int intrigue_index) {
  const int intrigue_card = state.players_[player].intrigue[intrigue_index];
  const std::string name = Card(intrigue_card).name;
  DunePlayerState& p = state.players_[player];
  MoveIntrigueToDiscard(state, player, intrigue_index);

  if (name == "Bribery") {
    SPIEL_CHECK_GE(p.solari, 2);
    p.solari -= 2;
    SetPendingDecision(state, PendingDecisionType::kChooseFactionInfluence,
                       PendingContinuation::kNone, kAllFactionsMask,
                       PackFactionChoiceData(/*influence_amount=*/1,
                                            /*remaining_choices=*/1));
    return;
  }
  if (name == "Bindu Suspension") {
    DrawCardsForCurrentPhase(state, player, 1);
    const int next = NextUnrevealedPlayer(state, player);
    if (next != -1) state.current_player_ = next;
    return;
  }
  if (name == "Bypass Protocol") {
    SPIEL_CHECK_TRUE(HasBypassProtocolChoice(state, player));
    SetPendingDecision(state, PendingDecisionType::kBypassProtocol,
                       PendingContinuation::kNone);
    return;
  }
  if (name == "CHOAM Shares") {
    SPIEL_CHECK_GE(p.solari, 7);
    p.solari -= 7;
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
    SetPendingDecision(state, PendingDecisionType::kModalChoice,
                       PendingContinuation::kNone, kModalPoisonSnooper);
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
    SPIEL_CHECK_GE(p.spice, 1);
    p.spice -= 1;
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
    SPIEL_CHECK_GE(p.solari, 3);
    p.solari -= 3;
    const int troops = std::min(3, p.troops_supply);
    p.troops_supply -= troops;
    p.troops_garrison += troops;
    if (state.phase_ == Phase::kRevealTurn && troops > 0) {
      SetPendingDecision(state, PendingDecisionType::kCountChoice,
                         PendingContinuation::kNone, kCountReinforcementsDeploy,
                         troops);
    }
    return;
  }
  if (name == "Rapid Mobilization") {
    if (p.troops_garrison > 0) {
      SetPendingDecision(state, PendingDecisionType::kCountChoice,
                         PendingContinuation::kNone, kCountRapidMobilization,
                         p.troops_garrison);
    }
    return;
  }
  if (name == "Urgent Mission") {
    SPIEL_CHECK_TRUE(HasRecallableAgent(state, player));
    SetPendingDecision(state, PendingDecisionType::kRecallOwnAgentSpace,
                       PendingContinuation::kNone);
    return;
  }
  if (name == "Double Cross") {
    SPIEL_CHECK_GE(p.solari, 1);
    p.solari -= 1;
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
    SPIEL_CHECK_GE(p.water, 1);
    SPIEL_CHECK_GE(p.spice, 1);
    p.water -= 1;
    p.spice -= 1;
    DrawCardsForCurrentPhase(state, player, 3);
    return;
  }
  if (name == "The Sleeper Must Awaken") {
    SPIEL_CHECK_GE(p.spice, 4);
    p.spice -= 4;
    p.score += 1;
    return;
  }

  p.solari += SumGroupValue(intrigue_card, "on_play", "Solari");
  p.spice += SumGroupValue(intrigue_card, "on_play", "Spice");
  p.water += SumGroupValue(intrigue_card, "on_play", "Water");
  if (HasRuntimeEffectFlag(intrigue_card, kEffectEmperorBump)) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kEmperor), 1);
  }
  if (HasRuntimeEffectFlag(intrigue_card, kEffectSpacingGuildBump)) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kSpacingGuild), 1);
  }
  if (HasRuntimeEffectFlag(intrigue_card, kEffectBeneGesseritBump)) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kBeneGesserit), 1);
  }
  if (HasRuntimeEffectFlag(intrigue_card, kEffectFremenBump)) {
    ApplyInfluence(state, player, static_cast<int>(Faction::kFremen), 1);
  }
  if (HasRuntimeEffectFlag(intrigue_card, kEffectGainOneInfluence)) {
    SetPendingDecision(state, PendingDecisionType::kChooseFactionInfluence,
                       PendingContinuation::kNone, kAllFactionsMask,
                       PackFactionChoiceData(/*influence_amount=*/1,
                                            /*remaining_choices=*/1));
    return;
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

  if (name == "Allied Armada") {
    SPIEL_CHECK_GE(p.spice, 2);
    p.spice -= 2;
    p.combat_swords += 7;
    return;
  }
  if (name == "Private Army") {
    SPIEL_CHECK_GE(p.spice, 2);
    p.spice -= 2;
    p.combat_swords += 5;
    return;
  }
  if (name == "Staged Incident") {
    SPIEL_CHECK_GE(p.troops_conflict, 3);
    p.troops_conflict -= 3;
    p.troops_supply += 3;
    p.score += 1;
    return;
  }
  if (name == "Master Tactician") {
    SetPendingDecision(state, PendingDecisionType::kModalChoice,
                       PendingContinuation::kNone, kModalMasterTactician);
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
  if (action >= kActionBuyBase && action <= kBuyManipulatedCard) {
    if (action <= kBuyImperiumRow4) {
      return absl::StrCat("BuyRow[", action - kActionBuyBase, "]");
    }
    if (action == kBuyArrakisLiaison) return "BuyArrakisLiaison";
    if (action == kBuySpiceMustFlow) return "BuySpiceMustFlow";
    if (action == kBuyManipulatedCard) return "BuyManipulatedCard";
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
  if (action >= kActionChooseFactionBase &&
      action < kActionChooseFactionBase + kNumFactions) {
    return absl::StrCat("ChooseFaction[",
                        FactionName(action - kActionChooseFactionBase), "]");
  }
  if (action == kActionChooseFirmGripSkip) return "FirmGrip[Skip]";
  if (action == kActionChooseFirmGripGuild) return "FirmGrip[Spacing Guild]";
  if (action == kActionChooseFirmGripBene) return "FirmGrip[Bene Gesserit]";
  if (action == kActionChooseFirmGripFremen) return "FirmGrip[Fremen]";
  if (action == kActionChooseGuildAmbassadorInfluence) {
    return "GuildAmbassador[Spacing Guild Influence]";
  }
  if (action == kActionChooseGuildAmbassadorSpice) {
    return "GuildAmbassador[Gain 2 Spice]";
  }
  if (action == kActionChooseOtherMemoryDraw) return "OtherMemory[Draw]";
  if (action >= kActionChooseOtherMemoryDiscardBase &&
      action < kActionChooseOtherMemoryDiscardBase + kMaxHandCardsForEncoding) {
    const int discard_index = action - kActionChooseOtherMemoryDiscardBase;
    if (discard_index < players_[player].discard.size()) {
      return absl::StrCat("OtherMemory[", Card(players_[player].discard[discard_index]).name,
                          "]");
    }
  }
  if (action >= kActionChooseRowSlotBase &&
      action < kActionChooseRowSlotBase + kImperiumRowSize) {
    const int slot = action - kActionChooseRowSlotBase;
    return absl::StrCat("ChooseRowSlot[", slot, "]");
  }
  if (action >= kActionChooseBypassProtocolBase &&
      action < kActionChooseBypassProtocolBase + 14) {
    for (const BypassChoice& option : BypassProtocolChoices(*this, player)) {
      if (option.action_code != action) continue;
      return absl::StrCat(
          "BypassProtocol[", Card(option.candidate.card_index).name,
          option.candidate.to_topdeck ? ",topdeck" : ",discard", "]");
    }
  }
  if (action == kActionChooseShiftingSkip) return "ShiftingAllegiances[Skip]";
  if (action >= kActionChooseShiftingSourceBase &&
      action < kActionChooseShiftingSourceBase + kNumFactions) {
    return absl::StrCat("ShiftingSource[",
                        FactionName(action - kActionChooseShiftingSourceBase), "]");
  }
  if (action >= kActionChooseDemandRespectBase &&
      action < kActionChooseDemandRespectBase + 8) {
    const int encoded = action - kActionChooseDemandRespectBase;
    const bool double_gain = encoded >= 4;
    const int faction = encoded % 4;
    return absl::StrCat("DemandRespect[", double_gain ? "+2 " : "+1 ",
                        FactionName(faction), "]");
  }
  if (action == kActionChooseTestOfHumanityDiscard) {
    return "TestOfHumanity[Discard]";
  }
  if (action == kActionChooseTestOfHumanityLoseTroop) {
    return "TestOfHumanity[LoseTroop]";
  }
  if (action >= kActionChooseBoardSpaceBase &&
      action < kActionChooseBoardSpaceBase + kNumBoardSpaces) {
    const char* prefix = "ChooseSpace";
    if (pending_decision_ == PendingDecisionType::kKwisatzSourceSpace) {
      prefix = "KwisatzSource";
    }
    return absl::StrCat(prefix, "[",
                        kSpaceSpecs[action - kActionChooseBoardSpaceBase].name, "]");
  }
  if (action >= kActionChooseSellMelangeBase &&
      action < kActionChooseSellMelangeBase + 6) {
    return absl::StrCat("SellMelange[",
                        action - kActionChooseSellMelangeBase, " spice]");
  }
  if (action >= kActionChooseCombatDeployBase &&
      action < kActionChooseCombatDeployBase + kMaxTroopChoiceCount) {
    const int count = action - kActionChooseCombatDeployBase;
    if (pending_decision_ == PendingDecisionType::kCountChoice) {
      switch (pending_arg0_) {
        case kCountScoutRetreat:
          return absl::StrCat("ScoutRetreat[", count, "]");
        case kCountChaniRetreat:
          return absl::StrCat("ChaniRetreat[", count, "]");
        case kCountGunThopterDeploy:
          return absl::StrCat("GunThopterDeploy[", count, "]");
        case kCountRapidMobilization:
          return absl::StrCat("RapidMobilization[", count, "]");
        case kCountReinforcementsDeploy:
          return absl::StrCat("ReinforcementsDeploy[", count, "]");
        case kCountGurneyDeploy:
          return absl::StrCat("GurneyDeploy[", count, "]");
        case kCountMasterTacticianRetreat:
          return absl::StrCat("MasterTacticianRetreat[", count, "]");
        default:
          break;
      }
    }
    return absl::StrCat("CombatDeploy[", count, "]");
  }
  if (action == kActionChooseModalA || action == kActionChooseModalB ||
      action == kActionChooseModalC) {
    if (pending_decision_ == PendingDecisionType::kModalChoice) {
      switch (pending_arg0_) {
        case kModalBeneGesseritSister:
          return action == kActionChooseModalA
                     ? "BeneGesseritSister[+2 Persuasion]"
                     : "BeneGesseritSister[+2 Swords]";
        case kModalPoisonSnooper:
          return action == kActionChooseModalA ? "PoisonSnooper[Draw]"
                                               : "PoisonSnooper[Trash]";
        case kModalDuncanIdaho:
          return action == kActionChooseModalA ? "DuncanIdaho[Skip]"
                                               : "DuncanIdaho[Pay 1 Water]";
        case kModalImperialSpy:
          return action == kActionChooseModalA ? "ImperialSpy[Keep]"
                                               : "ImperialSpy[Trash Self]";
        case kModalSpiceSmugglers:
          return action == kActionChooseModalA ? "SpiceSmugglers[Skip]"
                                               : "SpiceSmugglers[Pay 2 Spice]";
        case kModalFremenCamp:
          return action == kActionChooseModalA ? "FremenCamp[Skip]"
                                               : "FremenCamp[Pay 2 Spice]";
        case kModalGuildAmbassadorReveal:
          return action == kActionChooseModalA
                     ? "GuildAmbassadorReveal[Skip]"
                     : "GuildAmbassadorReveal[Pay 3 Spice]";
        case kModalOpulenceReveal:
          return action == kActionChooseModalA ? "Opulence[Skip]"
                                               : "Opulence[Pay 6 Solari]";
        case kModalMasterTactician:
          return action == kActionChooseModalA
                     ? "MasterTactician[+3 Swords]"
                     : "MasterTactician[Retreat Troops]";
        case kModalCloakAndDaggerThird:
          return action == kActionChooseModalA
                     ? "CloakAndDagger[Draw 1 Intrigue]"
                     : "CloakAndDagger[Gain 1 Spice]";
        case kModalGurneyHalleckReveal:
          return action == kActionChooseModalA ? "GurneyHalleck[Skip]"
                                               : "GurneyHalleck[Pay 3 Solari]";
        default:
          break;
      }
    }
    if (pending_decision_ == PendingDecisionType::kRewardChoice &&
        pending_arg0_ == kRewardBattleForArrakeenSecond) {
      if (action == kActionChooseModalA) return "BattleForArrakeen[Draw 1 Intrigue]";
      if (action == kActionChooseModalB) return "BattleForArrakeen[Gain 2 Spice]";
      return "BattleForArrakeen[Gain 3 Solari]";
    }
  }
  if (action == kActionChooseTrashSkip) return "TrashCard[Skip]";
  if (action >= kActionChooseTrashHandBase &&
      action < kActionChooseTrashHandBase + kMaxHandCardsForEncoding) {
    const int index = action - kActionChooseTrashHandBase;
    if (index < players_[player].hand.size()) {
      return absl::StrCat("TrashHand[", index, ":",
                          Card(players_[player].hand[index]).name, "]");
    }
  }
  if (action >= kActionChooseTrashDiscardBase &&
      action < kActionChooseTrashDiscardBase + kMaxHandCardsForEncoding) {
    const int index = action - kActionChooseTrashDiscardBase;
    if (index < players_[player].discard.size()) {
      return absl::StrCat("TrashDiscard[", index, ":",
                          Card(players_[player].discard[index]).name, "]");
    }
  }
  if (action >= kActionChooseTrashPlayedBase &&
      action < kActionChooseTrashPlayedBase + kMaxHandCardsForEncoding) {
    const int index = action - kActionChooseTrashPlayedBase;
    if (index < players_[player].played_agent_cards.size()) {
      return absl::StrCat("TrashPlayed[", index, ":",
                          Card(players_[player].played_agent_cards[index]).name, "]");
    }
  }
  if (action >= kActionChooseDiscardHandBase &&
      action < kActionChooseDiscardHandBase + kMaxHandCardsForEncoding) {
    const int index = action - kActionChooseDiscardHandBase;
    if (index < players_[player].hand.size()) {
      const char* prefix =
          pending_decision_ == PendingDecisionType::kTestOfHumanityDiscardCard
              ? "TestOfHumanityDiscard"
              : "DiscardHand";
      return absl::StrCat(prefix, "[", index, ":",
                          Card(players_[player].hand[index]).name, "]");
    }
  }
  return absl::StrCat("a", action);
}

std::string DuneImperiumState::ToString() const {
  std::string out = absl::StrCat("Round ", round_, " Phase ",
                                 static_cast<int>(phase_), "\n");
  if (HasPendingDecision(*this)) {
    absl::StrAppend(&out, "PendingDecision=", static_cast<int>(pending_decision_),
                    " current=", current_player_, "\n");
  }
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
  auto better = [this](int lhs, int rhs) {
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
    if (a.troops_garrison != b.troops_garrison) return a.troops_garrison > b.troops_garrison;
    return false;
  };
  std::sort(ranking.begin(), ranking.end(),
            [&better](int lhs, int rhs) { return better(lhs, rhs); });
  auto tied = [&better](int lhs, int rhs) {
    return !better(lhs, rhs) && !better(rhs, lhs);
  };
  returns[ranking.front()] = 1.0;
  for (int i = 1; i < ranking.size(); ++i) returns[ranking[i]] = -1.0;
  for (int i = 1; i < ranking.size(); ++i) {
    if (tied(ranking.front(), ranking[i])) returns[ranking[i]] = 1.0;
  }
  return returns;
}

std::string DuneImperiumState::InformationStateString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, players_.size());
  if (information_state_cache_valid_[player]) {
    return information_state_cache_[player];
  }
  std::string out = ObservationString(player);
  out.reserve(out.size() + 256);
  out.push_back('|');
  AppendDenseVector(&out, players_[player].hand);
  out.push_back('|');
  AppendDenseVector(&out, players_[player].intrigue);
  out.push_back('|');
  AppendDenseVector(&out, players_[player].discard);
  std::vector<int> sorted_deck = players_[player].deck;
  if (IsPaul(players_[player]) && !players_[player].deck.empty()) {
    const int top_card = sorted_deck.back();
    sorted_deck.pop_back();
    out.push_back('|');
    AppendDenseVector(&out, SortedCards(sorted_deck));
    out.push_back('|');
    absl::StrAppend(&out, top_card);
  } else {
    out.push_back('|');
    AppendDenseVector(&out, SortedCards(sorted_deck));
    out.push_back('|');
  }
  if (IsBaronVladimir(players_[player]) &&
      players_[player].hidden_factions[0] != -1 &&
      players_[player].hidden_factions[1] != -1) {
    absl::StrAppend(&out, players_[player].hidden_factions[0], ",",
                    players_[player].hidden_factions[1]);
  }
  information_state_cache_[player] = out;
  information_state_cache_valid_[player] = true;
  return information_state_cache_[player];
}

absl::string_view DuneImperiumState::InformationStateStringView(
    Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, players_.size());
  if (!information_state_cache_valid_[player]) {
    InformationStateString(player);
  }
  return information_state_cache_[player];
}

std::array<uint64_t, 2> DuneImperiumState::InformationStateHash(
    Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, players_.size());
  if (!information_state_hash_cache_valid_[player]) {
    const DuneInformationKeyView view{this, player};
    information_state_hash_cache_[player] = {
        absl::HashOf(0x4f1bbcdc5d54bafbULL, view),
        absl::HashOf(0x94d049bb133111ebULL, view)};
    information_state_hash_cache_valid_[player] = true;
  }
  return information_state_hash_cache_[player];
}

std::string DuneImperiumState::ObservationString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, players_.size());
  if (observation_cache_valid_[player]) {
    return observation_cache_[player];
  }
  std::string out;
  out.reserve(1400);
  const int relative_current =
      current_player_ >= 0 ? RelativeSeat(*this, player, current_player_)
                           : current_player_;
  absl::StrAppend(&out, round_, "|", static_cast<int>(phase_), "|",
                  relative_current, "|",
                  RelativeSeat(*this, player, first_player_), "|",
                  static_cast<int>(pending_decision_), "|",
                  static_cast<int>(pending_continuation_), "|",
                  continuation_arg_, ",", pending_arg0_, ",", pending_arg1_,
                  "|", reveal_resolution_index_, "|", current_conflict_, "|",
                  current_conflict_control_space_, "|",
                  high_council_seats_taken_, "|", imperium_deck_.size(), ",",
                  intrigue_deck_.size(), ",", conflict_deck_.size(), "|");
  AppendDenseArray(&out, imperium_row_);
  std::array<int, kNumFactions> relative_alliance{};
  for (int faction = 0; faction < kNumFactions; ++faction) {
    relative_alliance[faction] =
        RelativeSeat(*this, player, alliance_owner_[faction]);
  }
  out.push_back('|');
  AppendDenseArray(&out, relative_alliance);
  std::array<int, kNumControlSpaces> relative_control{};
  for (int control = 0; control < kNumControlSpaces; ++control) {
    relative_control[control] =
        RelativeSeat(*this, player, control_owner_[control]);
  }
  out.push_back('|');
  AppendDenseArray(&out, relative_control);
  out.push_back('|');
  AppendDenseArray(&out, maker_bonus_spice_);
  out.push_back('|');
  AppendDenseVector(&out, intrigue_discard_);
  out.push_back('|');
  for (int space = 0; space < kNumBoardSpaces; ++space) {
    if (space > 0) out.push_back(';');
    for (int rel = 0; rel < players_.size(); ++rel) {
      if (rel > 0) out.push_back(',');
      absl::StrAppend(
          &out, space_agent_counts_[space][AbsoluteSeat(*this, player, rel)]);
    }
  }
  for (int rel = 0; rel < players_.size(); ++rel) {
    const int actual = AbsoluteSeat(*this, player, rel);
    const DunePlayerState& other = players_[actual];
    out.push_back('|');
    absl::StrAppend(&out, rel, ",", other.leader, ",", other.score, ",",
                    other.solari, ",", other.spice, ",", other.water, ",",
                    other.troops_supply, ",", other.troops_garrison, ",",
                    other.troops_conflict, ",", other.combat_swords, ",",
                    other.reveal_persuasion, ",",
                    other.spice_must_flow_discount, ",", other.imperium_discount,
                    ",", other.manipulated_card, ",",
                    other.next_agent_blocked_space, ",", other.agents_total, ",",
                    other.agents_used, ",", other.hand.size(), ",",
                    other.intrigue.size(), ",", other.deck.size(), ",",
                    other.discard.size(), ",");
    AppendDenseArray(&out, other.influence);
    out.push_back(',');
    AppendDenseBoolArray(&out, other.influence_vp_awarded);
    out.push_back(',');
    AppendDenseBoolArray(&out, other.controls);
    out.push_back(',');
    AppendDenseFlags(&out, other);
    out.push_back(',');
    AppendDenseVector(&out, other.played_agent_cards);
    out.push_back(',');
    AppendDenseVector(&out, other.revealed_cards);
    if (other.baron_bonus_revealed && other.hidden_factions[0] != -1 &&
        other.hidden_factions[1] != -1) {
      out.push_back(',');
      absl::StrAppend(&out, other.hidden_factions[0], ",",
                      other.hidden_factions[1]);
    }
  }
  observation_cache_[player] = out;
  observation_cache_valid_[player] = true;
  return observation_cache_[player];
}

absl::string_view DuneImperiumState::ObservationStringView(
    Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, players_.size());
  if (!observation_cache_valid_[player]) {
    ObservationString(player);
  }
  return observation_cache_[player];
}

std::array<uint64_t, 2> DuneImperiumState::ObservationHash(
    Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, players_.size());
  if (!observation_hash_cache_valid_[player]) {
    const DuneObservationKeyView view{this, player};
    observation_hash_cache_[player] = {
        absl::HashOf(0x243f6a8885a308d3ULL, view),
        absl::HashOf(0x13198a2e03707344ULL, view)};
    observation_hash_cache_valid_[player] = true;
  }
  return observation_hash_cache_[player];
}

void DuneImperiumState::ObservationTensor(Player player,
                                          absl::Span<float> values) const {
  SPIEL_CHECK_EQ(values.size(), kObservationTensorSize);
  std::fill(values.begin(), values.end(), 0.0f);
  const float max_card_id =
      std::max(1, static_cast<int>(Manifest().cards.size()));
  int offset = 0;
  auto push = [&](float value) {
    if (offset < values.size()) values[offset] = value;
    ++offset;
  };
  push(round_ / 10.0f);
  for (int phase = 0; phase <= static_cast<int>(Phase::kTerminal); ++phase) {
    push(phase == static_cast<int>(phase_) ? 1.0f : 0.0f);
  }
  for (int rel = 0; rel < kMaxPlayers; ++rel) {
    const bool active = current_player_ >= 0 && rel < players_.size() &&
                        RelativeSeat(*this, player, current_player_) == rel;
    push(active ? 1.0f : 0.0f);
  }
  for (int rel = 0; rel < kMaxPlayers; ++rel) {
    push(rel < players_.size() &&
                 RelativeSeat(*this, player, first_player_) == rel
             ? 1.0f
             : 0.0f);
  }
  for (int pending = 0;
       pending <= static_cast<int>(PendingDecisionType::kBaronFaction);
       ++pending) {
    push(pending == static_cast<int>(pending_decision_) ? 1.0f : 0.0f);
  }
  for (int cont = 0;
       cont <= static_cast<int>(PendingContinuation::kContinueQueuedDecisions);
       ++cont) {
    push(cont == static_cast<int>(pending_continuation_) ? 1.0f : 0.0f);
  }
  push(continuation_arg_ / 32.0f);
  push(pending_arg0_ / 128.0f);
  push(pending_arg1_ / 128.0f);
  push(reveal_resolution_index_ / 64.0f);
  push(current_conflict_ < 0 ? 0.0f : (current_conflict_ + 1) / max_card_id);
  push((current_conflict_control_space_ + 1) / 4.0f);
  push(high_council_seats_taken_ / 2.0f);
  push(imperium_deck_.size() / 67.0f);
  push(intrigue_deck_.size() / 40.0f);
  push(conflict_deck_.size() / 10.0f);
  for (int maker = 0; maker < 3; ++maker) push(maker_bonus_spice_[maker] / 10.0f);
  push(intrigue_discard_.size() / 40.0f);
  for (int slot = 0; slot < kImperiumRowSize; ++slot) {
    push(imperium_row_[slot] < 0 ? 0.0f
                                 : (imperium_row_[slot] + 1) / max_card_id);
  }
  for (int faction = 0; faction < kNumFactions; ++faction) {
    push((RelativeSeat(*this, player, alliance_owner_[faction]) + 1) / 4.0f);
  }
  for (int control = 0; control < kNumControlSpaces; ++control) {
    push((RelativeSeat(*this, player, control_owner_[control]) + 1) / 4.0f);
  }
  for (int space = 0; space < kNumBoardSpaces; ++space) {
    for (int rel = 0; rel < kMaxPlayers; ++rel) {
      const int count = rel < players_.size()
                            ? space_agent_counts_[space]
                                                [AbsoluteSeat(*this, player, rel)]
                            : 0;
      push(count / 3.0f);
    }
  }
  auto push_player = [&](const DunePlayerState* ps) {
    if (ps == nullptr) {
      for (int i = 0; i < 44; ++i) push(0.0f);
      return;
    }
    push((ps->leader + 1) / max_card_id);
    push(ps->score / 15.0f);
    push(ps->solari / 30.0f);
    push(ps->spice / 30.0f);
    push(ps->water / 10.0f);
    for (int faction = 0; faction < kNumFactions; ++faction) {
      push(ps->influence[faction] / 8.0f);
    }
    for (int faction = 0; faction < kNumFactions; ++faction) {
      push(ps->influence_vp_awarded[faction] ? 1.0f : 0.0f);
    }
    for (int control = 0; control < kNumControlSpaces; ++control) {
      push(ps->controls[control] ? 1.0f : 0.0f);
    }
    push(ps->troops_supply / 12.0f);
    push(ps->troops_garrison / 12.0f);
    push(ps->troops_conflict / 12.0f);
    push(ps->combat_swords / 12.0f);
    push(ps->reveal_persuasion / 20.0f);
    push(ps->pending_reveal_persuasion_bonus / 10.0f);
    push(ps->spice_must_flow_discount / 10.0f);
    push(ps->imperium_discount / 10.0f);
    push(ps->manipulated_card < 0 ? 0.0f : (ps->manipulated_card + 1) / max_card_id);
    push((ps->next_agent_blocked_space + 1) / 23.0f);
    push(ps->agents_total / 4.0f);
    push(ps->agents_used / 4.0f);
    push(ps->troops_deployed_this_turn / 6.0f);
    push(ps->hand.size() / 15.0f);
    push(ps->intrigue.size() / 8.0f);
    push(ps->deck.size() / 30.0f);
    push(ps->discard.size() / 30.0f);
    push(ps->acquire_to_topdeck_this_reveal ? 1.0f : 0.0f);
    push(ps->dispatch_envoy_active ? 1.0f : 0.0f);
    push(ps->high_council ? 1.0f : 0.0f);
    push(ps->ignore_agent_occupancy_this_turn ? 1.0f : 0.0f);
    push(ps->swordmaster ? 1.0f : 0.0f);
    push(ps->has_mentat ? 1.0f : 0.0f);
    push(ps->revealed ? 1.0f : 0.0f);
    push(ps->baron_bonus_revealed ? 1.0f : 0.0f);
    push(ps->guaranteed_mentat_next_round ? 1.0f : 0.0f);
    push(ps->played_agent_cards.size() / 10.0f);
    push(ps->revealed_cards.size() / 10.0f);
  };
  for (int rel = 0; rel < kMaxPlayers; ++rel) {
    const DunePlayerState* ps =
        rel < players_.size()
            ? &players_[AbsoluteSeat(*this, player, rel)]
            : nullptr;
    push_player(ps);
  }
  std::vector<float> hand_hist(Manifest().cards.size(), 0.0f);
  for (int card : players_[player].hand) {
    hand_hist[card] += 1.0f;
  }
  for (float count : hand_hist) push(count / 5.0f);
  for (int i = 0; i < 8; ++i) {
    push(i < players_[player].intrigue.size()
             ? (players_[player].intrigue[i] + 1) / max_card_id
             : 0.0f);
  }
  if (IsPaul(players_[player]) && !players_[player].deck.empty()) {
    push((players_[player].deck.back() + 1) / max_card_id);
  } else {
    push(0.0f);
  }
  if (IsBaronVladimir(players_[player])) {
    push((players_[player].hidden_factions[0] + 1) / 5.0f);
    push((players_[player].hidden_factions[1] + 1) / 5.0f);
  } else {
    push(0.0f);
    push(0.0f);
  }
}

std::unique_ptr<State> DuneImperiumState::ResampleFromInfostate(
    int player_id, std::function<double()> rng) const {
  SPIEL_CHECK_GE(player_id, 0);
  SPIEL_CHECK_LT(player_id, players_.size());
  std::unique_ptr<DuneImperiumState> sampled(new DuneImperiumState(*this));
  sampled->InvalidateCachedViews();
  if (phase_ == Phase::kSetupChance || IsTerminal()) return sampled;

  ShuffleWithSampler(&sampled->imperium_deck_, rng);
  ShuffleWithSampler(&sampled->conflict_deck_, rng);

  for (int p = 0; p < sampled->players_.size(); ++p) {
    DunePlayerState& player = sampled->players_[p];
    if (p == player_id) {
      if (IsPaul(player) && !player.deck.empty()) {
        const int known_top = player.deck.back();
        player.deck.pop_back();
        ShuffleWithSampler(&player.deck, rng);
        player.deck.push_back(known_top);
      } else {
        ShuffleWithSampler(&player.deck, rng);
      }
      continue;
    }
    std::vector<int> hidden_cards = player.hand;
    hidden_cards.insert(hidden_cards.end(), player.deck.begin(), player.deck.end());
    ShuffleWithSampler(&hidden_cards, rng);
    player.hand.assign(hidden_cards.begin(),
                       hidden_cards.begin() + player.hand.size());
    player.deck.assign(hidden_cards.begin() + player.hand.size(),
                       hidden_cards.end());
  }

  std::vector<int> unknown_intrigue = sampled->intrigue_deck_;
  for (int p = 0; p < sampled->players_.size(); ++p) {
    if (p == player_id) continue;
    unknown_intrigue.insert(unknown_intrigue.end(),
                            sampled->players_[p].intrigue.begin(),
                            sampled->players_[p].intrigue.end());
  }
  ShuffleWithSampler(&unknown_intrigue, rng);
  int intrigue_offset = 0;
  for (int p = 0; p < sampled->players_.size(); ++p) {
    if (p == player_id) continue;
    DunePlayerState& player = sampled->players_[p];
    const int intrigue_count = player.intrigue.size();
    player.intrigue.assign(unknown_intrigue.begin() + intrigue_offset,
                           unknown_intrigue.begin() + intrigue_offset +
                               intrigue_count);
    intrigue_offset += intrigue_count;
  }
  sampled->intrigue_deck_.assign(unknown_intrigue.begin() + intrigue_offset,
                                 unknown_intrigue.end());

  for (int p = 0; p < sampled->players_.size(); ++p) {
    DunePlayerState& player = sampled->players_[p];
    if (!IsBaronVladimir(player) || player.hidden_factions[0] == -1 ||
        player.hidden_factions[1] == -1) {
      continue;
    }
    if (p == player_id || player.baron_bonus_revealed) continue;
    std::vector<int> factions = {0, 1, 2, 3};
    ShuffleWithSampler(&factions, rng);
    player.hidden_factions[0] = factions[0];
    player.hidden_factions[1] = factions[1];
  }

  if (kCheckResampleInvariants) {
    SPIEL_CHECK_EQ(InformationStateString(player_id),
                   sampled->InformationStateString(player_id));
    SPIEL_CHECK_EQ(ObservationString(player_id),
                   sampled->ObservationString(player_id));
    if (CurrentPlayer() == player_id) {
      SPIEL_CHECK_EQ(LegalActions(), sampled->LegalActions());
    }
  }
  return sampled;
}

std::unique_ptr<State> DuneImperiumState::Clone() const {
  return std::unique_ptr<State>(new DuneImperiumState(*this));
}

std::array<uint64_t, 2> DuneImperiumState::GuidedEvaluatorCacheKey() const {
  const std::string rng_state = SerializeRng(rng_);
  auto hash_with_salt = [&](uint64_t salt) {
    return absl::HashOf(
        salt, static_cast<int>(phase_), round_, first_player_, current_player_,
        combat_priority_player_, consecutive_combat_passes_,
        static_cast<int>(pending_decision_),
        static_cast<int>(pending_continuation_), continuation_arg_,
        pending_arg0_, pending_arg1_, reveal_resolution_index_,
        current_conflict_, current_conflict_control_space_,
        most_recent_reveal_player_, high_council_seats_taken_, imperium_row_,
        alliance_owner_, control_owner_, maker_bonus_spice_,
        space_agent_counts_, imperium_deck_, intrigue_deck_, intrigue_discard_,
        conflict_deck_, queued_decisions_, players_, rng_state);
  };
  return {hash_with_salt(0x243f6a8885a308d3ULL),
          hash_with_salt(0x13198a2e03707344ULL)};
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

bool HasAnyRemainingAgentPlacement(const DuneImperiumState& state, int player) {
  const DunePlayerState& p = state.players_[player];
  const SpaceMask available_space_mask = AvailableSpaceMaskForPlayer(state, player);
  if (available_space_mask == 0) return false;
  const bool has_movable_agent = HasMovableAgent(state, player);
  for (int hand_card : p.hand) {
    const bool is_kwisatz =
        HasSpecialRule(hand_card, CardSpecialRule::kKwisatzHaderach);
    if (p.agents_used >= p.agents_total && !is_kwisatz) continue;
    if (is_kwisatz && !has_movable_agent) continue;
    if ((PlayableSpaceMaskForCard(state, player, hand_card, available_space_mask)) != 0) {
      return true;
    }
  }
  return false;
}

void DiscardRoundCards(DunePlayerState* player) {
  player->discard.insert(player->discard.end(), player->played_agent_cards.begin(),
                         player->played_agent_cards.end());
  for (int card : player->revealed_cards) {
    if (HasSpecialRule(card, CardSpecialRule::kFoldspace) &&
        Card(card).type == CardType::kOther) {
      continue;
    }
    player->discard.push_back(card);
  }
  player->played_agent_cards.clear();
  player->revealed_cards.clear();
}

}  // namespace

std::vector<Action> DuneImperiumState::LegalActions() const {
  if (phase_ == Phase::kSetupChance) return {kSetupChanceAction};
  if (phase_ == Phase::kTerminal) return {};
  if (legal_actions_cache_valid_) return legal_actions_cache_;

  std::vector<Action> actions;
  actions.reserve(128);
  if (HasPendingDecision(*this)) {
    const DunePlayerState& player = players_[current_player_];
    switch (pending_decision_) {
      case PendingDecisionType::kHelenaManipulateRow:
        for (int slot = 0; slot < kImperiumRowSize; ++slot) {
          if (imperium_row_[slot] != -1) {
            actions.push_back(kActionChooseRowSlotBase + slot);
          }
        }
        break;
      case PendingDecisionType::kOtherMemory:
        actions.push_back(kActionChooseOtherMemoryDraw);
        for (int index = 0; index < player.discard.size() &&
                            index < kMaxHandCardsForEncoding;
             ++index) {
          if (CardHasFactionTag(player.discard[index],
                                static_cast<int>(Faction::kBeneGesserit))) {
            actions.push_back(kActionChooseOtherMemoryDiscardBase + index);
          }
        }
        break;
      case PendingDecisionType::kBypassProtocol:
        for (const BypassChoice& option : BypassProtocolChoices(*this, current_player_)) {
          actions.push_back(option.action_code);
        }
        break;
      case PendingDecisionType::kGuildAmbassador:
        actions.push_back(kActionChooseGuildAmbassadorInfluence);
        actions.push_back(kActionChooseGuildAmbassadorSpice);
        break;
      case PendingDecisionType::kFirmGrip:
        actions.push_back(kActionChooseFirmGripSkip);
        actions.push_back(kActionChooseFirmGripGuild);
        actions.push_back(kActionChooseFirmGripBene);
        actions.push_back(kActionChooseFirmGripFremen);
        break;
      case PendingDecisionType::kShiftingAllegiancesSource:
        actions.push_back(kActionChooseShiftingSkip);
        for (int faction = 0; faction < kNumFactions; ++faction) {
          if (player.influence[faction] > 0) {
            actions.push_back(kActionChooseShiftingSourceBase + faction);
          }
        }
        break;
      case PendingDecisionType::kShiftingAllegiancesTarget:
        for (int faction = 0; faction < kNumFactions; ++faction) {
          actions.push_back(kActionChooseFactionBase + faction);
        }
        break;
      case PendingDecisionType::kDemandRespect:
        for (int faction = 0; faction < kNumFactions; ++faction) {
          actions.push_back(kActionChooseDemandRespectBase + faction);
          if (player.spice >= 2) {
            actions.push_back(kActionChooseDemandRespectBase + 4 + faction);
          }
        }
        break;
      case PendingDecisionType::kTestOfHumanity:
        if (!player.hand.empty()) actions.push_back(kActionChooseTestOfHumanityDiscard);
        if (player.troops_conflict > 0) {
          actions.push_back(kActionChooseTestOfHumanityLoseTroop);
        }
        break;
      case PendingDecisionType::kTheVoiceSpace:
        for (int space = 0; space < kNumBoardSpaces; ++space) {
          actions.push_back(kActionChooseBoardSpaceBase + space);
        }
        break;
      case PendingDecisionType::kRecallOwnAgentSpace:
        for (int space = 0; space < kNumBoardSpaces; ++space) {
          if (PlayerAgentsAtSpace(*this, current_player_,
                                  static_cast<SpaceId>(space)) > 0) {
            actions.push_back(kActionChooseBoardSpaceBase + space);
          }
        }
        break;
      case PendingDecisionType::kSellMelangeAmount: {
        const int max_sell = std::min(5, player.spice);
        for (int spice = 2; spice <= max_sell; ++spice) {
          actions.push_back(kActionChooseSellMelangeBase + spice);
        }
        break;
      }
      case PendingDecisionType::kCombatDeploy:
        for (int deploy = 0; deploy <= pending_arg0_; ++deploy) {
          actions.push_back(kActionChooseCombatDeployBase + deploy);
        }
        break;
      case PendingDecisionType::kChooseFactionInfluence:
        for (int faction = 0; faction < kNumFactions; ++faction) {
          if (FactionAllowed(pending_arg0_, faction)) {
            actions.push_back(kActionChooseFactionBase + faction);
          }
        }
        break;
      case PendingDecisionType::kChooseTrashCard:
        if (pending_arg0_ != 0 || TrashableCardCount(player) == 0) {
          actions.push_back(kActionChooseTrashSkip);
        }
        for (int index = 0; index < player.hand.size() &&
                            index < kMaxHandCardsForEncoding;
             ++index) {
          actions.push_back(kActionChooseTrashHandBase + index);
        }
        for (int index = 0; index < player.discard.size() &&
                            index < kMaxHandCardsForEncoding;
             ++index) {
          actions.push_back(kActionChooseTrashDiscardBase + index);
        }
        for (int index = 0; index < player.played_agent_cards.size() &&
                            index < kMaxHandCardsForEncoding;
             ++index) {
          actions.push_back(kActionChooseTrashPlayedBase + index);
        }
        break;
      case PendingDecisionType::kChooseDiscardCard:
        for (int index = 0; index < player.hand.size() &&
                            index < kMaxHandCardsForEncoding;
             ++index) {
          actions.push_back(kActionChooseDiscardHandBase + index);
        }
        break;
      case PendingDecisionType::kKwisatzSourceSpace:
        for (int space = 0; space < kNumBoardSpaces; ++space) {
          if (space == pending_arg0_) continue;
          if (PlayerAgentsAtSpace(*this, current_player_,
                                  static_cast<SpaceId>(space)) > 0) {
            actions.push_back(kActionChooseBoardSpaceBase + space);
          }
        }
        break;
      case PendingDecisionType::kTestOfHumanityDiscardCard:
        for (int index = 0; index < player.hand.size() &&
                            index < kMaxHandCardsForEncoding;
             ++index) {
          actions.push_back(kActionChooseDiscardHandBase + index);
        }
        break;
      case PendingDecisionType::kModalChoice:
        actions.push_back(kActionChooseModalA);
        actions.push_back(kActionChooseModalB);
        break;
      case PendingDecisionType::kCountChoice:
        for (int count = 0; count <= pending_arg1_; ++count) {
          actions.push_back(kActionChooseCombatDeployBase + count);
        }
        break;
      case PendingDecisionType::kRewardChoice:
        if (pending_arg0_ == kRewardBattleForArrakeenSecond) {
          if ((pending_arg1_ & 1) == 0) actions.push_back(kActionChooseModalA);
          if ((pending_arg1_ & 2) == 0) actions.push_back(kActionChooseModalB);
          if ((pending_arg1_ & 4) == 0) actions.push_back(kActionChooseModalC);
        }
        break;
      case PendingDecisionType::kBaronFaction:
        for (int faction = 0; faction < kNumFactions; ++faction) {
          if (FactionAllowed(pending_arg0_, faction)) {
            actions.push_back(kActionChooseFactionBase + faction);
          }
        }
        break;
      case PendingDecisionType::kNone:
        break;
    }
    std::sort(actions.begin(), actions.end());
    legal_actions_cache_ = actions;
    legal_actions_cache_valid_ = true;
    return legal_actions_cache_;
  }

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
    legal_actions_cache_ = actions;
    legal_actions_cache_valid_ = true;
    return legal_actions_cache_;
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
    if (player.manipulated_card != -1 &&
        player.reveal_persuasion >=
            std::max(0, ManualPersuasionCost(player.manipulated_card) - 1)) {
      actions.push_back(kBuyManipulatedCard);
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
    legal_actions_cache_ = actions;
    legal_actions_cache_valid_ = true;
    return legal_actions_cache_;
  }

  SPIEL_CHECK_TRUE(phase_ == Phase::kPlayerTurns);
  const SpaceMask available_space_mask =
      AvailableSpaceMaskForPlayer(*this, current_player_);
  bool has_agent_placement = false;
  for (int card : player.hand) {
    if (PlayableSpaceMaskForCard(*this, current_player_, card,
                                 available_space_mask) != 0) {
      has_agent_placement = true;
      break;
    }
  }
  if (!has_agent_placement) {
    actions.push_back(kActionRevealTurn);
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
  for (int hand_index = 0;
       hand_index < player.hand.size() && hand_index < kMaxHandCardsForEncoding;
       ++hand_index) {
    const int card = player.hand[hand_index];
    SpaceMask legal_space_mask =
        PlayableSpaceMaskForCard(*this, current_player_, card, available_space_mask);
    while (legal_space_mask != 0) {
      const int space = __builtin_ctz(legal_space_mask);
      actions.push_back(kActionPlayAgentBase + hand_index * kNumBoardSpaces + space);
      legal_space_mask &= (legal_space_mask - 1);
    }
  }
  std::sort(actions.begin(), actions.end());
  legal_actions_cache_ = actions;
  legal_actions_cache_valid_ = true;
  return legal_actions_cache_;
}

absl::Span<const Action> DuneImperiumState::LegalActionsView() const {
  if (phase_ == Phase::kSetupChance) {
    legal_actions_cache_ = {kSetupChanceAction};
    legal_actions_cache_valid_ = true;
    return legal_actions_cache_;
  }
  if (phase_ == Phase::kTerminal) {
    legal_actions_cache_.clear();
    legal_actions_cache_valid_ = true;
    return legal_actions_cache_;
  }
  if (!legal_actions_cache_valid_) {
    LegalActions();
  }
  return legal_actions_cache_;
}

std::string DuneImperiumState::Serialize() const {
  json j;
  j["phase"] = static_cast<int>(phase_);
  j["round"] = round_;
  j["first_player"] = first_player_;
  j["current_player"] = current_player_;
  j["pending_decision"] = static_cast<int>(pending_decision_);
  j["pending_continuation"] = static_cast<int>(pending_continuation_);
  j["continuation_arg"] = continuation_arg_;
  j["pending_arg0"] = pending_arg0_;
  j["pending_arg1"] = pending_arg1_;
  j["reveal_resolution_index"] = reveal_resolution_index_;
  j["current_conflict"] = current_conflict_;
  j["current_conflict_control_space"] = current_conflict_control_space_;
  j["most_recent_reveal_player"] = most_recent_reveal_player_;
  j["high_council_seats_taken"] = high_council_seats_taken_;
  j["rng_state"] = SerializeRng(rng_);
  j["imperium_row"] = imperium_row_;
  j["alliance_owner"] = alliance_owner_;
  j["control_owner"] = control_owner_;
  j["maker_bonus_spice"] = maker_bonus_spice_;
  j["space_agent_counts"] = space_agent_counts_;
  j["imperium_deck"] = imperium_deck_;
  j["intrigue_deck"] = intrigue_deck_;
  j["intrigue_discard"] = intrigue_discard_;
  j["conflict_deck"] = conflict_deck_;
  j["queued_decisions"] = queued_decisions_;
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
         {"manipulated_card", p.manipulated_card},
         {"next_agent_blocked_space", p.next_agent_blocked_space},
         {"agents_total", p.agents_total},
         {"agents_used", p.agents_used},
         {"troops_deployed_this_turn", p.troops_deployed_this_turn},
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
  state->pending_decision_ =
      static_cast<PendingDecisionType>(j.value("pending_decision", 0));
  state->pending_continuation_ =
      static_cast<PendingContinuation>(j.value("pending_continuation", 0));
  state->continuation_arg_ = j.value("continuation_arg", 0);
  state->pending_arg0_ = j.value("pending_arg0", 0);
  state->pending_arg1_ = j.value("pending_arg1", 0);
  state->reveal_resolution_index_ = j.value("reveal_resolution_index", -1);
  state->current_conflict_ = j.at("current_conflict").get<int>();
  state->current_conflict_control_space_ =
      j.at("current_conflict_control_space").get<int>();
  state->most_recent_reveal_player_ = j.value("most_recent_reveal_player", -1);
  state->high_council_seats_taken_ = j.at("high_council_seats_taken").get<int>();
  DeserializeRng(j.at("rng_state").get_ref<const std::string&>(), &state->rng_);
  state->imperium_row_ = j.at("imperium_row").get<std::array<int, kImperiumRowSize>>();
  state->alliance_owner_ =
      j.at("alliance_owner").get<std::array<int, kNumFactions>>();
  state->control_owner_ =
      j.at("control_owner").get<std::array<int, kNumControlSpaces>>();
  state->maker_bonus_spice_ = j.at("maker_bonus_spice").get<std::array<int, 3>>();
  state->space_agent_counts_ =
      j.at("space_agent_counts")
          .get<std::array<std::array<int, kMaxPlayers>, kNumBoardSpaces>>();
  state->imperium_deck_ = j.at("imperium_deck").get<std::vector<int>>();
  state->intrigue_deck_ = j.at("intrigue_deck").get<std::vector<int>>();
  state->intrigue_discard_ = j.at("intrigue_discard").get<std::vector<int>>();
  state->conflict_deck_ = j.at("conflict_deck").get<std::vector<int>>();
  state->queued_decisions_ =
      j.value("queued_decisions", std::vector<std::array<int, 5>>{});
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
    p.manipulated_card = entry.value("manipulated_card", -1);
    p.next_agent_blocked_space = entry.at("next_agent_blocked_space").get<int>();
    p.agents_total = entry.at("agents_total").get<int>();
    p.agents_used = entry.at("agents_used").get<int>();
    p.troops_deployed_this_turn = entry.value("troops_deployed_this_turn", 0);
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
    }
  }
  for (int slot = 0; slot < kImperiumRowSize; ++slot) {
    imperium_row_[slot] = imperium_deck_.back();
    imperium_deck_.pop_back();
  }
  round_ = 1;
  StartRound();
  for (int p = 0; p < players_.size(); ++p) {
    if (!IsBaronVladimir(players_[p])) continue;
    current_player_ = p;
    SetPendingDecision(*this, PendingDecisionType::kBaronFaction,
                       PendingContinuation::kNone, kAllFactionsMask,
                       /*slot=*/0);
    break;
  }
}

void DuneImperiumState::StartRound() {
  for (auto& counts : space_agent_counts_) counts.fill(0);
  reveal_resolution_index_ = -1;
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
    player.troops_deployed_this_turn = 0;
    player.spice_must_flow_discount = 0;
    player.imperium_discount = 0;
    player.manipulated_card = -1;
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
  most_recent_reveal_player_ = player;
  p.reveal_persuasion = 0;
  p.combat_swords = 0;
  p.troops_deployed_this_turn = 0;
  p.revealed_cards = p.hand;
  p.hand.clear();
  p.dispatch_envoy_active = false;
  phase_ = Phase::kRevealTurn;
  current_player_ = player;
  reveal_resolution_index_ = 0;
  ContinueRevealResolution(player);
}

void DuneImperiumState::ContinueRevealResolution(int player) {
  DunePlayerState& p = players_[player];
  while (reveal_resolution_index_ >= 0 &&
         reveal_resolution_index_ < p.revealed_cards.size()) {
    const int card = p.revealed_cards[reveal_resolution_index_++];
    ApplyRevealEffects(*this, player, card);
    if (HasPendingDecision(*this)) return;
  }
  reveal_resolution_index_ = -1;
  if (p.high_council) p.reveal_persuasion += 2;
  if (PlayerAgentsAtSpace(*this, player, kHallOfOratory) > 0) {
    p.reveal_persuasion += 1;
  }
  p.reveal_persuasion += p.pending_reveal_persuasion_bonus;
  p.pending_reveal_persuasion_bonus = 0;
}

void DuneImperiumState::EndRevealTurn(int player) {
  players_[player].spice_must_flow_discount = 0;
  players_[player].imperium_discount = 0;
  players_[player].manipulated_card = -1;
  players_[player].acquire_to_topdeck_this_reveal = false;
  players_[player].dispatch_envoy_active = false;
  players_[player].ignore_agent_occupancy_this_turn = false;
  players_[player].troops_deployed_this_turn = 0;
  const int next = NextUnrevealedPlayer(*this, player);
  if (next == -1) {
    EnterCombatPhase();
  } else {
    phase_ = Phase::kPlayerTurns;
    current_player_ = next;
  }
}

void DuneImperiumState::ResolveConflict() {
  queued_decisions_.clear();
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

  const std::array<ConflictReward, 3> rewards = ConflictRewardsFor(current_conflict_);
  const std::string conflict_name = Card(current_conflict_).name;
  auto apply_reward = [&](int player, const ConflictReward& reward, int reward_index) {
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
    if (reward.any_faction_influence > 0) {
      const int amount =
          conflict_name == "Grand Vision" && reward_index == 0 ? 2 : 1;
      const int remaining =
          conflict_name == "Grand Vision" && reward_index == 0
              ? 1
              : reward.any_faction_influence;
      EnqueueDecision(*this, player, PendingDecisionType::kChooseFactionInfluence,
                      PendingContinuation::kContinueQueuedDecisions,
                      kAllFactionsMask,
                      PackFactionChoiceData(amount, remaining));
    }
    if (conflict_name == "Grand Vision" && reward_index == 0) {
      EnqueueDecision(*this, player, PendingDecisionType::kChooseFactionInfluence,
                      PendingContinuation::kContinueQueuedDecisions,
                      kAllFactionsMask,
                      PackFactionChoiceData(/*influence_amount=*/2,
                                           /*remaining_choices=*/1));
    }
    if (reward.choose_two_factions > 0) {
      EnqueueDecision(*this, player, PendingDecisionType::kChooseFactionInfluence,
                      PendingContinuation::kContinueQueuedDecisions,
                      kAllFactionsMask,
                      PackFactionChoiceData(/*influence_amount=*/1,
                                           /*remaining_choices=*/2));
    }
    if (reward.control_space != -1) {
      ApplyControl(*this, player, reward.control_space);
    }
    if (reward.trash_card) {
      EnqueueDecision(*this, player, PendingDecisionType::kChooseTrashCard,
                      PendingContinuation::kContinueQueuedDecisions,
                      /*optional=*/0, /*effect=*/0);
    }
    if (reward.guaranteed_mentat) {
      players_[player].guaranteed_mentat_next_round = true;
    }
    if (conflict_name == "Cloak And Dagger" && reward_index == 2) {
      EnqueueDecision(*this, player, PendingDecisionType::kModalChoice,
                      PendingContinuation::kContinueQueuedDecisions,
                      kModalCloakAndDaggerThird);
    }
    if (conflict_name == "Battle For Arrakeen" && reward_index == 1) {
      EnqueueDecision(*this, player, PendingDecisionType::kRewardChoice,
                      PendingContinuation::kContinueQueuedDecisions,
                      kRewardBattleForArrakeenSecond, /*chosen_mask=*/0);
    }
  };

  std::vector<std::vector<int>> groups;
  for (int player : order) {
    const int strength = ComputeCombatStrength(players_[player]);
    if (strength == 0) break;
    if (groups.empty() ||
        ComputeCombatStrength(players_[groups.back().front()]) != strength) {
      groups.push_back({player});
    } else {
      groups.back().push_back(player);
    }
  }

  int place_index = 0;
  for (const auto& group : groups) {
    const int reward_index = place_index + static_cast<int>(group.size()) - 1;
    const bool third_reward_allowed =
        players_.size() == 4 || group.size() > 1;
    if (reward_index < 2 || (reward_index == 2 && third_reward_allowed)) {
      const ConflictReward& reward = rewards[reward_index];
      for (int player : group) apply_reward(player, reward, reward_index);
    }
    place_index += group.size();
  }

  const bool unique_conflict_winner =
      !groups.empty() && groups.front().size() == 1 &&
      ComputeCombatStrength(players_[groups.front().front()]) > 0;
  if (unique_conflict_winner) {
    const int player = groups.front().front();
    DunePlayerState& winner = players_[player];
    for (int intrigue_index = 0; intrigue_index < winner.intrigue.size();) {
      const std::string intrigue_name = Card(winner.intrigue[intrigue_index]).name;
      if (intrigue_name == "To The Victory...") {
        winner.spice += 3;
        MoveIntrigueToDiscard(*this, player, intrigue_index);
        continue;
      }
      ++intrigue_index;
    }
    for (int intrigue_index = 0; intrigue_index < winner.intrigue.size();
         ++intrigue_index) {
      if (Card(winner.intrigue[intrigue_index]).name == "Demand Respect") {
        EnqueueDecision(*this, player, PendingDecisionType::kDemandRespect,
                        PendingContinuation::kContinueQueuedDecisions,
                        intrigue_index);
        break;
      }
    }
  }
  StartNextQueuedDecision(*this);
}

void DuneImperiumState::RecallAndAdvanceRound() {
  queued_decisions_.clear();
  reveal_resolution_index_ = -1;
  for (int maker = 0; maker < 3; ++maker) {
    const SpaceId maker_space =
        maker == 0 ? kGreatFlat : maker == 1 ? kHaggaBasin : kImperialBasin;
    if (TotalAgentsAtSpace(*this, maker_space) == 0) {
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

void DuneImperiumState::AdvanceAfterDecision() {
  const PendingContinuation continuation = pending_continuation_;
  const int continuation_arg = continuation_arg_;
  ClearPendingDecision(*this);
  if (continuation == PendingContinuation::kFinishAgentActionWithCombatDeploy) {
    const int recruited = continuation_arg;
    const int extra_from_garrison =
        std::min(2, std::max(0, players_[current_player_].troops_garrison - recruited));
    const int max_deploy =
        std::min(players_[current_player_].troops_garrison,
                 recruited + extra_from_garrison);
    if (max_deploy > 0) {
      SetPendingDecision(*this, PendingDecisionType::kCombatDeploy,
                         PendingContinuation::kFinishAgentAction, max_deploy);
      return;
    }
  }
  if (continuation == PendingContinuation::kFinishAgentAction) {
    if (players_[current_player_].agents_used >= players_[current_player_].agents_total &&
        !HasAnyRemainingAgentPlacement(*this, current_player_)) {
      BeginRevealTurn(current_player_);
      return;
    }
    players_[current_player_].troops_deployed_this_turn = 0;
    const int next = NextUnrevealedPlayer(*this, current_player_);
    if (next != -1) current_player_ = next;
    return;
  }
  if (continuation == PendingContinuation::kFinishConflict) {
    RecallAndAdvanceRound();
    return;
  }
  if (continuation == PendingContinuation::kContinueRevealResolution) {
    ContinueRevealResolution(current_player_);
    return;
  }
  if (continuation == PendingContinuation::kContinueQueuedDecisions) {
    if (!StartNextQueuedDecision(*this)) {
      RecallAndAdvanceRound();
    }
  }
}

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
  InvalidateCachedViews();
  if (HasPendingDecision(*this)) {
    DunePlayerState& player = players_[current_player_];
    if (pending_decision_ == PendingDecisionType::kHelenaManipulateRow) {
      SPIEL_CHECK_GE(action, kActionChooseRowSlotBase);
      SPIEL_CHECK_LT(action, kActionChooseRowSlotBase + kImperiumRowSize);
      const int slot = action - kActionChooseRowSlotBase;
      SPIEL_CHECK_NE(imperium_row_[slot], -1);
      player.manipulated_card = imperium_row_[slot];
      imperium_row_[slot] = imperium_deck_.empty() ? -1 : imperium_deck_.back();
      if (!imperium_deck_.empty()) imperium_deck_.pop_back();
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kOtherMemory) {
      if (action == kActionChooseOtherMemoryDraw) {
        DrawCardToHand(*this, current_player_);
      } else {
        SPIEL_CHECK_GE(action, kActionChooseOtherMemoryDiscardBase);
        SPIEL_CHECK_LT(action, kActionChooseOtherMemoryDiscardBase +
                                   kMaxHandCardsForEncoding);
        const int discard_index = action - kActionChooseOtherMemoryDiscardBase;
        SPIEL_CHECK_LT(discard_index, player.discard.size());
        SPIEL_CHECK_TRUE(CardHasFactionTag(
            player.discard[discard_index], static_cast<int>(Faction::kBeneGesserit)));
        player.hand.push_back(player.discard[discard_index]);
        player.discard.erase(player.discard.begin() + discard_index);
      }
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kBypassProtocol) {
      const std::vector<BypassChoice> options =
          BypassProtocolChoices(*this, current_player_);
      const auto it = std::find_if(options.begin(), options.end(),
                                   [action](const BypassChoice& option) {
                                     return option.action_code == action;
                                   });
      SPIEL_CHECK_TRUE(it != options.end());
      ClearPendingDecision(*this);
      player.spice -= it->candidate.spice_cost;
      AcquireCardWithoutPayment(*this, current_player_, it->candidate.card_index,
                                it->candidate.row_slot,
                                it->candidate.to_topdeck);
      if (it->candidate.manipulated) player.manipulated_card = -1;
      return;
    }
    if (pending_decision_ == PendingDecisionType::kGuildAmbassador) {
      SPIEL_CHECK_TRUE(action == kActionChooseGuildAmbassadorInfluence ||
                       action == kActionChooseGuildAmbassadorSpice);
      if (action == kActionChooseGuildAmbassadorInfluence) {
        ApplyInfluence(*this, current_player_,
                       static_cast<int>(Faction::kSpacingGuild), 1);
      } else {
        player.spice += 2;
      }
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kFirmGrip) {
      SPIEL_CHECK_TRUE(action >= kActionChooseFirmGripSkip &&
                       action <= kActionChooseFirmGripFremen);
      if (action != kActionChooseFirmGripSkip) {
        SPIEL_CHECK_GE(player.solari, 2);
        player.solari -= 2;
        int faction = static_cast<int>(Faction::kSpacingGuild);
        if (action == kActionChooseFirmGripBene) {
          faction = static_cast<int>(Faction::kBeneGesserit);
        } else if (action == kActionChooseFirmGripFremen) {
          faction = static_cast<int>(Faction::kFremen);
        }
        ApplyInfluence(*this, current_player_, faction, 1);
      }
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kShiftingAllegiancesSource) {
      SPIEL_CHECK_TRUE(action == kActionChooseShiftingSkip ||
                       (action >= kActionChooseShiftingSourceBase &&
                        action < kActionChooseShiftingSourceBase + kNumFactions));
      if (action == kActionChooseShiftingSkip) {
        AdvanceAfterDecision();
        return;
      }
      const int source_faction = action - kActionChooseShiftingSourceBase;
      SPIEL_CHECK_GT(player.influence[source_faction], 0);
      const PendingContinuation continuation = pending_continuation_;
      SetPendingDecision(*this, PendingDecisionType::kShiftingAllegiancesTarget,
                         continuation, source_faction);
      return;
    }
    if (pending_decision_ == PendingDecisionType::kShiftingAllegiancesTarget) {
      SPIEL_CHECK_GE(action, kActionChooseFactionBase);
      SPIEL_CHECK_LT(action, kActionChooseFactionBase + kNumFactions);
      SPIEL_CHECK_GE(player.spice, 2);
      player.spice -= 2;
      ApplyInfluence(*this, current_player_, pending_arg0_, -1);
      ApplyInfluence(*this, current_player_,
                     action - kActionChooseFactionBase, 2);
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kDemandRespect) {
      SPIEL_CHECK_GE(action, kActionChooseDemandRespectBase);
      SPIEL_CHECK_LT(action, kActionChooseDemandRespectBase + 8);
      const int encoded = action - kActionChooseDemandRespectBase;
      const bool double_gain = encoded >= 4;
      const int faction = encoded % 4;
      if (double_gain) {
        SPIEL_CHECK_GE(player.spice, 2);
        player.spice -= 2;
      }
      ApplyInfluence(*this, current_player_, faction, double_gain ? 2 : 1);
      SPIEL_CHECK_LT(pending_arg0_, player.intrigue.size());
      MoveIntrigueToDiscard(*this, current_player_, pending_arg0_);
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kTestOfHumanity) {
      SPIEL_CHECK_TRUE(action == kActionChooseTestOfHumanityDiscard ||
                       action == kActionChooseTestOfHumanityLoseTroop);
      if (action == kActionChooseTestOfHumanityDiscard) {
        SPIEL_CHECK_FALSE(player.hand.empty());
        SetPendingDecision(*this, PendingDecisionType::kTestOfHumanityDiscardCard,
                           pending_continuation_, pending_arg0_);
        return;
      } else {
        SPIEL_CHECK_GT(player.troops_conflict, 0);
        player.troops_conflict -= 1;
        player.troops_supply += 1;
      }
      const int actor = pending_arg0_;
      const int next_chooser =
          NextTestOfHumanityChooser(*this, actor, current_player_);
      if (next_chooser == -1) {
        current_player_ = actor;
        AdvanceAfterDecision();
      } else {
        current_player_ = next_chooser;
      }
      return;
    }
    if (pending_decision_ == PendingDecisionType::kTestOfHumanityDiscardCard) {
      SPIEL_CHECK_GE(action, kActionChooseDiscardHandBase);
      SPIEL_CHECK_LT(action,
                     kActionChooseDiscardHandBase + kMaxHandCardsForEncoding);
      const int index = action - kActionChooseDiscardHandBase;
      SPIEL_CHECK_LT(index, player.hand.size());
      player.discard.push_back(player.hand[index]);
      player.hand.erase(player.hand.begin() + index);
      const int actor = pending_arg0_;
      const int next_chooser =
          NextTestOfHumanityChooser(*this, actor, current_player_);
      if (next_chooser == -1) {
        current_player_ = actor;
        AdvanceAfterDecision();
      } else {
        current_player_ = next_chooser;
        SetPendingDecision(*this, PendingDecisionType::kTestOfHumanity,
                           pending_continuation_, actor);
      }
      return;
    }
    if (pending_decision_ == PendingDecisionType::kTheVoiceSpace) {
      SPIEL_CHECK_GE(action, kActionChooseBoardSpaceBase);
      SPIEL_CHECK_LT(action, kActionChooseBoardSpaceBase + kNumBoardSpaces);
      const int blocked_space = action - kActionChooseBoardSpaceBase;
      for (int opp = 0; opp < players_.size(); ++opp) {
        if (opp == current_player_) continue;
        players_[opp].next_agent_blocked_space = blocked_space;
      }
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kRecallOwnAgentSpace) {
      SPIEL_CHECK_GE(action, kActionChooseBoardSpaceBase);
      SPIEL_CHECK_LT(action, kActionChooseBoardSpaceBase + kNumBoardSpaces);
      const int recalled_space = action - kActionChooseBoardSpaceBase;
      SPIEL_CHECK_GT(space_agent_counts_[recalled_space][current_player_], 0);
      space_agent_counts_[recalled_space][current_player_] -= 1;
      player.agents_used = std::max(0, player.agents_used - 1);
      ClearPendingDecision(*this);
      return;
    }
    if (pending_decision_ == PendingDecisionType::kSellMelangeAmount) {
      SPIEL_CHECK_GE(action, kActionChooseSellMelangeBase + 2);
      SPIEL_CHECK_LT(action, kActionChooseSellMelangeBase + 6);
      const int spice_paid = action - kActionChooseSellMelangeBase;
      SPIEL_CHECK_GE(player.spice, spice_paid);
      player.spice -= spice_paid;
      player.solari += SellMelangeSolari(spice_paid);
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kCombatDeploy) {
      SPIEL_CHECK_GE(action, kActionChooseCombatDeployBase);
      SPIEL_CHECK_LT(action,
                     kActionChooseCombatDeployBase + kMaxTroopChoiceCount);
      const int deploy = action - kActionChooseCombatDeployBase;
      SPIEL_CHECK_GE(pending_arg0_, deploy);
      SPIEL_CHECK_GE(player.troops_garrison, deploy);
      player.troops_garrison -= deploy;
      player.troops_conflict += deploy;
      RecordTroopDeployment(*this, current_player_, deploy);
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kChooseFactionInfluence) {
      SPIEL_CHECK_GE(action, kActionChooseFactionBase);
      SPIEL_CHECK_LT(action, kActionChooseFactionBase + kNumFactions);
      const int faction = action - kActionChooseFactionBase;
      SPIEL_CHECK_TRUE(FactionAllowed(pending_arg0_, faction));
      const int influence_amount = UnpackFactionChoiceAmount(pending_arg1_);
      const int remaining = UnpackFactionChoiceRemaining(pending_arg1_);
      ApplyInfluence(*this, current_player_, faction, influence_amount);
      if (remaining > 1) {
        pending_arg0_ = MaskWithoutFaction(pending_arg0_, faction);
        pending_arg1_ =
            PackFactionChoiceData(/*influence_amount=*/1, remaining - 1);
      } else {
        AdvanceAfterDecision();
      }
      return;
    }
    if (pending_decision_ == PendingDecisionType::kChooseTrashCard) {
      if (action == kActionChooseTrashSkip) {
        SPIEL_CHECK_TRUE(pending_arg0_ != 0 || TrashableCardCount(player) == 0);
        AdvanceAfterDecision();
        return;
      }
      int zone = -1;
      int index = -1;
      if (action >= kActionChooseTrashHandBase &&
          action < kActionChooseTrashHandBase + kMaxHandCardsForEncoding) {
        zone = 0;
        index = action - kActionChooseTrashHandBase;
        SPIEL_CHECK_LT(index, player.hand.size());
      } else if (action >= kActionChooseTrashDiscardBase &&
                 action < kActionChooseTrashDiscardBase + kMaxHandCardsForEncoding) {
        zone = 1;
        index = action - kActionChooseTrashDiscardBase;
        SPIEL_CHECK_LT(index, player.discard.size());
      } else {
        SPIEL_CHECK_GE(action, kActionChooseTrashPlayedBase);
        SPIEL_CHECK_LT(action,
                       kActionChooseTrashPlayedBase + kMaxHandCardsForEncoding);
        zone = 2;
        index = action - kActionChooseTrashPlayedBase;
        SPIEL_CHECK_LT(index, player.played_agent_cards.size());
      }
      const bool gene_has_other_bg =
          pending_arg1_ == 1 &&
          CountFactionCardsInPlay(player, static_cast<int>(Faction::kBeneGesserit)) >= 2;
      TrashCardFromZone(*this, current_player_, zone, index);
      if (gene_has_other_bg) {
        player.spice += 2;
      } else if (pending_arg1_ == 2) {
        DrawCardToHand(*this, current_player_);
        DrawCardToHand(*this, current_player_);
      }
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kChooseDiscardCard) {
      SPIEL_CHECK_GE(action, kActionChooseDiscardHandBase);
      SPIEL_CHECK_LT(action,
                     kActionChooseDiscardHandBase + kMaxHandCardsForEncoding);
      const int index = action - kActionChooseDiscardHandBase;
      SPIEL_CHECK_LT(index, player.hand.size());
      player.discard.push_back(player.hand[index]);
      player.hand.erase(player.hand.begin() + index);
      if (pending_arg1_ > 1 && !player.hand.empty()) {
        pending_arg1_ -= 1;
        return;
      }
      const int actor = pending_arg0_;
      const int next = NextOpponentWithHand(*this, actor, current_player_);
      if (next == -1) {
        current_player_ = actor;
        AdvanceAfterDecision();
      } else {
        current_player_ = next;
        pending_arg1_ =
            std::min(2, static_cast<int>(players_[next].hand.size()));
      }
      return;
    }
    if (pending_decision_ == PendingDecisionType::kKwisatzSourceSpace) {
      SPIEL_CHECK_GE(action, kActionChooseBoardSpaceBase);
      SPIEL_CHECK_LT(action, kActionChooseBoardSpaceBase + kNumBoardSpaces);
      const int source_space = action - kActionChooseBoardSpaceBase;
      const SpaceId destination = static_cast<SpaceId>(pending_arg0_);
      SPIEL_CHECK_NE(source_space, pending_arg0_);
      SPIEL_CHECK_GT(
          space_agent_counts_[source_space][current_player_], 0);
      space_agent_counts_[source_space][current_player_] -= 1;
      ClearPendingDecision(*this);
      CompleteAgentAction(*this, current_player_, pending_arg1_, destination);
      return;
    }
    if (pending_decision_ == PendingDecisionType::kModalChoice) {
      SPIEL_CHECK_TRUE(action == kActionChooseModalA ||
                       action == kActionChooseModalB ||
                       action == kActionChooseModalC);
      switch (pending_arg0_) {
        case kModalBeneGesseritSister:
          if (action == kActionChooseModalA) {
            player.reveal_persuasion += 2;
          } else {
            player.combat_swords += 2;
          }
          AdvanceAfterDecision();
          return;
        case kModalPoisonSnooper:
          if (action == kActionChooseModalA) {
            DrawCardsForCurrentPhase(*this, current_player_, 1);
          } else {
            SPIEL_CHECK_FALSE(player.deck.empty());
            player.deck.pop_back();
          }
          AdvanceAfterDecision();
          return;
        case kModalDuncanIdaho:
          if (action == kActionChooseModalB) {
            SPIEL_CHECK_GE(player.water, 1);
            player.water -= 1;
            const int gain = std::min(1, player.troops_supply);
            player.troops_supply -= gain;
            player.troops_garrison += gain;
            continuation_arg_ += gain;
            DrawCardToHand(*this, current_player_);
          }
          AdvanceAfterDecision();
          return;
        case kModalImperialSpy:
          if (action == kActionChooseModalB &&
              !player.played_agent_cards.empty()) {
            const int imperial_spy = player.played_agent_cards.back();
            player.played_agent_cards.pop_back();
            HandleTrashedCard(*this, current_player_, imperial_spy);
            DrawIntrigue(*this, current_player_);
          }
          AdvanceAfterDecision();
          return;
        case kModalSpiceSmugglers:
          if (action == kActionChooseModalB) {
            SPIEL_CHECK_GE(player.spice, 2);
            player.spice -= 2;
            ApplyInfluence(*this, current_player_,
                           static_cast<int>(Faction::kSpacingGuild), 1);
            player.solari += 3;
          }
          AdvanceAfterDecision();
          return;
        case kModalFremenCamp:
          if (action == kActionChooseModalB) {
            SPIEL_CHECK_GE(player.spice, 2);
            player.spice -= 2;
            const int gain = std::min(3, player.troops_supply);
            player.troops_supply -= gain;
            player.troops_garrison += gain;
            continuation_arg_ += gain;
          }
          AdvanceAfterDecision();
          return;
        case kModalGuildAmbassadorReveal:
          if (action == kActionChooseModalB) {
            SPIEL_CHECK_GE(player.spice, 3);
            player.spice -= 3;
            player.score += 1;
          }
          AdvanceAfterDecision();
          return;
        case kModalOpulenceReveal:
          if (action == kActionChooseModalB) {
            SPIEL_CHECK_GE(player.solari, 6);
            player.solari -= 6;
            player.score += 1;
          }
          AdvanceAfterDecision();
          return;
        case kModalMasterTactician:
          if (action == kActionChooseModalA) {
            player.combat_swords += 3;
            AdvanceAfterDecision();
          } else {
            SetPendingDecision(*this, PendingDecisionType::kCountChoice,
                               PendingContinuation::kNone,
                               kCountMasterTacticianRetreat,
                               std::min(3, player.troops_conflict));
          }
          return;
        case kModalCloakAndDaggerThird:
          if (action == kActionChooseModalA) {
            DrawIntrigue(*this, current_player_);
          } else {
            player.spice += 1;
          }
          AdvanceAfterDecision();
          return;
        case kModalGurneyHalleckReveal:
          if (action == kActionChooseModalB) {
            SPIEL_CHECK_GE(player.solari, 3);
            player.solari -= 3;
            const int gain = std::min(2, player.troops_supply);
            player.troops_supply -= gain;
            player.troops_garrison += gain;
            SetPendingDecision(*this, PendingDecisionType::kCountChoice,
                               PendingContinuation::kContinueRevealResolution,
                               kCountGurneyDeploy, gain);
          } else {
            AdvanceAfterDecision();
          }
          return;
        default:
          break;
      }
    }
    if (pending_decision_ == PendingDecisionType::kCountChoice) {
      SPIEL_CHECK_GE(action, kActionChooseCombatDeployBase);
      SPIEL_CHECK_LT(action,
                     kActionChooseCombatDeployBase + kMaxTroopChoiceCount);
      const int count = action - kActionChooseCombatDeployBase;
      SPIEL_CHECK_LE(count, pending_arg1_);
      if (pending_arg0_ == kCountScoutRetreat ||
          pending_arg0_ == kCountChaniRetreat ||
          pending_arg0_ == kCountMasterTacticianRetreat) {
        RetreatTroopsToGarrison(*this, current_player_, count);
      } else if (pending_arg0_ == kCountGunThopterDeploy ||
                 pending_arg0_ == kCountRapidMobilization ||
                 pending_arg0_ == kCountReinforcementsDeploy ||
                 pending_arg0_ == kCountGurneyDeploy) {
        SPIEL_CHECK_GE(player.troops_garrison, count);
        player.troops_garrison -= count;
        player.troops_conflict += count;
        RecordTroopDeployment(*this, current_player_, count);
      }
      AdvanceAfterDecision();
      return;
    }
    if (pending_decision_ == PendingDecisionType::kRewardChoice) {
      SPIEL_CHECK_EQ(pending_arg0_, kRewardBattleForArrakeenSecond);
      SPIEL_CHECK_TRUE(action == kActionChooseModalA || action == kActionChooseModalB ||
                       action == kActionChooseModalC);
      int option_bit = 0;
      if (action == kActionChooseModalA) {
        option_bit = 1;
        DrawIntrigue(*this, current_player_);
      } else if (action == kActionChooseModalB) {
        option_bit = 2;
        player.spice += 2;
      } else {
        option_bit = 4;
        player.solari += 3;
      }
      pending_arg1_ |= option_bit;
      const int chosen_count =
          ((pending_arg1_ & 1) ? 1 : 0) + ((pending_arg1_ & 2) ? 1 : 0) +
          ((pending_arg1_ & 4) ? 1 : 0);
      if (chosen_count >= 2) {
        AdvanceAfterDecision();
      }
      return;
    }
    if (pending_decision_ == PendingDecisionType::kBaronFaction) {
      SPIEL_CHECK_GE(action, kActionChooseFactionBase);
      SPIEL_CHECK_LT(action, kActionChooseFactionBase + kNumFactions);
      const int faction = action - kActionChooseFactionBase;
      SPIEL_CHECK_TRUE(FactionAllowed(pending_arg0_, faction));
      player.hidden_factions[pending_arg1_] = faction;
      if (pending_arg1_ == 0) {
        SetPendingDecision(*this, PendingDecisionType::kBaronFaction,
                           PendingContinuation::kNone,
                           MaskWithoutFaction(pending_arg0_, faction),
                           /*slot=*/1);
      } else {
        ClearPendingDecision(*this);
        current_player_ = first_player_;
      }
      return;
    }
  }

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
        if (!HasPendingDecision(*this)) RecallAndAdvanceRound();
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
    if (HasPendingDecision(*this)) return;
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
    if (action >= kActionBuyBase && action <= kBuyManipulatedCard) {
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
      } else if (action == kBuyManipulatedCard) {
        card_index = player.manipulated_card;
        cost = std::max(0, ManualPersuasionCost(card_index) - 1);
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
      if (action == kBuyManipulatedCard) player.manipulated_card = -1;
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
    SPIEL_CHECK_FALSE(HasAnyRemainingAgentPlacement(*this, current_player_));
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
  const bool moves_existing_agent =
      HasSpecialRule(card, CardSpecialRule::kKwisatzHaderach);

  int solari_cost = SpaceSolariCost(*this, current_player_, space);
  player.solari -= solari_cost;
  player.spice -= kSpaceSpecs[space].spice_cost;
  player.water -= kSpaceSpecs[space].water_cost;
  if (solari_cost > 0 && IsCountIlban(player)) {
    DrawCardToHand(*this, current_player_);
  }

  player.played_agent_cards.push_back(card);
  player.hand.erase(player.hand.begin() + hand_index);
  if (moves_existing_agent) {
    SetPendingDecision(*this, PendingDecisionType::kKwisatzSourceSpace,
                       PendingContinuation::kNone, static_cast<int>(space),
                       card);
    return;
  } else {
    player.agents_used += 1;
  }
  CompleteAgentAction(*this, current_player_, card, space);
}

std::shared_ptr<algorithms::Evaluator> MakeDuneImperiumHeuristicEvaluator() {
  return std::make_shared<DuneHeuristicEvaluator>();
}

}  // namespace dune_imperium
}  // namespace open_spiel
