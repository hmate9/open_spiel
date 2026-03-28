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

#ifndef OPEN_SPIEL_GAMES_DUNE_IMPERIUM_DUNE_IMPERIUM_H_
#define OPEN_SPIEL_GAMES_DUNE_IMPERIUM_DUNE_IMPERIUM_H_

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/spiel.h"

namespace open_spiel {

namespace algorithms {
class Evaluator;
}

namespace dune_imperium {

inline constexpr int kMaxPlayers = 4;
inline constexpr int kNumFactions = 4;
inline constexpr int kNumControlSpaces = 3;
inline constexpr int kNumBoardSpaces = 22;
inline constexpr int kImperiumRowSize = 5;
inline constexpr int kObservationTensorSize = 512;

enum class ReturnMode {
  kFinalVp = 0,
  kWinLoss = 1,
};

enum class Phase {
  kSetupChance = 0,
  kPlayerTurns = 1,
  kRevealTurn = 2,
  kCombatIntrigue = 3,
  kTerminal = 4,
};

enum class PendingDecisionType {
  kNone = 0,
  kHelenaManipulateRow = 1,
  kOtherMemory = 2,
  kBypassProtocol = 3,
  kGuildAmbassador = 4,
  kFirmGrip = 5,
  kShiftingAllegiancesSource = 6,
  kShiftingAllegiancesTarget = 7,
  kDemandRespect = 8,
  kTestOfHumanity = 9,
  kTheVoiceSpace = 10,
  kRecallOwnAgentSpace = 11,
  kSellMelangeAmount = 12,
  kCombatDeploy = 13,
  kChooseFactionInfluence = 14,
  kChooseTrashCard = 15,
  kChooseDiscardCard = 16,
  kKwisatzSourceSpace = 17,
  kTestOfHumanityDiscardCard = 18,
  kModalChoice = 19,
  kCountChoice = 20,
  kRewardChoice = 21,
  kBaronFaction = 22,
};

enum class PendingContinuation {
  kNone = 0,
  kFinishAgentAction = 1,
  kFinishConflict = 2,
  kFinishAgentActionWithCombatDeploy = 3,
  kContinueRevealResolution = 4,
  kContinueQueuedDecisions = 5,
};

enum class Faction {
  kEmperor = 0,
  kSpacingGuild = 1,
  kBeneGesserit = 2,
  kFremen = 3,
};

struct DunePlayerState {
  int leader = -1;
  int score = 0;
  int solari = 0;
  int spice = 0;
  int water = 0;
  std::array<int, kNumFactions> influence{};
  std::array<bool, kNumFactions> influence_vp_awarded{};
  std::array<bool, kNumControlSpaces> controls{};
  std::vector<int> deck;
  std::vector<int> discard;
  std::vector<int> hand;
  std::vector<int> intrigue;
  std::vector<int> played_agent_cards;
  std::vector<int> revealed_cards;
  std::array<int, 2> hidden_factions{{-1, -1}};
  int troops_supply = 9;
  int troops_garrison = 3;
  int troops_conflict = 0;
  int combat_swords = 0;
  int reveal_persuasion = 0;
  int pending_reveal_persuasion_bonus = 0;
  int spice_must_flow_discount = 0;
  int imperium_discount = 0;
  int manipulated_card = -1;
  int next_agent_blocked_space = -1;
  int agents_total = 2;
  int agents_used = 0;
  int troops_deployed_this_turn = 0;
  bool acquire_to_topdeck_this_reveal = false;
  bool dispatch_envoy_active = false;
  bool high_council = false;
  bool ignore_agent_occupancy_this_turn = false;
  bool swordmaster = false;
  bool has_mentat = false;
  bool revealed = false;
  bool baron_bonus_revealed = false;
  bool guaranteed_mentat_next_round = false;
};

class DuneImperiumGame;

class DuneImperiumState : public State {
 public:
  explicit DuneImperiumState(std::shared_ptr<const Game> game);
  DuneImperiumState(const DuneImperiumState& other);

  Player CurrentPlayer() const override;
  std::string ActionToString(Player player, Action action) const override;
  std::vector<std::pair<Action, double>> ChanceOutcomes() const override;
  std::string ToString() const override;
  bool IsTerminal() const override;
  std::vector<double> Returns() const override;
  std::string InformationStateString(Player player) const override;
  absl::string_view InformationStateStringView(Player player) const override;
  std::array<uint64_t, 2> InformationStateHash(Player player) const override;
  std::string ObservationString(Player player) const override;
  absl::string_view ObservationStringView(Player player) const override;
  std::array<uint64_t, 2> ObservationHash(Player player) const override;
  void ObservationTensor(Player player,
                         absl::Span<float> values) const override;
  std::unique_ptr<State> ResampleFromInfostate(
      int player_id, std::function<double()> rng) const override;
  std::unique_ptr<State> Clone() const override;
  std::vector<Action> LegalActions() const override;
  absl::Span<const Action> LegalActionsView() const override;
  std::string Serialize() const override;
  std::array<uint64_t, 2> GuidedEvaluatorCacheKey() const;

 protected:
  void DoApplyAction(Action action) override;

 private:
  friend class DuneImperiumGame;

 public:
  // Exposed to translation-unit helper functions in the implementation file.
  const DuneImperiumGame& parent_game_;
  std::mt19937& rng() { return rng_; }
  const std::mt19937& rng() const { return rng_; }
  Phase phase_ = Phase::kSetupChance;
  int round_ = 0;
  int first_player_ = 0;
  int current_player_ = 0;
  int combat_priority_player_ = 0;
  int consecutive_combat_passes_ = 0;
  PendingDecisionType pending_decision_ = PendingDecisionType::kNone;
  PendingContinuation pending_continuation_ = PendingContinuation::kNone;
  int continuation_arg_ = 0;
  int pending_arg0_ = 0;
  int pending_arg1_ = 0;
  int reveal_resolution_index_ = -1;
  int current_conflict_ = -1;
  int current_conflict_control_space_ = -1;
  int most_recent_reveal_player_ = -1;
  int high_council_seats_taken_ = 0;
  std::array<int, kImperiumRowSize> imperium_row_{};
  std::array<int, kNumFactions> alliance_owner_{};
  std::array<int, kNumControlSpaces> control_owner_{};
  std::array<int, 3> maker_bonus_spice_{};
  std::array<std::array<int, kMaxPlayers>, kNumBoardSpaces> space_agent_counts_{};
  std::vector<int> imperium_deck_;
  std::vector<int> intrigue_deck_;
  std::vector<int> intrigue_discard_;
  std::vector<int> conflict_deck_;
  std::vector<std::array<int, 5>> queued_decisions_;
  std::vector<DunePlayerState> players_;

  void ApplySetupChance();
  void StartRound();
  void AdvanceAfterDecision();
  void BeginRevealTurn(int player);
  void ContinueRevealResolution(int player);
  void EndRevealTurn(int player);
  void EnterCombatPhase();
  void ResolveConflict();
  void RecallAndAdvanceRound();
  void MoveToNextCombatPlayer();
  void InvalidateCachedViews() const;

 private:
  std::mt19937 rng_;
  mutable bool legal_actions_cache_valid_ = false;
  mutable std::vector<Action> legal_actions_cache_;
  mutable std::array<bool, kMaxPlayers> observation_cache_valid_{};
  mutable std::array<std::string, kMaxPlayers> observation_cache_{};
  mutable std::array<bool, kMaxPlayers> observation_hash_cache_valid_{};
  mutable std::array<std::array<uint64_t, 2>, kMaxPlayers>
      observation_hash_cache_{};
  mutable std::array<bool, kMaxPlayers> information_state_cache_valid_{};
  mutable std::array<std::string, kMaxPlayers> information_state_cache_{};
  mutable std::array<bool, kMaxPlayers> information_state_hash_cache_valid_{};
  mutable std::array<std::array<uint64_t, 2>, kMaxPlayers>
      information_state_hash_cache_{};
};

class DuneImperiumGame : public Game {
 public:
  explicit DuneImperiumGame(const GameParameters& params);

  int NumDistinctActions() const override;
  std::unique_ptr<State> NewInitialState() const override;
  int MaxChanceOutcomes() const override { return 1; }
  int MaxGameLength() const override { return 400; }
  int MaxChanceNodesInHistory() const override { return 1; }
  int NumPlayers() const override { return players_; }
  double MinUtility() const override;
  double MaxUtility() const override;
  std::vector<int> ObservationTensorShape() const override {
    return {kObservationTensorSize};
  }
  std::unique_ptr<State> DeserializeState(
      const std::string& str) const override;
  std::string GetRNGState() const override;
  void SetRNGState(const std::string& rng_state) const override;

  int players() const { return players_; }
  ReturnMode return_mode() const { return return_mode_; }
  int leader_for_player(int player) const { return leader_for_player_[player]; }
  int seed() const { return seed_; }

 private:
  int players_;
  ReturnMode return_mode_;
  std::array<int, kMaxPlayers> leader_for_player_{};
  mutable int seed_;
};

std::shared_ptr<algorithms::Evaluator> MakeDuneImperiumHeuristicEvaluator();

}  // namespace dune_imperium
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_DUNE_IMPERIUM_DUNE_IMPERIUM_H_
