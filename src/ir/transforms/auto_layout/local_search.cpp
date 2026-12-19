/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/search.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace pypto::ir::auto_layout::detail {

namespace {
bool BetterGain(LayoutSearchScore lhs, LayoutSearchScore rhs, double tolerance = 0.0) {
  if (lhs.violations != rhs.violations) return lhs.violations > rhs.violations;
  return lhs.cycles > rhs.cycles + tolerance;
}

constexpr LayoutSearchScore kWorstGain{std::numeric_limits<int64_t>::min(),
                                       -std::numeric_limits<double>::infinity()};

// The tournament stores one exact maximum per unlocked operation. Leaf order is the
// original FM scan order, and equal gains pick the earlier operation/configuration.
// When tolerance could prevent that maximum from winning, replay the ordered scan
// from cached gains, pruning any subtree whose maximum cannot improve the incumbent.
class FMMoveFrontier {
 public:
  static constexpr uint16_t kNoChoice = std::numeric_limits<uint16_t>::max();

  struct Move {
    size_t local = 0;
    uint16_t choice = kNoChoice;
    LayoutSearchScore gain = kWorstGain;
  };

  FMMoveFrontier(const IncrementalState& state, const std::vector<OpId>& ops,
                 const LayoutSolverConfig& config, int64_t& evaluated_moves)
      : state_(state),
        ops_(ops),
        config_(config),
        evaluated_moves_(evaluated_moves),
        before_best_(ops.size()) {
    while (leaf_base_ < ops.size()) leaf_base_ *= 2;
    tree_.resize(2 * leaf_base_);
    offsets_.reserve(ops.size() + 1);
    offsets_.push_back(0);
    for (OpId op : ops) offsets_.push_back(offsets_.back() + state.Problem().Ops()[op].costs.size());
    gains_.resize(offsets_.back());
  }

  void Reset() { std::fill(tree_.begin(), tree_.end(), Move{}); }

  [[nodiscard]] bool Active(size_t local) const { return tree_[leaf_base_ + local].choice != kNoChoice; }
  [[nodiscard]] bool Empty() const { return tree_[1].choice == kNoChoice; }

  bool Refresh(size_t local) {
    if (!Evaluate(local)) return false;
    UpdatePath(local);
    return true;
  }

  void Lock(size_t local) {
    if (!Active(local)) return;
    tree_[leaf_base_ + local] = {};
    UpdatePath(local);
  }

  [[nodiscard]] Move Best() const {
    const Move winner = tree_[1];
    size_t first_node = 1;
    while (first_node < leaf_base_) {
      first_node *= 2;
      if (tree_[first_node].choice == kNoChoice) ++first_node;
    }
    const size_t first = first_node - leaf_base_;
    const uint16_t first_choice = state_.Choices()[ops_[first]] == 0 ? 1 : 0;
    Move best{first, first_choice, gains_[offsets_[first] + first_choice]};
    // An unordered cycle comparison can only affect moves with equal feasibility.
    if (std::isnan(best.gain.cycles) && best.gain.violations == winner.gain.violations) return best;
    if (config_.tolerance == 0.0 || (best.local == winner.local && best.choice == winner.choice)) {
      return winner;
    }

    // If the maximum beats every preceding alternative by more than tolerance,
    // the scan must accept it and cannot replace it. Query only the left siblings
    // on its path and the cached prefix within its operation.
    auto before = before_best_[winner.local];
    for (size_t node = leaf_base_ + winner.local; node > 1; node /= 2) {
      if ((node & 1) != 0 && BetterGain(tree_[node - 1].gain, before)) before = tree_[node - 1].gain;
    }
    if (BetterGain(winner.gain, before, config_.tolerance)) return winner;
    Scan(1, best);
    return best;
  }

 private:
  bool Evaluate(size_t local) {
    const OpId op = ops_[local];
    const uint16_t current = state_.Choices()[op];
    Move winner{local, kNoChoice, kWorstGain};
    const auto num_choices = static_cast<uint16_t>(offsets_[local + 1] - offsets_[local]);
    for (uint16_t q = 0; q < num_choices; ++q) {
      if (q == current) continue;
      if (evaluated_moves_ >= config_.max_evaluations) return false;
      ++evaluated_moves_;
      const auto gain = state_.GainScore(op, q);
      gains_[offsets_[local] + q] = gain;
      // Ignore NaNs for maxima. Best() separately handles a NaN in the first
      // unlocked candidate, which is the only way the ordered scan can pick one.
      if (winner.choice == kNoChoice || BetterGain(gain, winner.gain)) {
        before_best_[local] = winner.gain;
        winner = {local, q,
                  std::isnan(gain.cycles) ? LayoutSearchScore{gain.violations, kWorstGain.cycles} : gain};
      }
    }
    tree_[leaf_base_ + local] = winner;
    return true;
  }

  void UpdateNode(size_t node) {
    const Move left = tree_[2 * node];
    const Move right = tree_[2 * node + 1];
    tree_[node] = left.choice == kNoChoice || BetterGain(right.gain, left.gain) ? right : left;
  }

  void UpdatePath(size_t local) {
    for (size_t node = (leaf_base_ + local) / 2; node > 0; node /= 2) UpdateNode(node);
  }

  void Scan(size_t node, Move& best) const {
    if (!BetterGain(tree_[node].gain, best.gain, config_.tolerance)) return;
    if (node < leaf_base_) {
      Scan(2 * node, best);
      Scan(2 * node + 1, best);
      return;
    }
    const size_t local = node - leaf_base_;
    const uint16_t current = state_.Choices()[ops_[local]];
    const auto num_choices = static_cast<uint16_t>(offsets_[local + 1] - offsets_[local]);
    for (uint16_t q = 0; q < num_choices; ++q) {
      const auto gain = gains_[offsets_[local] + q];
      if (q != current && BetterGain(gain, best.gain, config_.tolerance)) best = {local, q, gain};
    }
  }

  const IncrementalState& state_;
  const std::vector<OpId>& ops_;
  const LayoutSolverConfig& config_;
  int64_t& evaluated_moves_;
  size_t leaf_base_ = 1;
  std::vector<Move> tree_;
  std::vector<size_t> offsets_;
  std::vector<LayoutSearchScore> gains_;
  std::vector<LayoutSearchScore> before_best_;
};

// The group neighborhood proposes one configuration per changing consumer for
// each common target layout. Rank matching configurations outside the shared
// factor, then score the assembled proposal on all factors jointly.
class FMFanoutFrontier {
 public:
  struct Proposal {
    ValueId value = 0;
    std::vector<IndexedProblem::ValueInfo::Consumer> changing_consumers;
    std::vector<IncrementalState::ChoiceChange> choices;
    IncrementalState::BlockEvaluation evaluation;
    long double rebased_gain = 0.0L;
    int64_t rebased_violation_reduction = 0;
    long double rounding_margin = 0.0L;
    long double rounding_margin_per_lock = 0.0L;
    LayoutSearchScore priority;
    bool unique_choices = false;
    bool needs_restaging = false;
  };

  FMFanoutFrontier(const IncrementalState& state, const std::vector<ValueId>& comp_factors,
                   const LayoutSolverConfig& config, int64_t& evaluated_moves)
      : state_(state), config_(config), evaluated_moves_(evaluated_moves) {
    const auto& problem = state.Problem();
    auto fanouts = comp_factors;
    std::sort(fanouts.begin(), fanouts.end());
    for (ValueId value : fanouts) {
      const auto& info = problem.Values()[value];
      if (info.consumers.size() < 2 || info.common_consumer_layouts == 0) continue;
      const auto movable_consumers =
          std::count_if(info.consumers.begin(), info.consumers.end(),
                        [&](const auto& consumer) { return problem.Ops()[consumer.op_id].costs.size() > 1; });
      if (movable_consumers < 2) continue;

      const size_t index = groups_.size();
      groups_.emplace_back(value, info.boundary_counts.size());
      group_by_value_.emplace(value, index);
      const auto add_dependency = [&](ValueId factor) {
        auto& dependents = dependents_by_factor_[factor];
        if (dependents.empty() || dependents.back() != index) dependents.push_back(index);
      };
      for (const auto& consumer : info.consumers) {
        const auto& op = problem.Ops()[consumer.op_id];
        if (op.costs.size() == 1) continue;
        // A factor may affect either choice ranking or the exact joint gain.
        // All configurations of an operation have the same factor scope.
        add_dependency(op.output_value);
        for (const auto& use : op.config_uses.front()) add_dependency(use.value_id);
      }
    }
  }

  void Reset() {
    scores_.clear();
    dirty_.clear();
    for (auto& group : groups_) {
      const auto& info = state_.Problem().Values()[group.value];
      group.allowed_targets = info.common_consumer_layouts;
      group.scored_targets = 0;
      group.rebased_target = 0;
      group.admitted = false;
      for (auto& proposal : group.proposals) proposal = {};
    }
  }

  void Admit(ValueId value) {
    const auto it = group_by_value_.find(value);
    if (it == group_by_value_.end()) return;
    auto& group = groups_[it->second];
    if (group.admitted || group.allowed_targets == 0) return;
    group.admitted = true;
    std::fill(group.consumers_at_target.begin(), group.consumers_at_target.end(), 0);
    for (const auto& consumer : state_.Problem().Values()[value].consumers) {
      const auto& op = state_.Problem().Ops()[consumer.op_id];
      const uint64_t mask = op.config_uses[state_.Choices()[consumer.op_id]][consumer.input_slot].demand_mask;
      if (IsSingleLayout(mask)) ++group.consumers_at_target[__builtin_ctzll(mask)];
    }
    dirty_.insert(it->second);
  }

  void Lock(OpId op_id, uint16_t new_choice, std::optional<LayoutSearchScore> singleton_gain) {
    const auto& op = state_.Problem().Ops()[op_id];
    const auto& old_uses = op.config_uses[state_.Choices()[op_id]];
    const auto& new_uses = op.config_uses[new_choice];
    for (size_t slot = 0; slot < old_uses.size(); ++slot) {
      const auto it = group_by_value_.find(old_uses[slot].value_id);
      if (it == group_by_value_.end()) continue;
      auto& group = groups_[it->second];
      const uint64_t old_mask = old_uses[slot].demand_mask;
      const uint64_t new_mask = new_uses[slot].demand_mask;
      // Locked consumers may stay in a proposal only if they already request
      // precisely its target. Track that constraint without scanning the group.
      const uint64_t allowed = group.allowed_targets & (IsSingleLayout(new_mask) ? new_mask : 0);
      if (group.admitted && (allowed != group.allowed_targets || old_mask != new_mask)) {
        dirty_.insert(it->second);
      }
      if (singleton_gain && old_mask != new_mask && (allowed & group.scored_targets) != 0) {
        auto& proposal = group.proposals[__builtin_ctzll(allowed)];
        if (proposal.unique_choices && std::isfinite(proposal.priority.cycles) &&
            std::isfinite(proposal.rounding_margin_per_lock)) {
          // The indexed consumer order and every subsequent filter preserve OpId order.
          const IncrementalState::ChoiceChange move{op_id, new_choice};
          const auto member = std::lower_bound(proposal.choices.begin(), proposal.choices.end(), move);
          if (member != proposal.choices.end() && *member == move) {
            // This singleton reached the same choice as the cached proposal.
            // Each remaining member has a unique choice, so the proposal's
            // endpoint survives unchanged even when side factors are shared.
            group.rebased_target = allowed;
            proposal.rebased_gain -= singleton_gain->cycles;
            proposal.rebased_violation_reduction -= singleton_gain->violations;
            proposal.rounding_margin += proposal.rounding_margin_per_lock;
          }
        }
      }
      group.allowed_targets = allowed;
      if (group.admitted && old_mask != new_mask) {
        if (IsSingleLayout(old_mask)) --group.consumers_at_target[__builtin_ctzll(old_mask)];
        if (IsSingleLayout(new_mask)) ++group.consumers_at_target[__builtin_ctzll(new_mask)];
      }
    }
  }

  void Invalidate(ValueId factor) {
    const auto it = dependents_by_factor_.find(factor);
    if (it == dependents_by_factor_.end()) return;
    for (size_t index : it->second) {
      if (groups_[index].admitted && groups_[index].allowed_targets != 0) dirty_.insert(index);
    }
  }

  bool Refresh() {
    for (size_t index : dirty_) {
      auto& group = groups_[index];
      const uint64_t rebased_target = std::exchange(group.rebased_target, 0);
      while (group.scored_targets != 0) {
        const auto target = static_cast<uint16_t>(__builtin_ctzll(group.scored_targets));
        auto& proposal = group.proposals[target];
        scores_.erase({proposal.priority, index, target});
        if ((rebased_target & (uint64_t{1} << target)) == 0) {
          proposal.choices.clear();
          proposal.evaluation = {};
        }
        group.scored_targets &= group.scored_targets - 1;
      }

      const auto& info = state_.Problem().Values()[group.value];
      uint64_t targets = group.allowed_targets;
      while (targets != 0) {
        const auto target = static_cast<uint16_t>(__builtin_ctzll(targets));
        const uint64_t bit = uint64_t{1} << target;
        targets &= targets - 1;
        const size_t block_size = info.consumers.size() - group.consumers_at_target[target];
        if (block_size < 2) continue;
        auto& proposal = group.proposals[target];
        if (rebased_target == bit) {
          // Treat a rebased score as an upper bound. An ambiguous comparison
          // or potential winner forces a fresh exact score before selection.
          const auto upper = static_cast<double>(proposal.rebased_gain + proposal.rounding_margin);
          proposal.priority = {proposal.rebased_violation_reduction,
                               std::nextafter(upper, std::numeric_limits<double>::infinity())};
          proposal.needs_restaging = true;
        } else if (!Evaluate(group.value, bit, block_size, proposal)) {
          return false;
        }
        if (std::isnan(proposal.priority.cycles)) continue;
        group.scored_targets |= bit;
        scores_.insert({proposal.priority, index, target});
      }
    }
    dirty_.clear();
    return true;
  }

  bool Best(LayoutSearchScore singleton_gain, const Proposal*& winner) {
    winner = nullptr;
    while (!scores_.empty() && BetterGain(scores_.begin()->gain, singleton_gain, config_.tolerance)) {
      const auto score = *scores_.begin();
      auto& group = groups_[score.group];
      auto& proposal = group.proposals[score.target];
      if (!proposal.needs_restaging) {
        winner = &proposal;
        return true;
      }
      const auto& info = state_.Problem().Values()[group.value];
      const auto charge =
          static_cast<int64_t>(info.consumers.size() - group.consumers_at_target[score.target]);
      if (charge > config_.max_evaluations - evaluated_moves_) return false;
      evaluated_moves_ += charge;
      auto& choices = proposal.choices;
      const auto already_applied = [&](const auto& choice) {
        return state_.Choices()[choice.first] == choice.second;
      };
      choices.erase(std::remove_if(choices.begin(), choices.end(), already_applied), choices.end());
      scores_.erase(scores_.begin());
      SetExactScore(proposal);
      if (!std::isnan(proposal.priority.cycles)) {
        scores_.insert({proposal.priority, score.group, score.target});
      } else {
        group.scored_targets &= ~(uint64_t{1} << score.target);
      }
    }
    return true;
  }

 private:
  struct Group {
    Group(ValueId value, size_t layout_count)
        : value(value), consumers_at_target(layout_count), proposals(layout_count) {}

    ValueId value;
    uint64_t allowed_targets = 0;
    uint64_t scored_targets = 0;
    uint64_t rebased_target = 0;
    bool admitted = false;
    std::vector<size_t> consumers_at_target;
    std::vector<Proposal> proposals;
  };

  struct Score {
    LayoutSearchScore gain;
    size_t group;
    uint16_t target;

    bool operator<(const Score& other) const {
      if (gain.violations != other.gain.violations || gain.cycles != other.gain.cycles) {
        return BetterGain(gain, other.gain);
      }
      return std::tie(group, target) < std::tie(other.group, other.target);
    }
  };

  static bool IsSingleLayout(uint64_t mask) { return mask != 0 && (mask & (mask - 1)) == 0; }

  void SetExactScore(Proposal& proposal) {
    proposal.evaluation = state_.EvaluateBlock(proposal.choices);
    proposal.priority = {proposal.evaluation.violation_reduction, proposal.evaluation.gain};
    proposal.rebased_gain = proposal.priority.cycles;
    proposal.rebased_violation_reduction = proposal.priority.violations;
    proposal.needs_restaging = false;
    if (!proposal.unique_choices) return;

    // Factor evaluation can add and remove conversions in either order.
    // Bound intermediate magnitudes by the cost of every layout in a row,
    // plus any multi-representation penalty, including currently absent costs.
    const auto& problem = state_.Problem();
    long double scale = 1.0L;
    for (const auto& [op, choice] : proposal.choices) {
      const auto& costs = problem.Ops()[op].costs;
      scale += std::max(costs[choice], costs[state_.Choices()[op]]);
    }
    for (const auto& factor : proposal.evaluation.factors) {
      const auto& info = problem.Values()[factor.value];
      scale += static_cast<long double>(info.max_conversion_cost) * info.boundary_counts.size();
      if (info.forbid_multi_rep) {
        scale += std::abs(problem.Penalty());
      }
    }
    // Allow for rounding in the original and re-evaluated sums and in the
    // singleton gain. Each factor contributes at most 64 demand terms.
    const long double unit = std::numeric_limits<double>::epsilon() * scale;
    const size_t terms = proposal.choices.size() + proposal.evaluation.factors.size();
    proposal.rounding_margin_per_lock = unit * (256.0L + 8.0L * terms);
    proposal.rounding_margin = proposal.rounding_margin_per_lock;
  }

  bool Evaluate(ValueId value, uint64_t target, size_t block_size, Proposal& proposal) {
    const auto charge = static_cast<int64_t>(block_size);
    if (charge > config_.max_evaluations - evaluated_moves_) return false;

    proposal.value = value;
    const auto& problem = state_.Problem();
    const auto needs_change = [&](const IndexedProblem::ValueInfo::Consumer& consumer) {
      const auto& uses = problem.Ops()[consumer.op_id].config_uses;
      return uses[state_.Choices()[consumer.op_id]][consumer.input_slot].demand_mask != target;
    };
    auto& changing = proposal.changing_consumers;
    if (changing.empty()) {
      const auto& consumers = problem.Values()[value].consumers;
      changing.reserve(block_size);
      std::copy_if(consumers.begin(), consumers.end(), std::back_inserter(changing), needs_change);
    } else {
      // While the target is allowed, any newly locked consumer must already
      // request it. It can only leave this list. Re-score just the remaining
      // members when a side factor or an eligible lock changes the proposal.
      changing.erase(std::remove_if(changing.begin(), changing.end(),
                                    [&](const auto& consumer) { return !needs_change(consumer); }),
                     changing.end());
    }
    std::vector<uint16_t> matching_choices;
    proposal.choices.clear();
    proposal.choices.reserve(block_size);
    proposal.unique_choices = true;
    for (const auto& consumer : changing) {
      const OpId op = consumer.op_id;
      const auto& uses = problem.Ops()[op].config_uses;
      matching_choices.clear();
      const auto num_choices = static_cast<uint16_t>(uses.size());
      for (uint16_t q = 0; q < num_choices; ++q) {
        if (uses[q][consumer.input_slot].demand_mask == target) matching_choices.push_back(q);
      }
      // Common targets come from intersecting the consumer catalogs.
      uint16_t choice = matching_choices.front();
      if (matching_choices.size() > 1) {
        proposal.unique_choices = false;
        auto best_gain = kWorstGain;
        for (uint16_t q : matching_choices) {
          if (evaluated_moves_ == config_.max_evaluations) return false;
          ++evaluated_moves_;
          const auto gain = state_.GainScore(op, q, value);
          if (BetterGain(gain, best_gain, config_.tolerance)) {
            best_gain = gain;
            choice = q;
          }
        }
      }
      proposal.choices.emplace_back(op, choice);
    }
    // Keep the existing charge of one joint evaluation per changed operation
    // in addition to the evaluations used to rank matching configurations.
    if (charge > config_.max_evaluations - evaluated_moves_) return false;
    evaluated_moves_ += charge;
    SetExactScore(proposal);
    return true;
  }

  const IncrementalState& state_;
  const LayoutSolverConfig& config_;
  int64_t& evaluated_moves_;
  std::vector<Group> groups_;
  std::unordered_map<ValueId, size_t> group_by_value_;
  std::unordered_map<ValueId, std::vector<size_t>> dependents_by_factor_;
  std::set<size_t> dirty_;
  std::set<Score> scores_;
};

// Exact block scores depend on all count changes. Single-op gains only change
// when the source, support, or a consumer's ability to remove a layout changes.
// Track those transitions for both total and invocation-incompatible demands.
struct FMFactorChange {
  bool source_changed = false;
  bool support_changed = false;
  bool consumer_can_remove_changed = false;
  bool counts_changed = false;

  void NoteCountChange(int64_t before, int64_t after, bool repeated_operand) {
    if (before == after) return;
    counts_changed = true;
    support_changed |= (before == 0) != (after == 0);
    consumer_can_remove_changed |= repeated_operand || (before == 1) != (after == 1);
  }
};

template <typename Visit>
void VisitSingleMoveFactors(const IncrementalState& state, OpId op_idx, uint16_t new_choice, Visit visit) {
  const auto& problem = state.Problem();
  const auto& op = problem.Ops()[op_idx];
  const uint16_t old_choice = state.Choices()[op_idx];
  const auto& old_uses = op.config_uses[old_choice];
  const auto& new_uses = op.config_uses[new_choice];
  if (op.output_layout_indices[old_choice] != op.output_layout_indices[new_choice]) {
    FMFactorChange change;
    change.source_changed = true;
    visit(op.output_value, change);
  }
  for (size_t slot = 0; slot < old_uses.size(); ++slot) {
    const ValueId value = old_uses[slot].value_id;
    const auto& counts = state.Counts()[value];
    const bool repeated = problem.Values()[value].has_repeated_operand;
    FMFactorChange change;
    ForEachDemandDelta(old_uses[slot], new_uses[slot], [&](uint16_t layout, int64_t delta) {
      change.NoteCountChange(counts[layout], counts[layout] + delta, repeated);
    });
    ForEachIncompatibleDelta(old_uses[slot], new_uses[slot], [&](uint16_t layout, int64_t delta) {
      const auto count = state.IncompatibleCounts(value)[layout];
      change.NoteCountChange(count, count + delta, repeated);
    });
    visit(value, change);
  }
}

template <typename Visit>
void VisitBlockMoveFactors(const IncrementalState& state, const IncrementalState::BlockEvaluation& evaluation,
                           Visit visit) {
  for (const auto& factor : evaluation.factors) {
    FMFactorChange change;
    change.source_changed = state.Sources()[factor.value] != factor.source;
    const auto& counts = state.Counts()[factor.value];
    const bool repeated = state.Problem().Values()[factor.value].has_repeated_operand;
    for (size_t layout = 0; layout < counts.size(); ++layout) {
      change.NoteCountChange(counts[layout], factor.counts[layout], repeated);
    }
    const auto& incompatible_counts = state.IncompatibleCounts(factor.value);
    for (size_t layout = 0; layout < incompatible_counts.size(); ++layout) {
      change.NoteCountChange(incompatible_counts[layout], factor.incompatible_counts[layout], repeated);
    }
    visit(factor.value, change);
  }
}

// One FM pass locks each operation at most once and keeps the best prefix.
// The component reuses the two frontiers and their storage across restarts.
class FMPass {
 public:
  struct Result {
    size_t retained = 0;
    bool budget_hit = false;
    std::optional<size_t> fanout_seed;
    std::optional<FMMoveFrontier::Move> full_frontier_start;
  };

  FMPass(IncrementalState& state, const std::vector<OpId>& ops, const std::vector<ValueId>& factors,
         const LayoutSolverConfig& config, int64_t& evaluated_moves)
      : state_(state),
        ops_(ops),
        config_(config),
        singles_(state, ops, config, evaluated_moves),
        groups_(state, factors, config, evaluated_moves),
        marked_(ops.size()),
        seen_(ops.size()) {
    history_.reserve(ops.size());
    move_starts_.reserve(ops.size());
  }

  Result Run(const std::vector<size_t>& seeds, const std::optional<FMMoveFrontier::Move>& failed_start,
             bool allow_fanout_restart) {
    Result result;
    auto best_cost = state_.SearchCost();
    LayoutSearchScore best_fanout_gain;
    result.budget_hit = !Initialize(seeds);
    while (!result.budget_hit && !singles_.Empty()) {
      const auto single = singles_.Best();
      const FMFanoutFrontier::Proposal* group = nullptr;
      if (!groups_.Best(single.gain, group)) {
        result.budget_hit = true;
        break;
      }
      // If this singleton already opened the entire component, a larger seed
      // sample with the same first move will replay the same unsuccessful pass.
      if (history_.empty() && !group && failed_start && single.local == failed_start->local &&
          single.choice == failed_start->choice) {
        break;
      }

      if (group && allow_fanout_restart) {
        RememberFanout(*group, seeds, result, best_fanout_gain);
      }
      ApplyMove(single, group);
      if (BetterCost(state_.SearchCost(), best_cost, config_.tolerance)) {
        best_cost = state_.SearchCost();
        result.retained = history_.size();
      }
      if (history_.size() == ops_.size()) break;
      result.budget_hit = !ExpandMove();
      if (!result.budget_hit && move_starts_.size() == 1 && !group && ReachedAll(seeds)) {
        result.full_frontier_start = single;
      }
    }
    RollbackSuffix(result.retained);
    return result;
  }

 private:
  bool Initialize(const std::vector<size_t>& seeds) {
    history_.clear();
    move_starts_.clear();
    expanded_values_.clear();
    affected_.clear();
    std::fill(marked_.begin(), marked_.end(), false);
    std::fill(seen_.begin(), seen_.end(), false);
    seen_count_ = 0;
    singles_.Reset();
    groups_.Reset();
    for (size_t local : seeds) {
      if (!Activate(local)) return false;
    }
    return groups_.Refresh();
  }

  size_t LocalIndex(OpId op) const {
    // Every movable participant of a factor belongs to this component.
    return static_cast<size_t>(std::lower_bound(ops_.begin(), ops_.end(), op) - ops_.begin());
  }

  bool Activate(size_t local) {
    if (seen_[local]) return true;
    seen_[local] = true;
    ++seen_count_;
    if (!singles_.Refresh(local)) return false;
    const auto& op = state_.Problem().Ops()[ops_[local]];
    groups_.Admit(op.output_value);
    for (const auto& use : op.config_uses.front()) groups_.Admit(use.value_id);
    return true;
  }

  bool ExpandValue(ValueId value) {
    if (!expanded_values_.insert(value).second) return true;
    for (OpId op : state_.Problem().Values()[value].participants) {
      if (state_.Problem().Ops()[op].costs.size() > 1 && !Activate(LocalIndex(op))) return false;
    }
    return true;
  }

  bool ExpandMove() {
    for (size_t local : affected_) {
      marked_[local] = false;
      if (!singles_.Refresh(local)) return false;
    }
    affected_.clear();
    // Explore each incident value once, even for moves that only change cost.
    for (size_t i = move_starts_.back(); i < history_.size(); ++i) {
      const auto& op = state_.Problem().Ops()[history_[i].first];
      if (!ExpandValue(op.output_value)) return false;
      for (const auto& use : op.config_uses.front()) {
        if (!ExpandValue(use.value_id)) return false;
      }
    }
    return groups_.Refresh();
  }

  void RecordAndLock(size_t local, uint16_t choice, std::optional<LayoutSearchScore> singleton_gain) {
    const OpId op = ops_[local];
    history_.emplace_back(op, state_.Choices()[op]);
    seen_count_ += !seen_[local];
    seen_[local] = true;
    singles_.Lock(local);
    groups_.Lock(op, choice, singleton_gain);
  }

  void MarkFactor(ValueId value, const FMFactorChange& change) {
    if (change.source_changed || change.counts_changed) groups_.Invalidate(value);
    if (singles_.Empty() ||
        (!change.source_changed && !change.support_changed && !change.consumer_can_remove_changed)) {
      return;
    }
    const auto& info = state_.Problem().Values()[value];
    for (OpId op : info.participants) {
      if (state_.Problem().Ops()[op].costs.size() <= 1 ||
          (!change.support_changed && op == info.producer_op)) {
        continue;
      }
      const size_t local = LocalIndex(op);
      if (singles_.Active(local) && !marked_[local]) {
        marked_[local] = true;
        affected_.push_back(local);
      }
    }
  }

  // A profitable block can arrive too late to recover earlier losses.
  // Give one of its consumers a chance to compete on the next first move.
  void RememberFanout(const FMFanoutFrontier::Proposal& group, const std::vector<size_t>& seeds,
                      Result& result, LayoutSearchScore& best_gain) const {
    const LayoutSearchScore gain{group.evaluation.violation_reduction, group.evaluation.gain};
    if (!BetterGain(gain, {}, config_.tolerance) || !BetterGain(gain, best_gain)) return;
    for (size_t local : seeds) {
      const auto& op = state_.Problem().Ops()[ops_[local]];
      if (op.output_value == group.value) return;
      for (const auto& use : op.config_uses.front()) {
        if (use.value_id == group.value) return;
      }
    }
    result.fanout_seed = LocalIndex(group.choices.front().first);
    best_gain = gain;
  }

  // All non-seeds entered through the first move. Check that the seeds
  // themselves would also have been reached without the wider sample.
  bool ReachedAll(const std::vector<size_t>& seeds) const {
    if (seen_count_ != ops_.size()) return false;
    return std::all_of(seeds.begin(), seeds.end(), [&](size_t local) {
      const auto& op = state_.Problem().Ops()[ops_[local]];
      return expanded_values_.count(op.output_value) != 0 ||
             std::any_of(op.config_uses.front().begin(), op.config_uses.front().end(),
                         [&](const auto& use) { return expanded_values_.count(use.value_id) != 0; });
    });
  }

  void ApplyMove(const FMMoveFrontier::Move& single, const FMFanoutFrontier::Proposal* group) {
    move_starts_.push_back(history_.size());
    auto mark_factor = [&](ValueId value, const FMFactorChange& change) { MarkFactor(value, change); };
    if (group) {
      for (const auto& [op, choice] : group->choices) {
        RecordAndLock(LocalIndex(op), choice, std::nullopt);
      }
      if (history_.size() < ops_.size()) VisitBlockMoveFactors(state_, group->evaluation, mark_factor);
      state_.ApplyBlock(group->choices, group->evaluation);
    } else {
      RecordAndLock(single.local, single.choice, single.gain);
      const OpId op = ops_[single.local];
      if (history_.size() < ops_.size()) VisitSingleMoveFactors(state_, op, single.choice, mark_factor);
      state_.Apply(op, single.choice);
    }
  }

  void RollbackSuffix(size_t retained) {
    // A whole move is the smallest unit of either the retained prefix or the
    // rolled-back suffix. Undo demand changes jointly for each group.
    while (history_.size() > retained) {
      const size_t begin = move_starts_.back();
      move_starts_.pop_back();
      if (begin + 1 == history_.size()) {
        const auto [op, choice] = history_[begin];
        state_.Apply(op, choice);
      } else {
        undo_.assign(history_.begin() + static_cast<decltype(history_)::difference_type>(begin),
                     history_.end());
        state_.ApplyBlock(undo_, state_.EvaluateBlock(undo_));
      }
      history_.resize(begin);
    }
  }

  IncrementalState& state_;
  const std::vector<OpId>& ops_;
  const LayoutSolverConfig& config_;
  FMMoveFrontier singles_;
  FMFanoutFrontier groups_;
  std::vector<bool> marked_;
  std::vector<bool> seen_;
  size_t seen_count_ = 0;
  std::unordered_set<ValueId> expanded_values_;
  std::vector<size_t> affected_;
  std::vector<IncrementalState::ChoiceChange> history_;
  std::vector<size_t> move_starts_;
  std::vector<IncrementalState::ChoiceChange> undo_;
};

void FMRefineComponent(IncrementalState& state, const std::vector<OpId>& comp_ops,
                       const std::vector<ValueId>& comp_factors, const std::vector<OpId>& topo_ops,
                       const LayoutSolverConfig& config, bool locally_optimal, LayoutSolverStats& stats) {
  const size_t n = comp_ops.size();
  FMPass fm(state, comp_ops, comp_factors, config, stats.evaluated_moves);
  // Sample regularly spaced positions in extraction order. A stalled pass
  // broadens the sample and a rotation also changes it when its size stays
  // fixed. Cap the initial work independently of component size.
  constexpr size_t kInitialSeeds = 4;
  constexpr size_t kMaxSeeds = 16;
  const size_t initial_seeds = std::min(n, kInitialSeeds);
  const size_t max_seeds = std::min(n, kMaxSeeds);
  size_t seed_count = initial_seeds;
  size_t rotation = 0;
  std::vector<size_t> seeds;
  seeds.reserve(max_seeds);
  std::optional<size_t> preferred_seed;
  std::optional<FMMoveFrontier::Move> failed_full_frontier_start;
  bool tried_fanout_restart = false;
  for (int64_t pass = 0; pass < config.max_greedy_sweeps; ++pass) {
    ++stats.greedy_sweeps;
    seeds.clear();
    const auto add_seed = [&](size_t local) {
      if (seeds.size() < seed_count && std::find(seeds.begin(), seeds.end(), local) == seeds.end()) {
        seeds.push_back(local);
      }
    };
    if (preferred_seed) add_seed(*preferred_seed);
    if (failed_full_frontier_start) add_seed(failed_full_frontier_start->local);
    for (size_t i = 0; seeds.size() < seed_count; ++i) {
      add_seed((i * n / seed_count + rotation) % n);
    }
    rotation = (rotation + 1) % n;
    const auto result = fm.Run(seeds, failed_full_frontier_start, !tried_fanout_restart);
    const int64_t previous_moves = stats.moves_applied;
    stats.moves_applied += static_cast<int64_t>(result.retained);
    // FM locks can hide a profitable second change to an operator. Polish the
    // retained assignment before choosing the next seeds, even after complete
    // rollback unless a prior sweep already verified the same assignment.
    locally_optimal &= result.retained == 0;
    if (!locally_optimal && stats.evaluated_moves < config.max_evaluations) {
      GreedyRefineOps(state, topo_ops, config, stats);
      if (stats.termination_reason == "evaluation_budget") return;
      locally_optimal = stats.termination_reason == "local_optimum";
    }
    if (result.budget_hit || (!locally_optimal && stats.evaluated_moves == config.max_evaluations)) {
      stats.termination_reason = "evaluation_budget";
      return;
    }

    preferred_seed = result.retained == 0 ? result.fanout_seed : std::nullopt;
    if (stats.moves_applied != previous_moves) {
      seed_count = initial_seeds;
      tried_fanout_restart = false;
      failed_full_frontier_start.reset();
    } else {
      if (result.full_frontier_start) failed_full_frontier_start = result.full_frontier_start;
      if (seed_count < max_seeds) {
        seed_count = std::min(2 * seed_count, max_seeds);
      } else if (!preferred_seed) {
        stats.termination_reason = "fm_no_improving_prefix";
        return;
      }
    }
    tried_fanout_restart |= preferred_seed.has_value();
  }
  stats.termination_reason = "greedy_sweep_budget";
}

}  // namespace

void GreedyRefineOps(IncrementalState& state, const std::vector<OpId>& ops, const LayoutSolverConfig& config,
                     LayoutSolverStats& stats) {
  const auto& problem = state.Problem();
  for (int64_t sweep = 0; sweep < config.max_greedy_sweeps; ++sweep) {
    ++stats.greedy_sweeps;
    bool improved = false;
    for (OpId op_idx : ops) {
      const size_t num_cfg = problem.Ops()[op_idx].costs.size();
      LayoutSearchScore best_gain;
      uint16_t best_choice = 0;
      bool found = false;
      for (uint16_t q = 0; q < static_cast<uint16_t>(num_cfg); ++q) {
        if (q == state.Choices()[op_idx]) {
          continue;
        }
        if (stats.evaluated_moves >= config.max_evaluations) {
          stats.termination_reason = "evaluation_budget";
          return;
        }
        ++stats.evaluated_moves;
        const auto gain = state.GainScore(op_idx, q);
        if (!found || BetterGain(gain, best_gain, config.tolerance)) {
          best_gain = gain;
          best_choice = q;
          found = true;
        }
      }
      if (found && BetterGain(best_gain, {}, config.tolerance)) {
        state.Apply(op_idx, best_choice);
        ++stats.moves_applied;
        improved = true;
      }
    }
    if (!improved) {
      stats.termination_reason = "local_optimum";
      return;
    }
  }
  stats.termination_reason = "greedy_sweep_budget";
}

void GreedyIncumbentAndFM(IncrementalState& state, const ActiveDecomposition& graph,
                          const std::vector<size_t>& components, const LayoutSolverConfig& config,
                          LayoutSolverStats& stats) {
  const auto seed_choices = state.Choices();
  std::vector<size_t> component_by_op(state.Problem().NumOps(), graph.components.size());
  for (size_t component : components) {
    for (OpId op : graph.components[component]) component_by_op[op] = component;
  }
  std::vector<std::vector<OpId>> topo_components(graph.components.size());
  std::vector<OpId> greedy_ops;
  for (OpId op : state.Problem().TopoOrder()) {
    const size_t component = component_by_op[op];
    if (component == graph.components.size()) continue;
    greedy_ops.push_back(op);
    topo_components[component].push_back(op);
  }
  GreedyRefineOps(state, greedy_ops, config, stats);
  if (stats.termination_reason == "evaluation_budget") return;
  const bool greedy_converged = stats.termination_reason == "local_optimum";

  // Start FM from the original seed to retain paths through choices that
  // coordinate descent has already changed. Retain the greedy assignment
  // whenever the excursion fails to find a better prefix within the budget.
  const auto greedy_choices = state.Choices();
  std::vector<IncrementalState::ChoiceChange> restore;
  bool sweep_budget_hit = false;
  for (size_t component : components) {
    const auto& ops = graph.components[component];
    const auto incumbent_cost = state.SearchCost();
    restore.clear();
    for (OpId op : ops) {
      if (seed_choices[op] != greedy_choices[op]) restore.emplace_back(op, seed_choices[op]);
    }
    if (!restore.empty()) state.ApplyBlock(restore, state.EvaluateBlock(restore));

    const auto previous_moves = stats.moves_applied;
    FMRefineComponent(state, ops, graph.component_factors[component], topo_components[component], config,
                      greedy_converged && restore.empty(), stats);
    if (!BetterCost(state.SearchCost(), incumbent_cost, config.tolerance)) {
      stats.moves_applied = previous_moves;
      restore.clear();
      for (OpId op : ops) {
        if (state.Choices()[op] != greedy_choices[op]) restore.emplace_back(op, greedy_choices[op]);
      }
      if (!restore.empty()) state.ApplyBlock(restore, state.EvaluateBlock(restore));
    }
    if (stats.termination_reason == "evaluation_budget") return;
    sweep_budget_hit |= stats.termination_reason == "greedy_sweep_budget";
  }
  if (!components.empty()) {
    stats.termination_reason = sweep_budget_hit ? "greedy_sweep_budget" : "fm_no_improving_prefix";
  }
}

}  // namespace pypto::ir::auto_layout::detail
