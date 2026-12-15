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
#include "src/ir/transforms/dsa/mat_pipeline_recognizer.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_matrix_pipeline.h"

namespace pypto::ir::dsa_adapter::reuse_access {
namespace {
using Stage = std::pair<int32_t, int32_t>;

struct Transfer {
  size_t interval;
  uint64_t bytes;
  Stage stage;
  ExprPtr source;
  DataType dtype;
  bool transposed = false;
};

struct Projection {
  Transfer activation;
  Transfer weight;
  ExprPtr initial;
  VarPtr result;
  std::vector<std::pair<size_t, size_t>> extracts;
};

// Resolve roles from the MAD operands, not the order of the DMA statements.
// All loads must precede consumption. A fence, unknown effect or control-flow
// boundary ends the straight-line group.
class Transfers {
 public:
  Transfers(const AllocationPlan& plan, const AccessAnalysis& analysis) : plan_(plan), analysis_(analysis) {}

  bool Add(const StmtPtr& stmt) {
    if (const auto loop = As<ForStmt>(stmt)) return Consume(loop);
    const auto [call, value] = GetStatementCall(stmt.get());
    if (!value) return false;
    if (!call) return As<ScalarType>(value->GetType()) != nullptr;
    if ((!IsOp(call, "tile.load") && !IsOp(call, "tile.transpose_view")) || call->args_.empty()) return false;
    const auto tags = ParsePipelineMembership(call->GetAttr<std::string>(kPipelineMembershipAttr, ""));
    const auto id = Interval(value, MemorySpace::Mat);
    if (!id || tags.size() != 1) return false;
    const auto tile = As<TileType>(value->GetType());
    if (IsOp(call, "tile.load")) {
      if (!projections.empty() || !loaded_.insert(*id).second) return false;
      const auto* op = analysis_.OperationAt(analysis_.AssignmentSite(value.get(), AccessKind::Write));
      if (!op || !analysis_.HasStructuralExecution(*op)) return false;
      return inputs_
          .emplace(value.get(),
                   Transfer{*id, plan_.intervals[*id].size, tags.front(), call->args_[0], tile->dtype_})
          .second;
    }
    const auto input = inputs_.find(AsVarLike(call->args_[0]).get());
    if (input == inputs_.end() || input->second.interval != *id || input->second.transposed ||
        input->second.stage != tags.front() || input->second.dtype != tile->dtype_)
      return false;
    auto view = input->second;
    view.transposed = true;
    return inputs_.emplace(value.get(), view).second;
  }

  bool Complete() const { return !projections.empty() && used_ == loaded_; }
  const std::set<size_t>& Roots() const { return loaded_; }
  std::vector<Projection> projections;

 private:
  std::optional<size_t> Interval(const VarPtr& value, MemorySpace space) const {
    const auto tile = As<TileType>(value->GetType());
    if (!FootprintAnalysis::IsFullyValidTile(tile) || tile->memory_space_ != space || !tile->memref_)
      return {};
    const auto ref = GetDefinedMemRef(tile);
    if (ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_ ||
        ConstantValue(ref->byte_offset_) != 0 || plan_.declared_allocation_sizes.count(ref->base_.get()))
      return {};
    const auto id = analysis_.IntervalOf(value);
    if (!id || plan_.intervals[*id].memory_space != space || !plan_.intervals[*id].size) return {};
    return id;
  }

  bool Consume(const ForStmtPtr& loop) {
    if (inputs_.empty()) return false;
    const auto chain = ReadMatrixReduction(loop);
    if (!chain) return false;
    const auto lhs = inputs_.find(AsVarLike(chain->lhs).get());
    const auto rhs = inputs_.find(AsVarLike(chain->rhs).get());
    if (lhs == inputs_.end() || rhs == inputs_.end()) return false;
    const auto& x = lhs->second;
    const auto& w = rhs->second;
    if (x.stage != w.stage || x.dtype != w.dtype || x.transposed || x.interval == w.interval) return false;
    Projection projection{x, w, loop->iter_args_[0]->initValue_, loop->return_vars_[0], {}};
    uint64_t a = 0, b = 0;
    for (const auto& step : chain->steps) {
      const auto left = Interval(step.left, MemorySpace::Left);
      const auto right = Interval(step.right, MemorySpace::Right);
      const auto acc = As<TileType>(step.result->GetType());
      if (!left || !right || !FootprintAnalysis::IsFullyValidTile(acc) ||
          acc->memory_space_ != MemorySpace::Acc ||
          acc->dtype_ != (x.dtype == DataType::BF16 ? DataType::FP32 : DataType::INT32) ||
          As<TileType>(step.left->GetType())->dtype_ != x.dtype ||
          As<TileType>(step.right->GetType())->dtype_ != w.dtype)
        return false;
      a += plan_.intervals[*left].size;
      b += plan_.intervals[*right].size;
      projection.extracts.emplace_back(*left, *right);
    }
    // Require a full stage's worth of transfer traffic. This is a volume
    // test, not a proof of disjoint ranges or a change to any hard alias.
    const auto trips = *GetTripCount(loop);
    if (x.bytes % trips || w.bytes % trips || x.bytes / trips != a || w.bytes / trips != b) return false;
    used_.insert(x.interval);
    used_.insert(w.interval);
    projections.push_back(std::move(projection));
    return true;
  }

  const AllocationPlan& plan_;
  const AccessAnalysis& analysis_;
  std::unordered_map<const Var*, Transfer> inputs_;
  std::set<size_t> loaded_;
  std::set<size_t> used_;
};

bool SameTransfer(const Transfer& a, const Transfer& b) {
  return a.source == b.source && a.bytes == b.bytes && a.dtype == b.dtype && a.transposed == b.transposed;
}

bool SameOperands(const Projection& a, const Projection& b) {
  return SameTransfer(a.activation, b.activation) && SameTransfer(a.weight, b.weight);
}

// A2/A3 policy, separate from transfer discovery. Evidence covers two
// concurrent 128 KiB groups in a 512 KiB MAT pool. The address boundary
// is an empirical feature, not a bank identifier.
constexpr uint64_t kStageBytes = 128 * 1024;

struct TransferGroup {
  std::set<size_t> roots;
  std::optional<MatTransferPreference> preference;
};

// A tail belongs to the group when it consumes its accumulator. Record the
// tail's roots even when its shape disqualifies the group for pricing.
std::optional<Projection> FindTail(const AllocationPlan& plan, const AccessAnalysis& analysis,
                                   const std::vector<StmtPtr>& body, size_t index, const ForStmtPtr& loop,
                                   std::set<size_t>& roots, bool& complete) {
  if (loop->return_vars_.size() != 1) return {};
  Transfers tail(plan, analysis);
  for (size_t i = index + 1; i < body.size() && tail.Add(body[i]); ++i) {
    if (tail.projections.empty()) continue;
    const auto& last = tail.projections.front();
    if (last.initial != loop->return_vars_[0]) return {};
    roots.insert(tail.Roots().begin(), tail.Roots().end());
    complete = tail.Complete();
    return last;
  }
  return {};
}

std::optional<MatTransferPreference> PriceGroup(const AllocationPlan& plan,
                                                const std::vector<Projection>& group, const ForStmtPtr& loop,
                                                const std::optional<Projection>& tail, bool complete_tail) {
  MatTransferPreference preference{};
  const auto& first = group.front();
  const bool bf16 = first.activation.dtype == DataType::BF16;
  if ((!bf16 && first.activation.dtype != DataType::INT8) || group.size() % 2) return {};
  const auto width = group.size() / 2;
  const auto& second = group[width];
  const auto activation_bytes = first.activation.bytes;
  const auto weight_bytes = first.weight.bytes;
  const auto pipeline = first.activation.stage.first;
  for (size_t i = 0; i < group.size(); ++i) {
    const auto& op = group[i];
    const auto& stage = i < width ? first : second;
    if (op.activation.stage != std::make_pair(pipeline, static_cast<int32_t>(i / width)) ||
        op.activation.interval != stage.activation.interval || op.weight.bytes != weight_bytes ||
        op.weight.transposed != first.weight.transposed || !SameOperands(op, group[i % width]))
      return {};
    preference.roots.push_back(op.weight.interval);
    if (i < width)
      preference.opposite_sides.emplace_back(op.weight.interval, group[i + width].weight.interval);
  }
  preference.roots.push_back(first.activation.interval);
  preference.roots.push_back(second.activation.interval);
  if (!bf16) {
    if (!first.weight.transposed || kStageBytes % width || weight_bytes != kStageBytes / width ||
        activation_bytes < 8192 || activation_bytes > (width > 1 ? 8192 : 32768))
      return {};
    std::set<const Expr*> sources;
    for (size_t i = 0; i < width; ++i)
      if (!sources.insert(group[i].weight.source.get()).second) return {};
    return preference;
  }

  // The measured BF16 case has one accumulator stream. Independent
  // projections can re-use L0 slots and drain the transfer between stages.
  if (width != 1 || loop->iter_args_.size() != 1 || loop->return_vars_.size() != 1 ||
      first.initial != loop->iter_args_[0] || second.initial != first.result ||
      loop->body_->yield_values_.size() != 1 || loop->body_->yield_values_[0] != second.result)
    return {};
  const bool share_left = activation_bytes == kStageBytes;
  if (weight_bytes + activation_bytes != 3 * kStageBytes / 2 ||
      std::max(weight_bytes, activation_bytes) != kStageBytes ||
      first.extracts.size() != second.extracts.size())
    return {};
  if (share_left)
    preference.opposite_sides.emplace_back(first.activation.interval, second.activation.interval);
  size_t slot = 0;
  for (const auto& op : group) {
    size_t local = 0;
    for (const auto& [left, right] : op.extracts) {
      if (plan.intervals[left].size != (share_left ? 32768 : 8192) || plan.intervals[right].size != 16384)
        return {};
      preference.slots.emplace_back(left, share_left ? local : slot);
      preference.slots.emplace_back(right, slot);
      ++local;
      ++slot;
    }
  }

  if (tail) {
    if (!complete_tail || !SameOperands(first, *tail) || tail->activation.stage.first == pipeline ||
        tail->activation.stage.second != 0)
      return {};
    preference.roots.push_back(tail->activation.interval);
    preference.roots.push_back(tail->weight.interval);
    for (const auto& op : group) {
      preference.avoid_overlap.emplace_back(tail->activation.interval, op.activation.interval);
      preference.avoid_overlap.emplace_back(tail->activation.interval, op.weight.interval);
    }
  }
  return preference;
}

// Partial pricing requires MAT transfers that can stand on their own. A
// group's lifetime span covers the first definition through the final use
// of its roots. Cross-group constraints can couple even disjoint spans.
std::vector<bool> ConflictingGroups(const AllocationPlan& plan, const std::vector<TransferGroup>& groups) {
  std::vector<bool> conflicting(groups.size());
  std::vector<std::optional<size_t>> owners(plan.intervals.size());
  std::vector<std::pair<dsa::Interval, size_t>> spans;
  spans.reserve(groups.size());
  const auto mark = [&](size_t first, size_t second) {
    conflicting[first] = true;
    conflicting[second] = true;
  };
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto& roots = groups[i].roots;
    auto span = plan.effective_lifetimes[*roots.begin()];
    for (const auto root : roots) {
      auto& owner = owners[root];
      if (owner) {
        mark(*owner, i);
      } else {
        owner = i;
      }
      const auto& lifetime = plan.effective_lifetimes[root];
      span.begin = std::min(span.begin, lifetime.begin);
      span.end = std::max(span.end, lifetime.end);
    }
    spans.emplace_back(span, i);
  }
  std::sort(spans.begin(), spans.end(),
            [](const auto& a, const auto& b) { return a.first.begin < b.first.begin; });
  size_t furthest = 0;
  for (size_t i = 1; i < spans.size(); ++i) {
    const auto& [span, group] = spans[i];
    const auto& [previous, owner] = spans[furthest];
    if (previous.Overlaps(span)) mark(owner, group);
    if (span.end > previous.end) furthest = i;
  }
  const auto check_relation = [&](const auto& edge) {
    const auto first = owners[edge.first];
    const auto second = owners[edge.second];
    if (first && second && first != second) mark(*first, *second);
  };
  for (const auto& edge : plan.separations) check_relation(edge);
  for (const auto& edge : plan.same_base_or_disjoint) check_relation(edge);
  return conflicting;
}
}  // namespace

std::optional<MatTransferPreference> RecognizeMatTransfers(const AllocationPlan& plan,
                                                           const AccessAnalysis& analysis) {
  std::vector<TransferGroup> groups;
  size_t priced = 0;
  for (const auto& seq : analysis.MatrixSequences()) {
    const auto& body = seq->stmts_;
    for (size_t i = 0; i < body.size(); ++i) {
      const auto loop = As<ForStmt>(body[i]);
      if (!loop || loop->kind_ != ForKind::Sequential || GetTripCount(loop).value_or(0) < 2) continue;
      Transfers transfers(plan, analysis);
      const auto& stmts = loop->body_->stmts_->stmts_;
      auto collect = [&](const auto& stmt) { return transfers.Add(stmt); };
      if (!std::all_of(stmts.begin(), stmts.end(), collect) || !transfers.Complete()) continue;
      TransferGroup group{transfers.Roots(), std::nullopt};
      bool complete_tail = false;
      const auto tail = transfers.projections.front().activation.dtype == DataType::BF16
                            ? FindTail(plan, analysis, body, i, loop, group.roots, complete_tail)
                            : std::nullopt;
      auto preference = PriceGroup(plan, transfers.projections, loop, tail, complete_tail);
      // A stage and its tail must contribute each owned root exactly once.
      if (preference && preference->roots.size() == group.roots.size()) {
        group.preference = std::move(preference);
        ++priced;
      }
      groups.push_back(std::move(group));
    }
  }
  if (priced == 0) return {};
  const auto conflicting =
      priced == groups.size() ? std::vector<bool>(priced) : ConflictingGroups(plan, groups);
  MatTransferPreference preference{};
  preference.boundary = 2 * kStageBytes;
  const auto append = [](auto& dst, const auto& src) { dst.insert(dst.end(), src.begin(), src.end()); };
  for (size_t i = 0; i < groups.size(); ++i) {
    if (conflicting[i] || !groups[i].preference) continue;
    const auto& group = *groups[i].preference;
    // Slot labels are global. A BF16 preference can describe only one group.
    if (!preference.roots.empty() && (!preference.slots.empty() || !group.slots.empty())) return {};
    append(preference.roots, group.roots);
    append(preference.opposite_sides, group.opposite_sides);
    append(preference.slots, group.slots);
    append(preference.avoid_overlap, group.avoid_overlap);
  }
  if (preference.roots.empty()) return {};
  auto& roots = preference.roots;
  std::sort(roots.begin(), roots.end());
  if (std::adjacent_find(roots.begin(), roots.end()) != roots.end()) return {};
  return preference;
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
