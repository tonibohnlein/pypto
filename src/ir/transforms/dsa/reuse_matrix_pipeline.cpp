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

#include "reuse_matrix_pipeline.h"

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type_inference.h"
#include "reuse_access_contracts.h"
#include "reuse_control_flow.h"
#include "reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {
namespace {
class MatrixHandoffs {
 public:
  MatrixHandoffs(const AllocationPlan& plan, const AccessAnalysis& analysis, ReusePenaltyPolicy& policy,
                 ReuseRecognitionWork* work)
      : plan_(plan), analysis_(analysis), policy_(policy), work_(work) {}

  void Recognize(const AccessFrontiers& models) {
    for (const auto& seq : analysis_.MatrixSequences()) FindMatrixHandoffs(seq);
    if (refill_products_.empty()) return;
    policy_.PriceGuardedStores([&](size_t a, size_t b) {
      if (plan_.intervals[a].memory_space != MemorySpace::Acc ||
          refill_products_.count(a) == refill_products_.count(b))
        return false;
      const auto* x = TerminalStore(models.roots[a]);
      const auto* y = TerminalStore(models.roots[b]);
      if (!x || !y || x->loop_stack.empty() || x->loop_stack != y->loop_stack || x->branch_path.empty() ||
          y->branch_path.empty() || x->branch_path == y->branch_path ||
          x->branch_path.back().loop_depth != x->loop_stack.size() ||
          y->branch_path.back().loop_depth != y->loop_stack.size())
        return false;
      return ControlPathsCompatible(x->branch_path, y->branch_path, std::nullopt);
    });
  }

 private:
  // A nested reduction can leave two conservative terminals: its last MAD
  // and the FIX store of the loop result. Only for pricing this existing
  // edge, follow the exact yield to its store. Keep the frontier unchanged.
  const AccessEndpoint* TerminalStore(const AllocationFrontier& root) const {
    if (root.terminal.empty() || root.terminal.size() > 2) return nullptr;
    const AccessEndpoint* store = nullptr;
    const AccessEndpoint* mad = nullptr;
    for (const auto& site : root.terminal) {
      const auto call = GetStatementCall(site.statement).first;
      if (IsOp(call, "tile.store") && !store) {
        store = &site;
      } else if (IsOp(call, "tile.matmul_acc") && site.access_kind == AccessKind::Write && !mad) {
        mad = &site;
      } else {
        return nullptr;
      }
    }
    if (!store || !mad) return store;
    if (mad->global_order >= store->global_order || mad->branch_path != store->branch_path ||
        mad->loop_stack.size() != store->loop_stack.size() + 1 ||
        !std::equal(store->loop_stack.begin(), store->loop_stack.end(), mad->loop_stack.begin()))
      return nullptr;
    const auto it = analysis_.Loops().find(mad->loop_stack.back());
    if (it == analysis_.Loops().end() || !it->second.trip_count.value_or(0)) return nullptr;
    const auto* loop = it->second.statement;
    const auto result = GetStatementCall(mad->statement).second;
    const auto drain = GetStatementCall(store->statement).first;
    if (!loop || loop->kind_ != ForKind::Sequential || !result || loop->return_vars_.size() != 1 ||
        loop->body_->yield_values_.size() != 1 || loop->body_->yield_values_[0] != result ||
        drain->args_.empty() || drain->args_[0] != loop->return_vars_[0])
      return nullptr;
    return store;
  }

  void Offer(size_t old, size_t next, Site terminal, Site initial, ReusePenaltyOrigin origin) {
    if (work_) ++work_->candidate_pairs;
    HandoffEvent event{terminal, initial, old, IterationRelation::Forward, std::nullopt, std::nullopt};
    policy_.Submit({old, next}, {origin, {event}});
  }

  // Match a fresh, pipelined accumulator reduced by pairs of MADs. Never
  // treat an update of a live accumulator as an independent first write.
  std::optional<size_t> FreshReduction(const ForStmtPtr& loop, const VarPtr& initial,
                                       const std::string& stage, const VarPtr& popped) const {
    if (!loop || loop->kind_ != ForKind::Sequential || !initial || loop->iter_args_.size() != 1 ||
        loop->return_vars_.size() != 1 || loop->iter_args_[0]->initValue_ != initial ||
        ConstantValue(loop->start_) != 0 || !GetTripCount(loop).value_or(0))
      return {};
    const auto id = analysis_.IntervalOf(initial);
    const auto tile = As<TileType>(initial->GetType());
    if (!id || !FootprintAnalysis::IsFullyValidTile(tile) || tile->dtype_ != DataType::FP32 ||
        tile->memory_space_ != MemorySpace::Acc || plan_.intervals[*id].variable != initial ||
        analysis_.IntervalOf(loop->return_vars_[0]) != id ||
        utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Acc) != plan_.intervals[*id].size)
      return {};
    const auto ref = GetDefinedMemRef(tile);
    if (ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_ ||
        ConstantValue(ref->byte_offset_) != 0 || plan_.declared_allocation_sizes.count(ref->base_.get()))
      return {};
    const auto& ops = loop->body_->stmts_->stmts_;
    if (ops.size() != 6) return {};
    VarPtr acc = loop->iter_args_[0];
    for (size_t i = 0; i < 2; ++i) {
      const auto [left, a] = GetStatementCall(ops[2 * i].get());
      const auto [right, b] = GetStatementCall(ops[2 * i + 1].get());
      const auto [mad, result] = GetStatementCall(ops[4 + i].get());
      if (!IsOp(left, "tile.extract") || !IsOp(right, "tile.extract") || !IsOp(mad, "tile.matmul_acc") ||
          mad->args_.size() != 4 || mad->args_[0] != acc || mad->args_[1] != a || mad->args_[2] != b ||
          mad->GetAttr<std::string>(kPipelineMembershipAttr, "") != stage ||
          analysis_.IntervalOf(result) != id)
        return {};
      // A matched pop/free pair alone says nothing about the MAD operands.
      // Both Left extracts in each PV reduction must consume that same pop.
      if (popped && (left->args_.empty() || left->args_[0] != popped)) return {};
      if (!i) {
        const auto init = As<Eq>(mad->args_[3]);
        if (!init || init->left_ != loop->loop_var_ || ConstantValue(init->right_) != 0) return {};
      }
      acc = result;
    }
    if (loop->body_->yield_values_.size() != 1 || loop->body_->yield_values_[0] != acc) return {};
    return id;
  }

  // A peeled pipeline has two FIX pushes followed by two results drained
  // through pairs of row views. A one-trip steady state executes exactly
  // once, so its first/last handoffs are adjacent to the prologue/epilogue.
  // Charge only neighbours. Older generations can reuse the same storage.
  void FindAccHandoffs(const std::vector<StmtPtr>& outer, size_t middle) {
    const auto bridge = As<ForStmt>(outer[middle]);
    if (!bridge || bridge->kind_ != ForKind::Sequential || GetTripCount(bridge) != 1 || middle < 3) return;
    const auto& inner = bridge->body_->stmts_->stmts_;
    size_t cursor = 0;
    while (cursor < inner.size()) {
      const auto [call, var] = GetStatementCall(inner[cursor].get());
      if (!IsOp(call, "tile.load") && !IsOp(call, "tile.transpose_view") &&
          (call || !var || !As<ScalarType>(var->GetType())))
        break;
      ++cursor;
    }
    std::array<size_t, 4> ids{};
    std::array<Site, 4> starts{};
    std::array<Site, 4> releases{};
    std::string stage;
    size_t pos = middle - 3;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i == 1) pos = cursor;
      if (i == 3) pos = middle + 1;
      const auto& body = i == 1 || i == 2 ? inner : outer;
      auto next = [&]() { return GetStatementCall(pos < body.size() ? body[pos++].get() : nullptr); };
      const auto [create, initial] = next();
      if (!IsOp(create, "tile.create")) return;
      const auto tag = create->GetAttr<std::string>(kPipelineMembershipAttr, "");
      if (!i) stage = tag;
      if (stage.empty() || tag != stage) return;
      VarPtr popped;
      if (i >= 2) {
        const auto [pop, operand] = next();
        if (!IsOp(pop, "tile.tpop_from_aiv") || !operand || pop->GetKwarg<int>("split", 0) != 0) return;
        popped = operand;
      }
      if (pos == body.size()) return;
      const auto loop = As<ForStmt>(body[pos++]);
      const auto id = FreshReduction(loop, initial, stage, popped);
      if (!id || (i && plan_.intervals[ids[i - 1]].last_use_point >= plan_.intervals[*id].def_point)) return;
      ids[i] = *id;
      const auto first = GetStatementCall(loop->body_->stmts_->stmts_[4].get()).second;
      if (!first) return;
      starts[i] = analysis_.AssignmentSite(first.get(), AccessKind::Write);
      starts[i].position = OperandPosition::Argument;
      const auto& output = loop->return_vars_[0];
      const auto release = next().first;
      if (!release || release->GetKwarg<int>("split", 0) != 0) return;
      if (i < 2) {
        if (!IsOp(release, "tile.tpush_to_aiv") || release->args_.size() != 1 || release->args_[0] != output)
          return;
        const auto push = analysis_.PushSite(release.get());
        if (!push) return;
        releases[i] = *push;
        continue;
      }
      if (!IsOp(release, "system.tfree_to_aiv") || release->args_.size() != 1 || release->args_[0] != popped)
        return;
      const auto bytes = plan_.intervals[*id].size;
      for (size_t half = 0; half < 2; ++half) {
        while (pos < body.size()) {
          const auto [call, var] = GetStatementCall(body[pos].get());
          if (call || !var || !As<ScalarType>(var->GetType())) break;
          ++pos;
        }
        const auto [slice, view] = next();
        const auto [store, stored] = next();
        if (!stored) return;
        releases[i] = analysis_.AssignmentSite(stored.get(), AccessKind::Read);
        if (!IsOp(slice, "tile.slice") || slice->args_.size() != 3 || slice->args_[0] != output ||
            !IsOp(store, "tile.store") || store->args_.size() != 3 || store->args_[0] != view ||
            analysis_.IntervalOf(view) != id)
          return;
        const auto part = As<TileType>(view->GetType());
        if (!FootprintAnalysis::IsFullyValidTile(part) || part->dtype_ != DataType::FP32 ||
            utils::StaticPhysicalAllocationBytes(part, MemorySpace::Acc) != bytes / 2 ||
            ConstantValue(GetDefinedMemRef(part)->byte_offset_) != static_cast<int64_t>(half * (bytes / 2)))
          return;
      }
      if (i == 2 && pos != inner.size()) return;
    }
    if (plan_.intervals[ids[0]].size != plan_.intervals[ids[1]].size ||
        plan_.intervals[ids[2]].size != plan_.intervals[ids[3]].size)
      return;
    for (size_t i = 1; i < ids.size(); ++i) {
      Offer(ids[i - 1], ids[i], releases[i - 1], starts[i], ReusePenaltyOrigin::PipelinedAccHandoff);
    }
  }

  // Match successive fresh MADs that reuse the same left operand. Each
  // extract must feed its immediate consumer. A FIX store between products
  // does not release the Right operand of the most recent MAD.
  void FindMatrixHandoffs(const SeqStmtsPtr& seq) {
    struct Product {
      VarPtr left;
      VarPtr source;
      size_t right;
      size_t acc;
      Site read;
    };
    std::optional<Product> previous;
    const auto& stmts = seq->stmts_;
    for (size_t i = 0; i + 1 < stmts.size(); ++i) {
      const auto [extract, rhs] = GetStatementCall(stmts[i].get());
      if (IsOp(extract, "tile.tpush_to_aiv")) FindAccHandoffs(stmts, i + 1);
      if (IsOp(extract, "tile.store") && extract->args_.size() == 3 && extract->kwargs_.empty() &&
          !extract->HasAttr(kPipelineMembershipAttr))
        continue;
      if (auto a = As<AssignStmt>(stmts[i]); a && AsVarLike(a->value_)) continue;
      const auto prior = std::exchange(previous, std::nullopt);
      if (!IsOp(extract, "tile.extract") || !rhs || extract->args_.size() != 4 ||
          extract->HasAttr(kPipelineMembershipAttr))
        continue;
      const auto [mad, result] = GetStatementCall(stmts[i + 1].get());
      if (!IsOp(mad, "tile.matmul") || mad->args_.size() != 2 || mad->args_[1] != rhs ||
          mad->HasAttr(kPipelineMembershipAttr))
        continue;
      const auto id = analysis_.IntervalOf(rhs);
      const auto acc = analysis_.IntervalOf(result);
      const auto tile = As<TileType>(rhs->GetType());
      const auto left = AsVarLike(mad->args_[0]);
      const auto source = AsVarLike(extract->args_[0]);
      const auto mat = source ? As<TileType>(source->GetType()) : nullptr;
      if (!id || !acc || !left || !mat || mat->memory_space_ != MemorySpace::Mat || !tile ||
          tile->memory_space_ != MemorySpace::Right || tile->dtype_ != DataType::BF16 ||
          !FootprintAnalysis::IsFullyValidTile(tile) || plan_.intervals[*id].variable != rhs ||
          plan_.intervals[*acc].memory_space != MemorySpace::Acc ||
          plan_.intervals[*acc].variable != result ||
          utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Right) != plan_.intervals[*id].size)
        continue;
      const auto ref = GetDefinedMemRef(tile);
      if (ref->slot_index_ || ref->slot_count_ != 1 || ref->is_pinned_ ||
          ConstantValue(ref->byte_offset_) != 0 || plan_.declared_allocation_sizes.count(ref->base_.get()))
        continue;
      if (prior && prior->left == left && prior->source == source && prior->right != *id &&
          prior->acc != *acc && plan_.intervals[prior->right].size == plan_.intervals[*id].size &&
          plan_.intervals[prior->right].last_use_point < plan_.intervals[*id].def_point) {
        Offer(prior->right, *id, prior->read, analysis_.AssignmentSite(rhs.get(), AccessKind::Write),
              ReusePenaltyOrigin::RightRefill);
        refill_products_.insert(prior->acc);
        refill_products_.insert(*acc);
      }
      auto read = analysis_.AssignmentSite(result.get(), AccessKind::Read);
      read.operand = 1;
      previous = Product{left, source, *id, *acc, read};
      ++i;
    }
  }

  const AllocationPlan& plan_;
  const AccessAnalysis& analysis_;
  ReusePenaltyPolicy& policy_;
  ReuseRecognitionWork* work_;
  std::unordered_set<size_t> refill_products_;
};
}  // namespace

void RecognizeMatrixHandoffs(const AllocationPlan& plan, const AccessAnalysis& analysis,
                             const AccessFrontiers& models, ReusePenaltyPolicy& policy,
                             ReuseRecognitionWork* work) {
  MatrixHandoffs(plan, analysis, policy, work).Recognize(models);
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
