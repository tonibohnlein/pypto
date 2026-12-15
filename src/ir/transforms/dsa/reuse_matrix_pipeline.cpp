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

#include "src/ir/transforms/dsa/reuse_matrix_pipeline.h"

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter::reuse_access {
std::optional<MatrixReduction> ReadMatrixReduction(const ForStmtPtr& loop) {
  if (!loop || loop->kind_ != ForKind::Sequential || !GetTripCount(loop).value_or(0) ||
      loop->iter_args_.size() != 1 || loop->return_vars_.size() != 1 ||
      loop->body_->yield_values_.size() != 1)
    return {};
  MatrixReduction reduction;
  VarPtr acc = loop->iter_args_[0];
  std::unordered_map<const Var*, ExprPtr> extracts;
  for (const auto& stmt : loop->body_->stmts_->stmts_) {
    const auto [call, value] = GetStatementCall(stmt.get());
    if (!value) return {};
    if (!call && As<ScalarType>(value->GetType())) continue;
    if (IsOp(call, "tile.extract") && call->args_.size() == 4) {
      extracts.emplace(value.get(), call->args_[0]);
      continue;
    }
    if (!IsOp(call, "tile.matmul_acc") || call->args_.size() < 3 || call->args_[0] != acc) return {};
    const auto left = AsVarLike(call->args_[1]);
    const auto right = AsVarLike(call->args_[2]);
    if (!left || !right || left == right) return {};
    const auto a = extracts.find(left.get()), b = extracts.find(right.get());
    if (a == extracts.end() || b == extracts.end()) return {};
    if (reduction.steps.empty()) {
      reduction.lhs = a->second;
      reduction.rhs = b->second;
    } else if (reduction.lhs != a->second || reduction.rhs != b->second) {
      return {};
    }
    reduction.steps.push_back({left, right, call, value});
    extracts.erase(a);
    extracts.erase(b);
    acc = value;
  }
  if (!extracts.empty() || reduction.steps.empty() || loop->body_->yield_values_[0] != acc) return {};
  return reduction;
}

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
      if (refill_products_.count(a)) std::swap(a, b);
      const auto* store = TerminalStore(models.roots[a]);
      const auto* other = TerminalStore(models.roots[b]);
      if (!store || !other || !DistinctOverlappingGuards(analysis_, *store, *other)) return false;
      // The older FIX drain must still be outstanding at both MADs of
      // an accepted Right refill. A second lexical branch isn't evidence.
      const auto& [first, second] = refill_products_.at(b);
      return CanIssueHandoff(analysis_, store->GetSite(), first, /*carried=*/false,
                             /*allow_sampled=*/false) &&
             CanIssueHandoff(analysis_, store->GetSite(), second, /*carried=*/false,
                             /*allow_sampled=*/false);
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

  bool Offer(size_t old, size_t next, Site terminal, Site initial, ReusePenaltyOrigin origin) {
    if (work_) ++work_->candidate_pairs;
    if (!CanIssueHandoff(analysis_, terminal, initial)) return false;
    HandoffEvent event{terminal, initial, old, IterationRelation::Forward, std::nullopt, std::nullopt};
    return policy_.Submit({old, next}, {origin, {event}});
  }

  struct Generation {
    size_t interval;
    Site first;
    Site last;
    bool push;
    std::string stage;
  };

  // A fresh generation initializes on the first visit and never reads the
  // previous occupant. Follow the SSA yield through the complete reduction.
  std::optional<Generation> ReadGeneration(const std::vector<StmtPtr>& body, size_t& pos) const {
    auto next = [&]() { return GetStatementCall(pos < body.size() ? body[pos++].get() : nullptr); };
    const auto [create, initial] = next();
    if (!IsOp(create, "tile.create") || !initial || pos == body.size()) return {};
    const auto stage = create->GetAttr<std::string>(kPipelineMembershipAttr, "");
    if (stage.empty()) return {};
    VarPtr popped;
    const auto [pop, operand] = GetStatementCall(body[pos].get());
    if (IsOp(pop, "tile.tpop_from_aiv")) {
      if (!operand || pop->GetKwarg<int>("split", 0) != 0) return {};
      popped = operand;
      ++pos;
    }
    if (pos == body.size()) return {};
    const auto loop = As<ForStmt>(body[pos++]);
    const auto reduction = ReadMatrixReduction(loop);
    if (!reduction || loop->iter_args_[0]->initValue_ != initial || (popped && reduction->lhs != popped))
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
    for (const auto& step : reduction->steps) {
      if (step.mad->args_.size() != 4 ||
          step.mad->GetAttr<std::string>(kPipelineMembershipAttr, "") != stage ||
          analysis_.IntervalOf(step.result) != id)
        return {};
    }
    const auto& first = reduction->steps.front();
    const auto init = As<Eq>(first.mad->args_[3]);
    const auto start = ConstantValue(loop->start_);
    if (!start || !init || init->left_ != loop->loop_var_ || ConstantValue(init->right_) != start) return {};
    auto write = analysis_.AssignmentSite(first.result.get(), AccessKind::Write);
    write.position = OperandPosition::Argument;
    const auto& output = loop->return_vars_[0];
    const auto release = next().first;
    if (!release || release->args_.size() != 1 || release->GetKwarg<int>("split", 0) != 0) return {};
    if (!popped) {
      if (!IsOp(release, "tile.tpush_to_aiv") || release->args_[0] != output) return {};
      const auto push = analysis_.PushSite(release.get());
      if (!push) return {};
      return Generation{*id, write, *push, true, stage};
    }
    if (!IsOp(release, "system.tfree_to_aiv") || release->args_[0] != popped) return {};
    // The full drain may comprise any number of consecutive physical views.
    const auto bytes = plan_.intervals[*id].size;
    Site last{};
    for (uint64_t offset = 0; offset < bytes;) {
      while (pos < body.size()) {
        const auto [call, var] = GetStatementCall(body[pos].get());
        if (call || !var || !As<ScalarType>(var->GetType())) break;
        ++pos;
      }
      const auto [slice, view] = next();
      const auto [store, stored] = next();
      if (!stored || !view || !IsOp(slice, "tile.slice") || slice->args_.size() != 3 ||
          slice->args_[0] != output || !IsOp(store, "tile.store") || store->args_.size() != 3 ||
          store->args_[0] != view || analysis_.IntervalOf(view) != id)
        return {};
      const auto part = As<TileType>(view->GetType());
      if (!FootprintAnalysis::IsFullyValidTile(part) || part->dtype_ != DataType::FP32 ||
          ConstantValue(GetDefinedMemRef(part)->byte_offset_) != static_cast<int64_t>(offset))
        return {};
      const auto span = utils::StaticPhysicalAllocationBytes(part, MemorySpace::Acc);
      if (!span || !*span || *span > bytes - offset) return {};
      offset += *span;
      last = analysis_.AssignmentSite(stored.get(), AccessKind::Read);
    }
    return Generation{*id, write, last, false, stage};
  }

  // Walk a contiguous run of generations, inlining only proven single-visit
  // regions. Never pair across an unaccounted iteration or incomplete drain.
  void FindAccHandoffs(const std::vector<StmtPtr>& outer, size_t& index) {
    std::vector<Generation> generations;
    size_t pushes = 0;
    auto append = [&](const std::vector<StmtPtr>& body, size_t& pos) {
      const auto item = ReadGeneration(body, pos);
      if (!item || (item->push && pushes != generations.size())) return false;
      if (!generations.empty()) {
        const auto& prior = generations.back();
        const auto& before = plan_.intervals[prior.interval];
        const auto& after = plan_.intervals[item->interval];
        if (prior.stage != item->stage || before.last_use_point >= after.def_point ||
            (prior.push == item->push && before.size != after.size))
          return false;
      }
      if (item->push) ++pushes;
      generations.push_back(*item);
      return true;
    };
    size_t pos = index;
    bool crossed_region = false;
    while (pos < outer.size()) {
      if (IsOp(GetStatementCall(outer[pos].get()).first, "tile.create")) {
        index = pos;
        if (!append(outer, pos)) return;
      } else if (const auto region = As<ForStmt>(outer[pos])) {
        if (region->kind_ != ForKind::Sequential || GetTripCount(region) != 1) return;
        const auto& inner = region->body_->stmts_->stmts_;
        size_t cursor = 0;
        while (cursor < inner.size()) {
          const auto [call, var] = GetStatementCall(inner[cursor].get());
          if (!IsOp(call, "tile.load") && !IsOp(call, "tile.transpose_view") &&
              (call || !var || !As<ScalarType>(var->GetType())))
            break;
          ++cursor;
        }
        if (cursor == inner.size()) return;
        while (cursor < inner.size())
          if (!append(inner, cursor)) return;
        crossed_region = true;
        ++pos;
      } else {
        break;
      }
      if (pushes && generations.size() == 2 * pushes) break;
    }
    if (!crossed_region || !pushes || generations.size() != 2 * pushes) return;
    for (size_t i = 1; i < generations.size(); ++i) {
      const auto& prior = generations[i - 1];
      const auto& next = generations[i];
      Offer(prior.interval, next.interval, prior.last, next.first, ReusePenaltyOrigin::PipelinedAccHandoff);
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
      if (IsOp(extract, "tile.create") && extract->HasAttr(kPipelineMembershipAttr)) {
        FindAccHandoffs(stmts, i);
        previous.reset();
        continue;
      }
      if (IsOp(extract, "tile.store") && extract->args_.size() == 3 && extract->kwargs_.empty() &&
          !extract->HasAttr(kPipelineMembershipAttr)) {
        continue;
      }
      if (auto a = As<AssignStmt>(stmts[i]); a && AsVarLike(a->value_)) {
        continue;
      }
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
        if (Offer(prior->right, *id, prior->read, analysis_.AssignmentSite(rhs.get(), AccessKind::Write),
                  ReusePenaltyOrigin::RightRefill)) {
          const auto chain =
              std::make_pair(prior->read, analysis_.AssignmentSite(result.get(), AccessKind::Write));
          refill_products_.try_emplace(prior->acc, chain);
          refill_products_.try_emplace(*acc, chain);
        }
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
  std::unordered_map<size_t, std::pair<Site, Site>> refill_products_;
};
}  // namespace

void RecognizeMatrixHandoffs(const AllocationPlan& plan, const AccessAnalysis& analysis,
                             const AccessFrontiers& models, ReusePenaltyPolicy& policy,
                             ReuseRecognitionWork* work) {
  MatrixHandoffs(plan, analysis, policy, work).Recognize(models);
}
}  // namespace pypto::ir::dsa_adapter::reuse_access
