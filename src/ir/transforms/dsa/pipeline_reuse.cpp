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

#include "src/ir/transforms/dsa/pipeline_reuse.h"

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"
#include "src/ir/transforms/dsa/reuse_issue_dependency.h"
#include "src/ir/transforms/dsa/reuse_witness.h"

namespace pypto::ir::dsa_adapter {
namespace {
using Membership = std::pair<int32_t, int32_t>;

std::optional<Membership> Stage(const CallPtr& call) {
  const auto groups = ParsePipelineMembership(call->GetAttr<std::string>(kPipelineMembershipAttr, ""));
  if (groups.size() != 1) return {};
  return groups.front();
}

MemRefPtr Root(const ExprPtr& value) {
  auto ref = reuse_access::SingleVecStorage(value);
  if (!ref) return {};
  auto offset = As<ConstInt>(ref->byte_offset_);
  if (!offset || offset->value_ != 0) return {};
  return ref;
}

using reuse_access::AccessAnalysis;
using reuse_access::CountedLoop;

constexpr size_t kStagedBodyLimit = 64;
constexpr size_t kStagedExpressionLimit = 128;

struct ReductionBranch {
  Membership stage;
  MemRefPtr load;
  MemRefPtr scratch;
  CallPtr load_call;
  VarPtr load_result;
  VarPtr reduction_result;
  bool read_only_gm = true;
};

bool IsLocalValue(const TypePtr& type) {
  if (const auto tile = As<TileType>(type)) {
    return tile->memory_space_ && tile->memory_space_ != MemorySpace::DDR;
  }
  return As<ScalarType>(type) != nullptr;
}

// Lowered pipeline bodies normally have flat calls. Standalone diagnostics
// can also inspect hand-written IR, so bound the scan and reject nested effects.
bool IsPlainExpression(const ExprPtr& expression, size_t& remaining) {
  if (!expression || remaining == 0) return false;
  --remaining;
  if (AsVarLike(expression) || As<ConstInt>(expression) || As<ConstFloat>(expression) ||
      As<ConstBool>(expression)) {
    return true;
  }
  if (const auto tuple = As<MakeTuple>(expression)) {
    return std::all_of(tuple->elements_.begin(), tuple->elements_.end(),
                       [&](const ExprPtr& item) { return IsPlainExpression(item, remaining); });
  }
  if (const auto projection = As<TupleGetItemExpr>(expression)) {
    return IsPlainExpression(projection->tuple_, remaining);
  }
  if (const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expression)) {
    return IsPlainExpression(binary->left_, remaining) && IsPlainExpression(binary->right_, remaining);
  }
  const auto unary = std::dynamic_pointer_cast<const UnaryExpr>(expression);
  return unary && IsPlainExpression(unary->operand_, remaining);
}

bool HasNoGmWrite(const ExprPtr& expression) {
  size_t remaining = kStagedExpressionLimit;
  const auto call = As<Call>(expression);
  if (!call) return IsPlainExpression(expression, remaining);
  if (!std::all_of(call->args_.begin(), call->args_.end(),
                   [&](const ExprPtr& argument) { return IsPlainExpression(argument, remaining); })) {
    return false;
  }
  const auto plain_attrs = [&](const auto& attrs) {
    if (attrs.size() > remaining) return false;
    remaining -= attrs.size();
    return std::none_of(attrs.begin(), attrs.end(), [](const auto& entry) {
      return std::any_cast<ExprPtr>(&entry.second) || std::any_cast<std::vector<ExprPtr>>(&entry.second);
    });
  };
  if (!plain_attrs(call->attrs_) || !plain_attrs(call->kwargs_)) return false;
  // Local reductions, broadcasts and scalar reads lack complete local access
  // contracts, but their built-in signatures cannot write GM.
  if (IsOp(call, "tile.load") || IsOp(call, "tile.row_sum") || IsOp(call, "tile.row_expand") ||
      IsOp(call, "tile.read")) {
    return true;
  }
  const auto* entry = LookupOpEntry(call->op_);
  if (!entry || entry->GetIRStage() != OpIRStage::Functional || entry->GetWriteChannel()) return false;
  const auto evidence = entry->GetExecutionMemoryAccessEvidence();
  if (evidence == ExecutionMemoryAccessEvidence::NoAccess) return true;
  if (evidence != ExecutionMemoryAccessEvidence::Functional || !IsLocalValue(call->GetType())) return false;
  for (size_t i = 0; i < call->args_.size(); ++i) {
    const auto& argument = call->args_[i];
    if (As<PtrType>(argument->GetType()) ||
        (ArgEffectWrites(entry->GetArgEffect(i, call->kwargs_)) && !IsLocalValue(argument->GetType()))) {
      return false;
    }
  }
  return true;
}

std::optional<ReductionBranch> Reduction(const ControlFlowBodyPtr& branch, const backend::Backend& backend) {
  if (!branch || branch->stmts_->stmts_.size() > kStagedBodyLimit) return {};
  ReductionBranch result{};
  for (const auto& stmt : branch->stmts_->stmts_) {
    auto assign = As<AssignStmt>(stmt);
    if (!assign) return {};
    result.read_only_gm &= HasNoGmWrite(assign->value_);
    auto call = As<Call>(assign->value_);
    if (!call) continue;
    if (IsOp(call, "tile.load")) {
      auto stage = Stage(call);
      if (!stage || result.load || backend.TryInferPipe(call) != PipeType::MTE2) return {};
      result.load = Root(assign->var_);
      if (call->args_.size() < 3 || !AsVarLike(call->args_.front())) return {};
      result.load_call = call;
      result.load_result = assign->var_;
      if (!result.load) return {};
      result.stage = *stage;
    } else if (IsOp(call, "tile.row_sum")) {
      if (!result.load || result.scratch || Stage(call) != result.stage || call->args_.size() != 2 ||
          backend.TryInferPipe(call) != PipeType::V) {
        return {};
      }
      result.scratch = Root(call->args_[1]);
      result.reduction_result = assign->var_;
      if (!result.scratch || result.scratch->size_ != result.load->size_) return {};
    }
  }
  if (!result.scratch) return {};
  return result;
}

const reuse_access::AccessEndpoint* TurnoverEndpoint(const AccessAnalysis& analysis, size_t interval,
                                                     size_t loop, const reuse_access::Site& expected,
                                                     PipeType pipe, bool first) {
  const auto& accesses = analysis.DirectionalAccesses(interval);
  if (accesses.size() > reuse_access::kDirectionalAccessLimit) return nullptr;
  const auto issue = std::pair{expected.statement, expected.expression};
  const reuse_access::AccessEndpoint* found = nullptr;
  for (const auto& access : accesses) {
    const auto& endpoint = access.endpoint;
    if (std::find(endpoint.loop_stack.begin(), endpoint.loop_stack.end(), loop) ==
        endpoint.loop_stack.end()) {
      continue;
    }
    const auto site = endpoint.GetSite();
    const auto other = std::pair{site.statement, site.expression};
    if (first ? other < issue : other > issue) {
      // Unknown or additional payload at the loop boundary can obscure the
      // first load or the last scratch use. Metadata is absent from this list.
      return nullptr;
    }
    if (other == issue && site.position == expected.position && site.operand == expected.operand &&
        site.phase == expected.phase && access.pipe == pipe) {
      found = &endpoint;
    }
  }
  return found;
}

bool HasIndependentIssue(const ReductionBranch& first, const ExprPtr& guard, const CountedLoop& loop,
                         const AccessAnalysis& analysis, const reuse_access::AccessEndpoint& outgoing,
                         const reuse_access::AccessEndpoint& incoming,
                         const std::unordered_set<const Var*>& loop_definitions) {
  const auto source = AsVarLike(first.load_call->args_.front());
  if (!analysis.IsLoopInvariantValue(source.get(), loop)) return false;
  struct IssueContext {
    const AccessAnalysis& analysis;
    const CountedLoop& loop;
    const std::unordered_set<const Var*>& loop_definitions;
    size_t earlier_node;
    size_t issue_node;
    const Var* earlier_result = nullptr;
    bool IsParameter(const Var* var) const { return analysis.IsLoopInvariantValue(var, loop); }
    bool IsLoopInduction(const Var* var) const { return loop.statement->loop_var_.get() == var; }
    [[nodiscard]] ExprPtr Definition(const VarPtr& var) const { return analysis.DefinitionOf(var); }
    std::optional<size_t> DefinitionNode(const Var* var) const { return analysis.DefinitionNode(var); }
    bool IsConditionalDefinition(const Var* var) const { return !loop_definitions.count(var); }
    // A captured tile or a second GM load cannot supply a pre-issued scalar
    // address on the next visit. This proof only admits the one input DMA.
    std::optional<bool> Stable(const VarPtr&, size_t&) const { return false; }
    [[nodiscard]] const char* StabilityBlocker() const { return "unknown_crossed_visit_tile"; }
    [[nodiscard]] bool PredecessorLoadCompleted(size_t) const { return false; }
  } context{analysis, loop, loop_definitions, outgoing.node, incoming.node};
  reuse_access::IssueDependency issue;
  issue.Visit(first.load_call, context);
  issue.Visit(guard, context);
  return !issue.blocker && !issue.reaches_earlier_result && issue.gm_load_bases.size() == 1 &&
         issue.gm_load_bases.count(source.get()) != 0;
}

void MatchScratch(size_t loop_id, const CountedLoop& loop, const AllocationPlan& plan,
                  const backend::Backend& backend, const AccessAnalysis& analysis,
                  std::vector<PipelineTurnoverWitness>& witnesses) {
  const auto& body = loop.statement->body_->stmts_->stmts_;
  if (body.size() > kStagedBodyLimit ||
      analysis.AllPipeFences().size() > reuse_access::kDirectionalAccessLimit) {
    return;
  }
  for (const auto& fence : analysis.AllPipeFences()) {
    // A fence outside the crossed loop does not order adjacent visits.
    if (std::find(fence.loop_stack.begin(), fence.loop_stack.end(), loop_id) != fence.loop_stack.end()) {
      return;
    }
  }
  ExprPtr guard;
  Membership previous{};
  std::array<ReductionBranch, 2> first, last;
  std::array<bool, 2> read_only_gm{true, true};
  std::unordered_set<const Var*> loop_definitions;
  for (const auto& stmt : body) {
    const auto branch = As<IfStmt>(stmt);
    if (!branch) {
      const auto assign = As<AssignStmt>(stmt);
      if (!assign || !HasNoGmWrite(assign->value_)) return;
      loop_definitions.insert(assign->var_.get());
      continue;
    }
    size_t budget = reuse_access::kGuardExpressionLimit;
    if (!reuse_access::IsInvariantExpression(branch->condition_, loop, analysis,
                                             reuse_access::InvariantUse::Predicate, budget)) {
      return;
    }
    const auto yes = Reduction(branch->then_body_, backend);
    const auto no = Reduction(branch->else_body_, backend);
    if (!yes || !no || yes->stage != no->stage) return;
    if (!guard) {
      if (yes->stage.second != 0) return;
      first = {*yes, *no};
      guard = branch->condition_;
    } else if (!structural_equal(guard, branch->condition_, false) || yes->stage.first != previous.first ||
               static_cast<int64_t>(yes->stage.second) != static_cast<int64_t>(previous.second) + 1) {
      return;
    }
    previous = yes->stage;
    last = {*yes, *no};
    read_only_gm[0] &= yes->read_only_gm;
    read_only_gm[1] &= no->read_only_gm;
  }
  if (previous.second < 1) return;

  size_t budget = reuse_access::kGuardExpressionLimit;
  const auto constant = reuse_access::EvaluateGuard(guard, {}, analysis, budget);
  const auto& roots = analysis.IntervalsByBase();
  for (size_t side = 0; side < first.size(); ++side) {
    const bool guard_value = side == 0;
    if (constant && (*constant != 0) != guard_value) continue;
    // The common guard selects the same arm in both visits. A possible GM
    // write on that arm could feed the next load through any alias of its
    // source. Decline the bonus when there is no disjointness proof.
    if (!read_only_gm[side]) continue;
    const auto initial = roots.find(first[side].load->base_.get());
    const auto terminal = roots.find(last[side].scratch->base_.get());
    if (initial == roots.end() || terminal == roots.end() || initial->second == terminal->second ||
        reuse_access::LifetimePairBlocker(plan, {terminal->second, initial->second})) {
      continue;
    }
    auto old = analysis.AssignmentSite(last[side].reduction_result.get(), reuse_access::AccessKind::Read);
    const auto next = analysis.AssignmentSite(first[side].load_result.get(), reuse_access::AccessKind::Write);
    // The reduction's result names the statement. Its scratch is argument 1.
    old.operand = 1;
    const auto* outgoing = TurnoverEndpoint(analysis, terminal->second, loop_id, old, PipeType::V, false);
    const auto* incoming = TurnoverEndpoint(analysis, initial->second, loop_id, next, PipeType::MTE2, true);
    if (!outgoing || !incoming || reuse_access::ExecutionBlocker(*outgoing, *incoming, true, analysis) ||
        !HasIndependentIssue(first[side], guard, loop, analysis, *outgoing, *incoming, loop_definitions)) {
      continue;
    }
    witnesses.push_back({terminal->second,
                         initial->second,
                         loop_id,
                         previous.first,
                         previous.second,
                         0,
                         guard_value,
                         {old.statement, old.expression, old.operand},
                         {next.statement, next.expression, next.operand}});
  }
}

struct Load {
  ExprPtr row, column, valid_rows;
  int64_t width;
  MemRefPtr ref;
  const Var* result;
};

std::optional<Load> AccumulatorLoad(const CallPtr& call, const VarPtr& result) {
  if (call->args_.size() != 4) return {};
  auto tile = As<TileType>(result->GetType());
  auto indices = As<MakeTuple>(call->args_[1]), shape = As<MakeTuple>(call->args_[2]),
       valid = As<MakeTuple>(call->args_[3]);
  auto ref = Root(result);
  if (!ref || tile->dtype_ != DataType::INT32 || !indices || !shape || !valid ||
      indices->elements_.size() != 2 || shape->elements_.size() != 2 || valid->elements_.size() != 2) {
    return {};
  }
  auto width = As<ConstInt>(shape->elements_[1]);
  if (!width || width->value_ <= 0 || !AreExprsEqual(width, valid->elements_[1])) return {};
  return Load{indices->elements_[0], indices->elements_[1], valid->elements_[0], width->value_, ref,
              result.get()};
}

struct Store {
  ExprPtr destination, result;
  Membership stage;
  ExprPtr row, column, valid_rows;
  int64_t width;
  MemRefPtr ref;
};

std::optional<Store> CastStore(const CallPtr& store, const VarPtr& result, const AccessAnalysis& analysis) {
  if (store->args_.size() != 3 || !store->kwargs_.empty()) return {};
  const auto& source = store->args_[0];
  const auto view = analysis.StoredCastView(result.get(), source);
  if (!view || view->shape->args_.size() != 3) return {};
  const auto& shape = view->shape;
  auto producer = shape->args_[0];
  auto stage = Stage(view->cast);
  auto ref = Root(source), original = Root(producer);
  auto tile = As<TileType>(producer->GetType());
  auto idx = As<MakeTuple>(store->args_[1]);
  auto width = As<ConstInt>(shape->args_[2]);
  if (!stage || Stage(shape) != stage || !ref || !original || ref->base_ != original->base_ ||
      ref->size_ != original->size_ || tile->dtype_ != DataType::BF16 || !idx || idx->elements_.size() != 2 ||
      !width || width->value_ <= 0 || tile->shape_.size() != 2 || !AreExprsEqual(tile->shape_[1], width)) {
    return {};
  }
  return Store{store->args_[2],   result,          *stage,        idx->elements_[0],
               idx->elements_[1], shape->args_[1], width->value_, ref};
}

void MatchStores(size_t loop_id, const ForStmt* loop, const AccessAnalysis& analysis,
                 std::vector<SplitStoreHandoff>& pairs) {
  // Match a split projection store: the same indexed accumulator DMA covers
  // both column segments. Price reuse of its root by the narrower trailing
  // cast result across iterations. Dynamic rows make this a possible hazard.
  std::map<Membership, std::vector<Load>> loads;
  std::map<Membership, std::vector<Store>> stores;
  for (const auto& stmt : loop->body_->stmts_->stmts_) {
    auto assign = As<AssignStmt>(stmt);
    if (!assign) continue;
    auto call = As<Call>(assign->value_);
    if (!call) continue;
    if (IsOp(call, "tile.load")) {
      auto stage = Stage(call);
      auto load = AccumulatorLoad(call, assign->var_);
      if (stage && load) loads[*stage].push_back(*load);
    } else if (IsOp(call, "tile.store")) {
      auto store = CastStore(call, assign->var_, analysis);
      if (store && loads.count(store->stage)) stores[store->stage].push_back(*store);
    }
  }
  for (const auto& [stage, segments] : stores) {
    auto found = loads.find(stage);
    if (segments.size() != 2 || found == loads.end() || found->second.size() != 1) continue;
    const auto& load = found->second.front();
    const auto& wide = segments.front();
    const auto& narrow = segments.back();
    auto column = As<Add>(narrow.column);
    if (wide.result != narrow.destination || !column || wide.width <= narrow.width ||
        load.width - wide.width != narrow.width || !AreExprsEqual(load.column, wide.column) ||
        !AreExprsEqual(column->left_, wide.column) || !As<ConstInt>(column->right_) ||
        As<ConstInt>(column->right_)->value_ != wide.width || !AreExprsEqual(load.row, wide.row) ||
        !AreExprsEqual(load.row, narrow.row) || !AreExprsEqual(load.valid_rows, wide.valid_rows) ||
        !AreExprsEqual(load.valid_rows, narrow.valid_rows)) {
      continue;
    }
    pairs.push_back({load.ref->base_.get(), narrow.ref->base_.get(), load.result,
                     AsVarLike(narrow.result).get(), loop_id});
  }
}

}  // namespace

std::vector<SplitStoreHandoff> DiscoverPipelineHandoffs(const AllocationPlan& plan,
                                                        const backend::Backend& backend,
                                                        const AccessAnalysis& analysis,
                                                        std::vector<PipelineTurnoverWitness>* turnovers) {
  std::vector<SplitStoreHandoff> splits;
  // Preserve the split-store rule's whole-function fence exclusion.
  const bool allow_splits = analysis.AllPipeFences().empty();
  const bool allow_scratch = turnovers && !analysis.ExceedsDirectionalControlDepth();
  if ((!allow_scratch && !allow_splits) || analysis.HasEarlyExit() || analysis.HasUnmodelledSync()) {
    return splits;
  }
  for (const auto& [id, loop] : analysis.Loops()) {
    if (!reuse_access::HasSequentialBackedge(loop)) continue;
    if (allow_splits) MatchStores(id, loop.statement, analysis, splits);
    if (allow_scratch) MatchScratch(id, loop, plan, backend, analysis, *turnovers);
  }
  return splits;
}
}  // namespace pypto::ir::dsa_adapter
