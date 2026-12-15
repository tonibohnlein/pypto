// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#include "pipeline_reuse.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "reuse_access_analysis.h"
#include "reuse_access_contracts.h"
#include "reuse_access_facts.h"
#include "reuse_execution_paths.h"
#include "reuse_witness.h"

namespace pypto::ir::dsa_adapter {
namespace {
using Membership = std::pair<int32_t, int32_t>;

std::optional<Membership> Stage(const CallPtr& call) {
  const auto groups = ParsePipelineMembership(call->GetAttr<std::string>(kPipelineMembershipAttr, ""));
  if (groups.size() != 1) return {};
  return groups.front();
}

MemRefPtr Root(const ExprPtr& value) {
  auto tile = As<TileType>(value->GetType());
  if (!tile || tile->memory_space_ != MemorySpace::Vec || !tile->memref_) return {};
  auto ref = GetDefinedMemRef(tile);
  auto offset = As<ConstInt>(ref->byte_offset_);
  if (!offset || offset->value_ != 0 || ref->slot_count_ != 1 || ref->slot_index_ || ref->is_pinned_) {
    return {};
  }
  return ref;
}

using reuse_access::AccessAnalysis;
using reuse_access::CountedLoop;

constexpr size_t kStagedBodyLimit = 64;

bool HasSequentialBackedge(const CountedLoop& loop) {
  if (!loop.statement || loop.statement->kind_ != ForKind::Sequential || !loop.trip_count ||
      *loop.trip_count < 2) {
    return false;
  }
  const auto step = transform_utils::EvalConstInt(loop.statement->step_);
  return step && *step > 0;
}

// A scalar defined before the loop has the same SSA value on both visits.
// In-loop values, including carried arguments and induction variables, do
// not establish recurrence even when the stage guards are identical.
bool IsInvariantGuard(const ExprPtr& guard, const CountedLoop& loop, const AccessAnalysis& analysis,
                      size_t& budget) {
  if (!guard || budget == 0) return false;
  --budget;
  if (As<ConstBool>(guard) || As<ConstInt>(guard)) return true;
  if (const auto var = AsVarLike(guard)) {
    return As<ScalarType>(var->GetType()) && analysis.IsLoopInvariantValue(var.get(), loop);
  }
  if (const auto negate = As<Not>(guard)) return IsInvariantGuard(negate->operand_, loop, analysis, budget);
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(guard);
  if (!binary) return false;
  switch (guard->GetKind()) {
    case ObjectKind::Eq:
    case ObjectKind::Ne:
    case ObjectKind::Lt:
    case ObjectKind::Le:
    case ObjectKind::Gt:
    case ObjectKind::Ge:
    case ObjectKind::And:
    case ObjectKind::Or:
      return IsInvariantGuard(binary->left_, loop, analysis, budget) &&
             IsInvariantGuard(binary->right_, loop, analysis, budget);
    default:
      return false;
  }
}

struct ReductionBranch {
  Membership stage;
  MemRefPtr load;
  MemRefPtr scratch;
  VarPtr load_source;
  VarPtr load_result;
  VarPtr reduction_result;
};

std::optional<ReductionBranch> Reduction(const ControlFlowBodyPtr& branch, const backend::Backend& backend) {
  if (!branch || branch->stmts_->stmts_.size() > kStagedBodyLimit) return {};
  ReductionBranch result{};
  for (const auto& stmt : branch->stmts_->stmts_) {
    auto assign = As<AssignStmt>(stmt);
    if (!assign) return {};
    auto call = As<Call>(assign->value_);
    if (!call) continue;
    if (IsOp(call, "tile.load")) {
      auto stage = Stage(call);
      if (!stage || result.load || backend.TryInferPipe(call) != PipeType::MTE2) return {};
      result.load = Root(assign->var_);
      if (call->args_.empty()) return {};
      result.load_source = AsVarLike(call->args_.front());
      if (!result.load_source) return {};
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

bool IsTurnoverEndpoint(const AccessAnalysis& analysis, size_t interval, size_t loop,
                        const reuse_access::Site& expected, PipeType pipe, bool first) {
  const auto& accesses = analysis.DirectionalAccesses(interval);
  if (accesses.size() > reuse_access::kDirectionalAccessLimit) return false;
  const auto issue = std::pair{expected.statement, expected.expression};
  bool found = false;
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
      return false;
    }
    if (other == issue && site.position == expected.position && site.operand == expected.operand &&
        site.phase == expected.phase && access.pipe == pipe) {
      found = true;
    }
  }
  return found;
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
  for (const auto& stmt : body) {
    const auto branch = As<IfStmt>(stmt);
    if (!branch) {
      if (!As<AssignStmt>(stmt)) return;
      continue;
    }
    size_t budget = reuse_access::kGuardExpressionLimit;
    if (!IsInvariantGuard(branch->condition_, loop, analysis, budget)) return;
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
  }
  if (previous.second < 1) return;

  size_t budget = reuse_access::kGuardExpressionLimit;
  const auto constant = reuse_access::EvaluateGuard(guard, {}, analysis, budget);
  const auto& roots = analysis.IntervalsByBase();
  for (size_t side = 0; side < first.size(); ++side) {
    const bool guard_value = side == 0;
    if (constant && (*constant != 0) != guard_value) continue;
    // A carried GM value can be the previous reduction's stored result.
    // Require the source SSA value to predate the loop before claiming an
    // extra handoff. Unknown provenance keeps the ordinary stage preference.
    if (!analysis.IsLoopInvariantValue(first[side].load_source.get(), loop)) continue;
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
    if (!IsTurnoverEndpoint(analysis, terminal->second, loop_id, old, PipeType::V, false) ||
        !IsTurnoverEndpoint(analysis, initial->second, loop_id, next, PipeType::MTE2, true)) {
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

using Definitions = std::unordered_map<const Expr*, CallPtr>;
std::optional<Store> CastStore(const CallPtr& store, const VarPtr& result, const Definitions& definitions) {
  if (store->args_.size() != 3 || !store->kwargs_.empty()) return {};
  const auto& source = store->args_[0];
  auto shape = definitions.find(source.get());
  if (shape == definitions.end() || !IsOp(shape->second, "tile.set_validshape") ||
      shape->second->args_.size() != 3) {
    return {};
  }
  auto producer = shape->second->args_[0];
  auto cast = definitions.find(producer.get());
  if (cast == definitions.end() || !IsOp(cast->second, "tile.cast")) return {};
  auto stage = Stage(cast->second);
  auto ref = Root(source), original = Root(producer);
  auto tile = As<TileType>(producer->GetType());
  auto idx = As<MakeTuple>(store->args_[1]);
  auto width = As<ConstInt>(shape->second->args_[2]);
  if (!stage || Stage(shape->second) != stage || !ref || !original || ref->base_ != original->base_ ||
      ref->size_ != original->size_ || tile->dtype_ != DataType::BF16 || !idx || idx->elements_.size() != 2 ||
      !width || width->value_ <= 0 || tile->shape_.size() != 2 || !AreExprsEqual(tile->shape_[1], width)) {
    return {};
  }
  return Store{store->args_[2],         result,        *stage, idx->elements_[0], idx->elements_[1],
               shape->second->args_[1], width->value_, ref};
}

void MatchStores(size_t loop_id, const ForStmt* loop, std::vector<SplitStoreHandoff>& pairs) {
  // Match a split projection store: the same indexed accumulator DMA covers
  // both column segments. Price reuse of its root by the narrower trailing
  // cast result across iterations. Dynamic rows make this a possible hazard.
  Definitions definitions;
  std::map<Membership, std::vector<Load>> loads;
  std::map<Membership, std::vector<Store>> stores;
  for (const auto& stmt : loop->body_->stmts_->stmts_) {
    auto assign = As<AssignStmt>(stmt);
    if (!assign) continue;
    auto call = As<Call>(assign->value_);
    if (!call) continue;
    definitions.emplace(assign->var_.get(), call);
    if (IsOp(call, "tile.load")) {
      auto stage = Stage(call);
      auto load = AccumulatorLoad(call, assign->var_);
      if (stage && load) loads[*stage].push_back(*load);
    } else if (IsOp(call, "tile.store")) {
      auto store = CastStore(call, assign->var_, definitions);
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
    if (!HasSequentialBackedge(loop)) continue;
    if (allow_splits) MatchStores(id, loop.statement, splits);
    if (allow_scratch) MatchScratch(id, loop, plan, backend, analysis, *turnovers);
  }
  return splits;
}
}  // namespace pypto::ir::dsa_adapter
