// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#include "pipeline_reuse.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"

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
  if (!offset || offset->value_ != 0 || ref->slot_count_ != 1 || ref->is_pinned_) return {};
  return ref;
}

// Only count actual sequential backedges. Work on the immediate statements of
// each loop, so nested loops and distinct pipeline groups never share endpoints.
template <typename Pairs>
class LoopVisitor final : public IRVisitor {
 public:
  using MatchLoop = void (*)(const ForStmtPtr&, Pairs&);
  explicit LoopVisitor(MatchLoop match) : match_(match) {}
  Pairs pairs;

 private:
  void VisitStmt_(const ForStmtPtr& loop) override {
    auto lo = As<ConstInt>(loop->start_), hi = As<ConstInt>(loop->stop_), step = As<ConstInt>(loop->step_);
    if (loop->kind_ == ForKind::Sequential && lo && hi && step && step->value_ > 0 &&
        hi->value_ > lo->value_ &&
        static_cast<uint64_t>(hi->value_) - static_cast<uint64_t>(lo->value_) >
            static_cast<uint64_t>(step->value_)) {
      match_(loop, pairs);
    }
    IRVisitor::VisitStmt_(loop);
  }
  MatchLoop match_;
};

struct ReductionBranch {
  Membership stage;
  MemRefPtr load;
  MemRefPtr scratch;
};

std::optional<ReductionBranch> Reduction(const ControlFlowBodyPtr& branch) {
  ReductionBranch result{};
  for (const auto& stmt : branch->stmts_->stmts_) {
    auto assign = As<AssignStmt>(stmt);
    if (!assign) return {};
    auto call = As<Call>(assign->value_);
    if (!call) continue;
    if (IsOp(call, "tile.load")) {
      auto stage = Stage(call);
      if (!stage || result.load) return {};
      result.load = Root(assign->var_);
      if (!result.load) return {};
      result.stage = *stage;
    } else if (IsOp(call, "tile.row_sum")) {
      if (!result.load || result.scratch || Stage(call) != result.stage || call->args_.size() < 2) return {};
      result.scratch = Root(call->args_[1]);
      if (!result.scratch || result.scratch->size_ != result.load->size_) return {};
    }
  }
  if (!result.scratch) return {};
  return result;
}

void MatchScratch(const ForStmtPtr& loop, PipelineRootPairs& pairs) {
  ExprPtr guard;
  Membership previous{};
  std::array<MemRefPtr, 2> first, last;
  for (const auto& stmt : loop->body_->stmts_->stmts_) {
    auto branch = As<IfStmt>(stmt);
    if (!branch) {
      if (!As<AssignStmt>(stmt)) return;
      continue;
    }
    auto yes = Reduction(branch->then_body_), no = Reduction(branch->else_body_);
    if (!yes || !no || yes->stage != no->stage) return;
    if (!guard) {
      if (yes->stage.second != 0) return;
      first = {yes->load, no->load};
      guard = branch->condition_;
    } else if (!structural_equal(guard, branch->condition_, false) || yes->stage.first != previous.first ||
               static_cast<int64_t>(yes->stage.second) != static_cast<int64_t>(previous.second) + 1) {
      return;
    }
    previous = yes->stage;
    last = {yes->scratch, no->scratch};
  }
  if (previous.second < 1) return;
  for (size_t side = 0; side < first.size(); ++side) {
    pairs.emplace_back(first[side]->base_.get(), last[side]->base_.get());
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

void MatchStores(const ForStmtPtr& loop, std::vector<SplitStoreHandoff>& pairs) {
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
    pairs.push_back(
        {load.ref->base_.get(), narrow.ref->base_.get(), load.result, AsVarLike(narrow.result).get()});
  }
}

}  // namespace

PipelineRootPairs FindGuardedScratchHandoffs(const FunctionPtr& func, const backend::Backend* backend) {
  if (!backend || backend->GetTargetName() != "a2a3" || func->GetAttr<bool>(kAttrBufferIrSelected, false)) {
    return {};
  }
  LoopVisitor<PipelineRootPairs> visitor(MatchScratch);
  visitor.VisitStmt(func->body_);
  return visitor.pairs;
}

std::vector<SplitStoreHandoff> FindSplitStoreHandoffs(const FunctionPtr& func) {
  LoopVisitor<std::vector<SplitStoreHandoff>> visitor(MatchStores);
  visitor.VisitStmt(func->body_);
  return visitor.pairs;
}
}  // namespace pypto::ir::dsa_adapter
