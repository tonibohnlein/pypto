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

#include "src/ir/transforms/auto_layout/nz_register_producer.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "src/ir/transforms/utils/packed_fifo_sources.h"
#include "src/ir/transforms/utils/split_fifo_slots.h"

namespace pypto::ir::auto_layout {
namespace {

class References : public IRVisitor {
 public:
  std::unordered_map<const Var*, size_t> reads;
  std::unordered_map<std::string, size_t> callees;
  std::unordered_map<const Var*, size_t> readonly_uses;
  bool manual_flags = false;
  bool manual_sync = false;

 protected:
  void VisitVarLike_(const VarPtr& var) override { ++reads[var.get()]; }
  void VisitStmt_(const AssignStmtPtr& stmt) override { VisitExpr(stmt->value_); }
  void VisitExpr_(const CallPtr& call) override {
    if (As<GlobalVar>(call->op_)) ++callees[call->op_->name_];
    // A flat register load reads the full declared window. Exclude an input
    // whose backing escapes or whose descriptor can be narrowed through an alias.
    const auto& registry = OpRegistry::GetInstance();
    if (registry.IsRegistered(call->op_->name_)) {
      const auto alias = op_predicates::GetBufferAliasSource(call);
      const auto& entry = registry.GetEntry(call->op_->name_);
      for (size_t i = 0; entry.GetIRStage() == OpIRStage::Functional && i < call->args_.size(); ++i) {
        if (const auto var = AsVarLike(call->args_[i]);
            var && var != alias && entry.GetArgEffect(i, call->kwargs_) == ArgEffect::Read)
          ++readonly_uses[var.get()];
      }
    }
    manual_flags |= IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag");
    manual_sync |=
        manual_flags || IsOp(call, "system.aiv_initialize_pipe") || IsOp(call, "system.aic_initialize_pipe");
    IRVisitor::VisitExpr_(call);
  }
};

// An NZ address groups bytes into panels. For a panel width of P elements,
// the address is panel * rows * P + row * P + lane.
// A single block-stride store can implement a dense ND register write only
// when it starts at a panel boundary and ends within the same logical row.
ExprPtr NzOffset(ExprPtr nd, int64_t rows, int64_t cols, int64_t lanes, int64_t panel_cols,
                 const std::unordered_map<const Var*, int64_t>& row_limits) {
  const auto span = nd->span_;
  int64_t column = 0;
  ExprPtr row;
  if (auto offset = As<ConstInt>(nd)) {
    if (offset->value_ < 0 || offset->value_ >= rows * cols) return nullptr;
    column = offset->value_ % cols;
    row = MakeIndexConst(offset->value_ / cols * panel_cols, span);
  } else {
    if (auto add = As<Add>(nd)) {
      auto c = As<ConstInt>(add->right_);
      if (!c) return nullptr;
      column = c->value_;
      nd = add->left_;
    }
    auto mul = As<Mul>(nd);
    if (!mul || !IsConstValue(mul->right_, cols)) return nullptr;
    const auto index = AsVarLike(mul->left_);
    const auto limit = row_limits.find(index.get());
    if (limit == row_limits.end() || limit->second > rows) return nullptr;
    row = std::make_shared<Mul>(mul->left_, MakeIndexConst(panel_cols, span), DataType::INDEX, span);
  }
  if (column < 0 || column % panel_cols || lanes <= 0 || lanes > cols || column > cols - lanes)
    return nullptr;
  if (column == 0) return row;
  return std::make_shared<Add>(row, MakeIndexConst(column * rows, span), DataType::INDEX, span);
}

class Retype : public IRMutator {
 public:
  Retype(const TileTypePtr& type, int64_t pitch) : type_(type), pitch_(pitch) {}
  void Bind(const VarPtr& var) {
    var_remap_[var.get()] = std::make_shared<Var>(var->name_hint_, type_, var->span_);
  }
  void FoldTileCarry(const ForStmtPtr& loop, const VarPtr& backing) {
    if (!loop || loop->iter_args_.empty()) return;
    folded_loop_ = loop;
    const auto replacement = As<Var>(VisitExpr(backing));
    var_remap_[loop->iter_args_.front().get()] = replacement;
    var_remap_[loop->return_vars_.front().get()] = replacement;
  }
  VarPtr implicit_mask;
  int64_t full_mask_lanes = 0;
  // Physical NZ offsets of stores, including stores through earlier results.
  std::unordered_map<const Call*, ExprPtr> calls;

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    if (loop != folded_loop_) return IRMutator::VisitStmt_(loop);
    // The proof established that the carry only forwards one mutable backing.
    // VF hardware loops can carry registers, but a tile handle need not be one.
    auto changed = MutableCopy(loop);
    changed->iter_args_.clear();
    changed->return_vars_.clear();
    changed->body_ = std::make_shared<ControlFlowBody>(loop->body_->stmts_, std::vector<ExprPtr>{},
                                                       loop->body_->span_, loop->body_->yield_span_);
    return IRMutator::VisitStmt_(ForStmtPtr(changed));
  }
  StmtPtr VisitStmt_(const RegScopeStmtPtr& scope) override {
    auto outer_mask = std::exchange(mask_binding_, nullptr);
    auto changed = As<RegScopeStmt>(IRMutator::VisitStmt_(scope));
    auto bind = std::exchange(mask_binding_, std::move(outer_mask));
    if (!bind) return changed;
    auto result = MutableCopy(changed);
    result->body_ = SeqStmts::Flatten({bind, changed->body_}, scope->span_);
    return result;
  }
  ExprPtr VisitExpr_(const CallPtr& call) override {
    auto changed = As<Call>(IRMutator::VisitExpr_(call));
    const auto it = calls.find(call.get());
    if (it == calls.end()) return changed;
    auto args = changed->args_;
    auto kwargs = changed->kwargs_;
    args[1] = VisitExpr(it->second);
    if (args.size() == 3 && full_mask_lanes) {
      if (!implicit_mask && !mask_binding_) {
        auto mask = OpRegistry::GetInstance().Create(
            "reg.full_mask", {}, {{"lanes", static_cast<int>(full_mask_lanes)}}, call->span_);
        auto var = std::make_shared<Var>("nz_full_mask", mask->GetType(), call->span_);
        mask_binding_ = std::make_shared<AssignStmt>(var, mask, call->span_);
      }
      args.push_back(implicit_mask ? implicit_mask : mask_binding_->var_);
    }
    kwargs.erase(std::remove_if(kwargs.begin(), kwargs.end(),
                                [](const auto& kv) { return kv.first == "block_stride"; }),
                 kwargs.end());
    kwargs.emplace_back("block_stride", static_cast<int>(pitch_));
    return std::make_shared<Call>(changed->op_, std::move(args), std::move(kwargs), changed->attrs_, type_,
                                  call->span_);
  }

 private:
  TileTypePtr type_;
  int64_t pitch_;
  AssignStmtPtr mask_binding_;
  ForStmtPtr folded_loop_;
};

struct Register2DWrite {
  VarPtr backing;
  TileTypePtr boxed;
  int64_t rows;
  int64_t cols;
  std::unique_ptr<Retype> rewrite;
  std::vector<const Var*> aliases;
  double store_count = 0;
};

/// Index all candidate destinations in one VF walk. Each SSA store alias
/// belongs to exactly one candidate, so a store is checked only once.
class StorePlans : public IRVisitor {
 public:
  explicit StorePlans(ProducerDiscoveryCounts* counts) : counts_(counts) {}

  void Add(const VarPtr& formal, const VarPtr& backing, const TileTypePtr& boxed) {
    const auto rows = As<ConstInt>(boxed->shape_[0])->value_;
    const auto cols = As<ConstInt>(boxed->shape_[1])->value_;
    owners_.emplace(formal.get(), Alias{writes.size(), 0});
    auto rewrite = std::make_unique<Retype>(boxed, rows);
    rewrite->Bind(formal);
    writes.push_back({backing, boxed, rows, cols, std::move(rewrite), {formal.get()}});
  }

  bool IsExclusive(const Register2DWrite& write, const References& refs) const {
    return !has_early_exit_ && !write.rewrite->calls.empty() &&
           std::all_of(write.aliases.begin(), write.aliases.end(), [&](const Var* alias) {
             const auto reads = refs.reads.find(alias);
             return (reads == refs.reads.end() ? 0 : reads->second) == owners_.at(alias).reads;
           });
  }

  std::vector<Register2DWrite> writes;

 private:
  void VisitStmt_(const ForStmtPtr& stmt) override {
    const auto stop = As<ConstInt>(stmt->stop_);
    if (stmt->GetHardwareLoopPolicy() != HardwareLoopPolicy::Require || !stop || stop->value_ <= 0 ||
        !IsConstValue(stmt->start_, 0) || !IsConstValue(stmt->step_, 1)) {
      return;
    }
    const auto prior = invocations_;
    const auto prior_rows = max_rows_;
    invocations_ *= static_cast<double>(stop->value_);
    max_rows_ = std::max(max_rows_, stop->value_);
    row_limits_.emplace(stmt->loop_var_.get(), stop->value_);
    VisitControlFlowBody(stmt->body_);
    row_limits_.erase(stmt->loop_var_.get());
    invocations_ = prior;
    max_rows_ = prior_rows;
  }

  void VisitStmt_(const IfStmtPtr&) override { has_early_exit_ = true; }
  void VisitStmt_(const WhileStmtPtr&) override { has_early_exit_ = true; }
  void VisitStmt_(const BreakStmtPtr&) override { has_early_exit_ = true; }
  void VisitStmt_(const ContinueStmtPtr&) override { has_early_exit_ = true; }

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (counts_) ++counts_->vf_assignments;
    const auto store = As<Call>(stmt->value_);
    if (!IsOp(store, "reg.store")) return;
    if (counts_) ++counts_->store_visits;
    const auto dest = AsVarLike(store->args_[0]);
    const auto it = owners_.find(dest.get());
    if (it == owners_.end() || store->GetKwarg<int>("block_stride", 1) != 1) return;
    const size_t owner = it->second.owner;
    auto& write = writes[owner];
    const auto vec = As<RegType>(store->args_[2]->GetType());
    const auto tile = As<TileType>(dest->GetType());
    if (max_rows_ > write.rows || !vec || !tile || vec->GetDType() != tile->dtype_) return;
    const auto panel = backend::NativeVecToMatPanelColumns(tile->dtype_);
    if (!panel) return;
    auto offset = NzOffset(store->args_[1], write.rows, write.cols, vec->GetLanes(), *panel, row_limits_);
    if (!offset) return;
    write.store_count += invocations_;
    ++it->second.reads;
    owners_.emplace(stmt->var_.get(), Alias{owner, 0});
    write.aliases.push_back(stmt->var_.get());
    write.rewrite->Bind(stmt->var_);
    write.rewrite->calls.emplace(store.get(), std::move(offset));
  }

  struct Alias {
    size_t owner;
    size_t reads;
  };

  ProducerDiscoveryCounts* counts_;
  bool has_early_exit_ = false;
  int64_t max_rows_ = 0;
  double invocations_ = 1.0;
  std::unordered_map<const Var*, Alias> owners_;
  std::unordered_map<const Var*, int64_t> row_limits_;
};

CallPtr StmtCall(const StmtPtr& stmt) {
  if (auto assign = As<AssignStmt>(stmt)) return As<Call>(assign->value_);
  if (auto eval = As<EvalStmt>(stmt)) return As<Call>(eval->expr_);
  return nullptr;
}

// Store recipes describe the representation they can write, independently of
// where that representation is consumed.
TileTypePtr PlainNzDestination(const backend::AscendLayoutSpec& target, const VarPtr& source,
                               const VarPtr& param) {
  const auto src = As<TileType>(source->GetType());
  const auto formal = As<TileType>(param->GetType());
  if (!src || !formal || src->memory_space_ != MemorySpace::Vec ||
      !backend::SupportsVecToMatRegisterProducer(target, src->dtype_) || src->memref_ || formal->memref_ ||
      src->shape_.size() != 2 || formal->dtype_ != src->dtype_ ||
      !tile_view_semantics::ShapeExprListsEquivalent(formal->shape_, src->shape_)) {
    return nullptr;
  }
  const auto rows = As<ConstInt>(src->shape_[0]);
  const auto cols = As<ConstInt>(src->shape_[1]);
  // A RowPlusOne store uses rows + 1 as its signed 16-bit block stride.
  if (!rows || !cols || rows->value_ <= 0 || cols->value_ <= 0 || rows->value_ >= INT16_MAX) {
    return nullptr;
  }
  const auto dense = [&](const TileType& type) {
    const auto view = tile_view_semantics::GetEffectiveTileView(type);
    return view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box &&
           view.compact == CompactMode::null && (!view.start_offset || IsConstValue(view.start_offset, 0)) &&
           (view.stride.empty() || (view.stride.size() == 2 && IsConstValue(view.stride[0], cols->value_) &&
                                    IsConstValue(view.stride[1], 1))) &&
           tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, type.shape_);
  };
  if (!dense(*src) || !dense(*formal)) return nullptr;
  auto view = tile_view_semantics::GetEffectiveTileView(*src);
  view.stride.clear();
  view.blayout = TileLayout::col_major;
  view.slayout = TileLayout::row_major;
  view.fractal = 512;
  const auto box = tile_view_semantics::GetBoxedTileAlignment(view, src->dtype_);
  if (!box || rows->value_ % box->rows || cols->value_ % box->cols) return nullptr;
  return std::make_shared<TileType>(src->shape_, src->dtype_, std::nullopt, view, MemorySpace::Vec);
}

bool CanConsumeProducer(const backend::AscendLayoutSpec& target, const CallPtr& handoff,
                        const TileTypePtr& representation) {
  if (!representation) return false;
  const auto dst = As<TileType>(handoff->GetType());
  if (!dst) return false;
  if (IsOp(handoff, "tile.aic_gather")) {
    return handoff->GetKwarg<int>("split", -1) == kSplitUpDown &&
           handoff->GetKwarg<int>("lane_stride", 0) == 0 &&
           backend::AcceptsSplitFifoSource(target, backend::VecToMatTransfer::SplitGather, *representation,
                                           *dst);
  }
  auto offsets = IsOp(handoff, "tile.assemble") ? As<MakeTuple>(handoff->args_[2]) : nullptr;
  if (IsOp(handoff, "tile.assemble") && !offsets) return false;
  const auto boundary = backend::ResolveVecToMatBoundary(target, representation, dst, offsets);
  return boundary && boundary->Classify(*representation) == backend::VecToMatHandoff::DirectNZ;
}

}  // namespace

namespace {
struct FlatCastSpan {
  int64_t first = 0;
  int64_t advance = 0;
};

// Values are affine in the iteration number, including loops with nonzero
// starts or steps above one. Check both endpoints of each original operation.
std::optional<FlatCastSpan> FlatCastOffset(const ExprPtr& expr,
                                           const std::unordered_map<const Var*, FlatCastSpan>& scalars,
                                           int64_t iterations, int budget = 24) {
  if (budget == 0 || !expr) return std::nullopt;
  const auto type = As<ScalarType>(expr->GetType());
  if (!type || type->dtype_ != DataType::INDEX) return std::nullopt;
  if (const auto val = As<ConstInt>(expr)) return FlatCastSpan{val->value_, 0};
  if (const auto var = AsVarLike(expr)) {
    const auto it = scalars.find(var.get());
    return it == scalars.end() ? std::nullopt : std::optional<FlatCastSpan>(it->second);
  }
  const auto binary = As<BinaryExpr>(expr);
  if (!binary) return std::nullopt;
  auto lhs = FlatCastOffset(binary->left_, scalars, iterations, budget - 1);
  auto rhs = FlatCastOffset(binary->right_, scalars, iterations, budget - 1);
  if (!lhs || !rhs) return std::nullopt;
  FlatCastSpan result;
  if (As<Add>(expr)) {
    if (__builtin_add_overflow(lhs->first, rhs->first, &result.first) ||
        __builtin_add_overflow(lhs->advance, rhs->advance, &result.advance))
      return std::nullopt;
  } else if (As<Sub>(expr)) {
    if (__builtin_sub_overflow(lhs->first, rhs->first, &result.first) ||
        __builtin_sub_overflow(lhs->advance, rhs->advance, &result.advance))
      return std::nullopt;
  } else if (As<Mul>(expr)) {
    if (rhs->advance != 0) std::swap(lhs, rhs);
    if (rhs->advance != 0 || __builtin_mul_overflow(lhs->first, rhs->first, &result.first) ||
        __builtin_mul_overflow(lhs->advance, rhs->first, &result.advance))
      return std::nullopt;
  } else {
    return std::nullopt;
  }
  int64_t last;
  if (__builtin_mul_overflow(result.advance, iterations - 1, &last) ||
      __builtin_add_overflow(result.first, last, &last))
    return std::nullopt;
  return result;
}

bool IsDenseFlatCastTile(const TileTypePtr& tile, DataType dtype, int64_t elements) {
  if (!tile || tile->memref_ || tile->dtype_ != dtype || tile->GetMemorySpace() != MemorySpace::Vec ||
      tile->shape_.size() != 1 || !IsConstValue(tile->shape_[0], elements))
    return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  return view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box &&
         view.compact == CompactMode::null && (!view.start_offset || IsConstValue(view.start_offset, 0)) &&
         (view.stride.empty() || (view.stride.size() == 1 && IsConstValue(view.stride.front(), 1))) &&
         tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, tile->shape_);
}

// The loop writes one contiguous range per iteration. Sorted intervals prove
// that each range has no gaps or overlaps, and that consecutive iterations
// partition the tile without unrolling the loop.
std::vector<FlatCastStore> ProveFlatCastStores(const FunctionPtr& vf, int64_t rows, int64_t cols,
                                               DataType dtype, ForStmtPtr& proven_loop, double& store_count) {
  const int64_t elements = rows * cols;  // Checked by the backend boundary.
  const int64_t panel = 32 / dtype.GetByte();
  if (vf->params_.size() != 2 || vf->return_types_.size() != 1 ||
      !IsDenseFlatCastTile(As<TileType>(vf->params_[1]->GetType()), dtype, elements) ||
      !IsDenseFlatCastTile(As<TileType>(vf->return_types_[0]), dtype, elements))
    return {};
  const auto body = As<SeqStmts>(vf->body_);
  if (!body || body->stmts_.size() != 2) return {};
  const auto scope = As<RegScopeStmt>(body->stmts_.front());
  const auto ret = As<ReturnStmt>(body->stmts_.back());
  const auto seq = scope ? As<SeqStmts>(scope->body_) : nullptr;
  if (!seq || !ret || ret->value_.size() != 1) return {};

  auto sequence = seq;
  std::unordered_map<const Var*, size_t> destination_uses{{vf->params_[1].get(), 0}};
  std::unordered_set<const Var*> full_masks;
  std::unordered_map<const Var*, FlatCastSpan> scalars;
  std::vector<FlatCastStore> stores;
  struct Interval {
    FlatCastSpan offset;
    int64_t lanes;
  };
  std::vector<Interval> coverage;
  int64_t iterations = 1;
  ForStmtPtr enclosing_loop;
  const auto full_mask = [&](const ExprPtr& mask, int64_t lanes) {
    const auto type = As<RegType>(mask->GetType());
    return type && type->GetLanes() == lanes && full_masks.count(AsVarLike(mask).get());
  };

  for (size_t i = 0; i < sequence->stmts_.size();) {
    if (const auto loop = As<ForStmt>(sequence->stmts_[i])) {
      const auto start = As<ConstInt>(loop->start_);
      const auto stop = As<ConstInt>(loop->stop_);
      const auto step = As<ConstInt>(loop->step_);
      if (enclosing_loop || !stores.empty() || i + 1 != sequence->stmts_.size() || !start || !stop || !step ||
          start->value_ < 0 || stop->value_ <= start->value_ || step->value_ <= 0 ||
          loop->kind_ != ForKind::Sequential || loop->iter_args_.size() > 1 ||
          loop->return_vars_.size() != loop->iter_args_.size() ||
          loop->body_->yield_values_.size() != loop->iter_args_.size())
        return {};
      if (!loop->iter_args_.empty()) {
        const auto iter = loop->iter_args_.front();
        const auto result = loop->return_vars_.front();
        if (iter->initValue_ != vf->params_[1] ||
            !IsDenseFlatCastTile(As<TileType>(iter->GetType()), dtype, elements) ||
            !IsDenseFlatCastTile(As<TileType>(result->GetType()), dtype, elements))
          return {};
        // The visitor counts the IterArg and result declarations.
        destination_uses.emplace(iter.get(), 1);
        destination_uses.emplace(result.get(), 1);
      }
      iterations = 1 + (stop->value_ - 1 - start->value_) / step->value_;
      if (iterations > elements) return {};
      scalars.emplace(loop->loop_var_.get(), FlatCastSpan{start->value_, step->value_});
      sequence = As<SeqStmts>(loop->body_->stmts_);
      if (!sequence) return {};
      i = 0;
      enclosing_loop = loop;
      continue;
    }
    const auto& statement = sequence->stmts_[i++];
    const auto assignment = As<AssignStmt>(statement);
    if (!assignment && !As<EvalStmt>(statement)) return {};
    const auto call = StmtCall(statement);
    if (assignment) {
      if (const auto scalar = FlatCastOffset(assignment->value_, scalars, iterations)) {
        scalars.emplace(assignment->var_.get(), *scalar);
      }
      if (IsMaskRegType(assignment->var_->GetType()) &&
          (IsOp(call, "reg.full_mask") ||
           (IsOp(call, "reg.active_mask") && call->args_.size() == 1 &&
            IsConstValue(call->args_[0], As<RegType>(assignment->var_->GetType())->GetLanes())))) {
        full_masks.insert(assignment->var_.get());
      }
    }
    if (!IsOp(call, "reg.store") || call->args_.empty()) continue;
    const auto dest = destination_uses.find(AsVarLike(call->args_[0]).get());
    if (dest == destination_uses.end()) continue;
    if (call->args_.size() < 3 || call->args_.size() > 4 || call->GetKwarg<int>("block_stride", 1) != 1) {
      return {};
    }
    const auto reg = As<RegType>(call->args_[2]->GetType());
    if (!reg || reg->GetRegKind() != RegKind::VecReg || reg->GetDType() != dtype) return {};
    const auto lanes = reg->GetLanes();
    if (lanes <= 0 || lanes % panel != 0 || (call->args_.size() == 4 && !full_mask(call->args_[3], lanes))) {
      return {};
    }
    const auto write = FlatCastOffset(call->args_[1], scalars, iterations);
    if (!write || write->first < 0 || write->first % panel != 0 || write->advance < 0 ||
        (iterations > 1 && write->advance % panel != 0))
      return {};
    const auto period = std::gcd(cols, iterations == 1 ? 0 : write->advance);
    // Every starting column is congruent to the initial column modulo this
    // period. A block-strided store can span panels within one row only.
    if (lanes > period - write->first % period) return {};
    coverage.push_back({*write, lanes});
    stores.push_back({statement, write->first, write->advance});
    ++dest->second;
    if (assignment) destination_uses.emplace(assignment->var_.get(), 0);
  }
  const auto returned = destination_uses.find(AsVarLike(ret->value_.front()).get());
  if (returned == destination_uses.end()) return {};
  if (enclosing_loop && ret->value_.front() != vf->params_[1] &&
      (enclosing_loop->return_vars_.empty() || ret->value_.front() != enclosing_loop->return_vars_.front())) {
    return {};
  }
  ++returned->second;
  if (enclosing_loop && !enclosing_loop->iter_args_.empty()) {
    const auto yielded = destination_uses.find(AsVarLike(enclosing_loop->body_->yield_values_.front()).get());
    if (yielded == destination_uses.end() || yielded->first == enclosing_loop->return_vars_.front().get()) {
      return {};
    }
    ++yielded->second;
    // IRVisitor follows an IterArg's initializer on each reference to it.
    destination_uses.at(vf->params_[1].get()) +=
        destination_uses.at(enclosing_loop->iter_args_.front().get());
  }
  // Any other reference can observe or escape the flat backing. The only
  // handles that can be retyped are the private formal and store aliases.
  References refs;
  refs.VisitStmt(vf->body_);
  for (const auto& [var, uses] : destination_uses) {
    if (refs.reads[var] != uses) return {};
  }
  if (elements % iterations != 0) return {};
  const int64_t stride = elements / iterations;
  std::sort(coverage.begin(), coverage.end(),
            [](const Interval& a, const Interval& b) { return a.offset.first < b.offset.first; });
  int64_t next = 0;
  for (const auto& [offset, lanes] : coverage) {
    if (offset.first != next || lanes > stride - next || (iterations > 1 && offset.advance != stride)) {
      return {};
    }
    next += lanes;
  }
  if (next != stride) return {};
  proven_loop = enclosing_loop;
  store_count = static_cast<double>(iterations) * stores.size();
  return stores;
}

// Prove the transfer using the same backend boundary as authored register
// stores. The source may also feed read-only consumers such as a row sum.
bool IsDenseProducerInput(const VarPtr& input, const References& refs, const PackedFifoSources& fresh,
                          const std::unordered_set<const Var*>& dominating_loads, DataType dtype,
                          int64_t rows, int64_t cols) {
  if (!input || (!fresh.Contains(input) && dominating_loads.count(input.get()) == 0)) return false;
  const auto reads = refs.readonly_uses.find(input.get());
  if (reads == refs.readonly_uses.end() || reads->second != refs.reads.at(input.get())) return false;
  const auto src = As<TileType>(input->GetType());
  if (src->dtype_ != dtype || src->shape_.size() != 2 || !IsConstValue(src->shape_[0], rows) ||
      !IsConstValue(src->shape_[1], cols))
    return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*src);
  // The VF reads only logical lanes of this full, private descriptor.
  return view.blayout == TileLayout::row_major && view.slayout == TileLayout::none_box &&
         view.compact == CompactMode::null && (!view.start_offset || IsConstValue(view.start_offset, 0)) &&
         tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, src->shape_) &&
         (view.stride.empty() ||
          (view.stride.size() == 2 && IsConstValue(view.stride[0], cols) && IsConstValue(view.stride[1], 1)));
}

const char* NativeRegisterOpcode(const CallPtr& producer) {
  if (IsOp(producer, "tile.cast")) return "reg.convert";
  if (IsOp(producer, "tile.col_expand_mul")) return "reg.mul";
  if (IsOp(producer, "tile.col_expand_add")) return "reg.add";
  return nullptr;
}

const char* NativeRegisterCastRounding(const CallPtr& cast) {
  if (GetEmittedSaturationMode(cast) != static_cast<int>(SaturationMode::kOff)) return nullptr;
  // Match PTO-ISA's tile TCVT dispatch for the supported FP32 narrowing.
  constexpr int kRint = 1;
  constexpr int kRound = 2;
  switch (cast->GetKwarg<int>("mode", -1)) {
    case kRint:
      return "R";
    case kRound:
      return "A";
    default:
      return nullptr;
  }
}

std::shared_ptr<const NzRegisterProducerPlan> TileProducerPlan(
    const backend::AscendLayoutSpec& target, const VarPtr& result, const CallPtr& producer,
    const References& refs, const PackedFifoSources& fresh,
    const std::unordered_set<const Var*>& dominating_loads) {
  if (!NativeRegisterOpcode(producer)) return nullptr;
  const auto boxed = PlainNzDestination(target, result, result);
  if (!boxed) return nullptr;
  const auto rows = As<ConstInt>(boxed->shape_[0])->value_;
  const auto cols = As<ConstInt>(boxed->shape_[1])->value_;
  if (IsOp(producer, "tile.cast")) {
    if (producer->args_.size() != 1 || !NativeRegisterCastRounding(producer) ||
        !IsDenseProducerInput(AsVarLike(producer->args_[0]), refs, fresh, dominating_loads, DataType::FP32,
                              rows, cols))
      return nullptr;
  } else {
    if (producer->args_.size() != 2 ||
        !IsDenseProducerInput(AsVarLike(producer->args_[0]), refs, fresh, dominating_loads, boxed->dtype_,
                              rows, cols) ||
        !IsDenseProducerInput(AsVarLike(producer->args_[1]), refs, fresh, dominating_loads, boxed->dtype_, 1,
                              cols))
      return nullptr;
  }
  auto padded_view = *boxed->tile_view_;
  padded_view.compact = CompactMode::row_plus_one;
  auto padded =
      std::make_shared<TileType>(boxed->shape_, boxed->dtype_, std::nullopt, padded_view, MemorySpace::Vec);
  // Authored VF store timings do not account for replacing a native tile instruction.
  return std::make_shared<NzRegisterProducerPlan>(
      NzRegisterProducerPlan{result, boxed, padded, 0, NativeTileRecipe{producer}});
}

// Match native tile definitions or an outlined VF with a private, full-write
// flat result reshaped for the FIFO. All proofs are local to the execution block.
class TileProducerHandoffs : public IRVisitor {
 public:
  TileProducerHandoffs(const ProgramPtr& program, const backend::AscendLayoutSpec& target,
                       const References& refs, NzRegisterProducerPlans& plans, bool gathers_only,
                       bool inserts_only = false)
      : program_(program),
        target_(target),
        refs_(refs),
        plans_(plans),
        gathers_only_(gathers_only),
        inserts_only_(inserts_only) {}

 private:
  struct NativeWrite {
    std::shared_ptr<const NzRegisterProducerPlan> plan;
    size_t effect_epoch;
    std::vector<CallPtr> readers;
    bool plain = true;
    bool padded = true;
  };

  void VisitStmt_(const ForStmtPtr& loop) override {
    const bool enclosing = allow_shared_;
    allow_shared_ &= loop->kind_ != ForKind::Pipeline || loop->GetAttr<int>(kPipelineStagesAttr, 1) <= 1;
    IRVisitor::VisitStmt_(loop);
    allow_shared_ = enclosing;
  }

  void VisitStmt_(const SeqStmtsPtr& seq) override {
    // Follow SSA definitions within this block. Independent instructions
    // between the VF, its shape view and the push preserve this proof.
    PackedFifoSources fresh;
    std::vector<const Var*> block_loads;
    std::unordered_map<const Var*, CallPtr> definitions;
    std::unordered_map<const Var*, NativeWrite> native_writes;
    size_t effect_epoch = 0;
    const auto definition = [&](const VarPtr& var) -> CallPtr {
      const auto it = definitions.find(var.get());
      return it == definitions.end() ? nullptr : it->second;
    };
    using ProducerWrite = std::pair<CallPtr, std::shared_ptr<const NzRegisterProducerPlan>>;
    std::unordered_map<const Var*, ProducerWrite> returned_writes;
    const auto find_returned_writer = [&](const VarPtr& reshaped, const CallPtr& view) -> ProducerWrite {
      const auto returned = AsVarLike(view->args_[0]);
      const auto call = definition(returned);
      if (!call || !As<GlobalVar>(call->op_) || call->args_.size() != 2 ||
          refs_.reads.at(returned.get()) != 1)
        return {};
      const auto allocation = AsVarLike(call->args_[1]);
      const auto create = definition(allocation);
      if ((!IsOp(create, "tile.create") && !IsOp(create, "tile.full")) ||
          refs_.reads.at(allocation.get()) != 1)
        return {};
      const auto vf = ResolveVFCall(call, program_);
      if (!vf || refs_.callees.at(vf->name_) != 1) return {};
      const auto boxed = PlainNzDestination(target_, reshaped, reshaped);
      if (!boxed) return {};
      const auto rows = As<ConstInt>(boxed->shape_[0])->value_;
      const auto cols = As<ConstInt>(boxed->shape_[1])->value_;
      if (!IsDenseFlatCastTile(As<TileType>(allocation->GetType()), boxed->dtype_, rows * cols) ||
          !IsDenseFlatCastTile(As<TileType>(returned->GetType()), boxed->dtype_, rows * cols)) {
        return {};
      }
      ForStmtPtr loop;
      double store_count = 0;
      auto stores = ProveFlatCastStores(vf, rows, cols, boxed->dtype_, loop, store_count);
      if (stores.empty()) return {};
      auto panel_view = *boxed->tile_view_;
      panel_view.compact = CompactMode::row_plus_one;
      const auto padded = std::make_shared<TileType>(boxed->shape_, boxed->dtype_, std::nullopt, panel_view,
                                                     MemorySpace::Vec);
      return {call, std::make_shared<NzRegisterProducerPlan>(NzRegisterProducerPlan{
                        allocation, boxed, padded, store_count,
                        FlatCastVfRecipe{vf, returned, reshaped, std::move(stores), std::move(loop)}})};
    };
    for (const auto& statement : seq->stmts_) {
      // Descend with only the earlier loads from this block. Branch-local
      // loads are removed when that branch exits and cannot dominate siblings.
      VisitStmt(statement);
      const auto assigned = As<AssignStmt>(statement);
      const auto handoff = StmtCall(statement);
      if (!assigned && !(inserts_only_ && IsOp(handoff, "tile.assemble"))) {
        // A store unrelated to the source can be interleaved with the
        // handoffs. Unknown effects, synchronization and new control flow
        // do not establish one straight-line shared producer region.
        if (!IsOp(handoff, "tile.store")) ++effect_epoch;
        continue;
      }
      if (!handoff) continue;
      if (assigned) fresh.Record(assigned);
      const auto& name = handoff->op_->name_;
      if (name.rfind("system.", 0) == 0 || name.rfind("tile.tpush_", 0) == 0 ||
          name.rfind("tile.tpop_", 0) == 0 || !OpRegistry::GetInstance().IsRegistered(name))
        ++effect_epoch;
      if (assigned) definitions.emplace(assigned->var_.get(), handoff);
      if (IsOp(handoff, "tile.load") && fresh.Contains(assigned->var_) &&
          !As<TileType>(assigned->var_->GetType())->memref_) {
        dominating_loads_.insert(assigned->var_.get());
        block_loads.push_back(assigned->var_.get());
      }
      if (assigned && NativeRegisterOpcode(handoff) &&
          std::all_of(handoff->args_.begin(), handoff->args_.end(), [&](const auto& arg) {
            const auto var = AsVarLike(arg);
            return definition(var) || dominating_loads_.count(var.get()) != 0;
          })) {
        if (auto plan = TileProducerPlan(target_, assigned->var_, handoff, refs_, fresh, dominating_loads_)) {
          native_writes.emplace(assigned->var_.get(), NativeWrite{std::move(plan), effect_epoch, {}});
        }
      }
      if (!inserts_only_ && IsOp(handoff, "tile.reshape") && !handoff->args_.empty()) {
        auto write = find_returned_writer(assigned->var_, handoff);
        if (write.first) returned_writes.emplace(assigned->var_.get(), std::move(write));
      }
      const bool gather = IsOp(handoff, "tile.aic_gather");
      const bool insert = IsOp(handoff, "tile.assemble");
      if (inserts_only_
              ? !insert || handoff->args_.size() != 3
              : (!gather && (gathers_only_ || !IsOp(handoff, "tile.move"))) || handoff->args_.empty())
        continue;
      const auto reshaped = AsVarLike(handoff->args_[insert ? 1 : 0]);
      const auto view = definition(reshaped);
      if (!reshaped) continue;
      const auto native = native_writes.find(reshaped.get());
      const size_t reads = refs_.reads.at(reshaped.get());
      if (native != native_writes.end()) {
        auto& write = native->second;
        if (reads == 1 && (CanConsumeProducer(target_, handoff, write.plan->nz_type) ||
                           CanConsumeProducer(target_, handoff, write.plan->padded_type))) {
          plans_.Bind(view, handoff, write.plan);
        } else if (reads > 1 && allow_shared_ && !gather && !gathers_only_ &&
                   write.effect_epoch == effect_epoch) {
          const auto dest = As<TileType>(handoff->GetType());
          if (dest && dest->GetMemorySpace() == MemorySpace::Mat &&
              (insert ||
               tile_view_semantics::ShapeExprListsEquivalent(dest->shape_, write.plan->nz_type->shape_))) {
            write.readers.push_back(handoff);
            write.plain &= CanConsumeProducer(target_, handoff, write.plan->nz_type);
            write.padded &= CanConsumeProducer(target_, handoff, write.plan->padded_type);
          }
        }
        continue;
      }
      const auto returned = returned_writes.find(reshaped.get());
      if (reads == 1 && !gather && returned != returned_writes.end() &&
          (CanConsumeProducer(target_, handoff, returned->second.second->nz_type) ||
           CanConsumeProducer(target_, handoff, returned->second.second->padded_type))) {
        plans_.Bind(returned->second.first, handoff, returned->second.second);
      }
    }
    for (const auto& [var, write] : native_writes) {
      if (write.readers.size() < 2 || write.readers.size() != refs_.reads.at(var) ||
          (!write.plain && !write.padded))
        continue;
      auto group = std::make_shared<NzRegisterProducerPlan>(*write.plan);
      if (!write.plain) group->nz_type = nullptr;
      if (!write.padded) group->padded_type = nullptr;
      group->shared_readers = write.readers.size();
      plans_.Bind(std::get<NativeTileRecipe>(group->recipe).tile_producer, write.readers, group);
    }
    for (const auto* load : block_loads) dominating_loads_.erase(load);
  }

  const ProgramPtr& program_;
  const backend::AscendLayoutSpec& target_;
  const References& refs_;
  NzRegisterProducerPlans& plans_;
  std::unordered_set<const Var*> dominating_loads_;
  bool gathers_only_;
  bool inserts_only_;
  bool allow_shared_ = true;
};

// A dense row/chunk loop writes every element once. Arithmetic producing each register
// is independent of the output layout; only its destination and addressing change.
class DenseRegisterStores : public IRVisitor {
 public:
  explicit DenseRegisterStores(ProducerDiscoveryCounts* counts) : counts_(counts) {}
  struct Result {
    int64_t rows;
    int64_t cols;
    DenseRegisterStore store;
    bool unsupported = false;
    bool canonical_store = true;
  };

  void Index(const VarPtr& dst, int64_t rows, int64_t cols) {
    Result result{rows, cols, {}};
    result.store.formal = dst;
    stores_.emplace(dst.get(), std::move(result));
  }

  bool HasHardwareLoopRecipe(const VarPtr& dst) const {
    return hardware_loops_ && stores_.at(dst.get()).canonical_store;
  }

  const DenseRegisterStore* Find(const VarPtr& dst) const {
    const auto& result = stores_.at(dst.get());
    return !unsupported_ && !result.unsupported && result.store.call ? &result.store : nullptr;
  }

 protected:
  void VisitStmt_(const RegScopeStmtPtr& scope) override {
    masks_.clear();
    IRVisitor::VisitStmt_(scope);
    masks_.clear();
  }
  void VisitStmt_(const ForStmtPtr& loop) override {
    hardware_loops_ &= loop->GetHardwareLoopPolicy() == HardwareLoopPolicy::Require;
    if (!IsConstValue(loop->start_, 0) || !IsConstValue(loop->step_, 1) || !As<ConstInt>(loop->stop_) ||
        stack_.size() >= 2 || !loop->iter_args_.empty()) {
      unsupported_ = true;
      return;
    }
    stack_.push_back(loop);
    IRVisitor::VisitStmt_(loop);
    stack_.pop_back();
  }
  void VisitStmt_(const IfStmtPtr&) override { unsupported_ = true; }
  void VisitStmt_(const WhileStmtPtr&) override { unsupported_ = true; }
  void VisitStmt_(const BreakStmtPtr&) override { unsupported_ = true; }
  void VisitStmt_(const ContinueStmtPtr&) override { unsupported_ = true; }
  void VisitStmt_(const ReturnStmtPtr&) override {
    if (!stack_.empty()) unsupported_ = true;
    returned_ = true;
  }
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (counts_) ++counts_->vf_assignments;
    const auto call = As<Call>(stmt->value_);
    if (stack_.empty() && IsOp(call, "reg.full_mask")) masks_[call->GetKwarg<int>("lanes", 0)] = stmt->var_;
    if (!IsOp(call, "reg.store")) return;
    if (counts_) ++counts_->store_visits;
    const auto found = stores_.find(AsVarLike(call->args_[0]).get());
    if (found == stores_.end()) return;
    auto& entry = found->second;
    auto& [formal, store, stored, row, chunk, mask, lanes] = entry.store;
    const auto rows = entry.rows;
    const auto cols = entry.cols;
    const auto reg = As<RegType>(call->args_[2]->GetType());
    if (returned_ || store || !reg || stack_.empty() || call->GetKwarg<int>("block_stride", 1) != 1) {
      entry.unsupported = true;
      return;
    }
    lanes = reg->GetLanes();
    const auto panel = backend::NativeVecToMatPanelColumns(reg->GetDType());
    if (!panel || lanes <= 0 || lanes % *panel || cols % lanes || !IsConstValue(stack_[0]->stop_, rows) ||
        (stack_.size() == 2 ? !IsConstValue(stack_[1]->stop_, cols / lanes) : cols != lanes) ||
        reg->GetDType() != As<TileType>(formal->GetType())->dtype_) {
      entry.unsupported = true;
      return;
    }
    row = stack_[0]->loop_var_;
    auto offset = call->args_[1];
    if (const auto neutral = As<Add>(offset); neutral && IsConstValue(neutral->right_, 0)) {
      // The full-write proof only depends on the address map. The direct
      // rewrite still requires a recognized row/chunk address expression.
      offset = neutral->left_;
      entry.canonical_store = false;
    }
    const auto add = As<Add>(offset);
    const auto row_term = As<Mul>(add ? add->left_ : offset);
    const auto chunk_term = add ? As<Mul>(add->right_) : nullptr;
    if (add && stack_.size() == 2) chunk = stack_[1]->loop_var_;
    // A one-register row can retain a one-trip loop with its zero offset folded away.
    const bool covers_chunks =
        add ? chunk && chunk_term && chunk_term->left_ == chunk && IsConstValue(chunk_term->right_, lanes)
            : cols == lanes;
    if (!row_term || row_term->left_ != row || !IsConstValue(row_term->right_, cols) || !covers_chunks) {
      entry.unsupported = true;
      return;
    }
    mask = masks_[lanes];
    if (call->args_.size() != 3 && (call->args_.size() != 4 || !mask || call->args_[3] != mask)) {
      entry.unsupported = true;
      return;
    }
    store = call;
    stored = stmt->var_;
  }

 private:
  ProducerDiscoveryCounts* counts_;
  bool unsupported_ = false;
  bool hardware_loops_ = true;
  bool returned_ = false;
  std::unordered_map<const Var*, Result> stores_;
  std::vector<ForStmtPtr> stack_;
  std::unordered_map<int, VarPtr> masks_;
};

struct SplitProducerCandidate {
  CallPtr caller;
  VarPtr alloc;
  VarPtr flat;
  FunctionPtr vf;
  double store_count = 0;
  DenseRegisterStore store;
  bool full_write = false;
};

struct PendingSplitCandidates {
  std::unordered_map<const Var*, SplitProducerCandidate> by_alloc;
  std::unordered_map<const Var*, const Var*> var_to_alloc;

  bool Empty() const { return by_alloc.empty(); }

  void Clear() {
    by_alloc.clear();
    var_to_alloc.clear();
  }

  const SplitProducerCandidate* FindByAlloc(const Var* alloc) const {
    const auto it = by_alloc.find(alloc);
    return it == by_alloc.end() ? nullptr : &it->second;
  }

  void Insert(SplitProducerCandidate cand) {
    const Var* alloc = cand.alloc.get();
    const Var* flat = cand.flat.get();
    Invalidate(alloc);
    Invalidate(flat);
    var_to_alloc.emplace(alloc, alloc);
    var_to_alloc.emplace(flat, alloc);
    by_alloc.emplace(alloc, std::move(cand));
  }

  void Invalidate(const Var* var) {
    const auto idx = var_to_alloc.find(var);
    if (idx == var_to_alloc.end()) return;
    const Var* alloc = idx->second;
    const auto it = by_alloc.find(alloc);
    if (it != by_alloc.end()) {
      const Var* flat = it->second.flat.get();
      var_to_alloc.erase(alloc);
      var_to_alloc.erase(flat);
      by_alloc.erase(it);
    } else {
      var_to_alloc.erase(idx);
    }
  }
};

class StmtIndependenceCheck : public IRVisitor {
 public:
  StmtIndependenceCheck(const ProgramPtr& program, PendingSplitCandidates& pending)
      : program_(program), pending_(pending) {}
  bool unsafe_effect = false;

 protected:
  void VisitVarLike_(const VarPtr& var) override {
    pending_.Invalidate(var.get());
    IRVisitor::VisitVarLike_(var);
  }
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    pending_.Invalidate(stmt->var_.get());
    VisitExpr(stmt->value_);
  }
  void VisitStmt_(const EvalStmtPtr& stmt) override { VisitExpr(stmt->expr_); }
  void VisitExpr_(const CallPtr& call) override {
    if (unsafe_effect) return;
    if (As<GlobalVar>(call->op_)) {
      const auto callee = ResolveVFCall(call, program_);
      if (!callee || callee->func_type_ != FunctionType::VF) {
        unsafe_effect = true;
        return;
      }
      IRVisitor::VisitExpr_(call);
      return;
    }
    const auto& registry = OpRegistry::GetInstance();
    if (!registry.IsRegistered(call->op_->name_)) {
      unsafe_effect = true;
      return;
    }
    const auto& entry = registry.GetEntry(call->op_->name_);
    const auto& category = entry.GetOpCategory();
    const bool local_category = category == "TileOp" || category == "TensorOp" || category == "RegOp" ||
                                category == "ArrayOp" || category == "BufferOp";
    if (!local_category || entry.GetCrossCoreRole().has_value() ||
        call->op_->name_.rfind("system.", 0) == 0) {
      unsafe_effect = true;
      return;
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  const ProgramPtr& program_;
  PendingSplitCandidates& pending_;
};

class SplitProducerHandoffs : public IRVisitor {
 public:
  SplitProducerHandoffs(const ProgramPtr& program, const backend::AscendLayoutSpec& spec,
                        const SplitFifoSlots& slots, const References& refs, NzRegisterProducerPlans& plans,
                        SplitFifoSlots* repack_sites, ProducerDiscoveryCounts* counts)
      : program_(program),
        spec_(spec),
        slots_(slots),
        refs_(refs),
        plans_(plans),
        repack_sites_(repack_sites),
        counts_(counts) {}

 private:
  void VisitStmt_(const SeqStmtsPtr& seq) override {
    std::unordered_map<const Var*, CallPtr> defs;
    PendingSplitCandidates pending;
    std::unordered_map<const Var*, size_t> endpoints;
    for (size_t position = 0; position < seq->stmts_.size(); ++position) {
      const auto call = StmtCall(seq->stmts_[position]);
      if (call && slots_.count(call.get()) && !call->args_.empty()) {
        if (auto source = AsVarLike(call->args_[0])) endpoints.emplace(source.get(), position);
      }
    }
    for (size_t position = 0; position < seq->stmts_.size(); ++position) {
      const auto& stmt = seq->stmts_[position];
      if (counts_) ++counts_->caller_statements;
      // Stop carrying definitions at control-flow or compound scope boundaries.
      if (!As<AssignStmt>(stmt) && !As<EvalStmt>(stmt)) {
        pending.Clear();
        continue;
      }
      const auto call = StmtCall(stmt);
      const auto slot = slots_.find(call.get());
      if (slot != slots_.end()) {
        const auto alloc = call && !call->args_.empty() ? AsVarLike(call->args_.front()) : nullptr;
        if (alloc) {
          if (const auto* cand = pending.FindByAlloc(alloc.get())) {
            RecordHandoff(call, *cand, slot->second);
          }
        }
        if (call) {
          for (const auto& arg : call->args_) {
            if (const auto var = AsVarLike(arg)) pending.Invalidate(var.get());
          }
        }
        continue;
      }
      if (!pending.Empty()) {
        StmtIndependenceCheck check(program_, pending);
        check.VisitStmt(stmt);
        if (check.unsafe_effect) pending.Clear();
      }
      if (auto assigned = As<AssignStmt>(stmt); assigned && call) {
        defs.emplace(assigned->var_.get(), call);
      }
      if (As<EvalStmt>(stmt) && call) {
        const auto vf = ResolveVFCall(call, program_);
        if (vf && vf->return_types_.empty() && refs_.callees.at(vf->name_) == 1) {
          IndexCandidates(call, vf, defs, endpoints, position, pending);
        }
      }
    }
    IRVisitor::VisitStmt_(seq);
  }
  void RecordHandoff(const CallPtr& call, const SplitProducerCandidate& candidate, const TileTypePtr& slot) {
    const auto src = As<TileType>(candidate.alloc->GetType());
    if (!backend::SupportsVecToMatEndpoint(spec_, backend::VecToMatTransfer::SplitFifo, *src, *slot)) return;
    auto view = tile_view_semantics::GetEffectiveTileView(*src);
    view.stride.clear();
    view.blayout = TileLayout::col_major;
    view.slayout = TileLayout::row_major;
    view.fractal = 512;
    auto accepted_tile = [&]() -> TileTypePtr {
      auto tile = std::make_shared<TileType>(src->shape_, src->dtype_, std::nullopt, view, MemorySpace::Vec);
      return backend::AcceptsSplitFifoSource(spec_, backend::VecToMatTransfer::SplitFifo, *tile, *slot)
                 ? tile
                 : nullptr;
    };
    auto plain = accepted_tile();
    view.compact = CompactMode::row_plus_one;
    auto padded = accepted_tile();
    if (!plain && !padded) return;
    if (repack_sites_) repack_sites_->emplace(call.get(), slot);
    if (!candidate.store.call) return;
    plans_.Bind(candidate.caller, call,
                std::make_shared<NzRegisterProducerPlan>(NzRegisterProducerPlan{
                    candidate.alloc, std::move(plain), std::move(padded), candidate.store_count,
                    DenseStoreVfRecipe{candidate.vf, candidate.flat, candidate.store}}));
  }

  void IndexCandidates(const CallPtr& caller, const FunctionPtr& vf,
                       const std::unordered_map<const Var*, CallPtr>& defs,
                       const std::unordered_map<const Var*, size_t>& endpoints, size_t position,
                       PendingSplitCandidates& pending) {
    if (caller->args_.size() != vf->params_.size()) return;
    DenseRegisterStores stores(counts_);
    std::vector<std::pair<VarPtr, SplitProducerCandidate>> candidates;
    for (size_t i = 0; i < caller->args_.size(); ++i) {
      if (counts_) ++counts_->formal_candidates;
      const auto flat = AsVarLike(caller->args_[i]);
      const auto reshape = defs.find(flat.get());
      if (reshape == defs.end() || !IsOp(reshape->second, "tile.reshape") || reshape->second->args_.empty())
        continue;
      const auto alloc = AsVarLike(reshape->second->args_[0]);
      const auto endpoint = endpoints.find(alloc.get());
      if (endpoint == endpoints.end() || endpoint->second <= position) continue;
      const auto def = defs.find(alloc.get());
      if (def == defs.end() || !IsOp(def->second, "tile.create") || refs_.reads.at(alloc.get()) != 2 ||
          refs_.reads.at(flat.get()) != 1)
        continue;
      const auto src = As<TileType>(alloc->GetType());
      if (!src || src->memref_ || src->GetMemorySpace() != MemorySpace::Vec || src->shape_.size() != 2 ||
          !As<ConstInt>(src->shape_[0]) || !As<ConstInt>(src->shape_[1]))
        continue;
      const auto rows = As<ConstInt>(src->shape_[0])->value_, cols = As<ConstInt>(src->shape_[1])->value_;
      if (rows <= 0 || cols <= 0 || cols > INT64_MAX / rows) continue;
      const auto& formal = vf->params_[i];
      const auto ft = As<TileType>(formal->GetType());
      if (!ft || ft->dtype_ != src->dtype_ || ft->shape_.size() != 1 ||
          !IsConstValue(ft->shape_[0], rows * cols) || !refs_.reads.count(formal.get()) ||
          refs_.reads.at(formal.get()) != 1)
        continue;
      const auto flat_type = As<TileType>(flat->GetType());
      const auto contiguous_flat = [&](const TileTypePtr& type) {
        if (!type || type->memref_ || type->dtype_ != src->dtype_ ||
            type->GetMemorySpace() != MemorySpace::Vec || type->shape_.size() != 1 ||
            !IsConstValue(type->shape_[0], rows * cols))
          return false;
        const auto v = tile_view_semantics::GetEffectiveTileView(*type);
        return v.blayout == TileLayout::row_major && v.slayout == TileLayout::none_box &&
               v.compact == CompactMode::null && v.pad == PadValue::null &&
               (!v.start_offset || IsConstValue(v.start_offset, 0)) &&
               (v.stride.empty() || (v.stride.size() == 1 && IsConstValue(v.stride[0], 1))) &&
               tile_view_semantics::ShapeExprListsEquivalent(v.valid_shape, type->shape_);
      };
      if (!contiguous_flat(ft) || !contiguous_flat(flat_type)) continue;
      auto view = tile_view_semantics::GetEffectiveTileView(*src);
      if (view.blayout != TileLayout::row_major || view.slayout != TileLayout::none_box ||
          view.compact != CompactMode::null || view.pad != PadValue::null ||
          (view.start_offset && !IsConstValue(view.start_offset, 0)) ||
          (!view.stride.empty() && (view.stride.size() != 2 || !IsConstValue(view.stride[0], cols) ||
                                    !IsConstValue(view.stride[1], 1))) ||
          !tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, src->shape_))
        continue;
      stores.Index(formal, rows, cols);
      candidates.emplace_back(formal, SplitProducerCandidate{caller, alloc, flat, vf, {}, {}});
    }
    if (candidates.empty()) return;
    stores.VisitStmt(vf->body_);
    SplitProducerCandidate* exclusive = nullptr;
    size_t direct_candidates = 0;
    for (auto& [formal, candidate] : candidates) {
      const auto* found = stores.Find(formal);
      if (!found) continue;
      candidate.full_write = true;
      const auto source = As<TileType>(candidate.alloc->GetType());
      const auto rows = As<ConstInt>(source->shape_[0])->value_;
      if (!stores.HasHardwareLoopRecipe(formal) || rows >= INT16_MAX ||
          !backend::SupportsVecToMatRegisterProducer(spec_, source->dtype_) ||
          refs_.reads.count(found->result.get())) {
        continue;
      }
      ++direct_candidates;
      exclusive = &candidate;
      candidate.store = *found;
      const auto cols = As<ConstInt>(source->shape_[1])->value_;
      candidate.store_count = static_cast<double>(rows * (cols / found->lanes));
    }
    for (auto& [formal, candidate] : candidates) {
      if (!candidate.full_write) continue;
      // Full dense writes can feed an ordinary repack even when this VF has no
      // sole writer eligible for a direct register rewrite.
      if (&candidate != exclusive || direct_candidates != 1) {
        candidate.store = {};
        candidate.store_count = 0;
      }
      pending.Insert(std::move(candidate));
    }
  }
  const ProgramPtr& program_;
  const backend::AscendLayoutSpec& spec_;
  const SplitFifoSlots& slots_;
  const References& refs_;
  NzRegisterProducerPlans& plans_;
  SplitFifoSlots* repack_sites_;
  ProducerDiscoveryCounts* counts_;
};
class Register2DProducerHandoffs : public IRVisitor {
 public:
  Register2DProducerHandoffs(const ProgramPtr& program, const backend::AscendLayoutSpec& target,
                             const References& refs, NzRegisterProducerPlans& result, bool explicit_insert,
                             ProducerDiscoveryCounts* counts)
      : program_(program),
        target_(target),
        refs_(refs),
        result_(result),
        explicit_insert_(explicit_insert),
        counts_(counts) {}

 private:
  void VisitStmt_(const SeqStmtsPtr& seq) override {
    // Allocation, write and handoff must share a block and execution domain.
    // Index only the block's possible destinations before examining VF stores.
    struct Handoff {
      CallPtr call;
      size_t position;
      size_t block;
    };
    std::unordered_map<const Var*, Handoff> handoffs;
    size_t block = 0;
    const size_t source_arg = explicit_insert_ ? 1 : 0;
    for (size_t position = 0; position < seq->stmts_.size(); ++position) {
      const auto& stmt = seq->stmts_[position];
      if (!As<AssignStmt>(stmt) && !As<EvalStmt>(stmt)) ++block;
      const auto call = StmtCall(stmt);
      if (IsOp(call, explicit_insert_ ? "tile.assemble" : "tile.move") && source_arg < call->args_.size()) {
        if (const auto source = AsVarLike(call->args_[source_arg]))
          handoffs.emplace(source.get(), Handoff{call, position, block});
      }
    }
    std::unordered_set<const Var*> creates;
    block = 0;
    for (size_t position = 0; position < seq->stmts_.size(); ++position) {
      const auto& stmt = seq->stmts_[position];
      if (!As<AssignStmt>(stmt) && !As<EvalStmt>(stmt)) {
        ++block;
        creates.clear();
      }
      if (counts_) ++counts_->caller_statements;
      const auto call = StmtCall(stmt);
      if (const auto assign = As<AssignStmt>(stmt); assign && IsOp(call, "tile.create")) {
        creates.emplace(assign->var_.get());
        continue;
      }
      const auto vf = ResolveVFCall(call, program_);
      if (!vf || !As<EvalStmt>(stmt) || !vf->return_types_.empty() || refs_.callees.at(vf->name_) != 1) {
        if (!call && !As<AssignStmt>(stmt)) VisitStmt(stmt);
        continue;
      }
      StorePlans stores(counts_);
      for (size_t slot = 0; slot < call->args_.size() && slot < vf->params_.size(); ++slot) {
        if (counts_) ++counts_->formal_candidates;
        const auto source = AsVarLike(call->args_[slot]);
        const auto site = handoffs.find(source.get());
        if (!source || site == handoffs.end() || site->second.position <= position ||
            site->second.block != block || !creates.count(source.get()) || refs_.reads.at(source.get()) != 2)
          continue;
        const auto boxed = PlainNzDestination(target_, source, vf->params_[slot]);
        if (!CanConsumeProducer(target_, site->second.call, boxed)) continue;
        stores.Add(vf->params_[slot], source, boxed);
      }
      if (stores.writes.empty()) continue;
      stores.VisitStmt(vf->body_);
      Register2DWrite* selected = nullptr;
      for (auto& write : stores.writes) {
        if (!stores.IsExclusive(write, refs_)) continue;
        if (selected) {
          selected = nullptr;
          break;  // This helper rewrite has more than one independently eligible output.
        }
        selected = &write;
      }
      if (!selected) continue;
      result_.Bind(call, handoffs.at(selected->backing.get()).call,
                   std::make_shared<NzRegisterProducerPlan>(NzRegisterProducerPlan{
                       selected->backing, selected->boxed, nullptr, selected->store_count,
                       Register2DVfRecipe{selected->rewrite->VisitFunction(vf)}}));
    }
  }

  const ProgramPtr& program_;
  const backend::AscendLayoutSpec& target_;
  const References& refs_;
  NzRegisterProducerPlans& result_;
  bool explicit_insert_;
  ProducerDiscoveryCounts* counts_;
};
}  // namespace

namespace {
constexpr int kRegisterBytes = 256;

struct NativeNzTileGeometry {
  int64_t rows;
  int64_t cols;
  int64_t panel_cols;
  int lanes;
  int tail;
  int pitch;
  DataType input_dtype;
};

NativeNzTileGeometry GetNativeNzTileGeometry(const CallPtr& producer, const TileType& dest) {
  const auto rows = As<ConstInt>(dest.shape_[0])->value_;
  const auto cols = As<ConstInt>(dest.shape_[1])->value_;
  const auto input_dtype = As<TileType>(producer->args_.front()->GetType())->dtype_;
  const auto panel = backend::NativeVecToMatPanelColumns(dest.dtype_);
  INTERNAL_CHECK(panel) << "Native NZ producer must have a supported output type";
  // A5 vector registers carry 256 bytes. The input width also determines
  // the index type of the masked gather for the final partial chunk.
  const int lanes = kRegisterBytes / input_dtype.GetByte();
  const int pitch = static_cast<int>(rows) + (dest.tile_view_->compact == CompactMode::row_plus_one);
  return {rows, cols, *panel, lanes, static_cast<int>(cols % lanes), pitch, input_dtype};
}
}  // namespace

double EstimateNzTileProducerCost(const LayoutCostModel& model, const CallPtr& producer,
                                  const TileType& dest) {
  const auto geometry = GetNativeNzTileGeometry(producer, dest);
  const auto& rates = model.VecToMatAnalyticalCosts();
  const auto full = geometry.cols / geometry.lanes;
  const auto chunks = full + (geometry.tail != 0);
  const double addressing = model.EstimateVecToMatPanelStrideCost(geometry.cols / geometry.panel_cols, chunks,
                                                                  geometry.pitch != geometry.rows);
  // Each chunk executes its load, arithmetic or conversion, and one
  // store. A partial chunk uses a masked gather in place of a full load.
  const bool cast = IsOp(producer, "tile.cast");
  const double chunks_cycles =
      cast ? rates.register_cast_chunk_cycles + (chunks - 1) * rates.register_cast_extra_chunk_cycles
           : chunks * rates.register_chunk_cycles;
  const double gather_cycles = !geometry.tail ? 0
                               : cast         ? rates.register_cast_tail_cycles
                                              : rates.register_tail_cycles;
  // PTOAS tests the masked gather against a full register span. With the
  // output following the inputs, the remaining bytes in the final input
  // row plus the broadcast row determine whether the span can touch output.
  // A later allocation can move the output farther away, so this is a price
  // estimate for SMEM_BAR.VST_VLD, not a restriction on the writer.
  const auto tail_to_output_bytes =
      (geometry.tail + (cast ? 0 : geometry.cols)) * geometry.input_dtype.GetByte();
  const double dependency_cycles =
      geometry.tail && tail_to_output_bytes < kRegisterBytes ? rates.gather_store_barrier_cycles : 0;
  const double row_cycles = chunks_cycles + gather_cycles + addressing + dependency_cycles;
  return rates.register_setup_cycles + geometry.rows * row_cycles;
}

double EstimateOutlinedVecToMatStores(const LayoutCostModel& model, const NzRegisterProducerPlan& plan,
                                      const ValueNode& value, const LayoutSpec& layout) {
  const auto rows = value.shape[0];
  const auto row_bytes = value.shape[1] * DTypeByteWidth(value.dtype);
  // Some proven writers have symbolic masks or store schedules. Their
  // minimum dense coverage is one store per occupied register chunk.
  const auto chunks = (row_bytes + 255) / 256;
  const double stores = plan.store_count > 0 ? plan.store_count : rows * chunks;
  const double addressing = !layout.IsVecToMatNz() || layout.compact == CompactMode::row_plus_one
                                ? 0
                                : std::max(0.0, rows * (row_bytes / 32) - stores);
  return stores + addressing * model.VecToMatAnalyticalCosts().unstaggered_panel_cycles;
}

FunctionPtr BuildNzTileProducer(const std::string& name, const CallPtr& producer,
                                const std::vector<VarPtr>& inputs, const TileTypePtr& dest,
                                const Span& span) {
  const auto geometry = GetNativeNzTileGeometry(producer, *dest);
  const auto& [rows, cols, panel_cols, lanes, tail, pitch, input_dtype] = geometry;
  const auto& src = inputs.front();
  const auto* register_op = NativeRegisterOpcode(producer);
  INTERNAL_CHECK(register_op) << "Native tile has no NZ register implementation";
  const bool cast = IsOp(producer, "tile.cast");
  const auto* rounding = cast ? NativeRegisterCastRounding(producer) : nullptr;
  INTERNAL_CHECK_SPAN(!cast || rounding, span)
      << "Native NZ cast requires a supported rounding and saturation";
  const bool add = IsOp(producer, "tile.col_expand_add");
  auto dst = std::make_shared<Var>("dest", dest, span);
  auto row = std::make_shared<Var>("row", std::make_shared<ScalarType>(DataType::INDEX), span);
  const auto& ops = OpRegistry::GetInstance();
  std::vector<StmtPtr> body;
  auto bind = [&](const std::string& hint, const CallPtr& op) {
    auto v = std::make_shared<Var>(hint, op->GetType(), span);
    body.push_back(std::make_shared<AssignStmt>(v, op, span));
    return v;
  };
  auto k = [&](int64_t n) { return MakeIndexConst(n, span); };
  VarPtr mask;
  if (cols >= lanes) mask = bind("mask", ops.Create("reg.full_mask", {}, {{"lanes", lanes}}, span));
  VarPtr tail_mask, indices;
  if (tail) {
    tail_mask = bind("tail_mask", ops.Create("reg.full_mask", {}, {{"lanes", tail}}, span));
    const auto index_dtype = input_dtype.GetBit() == 16 ? DataType::UINT16 : DataType::UINT32;
    const auto zero = std::make_shared<ConstInt>(0, index_dtype, span);
    indices =
        bind("indices", ops.Create("reg.index_gen", {zero}, {{"lanes", tail}, {"dtype", index_dtype}}, span));
  }
  std::vector<StmtPtr> scope_body;
  scope_body.swap(body);
  auto load = [&](const VarPtr& tile, const ExprPtr& offset, bool partial) {
    return bind("loaded", partial
                              ? ops.Create("reg.gather", {tile, indices, tail_mask, offset}, span)
                              : ops.Create("reg.load", {tile, offset}, {{"lanes", geometry.lanes}}, span));
  };
  // A full native load touches all lanes. Gather only the valid final lanes.
  // Cache each broadcast vector outside the row loop so all rows share its load.
  std::vector<VarPtr> scales;
  if (!cast) {
    for (int64_t col = 0; col < cols; col += lanes)
      scales.push_back(load(inputs[1], k(col), cols - col < lanes));
    scope_body.insert(scope_body.end(), body.begin(), body.end());
    body.clear();
  }
  for (int64_t col = 0; col < cols; col += lanes) {
    auto in = MakeAdd(MakeMul(row, k(cols), span), k(col), span);
    auto out = MakeAdd(MakeMul(row, k(panel_cols), span), k(col * pitch), span);
    const bool partial = cols - col < lanes;
    const auto& active = partial ? tail_mask : mask;
    auto v = load(src, in, partial);
    VarPtr w;
    if (cast) {
      w = bind("converted",
               ops.Create(register_op, {v},
                          {{"dtype", dest->dtype_}, {"rounding", std::string(rounding)}, {"saturate", false}},
                          span));
    } else {
      std::vector<ExprPtr> args{v, scales[col / lanes]};
      // TCOLEXPANDADD uses zeroing VADD for both FP16 and BF16. The tail gather and NZ store use
      // the same active lanes, with one complete 32-byte block per panel.
      if (add) {
        args.push_back(active);
        w = bind("sum", ops.Create(register_op, args, {{"pmode", std::string("zero")}}, span));
      } else {
        w = bind("product", ops.Create(register_op, args, span));
      }
    }
    bind("stored", ops.Create("reg.store", {dst, out, w, active}, {{"block_stride", pitch}}, span));
  }
  const auto loop_body =
      std::make_shared<ControlFlowBody>(std::make_shared<SeqStmts>(body, span), std::vector<ExprPtr>{}, span);
  auto loop = std::make_shared<ForStmt>(row, k(0), k(rows), k(1), std::vector<IterArgPtr>{}, loop_body,
                                        std::vector<VarPtr>{}, span, ForKind::Sequential,
                                        std::vector<std::pair<std::string, std::any>>{},
                                        std::vector<std::string>{}, HardwareLoopPolicy::Require);
  scope_body.push_back(loop);
  auto scope =
      std::make_shared<RegScopeStmt>("", std::make_shared<SeqStmts>(std::move(scope_body), span), span);
  auto ret = std::make_shared<ReturnStmt>(std::vector<ExprPtr>{dst}, span);
  auto params = inputs;
  std::vector<ParamDirection> directions(inputs.size(), ParamDirection::In);
  params.push_back(dst);
  directions.push_back(ParamDirection::InOut);
  return std::make_shared<Function>(name, params, directions, std::vector<TypePtr>{dest},
                                    std::make_shared<SeqStmts>(std::vector<StmtPtr>{scope, ret}, span), span,
                                    FunctionType::VF);
}

namespace {
template <class... Ts>
struct Overloaded : Ts... {
  using Ts::operator()...;
};
template <class... Ts>
Overloaded(Ts...) -> Overloaded<Ts...>;
}  // namespace

ProducerCapabilities QueryProducerCapabilities(const std::shared_ptr<const NzRegisterProducerPlan>& plan) {
  INTERNAL_CHECK(plan) << "QueryProducerCapabilities requires a valid plan";
  ProducerCapabilities caps;
  caps.plan = plan;
  caps.requires_whole_tile_read_coverage = std::holds_alternative<NativeTileRecipe>(plan->recipe) ||
                                           std::holds_alternative<FlatCastVfRecipe>(plan->recipe);
  auto add = [&](const LayoutSpec& layout, const TileTypePtr& type) {
    if (type) caps.implementations.push_back({layout, type});
  };
  add(LayoutSpec::FractalNZ(), plan->nz_type);
  add(LayoutSpec::FractalNZRowPlusOne(), plan->padded_type);
  return caps;
}

bool ProducerCapabilities::HasModeledProducer(const ValueNode& source) const {
  return source.producer_op_id && std::holds_alternative<NativeTileRecipe>(plan->recipe);
}

void NzRegisterProducerPlans::Bind(const CallPtr& writer, const CallPtr& handoff,
                                   std::shared_ptr<const NzRegisterProducerPlan> plan) {
  Bind(writer, std::vector<CallPtr>{handoff}, std::move(plan));
}

void NzRegisterProducerPlans::Bind(const CallPtr& writer, const std::vector<CallPtr>& handoffs,
                                   std::shared_ptr<const NzRegisterProducerPlan> plan) {
  const Production key{writer.get(), plan->allocation.get()};
  INTERNAL_CHECK(producers_.count(key) == 0) << "Conflicting alternative producers for one backing write";
  auto caps = QueryProducerCapabilities(plan);
  caps.defining_write = writer;
  producers_.emplace(key, std::move(caps));
  for (const auto& handoff : handoffs) {
    INTERNAL_CHECK(reaching_write_.emplace(handoff.get(), key).second)
        << "Conflicting reaching writes for one Vec-to-Mat handoff";
  }
}

std::optional<ProducerCapabilities> NzRegisterProducerPlans::CapabilitiesFor(const CallPtr& handoff) const {
  const auto it = reaching_write_.find(handoff.get());
  if (it == reaching_write_.end()) return std::nullopt;
  return producers_.at(it->second);
}

FunctionPtr MaterializeNzRegisterProducer(const NzRegisterProducerPlan& plan, bool padded) {
  return std::visit(
      Overloaded{
          [](const NativeTileRecipe&) -> FunctionPtr {
            INTERNAL_CHECK(false) << "NativeTileRecipe is materialized inline via RewriteDirectTileProducer";
            return nullptr;
          },
          [&](const Register2DVfRecipe& recipe) -> FunctionPtr {
            INTERNAL_CHECK(!padded) << "Register2DVfRecipe only supports unpadded NZ";
            return recipe.nz_producer;
          },
          [&](const FlatCastVfRecipe& recipe) -> FunctionPtr {
            const auto& type = padded ? plan.padded_type : plan.nz_type;
            INTERNAL_CHECK(type) << "FlatCastVfRecipe lacks target type";
            const auto pitch = As<ConstInt>(type->shape_[0])->value_ + static_cast<int>(padded);
            const auto cols = As<ConstInt>(type->shape_[1])->value_;
            const int64_t panel = 32 / type->dtype_.GetByte();
            const auto& vf = recipe.vf;
            Retype rewrite(type, pitch);
            rewrite.Bind(vf->params_[1]);
            rewrite.FoldTileCarry(recipe.loop, vf->params_[1]);
            for (const auto& store : recipe.stores) {
              const auto call = StmtCall(store.statement);
              const auto& offset = call->args_[1];
              const auto& span = call->span_;
              const auto k = [&](int64_t n) { return MakeIndexConst(n, span); };
              ExprPtr physical;
              if (store.advance == 0 || !recipe.loop) {
                physical = k(store.first_offset % cols * pitch + store.first_offset / cols * panel);
              } else if (store.advance % cols == 0) {
                const auto step = As<ConstInt>(recipe.loop->step_)->value_;
                const int64_t row_advance = store.advance / cols;
                const auto relative = MakeSub(recipe.loop->loop_var_, recipe.loop->start_, span);
                const auto rows = row_advance % step == 0
                                      ? MakeMul(relative, k(row_advance / step), span)
                                      : MakeMul(MakeFloorDiv(relative, k(step), span), k(row_advance), span);
                const auto initial = k(store.first_offset % cols * pitch + store.first_offset / cols * panel);
                physical = MakeAdd(initial, MakeMul(rows, k(panel), span), span);
              } else {
                physical = MakeAdd(MakeMul(MakeFloorMod(offset, k(cols), span), k(pitch), span),
                                   MakeMul(MakeFloorDiv(offset, k(cols), span), k(panel), span), span);
              }
              if (const auto assignment = As<AssignStmt>(store.statement)) rewrite.Bind(assignment->var_);
              rewrite.calls.emplace(call.get(), physical);
            }
            auto helper = MutableCopy(rewrite.VisitFunction(vf));
            helper->return_types_ = {type};
            return helper;
          },
          [&](const DenseStoreVfRecipe& recipe) -> FunctionPtr {
            const auto& shape = recipe.store;
            const auto& type = padded ? plan.padded_type : plan.nz_type;
            INTERNAL_CHECK(type) << "DenseStoreVfRecipe lacks target type";
            const int64_t pitch = As<ConstInt>(type->shape_[0])->value_ + static_cast<int>(padded);
            const auto span = shape.call->span_;
            Retype rewrite(type, pitch);
            rewrite.Bind(shape.formal);
            rewrite.Bind(shape.result);
            rewrite.implicit_mask = shape.mask;
            rewrite.full_mask_lanes = shape.lanes;
            const auto panel = backend::NativeVecToMatPanelColumns(type->dtype_);
            INTERNAL_CHECK(panel) << "Dense NZ store must have a supported output type";
            ExprPtr offset = MakeMul(shape.row, MakeIndexConst(*panel, span), span);
            if (shape.chunk)
              offset = MakeAdd(offset, MakeMul(shape.chunk, MakeIndexConst(shape.lanes * pitch, span), span),
                               span);
            rewrite.calls.emplace(shape.call.get(), offset);
            return rewrite.VisitFunction(recipe.vf);
          },
      },
      plan.recipe);
}

NzRegisterProducerPlans FindNzRegisterProducers(const ProgramPtr& program,
                                                const backend::AscendLayoutSpec& target,
                                                const SplitFifoSlots& slots, SplitFifoSlots* repack_sites,
                                                ProducerDiscoveryCounts* counts) {
  if (counts) *counts = {};
  NzRegisterProducerPlans result;
  if (!target.vec_to_mat.Available()) return result;
  References refs;
  for (const auto& [_, func] : program->functions_) refs.VisitStmt(func->body_);
  for (const auto& [_, func] : program->functions_) {
    const bool explicit_insert = func->func_type_ == FunctionType::AIV;
    if (!explicit_insert && func->func_type_ != FunctionType::InCore) continue;
    References local;
    local.VisitStmt(func->body_);
    if (explicit_insert && !local.manual_flags && !slots.empty() &&
        target.vec_to_mat.split_fifo.Available()) {
      SplitProducerHandoffs(program, target, slots, refs, result, repack_sites, counts)
          .VisitStmt(func->body_);
    }
    if (local.manual_sync || !target.vec_to_mat.register_producer ||
        (explicit_insert && !target.vec_to_mat.aiv_insert.Available())) {
      continue;
    }
    auto seq = As<SeqStmts>(func->body_);
    if (!seq) continue;
    if (!explicit_insert) {
      const bool split = func->GetSplitMode().value_or(SplitMode::None) != SplitMode::None;
      TileProducerHandoffs(program, target, refs, result, /*gathers_only=*/split).VisitStmt(seq);
      if (split) continue;
    } else {
      TileProducerHandoffs(program, target, refs, result, /*gathers_only=*/false, /*inserts_only=*/true)
          .VisitStmt(seq);
    }
    if (local.callees.empty()) continue;
    Register2DProducerHandoffs(program, target, refs, result, explicit_insert, counts).VisitStmt(seq);
  }
  return result;
}
}  // namespace pypto::ir::auto_layout
