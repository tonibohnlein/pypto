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
    manual_sync |= IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") ||
                   IsOp(call, "system.aiv_initialize_pipe") || IsOp(call, "system.aic_initialize_pipe");
    IRVisitor::VisitExpr_(call);
  }
};

// A 16-bit NZ address in elements is panel * rows * 16 + row * 16 + lane.
// A single block-stride store can implement a dense ND register write only
// when it starts at a panel boundary and ends within the same logical row.
ExprPtr NzOffset(ExprPtr nd, int64_t rows, int64_t cols, int64_t lanes,
                 const std::unordered_map<const Var*, int64_t>& row_limits) {
  const auto span = nd->span_;
  int64_t column = 0;
  ExprPtr row;
  if (auto offset = As<ConstInt>(nd)) {
    if (offset->value_ < 0 || offset->value_ >= rows * cols) return nullptr;
    column = offset->value_ % cols;
    row = MakeIndexConst(offset->value_ / cols * 16, span);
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
    row = std::make_shared<Mul>(mul->left_, MakeIndexConst(16, span), DataType::INDEX, span);
  }
  if (column < 0 || column % 16 || lanes <= 0 || lanes > cols || column > cols - lanes) return nullptr;
  if (column == 0) return row;
  return std::make_shared<Add>(row, MakeIndexConst(column * rows, span), DataType::INDEX, span);
}

class Retype : public IRMutator {
 public:
  Retype(const TileTypePtr& type, int64_t pitch) : type_(type), pitch_(pitch) {}
  void Bind(const VarPtr& var) {
    var_remap_[var.get()] = std::make_shared<Var>(var->name_hint_, type_, var->span_);
  }
  VarPtr implicit_mask;
  int64_t full_mask_lanes = 0;
  // Physical NZ offsets of stores, including stores through earlier results.
  std::unordered_map<const Call*, ExprPtr> calls;

 protected:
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
};

class StorePlan : public IRVisitor {
 public:
  StorePlan(VarPtr destination, int64_t rows, int64_t cols, Retype& rewrite)
      : rows_(rows), cols_(cols), rewrite_(rewrite) {
    aliases.emplace(destination.get(), 0);
    rewrite_.Bind(destination);
  }
  std::unordered_map<const Var*, size_t> aliases;
  std::map<int64_t, double> stores;
  bool all_lanes_active = true;
  bool has_early_exit = false;

 private:
  void VisitStmt_(const ForStmtPtr& stmt) override {
    // A conditional or dynamic store count needs a different cost model.
    const auto stop = As<ConstInt>(stmt->stop_);
    if (stmt->GetHardwareLoopPolicy() != HardwareLoopPolicy::Require || !stop || stop->value_ <= 0 ||
        stop->value_ > rows_ || !IsConstValue(stmt->start_, 0) || !IsConstValue(stmt->step_, 1)) {
      return;
    }
    const auto prior = invocations_;
    invocations_ *= static_cast<double>(stop->value_);
    row_limits_.emplace(stmt->loop_var_.get(), stop->value_);
    VisitControlFlowBody(stmt->body_);
    row_limits_.erase(stmt->loop_var_.get());
    invocations_ = prior;
  }

  void VisitStmt_(const IfStmtPtr&) override { has_early_exit = true; }
  void VisitStmt_(const WhileStmtPtr&) override { has_early_exit = true; }
  void VisitStmt_(const BreakStmtPtr&) override { has_early_exit = true; }
  void VisitStmt_(const ContinueStmtPtr&) override { has_early_exit = true; }

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    auto store = As<Call>(stmt->value_);
    if (IsOp(store, "reg.full_mask")) full_masks_.insert(stmt->var_.get());
    if (!IsOp(store, "reg.store")) return;
    const auto dest = AsVarLike(store->args_[0]);
    auto it = aliases.find(dest.get());
    if (it == aliases.end() || store->GetKwarg<int>("block_stride", 1) != 1) return;
    const auto vec = As<RegType>(store->args_[2]->GetType());
    const auto tile = As<TileType>(dest->GetType());
    if (!vec || !tile || vec->GetDType() != tile->dtype_) return;
    auto offset = NzOffset(store->args_[1], rows_, cols_, vec->GetLanes(), row_limits_);
    if (!offset) return;
    if (store->args_.size() == 4) {
      all_lanes_active &= full_masks_.count(AsVarLike(store->args_[3]).get()) != 0;
    }
    stores[vec->GetLanes()] += invocations_;
    ++it->second;
    aliases.emplace(stmt->var_.get(), 0);
    rewrite_.Bind(stmt->var_);
    rewrite_.calls.emplace(store.get(), std::move(offset));
  }
  int64_t rows_, cols_;
  Retype& rewrite_;
  double invocations_ = 1.0;
  std::unordered_map<const Var*, int64_t> row_limits_;
  std::unordered_set<const Var*> full_masks_;
};

CallPtr StmtCall(const StmtPtr& stmt) {
  if (auto assign = As<AssignStmt>(stmt)) return As<Call>(assign->value_);
  if (auto eval = As<EvalStmt>(stmt)) return As<Call>(eval->expr_);
  return nullptr;
}

// The same backend contract must accept the logical producer and caller views,
// and must accept their replacement as a direct, full-tile NZ transfer.
TileTypePtr PlainNzDestination(const VarPtr& source, const VarPtr& param, const CallPtr& handoff,
                               bool explicit_insert, const backend::AscendLayoutSpec& target) {
  auto src = As<TileType>(source->GetType());
  const auto dst = As<TileType>(handoff->GetType());
  // The offset rewrite addresses 16 elements per 32-byte NZ panel.
  // ResolveVecToMatBoundary checks the supported dtype for this target.
  if (!src || !dst || src->dtype_.GetBit() != 16 || src->memref_ || src->shape_.size() != 2) return nullptr;
  const auto formal = As<TileType>(param->GetType());
  if (!formal || formal->dtype_ != src->dtype_ ||
      !tile_view_semantics::ShapeExprListsEquivalent(formal->shape_, src->shape_))
    return nullptr;
  auto offsets = explicit_insert ? As<MakeTuple>(handoff->args_[2]) : nullptr;
  if (explicit_insert && !offsets) return nullptr;
  const bool split = IsOp(handoff, "tile.aic_gather");
  if (split) {
    if (handoff->GetKwarg<int>("split", -1) != kSplitUpDown || handoff->GetKwarg<int>("lane_stride", 0) != 0)
      return nullptr;
    const auto zero = MakeIndexConst(0, handoff->span_);
    offsets = std::make_shared<MakeTuple>(std::vector<ExprPtr>{zero, zero}, handoff->span_);
  }
  const auto boundary = backend::ResolveVecToMatBoundary(target, src, dst, offsets);
  if (!boundary || formal->memref_) return nullptr;
  // At one panel the flat source can already transfer directly. Both flat
  // routes can also be implemented by a producer writing the boxed tile.
  const auto accepts_flat = [&](const TileType& type) {
    const auto route = boundary->Classify(type);
    return route == backend::VecToMatHandoff::DirectND || route == backend::VecToMatHandoff::RepackNZ;
  };
  if (!accepts_flat(*src) || !accepts_flat(*formal)) {
    return nullptr;
  }
  auto view = tile_view_semantics::GetEffectiveTileView(*src);
  if (!tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, src->shape_)) return nullptr;
  view.stride.clear();
  view.blayout = TileLayout::col_major;
  view.slayout = TileLayout::row_major;
  view.fractal = 512;
  const auto boxed =
      std::make_shared<TileType>(src->shape_, src->dtype_, std::nullopt, view, MemorySpace::Vec);
  const auto rows = As<ConstInt>(src->shape_[0])->value_;
  if (rows > INT16_MAX || boundary->Classify(*boxed) != backend::VecToMatHandoff::DirectNZ ||
      (split && !backend::AcceptsSplitFifoSource(target, *boxed, *dst)))
    return nullptr;
  return boxed;
}

}  // namespace

int64_t CountMeasuredRegisterCastStores(const FunctionPtr& vf) {
  if (vf->params_.size() != 2 || vf->return_types_.size() != 1) return 0;
  const auto input = As<TileType>(vf->params_[0]->GetType());
  const auto output = As<TileType>(vf->params_[1]->GetType());
  if (!input || !output || input->dtype_ != DataType::FP32 || output->dtype_ != DataType::BF16 ||
      input->shape_.size() != 1 || output->shape_.size() != 1)
    return 0;
  const auto body = As<SeqStmts>(vf->body_);
  if (!body || body->stmts_.size() != 2) return 0;
  const auto scope = As<RegScopeStmt>(body->stmts_.front());
  const auto ret = As<ReturnStmt>(body->stmts_.back());
  const auto seq = scope ? As<SeqStmts>(scope->body_) : nullptr;
  if (!ret || ret->value_.size() != 1 || !seq || seq->stmts_.size() < 4 || (seq->stmts_.size() - 1) % 3 != 0)
    return 0;
  auto mask = As<AssignStmt>(seq->stmts_.front());
  const auto mask_call = StmtCall(seq->stmts_.front());
  const auto has_vector = [](const VarPtr& var, DataType dtype) {
    const auto reg = As<RegType>(var->GetType());
    return reg && reg->GetRegKind() == RegKind::VecReg && reg->GetLanes() == 64 && reg->GetDType() == dtype;
  };
  const bool all_lanes_active = IsOp(mask_call, "reg.full_mask") ||
                                (IsOp(mask_call, "reg.active_mask") && mask_call->args_.size() == 1 &&
                                 IsConstValue(mask_call->args_[0], 64));
  if (!mask || !IsMaskRegType(mask->var_->GetType()) || !all_lanes_active ||
      As<RegType>(mask->var_->GetType())->GetLanes() != 64)
    return 0;
  // Match data flow, offsets and lane coverage, independent of SSA names.
  auto dest = vf->params_[1];
  int64_t offset = 0;
  for (size_t i = 1; i < seq->stmts_.size(); i += 3, offset += 64) {
    const auto load = StmtCall(seq->stmts_[i]);
    const auto convert = StmtCall(seq->stmts_[i + 1]);
    const auto store = StmtCall(seq->stmts_[i + 2]);
    const auto loaded = As<AssignStmt>(seq->stmts_[i]);
    const auto converted = As<AssignStmt>(seq->stmts_[i + 1]);
    const auto stored = As<AssignStmt>(seq->stmts_[i + 2]);
    if (!loaded || !converted || !stored || !IsOp(load, "reg.load") || !IsOp(convert, "reg.convert") ||
        !IsOp(store, "reg.store") || load->args_.size() != 2 || convert->args_.size() != 1 ||
        load->args_[0] != vf->params_[0] || !IsConstValue(load->args_[1], offset) ||
        !has_vector(loaded->var_, DataType::FP32) || !has_vector(converted->var_, DataType::BF16) ||
        convert->args_[0] != loaded->var_ || convert->GetKwarg<std::string>("rounding", "") != "R" ||
        convert->GetKwarg<bool>("saturate", true) || store->GetKwarg<int>("block_stride", 1) != 1 ||
        store->args_.size() != 4 || store->args_[0] != dest || !IsConstValue(store->args_[1], offset) ||
        store->args_[2] != converted->var_ || store->args_[3] != mask->var_)
      return 0;
    dest = stored->var_;
  }
  if ((ret->value_[0] != dest && ret->value_[0] != vf->params_[1]) ||
      !IsConstValue(input->shape_[0], offset) || !IsConstValue(output->shape_[0], offset))
    return 0;
  return offset / 64;
}

namespace {
// Prove the transfer using the same backend boundary as authored register
// stores. The source may also feed read-only consumers such as a row sum.
bool IsDenseProducerInput(const VarPtr& input, const References& refs, const PackedFifoSources& fresh,
                          DataType dtype, int64_t rows, int64_t cols) {
  if (!fresh.Contains(input)) return false;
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

std::shared_ptr<const NzRegisterProducerPlan> TileProducerPlan(const VarPtr& result, const CallPtr& producer,
                                                               const CallPtr& move, const References& refs,
                                                               const PackedFifoSources& fresh,
                                                               const backend::AscendLayoutSpec& target) {
  if (!IsOp(producer, "tile.cast") && !IsOp(producer, "tile.col_expand_mul")) return nullptr;
  const auto boxed = PlainNzDestination(result, result, move, false, target);
  if (!boxed) return nullptr;
  const auto rows = As<ConstInt>(boxed->shape_[0])->value_;
  const auto cols = As<ConstInt>(boxed->shape_[1])->value_;
  if (rows >= INT16_MAX) return nullptr;
  if (IsOp(producer, "tile.cast")) {
    constexpr int kRint = 1;
    if (producer->args_.size() != 1 || producer->GetKwarg<int>("mode", -1) != kRint ||
        GetEmittedSaturationMode(producer) != static_cast<int>(SaturationMode::kOff) ||
        !IsDenseProducerInput(AsVarLike(producer->args_[0]), refs, fresh, DataType::FP32, rows, cols))
      return nullptr;
  } else {
    if (producer->args_.size() != 2 ||
        !IsDenseProducerInput(AsVarLike(producer->args_[0]), refs, fresh, boxed->dtype_, rows, cols) ||
        !IsDenseProducerInput(AsVarLike(producer->args_[1]), refs, fresh, boxed->dtype_, 1, cols))
      return nullptr;
  }
  auto padded_view = *boxed->tile_view_;
  padded_view.compact = CompactMode::row_plus_one;
  auto padded =
      std::make_shared<TileType>(boxed->shape_, boxed->dtype_, std::nullopt, padded_view, MemorySpace::Vec);
  const auto dst = As<TileType>(move->GetType());
  const bool split = IsOp(move, "tile.aic_gather");
  const auto boundary = backend::ResolveVecToMatBoundary(target, padded, dst);
  const bool accepts_padded =
      split ? backend::AcceptsSplitFifoSource(target, *padded, *dst)
            : boundary && boundary->Classify(*padded) == backend::VecToMatHandoff::DirectNZ;
  const HandoffEndpoint endpoint =
      split ? HandoffEndpoint{SplitFifoEndpoint{dst}} : HandoffEndpoint{UnsplitFifoEndpoint{}};
  // Authored VF store timings do not account for replacing a native tile instruction.
  return std::make_shared<NzRegisterProducerPlan>(NzRegisterProducerPlan{
      result, boxed, accepts_padded ? padded : nullptr, {}, true, NativeTileRecipe{producer}, endpoint});
}

// Match native tile definitions or an outlined VF with a private, full-write
// flat result reshaped for the FIFO. All proofs are local to the execution block.
class TileProducerHandoffs : public IRVisitor {
 public:
  TileProducerHandoffs(const ProgramPtr& program, const backend::AscendLayoutSpec& target,
                       const References& refs, NzRegisterProducerPlans& plans, bool gathers_only)
      : program_(program), target_(target), refs_(refs), plans_(plans), gathers_only_(gathers_only) {}

 private:
  void VisitStmt_(const SeqStmtsPtr& seq) override {
    // Follow SSA definitions within this block. Independent instructions
    // between the VF, its shape view and the push preserve this proof.
    PackedFifoSources fresh;
    std::unordered_map<const Var*, CallPtr> definitions;
    const auto definition = [&](const VarPtr& var) -> CallPtr {
      const auto it = definitions.find(var.get());
      return it == definitions.end() ? nullptr : it->second;
    };
    for (const auto& statement : seq->stmts_) {
      const auto assigned = As<AssignStmt>(statement);
      if (!assigned) continue;
      fresh.Record(assigned);
      const auto handoff = As<Call>(assigned->value_);
      if (!handoff) continue;
      definitions.emplace(assigned->var_.get(), handoff);
      const bool gather = IsOp(handoff, "tile.aic_gather");
      if ((!gather && (gathers_only_ || !IsOp(handoff, "tile.move"))) || handoff->args_.empty()) continue;
      const auto reshaped = AsVarLike(handoff->args_[0]);
      const auto view = definition(reshaped);
      if (!reshaped || refs_.reads.at(reshaped.get()) != 1) continue;
      // The producer lowering owns eligibility for its native operation. Only
      // pass direct SSA inputs; an alias could hide a descriptor mutation.
      if (view && std::all_of(view->args_.begin(), view->args_.end(),
                              [&](const auto& arg) { return definition(AsVarLike(arg)) != nullptr; })) {
        if (auto plan = TileProducerPlan(reshaped, view, handoff, refs_, fresh, target_)) {
          plans_.emplace(handoff.get(), std::move(plan));
          continue;
        }
      }
      if (gather || !IsOp(view, "tile.reshape") || view->args_.empty()) continue;
      const auto returned = AsVarLike(view->args_[0]);
      const auto call = definition(returned);
      if (!call || !As<GlobalVar>(call->op_) || call->args_.size() != 2 ||
          refs_.reads.at(returned.get()) != 1)
        continue;
      const auto allocation = AsVarLike(call->args_[1]);
      const auto create = definition(allocation);
      if ((!IsOp(create, "tile.create") && !IsOp(create, "tile.full")) ||
          refs_.reads.at(allocation.get()) != 1)
        continue;
      const auto vf = ResolveVFCall(call, program_);
      if (!vf || refs_.callees.at(vf->name_) != 1) continue;
      const int64_t stores = CountMeasuredRegisterCastStores(vf);
      if (!stores) continue;
      const auto flat = As<TileType>(allocation->GetType());
      if (!flat || flat->memref_ || flat->dtype_ != DataType::BF16 ||
          flat->GetMemorySpace() != MemorySpace::Vec || flat->shape_.size() != 1 ||
          !IsConstValue(flat->shape_[0], stores * 64))
        continue;
      const auto flat_view = tile_view_semantics::GetEffectiveTileView(*flat);
      if (flat_view.start_offset || flat_view.compact != CompactMode::null ||
          flat_view.blayout != TileLayout::row_major || flat_view.slayout != TileLayout::none_box ||
          (!flat_view.stride.empty() &&
           (flat_view.stride.size() != 1 || !IsConstValue(flat_view.stride[0], 1))) ||
          !tile_view_semantics::ShapeExprListsEquivalent(flat_view.valid_shape, flat->shape_))
        continue;
      const auto boxed = PlainNzDestination(reshaped, reshaped, handoff, false, target_);
      if (!boxed) continue;
      const auto rows = As<ConstInt>(boxed->shape_[0])->value_;
      const auto cols = As<ConstInt>(boxed->shape_[1])->value_;
      if (rows >= INT16_MAX || cols <= 0 || cols % 64 || (stores * 64) % cols || (stores * 64) / cols != rows)
        continue;
      auto panel_view = *boxed->tile_view_;
      panel_view.compact = CompactMode::row_plus_one;
      const auto padded = std::make_shared<TileType>(boxed->shape_, boxed->dtype_, std::nullopt, panel_view,
                                                     MemorySpace::Vec);
      const auto boundary =
          backend::ResolveVecToMatBoundary(target_, padded, As<TileType>(handoff->GetType()));
      const TileTypePtr padded_type =
          (boundary && boundary->Classify(*padded) == backend::VecToMatHandoff::DirectNZ) ? padded : nullptr;
      plans_.emplace(handoff.get(), std::make_shared<NzRegisterProducerPlan>(NzRegisterProducerPlan{
                                        allocation,
                                        boxed,
                                        padded_type,
                                        {{64, static_cast<double>(stores)}},
                                        true,
                                        FlatCastVfRecipe{vf, returned, reshaped, stores},
                                        UnsplitFifoEndpoint{}}));
    }
    IRVisitor::VisitStmt_(seq);
  }

  const ProgramPtr& program_;
  const backend::AscendLayoutSpec& target_;
  const References& refs_;
  NzRegisterProducerPlans& plans_;
  bool gathers_only_;
};

// A dense row/chunk loop writes every element once. Arithmetic producing each register
// is independent of the output layout; only its destination and addressing change.
class DenseRegisterStores : public IRVisitor {
 public:
  DenseRegisterStores(VarPtr dst, int64_t rows, int64_t cols)
      : dst_(std::move(dst)), rows_(rows), cols_(cols) {}
  CallPtr store;
  VarPtr stored, mask, row, chunk;
  int lanes = 0;
  bool unsupported = false;

 protected:
  void VisitStmt_(const RegScopeStmtPtr& scope) override {
    masks_.clear();
    IRVisitor::VisitStmt_(scope);
    masks_.clear();
  }
  void VisitStmt_(const ForStmtPtr& loop) override {
    if (loop->GetHardwareLoopPolicy() != HardwareLoopPolicy::Require || !IsConstValue(loop->start_, 0) ||
        !IsConstValue(loop->step_, 1) || !As<ConstInt>(loop->stop_) || stack_.size() >= 2 ||
        !loop->iter_args_.empty()) {
      unsupported = true;
      return;
    }
    stack_.push_back(loop);
    IRVisitor::VisitStmt_(loop);
    stack_.pop_back();
  }
  void VisitStmt_(const IfStmtPtr&) override { unsupported = true; }
  void VisitStmt_(const WhileStmtPtr&) override { unsupported = true; }
  void VisitStmt_(const BreakStmtPtr&) override { unsupported = true; }
  void VisitStmt_(const ContinueStmtPtr&) override { unsupported = true; }
  void VisitStmt_(const ReturnStmtPtr&) override {
    if (!stack_.empty()) unsupported = true;
  }
  void VisitStmt_(const AssignStmtPtr& stmt) override {
    const auto call = As<Call>(stmt->value_);
    if (stack_.empty() && IsOp(call, "reg.full_mask")) masks_[call->GetKwarg<int>("lanes", 0)] = stmt->var_;
    if (!IsOp(call, "reg.store") || call->args_[0] != dst_) return;
    const auto reg = As<RegType>(call->args_[2]->GetType());
    if (store || !reg || stack_.empty() || call->GetKwarg<int>("block_stride", 1) != 1) {
      unsupported = true;
      return;
    }
    lanes = reg->GetLanes();
    if (lanes <= 0 || lanes % 16 || cols_ % lanes || !IsConstValue(stack_[0]->stop_, rows_) ||
        (stack_.size() == 2 ? !IsConstValue(stack_[1]->stop_, cols_ / lanes) : cols_ != lanes) ||
        reg->GetDType() != As<TileType>(dst_->GetType())->dtype_) {
      unsupported = true;
      return;
    }
    row = stack_[0]->loop_var_;
    const auto add = As<Add>(call->args_[1]);
    const auto row_term = As<Mul>(add ? add->left_ : call->args_[1]);
    const auto chunk_term = add ? As<Mul>(add->right_) : nullptr;
    if (add && stack_.size() == 2) chunk = stack_[1]->loop_var_;
    // A one-register row can retain a one-trip loop with its zero offset folded away.
    const bool covers_chunks =
        add ? chunk && chunk_term && chunk_term->left_ == chunk && IsConstValue(chunk_term->right_, lanes)
            : cols_ == lanes;
    if (!row_term || row_term->left_ != row || !IsConstValue(row_term->right_, cols_) || !covers_chunks) {
      unsupported = true;
      return;
    }
    mask = masks_[lanes];
    if (call->args_.size() != 3 && (call->args_.size() != 4 || !mask || call->args_[3] != mask)) {
      unsupported = true;
      return;
    }
    store = call;
    stored = stmt->var_;
  }

 private:
  VarPtr dst_;
  int64_t rows_, cols_;
  std::vector<ForStmtPtr> stack_;
  std::unordered_map<int, VarPtr> masks_;
};

struct SplitProducerCandidate {
  VarPtr alloc;
  VarPtr flat;
  FunctionPtr vf;
  std::map<int64_t, double> stores;
  DenseRegisterStore store;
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
                        SplitFifoSlots* repack_sites)
      : program_(program),
        spec_(spec),
        slots_(slots),
        refs_(refs),
        plans_(plans),
        repack_sites_(repack_sites) {}

 private:
  void VisitStmt_(const SeqStmtsPtr& seq) override {
    std::unordered_map<const Var*, CallPtr> defs;
    PendingSplitCandidates pending;
    for (const auto& stmt : seq->stmts_) {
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
          IndexCandidates(call, vf, defs, pending);
        }
      }
    }
    IRVisitor::VisitStmt_(seq);
  }
  void RecordHandoff(const CallPtr& call, const SplitProducerCandidate& candidate, const TileTypePtr& slot) {
    const auto src = As<TileType>(candidate.alloc->GetType());
    if (!backend::IsNativeVecToMatHandoff(spec_, *src, *slot)) return;
    auto view = tile_view_semantics::GetEffectiveTileView(*src);
    view.stride.clear();
    view.blayout = TileLayout::col_major;
    view.slayout = TileLayout::row_major;
    view.fractal = 512;
    auto accepted_tile = [&]() -> TileTypePtr {
      auto tile = std::make_shared<TileType>(src->shape_, src->dtype_, std::nullopt, view, MemorySpace::Vec);
      return backend::AcceptsSplitFifoSource(spec_, *tile, *slot) ? tile : nullptr;
    };
    auto plain = accepted_tile();
    view.compact = CompactMode::row_plus_one;
    auto padded = accepted_tile();
    if (!plain && !padded) return;
    if (repack_sites_) repack_sites_->emplace(call.get(), slot);
    if (!candidate.store.call) return;
    plans_.emplace(call.get(), std::make_shared<NzRegisterProducerPlan>(NzRegisterProducerPlan{
                                   candidate.alloc, std::move(plain), std::move(padded), candidate.stores,
                                   true, DenseStoreVfRecipe{candidate.vf, candidate.flat, candidate.store},
                                   SplitFifoEndpoint{slot}}));
  }

  void IndexCandidates(const CallPtr& caller, const FunctionPtr& vf,
                       const std::unordered_map<const Var*, CallPtr>& defs, PendingSplitCandidates& pending) {
    if (caller->args_.size() != vf->params_.size()) return;
    for (size_t i = 0; i < caller->args_.size(); ++i) {
      const auto flat = AsVarLike(caller->args_[i]);
      const auto reshape = defs.find(flat.get());
      if (reshape == defs.end() || !IsOp(reshape->second, "tile.reshape") || reshape->second->args_.empty())
        continue;
      const auto alloc = AsVarLike(reshape->second->args_[0]);
      const auto def = defs.find(alloc.get());
      if (def == defs.end() || !IsOp(def->second, "tile.create") || refs_.reads.at(alloc.get()) != 2 ||
          refs_.reads.at(flat.get()) != 1)
        continue;
      const auto src = As<TileType>(alloc->GetType());
      if (!src || src->memref_ || src->GetMemorySpace() != MemorySpace::Vec || src->shape_.size() != 2 ||
          !As<ConstInt>(src->shape_[0]) || !As<ConstInt>(src->shape_[1]))
        continue;
      const auto rows = As<ConstInt>(src->shape_[0])->value_, cols = As<ConstInt>(src->shape_[1])->value_;
      if (rows >= INT16_MAX) continue;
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
      DenseRegisterStores stores(formal, rows, cols);
      stores.VisitStmt(vf->body_);
      auto view = tile_view_semantics::GetEffectiveTileView(*src);
      if (view.blayout != TileLayout::row_major || view.slayout != TileLayout::none_box ||
          view.compact != CompactMode::null || view.pad != PadValue::null ||
          (view.start_offset && !IsConstValue(view.start_offset, 0)) ||
          (!view.stride.empty() && (view.stride.size() != 2 || !IsConstValue(view.stride[0], cols) ||
                                    !IsConstValue(view.stride[1], 1))) ||
          !tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape, src->shape_))
        continue;
      SplitProducerCandidate candidate{alloc, flat, vf, {}, {}};
      if (!stores.unsupported && stores.store && !refs_.reads.count(stores.stored.get())) {
        candidate.store = {formal,       stores.store, stores.stored, stores.row,
                           stores.chunk, stores.mask,  stores.lanes};
        candidate.stores.emplace(stores.lanes, static_cast<double>(rows * (cols / stores.lanes)));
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
};
}  // namespace

FunctionPtr BuildNzTileProducer(const std::string& name, const CallPtr& producer,
                                const std::vector<VarPtr>& inputs, const TileTypePtr& dest,
                                const Span& span) {
  const int64_t rows = As<ConstInt>(dest->shape_[0])->value_;
  const int64_t cols = As<ConstInt>(dest->shape_[1])->value_;
  const int pitch = static_cast<int>(rows) + (dest->tile_view_->compact == CompactMode::row_plus_one);
  const auto& src = inputs.front();
  const bool multiply = IsOp(producer, "tile.col_expand_mul");
  // A5 vector registers carry 256 bytes. Use the input width for both the
  // full-vector load and the element index type of a masked tail gather.
  const auto input_dtype = As<TileType>(src->GetType())->dtype_;
  const int lanes = 256 / input_dtype.GetByte();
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
  const int tail = static_cast<int>(cols % lanes);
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
    return bind("loaded", partial ? ops.Create("reg.gather", {tile, indices, tail_mask, offset}, span)
                                  : ops.Create("reg.load", {tile, offset}, {{"lanes", lanes}}, span));
  };
  // A full native load touches all lanes. Gather only the valid final lanes.
  // Cache each broadcast vector outside the row loop so all rows share its load.
  std::vector<VarPtr> scales;
  if (multiply) {
    for (int64_t col = 0; col < cols; col += lanes)
      scales.push_back(load(inputs[1], k(col), cols - col < lanes));
    scope_body.insert(scope_body.end(), body.begin(), body.end());
    body.clear();
  }
  for (int64_t col = 0; col < cols; col += lanes) {
    auto in = MakeAdd(MakeMul(row, k(cols), span), k(col), span);
    auto out = MakeAdd(MakeMul(row, k(16), span), k(col * pitch), span);
    const bool partial = cols - col < lanes;
    auto v = load(src, in, partial);
    auto w =
        multiply
            ? bind("product", ops.Create("reg.mul", {v, scales[col / lanes]}, span))
            : bind("converted",
                   ops.Create("reg.convert", {v},
                              {{"dtype", dest->dtype_}, {"rounding", std::string("R")}, {"saturate", false}},
                              span));
    bind("stored",
         ops.Create("reg.store", {dst, out, w, partial ? tail_mask : mask}, {{"block_stride", pitch}}, span));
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
  std::visit(
      [&](const auto& recipe) {
        using T = std::decay_t<decltype(recipe)>;
        if constexpr (std::is_same_v<T, NativeTileRecipe>) {
          caps.requires_row_major_producer = true;
          caps.requires_single_use_whole_tile = true;
          caps.native_op_name = recipe.tile_producer->op_->name_;
        } else if constexpr (std::is_same_v<T, FlatCastVfRecipe>) {
          caps.requires_single_use_whole_tile = true;
          caps.supports_register_cast_ranking = true;
        }
      },
      plan->recipe);
  const bool has_evidence =
      !caps.requires_row_major_producer && plan->all_lanes_active && !plan->stores.empty();
  auto add = [&](const LayoutSpec& layout, const TileTypePtr& type) {
    if (!type) return;
    caps.implementations.push_back(ProducerImplementation{
        layout, type, has_evidence, has_evidence ? plan->stores : std::map<int64_t, double>{}});
  };
  add(LayoutSpec::FractalNZ(), plan->nz_type);
  add(LayoutSpec::FractalNZRowPlusOne(), plan->padded_type);
  return caps;
}

std::optional<ProducerCapabilities> QueryProducerCapabilities(const CallPtr& handoff,
                                                              const NzRegisterProducerPlans& plans) {
  if (!handoff) return std::nullopt;
  const auto it = plans.find(handoff.get());
  if (it == plans.end()) return std::nullopt;
  return QueryProducerCapabilities(it->second);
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
            const auto& vf = recipe.vf;
            Retype rewrite(type, pitch);
            rewrite.Bind(vf->params_[1]);
            const auto scope = As<RegScopeStmt>(As<SeqStmts>(vf->body_)->stmts_.front());
            for (const auto& statement : As<SeqStmts>(scope->body_)->stmts_) {
              const auto call = StmtCall(statement);
              if (!IsOp(call, "reg.store")) continue;
              const auto offset = As<ConstInt>(call->args_[1])->value_;
              rewrite.Bind(As<AssignStmt>(statement)->var_);
              rewrite.calls.emplace(
                  call.get(), MakeIndexConst((offset % cols) * pitch + offset / cols * 16, call->span_));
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
            ExprPtr offset = MakeMul(shape.row, MakeIndexConst(16, span), span);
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
                                                SplitFifoSlots* repack_sites) {
  NzRegisterProducerPlans result;
  if (!target.supports_vec_to_mat_handoff) return result;
  const auto slots = FindSplitFifoSlots(program);
  References refs;
  for (const auto& [_, func] : program->functions_) refs.VisitStmt(func->body_);
  for (const auto& [_, func] : program->functions_) {
    if (!slots.empty() && func->func_type_ == FunctionType::AIV)
      SplitProducerHandoffs(program, target, slots, refs, result, repack_sites).VisitStmt(func->body_);
    const bool explicit_insert = func->func_type_ == FunctionType::AIV;
    if (!explicit_insert && func->func_type_ != FunctionType::InCore) continue;
    auto seq = As<SeqStmts>(func->body_);
    if (!seq) continue;
    References local;
    local.VisitStmt(seq);
    if (local.manual_sync) continue;
    if (!explicit_insert) {
      const bool split = func->GetSplitMode().value_or(SplitMode::None) != SplitMode::None;
      TileProducerHandoffs(program, target, refs, result, /*gathers_only=*/split).VisitStmt(seq);
      if (split) continue;
    }
    if (local.callees.empty()) continue;
    std::unordered_set<const Var*> creates;
    for (size_t i = 0; i + 1 < seq->stmts_.size(); ++i) {
      const auto& stmt = seq->stmts_[i];
      auto call = StmtCall(stmt);
      if (auto assign = As<AssignStmt>(stmt); assign && IsOp(call, "tile.create")) {
        creates.emplace(assign->var_.get());
      }
      auto vf = ResolveVFCall(call, program);
      if (!vf || !As<EvalStmt>(stmt) || !vf->return_types_.empty() || refs.callees[vf->name_] != 1) continue;
      auto handoff = StmtCall(seq->stmts_[i + 1]);
      // The caller may create the receiving Mat tile just before the insert.
      // Keep its allocation in place and match only its own following handoff.
      if (explicit_insert && IsOp(handoff, "tile.create") && i + 2 < seq->stmts_.size()) {
        auto allocation = As<AssignStmt>(seq->stmts_[i + 1]);
        handoff = StmtCall(seq->stmts_[i + 2]);
        if (!allocation || !IsOp(handoff, "tile.assemble") || handoff->args_[0] != allocation->var_) continue;
      }
      if (!IsOp(handoff, explicit_insert ? "tile.assemble" : "tile.move")) continue;
      auto source = AsVarLike(handoff->args_[explicit_insert ? 1 : 0]);
      if (!creates.count(source.get()) || local.reads[source.get()] != 2) continue;
      const auto arg = std::find(call->args_.begin(), call->args_.end(), source);
      if (arg == call->args_.end()) continue;
      const auto slot = static_cast<size_t>(arg - call->args_.begin());
      if (slot >= vf->params_.size()) continue;
      auto boxed = PlainNzDestination(source, vf->params_[slot], handoff, explicit_insert, target);
      if (!boxed) continue;
      const auto rows = As<ConstInt>(boxed->shape_[0])->value_;
      const auto cols = As<ConstInt>(boxed->shape_[1])->value_;
      Retype producer(boxed, rows);
      StorePlan plan(vf->params_[slot], rows, cols, producer);
      plan.VisitStmt(vf->body_);
      // Any other read, escape, indexed write, or unsupported store of the
      // destination or its store results makes the change of byte order unsafe.
      if (plan.has_early_exit || producer.calls.empty() ||
          !std::all_of(plan.aliases.begin(), plan.aliases.end(),
                       [&](const auto& item) { return refs.reads[item.first] == item.second; }))
        continue;
      result.emplace(handoff.get(), std::make_shared<NzRegisterProducerPlan>(NzRegisterProducerPlan{
                                        source, boxed, nullptr, std::move(plan.stores), plan.all_lanes_active,
                                        Register2DVfRecipe{producer.VisitFunction(vf)},
                                        explicit_insert ? HandoffEndpoint{AivInsertEndpoint{}}
                                                        : HandoffEndpoint{UnsplitFifoEndpoint{}}}));
    }
  }
  return result;
}
}  // namespace pypto::ir::auto_layout
