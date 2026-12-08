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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VALID_ANALYSIS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VALID_ANALYSIS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "pypto/backend/common/buffer_axis_recipes.h"
#include "pypto/backend/common/buffer_conversion_recipes.h"
#include "pypto/backend/common/buffer_indexed_recipes.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/buffer_acc_trim_analysis.h"
#include "pypto/ir/transforms/utils/buffer_insert_analysis.h"
#include "pypto/ir/transforms/utils/buffer_view_analysis.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

// Zero extents also need dynamic allocation metadata, and must not become a
// native subview on the empty path. Physical capacity always remains static.
inline bool NeedsRuntimeBufferValid(const TypePtr& type) {
  const auto tile = As<TileType>(type);
  if (!tile) return false;
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  for (const auto& extent : view.valid_shape) {
    const auto constant = As<ConstInt>(extent);
    if (!constant || constant->value_ == 0) return true;
  }
  return false;
}

inline bool HasFullStaticVecExtract(const CallPtr& call) {
  if (!IsOp(call, "tile.extract") || call->args_.size() != 4) return false;
  const auto source = backend::StaticLogicalBufferDescriptor(call->args_[0]->GetType(),
                                                             /*allow_full_pad=*/true);
  const auto target = backend::StaticLogicalBufferDescriptor(call->GetType());
  // The selector handles offsets, pitch and layout. The data lowerer restores
  // a shared handle before this extraction and types both native views with
  // their full static extents. Unrelated runtime-valid handles are harmless.
  return source && target && source->valid_shape_ == source->shape_ && target->valid_shape_ == target->shape_;
}

// Data consumers restore their logical operands' metadata; old SSA aliases
// therefore remain usable after a setter. This bounded scan rejects operations
// whose dynamic descriptors still have no conversion recipe. Region storage
// and yield contracts are checked separately by the whole-kernel selector.
class BufferValidAnalysis : public IRVisitor {
 public:
  BufferValidAnalysis(const StmtPtr& body, const backend::Backend* target,
                      const BufferAccTrimAnalysis* acc_trims, bool allow_vec_insert = false)
      : views_(body),
        inserts_(body, &views_),
        target_(target),
        acc_trims_(acc_trims),
        allow_vec_insert_(allow_vec_insert) {
    VisitStmt(body);
  }
  bool supported() const { return valid_ && !(dynamic_ && restricted_); }
  // Diagnostic evidence from this existing scan, not an additional analysis.
  // If dynamic metadata occurs after a restricted consumer, name that consumer.
  const ExprPtr& first_obligation() const { return first_obligation_; }

  void VisitExpr(const ExprPtr& expr) override {
    if (!expr) return;
    dynamic_ |=
        NeedsRuntimeBufferValid(expr->GetType()) && !(acc_trims_ && acc_trims_->Qualifies(expr->GetType()));
    RecordObligation(expr);
    IRVisitor::VisitExpr(expr);
  }

 protected:
  // IterArg initializers are visited at loop entry, never recursively through
  // references in the body (which could expand an entire enclosing loop nest).
  void VisitVarLike_(const VarPtr&) override {}
  void VisitExpr_(const IterArgPtr&) override {}
  void VisitStmt_(const ForStmtPtr& loop) override {
    for (const auto& arg : loop->iter_args_) VisitExpr(arg->initValue_);
    IRVisitor::VisitStmt_(loop);
  }
  void VisitStmt_(const WhileStmtPtr& loop) override {
    for (const auto& arg : loop->iter_args_) VisitExpr(arg->initValue_);
    IRVisitor::VisitStmt_(loop);
  }
  void VisitExpr_(const CallPtr& call) override {
    // Empty reduction axes have different semantics from empty elementwise
    // outputs; the axis recipes deliberately require a wholly static kernel.
    const auto* conversion = backend::FindLogicalBufferConversionRecipe(call->op_->name_);
    // Casts restore each operand's valid state. FillPad restores its source
    // state and defines a full output even when the source has zero live rows.
    using Kind = backend::BufferConversionKind;
    const bool guarded_conversion = conversion &&
                                    (conversion->kind == Kind::Cast || conversion->kind == Kind::FillPad) &&
                                    backend::SupportsLogicalBufferConversion(*conversion, call);
    const auto* axis_recipe = backend::FindLogicalBufferAxisRecipe(call->op_->name_);
    const bool runtime_axis_op =
        axis_recipe &&
        (axis_recipe->axis == 1 || std::string_view(axis_recipe->buffer_op) == "buffer.col_expand_mul") &&
        backend::SupportsLogicalBufferAxis(*axis_recipe, call, target_);
    restricted_ |= (axis_recipe && !runtime_axis_op) || (conversion && !guarded_conversion) ||
                   backend::FindLogicalBufferIndexedRecipe(call->op_->name_) != nullptr;
    bool vector_reshape = backend::SupportsLogicalContiguousVectorReshape(call);
    if (vector_reshape) {
      const auto source = As<TileType>(call->args_[0]->GetType());
      const auto target = As<TileType>(call->GetType());
      const bool identity = tile_view_semantics::GetEffectiveTileView(*source).blayout ==
                            tile_view_semantics::GetEffectiveTileView(*target).blayout;
      // A type-equivalent identity does not prove an inherited window's pitch
      // or mutable metadata ownership. Preserve previous static-view support,
      // but do not make such a view unrestricted in a runtime-valid function.
      if (identity && (views_.IsWindow(call->args_[0]) || !views_.HasDenseRowPitch(call->args_[0])))
        vector_reshape = false;
    }
    if ((IsOp(call, "tile.reshape") && !vector_reshape && !HasIndependentStaticReshape(call)) ||
        IsOp(call, "tile.reinterpret_view") ||
        (IsOp(call, "tile.assemble") && (!allow_vec_insert_ || inserts_.Cases(call).empty())) ||
        (IsOp(call, "tile.move") && !backend::SupportsLogicalBufferVecCopy(call)) ||
        (IsOp(call, "tile.extract") && (!HasFullStaticVecExtract(call) || views_.IsWindow(call->args_[0]))) ||
        IsOp(call, "tile.transpose_view") || IsOp(call, "tile.matmul") || IsOp(call, "tile.matmul_acc") ||
        IsOp(call, "tile.transpose")) {
      restricted_ = true;
    }
    if (restricted_ && !restricted_operation_) {
      restricted_operation_ = call;
    }
    if (IsOp(call, "tile.slice") && !call->args_.empty() &&
        NeedsRuntimeBufferValid(call->args_[0]->GetType()) && views_.IsWindow(call->args_[0])) {
      // A child may be nonempty while its deferred parent is empty. That needs
      // a flattened physical-window recipe rather than nested guarded views.
      valid_ = false;
    }
    RecordObligation(call);
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr& submit) override {
    valid_ = false;
    RecordObligation(submit);
  }

 private:
  bool HasIndependentStaticReshape(const CallPtr& call) const {
    if (call->args_.size() != 2 || !call->kwargs_.empty()) return false;
    const auto& source = call->args_[0];
    const auto window = views_.Get(source);
    if (!views_.HasDenseRowPitch(source) ||
        (window.window &&
         (!window.root || !window.offsets || NeedsRuntimeBufferValid(window.root->GetType())))) {
      return false;
    }
    const auto from = backend::StaticLogicalBufferDescriptor(source->GetType());
    const auto to = backend::StaticLogicalBufferDescriptor(call->GetType());
    const auto bytes = backend::DenseBufferBytes(from);
    // Full static view metadata is independent of dynamic extents elsewhere.
    // A view of a runtime-valid parent can be guarded, and still needs the
    // conservative path until reshape can carry that guard.
    return bytes && to && from->dtype_ == to->dtype_ && from->valid_shape_ == from->shape_ &&
           to->valid_shape_ == to->shape_ && bytes == backend::DenseBufferBytes(to);
  }

  void RecordObligation(const ExprPtr& expression) {
    if (!supported() && !first_obligation_) {
      first_obligation_ = valid_ && restricted_operation_ ? restricted_operation_ : expression;
    }
  }
  ExprPtr first_obligation_, restricted_operation_;
  BufferViewAnalysis views_;
  BufferInsertAnalysis inserts_;
  const backend::Backend* target_;
  const BufferAccTrimAnalysis* acc_trims_;
  const bool allow_vec_insert_;
  bool valid_ = true;
  bool dynamic_ = false;
  bool restricted_ = false;
};

// PYPTO merges symbolic allocations as well as assigning addresses. A dynamic
// descriptor can only join full-capacity members with the same physical type.
// DSA/PTOAS retain the symbolic allocations and may independently reuse their
// addresses; that does not merge descriptor metadata and needs no restriction.
class BufferRootCompatibility : public IRVisitor {
 public:
  using Key = std::tuple<std::string, int64_t, int64_t, uint64_t>;
  struct Root {
    bool dynamic = false;
    bool initialized = false;
    std::optional<Key> key;
  };
  explicit BufferRootCompatibility(const StmtPtr& body) : views_(body) { VisitStmt(body); }
  Root Get(const VarPtr& value) const {
    const auto memory = GetTypeMemRef(value->GetType()).value_or(nullptr);
    const auto found = memory ? roots_.find(memory->base_.get()) : roots_.end();
    return found == roots_.end() ? Root{} : found->second;
  }
  static bool Compatible(const Root& a, const Root& b) {
    return !(a.dynamic || b.dynamic) || (a.key && a.key == b.key);
  }
  static Root Merge(const Root& a, const Root& b) {
    return {a.dynamic || b.dynamic, true, a.key == b.key ? a.key : std::nullopt};
  }

 protected:
  void VisitVarLike_(const VarPtr& value) override {
    const auto tile = As<TileType>(value->GetType());
    if (!tile || views_.IsWindow(value) || !seen_.insert(tile.get()).second) return;
    const auto memory = tile->memref_.value_or(nullptr);
    if (!memory) return;
    auto& root = roots_[memory->base_.get()];
    root.dynamic |= NeedsRuntimeBufferValid(tile);
    std::optional<Key> key;
    if (tile->shape_.size() == 2) {
      const auto rows = As<ConstInt>(tile->shape_[0]);
      const auto cols = As<ConstInt>(tile->shape_[1]);
      const auto origin = As<ConstInt>(memory->byte_offset_);
      if (rows && cols && origin && origin->value_ == 0) {
        const auto vector = backend::LogicalContiguousVectorLength(tile);
        if (vector && memory->size_ % 4 == 0 && memory->size_ / 4 == static_cast<uint64_t>(*vector)) {
          // Only a complete contiguous FP32 allocation can change valid-axis
          // interpretation. Equal capacity alone never admits matrix reshapes.
          key = Key{tile->dtype_.ToString(), 1, *vector, memory->size_};
        } else {
          key = Key{tile->dtype_.ToString(), rows->value_, cols->value_, memory->size_};
        }
      }
    }
    if (!root.initialized) {
      root.key = key;
    } else if (root.key != key) {
      root.key.reset();
    }
    root.initialized = true;
  }
  void VisitExpr_(const IterArgPtr& value) override { VisitVarLike_(value); }

 private:
  BufferViewAnalysis views_;
  std::unordered_set<const TileType*> seen_;
  std::unordered_map<const Var*, Root> roots_;
};

}  // namespace pypto::ir
#endif  // PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VALID_ANALYSIS_H_
