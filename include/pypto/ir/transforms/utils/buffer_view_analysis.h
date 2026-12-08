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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VIEW_ANALYSIS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VIEW_ANALYSIS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

/// A full zero-offset slice is an SSA alias when it describes exactly the source's
/// static native view and storage. Keep the authored call until placement so
/// memory planning can still see its original pipeline membership.
inline bool IsIdentityTileSlice(const AssignStmtPtr& assign) {
  const auto call = As<Call>(assign->value_);
  if (!IsOp(call, "tile.slice") || call->args_.size() != 3 || !call->kwargs_.empty() ||
      !StripAttr(StripAttr(call->attrs_, kPipelineMembershipAttr), kPipelineOriginsAttr).empty() ||
      !AsVarLike(call->args_[0])) {
    return false;
  }
  const auto source = As<TileType>(call->args_[0]->GetType());
  const auto result = As<TileType>(assign->var_->GetType());
  const auto expression = As<TileType>(call->GetType());
  if (!source || !result || !expression || source->dtype_ != result->dtype_ ||
      source->dtype_ != expression->dtype_) {
    return false;
  }
  const auto space = source->GetMemorySpace();
  if ((space != MemorySpace::Acc && space != MemorySpace::Vec) || result->GetMemorySpace() != space ||
      expression->GetMemorySpace() != space) {
    return false;
  }
  using tile_view_semantics::GetEffectiveTileView;
  using tile_view_semantics::ShapeExprListsEquivalent;
  const auto shape = As<MakeTuple>(call->args_[1]);
  const auto offset = As<MakeTuple>(call->args_[2]);
  const auto view = GetEffectiveTileView(*source);
  if (!shape || !offset || source->shape_.size() != 2 || offset->elements_.size() != 2 ||
      !ShapeExprListsEquivalent(shape->elements_, source->shape_) ||
      !ShapeExprListsEquivalent(result->shape_, source->shape_) ||
      !ShapeExprListsEquivalent(expression->shape_, source->shape_) ||
      !ShapeExprListsEquivalent(view.valid_shape, source->shape_) || view != GetEffectiveTileView(*result) ||
      view != GetEffectiveTileView(*expression)) {
    return false;
  }
  for (size_t axis = 0; axis < 2; ++axis) {
    const auto extent = As<ConstInt>(source->shape_[axis]);
    const auto zero = As<ConstInt>(offset->elements_[axis]);
    if (!extent || extent->value_ <= 0 || !zero || zero->value_ != 0) return false;
  }
  const auto from = source->memref_.value_or(nullptr);
  const auto to = result->memref_.value_or(nullptr);
  return from && to && from->size_ == to->size_ && from->slot_count_ == 1 && to->slot_count_ == 1 &&
         !from->slot_index_ && !to->slot_index_ && CompareBaseAddress(from, to) == AddressRelation::kSame;
}

/// Lexical SSA provenance for Vec windows. Inherited pitch is not recoverable
/// from a slice's TileType: its physical shape describes only the window.
/// Index each definition once; references never recursively visit initializers.
class BufferViewAnalysis : public IRVisitor {
 public:
  struct View {
    bool window = false;
    bool contiguous_column_relabel = false;
    std::optional<int64_t> row_bytes;
    CallPtr slice;
    VarPtr root;
    std::optional<std::array<int64_t, 2>> offsets = std::array<int64_t, 2>{0, 0};
  };

  explicit BufferViewAnalysis(const StmtPtr& body) { VisitStmt(body); }

  View Get(const ExprPtr& value) const {
    const auto var = AsVarLike(value);
    const auto found = views_.find(var.get());
    if (found != views_.end()) return found->second;
    View view;
    view.root = var;
    view.row_bytes = PhysicalRowBytes(As<TileType>(value->GetType()));
    return view;
  }

  bool IsWindow(const ExprPtr& value) const { return Get(value).window; }

  bool IsContiguousColumnRelabel(const ExprPtr& value) const { return Get(value).contiguous_column_relabel; }

  bool HasDenseRowPitch(const ExprPtr& value) const {
    const auto tile = As<TileType>(value->GetType());
    if (!tile || (tile->shape_.size() != 1 && tile->shape_.size() != 2)) return false;
    const auto view = Get(value);
    // Native relabels count the inherited physical pitch even for one row.
    return view.row_bytes && view.row_bytes == PhysicalRowBytes(tile);
  }

 protected:
  void VisitVarLike_(const VarPtr&) override {}
  void VisitExpr_(const IterArgPtr&) override {}

  void VisitStmt_(const AssignStmtPtr& assign) override {
    if (!As<TileType>(assign->var_->GetType())) return;
    auto view = Get(assign->var_);
    if (AsVarLike(assign->value_)) {
      view = Get(assign->value_);
    } else if (const auto call = As<Call>(assign->value_); call && !call->args_.empty()) {
      if (IsIdentityTileSlice(assign)) {
        view = Get(call->args_[0]);
      } else if (IsOp(call, "tile.slice")) {
        view = Get(call->args_[0]);
        view.window = true;
        view.slice = call;
        const auto offsets = As<MakeTuple>(call->args_[2]);
        if (!offsets || offsets->elements_.size() != 2) view.offsets = std::nullopt;
        if (view.offsets) {
          for (size_t i = 0; i < 2; ++i) {
            const auto offset = As<ConstInt>(offsets->elements_[i]);
            if (!offset || offset->value_ < 0 ||
                offset->value_ > std::numeric_limits<int64_t>::max() - (*view.offsets)[i]) {
              view.offsets = std::nullopt;
              break;
            }
            (*view.offsets)[i] += offset->value_;
          }
        }
      } else if (IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view")) {
        view.window = IsWindow(call->args_[0]);
        if (view.window) view.root = nullptr;
        if (!HasDenseRowPitch(call->args_[0])) view.row_bytes = std::nullopt;
        const auto dst = As<TileType>(assign->var_->GetType());
        const auto src = As<TileType>(call->args_[0]->GetType());
        const auto src_rows = src && src->shape_.size() == 2 ? As<ConstInt>(src->shape_[0]) : nullptr;
        if (IsOp(call, "tile.reshape") && HasDenseRowPitch(call->args_[0]) &&
            ((src && src->shape_.size() == 1) || (src_rows && src_rows->value_ == 1)) && dst &&
            dst->shape_.size() == 2 &&
            tile_view_semantics::GetEffectiveTileView(*dst).blayout == TileLayout::col_major) {
          view.contiguous_column_relabel = true;
        }
      } else if (IsOp(call, "tile.set_validshape")) {
        view = Get(call->args_[0]);
      }
    }
    views_.emplace(assign->var_.get(), view);
  }

 private:
  static std::optional<int64_t> PhysicalRowBytes(const TileTypePtr& tile) {
    if (!tile || (tile->shape_.size() != 1 && tile->shape_.size() != 2)) return std::nullopt;
    const auto cols = As<ConstInt>(tile->shape_.back());
    const auto bytes = tile->dtype_.GetBit() / 8;
    if (!cols || cols->value_ <= 0 || bytes <= 0 ||
        cols->value_ > std::numeric_limits<int64_t>::max() / bytes) {
      return std::nullopt;
    }
    return cols->value_ * bytes;
  }

  std::unordered_map<const Var*, View> views_;
};

}  // namespace pypto::ir
#endif  // PYPTO_IR_TRANSFORMS_UTILS_BUFFER_VIEW_ANALYSIS_H_
