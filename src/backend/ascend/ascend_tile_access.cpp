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

#include "pypto/backend/ascend/ascend_tile_access.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/physical_access.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::backend {

using ir::As;
using ir::AsTensorTypeLike;
using ir::CallPtr;
using ir::ConstFloat;
using ir::ConstInt;
using ir::ExprPtr;
using ir::GetConstantDimension;
using ir::GetIntKwarg;
using ir::GetOptionalDoubleKwarg;
using ir::MakeTuple;
using ir::PadValue;
using ir::PipeType;
using ir::TensorLayout;
using ir::TensorTypePtr;
using ir::TileTypePtr;
using ir::physical::AccessKind;
using ir::physical::OperandPosition;

bool IsOrdinaryNdTensor(const TensorTypePtr& tensor) {
  if (!tensor) return false;
  // Materialized ND strides can have a symbolic leading extent, but every
  // stride must still equal the row-major product of its trailing dimensions.
  if (!tensor->tensor_view_) return true;
  const auto& view = *tensor->tensor_view_;
  if (view.layout != TensorLayout::ND || view.pad != PadValue::null ||
      (!view.valid_shape.empty() && !AreExprVectorsEqual(view.valid_shape, tensor->shape_))) {
    return false;
  }
  if (view.stride.empty()) return true;
  if (view.stride.size() != tensor->shape_.size()) return false;
  int64_t expected_stride = 1;
  for (size_t axis = view.stride.size(); axis-- > 0;) {
    if (GetConstantDimension(view.stride[axis]) != expected_stride) return false;
    if (axis == 0) break;
    const auto extent = GetConstantDimension(tensor->shape_[axis]);
    if (!extent || *extent <= 0 || expected_stride > std::numeric_limits<int64_t>::max() / *extent) {
      return false;
    }
    expected_stride *= *extent;
  }
  return true;
}

bool IsOrdinaryStoreControl(const CallPtr& call) {
  return !GetFixpipeScaleOperand(call) && !GetFixpipeScalarOperand(call) &&
         !GetOptionalDoubleKwarg(call->kwargs_, "pre_quant") && !call->GetKwarg<bool>("pre_relu", false) &&
         GetIntKwarg(call->kwargs_, "st_phase", 0) == 0;
}

bool MatchesFlattenedNdShape(const std::vector<ExprPtr>& extents, const std::vector<ExprPtr>& tile_shape) {
  if (extents.size() < 2 || tile_shape.size() != 2 || !AreExprsEqual(extents.back(), tile_shape.back())) {
    return false;
  }
  int64_t rows = 1;
  for (size_t axis = 0; axis + 1 < extents.size(); ++axis) {
    const auto size = GetConstantDimension(extents[axis]);
    if (!size || *size <= 0 || rows > std::numeric_limits<int64_t>::max() / *size) return false;
    rows *= *size;
  }
  return GetConstantDimension(tile_shape.front()) == rows;
}

namespace {
// A2/A3 TRow{Max,Min,Sum}.hpp dispatch floating reductions to TRowReduceInstr
// in TRowReduceOps.hpp. All paths consume the valid source rows.
bool IsPlainRowReduction(const CallPtr& call) {
  if (call->args_.size() != 2 ||
      !(IsOp(call, "tile.row_max") || IsOp(call, "tile.row_min") || IsOp(call, "tile.row_sum"))) {
    return false;
  }
  const auto src = As<ir::TileType>(call->args_[0]->GetType());
  if (!src || src->shape_.size() != 2 || (src->dtype_ != DataType::FP32 && src->dtype_ != DataType::FP16)) {
    return false;
  }
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*src);
  return view.blayout == ir::TileLayout::row_major && view.slayout == ir::TileLayout::none_box;
}

// OneRepeatProc takes only dst and src. Bound valid columns by the
// physical width so even a changed mask fits one repeat.
void QualifyRowScratch(const CallPtr& call, TileAccessRule& rule) {
  if (!IsPlainRowReduction(call)) return;
  const auto src = As<ir::TileType>(call->args_[0]->GetType());
  const auto cols = GetConstantDimension(src->shape_.back());
  constexpr size_t kRepeatBytes = 256;  // PTO-ISA REPEAT_BYTE
  if (!cols || *cols <= 0) return;
  if (static_cast<uint64_t>(*cols) <= kRepeatBytes / src->dtype_.GetByte()) {
    rule.unused_scratch = true;
  } else {
    // TRowReduceOps.hpp uses validCol to dispatch OneRepeatProc. The
    // descriptor alone cannot establish that the wider path executes.
    rule.scratch_source = 0;
  }
}

// Pointwise validity arguments are read at corresponding result indices.
// Exclude broadcasting, partial masks and non-functional destinations.
bool IsDensePointwiseInput(const CallPtr& call, size_t index, const TileTypePtr& src) {
  const auto* entry = ir::LookupOpEntry(call->op_);
  if (!entry || !entry->GetPointwiseValidityArgs().count(index) ||
      entry->GetExecutionMemoryAccessEvidence() != ir::ExecutionMemoryAccessEvidence::Functional)
    return false;
  const auto dst = As<ir::TileType>(call->GetType());
  return dst && src->dtype_ == dst->dtype_ && AreExprVectorsEqual(src->shape_, dst->shape_) &&
         AreExprVectorsEqual(GetValidShape(dst), dst->shape_) &&
         AreExprVectorsEqual(GetValidShape(src), src->shape_);
}

// TFillPad.hpp copies each valid source row before padding. This is the
// out-of-place form only. The caller must still check full validity.
bool IsRowCopy(const CallPtr& call) {
  if (!IsOp(call, "tile.fillpad") || call->args_.size() != 1) return false;
  const auto src = As<ir::TileType>(call->args_[0]->GetType());
  const auto dst = As<ir::TileType>(call->GetType());
  return src && dst && src->shape_.size() == 2 && src->dtype_ == dst->dtype_ &&
         AreExprVectorsEqual(src->shape_, dst->shape_) &&
         AreExprVectorsEqual(GetValidShape(dst), dst->shape_);
}

// TCvt.hpp, TCVT_IMPL: direct floating conversions consume src and define
// dst over the destination valid rectangle. Exclude scratch-based variants.
bool IsDirectFloatConversion(const CallPtr& call) {
  if (!IsOp(call, "tile.cast") || call->args_.size() != 1) return false;
  const auto src = As<ir::TileType>(call->args_[0]->GetType());
  const auto dst = As<ir::TileType>(call->GetType());
  if (!src || !dst || !AreExprVectorsEqual(src->shape_, dst->shape_) ||
      !AreExprVectorsEqual(GetValidShape(src), src->shape_) ||
      !AreExprVectorsEqual(GetValidShape(dst), dst->shape_)) {
    return false;
  }
  const auto narrow = [](DataType t) { return t == DataType::FP16 || t == DataType::BF16; };
  return (src->dtype_ == DataType::FP32 && narrow(dst->dtype_)) ||
         (dst->dtype_ == DataType::FP32 && narrow(src->dtype_));
}

bool IsA2A3VecStoreDtype(DataType dtype) {
  return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32 ||
         dtype == DataType::INT8 || dtype == DataType::UINT8 || dtype == DataType::INT16 ||
         dtype == DataType::UINT16 || dtype == DataType::INT32 || dtype == DataType::UINT32 ||
         dtype == DataType::INT64 || dtype == DataType::UINT64;
}

bool IsExactVectorFill(const CallPtr& call, const TileTypePtr& tile) {
  if (call->args_.size() != 2) {
    return false;
  }
  // A2/A3 TEXPANDS writes the complete valid rectangle of these native
  // types. The caller still has to establish that it fills the allocation.
  if (tile->dtype_ != DataType::FP16 && tile->dtype_ != DataType::FP32 && tile->dtype_ != DataType::INT16 &&
      tile->dtype_ != DataType::INT32 && tile->dtype_ != DataType::BF16) {
    return false;
  }
  const auto shape = As<MakeTuple>(call->args_[0]);
  return shape && AreExprVectorsEqual(shape->elements_, tile->shape_) &&
         (As<ConstInt>(call->args_[1]) || As<ConstFloat>(call->args_[1])) &&
         call->GetKwarg<DataType>("dtype", DataType{}) == tile->dtype_;
}

DenseTransform DescribeDenseTransform(const CallPtr& call) {
  if (IsDirectFloatConversion(call)) return DenseTransform::SkipsInvalidRectangle;
  if ((!IsOp(call, "tile.adds") && !IsOp(call, "tile.muls")) || call->args_.size() != 2 ||
      !call->kwargs_.empty()) {
    return DenseTransform::None;
  }
  const auto input = As<ir::TileType>(call->args_[0]->GetType());
  const auto scalar = As<ir::ScalarType>(call->args_[1]->GetType());
  const auto output = As<ir::TileType>(call->GetType());
  // The Tile emitter lowers these FP32 signatures to one TADDS/TMULS, with
  // no scratch or old-destination read. In PTO-ISA 01439aa71 TAddS.hpp and
  // TMulS.hpp require matching, nonempty valid rectangles. This is static
  // geometry only. The directional proof also checks the live descriptors.
  if (!input || !scalar || !output || input->dtype_ != DataType::FP32 || scalar->dtype_ != input->dtype_ ||
      output->dtype_ != input->dtype_ || !AreExprVectorsEqual(input->shape_, output->shape_) ||
      !AreExprVectorsEqual(GetValidShape(input), input->shape_) ||
      !AreExprVectorsEqual(GetValidShape(output), output->shape_)) {
    return DenseTransform::None;
  }
  // TADDS guards the instruction. TMULS asserts its validity precondition.
  return IsOp(call, "tile.adds") ? DenseTransform::SkipsInvalidRectangle
                                 : DenseTransform::RequiresValidRectangle;
}

bool OrdinaryLoad(const CallPtr& call, const TileTypePtr& tile) {
  if (call->args_.size() < 3 || call->args_.size() > 4) return false;
  const auto offsets = As<MakeTuple>(call->args_[1]);
  if (!offsets) return false;
  const auto gm = AsTensorTypeLike(call->args_[0]->GetType());
  const auto shape = As<MakeTuple>(call->args_[2]);
  const auto valid = call->args_.size() == 4 ? As<MakeTuple>(call->args_[3]) : shape;
  return IsOrdinaryNdTensor(gm) && gm->dtype_ == tile->dtype_ &&
         offsets->elements_.size() == gm->shape_.size() && shape &&
         shape->elements_.size() == gm->shape_.size() && valid &&
         AreExprVectorsEqual(valid->elements_, shape->elements_) &&
         MatchesFlattenedNdShape(shape->elements_, tile->shape_);
}

}  // namespace

TileAccessRule QualifyTileAccess(const AscendTargetSpec* target, const CallPtr& call, TileOperand operand,
                                 const TileTypePtr& tile, std::optional<PipeType> pipe) {
  TileAccessRule rule;
  if (!call || !tile) return rule;
  if (pipe == PipeType::V && target && target->toolchain.pto_target_arch == "a2a3") {
    if (operand.position == OperandPosition::Argument && operand.index == 1) {
      QualifyRowScratch(call, rule);
    }
    if (operand.index == 0) rule.transform = DescribeDenseTransform(call);
    if (operand.position == OperandPosition::Result && operand.phase == AccessKind::Write &&
        operand.index == 0 && IsPlainRowReduction(call)) {
      // A2/A3 TRowReduceOps.hpp writes one value per valid row with
      // destination repeat stride TileDataOut::Cols. Only a single column
      // gives a packed output. The caller must prove live input validity.
      const auto input = As<ir::TileType>(call->args_[0]->GetType());
      rule.packed_row_result = input->dtype_ == tile->dtype_ && tile->shape_.size() == 2 &&
                               GetConstantDimension(tile->shape_[1]) == 1 &&
                               AreExprsEqual(input->shape_[0], tile->shape_[0]) &&
                               AreExprVectorsEqual(GetValidShape(input), input->shape_) &&
                               AreExprVectorsEqual(GetValidShape(tile), tile->shape_);
    }
    if (operand.position == OperandPosition::Argument && operand.phase == AccessKind::Read) {
      rule.dense_vector_read = (operand.index == 0 && (rule.transform != DenseTransform::None ||
                                                       IsPlainRowReduction(call) || IsRowCopy(call))) ||
                               IsDensePointwiseInput(call, operand.index, tile);
    }
  }
  if (operand.index != 0) return rule;
  const bool result = operand.position == OperandPosition::Result && operand.phase == AccessKind::Write;
  if (result && IsOp(call, "tile.load")) {
    rule.ordinary_dma = pipe == PipeType::MTE2 && OrdinaryLoad(call, tile);
    return rule;
  }
  const bool store = operand.position == OperandPosition::Argument && operand.phase == AccessKind::Read &&
                     IsOp(call, "tile.store");
  if (!store && !(result && IsOp(call, "tile.full"))) return rule;
  rule.rows = target && target->toolchain.pto_target_arch == "a2a3" ? TileRowSupport::Eligible
                                                                    : TileRowSupport::UnsupportedTarget;
  if (!store) {
    rule.literal_fill = target && target->toolchain.has_dense_vec_write_contract && pipe == PipeType::V &&
                        IsExactVectorFill(call, tile);
    return rule;
  }
  if (call->args_.size() != 3 || pipe != PipeType::MTE3 || !IsOrdinaryStoreControl(call) ||
      GetIntKwarg(call->kwargs_, "atomic", 0) != 0) {
    if (rule.rows == TileRowSupport::Eligible) rule.rows = TileRowSupport::UnsupportedSignature;
    return rule;
  }
  if (rule.rows == TileRowSupport::Eligible && !IsA2A3VecStoreDtype(tile->dtype_)) {
    rule.rows = TileRowSupport::UnsupportedDtype;
  }
  const auto offsets = As<MakeTuple>(call->args_[1]);
  const auto gm = AsTensorTypeLike(call->args_[2]->GetType());
  rule.ordinary_dma = offsets && offsets->elements_.size() == 2 && IsOrdinaryNdTensor(gm) &&
                      gm->dtype_ == tile->dtype_ && gm->shape_.size() == 2;
  return rule;
}

}  // namespace pypto::backend
