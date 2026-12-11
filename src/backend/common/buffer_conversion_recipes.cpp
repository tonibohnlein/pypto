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

#include "pypto/backend/common/buffer_conversion_recipes.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/core/any_cast.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

const std::vector<BufferConversionRecipe>& GetBufferConversionRecipes() {
  using K = BufferConversionKind;
  static const std::vector<BufferConversionRecipe> recipes = {
      {"tile.cast", "buffer.cast", "pto.tcvt", K::Cast, 1},
      {"tile.fillpad", "buffer.fillpad", "pto.tfillpad", K::FillPad, 1},
      {"tile.cmp", "buffer.cmp", "pto.tcmp", K::Compare, 2},
      {"tile.cmps", "buffer.cmps", "pto.tcmps", K::CompareScalar, 2, 1},
      {"tile.sel", "buffer.sel", "pto.tsel", K::Select, 4, -1, 3},
      {"tile.sels", "buffer.sels", "pto.tsels", K::SelectScalar, 4, 3, 2},
  };
  return recipes;
}

const BufferConversionRecipe* FindLogicalBufferConversionRecipe(const std::string& name) {
  static const auto index = [] {
    std::unordered_map<std::string, const BufferConversionRecipe*> result;
    for (const auto& recipe : GetBufferConversionRecipes()) result.emplace(recipe.logical_op, &recipe);
    return result;
  }();
  const auto found = index.find(name);
  return found == index.end() ? nullptr : found->second;
}

const BufferConversionRecipe* FindBufferConversionRecipe(const std::string& name) {
  static const auto index = [] {
    std::unordered_map<std::string, const BufferConversionRecipe*> result;
    for (const auto& recipe : GetBufferConversionRecipes()) result.emplace(recipe.buffer_op, &recipe);
    return result;
  }();
  const auto found = index.find(name);
  return found == index.end() ? nullptr : found->second;
}

// The zero-extension column path uses one contiguous FP32 row within a single
// native vector repeat. Keep multi-row partial-column encodings separate.
bool SupportsZeroFillPadColumnPrefix(const ir::BufferTypePtr& type) {
  return IsAlignedDenseVecBufferGeometry(type) && type->dtype_ == DataType::FP32 && type->shape_[0] == 1 &&
         type->shape_[1] <= 64;
}

namespace {
using K = BufferConversionKind;

bool Geometry(const ir::BufferTypePtr& a, const ir::BufferTypePtr& b) {
  return a->shape_ == b->shape_ && a->valid_shape_ == b->valid_shape_;
}

bool BfloatVecGeometry(const ir::BufferTypePtr& type) {
  return IsAlignedDenseVecBufferGeometry(type) || IsMinimumPaddedVecRowGeometry(type);
}

bool RuntimeBfloatGeometry(const ir::BufferTypePtr& source, const ir::BufferTypePtr& target) {
  if (!BfloatVecGeometry(source) || !BfloatVecGeometry(target) || source->shape_ != target->shape_)
    return false;
  const bool pair = (source->dtype_ == DataType::BF16 && target->dtype_ == DataType::FP32) ||
                    (source->dtype_ == DataType::FP32 && target->dtype_ == DataType::BF16);
  const auto columns = source->shape_[1];
  // The selected TCvt tail narrows physical row strides to uint16 before
  // block division; row-index products in the head use uint32 arithmetic.
  return pair && columns % 16 == 0 && columns <= std::numeric_limits<uint16_t>::max() &&
         static_cast<uint64_t>(source->shape_[0]) <= std::numeric_limits<uint32_t>::max() / columns;
}

bool Dynamic(const ir::BufferTypePtr& type) {
  if (!type) return false;
  for (const auto extent : type->valid_shape_)
    if (extent < 0) return true;
  return false;
}

bool MatchingRuntimeCastValid(const ir::TypePtr& a_type, const ir::TypePtr& b_type) {
  const auto a = ir::As<ir::TileType>(a_type);
  const auto b = ir::As<ir::TileType>(b_type);
  if (!a || !b) return false;
  const auto av = ir::tile_view_semantics::GetEffectiveTileView(*a);
  const auto bv = ir::tile_view_semantics::GetEffectiveTileView(*b);
  const auto& x = av.valid_shape.empty() ? a->shape_ : av.valid_shape;
  const auto& y = bv.valid_shape.empty() ? b->shape_ : bv.valid_shape;
  return x.size() == 2 && y.size() == 2 && ir::structural_equal(x[0], y[0]) &&
         ir::structural_equal(x[1], a->shape_[1]) && ir::structural_equal(y[1], b->shape_[1]);
}

bool IsNamedOrPositiveExtent(const ir::ExprPtr& extent, const ir::ExprPtr& shape) {
  if (const auto literal = ir::As<ir::ConstInt>(extent)) {
    const auto capacity = ir::As<ir::ConstInt>(shape);
    return capacity && literal->value_ > 0 && literal->value_ <= capacity->value_;
  }
  const auto scalar = ir::As<ir::ScalarType>(extent->GetType());
  return ir::AsVarLike(extent) && scalar &&
         (scalar->dtype_ == DataType::INDEX || scalar->dtype_.IsSignedInt());
}

// A predicate byte encodes eight logical columns, least-significant bit first.
// Physical predicate rows are padded to 32 bytes, independently of valid bytes.
bool Predicate(const ir::BufferTypePtr& mask, const ir::BufferTypePtr& values) {
  const auto bytes = (values->shape_[1] + 7) / 8;
  return mask->dtype_ == DataType::UINT8 &&
         mask->shape_ == std::vector<int64_t>{values->shape_[0], ((bytes + 31) / 32) * 32} &&
         mask->valid_shape_ ==
             std::vector<int64_t>{values->valid_shape_[0], (values->valid_shape_[1] + 7) / 8};
}

const char* OperandError(const BufferConversionRecipe& recipe, const std::vector<ir::BufferTypePtr>& types,
                         const std::vector<std::pair<std::string, std::any>>& kwargs) {
  if (recipe.kind == K::FillPad) {
    const auto& src = types[0];
    const auto& dst = types[1];
    // Keep both the row repeat and pitch within the native eight-bit
    // encodings. The padding duplicate's count is bounded by Vec capacity.
    constexpr int64_t kMaxRowRepeat = 255;
    constexpr int64_t kMaxStrideBlocks = 255;
    constexpr uint64_t kVecCapacityBytes = 192 * 1024;
    const auto bytes = PhysicalBufferBytes(dst);
    const bool min_pad = dst && dst->pad_ == ir::PadValue::min;
    return IsAlignedDenseVecBufferGeometry(src) && IsFullPaddedVec(dst) &&
                   IsBufferVecFillValue(dst->pad_, dst->dtype_) && src->shape_ == dst->shape_ &&
                   src->dtype_ == dst->dtype_ &&
                   (src->valid_shape_[1] == src->shape_[1] || src->valid_shape_[1] == -1 ||
                    ((min_pad || SupportsZeroFillPadColumnPrefix(src)) && src->valid_shape_[1] > 0 &&
                     src->valid_shape_[1] < src->shape_[1])) &&
                   src->shape_[0] <= kMaxRowRepeat &&
                   src->shape_[1] <= kMaxStrideBlocks * 32 / src->dtype_.GetByte() && bytes &&
                   *bytes <= kVecCapacityBytes
               ? nullptr
               : "requires aligned equal-shaped Vec buffers, qualified source columns and a full padded "
                 "destination";
  }
  const bool has_runtime_shape =
      recipe.kind == K::Cast && types.size() == 2 && (Dynamic(types[0]) || Dynamic(types[1]));
  if (has_runtime_shape && BfloatVecGeometry(types[0]) && BfloatVecGeometry(types[1]) &&
      types[0]->shape_ == types[1]->shape_) {
    const bool bfloat = (types[0]->dtype_ == DataType::BF16 && types[1]->dtype_ == DataType::FP32) ||
                        (types[0]->dtype_ == DataType::FP32 && types[1]->dtype_ == DataType::BF16);
    if (bfloat && !RuntimeBfloatGeometry(types[0], types[1]))
      return "requires runtime BF16/FP32 native uint16 row strides and uint32 element offsets";
  }
  const bool runtime_cast = has_runtime_shape && RuntimeBfloatGeometry(types[0], types[1]);
  const bool full_float_pair = recipe.kind == K::Cast && types[0] && types[1] &&
                               ((types[0]->dtype_ == DataType::FP32 && types[1]->dtype_ == DataType::BF16) ||
                                (types[0]->dtype_ == DataType::BF16 && types[1]->dtype_ == DataType::FP32));
  for (size_t i = 0; i < types.size(); ++i) {
    const bool select_padded_input =
        recipe.kind == K::Select && (i == 1 || i == 2) && IsFullPaddedVec(types[i]);
    if (!select_padded_input && static_cast<int>(i) != recipe.scalar_index &&
        !(runtime_cast ? BfloatVecGeometry(types[i])
                       : IsAlignedDenseVecBuffer(types[i]) ||
                             (recipe.kind == K::Cast && IsFullZeroPaddedVec(types[i])) ||
                             (full_float_pair &&
                              (IsFullPaddedVec(types[i]) || IsMinimumPaddedVecRowGeometry(types[i]))))) {
      return "requires aligned dense rank-2 Vec buffers with positive static valid extents";
    }
  }
  const auto& dst = types.back();
  if (recipe.kind == K::Cast) {
    const auto& src = types[0];
    const bool float_half = (src->dtype_ == DataType::FP16 && dst->dtype_ == DataType::FP32) ||
                            (src->dtype_ == DataType::FP32 && dst->dtype_ == DataType::FP16);
    const bool bfloat = (src->dtype_ == DataType::BF16 && dst->dtype_ == DataType::FP32) ||
                        (src->dtype_ == DataType::FP32 && dst->dtype_ == DataType::BF16);
    const bool fp_to_int32 =
        (src->dtype_ == DataType::FP32 || src->dtype_ == DataType::FP16) && dst->dtype_ == DataType::INT32;
    const bool int32_to_fp32 = src->dtype_ == DataType::INT32 && dst->dtype_ == DataType::FP32;
    const bool int32_to_fp16 = src->dtype_ == DataType::INT32 && dst->dtype_ == DataType::FP16;
    const bool int32_to_fp = int32_to_fp32 || int32_to_fp16;
    const int expected_saturation = static_cast<int>(ir::EmittedSaturationModeFor(dst->dtype_));
    // Preserve the existing half/single rounding contract (ceil stays unopened on float<->float).
    // A2/A3 direct FP32<->INT32 and FP16<->INT32 require no integer-narrowing scratch.
    for (const auto& [key, value] : kwargs) {
      if (key == "mode") {
        const int mode = AnyCast<int>(value, "Buffer cast mode");
        if (float_half && mode != 0 && mode != 1 && mode != 2)
          return "has unsupported conversion attributes for this dtype pair";
        if (bfloat && mode != 0 && mode != 1 && mode != 2)
          return "has unsupported conversion attributes for this dtype pair";
        if (int32_to_fp32 && mode != 0 && mode != 1 && mode != 2)
          return "has unsupported conversion attributes for this dtype pair";
        if (int32_to_fp16 && mode != 0 && mode != 1)
          return "has unsupported conversion attributes for this dtype pair";
      } else if (key == "saturation_mode") {
        const int saturation = AnyCast<int>(value, "Buffer cast saturation_mode");
        if (saturation != expected_saturation)
          return "has unsupported conversion attributes for this dtype pair";
      }
    }
    return (float_half || bfloat || fp_to_int32 || int32_to_fp) && (Geometry(src, dst) || runtime_cast)
               ? nullptr
               : "requires FP16/FP32, BF16/FP32, or FP/INT32 conversion with matching physical and valid "
                 "shapes";
  }
  if (recipe.kind == K::Compare || recipe.kind == K::CompareScalar) {
    const auto& src = types[0];
    if (src->dtype_ != DataType::FP32 || !Predicate(dst, src)) {
      return "requires FP32 inputs and a matching packed UINT8 predicate destination";
    }
    if (recipe.kind == K::Compare && (types[1]->dtype_ != src->dtype_ || !Geometry(src, types[1]))) {
      return "requires matching comparison input descriptors";
    }
    return nullptr;
  }
  const auto& src = types[1];
  const auto& scratch = types[recipe.scratch_index];
  const bool scalar = recipe.kind == K::SelectScalar;
  const auto matches_active = [&](const ir::BufferTypePtr& operand) {
    return operand->dtype_ == DataType::FP32 && operand->valid_shape_ == dst->valid_shape_;
  };
  if (dst->dtype_ != DataType::FP32 || !matches_active(src) || !Predicate(types[0], dst) ||
      (scalar && !Geometry(src, dst))) {
    return "requires matching active FP32 selection values and a packed UINT8 predicate";
  }
  if (!scalar && !matches_active(types[2])) {
    return "requires matching active selection value extents";
  }
  // Match the existing A2/A3 scratch recipes; no hidden allocation is allowed.
  const auto dtype = scalar ? DataType::FP32 : DataType::UINT32;
  const std::vector<int64_t> shape{1, scalar ? src->shape_[1] : 16};
  if (scratch->dtype_ != dtype || scratch->shape_ != shape || scratch->valid_shape_ != shape) {
    return "requires full-valid A2/A3 scratch: UINT32 [1,16] for sel or FP32 [1,C] for sels";
  }
  return nullptr;
}

bool Attributes(const BufferConversionRecipe& recipe,
                const std::vector<std::pair<std::string, std::any>>& kwargs, bool logical) {
  if (recipe.kind == K::FillPad) {
    if (kwargs.empty()) return true;
    const auto pad = std::any_cast<ir::PadValue>(&kwargs.front().second);
    return logical && kwargs.size() == 1 && kwargs.front().first == "pad_value" && pad &&
           (*pad == ir::PadValue::zero || *pad == ir::PadValue::min);
  }
  int mode = 0;
  int saturation = 0;
  int comparison = -1;
  for (const auto& [key, value] : kwargs) {
    if (recipe.kind == K::Cast && key == "target_type" && logical) continue;
    if (value.type() != typeid(int)) return false;
    const int integer = AnyCast<int>(value, "Buffer conversion attribute");
    if (recipe.kind == K::Cast && key == "mode") {
      mode = integer;
    } else if (recipe.kind == K::Cast && key == "saturation_mode") {
      saturation = integer;
    } else if ((recipe.kind == K::Compare || recipe.kind == K::CompareScalar) && key == "cmp_type") {
      comparison = integer;
    } else {
      return false;
    }
  }
  // OperandError further qualifies rounding and saturation mode by dtype. Other
  // rounding/saturation modes and scratch-backed integer narrowing keep their
  // existing Tile path.
  if (recipe.kind == K::Cast) return mode >= 0 && mode <= 5 && ir::IsValidSaturationMode(saturation);
  if (recipe.kind == K::Compare || recipe.kind == K::CompareScalar) return comparison >= 0 && comparison < 6;
  return true;
}

bool Scalar(const ir::ExprPtr& arg, bool logical) {
  const auto scalar = ir::As<ir::ScalarType>(arg->GetType());
  if (!scalar) return false;
  const auto dtype = scalar->dtype_;
  return dtype == DataType::FP32 || (logical && (dtype == DataType::FP16 || dtype == DataType::BF16 ||
                                                 dtype.IsSignedInt() || dtype == DataType::INDEX));
}
}  // namespace

bool SupportsLogicalBufferConversion(const BufferConversionRecipe& recipe, const ir::CallPtr& call) {
  if (call->args_.size() != recipe.input_count || !Attributes(recipe, call->kwargs_, true)) return false;
  if (recipe.kind == K::FillPad) {
    const auto tile = ir::As<ir::TileType>(call->args_[0]->GetType());
    if (!tile || tile->shape_.size() != 2) return false;
    const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
    const auto& valid = view.valid_shape.empty() ? tile->shape_ : view.valid_shape;
    if (valid.size() != 2) return false;
    const auto target = StaticLogicalBufferDescriptor(call->GetType(), true);
    const auto pad = call->GetKwarg<ir::PadValue>("pad_value", ir::PadValue::zero);
    if (!target || target->pad_ != pad) return false;
    if (pad == ir::PadValue::min) {
      if (ir::As<ir::ConstInt>(valid[0]) && ir::As<ir::ConstInt>(valid[1])) {
        return OperandError(recipe, {StaticLogicalBufferDescriptor(tile), target}, {}) == nullptr;
      }
      // TFillPad handles both runtime extents in the same native copy/tail
      // loop. Selection and explicit Buffer validation prove positivity and
      // capacity of each active extent at its use.
      return IsNamedOrPositiveExtent(valid[0], tile->shape_[0]) &&
             IsNamedOrPositiveExtent(valid[1], tile->shape_[1]) &&
             OperandError(recipe, {PhysicalLogicalVecDescriptor(tile), target}, {}) == nullptr;
    }
    const auto source = PhysicalLogicalVecDescriptor(tile);
    const auto cols = ir::As<ir::ConstInt>(valid[1]);
    const bool column_prefix =
        SupportsZeroFillPadColumnPrefix(source) && ir::structural_equal(valid[0], tile->shape_[0]) &&
        (IsNamedOrPositiveExtent(valid[1], tile->shape_[1]) || (cols && cols->value_ == 0));
    return (ir::structural_equal(valid[1], tile->shape_[1]) || column_prefix) &&
           (ir::AsVarLike(valid[0]) || ir::As<ir::ConstInt>(valid[0])) &&
           OperandError(recipe, {source, target}, {}) == nullptr;
  }
  const bool permit_zero_pad = recipe.kind == K::Cast;
  std::vector<ir::BufferTypePtr> types;
  for (size_t i = 0; i < call->args_.size(); ++i) {
    if (static_cast<int>(i) == recipe.scalar_index) {
      if (!Scalar(call->args_[i], true)) return false;
      types.push_back(nullptr);
    } else {
      const bool allow_padding = permit_zero_pad || (recipe.kind == K::Select && (i == 1 || i == 2));
      types.push_back(StaticLogicalBufferDescriptor(call->args_[i]->GetType(), allow_padding));
    }
  }
  types.push_back(StaticLogicalBufferDescriptor(call->GetType(), permit_zero_pad));
  if (OperandError(recipe, types, call->kwargs_) == nullptr) return true;
  if (recipe.kind != K::Cast || !MatchingRuntimeCastValid(call->args_[0]->GetType(), call->GetType()))
    return false;
  types = {PhysicalLogicalVecDescriptor(call->args_[0]->GetType(), /*allow_full_pad=*/false,
                                        /*allow_row_prefix_pad=*/true),
           PhysicalLogicalVecDescriptor(call->GetType(), /*allow_full_pad=*/false,
                                        /*allow_row_prefix_pad=*/true)};
  return RuntimeBfloatGeometry(types[0], types[1]) && OperandError(recipe, types, call->kwargs_) == nullptr;
}

const char* SelectBufferNativeOperation(const ir::CallPtr& call, bool any_data_subview) {
  const auto& src0 = call->args_[1]->GetType();
  const auto& src1 = call->args_[2]->GetType();
  const auto& dst = call->args_[4]->GetType();
  return SelectNativeOperation(ir::structural_equal(src0, dst) && ir::structural_equal(src1, dst),
                               any_data_subview);
}

void ValidateBufferConversionOperands(const BufferConversionRecipe& recipe,
                                      const std::vector<ir::ExprPtr>& args,
                                      const std::vector<std::pair<std::string, std::any>>& kwargs) {
  CHECK(args.size() == recipe.input_count + 1)
      << recipe.buffer_op << " requires explicit inputs and destination";
  CHECK(Attributes(recipe, kwargs, false)) << recipe.buffer_op << " has unsupported conversion attributes";
  std::vector<ir::BufferTypePtr> types;
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << recipe.buffer_op << " operands must not be null";
    if (static_cast<int>(i) == recipe.scalar_index) {
      CHECK(Scalar(args[i], false)) << recipe.buffer_op << " requires an FP32 scalar";
      types.push_back(nullptr);
    } else {
      types.push_back(ir::As<ir::BufferType>(args[i]->GetType()));
    }
  }
  const auto* error = OperandError(recipe, types, kwargs);
  CHECK(!error) << recipe.buffer_op << " " << error;
}

std::vector<BufferConversionAliasPair> BufferConversionAliasPairs(const BufferConversionRecipe& recipe) {
  const size_t dst = recipe.input_count;
  std::vector<BufferConversionAliasPair> pairs;
  for (size_t i = 0; i < dst; ++i) {
    if (static_cast<int>(i) == recipe.scalar_index) continue;
    const bool value =
        (recipe.kind == K::Select && (i == 1 || i == 2)) || (recipe.kind == K::SelectScalar && i == 1);
    pairs.push_back({i, dst, value});
    if (recipe.scratch_index >= 0 && static_cast<int>(i) != recipe.scratch_index) {
      pairs.push_back({i, static_cast<size_t>(recipe.scratch_index), false});
    }
  }
  return pairs;
}

}  // namespace pypto::backend
