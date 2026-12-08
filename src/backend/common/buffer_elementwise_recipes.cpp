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

#include "pypto/backend/common/buffer_elementwise_recipes.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/backend/common/pto_native_ops.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace backend {

const std::vector<BufferElementwiseRecipe>& GetBufferElementwiseRecipes() {
  using Kind = BufferElementwiseOperandKind;
  static const std::vector<BufferElementwiseRecipe> recipes = {
      {"tile.add",
       "buffer.add",
       GetPtoNativeOpSpec("tile.add").native_op,
       {{0}, {1}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::MatchingVec,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.mul",
       "buffer.mul",
       GetPtoNativeOpSpec("tile.mul").native_op,
       {{0}, {1}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::MatchingVec,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.sub",
       "buffer.sub",
       GetPtoNativeOpSpec("tile.sub").native_op,
       {{0}, {1}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.div",
       "buffer.div",
       GetPtoNativeOpSpec("tile.div").native_op,
       {{0}, {1}},
       BufferPrecisionKind::Div,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.maximum",
       "buffer.maximum",
       GetPtoNativeOpSpec("tile.maximum").native_op,
       {{0}, {1}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.minimum",
       "buffer.minimum",
       GetPtoNativeOpSpec("tile.minimum").native_op,
       {{0}, {1}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.abs",
       "buffer.abs",
       GetPtoNativeOpSpec("tile.abs").native_op,
       {{0}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.exp",
       "buffer.exp",
       GetPtoNativeOpSpec("tile.exp").native_op,
       {{0}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.sqrt",
       "buffer.sqrt",
       GetPtoNativeOpSpec("tile.sqrt").native_op,
       {{0}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.rsqrt",
       "buffer.rsqrt",
       "pto.trsqrt",
       {{0}},
       BufferPrecisionKind::Rsqrt,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::Disjoint,
       true,
       true},
      {"tile.rsqrt",
       "buffer.rsqrt_workspace",
       "pto.trsqrt",
       {{0}, {1, Kind::Workspace}},
       BufferPrecisionKind::Rsqrt,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::Disjoint,
       true,
       true},
      {"tile.neg",
       "buffer.neg",
       GetPtoNativeOpSpec("tile.neg").native_op,
       {{0}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.relu",
       "buffer.relu",
       GetPtoNativeOpSpec("tile.relu").native_op,
       {{0}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.log",
       "buffer.log",
       GetPtoNativeOpSpec("tile.log").native_op,
       {{0}},
       BufferPrecisionKind::Log,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.recip",
       "buffer.recip",
       GetPtoNativeOpSpec("tile.recip").native_op,
       {{0}},
       BufferPrecisionKind::Recip,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::Disjoint,
       true,
       false},
      {"tile.adds",
       "buffer.adds",
       GetPtoNativeOpSpec("tile.adds").native_op,
       {{0}, {1, Kind::ElementScalar}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.subs",
       "buffer.subs",
       GetPtoNativeOpSpec("tile.subs").native_op,
       {{0}, {1, Kind::ElementScalar}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.muls",
       "buffer.muls",
       GetPtoNativeOpSpec("tile.muls").native_op,
       {{0}, {1, Kind::ElementScalar}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.divs",
       "buffer.divs",
       GetPtoNativeOpSpec("tile.divs").native_op,
       {{0}, {1, Kind::ElementScalar}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       false},
      {"tile.maximums",
       "buffer.maximums",
       GetPtoNativeOpSpec("tile.maximums").native_op,
       {{0}, {1, Kind::ElementScalar}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.minimums",
       "buffer.minimums",
       GetPtoNativeOpSpec("tile.minimums").native_op,
       {{0}, {1, Kind::ElementScalar}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.lrelu",
       "buffer.lrelu",
       GetPtoNativeOpSpec("tile.lrelu").native_op,
       {{0}, {1, Kind::ElementScalar}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFP32,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       false},
      {"tile.full",
       "buffer.full",
       GetPtoNativeOpSpec("tile.full").native_op,
       {{1, Kind::ElementScalar}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseFillVec,
       BufferDestinationAliasPolicy::ExactOrDisjoint,
       true,
       true},
      {"tile.concat",
       "buffer.concat",
       GetPtoNativeOpSpec("tile.concat").native_op,
       {{0}, {1}},
       BufferPrecisionKind::None,
       BufferElementwiseTypePolicy::DenseConcatVec,
       BufferDestinationAliasPolicy::Disjoint,
       true,
       false},
  };
  return recipes;
}

const BufferElementwiseRecipe* FindLogicalBufferElementwiseRecipe(const std::string& name) {
  static const auto index = [] {
    std::unordered_map<std::string, const BufferElementwiseRecipe*> result;
    for (const auto& recipe : GetBufferElementwiseRecipes()) result.emplace(recipe.logical_op, &recipe);
    return result;
  }();
  auto found = index.find(name);
  return found == index.end() ? nullptr : found->second;
}

const BufferElementwiseRecipe* FindBufferElementwiseRecipe(const std::string& name) {
  static const auto index = [] {
    std::unordered_map<std::string, const BufferElementwiseRecipe*> result;
    for (const auto& recipe : GetBufferElementwiseRecipes()) result.emplace(recipe.buffer_op, &recipe);
    return result;
  }();
  auto found = index.find(name);
  return found == index.end() ? nullptr : found->second;
}

const BufferElementwiseRecipe* FindLogicalBufferElementwiseRecipe(const ir::CallPtr& call) {
  if (!call || !call->op_ || ir::As<ir::GlobalVar>(call->op_)) return nullptr;
  if (call->op_->name_ == "tile.rsqrt" && call->args_.size() == 2) {
    return FindBufferElementwiseRecipe("buffer.rsqrt_workspace");
  }
  return FindLogicalBufferElementwiseRecipe(call->op_->name_);
}

std::vector<std::string> GetBufferElementwiseRecipeNames() {
  std::vector<std::string> names;
  for (const auto& recipe : GetBufferElementwiseRecipes()) names.emplace_back(recipe.logical_op);
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  return names;
}

namespace {
bool SupportsConcatDescriptor(const ir::BufferTypePtr& type) {
  constexpr uint64_t kA2A3VecCapacity = 192 * 1024;
  if (!IsAlignedDenseVecBufferGeometry(type) || type->valid_shape_ != type->shape_ ||
      !IsDenseBufferTransferDtype(type->dtype_)) {
    return false;
  }
  // Fitting the A2/A3 UB also bounds the uint16_t burst and gap fields
  // (in 32-byte blocks) and the native per-row pointer arithmetic.
  const auto bytes = PhysicalBufferBytes(type);
  return bytes && *bytes <= kA2A3VecCapacity;
}

bool SupportsConcatGeometry(const ir::BufferTypePtr& first, const ir::BufferTypePtr& second,
                            const ir::BufferTypePtr& destination) {
  if (!SupportsConcatDescriptor(first) || !SupportsConcatDescriptor(second) ||
      !SupportsConcatDescriptor(destination)) {
    return false;
  }
  return first->dtype_ == destination->dtype_ && second->dtype_ == destination->dtype_ &&
         first->shape_[0] == destination->shape_[0] && second->shape_[0] == destination->shape_[0] &&
         first->shape_[1] + second->shape_[1] == destination->shape_[1];
}

bool SupportsElementwiseDtype(const BufferElementwiseRecipe& recipe, DataType dtype) {
  if (recipe.types == BufferElementwiseTypePolicy::DenseFP32) return dtype == DataType::FP32;
  if (recipe.types == BufferElementwiseTypePolicy::DenseFillVec) return IsDenseBufferTransferDtype(dtype);
  return dtype == DataType::FP16 || dtype == DataType::FP32 || dtype == DataType::INT32;
}

bool SupportsFullPaddedOperand(const BufferElementwiseRecipe& recipe) {
  return recipe.types == BufferElementwiseTypePolicy::MatchingVec;
}

bool MatchesFullPaddedGeometry(const ir::BufferTypePtr& a, const ir::BufferTypePtr& b) {
  // For native add/mul a materialized pad is an ordinary value when all lanes
  // are valid. Keep the full-valid and aligned row-major requirements on both
  // operands. The native instructions require identical active extents.
  const auto aligned_full = [](const ir::BufferTypePtr& type) {
    return IsFullPaddedVec(type) ||
           (IsAlignedDenseVecBufferGeometry(type) && type->valid_shape_ == type->shape_);
  };
  return aligned_full(a) && aligned_full(b) && a->shape_ == b->shape_ && a->dtype_ == b->dtype_;
}
}  // namespace

bool SupportsLogicalBufferElementwise(const BufferElementwiseRecipe& recipe, const ir::CallPtr& call) {
  // Fixed recipes must account for every logical operand, including metadata
  // such as tile.full's shape at index 0. Never silently drop an optional
  // workspace just because the basic recipe only selects its first input.
  size_t arity = 0;
  for (const auto& input : recipe.inputs) arity = std::max(arity, input.logical_index + 1);
  if (call->args_.size() != arity || !SupportsBufferElementwiseAttributes(recipe, call->kwargs_))
    return false;
  if (recipe.types == BufferElementwiseTypePolicy::DenseConcatVec) {
    return SupportsConcatGeometry(StaticLogicalBufferDescriptor(call->args_[0]->GetType()),
                                  StaticLogicalBufferDescriptor(call->args_[1]->GetType()),
                                  StaticLogicalBufferDescriptor(call->GetType()));
  }
  const auto destination = ir::As<ir::TileType>(call->GetType());
  if (!destination) return false;
  const auto dtype = destination->dtype_;
  if (!SupportsElementwiseDtype(recipe, dtype)) return false;
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*destination);
  // Column-vector descriptors are admitted only by their row recipes. Do not
  // broaden every existing arithmetic recipe when default type support grows.
  // A2/A3 TEXP derives its vector mask and strides from the full valid
  // geometry. A materialized pad value is already data in that geometry.
  const bool padded_exp =
      std::string_view(recipe.buffer_op) == "buffer.exp" &&
      (IsFullPaddedVec(destination, view) || IsMinimumPaddedVecRowPrefix(destination, view));
  const bool padded_matching = SupportsFullPaddedOperand(recipe);
  if (!IsDenseVecBufferTile(destination, view) && !padded_exp &&
      !(padded_matching && IsFullPaddedVec(destination, view)))
    return false;
  const auto& valid = view.valid_shape.empty() ? destination->shape_ : view.valid_shape;
  for (const auto& input : recipe.inputs) {
    if (input.logical_index >= call->args_.size()) return false;
    const auto type = call->args_[input.logical_index]->GetType();
    if (input.kind == BufferElementwiseOperandKind::ElementScalar) {
      const auto scalar = ir::As<ir::ScalarType>(type);
      if (!scalar) return false;
      const auto source = scalar->dtype_;
      if (!source.IsSignedInt() && source != DataType::INDEX && source != DataType::FP16 &&
          source != DataType::BF16 && source != DataType::FP32) {
        return false;
      }
    } else if (input.kind == BufferElementwiseOperandKind::Workspace) {
      const auto tile = ir::As<ir::TileType>(type);
      if (!tile || tile->dtype_ != dtype || tile->GetMemorySpace() != ir::MemorySpace::Vec) return false;
      if (tile->shape_.size() != destination->shape_.size()) return false;
      for (size_t i = 0; i < tile->shape_.size(); ++i) {
        if (!ir::structural_equal(tile->shape_[i], destination->shape_[i])) return false;
      }
      const auto workspace = StaticLogicalBufferDescriptor(type);
      const auto bytes = PhysicalBufferBytes(workspace);
      if (!IsAlignedDenseVecBufferGeometry(workspace) || !bytes || *bytes < 32) return false;
    } else {
      const auto tile = ir::As<ir::TileType>(type);
      if (!tile || tile->dtype_ != dtype || tile->GetMemorySpace() != ir::MemorySpace::Vec) return false;
      if (tile->shape_.size() != destination->shape_.size()) return false;
      for (size_t i = 0; i < tile->shape_.size(); ++i) {
        if (!ir::structural_equal(tile->shape_[i], destination->shape_[i])) return false;
      }
      const auto source_view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
      if (padded_exp && source_view != view) return false;
      if (padded_matching && (view.pad != ir::PadValue::null || source_view.pad != ir::PadValue::null) &&
          !MatchesFullPaddedGeometry(StaticLogicalBufferDescriptor(tile, /*allow_full_pad=*/true),
                                     StaticLogicalBufferDescriptor(destination, /*allow_full_pad=*/true)))
        return false;
      const auto& source_valid = source_view.valid_shape.empty() ? tile->shape_ : source_view.valid_shape;
      if (valid.size() != source_valid.size()) return false;
      for (size_t i = 0; i < valid.size(); ++i) {
        if (!ir::structural_equal(valid[i], source_valid[i])) return false;
      }
    }
  }
  return destination->GetMemorySpace() == ir::MemorySpace::Vec;
}

bool SupportsBufferElementwiseAttributes(const BufferElementwiseRecipe& recipe,
                                         const std::vector<std::pair<std::string, std::any>>& kwargs) {
  if (recipe.precision != BufferPrecisionKind::Rsqrt) return true;
  bool has_workspace = false;
  for (const auto& input : recipe.inputs) {
    has_workspace |= input.kind == BufferElementwiseOperandKind::Workspace;
  }
  bool high_precision = false;
  for (const auto& [name, value] : kwargs) {
    const auto flag = std::any_cast<bool>(&value);
    if (name != "high_precision" || !flag) return false;
    high_precision = *flag;
  }
  // The default two-operand form uses vrsqrt (`high_precision=False`).
  // The three-operand workspace form selects high-precision TRSQRT_IMPL.
  return high_precision == has_workspace;
}

void ValidateBufferElementwiseOperands(const BufferElementwiseRecipe& recipe,
                                       const std::vector<ir::ExprPtr>& args) {
  CHECK(args.size() == recipe.inputs.size() + 1)
      << recipe.buffer_op << " requires " << recipe.inputs.size() + 1 << " explicit operands, got "
      << args.size();
  if (recipe.types == BufferElementwiseTypePolicy::DenseConcatVec) {
    const auto descriptor = [](const ir::ExprPtr& operand) {
      return operand ? ir::As<ir::BufferType>(operand->GetType()) : nullptr;
    };
    CHECK(SupportsConcatGeometry(descriptor(args[0]), descriptor(args[1]), descriptor(args[2])))
        << "buffer.concat requires full-valid block-aligned dense Vec operands of one dtype and equal "
           "row count, with destination columns equal to the sum of the input columns";
    CHECK(args[0] != args[2] && args[1] != args[2]) << "buffer.concat requires a distinct destination";
    return;
  }
  CHECK(args.back()) << recipe.buffer_op << " destination must not be null";
  const auto descriptor = ir::As<ir::BufferType>(args.back()->GetType());
  CHECK(descriptor) << recipe.buffer_op << " destination must have BufferType";
  for (size_t i = 0; i < args.size(); ++i) {
    CHECK(args[i]) << recipe.buffer_op << " argument " << i << " must not be null";
    if (i < recipe.inputs.size() && recipe.inputs[i].kind == BufferElementwiseOperandKind::ElementScalar) {
      const auto scalar = ir::As<ir::ScalarType>(args[i]->GetType());
      CHECK(scalar && scalar->dtype_ == descriptor->dtype_)
          << recipe.buffer_op << " argument " << i << " requires a scalar matching the destination dtype";
      continue;
    }
    auto buffer = ir::As<ir::BufferType>(args[i]->GetType());
    CHECK(buffer) << recipe.buffer_op << " argument " << i << " must have BufferType";
    CHECK(buffer->memory_space_ == ir::MemorySpace::Vec)
        << recipe.buffer_op << " argument " << i << " must be in Vec memory";
    if (i < recipe.inputs.size() && recipe.inputs[i].kind == BufferElementwiseOperandKind::Workspace) {
      const auto bytes = PhysicalBufferBytes(buffer);
      // A2/A3 TRsqrtHighPrecision uses tmp.data() to initialize and reuse one
      // 32-byte block. Source and destination valid extents drive the computation.
      CHECK(IsAlignedDenseVecBufferGeometry(buffer) && buffer->dtype_ == descriptor->dtype_ &&
            buffer->shape_ == descriptor->shape_ && bytes && *bytes >= 32)
          << recipe.buffer_op
          << " workspace requires aligned dense Vec capacity matching destination shape and at least 32 "
             "bytes";
      CHECK(args[i] != args.back()) << recipe.buffer_op << " workspace must be distinct from destination";
      for (size_t j = 0; j < i; ++j) {
        if (recipe.inputs[j].kind != BufferElementwiseOperandKind::ElementScalar) {
          CHECK(args[i] != args[j]) << recipe.buffer_op << " workspace must be distinct from source operands";
        }
      }
      continue;
    }
    if (IsColumnVectorBufferGeometry(buffer)) {
      bool runtime = false;
      for (const auto extent : buffer->valid_shape_) runtime |= extent < 0;
      CHECK(!runtime)
          << recipe.buffer_op
          << " runtime column elementwise operands require a qualified row-major axis interpretation";
    }
    const bool padded_matching =
        SupportsFullPaddedOperand(recipe) &&
        (descriptor->pad_ != ir::PadValue::null || buffer->pad_ != ir::PadValue::null);
    const bool compatible = padded_matching ? MatchesFullPaddedGeometry(descriptor, buffer)
                                            : ir::structural_equal(descriptor, buffer);
    CHECK(compatible)
        << recipe.buffer_op
        << " requires identical physical descriptors, including valid shape, layout and padding";
  }
  if (recipe.types == BufferElementwiseTypePolicy::MatchingVec) {
    // These are the arithmetic types validated on both current targets. BF16
    // transfer support does not establish a portable native add/mul contract.
    CHECK(SupportsElementwiseDtype(recipe, descriptor->dtype_))
        << recipe.buffer_op << " currently requires FP16/FP32/INT32 arithmetic operands";
  }
  if (recipe.types == BufferElementwiseTypePolicy::DenseFP32 ||
      recipe.types == BufferElementwiseTypePolicy::DenseFillVec) {
    CHECK(SupportsElementwiseDtype(recipe, descriptor->dtype_))
        << recipe.buffer_op
        << (recipe.types == BufferElementwiseTypePolicy::DenseFP32
                ? " currently requires FP32 operands"
                : " currently requires FP16/BF16/FP32/INT32 operands");
    CHECK((descriptor->shape_.size() == 1 || descriptor->shape_.size() == 2) &&
          descriptor->blayout_ == ir::TileLayout::row_major &&
          descriptor->slayout_ == ir::TileLayout::none_box && descriptor->fractal_ == 512 &&
          (descriptor->pad_ == ir::PadValue::null ||
           (std::string_view(recipe.buffer_op) == "buffer.exp" &&
            (IsFullPaddedVec(descriptor) || IsMinimumPaddedVecRowGeometry(descriptor))) ||
           (recipe.types == BufferElementwiseTypePolicy::DenseFillVec && IsFullPaddedVec(descriptor))) &&
          descriptor->compact_ == ir::CompactMode::null)
        << recipe.buffer_op
        << " currently requires a static dense rank-1/rank-2 row-major layout; valid extents may be runtime";
  }
  if (recipe.destination_alias == BufferDestinationAliasPolicy::Disjoint) {
    for (size_t i = 0; i < recipe.inputs.size(); ++i) {
      CHECK(args[i] != args.back()) << recipe.buffer_op << " requires a distinct destination";
    }
  }
}

const char* BufferPrecisionAttributeName(BufferPrecisionKind precision) {
  switch (precision) {
    case BufferPrecisionKind::Div:
      return GetPtoNativeOpSpec("tile.div").precision_attribute;
    case BufferPrecisionKind::Log:
      return GetPtoNativeOpSpec("tile.log").precision_attribute;
    case BufferPrecisionKind::Recip:
      return GetPtoNativeOpSpec("tile.recip").precision_attribute;
    case BufferPrecisionKind::Rsqrt:
      return "rsqrt_precision";
    case BufferPrecisionKind::None:
      return nullptr;
  }
  INTERNAL_UNREACHABLE << "Internal error: invalid Buffer precision recipe";
}

}  // namespace backend
}  // namespace pypto
