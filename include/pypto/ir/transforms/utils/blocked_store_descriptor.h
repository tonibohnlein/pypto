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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_BLOCKED_STORE_DESCRIPTOR_H_
#define PYPTO_IR_TRANSFORMS_UTILS_BLOCKED_STORE_DESCRIPTOR_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

enum class BlockedStoreLayout { NC1HWC0, NZ };

// One native transfer writes run_count disjoint channel blocks. All byte
// coordinates are relative to the same tensor descriptor, not absolute GM.
struct BlockedStoreRuns {
  ExprPtr channel_start;
  int64_t within_block_start_bytes;
  int64_t run_count;
  int64_t run_width_bytes;
};

struct BlockedStoreDescriptor {
  BlockedStoreLayout layout;
  std::array<int64_t, 5> shape, extents;
  std::array<ExprPtr, 5> offsets;
  int64_t source_rows, source_columns, c0;
  BlockedStoreRuns gm;
};

// Static full-valid Acc and rank-five packed GM geometry. The C1 offset may
// be symbolic; callers must separately prove every window fits at its use cut.
// Unknown/unsupported forms return no descriptor, never a guessed footprint.
inline std::optional<BlockedStoreDescriptor> DescribeBlockedStore(const BufferTypePtr& source,
                                                                  const TensorTypePtr& destination,
                                                                  const MakeTuplePtr& offsets,
                                                                  const MakeTuplePtr& extents) {
  if (!source || !destination || !offsets || !extents || source->memory_space_ != MemorySpace::Acc ||
      source->shape_.size() != 2 || source->valid_shape_ != source->shape_ ||
      source->blayout_ != TileLayout::col_major || source->slayout_ != TileLayout::row_major ||
      source->fractal_ != 1024 || source->compact_ != CompactMode::null || source->pad_ != PadValue::null ||
      destination->shape_.size() != 5 || offsets->elements_.size() != 5 || extents->elements_.size() != 5)
    return std::nullopt;
  const auto layout = tensor_view_semantics::GetTensorLayout(*destination);
  if (layout != TensorLayout::NC1HWC0 && layout != TensorLayout::NZ) return std::nullopt;
  if (destination->tensor_view_ && destination->tensor_view_->pad != PadValue::null) return std::nullopt;
  if (destination->dtype_.GetBit() <= 0 || destination->dtype_.GetBit() % 8) return std::nullopt;
  BlockedStoreDescriptor out{};
  out.layout = layout == TensorLayout::NZ ? BlockedStoreLayout::NZ : BlockedStoreLayout::NC1HWC0;
  out.source_rows = source->shape_[0];
  out.source_columns = source->shape_[1];
  if (out.source_rows <= 0 || out.source_rows > 65535 || out.source_rows % 16 || out.source_columns <= 0 ||
      out.source_columns > 4095 || out.source_columns % 16)
    return std::nullopt;
  std::array<int64_t, 5> fixed_offsets{};
  for (size_t i = 0; i < 5; ++i) {
    const auto dim = As<ConstInt>(destination->shape_[i]);
    const auto size = As<ConstInt>(extents->elements_[i]);
    const auto offset = As<ConstInt>(offsets->elements_[i]);
    const auto type = offsets->elements_[i] ? As<ScalarType>(offsets->elements_[i]->GetType()) : nullptr;
    if (!dim || !size || !type || (!type->dtype_.IsInt() && type->dtype_ != DataType::INDEX) ||
        dim->value_ <= 0 || size->value_ <= 0 || size->value_ > dim->value_ || (i != 1 && !offset) ||
        (offset && (offset->value_ < 0 || offset->value_ > dim->value_ - size->value_)))
      return std::nullopt;
    out.shape[i] = dim->value_;
    out.extents[i] = size->value_;
    out.offsets[i] = offsets->elements_[i];
    fixed_offsets[i] = offset ? offset->value_ : 0;
    if (destination->tensor_view_ && !destination->tensor_view_->valid_shape.empty()) {
      const auto& valid = destination->tensor_view_->valid_shape;
      if (valid.size() != 5) return std::nullopt;
      const auto valid_dim = As<ConstInt>(valid[i]);
      if (!valid_dim || valid_dim->value_ != dim->value_) return std::nullopt;
    }
  }
  if (out.extents[0] != 1 || fixed_offsets[4] != 0) return std::nullopt;
  out.c0 = out.shape[4];
  if (destination->tensor_view_ && destination->tensor_view_->c0 && *destination->tensor_view_->c0 != out.c0)
    return std::nullopt;
  if (out.extents[4] != out.c0) return std::nullopt;
  if (out.layout == BlockedStoreLayout::NZ) {
    if (source->dtype_ != DataType::FP32 || destination->dtype_ != DataType::FP32 || out.c0 != 8 ||
        out.shape[3] != 16 || out.extents[3] != 16 || fixed_offsets[3] != 0 || fixed_offsets[2] != 0 ||
        out.extents[2] != out.shape[2] || __int128(out.extents[2]) * 16 != out.source_rows ||
        __int128(out.extents[1]) * out.c0 != out.source_columns)
      return std::nullopt;
  } else {
    if (destination->dtype_ != DataType::FP16 && destination->dtype_ != DataType::BF16 &&
        destination->dtype_ != DataType::FP32 && destination->dtype_ != DataType::INT32)
      return std::nullopt;
    const auto expected_c0 = destination->dtype_ == DataType::INT32
                                 ? int64_t{16}
                                 : tensor_view_semantics::NzC0Elems(destination->dtype_);
    if (out.c0 != expected_c0 || __int128(out.extents[2]) * out.extents[3] != out.source_rows ||
        __int128(out.extents[1]) * out.c0 != out.source_columns ||
        (out.extents[2] > 1 && (out.extents[3] != out.shape[3] || fixed_offsets[3] != 0)))
      return std::nullopt;
  }
  std::array<int64_t, 5> strides{};
  strides[4] = 1;
  for (int i = 3; i >= 0; --i) {
    const auto stride = __int128(strides[i + 1]) * out.shape[i + 1];
    if (stride > std::numeric_limits<int64_t>::max()) return std::nullopt;
    strides[i] = static_cast<int64_t>(stride);
  }
  if (destination->tensor_view_ && !destination->tensor_view_->stride.empty()) {
    const auto& declared_strides = destination->tensor_view_->stride;
    if (declared_strides.size() != 5) return std::nullopt;
    for (size_t i = 0; i < 5; ++i) {
      const auto stride = As<ConstInt>(declared_strides[i]);
      if (!stride || stride->value_ != strides[i]) return std::nullopt;
    }
  }
  const auto bytes = destination->dtype_.GetBit() / 8;
  // Bound the entire tensor in bytes before computing the window. This also bounds every legal last run
  // endpoint.
  const auto maximum = std::numeric_limits<int64_t>::max();
  if (strides[0] > maximum / out.shape[0]) return std::nullopt;
  const auto elements = strides[0] * out.shape[0];
  if (bytes <= 0 || elements > maximum / bytes) return std::nullopt;
  const __int128 inner =
      (__int128(fixed_offsets[2]) * strides[2] + __int128(fixed_offsets[3]) * strides[3]) * bytes;
  const __int128 width = __int128(out.extents[2]) * out.extents[3] * out.c0 * bytes;
  out.gm = {out.offsets[1], static_cast<int64_t>(inner), out.extents[1], static_cast<int64_t>(width)};
  return out;
}

inline std::optional<BlockedStoreDescriptor> DescribeBlockedStore(const TileTypePtr& source,
                                                                  const TensorTypePtr& destination,
                                                                  const MakeTuplePtr& offsets,
                                                                  const MakeTuplePtr& extents) {
  if (!source || source->GetMemorySpace() != MemorySpace::Acc || source->shape_.size() != 2)
    return std::nullopt;
  const auto view = tile_view_semantics::GetEffectiveTileView(*source);
  const auto& valid = view.valid_shape.empty() ? source->shape_ : view.valid_shape;
  if (valid.size() != 2) return std::nullopt;
  std::vector<int64_t> shape, active;
  for (size_t i = 0; i < 2; ++i) {
    const auto dimension = As<ConstInt>(source->shape_[i]);
    const auto extent = As<ConstInt>(valid[i]);
    if (!dimension || !extent) return std::nullopt;
    shape.push_back(dimension->value_);
    active.push_back(extent->value_);
  }
  const auto buffer =
      std::make_shared<BufferType>(shape, source->dtype_, MemorySpace::Acc, active, view.blayout,
                                   view.slayout, view.fractal, view.pad, view.compact);
  return DescribeBlockedStore(buffer, destination, offsets, extents);
}

inline bool BlockedStoreOffsetsInBounds(const BlockedStoreDescriptor& descriptor,
                                        const scalar_offset_facts::ScalarOffsetFacts& facts) {
  for (size_t axis = 0; axis < 5; ++axis) {
    const auto extent =
        std::make_shared<ConstInt>(descriptor.extents[axis], DataType::INDEX, Span::unknown());
    const auto parent = std::make_shared<ConstInt>(descriptor.shape[axis], DataType::INDEX, Span::unknown());
    if (!scalar_offset_facts::IsProvableWindowWithin(descriptor.offsets[axis], extent, parent, facts))
      return false;
  }
  return true;
}

}  // namespace pypto::ir
#endif  // PYPTO_IR_TRANSFORMS_UTILS_BLOCKED_STORE_DESCRIPTOR_H_
