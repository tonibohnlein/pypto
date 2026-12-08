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

#ifndef SRC_BACKEND_ASCEND_A5_NZ_INSERT_H_
#define SRC_BACKEND_ASCEND_A5_NZ_INSERT_H_

#include <cstdint>
#include <limits>
#include <optional>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

// Qualified only for the paired planner that accounts for A5 vector read tails.
BufferNativeVariant SelectA5ResidentNativeVariant(const ir::CallPtr& call, ir::FunctionType core,
                                                  const Backend& selected);

inline bool IsA5NZInsertDescriptor(const ir::BufferTypePtr& type, ir::MemorySpace space) {
  if ((space != ir::MemorySpace::Vec && space != ir::MemorySpace::Mat) || !type ||
      type->memory_space_ != space || type->shape_.size() != 2 ||
      (type->dtype_ != DataType::FP32 && type->dtype_ != DataType::BF16))
    return false;
  const bool padded = type->compact_ == ir::CompactMode::row_plus_one;
  return type->blayout_ == ir::TileLayout::col_major && type->slayout_ == ir::TileLayout::row_major &&
         type->fractal_ == 512 && type->pad_ == ir::PadValue::null &&
         (type->compact_ == ir::CompactMode::null ||
          (padded && space == ir::MemorySpace::Vec && type->valid_shape_ == type->shape_)) &&
         type->shape_[0] > 0 && type->shape_[1] > 0 && type->shape_[0] % 16 == 0 &&
         type->shape_[1] % (32 / type->dtype_.GetByte()) == 0;
}

inline bool IsA5NDToNZ(const ir::BufferTypePtr& src, const ir::BufferTypePtr& dst) {
  return src && IsA5NZInsertDescriptor(dst, ir::MemorySpace::Vec) &&
         src->memory_space_ == ir::MemorySpace::Vec && src->dtype_ == dst->dtype_ &&
         src->blayout_ == ir::TileLayout::row_major && src->slayout_ == ir::TileLayout::none_box &&
         src->fractal_ == 512 && src->compact_ == ir::CompactMode::null && src->pad_ == ir::PadValue::null &&
         src->shape_ == dst->shape_ && src->valid_shape_ == src->shape_ && dst->valid_shape_ == dst->shape_;
}

// Each MTE3 burst copies one NZ column panel. Strides and offsets below are
// physical bytes relative to the bound handles, including any UB padding row.
struct A5NZInsertWindow {
  int64_t panels;
  int64_t bytes_per_panel;
  int64_t source_pitch;
  int64_t destination_pitch;
  int64_t destination_offset;
};

inline std::optional<A5NZInsertWindow> DescribeA5NZInsert(const ir::BufferTypePtr& src,
                                                          const ir::BufferTypePtr& dst, int64_t row,
                                                          int64_t col) {
  if (!IsA5NZInsertDescriptor(src, ir::MemorySpace::Vec) ||
      !IsA5NZInsertDescriptor(dst, ir::MemorySpace::Mat) || src->dtype_ != dst->dtype_ ||
      dst->valid_shape_ != dst->shape_)
    return std::nullopt;
  const auto rows = src->valid_shape_[0], cols = src->valid_shape_[1];
  if (rows == 0 || cols == 0) return A5NZInsertWindow{};
  constexpr auto max = std::numeric_limits<uint16_t>::max();
  const int64_t c0 = 32 / src->dtype_.GetByte();
  if (rows < 0 || cols < 0 || cols % c0 || cols / c0 > kMaxA5NZInsertPanels || src->shape_[0] > max ||
      dst->shape_[0] > max || cols > max || row < 0 || col < 0 || row > max || col > max || col % c0 ||
      row > dst->shape_[0] - rows || col > dst->shape_[1] - cols)
    return std::nullopt;
  const int64_t dst_elements = (col / c0 * dst->shape_[0] + row) * c0;
  if (dst_elements > std::numeric_limits<uint32_t>::max()) return std::nullopt;
  const int64_t source_rows = src->shape_[0] + (src->compact_ == ir::CompactMode::row_plus_one);
  return A5NZInsertWindow{cols / c0, rows * 32, source_rows * 32, dst->shape_[0] * 32,
                          dst_elements * static_cast<int64_t>(src->dtype_.GetByte())};
}

inline std::optional<A5NZInsertWindow> A5NZInsertOperands(const ir::CallPtr& call) {
  if (!call || call->args_.size() != 4) return std::nullopt;
  const auto row = ir::As<ir::ConstInt>(call->args_[1]);
  const auto col = ir::As<ir::ConstInt>(call->args_[2]);
  if (!row || !col) return std::nullopt;
  return DescribeA5NZInsert(ir::As<ir::BufferType>(call->args_[0]->GetType()),
                            ir::As<ir::BufferType>(call->args_[3]->GetType()), row->value_, col->value_);
}

}  // namespace pypto::backend

#endif  // SRC_BACKEND_ASCEND_A5_NZ_INSERT_H_
