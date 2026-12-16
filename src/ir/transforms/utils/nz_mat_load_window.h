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

#ifndef SRC_IR_TRANSFORMS_UTILS_NZ_MAT_LOAD_WINDOW_H_
#define SRC_IR_TRANSFORMS_UTILS_NZ_MAT_LOAD_WINDOW_H_

#include <cstddef>
#include <cstdint>
#include <optional>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

// Normalize the partition used by PTOAS, including already-blocked inputs
// when AutoLayout follows an earlier BlockNzTensorViews pass.
inline std::optional<backend::NzMatLoadWindow> NzLoadWindow(const TensorTypePtr& tensor,
                                                            const MakeTuplePtr& part) {
  if (!tensor || !part || part->elements_.size() != tensor->shape_.size() || tensor->shape_.size() < 2) {
    return std::nullopt;
  }
  const size_t rank = tensor->shape_.size();
  const bool blocked = tensor_view_semantics::IsNzBlocked(*tensor);
  if (blocked && rank != tensor_view_semantics::kNzBlockedRank) return std::nullopt;
  const size_t row_axis = blocked ? 2 : rank - 2;
  const size_t col_axis = blocked ? 1 : rank - 1;
  const auto parent = As<ConstInt>(tensor->shape_[row_axis]);
  const auto rows = As<ConstInt>(part->elements_[row_axis]);
  const auto cols = As<ConstInt>(part->elements_[col_axis]);
  const auto bits = tensor->dtype_.GetBit();
  if (bits < 8 || tensor_view_semantics::kNzC0SizeBit % bits != 0) return std::nullopt;
  const auto c0 = blocked ? 1 : tensor_view_semantics::NzC0Elems(tensor->dtype_);
  if (!parent || !cols || cols->value_ <= 0 || cols->value_ % c0 != 0) return std::nullopt;
  const int scale = blocked ? tensor_view_semantics::kNzFractalRow : 1;
  if (parent->value_ < 1 || parent->value_ > INT64_MAX / scale ||
      (rows && (rows->value_ < 0 || rows->value_ > parent->value_))) {
    return std::nullopt;
  }
  return backend::NzMatLoadWindow{parent->value_ * scale, rows ? rows->value_ * scale : 0, cols->value_ / c0};
}

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_NZ_MAT_LOAD_WINDOW_H_
