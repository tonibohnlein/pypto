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

#ifndef PYPTO_SRC_BACKEND_ASCEND_LAYOUT_POINTWISE_H_
#define PYPTO_SRC_BACKEND_ASCEND_LAYOUT_POINTWISE_H_

#include <optional>

#include "src/backend/ascend/layout_pricing.h"

namespace pypto::backend {

/// A single-input copy using the same bounded register traversal as the arithmetic writer.
[[nodiscard]] std::optional<layout::Work> DescribeA5RegisterNzCopy(
    const Backend& backend, const ir::TileTypePtr& source, const ir::TileTypePtr& destination,
    const VecNzGeometry& geometry, const ir::Span& span, const A5VectorRates& rates);

/// A linear DN coefficient tile with no extra pitch or origin.
[[nodiscard]] bool IsDenseRowCoefficient(const ir::TileTypePtr& tile);

/// Ordinary and direct implementations of pointwise arithmetic on dense Vec inputs.
[[nodiscard]] std::optional<layout::OperationDescription> DescribeA5Pointwise(
    const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& result,
    const layout::OperationFacts& facts, const A5LayoutPricing& pricing, bool defines_valid_result);

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_LAYOUT_POINTWISE_H_
