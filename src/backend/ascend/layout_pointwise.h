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

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "src/backend/ascend/layout_pricing.h"

namespace pypto::backend {

/// Construct the candidate invocation for analysis and diagnostics. Only changed NZ
/// argument representations are supplied, in terms of their original slots.
[[nodiscard]] ir::CallPtr BindA5PointwiseLayouts(
    const ir::CallPtr& call, const ir::TileTypePtr& result,
    const std::vector<std::pair<size_t, layout::Representation>>& nz_inputs);

/// Ordinary and direct implementations of pointwise arithmetic on Vec inputs.
/// The caller has checked addressed pointwise eligibility for this execution context.
[[nodiscard]] std::optional<layout::OperationDescription> DescribeA5Pointwise(
    const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& result,
    const layout::OperationFacts& facts, const A5LayoutPricing& pricing, bool defines_valid_result,
    std::optional<A5VectorCounts> bounded_native_work = std::nullopt, const A5OfferWorkRecorder& record = {});

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_LAYOUT_POINTWISE_H_
