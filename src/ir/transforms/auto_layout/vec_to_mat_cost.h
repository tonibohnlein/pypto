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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_TO_MAT_COST_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_TO_MAT_COST_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/transforms/auto_layout/model.h"

namespace pypto::ir::auto_layout::detail {

/// The authored backend transfer remaining after candidate writeback is discarded.
enum class FallbackHandoffKind { Move, Insert };

struct FallbackHandoffCost {
  double cycles;
  uint64_t packed_bytes;
};

[[nodiscard]] FallbackHandoffCost PriceFallbackHandoff(const LayoutCostModel& model, const ValueNode& source,
                                                       const ValueNode& target, FallbackHandoffKind kind);

struct RhsTransposeCost {
  double cycles;
  uint64_t private_vec_bytes;
};

/// Price the exclusive RHS chain, including the ordinary mixed FIFO adapter.
[[nodiscard]] RhsTransposeCost PriceRhsTranspose(const LayoutCostModel& model, const ValueNode& source,
                                                 const ValueNode& right, RhsTransposeRoute route);

[[nodiscard]] VecToMatCost EstimateVecToMatTransfer(const LayoutCostModel& model, const ValueNode& source,
                                                    const ValueNode& target, bool split);

}  // namespace pypto::ir::auto_layout::detail

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_VEC_TO_MAT_COST_H_
