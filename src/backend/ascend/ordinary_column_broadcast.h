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

#ifndef PYPTO_SRC_BACKEND_ASCEND_ORDINARY_COLUMN_BROADCAST_H_
#define PYPTO_SRC_BACKEND_ASCEND_ORDINARY_COLUMN_BROADCAST_H_

#include <cstddef>
#include <optional>

#include "pypto/ir/expr.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

/// A linear DN coefficient tile with no extra pitch or origin.
bool IsDenseRowCoefficient(const ir::TileTypePtr& tile);

struct ColumnInstruction {
  ir::ObjectKind scalar_op;
  const char* fused_op;
  bool can_swap;
};

[[nodiscard]] const ColumnInstruction* FindColumnInstruction(ir::ObjectKind scalar_op);

struct OrdinaryColumnBroadcast {
  size_t row_operand;
  const char* fused_op;  ///< Null for the ordered expand-then-binary lowering.
};

/// Both operands already cover the destination's same single-row domain.
bool HasMatchingColumnBinaryDomain(const ir::TileTypePtr& lhs, const ir::TileTypePtr& rhs,
                                   const ir::TileTypePtr& result);

/// Describes the ordinary binding for a proved implicit column broadcast.
std::optional<OrdinaryColumnBroadcast> DescribeOrdinaryColumnBroadcast(const ir::Call& call,
                                                                       const ir::TileTypePtr& result);

/// Describes the temporary written by the ordered expansion, if the ports already match.
ir::TileTypePtr DescribeOrderedColumnExpansion(const ir::TileTypePtr& matrix, const ir::TileTypePtr& row,
                                               const ir::TileTypePtr& result);

ir::Pass NormalizeColumnBroadcasts();
ir::Pass LowerOrderedColumnBroadcasts();

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_ORDINARY_COLUMN_BROADCAST_H_
