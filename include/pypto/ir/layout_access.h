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

#ifndef PYPTO_IR_LAYOUT_ACCESS_H_
#define PYPTO_IR_LAYOUT_ACCESS_H_

#include <array>
#include <cstddef>
#include <optional>
#include <variant>
#include <vector>

#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

struct PointwiseAccess;

namespace auto_layout {

enum class Index { Row, Column, Zero };
using Projection = std::array<Index, 2>;

struct PointwiseSiteAccess {
  ObjectKind scalar_op;
  // Original argument slots. Scalars and workspace have no element projection.
  std::vector<std::optional<Projection>> inputs;
};

struct TransferSiteAccess {};  ///< Preserves logical indices and element values.
using SiteAccess = std::variant<PointwiseSiteAccess, TransferSiteAccess>;

inline bool ReadsDataArgument(const SiteAccess& access, size_t slot) {
  if (const auto* pointwise = std::get_if<PointwiseSiteAccess>(&access)) {
    return slot < pointwise->inputs.size() && pointwise->inputs[slot].has_value();
  }
  return slot == 0;
}

}  // namespace auto_layout

/// The operand slot of [1, N] in a rank-2 [M, N] / [1, N] broadcast.
std::optional<size_t> FindColumnBroadcastOperand(const TileTypePtr& lhs, const TileTypePtr& rhs);

/// Prove the ordered inputs cover the actual result descriptor.
std::optional<auto_layout::PointwiseSiteAccess> ResolvePointwiseAccess(const PointwiseAccess& access,
                                                                       const Call& call,
                                                                       const TileTypePtr& result);

bool IsElementTile(const TileTypePtr& type);

}  // namespace pypto::ir

#endif  // PYPTO_IR_LAYOUT_ACCESS_H_
