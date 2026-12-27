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
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

enum class ProofResult;

enum class AccessFailure { None, Undeclared, NonElementResult, Effects, IncompatibleCall };

enum class Index { Row, Column, Zero };
using Projection = std::array<Index, 2>;
inline constexpr Projection kRowCoefficient{Index::Row, Index::Zero};

struct PointwiseSiteAccess {
  std::optional<ObjectKind> scalar_op;
  // Original argument slots. Scalars and workspace have no element projection.
  std::vector<std::optional<Projection>> inputs;
  std::vector<size_t> workspace = {};
};

struct TransferSiteAccess {};  ///< Preserves logical indices and element values.
struct AxisSwapSiteAccess {
  std::optional<size_t> temporary;
  bool view_allowed;
  std::array<size_t, 2> axes;
};
struct StoreSiteAccess {
  TensorLayout layout;
  std::array<int64_t, 2> destination;
  std::array<int64_t, 2> offsets;
  std::array<int64_t, 2> extents;
  std::array<int64_t, 2> strides;
};
struct LoadSiteAccess {
  size_t source_slot;
  VarPtr source;
  TensorLayout layout;
  std::vector<ExprPtr> source_shape;
  std::vector<ExprPtr> offsets;
  std::vector<ExprPtr> shape;
  std::vector<ExprPtr> valid;
  std::vector<ExprPtr> strides;
  std::optional<MemorySpace> destination_space;
  TileView destination_layout;
  std::optional<int> cache;
  bool clamp;
  // The source's current GM version is proved separately in storage analysis.
  bool independently_bounded;
};

struct ReductionSiteAccess {
  size_t input;
  size_t axis;
  std::optional<size_t> scratch;
};

struct ContractionSiteAccess : ContractionAccess {
  ExprPtr extent;
};

using SiteAccess = std::variant<PointwiseSiteAccess, TransferSiteAccess, AxisSwapSiteAccess, StoreSiteAccess,
                                LoadSiteAccess, ReductionSiteAccess, ContractionSiteAccess>;

inline bool ReadsDataArgument(const SiteAccess& access, size_t slot) {
  if (const auto* pointwise = std::get_if<PointwiseSiteAccess>(&access)) {
    return slot < pointwise->inputs.size() && pointwise->inputs[slot].has_value();
  }
  if (std::holds_alternative<LoadSiteAccess>(access)) return false;  // The GM handle is not a Tile port.
  if (const auto* reduction = std::get_if<ReductionSiteAccess>(&access)) return slot == reduction->input;
  if (const auto* contraction = std::get_if<ContractionSiteAccess>(&access)) {
    return slot == contraction->left || slot == contraction->right ||
           slot == contraction->accumulator || slot == contraction->bias ||
           (contraction->scales && (slot == (*contraction->scales)[0] || slot == (*contraction->scales)[1]));
  }
  return slot == 0;
}

/// Normalize and validate a pair of distinct constant axes.
std::optional<std::array<size_t, 2>> ResolveAxisSwap(const ExprPtr& first, const ExprPtr& second,
                                                     size_t rank);

/// Find temporary storage outside the logical data ports.
std::optional<size_t> AccessTemporary(const SiteAccess& access);

/// Prove a typed metadata view realizes the original logical access.
bool ProvesTypedView(const SiteAccess& access, const TileTypePtr& source, const TileTypePtr& result);

struct ColumnBroadcastDomain {
  size_t row_operand;
  ProofResult coverage;
};

/// A rank-2 [M, N] / [1, N] domain and whether its row covers the matrix validity.
std::optional<ColumnBroadcastDomain> GetColumnBroadcastDomain(const TileTypePtr& lhs, const TileTypePtr& rhs);

std::optional<LoadSiteAccess> ResolveLoadAccess(const Call& call, const OpRegistryEntry& entry,
                                                const TileTypePtr& result);

std::optional<SiteAccess> ResolveSiteAccess(const OpRegistryEntry& entry, const Call& call,
                                            const TileTypePtr& result, AccessFailure& failure);

/// Compare the resolved element mapping and the original workspace positions.
bool SameLogicalAccess(const SiteAccess& original, const SiteAccess& rebound);

/// Prove the ordered inputs cover the actual result descriptor.
std::optional<PointwiseSiteAccess> ResolvePointwiseAccess(const PointwiseAccess& access, const Call& call,
                                                          const TileTypePtr& result);

bool IsElementTile(const TileTypePtr& type);

}  // namespace pypto::ir

#endif  // PYPTO_IR_LAYOUT_ACCESS_H_
