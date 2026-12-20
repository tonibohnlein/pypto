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

#include "pypto/ir/layout_access.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>

#include "pypto/core/dtype.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir {

constexpr Projection kIdentity{Index::Row, Index::Column};
constexpr Projection kColumnExpansion{Index::Zero, Index::Column};

bool IsElementTile(const TileTypePtr& type) {
  // Packed carriers and MX scale tiles need their own access semantics.
  return type && type->shape_.size() == 2 &&
         (!type->tile_view_ || type->tile_view_->valid_shape.empty() ||
          type->tile_view_->valid_shape.size() == 2) &&
         !type->dtype_.IsPackedFp4() && !tile_view_semantics::IsMxScaleView(*type);
}

static bool ProvedEqual(const ExprPtr& lhs, const ExprPtr& rhs) {
  return ProveValidExtentEqual(lhs, rhs) == ProofResult::kTrue;
}

std::optional<ColumnBroadcastDomain> GetColumnBroadcastDomain(const TileTypePtr& lhs,
                                                              const TileTypePtr& rhs) {
  if (!IsElementTile(lhs) || !IsElementTile(rhs) || !ProvedEqual(lhs->shape_[1], rhs->shape_[1])) {
    return std::nullopt;
  }
  const auto one = MakeIndexConst(1, lhs->shape_[0]->span_);
  const bool lhs_row = ProvedEqual(lhs->shape_[0], one);
  const bool rhs_row = ProvedEqual(rhs->shape_[0], one);
  if (lhs_row == rhs_row) return std::nullopt;
  const auto& row = lhs_row ? lhs : rhs;
  const auto& matrix = lhs_row ? rhs : lhs;
  const auto row_valid = GetValidShape(row);
  const auto row_height = ProveValidExtentEqual(row_valid[0], one);
  const auto row_width = ProveValidExtentLessEqual(GetValidShape(matrix)[1], row_valid[1]);
  auto coverage = ProofResult::kUnknown;
  if (row_height == ProofResult::kFalse || row_width == ProofResult::kFalse) {
    coverage = ProofResult::kFalse;
  } else if (row_height == ProofResult::kTrue && row_width == ProofResult::kTrue) {
    coverage = ProofResult::kTrue;
  }
  return ColumnBroadcastDomain{lhs_row ? size_t{0} : size_t{1}, coverage};
}

std::optional<SiteAccess> ResolveSiteAccess(const OpRegistryEntry& entry, const Call& call,
                                            const TileTypePtr& result, AccessFailure& failure) {
  const auto& semantics = entry.GetLogicalAccess();
  if (!semantics) {
    failure = AccessFailure::Undeclared;
    return std::nullopt;
  }
  if (!IsElementTile(result)) {
    failure = AccessFailure::NonElementResult;
    return std::nullopt;
  }
  if (entry.GetExecutionMemoryAccessEvidence() != ExecutionMemoryAccessEvidence::Functional) {
    failure = AccessFailure::Effects;
    return std::nullopt;
  }
  failure = AccessFailure::IncompatibleCall;
  if (const auto pointwise = std::get_if<PointwiseAccess>(&*semantics)) {
    if (auto access = ResolvePointwiseAccess(*pointwise, call, result)) {
      failure = AccessFailure::None;
      return SiteAccess{*access};
    }
    return std::nullopt;
  }
  const auto* transfer = std::get_if<TransferAccess>(&*semantics);
  if (!transfer || call.args_.size() != 1 || !call.args_[0] || !transfer->preserves_elements ||
      !transfer->preserves_elements(call)) {
    return std::nullopt;
  }
  const auto source = As<TileType>(call.args_[0]->GetType());
  const auto declared = As<TileType>(call.GetType());
  if (!IsElementTile(source) || !IsElementTile(declared) || source->dtype_ != result->dtype_ ||
      declared->dtype_ != result->dtype_ || declared->memory_space_ != result->memory_space_ ||
      !ValidExtentsEqual(source->shape_, result->shape_) ||
      !ValidExtentsEqual(declared->shape_, result->shape_) ||
      !ValidExtentsEqual(GetValidShape(source), GetValidShape(result)) ||
      !ValidExtentsEqual(GetValidShape(declared), GetValidShape(result))) {
    return std::nullopt;
  }
  failure = AccessFailure::None;
  return SiteAccess{TransferSiteAccess{}};
}

std::optional<PointwiseSiteAccess> ResolvePointwiseAccess(const PointwiseAccess& access, const Call& call,
                                                          const TileTypePtr& result) {
  const auto* entry = LookupOpEntry(call.op_);
  const auto declared = As<TileType>(call.GetType());
  const bool cast = entry && IsOp(call.op_, "tile.cast");
  // Only the unchanged ordinary cast has a one-to-one element access.
  // Explicit scratch, packed layouts and compact destinations have their own
  // lowering and do not inherit this identity proof.
  const bool ordinary_cast =
      cast && call.args_.size() == 1 &&
      std::all_of(call.kwargs_.begin(), call.kwargs_.end(), [](const auto& kwarg) {
        return kwarg.first == "target_type" || kwarg.first == "mode" || kwarg.first == "saturation_mode";
      });
  if (!entry || !IsElementTile(result) || !IsElementTile(declared) ||
      (cast ? !ordinary_cast : call.args_.size() != entry->GetArgumentCount() || !call.kwargs_.empty()) ||
      !call.attrs_.empty() || declared->dtype_ != result->dtype_ ||
      (cast && call.GetKwarg<DataType>("target_type", declared->dtype_) != declared->dtype_) ||
      (declared->memory_space_ && declared->memory_space_ != result->memory_space_) ||
      !ValidExtentsEqual(declared->shape_, result->shape_) ||
      !ValidExtentsEqual(GetValidShape(declared), GetValidShape(result))) {
    return std::nullopt;
  }

  PointwiseSiteAccess resolved{access.scalar_op, {}};
  resolved.inputs.resize(call.args_.size());
  std::vector<size_t> data;
  for (size_t slot = 0; slot < call.args_.size(); ++slot) {
    const auto& arg = call.args_[slot];
    if (!arg) return std::nullopt;
    const auto& type = arg->GetType();
    const bool scalar =
        std::find(access.scalar_args.begin(), access.scalar_args.end(), slot) != access.scalar_args.end();
    const bool workspace = entry->IsWorkspaceArg(slot);
    if (workspace && !scalar && As<TileType>(type)) continue;
    if (workspace || ArgEffectWrites(entry->GetArgEffect(slot, call.kwargs_))) return std::nullopt;
    if (scalar) {
      if (!As<ScalarType>(type)) return std::nullopt;
    } else {
      if (!IsElementTile(As<TileType>(type))) return std::nullopt;
      resolved.inputs[slot] = kIdentity;
      data.push_back(slot);
    }
  }
  if (std::any_of(access.scalar_args.begin(), access.scalar_args.end(),
                  [&](size_t slot) { return slot >= call.args_.size(); }) ||
      (!entry->GetWorkspaceArgs().empty() && *entry->GetWorkspaceArgs().rbegin() >= call.args_.size())) {
    return std::nullopt;
  }
  if (access.indexing == PointwiseIndexing::Identity) {
    if (data.size() != 1) return std::nullopt;
    const auto input = As<TileType>(call.args_[data.front()]->GetType());
    if ((!cast && input->dtype_ != result->dtype_) || !ValidExtentsEqual(input->shape_, result->shape_) ||
        !ValidExtentsEqual(GetValidShape(input), GetValidShape(result))) {
      return std::nullopt;
    }
    const auto zero = MakeIndexConst(0, call.span_);
    const auto valid = GetValidShape(result);
    for (size_t axis = 0; axis < kIdentity.size(); ++axis) {
      if (ProveValidExtentLessEqual(zero, valid[axis]) != ProofResult::kTrue ||
          ProveValidExtentLessEqual(valid[axis], result->shape_[axis]) != ProofResult::kTrue) {
        return std::nullopt;
      }
    }
    return resolved;
  }

  if (data.size() != 2) return std::nullopt;
  const std::array inputs{As<TileType>(call.args_[data[0]]->GetType()),
                          As<TileType>(call.args_[data[1]]->GetType())};
  if (PromoteDataTypes(inputs[0]->dtype_, inputs[1]->dtype_) != result->dtype_) return std::nullopt;

  const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, call.span_);
  const std::array valid{GetValidShape(inputs[0]), GetValidShape(inputs[1])};
  const auto output_valid = GetValidShape(result);
  if (access.indexing == PointwiseIndexing::ColumnExpand) {
    // The explicit operation promises this projection even when type
    // deduction could not prove the singleton or its coverage.
    if (!ValidExtentsEqual(inputs[0]->shape_, result->shape_) || !ValidExtentsEqual(valid[0], output_valid) ||
        !ProvedEqual(inputs[1]->shape_[0], one) || !ProvedEqual(inputs[1]->shape_[1], result->shape_[1]) ||
        !ProvedEqual(valid[1][0], one) ||
        ProveValidExtentLessEqual(output_valid[1], valid[1][1]) != ProofResult::kTrue) {
      return std::nullopt;
    }
    resolved.inputs[data[1]] = kColumnExpansion;
  } else if (access.indexing == PointwiseIndexing::Broadcast) {
    const auto shape = BroadcastShapes(inputs[0]->shape_, inputs[1]->shape_);
    if (!shape.success || !ValidExtentsEqual(shape.shape, result->shape_)) return std::nullopt;
    const auto domain = access.domain == BroadcastDomain::MatrixForSingleRow
                            ? GetColumnBroadcastDomain(inputs[0], inputs[1])
                            : std::nullopt;
    // Matrix-domain inference checks the matrix's validity. A resolved
    // call may narrow that result. Prove the actual output's coverage below
    // and leave exact native-validity matching to the backend.
    if (!domain && !BroadcastValidRegionsAgree(*inputs[0], *inputs[1])) return std::nullopt;
  } else {
    return std::nullopt;
  }

  for (size_t slot = 0; slot < inputs.size(); ++slot) {
    for (size_t axis = 0; axis < kIdentity.size(); ++axis) {
      if (ProvedEqual(inputs[slot]->shape_[axis], one)) {
        if (!ProvedEqual(valid[slot][axis], one)) return std::nullopt;
        (*resolved.inputs[data[slot]])[axis] = Index::Zero;
      } else if (!ProvedEqual(inputs[slot]->shape_[axis], result->shape_[axis]) ||
                 ProveValidExtentLessEqual(output_valid[axis], valid[slot][axis]) != ProofResult::kTrue) {
        return std::nullopt;
      }
    }
  }
  return resolved;
}

}  // namespace pypto::ir
