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

#include "pypto/backend/common/vec_operand_access.h"

#include <optional>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"

namespace pypto::backend {
namespace {

/// Native ND TCVT uses the source descriptor's row pitch. Packed or
/// boxed conversions and scratch-backed casts have separate contracts.
bool SupportsPitchedCast(const Backend* target, const ir::CallPtr& call) {
  if (call->args_.size() != 1) return false;
  const auto src = ir::As<ir::TileType>(call->args_[0]->GetType());
  const auto dst = ir::As<ir::TileType>(call->GetType());
  const auto flat_nd = [](const ir::TileTypePtr& tile) {
    if (!tile || tile->dtype_.IsPackedFp4() || tile->dtype_.GetBit() < 8) return false;
    const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
    return view.blayout == ir::TileLayout::row_major && view.slayout == ir::TileLayout::none_box &&
           view.compact == ir::CompactMode::null;
  };
  if (!flat_nd(src) || !flat_nd(dst)) return false;
  const bool saturating = ir::GetEmittedSaturationMode(call) == static_cast<int>(ir::SaturationMode::kOn);
  if (!target) return saturating || !ir::op_predicates::IsA2A3ScratchCastPair(src->dtype_, dst->dtype_);
  // A configured target must positively identify a scratch-free lowering.
  if (!target->GetOpInfo(call->op_->name_)) return false;
  const auto scratch =
      target->PlanOpScratch(call->op_->name_, {src->dtype_, std::nullopt, dst->dtype_, saturating, src});
  return scratch && scratch->status == OpScratchStatus::NotRequired;
}

}  // namespace

bool SupportsPitchedVecRead(const Backend* target, const ir::CallPtr& call, size_t operand) {
  using ir::IsOp;
  if (!call || operand >= call->args_.size() || !ir::As<ir::TileType>(call->args_[operand]->GetType())) {
    return false;
  }
  // Row expansion's coefficient and selection's predicate and scratch have
  // separate descriptor requirements. The store destination is also excluded.
  return IsOp(call, "tile.add") || IsOp(call, "tile.sub") || IsOp(call, "tile.mul") ||
         IsOp(call, "tile.muls") || IsOp(call, "tile.neg") || IsOp(call, "tile.maximum") ||
         IsOp(call, "tile.minimum") || IsOp(call, "tile.concat") ||
         (operand == 0 && (IsOp(call, "tile.row_expand_mul") || IsOp(call, "tile.store") ||
                           (IsOp(call, "tile.cast") && SupportsPitchedCast(target, call)))) ||
         ((operand == 1 || operand == 2) && (IsOp(call, "tile.select") || IsOp(call, "tile.sel")));
}

}  // namespace pypto::backend
