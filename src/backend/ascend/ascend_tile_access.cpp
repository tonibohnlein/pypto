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

#include "pypto/backend/ascend/ascend_tile_access.h"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto::backend {

bool IsUnusedRowReductionScratch(const AscendTargetSpec* target, const ir::CallPtr& call,
                                 std::optional<ir::PipeType> pipe) {
  if (!target || target->toolchain.pto_target_arch != "a2a3" || pipe != ir::PipeType::V || !call ||
      call->args_.size() != 2 ||
      !(ir::IsOp(call, "tile.row_max") || ir::IsOp(call, "tile.row_min") || ir::IsOp(call, "tile.row_sum"))) {
    return false;
  }
  const auto src = ir::As<ir::TileType>(call->args_[0]->GetType());
  if (!src || src->memory_space_ != ir::MemorySpace::Vec || src->shape_.size() != 2 ||
      (src->dtype_ != DataType::FP32 && src->dtype_ != DataType::FP16)) {
    return false;
  }
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*src);
  if (view.blayout != ir::TileLayout::row_major || view.slayout != ir::TileLayout::none_box) return false;

  // A2/A3 TRowReduceOps.hpp dispatches OneRepeatProc on validCol. It only
  // takes src and dst. A physical upper bound covers every legal valid
  // width, even if a later operation changes the mask. For wider sources
  // the live valid width must be established separately at the visit.
  constexpr size_t kRepeatBytes = 256;  // PTO-ISA REPEAT_BYTE
  const auto cols = ir::GetConstantDimension(src->shape_.back());
  return cols && *cols > 0 && static_cast<uint64_t>(*cols) <= kRepeatBytes / src->dtype_.GetByte();
}

}  // namespace pypto::backend
