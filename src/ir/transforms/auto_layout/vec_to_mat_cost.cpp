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

#include "src/ir/transforms/auto_layout/vec_to_mat_cost.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"

namespace pypto::ir::auto_layout::detail {
VecToMatCost EstimateVecToMatTransfer(const LayoutCostModel& model, const ValueNode& source,
                                      const ValueNode& target, bool split) {
  const auto plain = LayoutSpec::FractalNZ();
  VecToMatCost cost;
  if (split) {
    auto lane = target;
    lane.shape = source.shape;
    cost.transfer_cycles = model.EstimateMoveCost(source, lane, plain, target.current_layout);
  } else {
    // Flat transport is admitted only when ND and NZ describe the same
    // complete 32-byte panel. Both descriptors issue the same payload burst.
    ValueNode slot;
    slot.shape = source.shape;
    slot.dtype = target.dtype;
    slot.memory_space = MemorySpace::Mat;
    cost.transfer_cycles = model.EstimateMoveCost(source, slot, plain, plain);
    if (target.memory_space != MemorySpace::Mat) {
      slot.shape = target.shape;
      cost.post_move_cycles = model.EstimateMoveCost(slot, target, plain, target.current_layout);
    }
  }
  return cost;
}

RhsTransposeCost PriceRhsTranspose(const LayoutCostModel& model, const ValueNode& source,
                                   const ValueNode& right, RhsTransposeRoute route) {
  const auto nz = LayoutSpec::FractalNZ();
  const bool physical = route == RhsTransposeRoute::VecTranspose;
  ValueNode slot;
  slot.shape = physical ? right.shape : source.shape;
  slot.dtype = source.dtype;
  slot.memory_space = MemorySpace::Mat;
  // The physical transpose packs K×N. The view route packs N×K.
  auto flat = source;
  flat.shape = slot.shape;
  const auto packed = flat.PhysicalVecByteSize(nz);
  const double fifo = 2.0 * flat.ByteSize() / model.onchip_relayout_bytes_per_cycle +
                      model.EstimateMoveCost(flat, slot, nz, nz);
  slot.shape = right.shape;
  const double load =
      model.EstimateMoveCost(slot, right, physical ? nz : LayoutSpec::FractalZN(), right.current_layout);
  if (!physical) return {fifo + load, static_cast<uint64_t>(packed)};

  const double transpose =
      model.EstimateMoveCost(source, source, source.current_layout, LayoutSpec::ColMajorFlat());
  // The transpose output overlaps its workspace, then the FIFO pack.
  const auto peak = source.ByteSize() + std::max(source.ByteSize(), packed);
  return {fifo + load + transpose, static_cast<uint64_t>(peak)};
}

}  // namespace pypto::ir::auto_layout::detail
