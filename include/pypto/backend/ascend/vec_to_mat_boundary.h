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

#ifndef PYPTO_BACKEND_ASCEND_VEC_TO_MAT_BOUNDARY_H_
#define PYPTO_BACKEND_ASCEND_VEC_TO_MAT_BOUNDARY_H_

#include <optional>

#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/type.h"

namespace pypto::ir::scalar_offset_facts {
struct ScalarOffsetFacts;
}

namespace pypto::backend {

/// Relative costs for an exclusive native producer with both NZ routes.
/// Split coefficients multiply the padded repack estimate. Unsplit
/// coefficients multiply the single-use model's plain-minus-padded gap.
struct NativeProducerContrast {
  double plain;
  double padded;
};

[[nodiscard]] std::optional<NativeProducerContrast> LookupNativeProducerContrast(const ir::OpPtr& producer,
                                                                                 DataType dtype, int64_t rows,
                                                                                 int64_t cols, int64_t epochs,
                                                                                 bool matched_split_cast);

/// Physical layout at the Cube end of a Vec-to-Cube FIFO. Left and Right
/// operands are populated by a separate move from this NZ Mat slot.
[[nodiscard]] ir::TileView MatFifoView(ir::TileView view);

/// True when both halves of an even up/down FIFO accept this NZ source pitch.
[[nodiscard]] bool AcceptsSplitFifoSource(const AscendLayoutSpec& spec, VecToMatTransfer transfer,
                                          const ir::TileType& source, const ir::TileType& joined);

/// A flat BF16 source with full rows and a short, whole-panel valid width,
/// or with one valid panel and provably bounded, aligned valid rows.
[[nodiscard]] bool IsA5PartialWindowRepackSource(const ir::TileType& source,
                                                 const ir::scalar_offset_facts::ScalarOffsetFacts& facts);

/// An A5 transfer ends in Mat. The caller retains the final operand type
/// for any subsequent Mat-to-Left/Right move. Producer alternatives can
/// query the same destination and offsets before a cost is attached.
struct VecToMatBoundary {
  const AscendLayoutSpec& spec;
  ir::TileTypePtr slot;
  ir::MakeTuplePtr offsets;  // Explicit insert window; absent for the full FIFO slot.

  [[nodiscard]] VecToMatProtocol Protocol() const {
    return offsets ? VecToMatProtocol::AivInsert : VecToMatProtocol::MixedFifo;
  }
  [[nodiscard]] VecToMatHandoff Classify(const ir::TileType& source) const;
  [[nodiscard]] bool CanRepackPartialWindow(const ir::TileType& source,
                                            const ir::scalar_offset_facts::ScalarOffsetFacts& facts) const;
  /// A flat FIFO operand must additionally have an independently proven dense backing.
  [[nodiscard]] bool CanTransferWithoutRepack(VecToMatHandoff route, bool packed_fifo_source) const {
    return route == VecToMatHandoff::DirectNZ ||
           (route == VecToMatHandoff::DirectND && (offsets || packed_fifo_source));
  }
};

[[nodiscard]] std::optional<VecToMatBoundary> ResolveVecToMatBoundary(
    const AscendLayoutSpec& spec, const ir::TileTypePtr& source, const ir::TileTypePtr& destination,
    const ir::MakeTuplePtr& offsets = nullptr);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_VEC_TO_MAT_BOUNDARY_H_
