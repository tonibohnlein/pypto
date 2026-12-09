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

namespace pypto::backend {

/// Physical layout at the Cube end of a Vec-to-Cube FIFO. Left and Right
/// operands are populated by a separate move from this NZ Mat slot.
[[nodiscard]] ir::TileView MatFifoView(ir::TileView view);

/// True when both halves of an even up/down FIFO accept this NZ source pitch.
[[nodiscard]] bool AcceptsSplitFifoSource(const AscendLayoutSpec& spec, const ir::TileType& source,
                                          const ir::TileType& joined);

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
