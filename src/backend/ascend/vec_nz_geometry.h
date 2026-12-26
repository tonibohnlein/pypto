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

#ifndef PYPTO_SRC_BACKEND_ASCEND_VEC_NZ_GEOMETRY_H_
#define PYPTO_SRC_BACKEND_ASCEND_VEC_NZ_GEOMETRY_H_

#include <cstdint>
#include <optional>

#include "pypto/backend/common/layout_implementation.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

class Backend;

inline constexpr uint64_t kA5NzBlockBytes = 32;
inline constexpr uint64_t kA5VectorRegisterBytes = 256;
inline constexpr uint64_t kA5NzPanelsPerRegister = kA5VectorRegisterBytes / kA5NzBlockBytes;

struct VecNzGeometry {
  layout::Representation representation;
  uint64_t rows;
  uint64_t columns;
  uint64_t panel_columns;
  uint64_t panels;
  uint64_t register_chunks;
  uint64_t panel_rows;
  uint64_t panel_step_bytes;
  uint64_t logical_bytes;
  uint64_t storage_bytes;

  [[nodiscard]] std::optional<uint64_t> ElementOffset(uint64_t row, uint64_t column) const;
  /// Encoding bounds only. The instruction, operands and traversal need their own checks.
  [[nodiscard]] bool FitsRegisterBlockAccessFields() const;
};

/// Read a canonical full NZ descriptor and check its physical allocation size.
/// allow_pad applies only when the full logical payload has been proved.
[[nodiscard]] std::optional<VecNzGeometry> GetVecNzGeometry(const ir::TileTypePtr& tile,
                                                            bool allow_pad = false);

/// Construct the specified canonical Vec NZ descriptor for a full model tile.
[[nodiscard]] ir::TileTypePtr MakeVecNzTile(const ir::TileTypePtr& model, ir::CompactMode compact,
                                            bool allow_pad = false);

/// Execution contract of the ordinary flat-to-NZ copy used by layout conversion.
[[nodiscard]] bool CanConvertA5VecNz(const layout::ExecutionContext& execution);

/// Construct a move with the destination's exact addressing, including its pitch.
[[nodiscard]] ir::CallPtr MakeVecNzMove(const ir::ExprPtr& source, const ir::TileTypePtr& destination,
                                        const ir::Span& span);

struct VecNzPack {
  VecNzGeometry geometry;
  // TMOV reads one full register even on a short final chunk. That path needs
  // additional proof of readable backing before it can be an alternative.
  bool reads_within_tile;
};

/// Check the actual Vec-to-Vec TMOV candidate, including its input descriptor.
[[nodiscard]] std::optional<VecNzPack> DescribeA5VecNzPack(const Backend& backend, const ir::CallPtr& move,
                                                           bool allow_pad = false);

struct VecNzTransfer {
  VecNzGeometry source;
  uint64_t source_gap_blocks;
  uint64_t destination_gap_blocks;
};

/// Check one actual unsplit full Vec NZ -> Mat FIFO insert before narrowing its fields.
[[nodiscard]] std::optional<VecNzTransfer> DescribeA5VecNzTransfer(const Backend& backend,
                                                                   const ir::CallPtr& push,
                                                                   const ir::TileTypePtr& destination,
                                                                   bool allow_pad = false);

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_VEC_NZ_GEOMETRY_H_
