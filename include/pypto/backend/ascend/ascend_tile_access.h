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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_TILE_ACCESS_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_TILE_ACCESS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/transforms/utils/physical_access.h"
#include "pypto/ir/type.h"

namespace pypto::backend {

struct AscendTargetSpec;

struct TileOperand {
  ir::physical::OperandPosition position;
  size_t index;
  ir::physical::AccessKind phase;
};

enum class TileRowSupport : uint8_t {
  NotApplicable,
  UnsupportedTarget,
  UnsupportedSignature,
  UnsupportedDtype,
  Eligible
};

// A single dense transformation reads its source and initializes a distinct
// destination. The native instruction determines how invalid masks behave.
enum class DenseTransform : uint8_t { None, RequiresValidRectangle, SkipsInvalidRectangle };

// Native capabilities for one operand. Ordinary DMA has a wider target domain
// than exact pitched rows. Payload coverage still requires view proofs.
struct TileAccessRule {
  bool ordinary_dma = false;
  bool literal_fill = false;
  TileRowSupport rows = TileRowSupport::NotApplicable;
  bool unused_scratch = false;
  DenseTransform transform = DenseTransform::None;
  // A full input descriptor implies one output element per row. Workspace
  // effects remain independent of this destination contract.
  bool packed_row_result = false;
  // Full valid source rectangle consumed by V, independent of workspace effects.
  bool dense_vector_read = false;
  // This workspace is read when the indicated source is fully valid.
  std::optional<size_t> scratch_source = std::nullopt;
};

[[nodiscard]] TileAccessRule QualifyTileAccess(const AscendTargetSpec* target, const ir::CallPtr& call,
                                               TileOperand operand, const ir::TileTypePtr& tile,
                                               std::optional<ir::PipeType> pipe);

bool IsOrdinaryNdTensor(const ir::TensorTypePtr& tensor);
bool MatchesFlattenedNdShape(const std::vector<ir::ExprPtr>& extents,
                             const std::vector<ir::ExprPtr>& tile_shape);
bool IsOrdinaryStoreControl(const ir::CallPtr& call);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_TILE_ACCESS_H_
