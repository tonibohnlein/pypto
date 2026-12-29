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

#include <cstdint>
#include <optional>

#include "pypto/ir/expr.h"
#include "pypto/ir/pipe.h"

namespace pypto::backend {

struct AscendTargetSpec;
class Backend;

/// A local Vec scalar access with a registered TGETVAL or TSETVAL lowering.
bool SupportsTileScalarAccess(const Backend& backend, const ir::CallPtr& call);

/// An unsplit Acc payload push, using the function's selected lowering.
bool SupportsTilePayloadPush(const Backend& backend, const ir::CallPtr& call, bool buffer_selected);

/// Fresh-result MX matrix products with an optional bias.
bool SupportsTileMxProduct(const Backend& backend, const ir::CallPtr& call);

/// Supported native indexed forms. Operand types are checked by Tile type deduction.
bool SupportsTileIndexedAccess(const Backend& backend, const ir::CallPtr& call);

/// For a supported native tile.gather, distinguish explicit writes, unused
/// scratch, and an unresolved scratch contract.
std::optional<bool> TileGatherWritesScratch(const Backend& backend, const ir::CallPtr& call);

/// True only when the Tile instruction cannot use its scratch operand.
/// A wider descriptor alone does not establish a scratch access.
bool IsUnusedRowReductionScratch(const AscendTargetSpec* target, const ir::CallPtr& call,
                                 std::optional<ir::PipeType> pipe);

struct RowReductionScratchGeometry {
  uint64_t rows;  // Zero means no scratch access.
  uint64_t pitch_bytes;
  uint64_t width_bytes;
};

/// Native TROWSUM, TROWMAX and TROWMIN scratch writes for a proved live source mask. Rereads
/// consume only the data written by this instruction.
std::optional<RowReductionScratchGeometry> GetRowReductionScratchGeometry(const Backend& backend,
                                                                          const ir::CallPtr& call,
                                                                          std::optional<ir::PipeType> pipe,
                                                                          uint64_t valid_rows,
                                                                          uint64_t valid_cols);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_TILE_ACCESS_H_
