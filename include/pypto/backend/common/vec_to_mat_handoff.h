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

#ifndef PYPTO_BACKEND_COMMON_VEC_TO_MAT_HANDOFF_H_
#define PYPTO_BACKEND_COMMON_VEC_TO_MAT_HANDOFF_H_

namespace pypto::ir {
class MakeTuple;
class TileType;
}  // namespace pypto::ir

namespace pypto::backend {

class Backend;

enum class VecToMatHandoff { Unsupported, DirectND, DirectNZ, RepackNZ };

/// Internal call metadata on a Vec move synthesized for a Mat insertion.
inline constexpr char kVecToMatRepackAttr[] = "vec_to_mat_repack";
/// A Vec move synthesized by mixed-kernel lowering for a Mat FIFO operand.
inline constexpr char kVecToMatFifoRepackAttr[] = "vec_to_mat_fifo_repack";
/// Automatic mixed-kernel boundary selected by the layout solver.
inline constexpr char kVecToMatSourceSelectedAttr[] = "vec_to_mat_source_selected";
/// An automatic V2C push whose source and Mat pop were checked as an unsplit pair.
inline constexpr char kVecToMatFifoHandoffAttr[] = "vec_to_mat_fifo_handoff";

// Backend-bound entry points for codegen. The target extension owns the
// layout and transfer rules.
[[nodiscard]] bool IsNativeVecToMatHandoff(const Backend& target, const ir::TileType& source,
                                           const ir::TileType& destination);
[[nodiscard]] VecToMatHandoff ClassifyVecToMatHandoff(const Backend& target, const ir::TileType& source,
                                                      const ir::TileType& destination,
                                                      const ir::MakeTuple& offsets);
[[nodiscard]] VecToMatHandoff ClassifyVecToMatFifoHandoff(const Backend& target, const ir::TileType& source,
                                                          const ir::TileType& destination);

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_COMMON_VEC_TO_MAT_HANDOFF_H_
