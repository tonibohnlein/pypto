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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_LAYOUT_SPEC_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_LAYOUT_SPEC_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/core/dtype.h"

namespace pypto::ir {
class Call;
class Expr;
class MakeTuple;
class Op;
class Span;
class TileType;
enum class CompactMode;
}  // namespace pypto::ir

namespace pypto::backend {

/// Recurring GM-to-Mat load costs; bandwidth is bytes per core cycle.
struct GmToMatCostModel {
  double nz_bytes_per_cycle = 123.0;
  double nd_bytes_per_cycle = 77.0;
  double nd_contiguous_bytes_per_cycle = 102.0;
  double nd_row_penalty_cycles = 0.0;
  double nd_short_row_penalty_cycles = 2.5;
  // No calibrated incremental issue charge for split NZ loads yet.
  double nz_extra_burst_cycles = 0.0;
};

/// Dense NZ stores one 32-byte C0 block per row in each column block. Offsets
/// change the base pointer, not the distance between successive column blocks.
struct NzMatLoadWindow {
  int64_t parent_rows;
  int64_t valid_rows;  // Zero gives the worst-case gap for a symbolic row count.
  int64_t column_blocks;
};

/// Encoding used by the pinned PTO-ISA GM-to-Mat NZ load.
enum class NzMatLoadEncoding { Gap16, Gap16WithSplit, BytePitch40WithSplit };

/// Number of DMA instructions per matrix (upper bound for symbolic valid rows).
/// An empty result means the selected encoding cannot represent the window.
[[nodiscard]] std::optional<int64_t> NzMatLoadInstructions(NzMatLoadEncoding encoding,
                                                           const NzMatLoadWindow& window);

struct VecBroadcastCosts {
  double fixed_cycles;
  double cycles_per_row;
  double cycles_per_extra_chunk = 0;
};

enum class VecToMatTransfer { AivInsert, UnsplitFifo, SplitFifo, SplitGather };

struct NzHandoffPitches {
  bool plain = false;
  bool row_plus_one = false;

  [[nodiscard]] bool Supports(ir::CompactMode pitch) const;
  void Add(ir::CompactMode pitch);
};

struct VecToMatTransferSupport {
  bool direct_nd = false;
  NzHandoffPitches nz{};

  [[nodiscard]] constexpr bool Available() const { return direct_nd || nz.plain || nz.row_plus_one; }
};

struct VecToMatCapabilities {
  VecToMatTransferSupport aiv_insert{};
  VecToMatTransferSupport unsplit_fifo{};
  VecToMatTransferSupport split_fifo{};
  VecToMatTransferSupport split_gather{};
  bool register_producer = false;

  [[nodiscard]] VecToMatTransferSupport Transfer(VecToMatTransfer transfer) const;
  [[nodiscard]] bool Available() const;
};

/// Analytical issue costs for copying a Vec tile or writing NZ from registers.
struct VecToMatAnalyticalCosts {
  static constexpr double gather_store_barrier_cycles = 39;
  double pack_setup_cycles = 30;
  double register_setup_cycles = 41;
  double register_chunk_cycles = 1.65;
  double register_cast_chunk_cycles = 2;
  double register_cast_extra_chunk_cycles = 12;
  double register_cast_tail_cycles = 5;
  double register_tail_cycles = 1.95;
  double unstaggered_panel_cycles = 1;
};

/// Identify the first backend requirement that excludes the Mat transpose view.
enum class RhsTransposeSupport {
  Supported,
  UnsupportedTarget,
  UnsupportedPayloadOrLayout,
  UnsupportedGeometry,
  IncompatibleMxConsumer,
};

/// Steady-state FIXPIPE service for an unconverted 32-bit Acc-to-Vec tile.
/// Effective spans describe work, never storage pitch or legality.
struct AccToVecCosts {
  double bytes_per_cycle;
  double nd_setup_cycles;
  double dn_setup_cycles;
  double nz_setup_cycles;
  int nd_span_elements;
  int dn_span_elements;
};

/// TTRANS indexed access costs in model cycles for dense Vec tiles.
struct VecTransposeCosts {
  double scatter_setup;
  double scatter_per_repeat;
  double gather_setup;
  double gather_per_repeat;
  double narrow_scatter_factor;
  int64_t stride_period_bytes;
};

/// Steady-state service of a full 16-bit LOAD_2DV2 on either operand port.
struct MatrixLoadCosts {
  double setup;
  double bytes_per_cycle;
};

/// Ordinary UB TMOV. Register producers have a separate store loop.
struct VecPackCosts {
  double single_panel_setup;
  double plain_setup;
  double plain_chunk_cycles;
  double padded_setup;
  double padded_chunk_cycles;
  double gather_setup;
  int64_t gather_period_bytes;
};

enum class VecLoopKind { kBinary, kNarrowCast };

/// Recognized opcode and payload types for the calibrated native loop.
struct VecLoopOp {
  VecLoopKind kind;
  DataType input_dtype;
  DataType output_dtype;
};

/// A one-row tile can already use the flat helper without an extra view.
struct VecLoopPlan {
  double cycles;
  bool use_static_views;
};

/// Checked physical rectangle for a native vector loop.
struct VecLoopGeometry {
  int64_t rows;
  int64_t chunks_per_row;
  int64_t flat_repeats;
  bool admits_static_views;
};

[[nodiscard]] std::optional<VecLoopGeometry> GetVecLoopGeometry(const VecLoopOp& op, int64_t rows,
                                                                int64_t cols);

/// Rates for Vector loops, expressed in cycles per 256-byte register chunk.
struct VecLoopCosts {
  double setup;
  double row_overhead;
  double binary_chunk_cycles;
  double narrow_cast_chunk_cycles;
  double flat_setup;

  /// Rank legal traversals after rectangle and descriptor checks.
  [[nodiscard]] VecLoopPlan Plan(const VecLoopOp& op, const VecLoopGeometry& geometry,
                                 bool full_width_descriptors) const;
};

struct AscendLayoutPricing {
  GmToMatCostModel gm_to_mat{};
  /// Cost charged for expanding a column into a Vec row-broadcast operand.
  std::optional<VecBroadcastCosts> vec_broadcast = VecBroadcastCosts{4.0, 0.5};
  /// Include the L0 drain's fixed cost and narrow-row floor in Acc-to-ND estimates.
  bool models_acc_to_nd_drain_overhead = false;
  VecToMatAnalyticalCosts vec_to_mat_analytical{};
  /// Native column add/multiply row loop, independent of any subsequent transfer.
  std::optional<VecBroadcastCosts> column_arithmetic = std::nullopt;
  std::optional<AccToVecCosts> acc_to_vec = std::nullopt;
  std::optional<VecTransposeCosts> vec_transpose = std::nullopt;
  std::optional<MatrixLoadCosts> matrix_load = std::nullopt;
  std::optional<VecPackCosts> vec_pack = std::nullopt;
  int64_t half_mad_min_long_side = 1;
  std::optional<VecLoopCosts> vec_loop = std::nullopt;
};

struct AscendLayoutSpec {
  NzMatLoadEncoding nz_mat_load_encoding = NzMatLoadEncoding::Gap16;
  /// Relayout a Vec subview into compact storage with a different physical pitch.
  bool supports_strided_vec_relayout = false;
  /// Native transfer and producer implementations independent of calibration.
  VecToMatCapabilities vec_to_mat{};
  /// E4M3FN NZ FIFO followed by a Mat transpose view and a Right load.
  bool supports_mx_right_transpose_view = false;
  AscendLayoutPricing pricing{};
};

/// Tile-level TTRANS supports this payload set. Storage width alone cannot
/// establish that the native instruction accepts the dtype.
[[nodiscard]] bool SupportsFlatVecTransposeDtype(DataType dtype);

/// Recognize the native binary and narrowing cast loops with calibrated traversal.
[[nodiscard]] std::optional<VecLoopOp> ClassifyVecLoop(const std::shared_ptr<const ir::Call>& call);

/// No offset, padding, explicit stride or partial validity. Layout is checked separately.
[[nodiscard]] bool HasDenseTileSpan(const ir::TileType& tile);

/// Whether the native elementwise lowering can traverse an NZ box as flat storage.
[[nodiscard]] bool CanFlattenVecNzPointwise(const std::shared_ptr<const ir::Call>& call);

/// Query a Mat transpose view from a dense Vec N×K payload to a K×N Right operand.
[[nodiscard]] RhsTransposeSupport CheckMxRightTransposeView(const AscendLayoutSpec& spec,
                                                            const ir::TileType& source, DataType carrier,
                                                            const ir::TileType& right,
                                                            const ir::Call& consumer);

/// Check the protocol, payload and canonical Mat endpoint before proving a transfer window.
[[nodiscard]] bool SupportsVecToMatEndpoint(const AscendLayoutSpec& spec, VecToMatTransfer transfer,
                                            const ir::TileType& source, const ir::TileType& target);

/// Element count in one 32-byte NZ panel for the 16-bit native layout planner.
/// Other payloads have their own lowering and window contracts.
[[nodiscard]] std::optional<int64_t> NativeVecToMatPanelColumns(DataType dtype);

[[nodiscard]] bool SupportsVecToMatRegisterProducer(const AscendLayoutSpec& spec, DataType dtype);

/// The AIV-only FP16/BF16 insertion family handled by native MTE3. Callers
/// separately enforce core placement, in-place Mat storage and source alignment.
[[nodiscard]] bool IsNativeVecToMatHandoff(const AscendLayoutSpec& spec, const ir::TileType& source,
                                           const ir::TileType& target);

/// Classify the current source layout and insertion window. RepackNZ requires
/// a separate Vec allocation before insertion, with identical logical extents.
[[nodiscard]] VecToMatHandoff ClassifyVecToMatHandoff(const AscendLayoutSpec& spec,
                                                      const ir::TileType& source, const ir::TileType& target,
                                                      const ir::MakeTuple& offsets);

/// The pinned A5 unsplit V2C pipe derives its Mat slot dimensions from the Vec
/// box. The paired Mat pop must use that same full box and canonical NZ order.
[[nodiscard]] VecToMatHandoff ClassifyVecToMatFifoHandoff(const AscendLayoutSpec& spec,
                                                          const ir::TileType& source,
                                                          const ir::TileType& target);

/// Repack a full 16-bit ND source into a separate Vec NZ allocation.
[[nodiscard]] std::shared_ptr<const ir::Call> BuildVecToMatRepack(
    const std::shared_ptr<const ir::Expr>& source, ir::CompactMode compact, const ir::Span& span);

/// Conservative standalone layout rules when no device target is configured.
inline constexpr AscendLayoutSpec kUnconfiguredAscendLayoutSpec{};

[[nodiscard]] const AscendLayoutSpec& GetAscend910LayoutSpec();
[[nodiscard]] const AscendLayoutSpec& GetAscend950LayoutSpec();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_LAYOUT_SPEC_H_
