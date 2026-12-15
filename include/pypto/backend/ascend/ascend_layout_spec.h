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

#include <array>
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
};

// Calibration keys. The mixed profiles may describe several physical paths.
enum class VecToMatProtocol { AivInsert, MixedFifo };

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

struct VecToMatRepackCosts {
  DataType dtype;
  int64_t rows;
  int64_t columns;
  std::optional<double> plain_nz_repack;
  std::optional<double> row_plus_one_repack;
};

struct VecToMatInsertCosts {
  VecToMatProtocol protocol;
  DataType dtype;
  int64_t rows;
  int64_t columns;
  int64_t parent_rows;
  int64_t parent_columns;
  int64_t row_offset;
  int64_t col_offset;
  std::optional<double> direct_nd_insert;
  std::optional<double> plain_nz_insert;
  std::optional<double> row_plus_one_insert;
};

/// BF16 register-store cycles per executed instruction at one lane count and
/// 32-byte block stride. Stride one describes the ordinary contiguous store.
struct VecToMatRegisterStoreCosts {
  int64_t lanes;
  int64_t block_stride;
  double cycles;
};

/// Relative whole-route camodel cycles for one ND source and one full Mat destination.
struct VecToMatSingleUseModel {
  double one_panel_setup;
  double one_panel_cycles_per_row;
  double wide_cycles_per_extra_panel_row;

  struct RouteCosts {
    std::optional<double> direct;
    double plain;
    double padded;
    bool extrapolated_geometry = false;
  };
  [[nodiscard]] std::optional<RouteCosts> Estimate(int64_t rows, int64_t columns) const;
};

/// Padded versus plain NZ for one full-window handoff group on physical 950PR.
enum class RepackRank { Plain, Padded, Tie };

// Hardware time relative to writing a flat tile and repacking to plain NZ.
enum class RegisterHandoff { RepackPlain, RepackPadded, WritePlain, WritePadded };
struct NativeFifoRank {
  bool prefer_register;
  bool interpolated_width;
};
struct VecToMatDeviceRanking {
  using RegisterOrder = std::array<RegisterHandoff, 4>;
  [[nodiscard]] static std::optional<RegisterOrder> RegisterCastOrder(VecToMatProtocol protocol, int64_t rows,
                                                                      int64_t cols, int64_t stores,
                                                                      int64_t epochs);
  [[nodiscard]] static std::optional<RepackRank> Ordinary(VecToMatProtocol protocol, DataType dtype,
                                                          int64_t rows, int64_t cols, size_t fanout,
                                                          int64_t epochs);
  [[nodiscard]] static std::optional<RepackRank> RegisterCast(VecToMatProtocol protocol, int64_t rows,
                                                              int64_t cols, int64_t stores, int64_t epochs);
  /// Relative ranking at the same NZ pitch. An unresolved contrast has no ranking.
  [[nodiscard]] static std::optional<NativeFifoRank> NativeProducer(
      VecToMatProtocol protocol, const std::shared_ptr<const ir::Op>& producer, DataType dtype, int64_t rows,
      int64_t cols, int64_t epochs);
  /// Complete unsplit FIFO routes in one sequential loop. Zero means a runtime bound.
  [[nodiscard]] static bool PreferPaddedRegister(VecToMatProtocol protocol,
                                                 const std::shared_ptr<const ir::Op>& producer,
                                                 DataType dtype, int64_t rows, int64_t cols, size_t readers,
                                                 int64_t epochs);
  /// Whole-leaf pitch ordering for the measured split FP16 cast and repack.
  [[nodiscard]] static std::optional<RepackRank> SplitNativeRepack(
      const std::shared_ptr<const ir::Call>& cast, const ir::TileType& joined);
};

struct VecToMatCostTable {
  const VecToMatRepackCosts* repacks = nullptr;
  size_t num_repacks = 0;
  const VecToMatInsertCosts* inserts = nullptr;
  size_t num_inserts = 0;
  const VecToMatRegisterStoreCosts* register_stores = nullptr;
  size_t num_register_stores = 0;
};

/// Identify the first backend requirement that excludes the Mat transpose view.
enum class RhsTransposeSupport {
  Supported,
  UnsupportedTarget,
  UnsupportedPayloadOrLayout,
  UnsupportedGeometry,
  IncompatibleMxConsumer,
};

struct AscendLayoutSpec {
  NzMatLoadEncoding nz_mat_load_encoding = NzMatLoadEncoding::Gap16;
  GmToMatCostModel gm_to_mat_costs{};
  /// Relayout a Vec subview into compact storage with a different physical pitch.
  bool supports_strided_vec_relayout = false;
  /// Cost charged for expanding a column into a Vec row-broadcast operand.
  std::optional<VecBroadcastCosts> vec_broadcast_costs = VecBroadcastCosts{4.0, 0.5};
  /// Include the L0 drain's fixed cost and narrow-row floor in Acc-to-ND estimates.
  bool models_acc_to_nd_drain_overhead = false;
  /// Native transfer and producer implementations independent of calibration.
  VecToMatCapabilities vec_to_mat{};
  /// Optional measured component prices for the legal handoff routes.
  VecToMatCostTable vec_to_mat_costs = {};
  std::optional<VecToMatSingleUseModel> single_use_vec_to_mat = std::nullopt;
  bool has_device_repack_ranking = false;
  /// E4M3FN NZ FIFO followed by a Mat transpose view and a Right load.
  bool supports_mx_right_transpose_view = false;
};

/// Query a Mat transpose view from a dense Vec N×K payload to a K×N Right operand.
[[nodiscard]] RhsTransposeSupport CheckMxRightTransposeView(const AscendLayoutSpec& spec,
                                                            const ir::TileType& source,
                                                            const ir::TileType& right,
                                                            const ir::Call& consumer);

/// Check the protocol, payload and canonical Mat endpoint before proving a transfer window.
[[nodiscard]] bool SupportsVecToMatEndpoint(const AscendLayoutSpec& spec, VecToMatTransfer transfer,
                                            const ir::TileType& source, const ir::TileType& target);

/// Element count in one 32-byte NZ panel of a supported native handoff payload.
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
