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

#ifndef PYPTO_SRC_BACKEND_ASCEND_LAYOUT_PRICING_H_
#define PYPTO_SRC_BACKEND_ASCEND_LAYOUT_PRICING_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <variant>

#include "pypto/backend/common/layout_implementation.h"
#include "src/backend/ascend/vec_nz_geometry.h"

namespace pypto::backend {

// TTRANS uses half-register issues for the byte path and full registers otherwise.
[[nodiscard]] inline uint64_t A5TransposeIssueLanes(uint64_t element_bytes) {
  return kA5VectorRegisterBytes / (element_bytes < 2 ? 2 : element_bytes);
}

[[nodiscard]] bool FitsA5Transpose(uint64_t rows, uint64_t cols, uint64_t element_bytes);
[[nodiscard]] bool FitsA5FlatTranspose(uint64_t rows, uint64_t cols, uint64_t element_bytes);

// Constant-sized partition of an instruction's column or row stream. The
// last issue can use fewer active lanes than the instruction reads or writes.
struct A5IssueGroup {
  uint64_t lanes;
  uint64_t repetitions;
};

struct A5PointwiseTraversal {
  uint64_t rows;
  uint64_t full_chunks;
  uint64_t tail_columns;
  uint64_t chunk_columns = 0;

  [[nodiscard]] std::array<A5IssueGroup, 2> IssueGroups() const {
    return {{{chunk_columns, full_chunks}, {tail_columns, tail_columns != 0}}};
  }

  [[nodiscard]] bool FitsNativeIssueBounds() const {
    constexpr auto limit = std::numeric_limits<uint16_t>::max();
    return rows <= limit && full_chunks + (tail_columns != 0) <= limit;
  }
};

[[nodiscard]] inline bool A5CastReadWithinTile(const A5PointwiseTraversal& traversal, bool widening) {
  // Multirow narrowing reads a pair of FP32 registers per issue.
  return traversal.tail_columns == 0 &&
         (widening || traversal.rows == 1 || traversal.full_chunks % 2 == 0);
}

[[nodiscard]] A5PointwiseTraversal MakeA5PointwiseTraversal(const VecNzGeometry& geometry,
                                                            uint64_t lanes = 0);

struct A5VectorCounts {
  uint64_t row_iterations = 0;
  uint64_t chunk_iterations = 0;
  uint64_t predicates = 0;
  uint64_t matrix_loads = 0;
  uint64_t row_loads = 0;
  uint64_t gathers = 0;
  uint64_t arithmetic = 0;
  uint64_t flat_stores = 0;
  uint64_t block_stores = 0;
  uint64_t index_generations = 0;
  uint64_t unstaggered_panel_addresses = 0;
  uint64_t scatters = 0;
  uint64_t scalar_operations = 0;
  uint64_t coefficient_loads = 0;
  uint64_t selects = 0;
  uint64_t lane_rearrangements = 0;
  uint64_t block_loads = 0;
};

enum class A5AccessMode { Contiguous, Gather, Scatter, Block, Broadcast, Deinterleave, PackedHalf };

// Accesses within an action, in operand order within each issue group.
// Missing slot denotes a store. Strides are byte displacements between
// panels for Block and between lanes for other modes.
struct A5MemoryIssue {
  std::optional<size_t> slot;
  A5AccessMode mode;
  uint64_t element_bytes;
  uint64_t issue_lanes;   ///< Lanes addressable in the instruction's register mode.
  uint64_t active_lanes;  ///< Lanes actually touched, including an unmasked load's tail.
  uint64_t panels;
  uint64_t stride_bytes;
  uint64_t repetitions;
};

struct A5MemoryIssues {
  // At most two ordered reads and a write for each of full and tail.
  std::array<A5MemoryIssue, 6> groups{};
  size_t size = 0;

  void Add(A5MemoryIssue group);
};

struct A5VectorWork {
  A5VectorCounts counts;
  std::optional<A5MemoryIssues> accesses = std::nullopt;
};

[[nodiscard]] A5MemoryIssue A5BlockIssue(const VecNzGeometry& geometry, A5IssueGroup group,
                                         uint64_t issue_lanes, std::optional<size_t> slot);
void CountA5BlockStore(A5VectorCounts& counts, const A5MemoryIssue& issue, ir::CompactMode compact);

struct A5FifoCounts {
  uint64_t payload_bytes;
  uint64_t bursts;
  uint64_t blocks;
  uint64_t source_gap_blocks;
  uint64_t destination_gap_blocks;
};

struct A5FifoWork {
  A5FifoCounts counts;
  ir::MemorySpace source;
  ir::MemorySpace destination;
  ir::TileLayout source_block;
  ir::TileLayout destination_block;
  uint64_t element_bytes;
  // Displacement between consecutive burst addresses. Acc delivery has one
  // burst and no inter-burst step.
  uint64_t source_stride_bytes;
  uint64_t destination_stride_bytes;
};

struct A5OrderedWork {
  A5VectorWork expansion;
  A5VectorWork arithmetic;
};

struct A5ZeroWork {};

using A5ActionWork = std::variant<A5VectorWork, A5OrderedWork, A5FifoWork, A5ZeroWork>;
using A5OfferWorkRecorder = std::function<void(const layout::Offer&, std::initializer_list<A5ActionWork>)>;
using A5CopyWorkRecorder = std::function<void(const layout::Recipe&, std::initializer_list<A5ActionWork>)>;

[[nodiscard]] A5FifoWork DescribeA5VecNzTransferWork(const VecNzTransfer& transfer);

[[nodiscard]] uint64_t GetA5PackedRowGroupSize(const VecNzGeometry& geometry);
[[nodiscard]] A5VectorCounts CountA5RowArithmetic(const A5PointwiseTraversal& traversal,
                                                  const VecNzGeometry& geometry);
[[nodiscard]] A5VectorCounts CountA5CastArithmetic(const A5PointwiseTraversal& traversal, bool widening);
[[nodiscard]] A5VectorCounts CountA5UnaryArithmetic(const A5PointwiseTraversal& traversal);
[[nodiscard]] A5VectorCounts CountA5ColumnArithmetic(const A5PointwiseTraversal& traversal);
[[nodiscard]] A5VectorCounts CountA5BinaryArithmetic(const A5PointwiseTraversal& traversal);
[[nodiscard]] A5VectorCounts CountA5OrderedColumnExpansion(const A5PointwiseTraversal& traversal);
[[nodiscard]] A5VectorWork DescribeA5VecNzPackWork(const VecNzPack& pack);
[[nodiscard]] A5VectorWork DescribeA5TransposeWork(uint64_t rows, uint64_t columns, uint64_t element_bytes);
[[nodiscard]] std::optional<A5FifoCounts> CountA5AccFifo(uint64_t payload_bytes);
[[nodiscard]] A5VectorCounts CountA5VecNzPack(const VecNzPack& pack);
[[nodiscard]] A5FifoCounts CountA5VecNzTransfer(const VecNzTransfer& transfer);

// A unit coefficient assigns one provisional cycle to each counted issue,
// loop iteration, invocation, or address proxy. The coefficients compare
// validated paths without measured instruction latency or throughput.
struct A5VectorRates {
  std::optional<double> invocation = 1;
  std::optional<double> row_loop = 1;
  std::optional<double> chunk_loop = 1;
  std::optional<double> predicate = 1;
  std::optional<double> load = 1;
  std::optional<double> gather = 1;
  std::optional<double> arithmetic = 1;
  std::optional<double> flat_store = 1;
  std::optional<double> block_store = 1;
  std::optional<double> index_generation = 1;
  // Proxy for repeated panel addresses in a store with an unstaggered
  // pitch. The count describes address placement within the same store.
  std::optional<double> unstaggered_panel_address = 1;
  std::optional<double> scatter = 1;
  std::optional<double> scalar_arithmetic = 1;
  std::optional<double> select = 1;
  std::optional<double> lane_rearrangement = 1;
  std::optional<double> block_load = 1;
};

struct A5FifoRates {
  std::optional<double> invocation = 1;
  std::optional<double> burst = 1;
  std::optional<double> block = 1;
  // The unsplit transfer does not copy source-gap blocks. An explicit
  // profile may charge a gap term or leave it unpriced.
  std::optional<double> source_gap = 0;
  std::optional<double> destination_gap;
};

struct A5LayoutPricing {
  A5VectorRates vector;
  A5FifoRates fifo;
};

[[nodiscard]] std::optional<layout::Estimate> PriceA5ActionWork(const A5ActionWork& work,
                                                                const A5LayoutPricing& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5Vector(const A5VectorCounts& work,
                                                            const A5VectorRates& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5OrderedColumn(const A5VectorCounts& expansion,
                                                                   const A5VectorCounts& arithmetic,
                                                                   const A5VectorRates& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5Transpose(uint64_t rows, uint64_t columns,
                                                               uint64_t element_bytes,
                                                               const A5VectorRates& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5VecNzPack(const VecNzPack& pack,
                                                               const A5VectorRates& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5AccFifo(uint64_t payload_bytes,
                                                             const A5FifoRates& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5VecNzTransfer(const VecNzTransfer& transfer,
                                                                   const A5FifoRates& rates);

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_LAYOUT_PRICING_H_
