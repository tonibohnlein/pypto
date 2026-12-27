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

#include <cstdint>
#include <limits>
#include <optional>

#include "pypto/backend/common/layout_implementation.h"
#include "src/backend/ascend/vec_nz_geometry.h"

namespace pypto::backend {

struct A5PointwiseTraversal {
  uint64_t rows;
  uint64_t full_chunks;
  uint64_t tail_columns;
  uint64_t chunk_columns = 0;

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

struct A5FifoCounts {
  uint64_t payload_bytes;
  uint64_t bursts;
  uint64_t blocks;
  uint64_t source_gap_blocks;
  uint64_t destination_gap_blocks;
};

[[nodiscard]] uint64_t GetA5PackedRowGroupSize(const VecNzGeometry& geometry);
[[nodiscard]] A5VectorCounts CountA5RowArithmetic(const A5PointwiseTraversal& traversal,
                                                  const VecNzGeometry& geometry);
[[nodiscard]] A5VectorCounts CountA5CastArithmetic(const A5PointwiseTraversal& traversal, bool widening);
[[nodiscard]] A5VectorCounts CountA5UnaryArithmetic(const A5PointwiseTraversal& traversal);
[[nodiscard]] A5VectorCounts CountA5ColumnArithmetic(const A5PointwiseTraversal& traversal);
[[nodiscard]] A5VectorCounts CountA5BinaryArithmetic(const A5PointwiseTraversal& traversal);
[[nodiscard]] A5VectorCounts CountA5OrderedColumnExpansion(const A5PointwiseTraversal& traversal);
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
