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
#include <optional>

#include "pypto/backend/common/layout_implementation.h"
#include "src/backend/ascend/vec_nz_geometry.h"

namespace pypto::backend {

struct A5ColumnTraversal {
  uint64_t rows;
  uint64_t full_chunks;
  uint64_t tail_columns;
};

[[nodiscard]] A5ColumnTraversal MakeA5ColumnTraversal(const VecNzGeometry& geometry);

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
};

struct A5FifoCounts {
  uint64_t payload_bytes;
  uint64_t bursts;
  uint64_t blocks;
  uint64_t source_gap_blocks;
  uint64_t destination_gap_blocks;
};

[[nodiscard]] A5VectorCounts CountA5ColumnArithmetic(const A5ColumnTraversal& traversal);
[[nodiscard]] A5VectorCounts CountA5VecNzPack(const VecNzPack& pack);
[[nodiscard]] A5VectorCounts CountA5DirectColumn(const A5ColumnTraversal& traversal);
[[nodiscard]] A5FifoCounts CountA5VecNzTransfer(const VecNzTransfer& transfer);

// Issue-proxy version 1. A unit coefficient assigns one provisional cycle to
// each counted issue, loop iteration, or invocation. This is an analytical
// hypothesis for comparing validated paths, with no measured throughput or
// latency. Address/control lowering, dependencies and stalls need calibration.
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
};

struct A5FifoRates {
  std::optional<double> invocation = 1;
  std::optional<double> burst = 1;
  std::optional<double> block = 1;
  // Pitched transfers have no established relative cost. A test or a
  // calibrated profile can supply these terms. Omission excludes comparisons
  // which have a nonzero gap.
  std::optional<double> source_gap;
  std::optional<double> destination_gap;
};

struct A5LayoutPricing {
  A5VectorRates vector;
  A5FifoRates fifo;
};

[[nodiscard]] std::optional<layout::Estimate> PriceA5Vector(const A5VectorCounts& work,
                                                            const A5VectorRates& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5OrderedColumn(const A5ColumnTraversal& traversal,
                                                                   const A5VectorRates& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5VecNzPack(const VecNzPack& pack,
                                                               const A5VectorRates& rates);
[[nodiscard]] std::optional<layout::Estimate> PriceA5VecNzTransfer(const VecNzTransfer& transfer,
                                                                   const A5FifoRates& rates);

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_LAYOUT_PRICING_H_
