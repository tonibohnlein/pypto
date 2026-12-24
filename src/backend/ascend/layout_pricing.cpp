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

#include "src/backend/ascend/layout_pricing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <utility>

namespace pypto::backend {
namespace {

std::optional<layout::Estimate> Price(
    std::initializer_list<std::pair<uint64_t, std::optional<double>>> terms) {
  double cycles = 0;
  for (const auto& [count, rate] : terms) {
    if (count == 0) continue;
    if (!rate || !std::isfinite(*rate) || *rate < 0) return std::nullopt;
    cycles += static_cast<double>(count) * *rate;
  }
  if (!std::isfinite(cycles)) return std::nullopt;
  // All work described here belongs to a single invocation. The caller owns
  // execution frequency, including any loop enclosing the site.
  return layout::Estimate{0, cycles};
}

uint64_t CountUnstaggeredPanelAddresses(const VecNzGeometry& geometry, uint64_t stores_per_row) {
  if (geometry.representation.compact != ir::CompactMode::null || geometry.panels <= stores_per_row) {
    return 0;
  }
  // Each store writes one register chunk of up to eight 32-byte panels.
  // Count every additional panel address in that store for an unstaggered
  // pitch. RowPlusOne changes the pitch without adding another store.
  return geometry.rows * (geometry.panels - stores_per_row);
}

}  // namespace

A5PointwiseTraversal MakeA5PointwiseTraversal(const VecNzGeometry& geometry, uint64_t lanes) {
  const auto columns = lanes ? lanes : kA5NzPanelsPerRegister * geometry.panel_columns;
  return {geometry.rows, geometry.columns / columns, geometry.columns % columns, columns};
}

A5VectorCounts CountA5UnaryArithmetic(const A5PointwiseTraversal& traversal) {
  // TABS and TMULS(-1) use the native 1D traversal for a single row.
  // With dynamic valid columns, multiple rows take the default 2D path.
  const auto row_chunks = traversal.rows * (traversal.full_chunks + (traversal.tail_columns != 0));
  A5VectorCounts counts;
  counts.row_iterations = traversal.rows > 1 ? traversal.rows : 0;
  counts.chunk_iterations = row_chunks;
  counts.predicates = row_chunks;
  counts.matrix_loads = row_chunks;
  counts.arithmetic = row_chunks;
  counts.flat_stores = row_chunks;
  return counts;
}

A5VectorCounts CountA5CastArithmetic(const A5PointwiseTraversal& traversal, bool widening) {
  auto counts = CountA5UnaryArithmetic(traversal);
  if (!widening && traversal.rows > 1) {
    // Native dynamic-valid TCVT narrowing handles two FP32 registers at
    // once with a deinterleaving load and an OR of the two conversion results.
    const auto per_row = traversal.full_chunks / 2 + (traversal.full_chunks % 2 || traversal.tail_columns);
    const auto chunks = per_row * traversal.rows;
    counts.chunk_iterations = chunks;
    counts.predicates = chunks;
    counts.matrix_loads = chunks;
    counts.arithmetic = 2 * chunks;
    counts.lane_rearrangements = chunks;
    counts.flat_stores = chunks;
  }
  ++counts.predicates;  // The native conversion uses a reusable full source predicate.
  return counts;
}

uint64_t GetA5PackedRowGroupSize(const VecNzGeometry& geometry) {
  const auto columns = geometry.columns;
  if (columns < 8) return 0;
  const auto lanes = kA5NzPanelsPerRegister * geometry.panel_columns;
  const auto group = lanes / columns;
  return lanes % columns == 0 && group >= 2 && group <= 8 ? group : 0;
}

A5VectorCounts CountA5RowArithmetic(const A5PointwiseTraversal& traversal, const VecNzGeometry& geometry) {
  if (const auto group = GetA5PackedRowGroupSize(geometry); group != 0) {
    // TRowExpandBinOps_1D_PackedShortRows runs with one shared full predicate.
    // Each group combines BRC results with one predicate and select per
    // additional row, followed by one arithmetic operation and store.
    const auto groups = traversal.rows / group;
    const auto tail = traversal.rows % group;
    A5VectorCounts counts;
    counts.chunk_iterations = groups + tail;
    counts.predicates = 1 + groups * (group - 1) + tail;
    counts.coefficient_loads = traversal.rows;
    counts.selects = groups * (group - 1);
    counts.matrix_loads = groups + tail;
    counts.arithmetic = groups + tail;
    counts.flat_stores = groups + tail;
    return counts;
  }
  auto counts = CountA5UnaryArithmetic(traversal);
  counts.coefficient_loads = traversal.rows;
  return counts;
}

A5VectorCounts CountA5BinaryArithmetic(const A5PointwiseTraversal& traversal) {
  // Tile emission uses dynamic valid columns, so TBinOp.hpp selects the
  // default 2D NoPostUpdate traversal. Both matrix loads run in the inner loop.
  const auto row_chunks = traversal.rows * (traversal.full_chunks + (traversal.tail_columns != 0));
  A5VectorCounts counts;
  counts.row_iterations = traversal.rows;
  counts.chunk_iterations = row_chunks;
  counts.predicates = row_chunks;
  counts.matrix_loads = 2 * row_chunks;
  counts.arithmetic = row_chunks;
  counts.flat_stores = row_chunks;
  return counts;
}

A5VectorCounts CountA5ColumnArithmetic(const A5PointwiseTraversal& traversal) {
  // Both A5 2D paths in TColExpandBinOp.hpp issue the same work. The
  // singleton operand is reloaded for each row of each register chunk.
  auto counts = CountA5BinaryArithmetic(traversal);
  counts.matrix_loads /= 2;
  counts.row_loads = counts.matrix_loads;
  return counts;
}

A5VectorCounts CountA5VecNzPack(const VecNzPack& pack) {
  // TMovNd2NzLoop (TMov.hpp) sets one predicate per chunk around a row loop.
  const auto chunks = pack.geometry.register_chunks;
  const auto row_chunks = pack.geometry.rows * chunks;
  A5VectorCounts counts;
  counts.row_iterations = row_chunks;
  counts.chunk_iterations = chunks;
  counts.predicates = chunks;
  counts.matrix_loads = row_chunks;
  counts.block_stores = row_chunks;
  counts.unstaggered_panel_addresses = CountUnstaggeredPanelAddresses(pack.geometry, chunks);
  return counts;
}

A5VectorCounts CountA5DirectPointwise(const VecNzGeometry& geometry, const A5PointwiseTraversal& traversal,
                                      const std::vector<std::optional<ir::Projection>>& projections,
                                      bool arithmetic) {
  // One outer loop over complete register chunks and a separate bounded
  // tail. Each (0,j) input is read once per chunk, outside the row loop.
  const bool tail = traversal.tail_columns != 0;
  const bool full = traversal.full_chunks != 0;
  const auto full_work = traversal.rows * traversal.full_chunks;
  const auto work = full_work + (tail ? traversal.rows : 0);
  constexpr ir::Projection kBroadcastRow{ir::Index::Zero, ir::Index::Column};
  const auto row_inputs =
      static_cast<uint64_t>(std::count(projections.begin(), projections.end(), kBroadcastRow));
  constexpr ir::Projection kMatrix{ir::Index::Row, ir::Index::Column};
  const auto matrix_inputs =
      static_cast<uint64_t>(std::count(projections.begin(), projections.end(), kMatrix));
  A5VectorCounts counts;
  counts.row_iterations = work;
  counts.chunk_iterations = traversal.full_chunks;
  counts.predicates = static_cast<uint64_t>(full) + tail;
  counts.matrix_loads = full_work * matrix_inputs;
  counts.row_loads = traversal.full_chunks * row_inputs;
  // The checked one-lane load and broadcast become one BRC instruction.
  counts.coefficient_loads =
      work * static_cast<uint64_t>(std::count(projections.begin(), projections.end(), ir::kRowCoefficient));
  counts.gathers = tail ? traversal.rows * matrix_inputs + row_inputs : 0;
  counts.arithmetic = arithmetic ? work : 0;
  counts.block_stores = work;
  counts.index_generations = tail;
  counts.unstaggered_panel_addresses = CountUnstaggeredPanelAddresses(geometry, traversal.full_chunks + tail);
  return counts;
}

A5FifoCounts CountA5VecNzTransfer(const VecNzTransfer& transfer) {
  return {transfer.source.logical_bytes, transfer.source.panels,
          transfer.source.logical_bytes / kA5NzBlockBytes, transfer.source_gap_blocks,
          transfer.destination_gap_blocks};
}

std::optional<layout::Estimate> PriceA5Vector(const A5VectorCounts& work, const A5VectorRates& rates) {
  return Price({{1, rates.invocation},
                {work.row_iterations, rates.row_loop},
                {work.chunk_iterations, rates.chunk_loop},
                {work.predicates, rates.predicate},
                {work.matrix_loads, rates.load},
                {work.row_loads, rates.load},
                {work.coefficient_loads, rates.load},
                {work.selects, rates.select},
                {work.lane_rearrangements, rates.lane_rearrangement},
                {work.gathers, rates.gather},
                {work.scatters, rates.scatter},
                {work.arithmetic, rates.arithmetic},
                {work.scalar_operations, rates.scalar_arithmetic},
                {work.flat_stores, rates.flat_store},
                {work.block_stores, rates.block_store},
                {work.index_generations, rates.index_generation},
                {work.unstaggered_panel_addresses, rates.unstaggered_panel_address}});
}

std::optional<layout::Estimate> PriceA5Transpose(uint64_t rows, uint64_t columns, uint64_t element_bytes,
                                                 const A5VectorRates& rates) {
  // A5 TTransTile selects row-wise load/scatter for a wide input and
  // column-wise gather/store otherwise. B8 uses the half-register path.
  const bool scatter = rows < columns;
  const uint64_t lanes = 256 / std::max<uint64_t>(element_bytes, 2);
  const auto outer = scatter ? rows : columns;
  const auto inner = scatter ? columns : rows;
  const auto chunks = outer * ((inner + lanes - 1) / lanes);
  A5VectorCounts counts;
  counts.row_iterations = outer;
  counts.chunk_iterations = chunks - outer;  // The last chunk is outside the inner loop.
  counts.predicates = 2;
  counts.index_generations = chunks;
  counts.arithmetic = 3 * chunks;  // clamp, scale and offset the indices
  counts.matrix_loads = scatter ? chunks : 0;
  counts.scatters = scatter ? chunks : 0;
  counts.gathers = scatter ? 0 : chunks;
  counts.flat_stores = scatter ? 0 : chunks;
  return PriceA5Vector(counts, rates);
}

std::optional<layout::Estimate> PriceA5OrderedColumn(const A5PointwiseTraversal& traversal,
                                                     const A5VectorRates& rates) {
  // Default A5 TColExpand.hpp uses PostUpdate. It loads the scale and
  // creates a predicate once per chunk around the row store loop, including
  // the last masked chunk.
  const auto chunks = traversal.full_chunks + (traversal.tail_columns != 0);
  const auto row_chunks = traversal.rows * chunks;
  A5VectorCounts expand;
  expand.row_iterations = row_chunks;
  expand.chunk_iterations = chunks;
  expand.row_loads = chunks;
  expand.predicates = chunks;
  expand.flat_stores = row_chunks;
  const auto first = PriceA5Vector(expand, rates);
  const auto second = PriceA5Vector(CountA5BinaryArithmetic(traversal), rates);
  if (!first || !second || !std::isfinite(first->recurring_cycles + second->recurring_cycles)) {
    return std::nullopt;
  }
  return layout::Estimate{0, first->recurring_cycles + second->recurring_cycles};
}

std::optional<layout::Estimate> PriceA5VecNzPack(const VecNzPack& pack, const A5VectorRates& rates) {
  return PriceA5Vector(CountA5VecNzPack(pack), rates);
}

std::optional<layout::Estimate> PriceA5VecNzTransfer(const VecNzTransfer& transfer,
                                                     const A5FifoRates& rates) {
  // copy_ubuf_to_cbuf sees the gap only between bursts. It does not transfer
  // those blocks, so only the payload is charged the block coefficient.
  const auto counts = CountA5VecNzTransfer(transfer);
  if (!counts.bursts || !counts.blocks) return std::nullopt;
  const auto gaps = counts.bursts - 1;
  return Price({{1, rates.invocation},
                {counts.bursts, rates.burst},
                {counts.blocks, rates.block},
                {gaps * counts.source_gap_blocks, rates.source_gap},
                {gaps * counts.destination_gap_blocks, rates.destination_gap}});
}

}  // namespace pypto::backend
