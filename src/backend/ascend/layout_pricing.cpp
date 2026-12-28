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

#include "pypto/core/logging.h"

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

}  // namespace

void A5MemoryIssues::Add(A5MemoryIssue group) {
  if (!group.repetitions) return;
  INTERNAL_CHECK(size < groups.size()) << "A5 work description exceeds the full/tail issue bound";
  groups[size++] = group;
}

A5MemoryIssue A5BlockIssue(const VecNzGeometry& geometry, A5IssueGroup group, uint64_t issue_lanes,
                           std::optional<size_t> slot) {
  return {slot,
          A5AccessMode::Block,
          kA5NzBlockBytes / geometry.panel_columns,
          issue_lanes,
          group.lanes,
          group.lanes / geometry.panel_columns,
          geometry.panel_step_bytes,
          geometry.rows * group.repetitions};
}

void CountA5BlockStore(A5VectorCounts& counts, const A5MemoryIssue& issue, ir::CompactMode compact) {
  counts.block_stores += issue.repetitions;
  // Keep the legacy plain-pitch proxy separate from the real panel stride.
  if (compact == ir::CompactMode::null && issue.panels > 0) {
    counts.unstaggered_panel_addresses += issue.repetitions * (issue.panels - 1);
  }
}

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

static A5VectorCounts CountPack(const VecNzPack& pack, A5MemoryIssues* accesses) {
  // TMovNd2NzLoop (TMov.hpp) sets one predicate per chunk around a row loop.
  const auto& geometry = pack.geometry;
  const auto traversal = MakeA5PointwiseTraversal(geometry);
  const auto chunks = geometry.register_chunks;
  const auto bytes = kA5NzBlockBytes / geometry.panel_columns;
  A5VectorCounts counts;
  counts.row_iterations = geometry.rows * chunks;
  counts.chunk_iterations = chunks;
  counts.predicates = chunks;
  for (const auto& group : traversal.IssueGroups()) {
    if (!group.repetitions) continue;
    // The load reads a full register even when the store is predicated.
    const auto lanes = traversal.chunk_columns;
    const auto store = A5BlockIssue(geometry, group, lanes, std::nullopt);
    if (accesses) {
      accesses->Add({0, A5AccessMode::Contiguous, bytes, lanes, lanes, 0, bytes, store.repetitions});
      accesses->Add(store);
    }
    counts.matrix_loads += store.repetitions;
    CountA5BlockStore(counts, store, geometry.representation.compact);
  }
  return counts;
}

A5VectorCounts CountA5VecNzPack(const VecNzPack& pack) { return CountPack(pack, nullptr); }

A5VectorWork DescribeA5VecNzPackWork(const VecNzPack& pack) {
  A5MemoryIssues accesses;
  const auto counts = CountPack(pack, &accesses);
  return {counts, accesses};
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
                {work.block_loads, rates.block_load},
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

bool FitsA5Transpose(uint64_t rows, uint64_t cols, uint64_t bytes) {
  if ((bytes != 1 && bytes != 2 && bytes != 4) || rows == 0 || cols == 0 || rows > UINT16_MAX ||
      cols > UINT16_MAX || rows % (32 / bytes) || cols % (32 / bytes)) {
    return false;
  }
  // TTRANS uses uint16 loop counters and B8/B16 or B32 indices.
  const auto index_limit = bytes == 4 ? UINT32_MAX : UINT16_MAX;
  return rows * cols - 1 <= index_limit;
}

bool FitsA5FlatTranspose(uint64_t rows, uint64_t cols, uint64_t bytes) {
  // The wide input path uses scatter and needs whole vector registers.
  return FitsA5Transpose(rows, cols, bytes) && (rows >= cols || cols % A5TransposeIssueLanes(bytes) == 0);
}

static A5VectorCounts CountTranspose(uint64_t rows, uint64_t columns, uint64_t element_bytes,
                                     A5MemoryIssues* accesses) {
  // A5 TTransTile selects row-wise load/scatter for a wide input and
  // column-wise gather/store otherwise. B8 uses the half-register path.
  const bool scatter = rows < columns;
  const auto lanes = A5TransposeIssueLanes(element_bytes);
  const auto outer = scatter ? rows : columns;
  const auto inner = scatter ? columns : rows;
  const A5PointwiseTraversal traversal{outer, inner / lanes, inner % lanes, lanes};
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
  if (!accesses) return counts;
  for (const auto& group : traversal.IssueGroups()) {
    const auto repetitions = outer * group.repetitions;
    accesses->Add({0, scatter ? A5AccessMode::Contiguous : A5AccessMode::Gather, element_bytes, lanes,
                   scatter ? lanes : group.lanes, 0, element_bytes * (scatter ? 1 : columns), repetitions});
    accesses->Add({std::nullopt, scatter ? A5AccessMode::Scatter : A5AccessMode::Contiguous, element_bytes,
                   lanes, group.lanes, 0, element_bytes * (scatter ? rows : 1), repetitions});
  }
  return counts;
}

A5VectorWork DescribeA5TransposeWork(uint64_t rows, uint64_t columns, uint64_t element_bytes) {
  A5MemoryIssues accesses;
  const auto counts = CountTranspose(rows, columns, element_bytes, &accesses);
  return {counts, accesses};
}

std::optional<layout::Estimate> PriceA5Transpose(uint64_t rows, uint64_t columns, uint64_t element_bytes,
                                                 const A5VectorRates& rates) {
  return PriceA5Vector(CountTranspose(rows, columns, element_bytes, nullptr), rates);
}

A5VectorCounts CountA5OrderedColumnExpansion(const A5PointwiseTraversal& traversal) {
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
  return expand;
}

std::optional<layout::Estimate> PriceA5OrderedColumn(const A5VectorCounts& expansion,
                                                     const A5VectorCounts& arithmetic,
                                                     const A5VectorRates& rates) {
  const auto first = PriceA5Vector(expansion, rates);
  const auto second = PriceA5Vector(arithmetic, rates);
  if (!first || !second || !std::isfinite(first->recurring_cycles + second->recurring_cycles)) {
    return std::nullopt;
  }
  return layout::Estimate{0, first->recurring_cycles + second->recurring_cycles};
}

std::optional<layout::Estimate> PriceA5VecNzPack(const VecNzPack& pack, const A5VectorRates& rates) {
  return PriceA5Vector(CountA5VecNzPack(pack), rates);
}

std::optional<A5FifoCounts> CountA5AccFifo(uint64_t payload_bytes) {
  if (!payload_bytes || payload_bytes % kA5NzBlockBytes) return std::nullopt;
  // One FIXPIPE writes the full contiguous slot in either layout.
  return A5FifoCounts{payload_bytes, 1, payload_bytes / kA5NzBlockBytes, 0, 0};
}

namespace {

std::optional<layout::Estimate> PriceA5Fifo(const A5FifoCounts& counts, const A5FifoRates& rates) {
  // copy_ubuf_to_cbuf sees the gap only between bursts. It does not transfer
  // those blocks, so only the payload is charged the block coefficient.
  if (!counts.bursts || !counts.blocks) return std::nullopt;
  const auto gaps = counts.bursts - 1;
  return Price({{1, rates.invocation},
                {counts.bursts, rates.burst},
                {counts.blocks, rates.block},
                {gaps * counts.source_gap_blocks, rates.source_gap},
                {gaps * counts.destination_gap_blocks, rates.destination_gap}});
}

}  // namespace

std::optional<layout::Estimate> PriceA5AccFifo(uint64_t payload_bytes, const A5FifoRates& rates) {
  const auto counts = CountA5AccFifo(payload_bytes);
  return counts ? PriceA5Fifo(*counts, rates) : std::nullopt;
}

A5FifoWork DescribeA5VecNzTransferWork(const VecNzTransfer& transfer) {
  return {CountA5VecNzTransfer(transfer),
          ir::MemorySpace::Vec,
          ir::MemorySpace::Mat,
          ir::TileLayout::col_major,
          ir::TileLayout::col_major,
          kA5NzBlockBytes / transfer.source.panel_columns,
          transfer.source.panel_step_bytes,
          kA5NzBlockBytes * (transfer.source.rows + transfer.destination_gap_blocks)};
}

std::optional<layout::Estimate> PriceA5VecNzTransfer(const VecNzTransfer& transfer,
                                                     const A5FifoRates& rates) {
  return PriceA5Fifo(CountA5VecNzTransfer(transfer), rates);
}

std::optional<layout::Estimate> PriceA5ActionWork(const A5ActionWork& work, const A5LayoutPricing& rates) {
  if (const auto* vector = std::get_if<A5VectorWork>(&work)) {
    return PriceA5Vector(vector->counts, rates.vector);
  }
  if (const auto* fifo = std::get_if<A5FifoWork>(&work)) return PriceA5Fifo(fifo->counts, rates.fifo);
  if (const auto* ordered = std::get_if<A5OrderedWork>(&work)) {
    return PriceA5OrderedColumn(ordered->expansion.counts, ordered->arithmetic.counts, rates.vector);
  }
  return layout::Estimate{0, 0};
}

}  // namespace pypto::backend
