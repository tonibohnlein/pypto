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

#include "src/backend/ascend/layout_pointwise.h"

#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/kind_traits.h"
#include "src/backend/ascend/ordinary_pointwise.h"

namespace pypto::backend {

std::optional<layout::OperationDescription> DescribeA5Pointwise(
    const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& result,
    const layout::OperationFacts& facts, const A5LayoutPricing& pricing, bool defines_valid_result) {
  if (!facts.access || !facts.output || !facts.output->fresh) {
    return std::nullopt;
  }
  const auto analyzed = AnalyzePointwise(backend, call, result);
  if (!analyzed || !analyzed->ordinary_legal || facts.inputs.size() != call->args_.size())
    return std::nullopt;
  const auto& pointwise = *analyzed;
  const auto& geometry = pointwise.writer.geometry;
  const auto& traversal = pointwise.writer.traversal;

  const layout::ResultStorage storage{geometry.logical_bytes, false};
  layout::OperationDescription description{
      {storage, pointwise.ordered_broadcast ? layout::FixedSiteMemory{} : layout::kNoExtraWorkspace,
       defines_valid_result},
      {}};

  std::vector<layout::InputPort> ports;
  std::vector<size_t> disjoint_slots;
  for (size_t slot = 0; slot < pointwise.writer.projections.size(); ++slot) {
    if (!pointwise.writer.projections[slot]) continue;
    const auto& input = facts.inputs[slot];
    if (!input.tensor || !input.tensor->fresh ||
        input.initialization != layout::OperandInitialization::Defined) {
      return std::nullopt;
    }
    ports.push_back({input.tensor->declared, true, std::nullopt});
    disjoint_slots.push_back(slot);
  }

  const auto chunks = traversal.full_chunks + (traversal.tail_columns != 0);
  const bool ordinary_supported = traversal.rows <= std::numeric_limits<uint16_t>::max() &&
                                  chunks <= std::numeric_limits<uint16_t>::max();
  std::optional<layout::Estimate> ordinary_price;
  std::vector<layout::Temporary> ordinary_temps;
  if (pointwise.ordered_broadcast) {
    ordinary_temps.push_back({ir::MemorySpace::Vec, geometry.logical_bytes, 0, 0, std::nullopt});
  }
  if (ordinary_supported) {
    if (pointwise.ordered_broadcast) {
      ordinary_price = PriceA5OrderedColumn(traversal, pricing.vector);
    } else {
      auto counts = pointwise.writer.cast       ? CountA5CastArithmetic(traversal, pointwise.writer.widening)
                    : pointwise.row_coefficient ? CountA5RowArithmetic(traversal, geometry)
                    : ports.size() == 1         ? CountA5UnaryArithmetic(traversal)
                    : pointwise.broadcast_row   ? CountA5ColumnArithmetic(traversal)
                                                : CountA5BinaryArithmetic(traversal);
      counts.scalar_operations = pointwise.writer.negate_operand && pointwise.writer.runtime_scalar;
      ordinary_price = PriceA5Vector(counts, pricing.vector);
    }
  }
  const auto row_group = pointwise.row_coefficient ? GetA5PackedRowGroupSize(geometry) : 0;
  const auto lanes = traversal.chunk_columns;
  const bool bounded_loads =
      pointwise.writer.cast && !pointwise.writer.widening && traversal.rows > 1
          ? geometry.columns % (2 * lanes) == 0
          : traversal.tail_columns == 0 || (row_group && traversal.rows % row_group == 0);
  layout::Work original{layout::WorkKind::Pointwise, {}, {}, layout::Lowering::KeepOriginal, ordinary_price};
  description.offers.push_back(
      {ports,
       facts.output->declared,
       {{original}, storage, std::move(ordinary_temps), ordinary_supported && bounded_loads},
       true,
       {}});
  if (!ordinary_price) return description;

  for (const auto pitch : {ir::CompactMode::null, ir::CompactMode::row_plus_one}) {
    const auto type = MakeVecNzTile(result, pitch);
    if (!type) continue;
    const auto typed =
        std::make_shared<ir::Call>(call->op_, call->args_, call->kwargs_, call->attrs_, type, call->span_);
    const auto match = MatchConfiguredPointwise(backend, typed, facts.context, &pointwise);
    if (!match) continue;
    auto counts = CountA5DirectPointwise(match->geometry, match->traversal, match->projections);
    counts.scalar_operations = match->negate_operand && match->runtime_scalar;
    if (match->cast) {
      counts.lane_rearrangements = match->widening ? counts.gathers : counts.block_stores;
      counts.predicates = match->widening ? counts.predicates + 1 + (match->traversal.tail_columns != 0)
                                          : 2 * counts.predicates;
    }
    const auto price = PriceA5Vector(counts, pricing.vector);
    if (!price) continue;
    layout::Work action{layout::WorkKind::Pointwise, {}, {}, layout::Lowering::Configured, price};
    action.configured_result = type;
    description.offers.push_back({ports,
                                  match->geometry.representation,
                                  {{std::move(action)},
                                   {match->geometry.storage_bytes, false},
                                   std::vector<layout::Temporary>{},
                                   true},
                                  false,
                                  disjoint_slots});
  }
  return description;
}

}  // namespace pypto::backend
