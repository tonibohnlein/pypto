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
  const auto& native = pointwise.native_work;
  const bool expands = pointwise.ordered_broadcast;

  const layout::ResultStorage storage{geometry.logical_bytes, false};
  layout::OperationDescription description{
      {storage, expands ? layout::FixedSiteMemory{} : layout::kNoExtraWorkspace, defines_valid_result}, {}};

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

  std::optional<layout::Estimate> ordinary_price;
  std::vector<layout::Temporary> ordinary_temps;
  if (expands) {
    ordinary_temps.push_back({ir::MemorySpace::Vec, geometry.logical_bytes, 0, 0, std::nullopt});
  }
  if (native) {
    ordinary_price = expands ? PriceA5OrderedColumn(*native->expansion, native->arithmetic, pricing.vector)
                             : PriceA5Vector(native->arithmetic, pricing.vector);
  }
  layout::Work original{layout::WorkKind::Pointwise, {}, {}, layout::Lowering::KeepOriginal, ordinary_price};
  description.offers.push_back(
      {ports,
       facts.output->declared,
       {{original}, storage, std::move(ordinary_temps), native && native->bounded_loads},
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
    const auto price = PriceA5Vector(match->work, pricing.vector);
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
