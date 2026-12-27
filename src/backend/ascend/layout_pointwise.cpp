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

#include <algorithm>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "src/backend/ascend/ordinary_pointwise.h"

namespace pypto::backend {

ir::CallPtr BindA5PointwiseLayouts(const ir::CallPtr& call, const ir::TileTypePtr& result,
                                   const std::vector<std::pair<size_t, layout::Representation>>& nz_inputs) {
  if (!call || !result) return nullptr;
  auto args = call->args_;
  for (const auto& [slot, representation] : nz_inputs) {
    if (slot >= args.size() || args[slot] != call->args_[slot]) return nullptr;
    const auto original = ir::AsVarLike(args[slot]);
    if (!original) return nullptr;
    const auto type = MakeVecNzTile(ir::As<ir::TileType>(original->GetType()), representation.compact);
    const auto geometry = GetVecNzGeometry(type);
    if (!geometry || !(geometry->representation == representation)) return nullptr;
    // Preserve equality of repeated occurrences when both read the same representation.
    const auto existing = std::find_if(nz_inputs.begin(), nz_inputs.end(), [&](const auto& binding) {
      return binding.first < slot && call->args_[binding.first] == original &&
             binding.second == representation && args[binding.first] != original;
    });
    args[slot] = existing == nz_inputs.end()
                     ? std::make_shared<ir::Var>(original->name_hint_, type, original->span_)
                     : args[existing->first];
  }
  return std::make_shared<ir::Call>(call->op_, std::move(args), call->kwargs_, call->attrs_, result,
                                    call->span_);
}

std::optional<layout::OperationDescription> DescribeA5Pointwise(
    const Backend& backend, const ir::CallPtr& call, const ir::TileTypePtr& result,
    const layout::OperationFacts& facts, const A5LayoutPricing& pricing, bool defines_valid_result,
    std::optional<A5VectorCounts> bounded_native_work) {
  const auto* access = facts.access ? std::get_if<ir::PointwiseSiteAccess>(&*facts.access) : nullptr;
  if (!access || !facts.output || !facts.output->fresh || facts.inputs.size() != call->args_.size()) {
    return std::nullopt;
  }
  const bool external = std::any_of(facts.inputs.begin(), facts.inputs.end(),
                                    [](const auto& input) { return input.ordinary_external_read; });
  // A proven external operand can only use its original native binding.
  // Its estimate does not require any configured writer or NZ geometry.
  const auto analyzed = external ? std::nullopt : AnalyzePointwise(backend, call, result);
  if (external ? !bounded_native_work : !analyzed || !analyzed->ordinary_legal) return std::nullopt;

  const auto bytes = external ? ir::utils::StaticPhysicalAllocationBytes(result, ir::MemorySpace::Vec, backend)
                              : std::optional{analyzed->writer.geometry.logical_bytes};
  if (!bytes) return std::nullopt;
  const bool expands = analyzed && analyzed->ordered_broadcast;
  const layout::ResultStorage storage{bytes, false};
  layout::OperationDescription description{
      {storage, expands ? layout::FixedSiteMemory{} : layout::kNoExtraWorkspace, defines_valid_result}, {}};

  std::vector<layout::InputPort> ports;
  std::vector<size_t> disjoint_slots;
  for (size_t slot = 0; slot < access->inputs.size(); ++slot) {
    if (!access->inputs[slot]) continue;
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
  if (expands) ordinary_temps.push_back({ir::MemorySpace::Vec, *bytes, 0, 0, std::nullopt});
  const auto native = analyzed ? analyzed->native_work : std::nullopt;
  if (external) {
    ordinary_price = PriceA5Vector(*bounded_native_work, pricing.vector);
  } else if (native) {
    ordinary_price = expands ? PriceA5OrderedColumn(*native->expansion, native->arithmetic, pricing.vector)
                             : PriceA5Vector(native->arithmetic, pricing.vector);
  }
  layout::Work original{layout::WorkKind::Pointwise, {}, {}, layout::Lowering::KeepOriginal, ordinary_price};
  description.offers.push_back({ports,
                                facts.output->declared,
                                {{original}, storage, std::move(ordinary_temps),
                                 external || (native && native->bounded_loads)},
                                true,
                                {}});
  if (!ordinary_price || external) return description;
  const auto& pointwise = *analyzed;

  constexpr ir::Projection kMatrix{ir::Index::Row, ir::Index::Column};
  using CandidateInputs = std::vector<std::pair<size_t, layout::Representation>>;
  std::vector<CandidateInputs> tuples(1);  // The unchanged input tuple.
  const auto pitches = {ir::CompactMode::null, ir::CompactMode::row_plus_one};
  for (const auto pitch : pitches) {
    CandidateInputs uniform;
    for (const auto slot : disjoint_slots) {
      if (pointwise.writer.projections[slot] != kMatrix) continue;
      const auto operand = ir::AsVarLike(call->args_[slot]);
      const auto input = operand ? ir::As<ir::TileType>(operand->GetType()) : nullptr;
      const auto geometry = GetVecNzGeometry(MakeVecNzTile(input, pitch));
      if (!input || input->memref_ || !geometry) {
        continue;
      }
      uniform.emplace_back(slot, geometry->representation);
    }
    // Vary one distinct matrix source at a time, preserving repeated
    // occurrences as separate slots that request the same representation.
    // A binary writer also supports reading both sources at a uniform
    // pitch. Output pitch is independent. These tuples declare reader
    // requirements. The instance checks which source can supply each use.
    if (uniform.size() == 2 && call->args_[uniform[0].first] != call->args_[uniform[1].first]) {
      for (const auto& source : uniform) tuples.push_back({source});
    }
    if (!uniform.empty()) tuples.push_back(std::move(uniform));
  }
  for (const auto pitch : pitches) {
    const auto type = MakeVecNzTile(result, pitch);
    if (!type) continue;
    for (const auto& tuple : tuples) {
      const auto typed = BindA5PointwiseLayouts(call, type, tuple);
      if (!typed) continue;
      const auto match =
          MatchConfiguredPointwise(backend, typed, facts.context, tuple.empty() ? &pointwise : nullptr);
      if (!match) continue;
      const auto price = PriceA5Vector(match->work, pricing.vector);
      if (!price) continue;
      auto inputs = ports;
      for (size_t i = 0; i < disjoint_slots.size(); ++i) {
        const size_t slot = disjoint_slots[i];
        if (slot >= match->nz_inputs.size() || !match->nz_inputs[slot]) continue;
        const auto& geometry = *match->nz_inputs[slot];
        auto& port = inputs[i];
        const auto authored = port.layout;
        port.layout = geometry.representation;
        port.owned_bytes = geometry.storage_bytes;
        // Conversion is separate work. The instance may route this
        // occurrence from its authored flat producer only if it can bind
        // and price an actual flat-to-NZ conversion.
        if (CanConvertA5VecNz(facts.context)) {
          port.native = false;
          port.sources = std::vector{port.layout, authored};
        }
      }
      layout::Work action{layout::WorkKind::Pointwise, {}, {}, layout::Lowering::Configured, price};
      action.configured_result = type;
      description.offers.push_back({std::move(inputs),
                                    match->geometry.representation,
                                    {{std::move(action)},
                                     {match->geometry.storage_bytes, false},
                                     std::vector<layout::Temporary>{},
                                     true},
                                    false,
                                    disjoint_slots});
    }
  }
  return description;
}

}  // namespace pypto::backend
