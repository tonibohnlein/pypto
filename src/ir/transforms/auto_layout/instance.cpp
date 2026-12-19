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

#include "src/ir/transforms/auto_layout/instance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/transform_utils.h"

namespace pypto::ir::auto_layout {

namespace {

using backend::layout::ExecutionContext;
using backend::layout::Lowering;
using backend::layout::OperationFacts;
using backend::layout::PlacementFacts;

constexpr size_t kLayoutLimit = 64;
constexpr uint64_t Bit(uint16_t layout) { return uint64_t{1} << layout; }

std::optional<uint64_t> FixedBytes(const LayoutTensor& tensor) {
  if (const auto& memref = tensor.storage.memref) {
    // An unresolved slotted declaration does not encode the stride or the
    // full reservation. The member's byte count alone is insufficient.
    if (memref->slot_count_ != 1 || !memref->size_) return std::nullopt;
    const auto offset = transform_utils::EvalConstInt(memref->byte_offset_);
    if (!offset || *offset < 0 || memref->size_ > UINT64_MAX - static_cast<uint64_t>(*offset))
      return std::nullopt;
    return static_cast<uint64_t>(*offset) + memref->size_;
  }
  const auto& type = tensor.descriptor;
  const auto view = tile_view_semantics::GetEffectiveTileView(*type);
  if (!type->memory_space_ || tensor.storage.window || !view.stride.empty() ||
      (view.start_offset && transform_utils::EvalConstInt(view.start_offset) != 0)) {
    return std::nullopt;
  }
  return utils::StaticPhysicalAllocationBytes(type, *type->memory_space_);
}

bool OpaqueExecution(const LayoutSite& site) {
  return site.boundary == Boundary::Call || site.boundary == Boundary::Submit || site.opaque_execution ||
         As<InlineStmt>(site.statement);
}

std::optional<TensorFacts> Describe(const LayoutTensor& value) {
  const auto& type = *value.descriptor;
  const auto view = tile_view_semantics::GetEffectiveTileView(type);
  if (!type.memory_space_ || type.shape_.size() != 2 || view.valid_shape.size() != 2 ||
      value.storage.window || !view.stride.empty() ||
      (view.start_offset && transform_utils::EvalConstInt(view.start_offset) != 0)) {
    return std::nullopt;
  }
  TensorFacts facts{
      {*type.memory_space_, view.blayout, view.slayout, view.fractal, 0, view.pad, view.compact},
      type.dtype_,
      {},
      {},
      value.storage.fresh};
  for (size_t axis = 0; axis < facts.shape.size(); ++axis) {
    const auto extent = transform_utils::EvalConstInt(type.shape_[axis]);
    const auto valid = transform_utils::EvalConstInt(view.valid_shape[axis]);
    if (!extent || *extent <= 0 || !valid || *valid < 0 || *valid > *extent) return std::nullopt;
    facts.shape[axis] = static_cast<uint64_t>(*extent);
    facts.valid[axis] = static_cast<uint64_t>(*valid);
  }
  return facts;
}

bool Accepts(const InputPort& port, const Representation& source) {
  if (port.native && !(source == port.layout)) return false;
  return !port.sources ||
         std::find(port.sources->begin(), port.sources->end(), source) != port.sources->end();
}

bool CompleteRecipe(const Recipe& recipe) {
  if (recipe.actions.empty() || !recipe.temporaries ||
      (recipe.output.borrowed ? recipe.output.bytes.has_value()
                              : (!recipe.output.bytes || *recipe.output.bytes == 0))) {
    return false;
  }
  return std::all_of(recipe.temporaries->begin(), recipe.temporaries->end(), [&](const Temporary& tmp) {
    return tmp.first_action <= tmp.last_action && tmp.last_action < recipe.actions.size();
  });
}

bool ImplementationRecipe(const SiteAccess& access, const Offer& offer) {
  if (!CompleteRecipe(offer.recipe)) return false;
  auto execution = offer.inputs;
  std::vector<bool> adapted(execution.size());
  const auto& actions = offer.recipe.actions;
  for (size_t i = 0; i + 1 < actions.size(); ++i) {
    const auto& action = actions[i];
    if (action.kind != WorkKind::Repack || action.lowering != Lowering::Explicit || !action.argument ||
        *action.argument >= execution.size() || !action.execution_layout || action.scalar_op) {
      return false;
    }
    auto& port = execution[*action.argument];
    if (!port.native || adapted[*action.argument] || port.layout.space != action.execution_layout->space) {
      return false;
    }
    const auto backing = std::count_if(
        offer.recipe.temporaries->begin(), offer.recipe.temporaries->end(), [&](const Temporary& temporary) {
          return temporary.adapted_argument == action.argument &&
                 temporary.space == action.execution_layout->space && temporary.bytes > 0 &&
                 temporary.first_action == i && temporary.last_action == actions.size() - 1;
        });
    if (backing != 1) return false;
    adapted[*action.argument] = true;
    port.layout = *action.execution_layout;
  }
  for (const auto& temporary : *offer.recipe.temporaries) {
    if (!temporary.adapted_argument) continue;
    if (*temporary.adapted_argument >= adapted.size() || !adapted[*temporary.adapted_argument] ||
        temporary.first_action == actions.size() - 1 ||
        actions[temporary.first_action].argument != temporary.adapted_argument ||
        temporary.last_action != actions.size() - 1 || temporary.bytes == 0 ||
        temporary.space != actions[temporary.first_action].execution_layout->space) {
      return false;
    }
  }
  const auto& main = actions.back();
  if (main.argument || main.execution_layout ||
      (offer.recipe.output.borrowed && main.lowering != Lowering::KeepOriginal)) {
    return false;
  }
  if (const auto* pointwise = std::get_if<PointwiseSiteAccess>(&access)) {
    return main.kind == WorkKind::Pointwise && main.scalar_op == pointwise->scalar_op;
  }
  if (main.scalar_op || execution.size() != 1) return false;
  return main.kind == WorkKind::Transfer ||
         (main.kind == WorkKind::ByteCopy && execution[0].layout.SameAddressing(offer.output));
}

bool ConversionRecipe(const Recipe& recipe, const Representation& from, const Representation& to) {
  if (!CompleteRecipe(recipe) || recipe.actions.size() != 1 || recipe.output.borrowed) return false;
  if (std::any_of(recipe.temporaries->begin(), recipe.temporaries->end(),
                  [](const Temporary& temporary) { return temporary.adapted_argument.has_value(); })) {
    return false;
  }
  const auto& action = recipe.actions.front();
  if (action.argument || action.execution_layout || action.scalar_op ||
      action.lowering != Lowering::Explicit) {
    return false;
  }
  return action.kind == WorkKind::Repack || (action.kind == WorkKind::ByteCopy && from.SameAddressing(to));
}

struct PendingChoice {
  std::vector<InputPort> inputs;
  Representation output;
  bool declared;
  PricedRecipe recipe;
  Choice numeric;
};

struct PendingSite {
  SiteId site;
  ValueId output;
  std::vector<UseId> ports;
  std::vector<PendingChoice> choices;
  bool fixed = false;
};

struct Request {
  size_t site;
  size_t choice;
  size_t port;
};

double Cost(const PricedRecipe& recipe) {
  return std::accumulate(recipe.weighted_cycles.begin(), recipe.weighted_cycles.end(), 0.0);
}

}  // namespace

class InstanceBuilder {
 public:
  InstanceBuilder(LayoutAnalysis analysis, const backend::LayoutImplementation& target) : target_(target) {
    instance_.analysis_ = std::move(analysis);
  }

  LayoutInstance Build() {
    const auto& analysis = instance_.analysis_;
    if (analysis.tensors.size() > std::numeric_limits<ValueId>::max() ||
        analysis.sites.size() > std::numeric_limits<OpId>::max()) {
      Note(0, BuildIssue::Limit);
      return std::move(instance_);
    }
    if (!target_.DescribeOperation || !target_.DescribeConversion) {
      Note(0, BuildIssue::Baseline);
      return std::move(instance_);
    }
    for (const auto& tensor : analysis.tensors) {
      auto facts = Describe(tensor);
      instance_.layouts_.push_back({facts ? std::optional{facts->declared} : std::nullopt});
      facts_.push_back(std::move(facts));
      instance_.fixed_storage_.push_back({FixedBytes(tensor)});
    }
    instance_.fixed_scratch_unknown_.resize(analysis.sites.size());
    std::unordered_set<const Function*> split_functions;
    for (const auto& site : analysis.sites) {
      if (As<SplitAivScopeStmt>(site.statement)) {
        split_functions.insert(analysis.regions[site.region].function.get());
      }
    }
    for (const auto& region : analysis.regions) {
      auto axis = region.split_axis;
      if (!axis && region.enclosing_site)
        axis = contexts_[analysis.sites[*region.enclosing_site].region].split_axis;
      contexts_.push_back({region.function->func_type_, axis,
                           region.function->GetAttr<bool>(kAttrSplitAiv, false) ||
                               split_functions.count(region.function.get()) != 0});
    }
    for (SiteId id = 0; id < analysis.sites.size() && !limit_; ++id) CollectSite(id);
    if (limit_) return std::move(instance_);

    CreateValues();
    if (limit_) return std::move(instance_);
    AdmitConversions();
    FixLostBaselines();
    FreezeChoices();
    RetireUnusedConversions();
    if (!limit_ && BaselineLegal()) instance_.baseline_ = std::move(baseline_);
    if (!instance_.baseline_) Note(baseline_failure_.value_or(0), BuildIssue::Baseline);
    return std::move(instance_);
  }

 private:
  void Note(SiteId site, BuildIssue issue, std::optional<Conversion> copy = std::nullopt,
            std::optional<UseId> use = std::nullopt) {
    instance_.diagnostics_.push_back({site, issue, copy, use});
  }

  uint16_t Layout(ValueId value, const Representation& representation, SiteId site) {
    auto& layouts = instance_.layouts_[value];
    const auto found = std::find(layouts.begin(), layouts.end(), representation);
    if (found != layouts.end()) return static_cast<uint16_t>(found - layouts.begin());
    if (layouts.size() == kLayoutLimit) {
      if (!limit_) Note(site, BuildIssue::Limit);
      limit_ = true;
      return 0;
    }
    layouts.push_back(representation);
    return static_cast<uint16_t>(layouts.size() - 1);
  }

  std::optional<PricedRecipe> WeightRecipe(Recipe recipe, uint64_t executions) const {
    std::vector<double> weighted;
    weighted.reserve(recipe.actions.size());
    for (const auto& action : recipe.actions) {
      if (!action.estimate) return std::nullopt;
      const auto [setup, recurring] = *action.estimate;
      if (!std::isfinite(setup) || setup < 0 || !std::isfinite(recurring) || recurring < 0)
        return std::nullopt;
      const double cost = setup + static_cast<double>(executions) * recurring;
      if (!std::isfinite(cost)) return std::nullopt;
      weighted.push_back(cost);
    }
    PricedRecipe result{std::move(recipe), std::move(weighted)};
    if (!std::isfinite(Cost(result))) return std::nullopt;
    return result;
  }

  bool OfferLegal(const PendingSite& pending, const OperationFacts& facts, Offer& offer) const {
    if (offer.inputs.size() != pending.ports.size() || offer.output.space != facts.output->declared.space) {
      return false;
    }
    const auto& graph = instance_.analysis_;
    const auto& site = graph.sites[pending.site];
    const auto& storage = graph.tensors[pending.output].storage;
    if (offer.recipe.output.borrowed && (storage.memref || storage.alias_of || storage.window)) return false;
    if (!(offer.output == facts.output->declared) &&
        (!facts.output->fresh || offer.declared || offer.recipe.output.borrowed ||
         (!offer.recipe.actions.empty() && offer.recipe.actions.back().lowering == Lowering::KeepOriginal) ||
         storage.initialized.empty())) {
      return false;
    }
    for (size_t i = 0; i < offer.inputs.size(); ++i) {
      auto& port = offer.inputs[i];
      if (port.layout.space != facts.inputs[i].tensor->declared.space) return false;
      const auto& use = site.uses[pending.ports[i].occurrence];
      const auto& versions = graph.tensors[*use.tensor].storage.versions;
      if (use.fixed || !use.initialized || use.observed.data > versions.data ||
          use.observed.descriptor > versions.descriptor || use.observed.opaque > versions.opaque) {
        if (!offer.declared || !(port.layout == facts.inputs[i].tensor->declared)) return false;
        port.native = true;
      }
    }
    for (size_t slot : offer.disjoint_output_args) {
      // A fresh logical result is not a promise that downstream allocation
      // will keep a dead input disjoint from it during this instruction.
      if (slot >= pending.ports.size() || !site.uses[pending.ports[slot].occurrence].forbids_output_alias) {
        return false;
      }
    }
    return ImplementationRecipe(*site.access, offer);
  }

  void CollectSite(SiteId id) {
    const auto& graph = instance_.analysis_;
    const auto& site = graph.sites[id];
    const auto call = As<Call>(site.invocation);
    const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
    const bool opaque = OpaqueExecution(site);
    instance_.fixed_scratch_unknown_[id] =
        opaque || (site.invocation && (!entry || entry->GetExecutionMemoryAccessEvidence() !=
                                                     ExecutionMemoryAccessEvidence::NoAccess));
    if (opaque || !entry) {
      if (site.invocation && !site.results.empty()) Note(id, BuildIssue::Fixed);
      return;
    }

    const auto assign = As<AssignStmt>(site.statement);
    const auto result = assign ? assign->var_ : nullptr;
    std::optional<ValueId> output;
    OperationFacts facts{site.access, std::nullopt, {}, contexts_[site.region]};
    if (site.results.size() == 1 && graph.tensors[site.results.front()].field.empty()) {
      output = static_cast<ValueId>(site.results.front());
      facts.output = facts_[*output];
    }
    facts.inputs.resize(call->args_.size());
    for (const auto& use : site.uses) {
      if (use.kind == UseKind::Argument && use.tensor && use.slot < call->args_.size() &&
          use.operand == call->args_[use.slot] && As<TileType>(use.operand->GetType())) {
        const auto& definition = graph.sites[graph.tensors[*use.tensor].defined_at];
        facts.inputs[use.slot] = {facts_[*use.tensor], As<Call>(definition.invocation), use.initialized};
      }
    }
    auto description = target_.DescribeOperation(call, result, facts);
    if (description.ordinary.zero_extra_scratch) instance_.fixed_scratch_unknown_[id] = false;
    if (output) {
      const auto& storage = graph.tensors[*output].storage;
      const auto& evidence = description.ordinary.output;
      if (!storage.memref && !storage.alias_of && !storage.window) {
        if (evidence.borrowed) {
          instance_.fixed_storage_[*output] = {std::nullopt, true};
        } else if (evidence.bytes && *evidence.bytes > 0) {
          instance_.fixed_storage_[*output] = evidence;
        }
      }
    }

    const auto executions = graph.regions[site.region].executions;
    if (!site.access || graph.IsFixed(id) || !output || !facts.output || !executions || *executions == 0) {
      if (site.invocation && !site.results.empty()) Note(id, BuildIssue::Fixed);
      return;
    }
    PendingSite pending{id, *output, {}, {}};
    for (size_t i = 0; i < site.uses.size(); ++i) {
      const auto& use = site.uses[i];
      if (use.kind != UseKind::Argument) continue;
      if (use.slot != pending.ports.size() || use.slot >= facts.inputs.size() ||
          !facts.inputs[use.slot].tensor || !use.tensor || use.operand != call->args_[use.slot]) {
        Note(id, BuildIssue::Fixed);
        return;
      }
      pending.ports.push_back({id, i});
    }
    if (pending.ports.size() != call->args_.size()) {
      Note(id, BuildIssue::Fixed);
      return;
    }

    size_t declared = 0;
    const auto& ordinary = description.ordinary.output;
    for (auto& offer : description.offers) {
      const auto& offered = offer.recipe.output;
      const bool conflicts_with_ordinary =
          offer.declared && ((ordinary.borrowed && !offered.borrowed) ||
                             (ordinary.bytes && (ordinary.borrowed || ordinary.bytes != offered.bytes)));
      if (conflicts_with_ordinary || !OfferLegal(pending, facts, offer)) {
        Note(id, BuildIssue::Offer);
        continue;
      }
      auto recipe = WeightRecipe(std::move(offer.recipe), *executions);
      if (!recipe) {
        Note(id, BuildIssue::Price);
        continue;
      }
      if (offer.declared) ++declared;
      pending.choices.push_back(
          {std::move(offer.inputs), offer.output, offer.declared, std::move(*recipe), {}});
    }
    if (declared != 1) {
      Note(id, pending.choices.empty() ? BuildIssue::Fixed : BuildIssue::Baseline);
      return;
    }
    if (pending.choices.size() > std::numeric_limits<uint16_t>::max()) {
      Note(id, BuildIssue::Limit);
      limit_ = true;
      return;
    }
    for (auto& choice : pending.choices) {
      choice.numeric.output_layout = Layout(*output, choice.output, id);
      choice.numeric.cost = Cost(choice.recipe);
      for (size_t i = 0; i < pending.ports.size(); ++i) {
        const auto& use = site.uses[pending.ports[i].occurrence];
        const auto value = static_cast<ValueId>(*use.tensor);
        const auto& port = choice.inputs[i];
        choice.numeric.inputs.push_back({value, Layout(value, port.layout, id), port.native});
      }
    }
    modeled_.push_back(std::move(pending));
  }

  void CreateValues() {
    const auto& graph = instance_.analysis_;
    auto& values = instance_.numeric_.values;
    for (const auto& layouts : instance_.layouts_) {
      const auto count = layouts.size();
      const uint64_t mask = UINT64_MAX >> (64 - count);
      values.push_back({std::vector<int>(count), 0, 0, false, std::vector<double>(count * count),
                        std::vector<uint64_t>(count, mask)});
      requests_.emplace_back(count);
    }
    sources_.resize(values.size());
    std::vector<std::vector<bool>> modeled_uses;
    for (const auto& site : graph.sites) modeled_uses.emplace_back(site.uses.size());
    for (size_t model = 0; model < modeled_.size(); ++model) {
      const auto& site = modeled_[model];
      for (auto use : site.ports) modeled_uses[use.site][use.occurrence] = true;
      for (size_t i = 0; i < site.choices.size(); ++i) {
        const auto& choice = site.choices[i];
        sources_[site.output] |= Bit(choice.numeric.output_layout);
        for (size_t j = 0; j < choice.numeric.inputs.size(); ++j) {
          const auto& port = choice.numeric.inputs[j];
          requests_[port.value][port.layout].push_back({model, i, j});
        }
      }
    }

    for (SiteId site = 0; site < graph.sites.size(); ++site) {
      for (size_t use = 0; use < graph.sites[site].uses.size(); ++use) {
        const auto& occurrence = graph.sites[site].uses[use];
        if (!occurrence.tensor || modeled_uses[site][use]) continue;
        AddBoundary({site, use});
        if (limit_) return;
      }
    }
    for (ValueId id = 0; id < values.size(); ++id) {
      auto& mask = sources_[id];
      if (!mask) mask = Bit(0);
      if (values[id].native_boundary) mask &= values[id].native_boundary;
    }
  }

  void AddBoundary(UseId use) {
    const auto& occurrence = instance_.analysis_.sites[use.site].uses[use.occurrence];
    auto& value = instance_.numeric_.values[*occurrence.tensor];
    if (value.boundary_counts[0] == std::numeric_limits<int>::max()) {
      Note(use.site, BuildIssue::Limit);
      limit_ = true;
      return;
    }
    ++value.boundary_counts[0];
    value.native_boundary = Bit(0);
    value.forbidden_targets[0] &= ~Bit(0);
    instance_.boundaries_.push_back({use, {static_cast<ValueId>(*occurrence.tensor), 0, true}});
  }

  bool Satisfies(const Demand& demand, uint16_t source) const {
    return (!demand.native || source == demand.layout) &&
           !(instance_.numeric_.values[demand.value].forbidden_targets[source] & Bit(demand.layout));
  }

  void AdmitConversions() {
    const auto& graph = instance_.analysis_;
    auto& values = instance_.numeric_.values;
    for (ValueId value = 0; value < values.size(); ++value) {
      const auto& layouts = instance_.layouts_[value];
      auto& numeric = values[value];
      for (uint16_t to = 0; to < layouts.size(); ++to) {
        const auto& wanted = requests_[value][to];
        if (wanted.empty()) continue;
        for (uint16_t from = 0; from < layouts.size(); ++from) {
          if (!(sources_[value] & Bit(from))) continue;
          const auto anchor = graph.tensors[value].defined_at;
          const auto accepts = [&](const Request& request) {
            const auto& site = modeled_[request.site];
            return Accepts(site.choices[request.choice].inputs[request.port], *layouts[from]);
          };
          if (!std::any_of(wanted.begin(), wanted.end(), accepts)) continue;
          if (from == to) {
            numeric.forbidden_targets[from] &= ~Bit(to);
            continue;
          }
          const Conversion copy{value, from, to};
          const auto legal_reader = [&](const Request& request) {
            return accepts(request) &&
                   graph.CheckPlacement(value, anchor, modeled_[request.site].ports[request.port]) ==
                       PlacementFailure::None;
          };
          if (!std::any_of(wanted.begin(), wanted.end(), legal_reader)) {
            Note(anchor, BuildIssue::Placement, copy);
            continue;
          }
          const auto count = *graph.regions[graph.sites[anchor].region].executions;
          const Placement placement{anchor, count};
          const PlacementFacts facts{graph.tensors[value].definition, contexts_[graph.sites[anchor].region]};
          auto recipe = target_.DescribeConversion(*facts_[value], *layouts[from], *layouts[to], facts);
          if (!recipe || !ConversionRecipe(*recipe, *layouts[from], *layouts[to])) {
            Note(anchor, BuildIssue::Conversion, copy);
            continue;
          }
          auto priced = WeightRecipe(std::move(*recipe), count);
          if (!priced) {
            Note(anchor, BuildIssue::Price, copy);
            continue;
          }
          numeric.forbidden_targets[from] &= ~Bit(to);
          numeric.conversion_costs[from * layouts.size() + to] = Cost(*priced);
          instance_.copies_.push_back({copy, placement, std::move(*priced)});
        }
      }
    }
  }

  bool GuardPort(Demand& demand, const InputPort& port, UseId use) {
    const auto& graph = instance_.analysis_;
    const auto& layouts = instance_.layouts_[demand.value];
    const auto& masks = instance_.numeric_.values[demand.value].forbidden_targets;
    const auto anchor = graph.tensors[demand.value].defined_at;
    const bool native_ok = (sources_[demand.value] & Bit(demand.layout)) &&
                           !(masks[demand.layout] & Bit(demand.layout)) &&
                           Accepts(port, *layouts[demand.layout]);
    if (port.native) return native_ok;
    bool possible = false;
    for (uint16_t from = 0; from < layouts.size(); ++from) {
      if (!(sources_[demand.value] & Bit(from)) || (masks[from] & Bit(demand.layout))) continue;
      if (!Accepts(port, *layouts[from]) ||
          (from != demand.layout &&
           graph.CheckPlacement(demand.value, anchor, use) != PlacementFailure::None)) {
        // The matrix is per tensor. Blocking the cell here would also
        // remove it from readers that are eligible for the conversion.
        Note(use.site, BuildIssue::SelectiveSharing, Conversion{demand.value, from, demand.layout}, use);
        demand.native = true;
        return native_ok;
      }
      possible = true;
    }
    return possible;
  }

  void FixLostBaselines() {
    // Declared producers use layout zero. Decide local fallbacks with the
    // preliminary matrix, then add all original reads before encoding any
    // ordinary port. For example a fallback may open the default diagonal
    // for a reader that had only authorized a converted source.
    for (auto& model : modeled_) {
      const auto baseline = std::find_if(model.choices.begin(), model.choices.end(),
                                         [](const PendingChoice& choice) { return choice.declared; });
      for (size_t i = 0; i < baseline->numeric.inputs.size(); ++i) {
        auto demand = baseline->numeric.inputs[i];
        if (GuardPort(demand, baseline->inputs[i], model.ports[i]) && Satisfies(demand, 0)) continue;
        model.fixed = true;
        break;
      }
    }
    for (const auto& model : modeled_) {
      if (!model.fixed) continue;
      Note(model.site, BuildIssue::Baseline);
      sources_[model.output] = Bit(0);
      for (auto use : model.ports) AddBoundary(use);
    }
    for (ValueId value = 0; value < sources_.size(); ++value) {
      if (const auto mask = instance_.numeric_.values[value].native_boundary) sources_[value] &= mask;
    }
  }

  void FreezeChoices() {
    for (auto& model : modeled_) {
      if (model.fixed) continue;
      Operation op{model.output, {}};
      SiteBinding binding{model.site, model.ports, {}};
      std::optional<uint16_t> declared;
      for (auto& pending : model.choices) {
        bool legal = true;
        auto& choice = pending.numeric;
        for (size_t i = 0; i < choice.inputs.size(); ++i) {
          legal &= GuardPort(choice.inputs[i], pending.inputs[i], model.ports[i]);
        }
        if (!legal) continue;
        if (pending.declared && std::all_of(choice.inputs.begin(), choice.inputs.end(),
                                            [&](const Demand& demand) { return Satisfies(demand, 0); })) {
          declared = static_cast<uint16_t>(op.choices.size());
        }
        op.choices.push_back(std::move(choice));
        binding.choices.push_back(std::move(pending.recipe));
      }
      if (!declared) {
        // A declared row was valid for every possible source before the
        // final restrictions. Treat any unexpected loss as unusable input.
        baseline_failure_ = model.site;
        return;
      }
      baseline_.push_back(*declared);
      instance_.numeric_.operations.push_back(std::move(op));
      instance_.sites_.push_back(std::move(binding));
    }
  }

  void RetireUnusedConversions() {
    // A guard can remove a producer or make every remaining reader native.
    // Such a cell can no longer create work, even if the target priced it.
    auto& values = instance_.numeric_.values;
    std::vector<uint64_t> output(values.size(), Bit(0));
    std::vector<uint64_t> requested(values.size());
    for (const auto& op : instance_.numeric_.operations) {
      output[op.output] = 0;
      for (const auto& choice : op.choices) {
        output[op.output] |= Bit(choice.output_layout);
        for (const auto& demand : choice.inputs) {
          if (!demand.native) requested[demand.value] |= Bit(demand.layout);
        }
      }
    }
    auto& copies = instance_.copies_;
    copies.erase(
        std::remove_if(copies.begin(), copies.end(),
                       [&](const CopyBinding& binding) {
                         const auto [value, from, to] = binding.conversion;
                         if ((sources_[value] & output[value] & Bit(from)) && (requested[value] & Bit(to)))
                           return false;
                         auto& v = values[value];
                         v.forbidden_targets[from] |= Bit(to);
                         v.conversion_costs[from * v.boundary_counts.size() + to] = 0;
                         return true;
                       }),
        copies.end());
  }

  bool BaselineLegal() {
    if (baseline_failure_) return false;
    const auto& problem = instance_.numeric_;
    std::vector<uint16_t> output(problem.values.size());
    for (size_t i = 0; i < problem.operations.size(); ++i) {
      const auto& op = problem.operations[i];
      output[op.output] = op.choices[baseline_[i]].output_layout;
    }
    const auto satisfies = [&](const Demand& demand) { return Satisfies(demand, output[demand.value]); };
    for (size_t i = 0; i < problem.operations.size(); ++i) {
      const auto& choice = problem.operations[i].choices[baseline_[i]];
      if (std::all_of(choice.inputs.begin(), choice.inputs.end(), satisfies)) continue;
      baseline_failure_ = instance_.sites_[i].site;
      return false;
    }
    for (ValueId id = 0; id < problem.values.size(); ++id) {
      if (!problem.values[id].boundary_counts[0] || satisfies({id, 0, true})) continue;
      baseline_failure_ = instance_.analysis_.tensors[id].defined_at;
      return false;
    }
    return true;
  }

  const backend::LayoutImplementation& target_;
  LayoutInstance instance_;
  std::vector<std::optional<TensorFacts>> facts_;
  std::vector<ExecutionContext> contexts_;
  std::vector<PendingSite> modeled_;
  std::vector<uint64_t> sources_;
  std::vector<std::vector<std::vector<Request>>> requests_;
  Assignment baseline_;
  std::optional<SiteId> baseline_failure_;
  bool limit_ = false;
};

LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis, const backend::LayoutImplementation& target) {
  return InstanceBuilder(std::move(analysis), target).Build();
}

LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis, const backend::Backend& backend) {
  const auto* target = backend.GetExtension<backend::LayoutImplementation>();
  return BuildLayoutInstance(std::move(analysis), target ? *target : backend::LayoutImplementation{});
}

LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis) {
  const auto* context = PassContext::Current();
  const auto* backend = context ? context->TryGetBackend() : nullptr;
  if (backend) return BuildLayoutInstance(std::move(analysis), *backend);
  return BuildLayoutInstance(std::move(analysis), backend::LayoutImplementation{});
}

}  // namespace pypto::ir::auto_layout
