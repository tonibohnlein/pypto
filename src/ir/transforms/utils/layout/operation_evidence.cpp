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

#include "src/ir/transforms/utils/layout/operation_evidence.h"

#include <algorithm>
#include <unordered_set>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type_inference.h"

namespace pypto::ir::layout_analysis {

using backend::layout::OperandInitialization;
using backend::layout::OperationFacts;
using backend::layout::OrdinaryEvidence;
using backend::layout::TensorFacts;

namespace {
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

}  // namespace

std::vector<bool> ConfiguredReaderUses(const LayoutAnalysis& graph, SiteId id,
                                       const std::vector<bool>& argument_grants) {
  const auto& site = graph.sites[id];
  const auto call = As<Call>(site.invocation);
  const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
  if (argument_grants.empty() || !entry || site.opaque_execution ||
      call->args_.size() != argument_grants.size() || entry->GetIRStage() != OpIRStage::Functional ||
      entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::NoAccess) {
    return {};
  }
  const auto& region = graph.regions[site.region];
  // A non-Tile sink has no selectable output, so its uses are fixed in
  // the instance. It can still certify an unchanged read in a local body.
  const bool local_sink = site.results.empty() && site.boundary == Boundary::Opaque && !site.blocked_suffix &&
                          region.allows_local_choices && !region.split_axis;

  std::vector<size_t> occurrences(call->args_.size());
  for (const auto& use : site.uses) {
    if (use.kind == UseKind::Argument && use.slot < occurrences.size()) ++occurrences[use.slot];
  }
  std::unordered_set<const Var*> result_backings;
  for (const auto result : site.results) {
    if (const auto& root = graph.tensors[result].storage.root) result_backings.insert(root.get());
  }
  std::vector<bool> accepted(site.uses.size());
  for (size_t occurrence = 0; occurrence < site.uses.size(); ++occurrence) {
    const auto& use = site.uses[occurrence];
    if (use.kind != UseKind::Argument || use.slot >= argument_grants.size() || !argument_grants[use.slot] ||
        occurrences[use.slot] != 1 || !use.tensor || (use.fixed && !local_sink) || use.workspace ||
        use.operand != call->args_[use.slot] || !As<TileType>(use.operand->GetType()) ||
        entry->GetOutputReusesInputArg() == use.slot || entry->IsWorkspaceArg(use.slot)) {
      continue;
    }
    const auto& source = graph.tensors[*use.tensor];
    accepted[occurrence] = use.effect == OperandEffect::Read &&
                           source.field.empty() && source.definition == use.operand &&
                           source.storage.root == source.definition && source.storage.fresh &&
                           !source.storage.memref && !source.storage.alias_of && !source.storage.window &&
                           !result_backings.count(source.storage.root.get());
  }
  return accepted;
}

bool ConfiguredResultReadersAccept(const LayoutAnalysis& graph, TensorId output,
                                   const std::vector<std::vector<bool>>& reader_uses) {
  const auto& value = graph.tensors[output];
  const auto& definition = graph.sites[value.defined_at];
  return std::all_of(value.users.begin(), value.users.end(), [&](const UseId& reader) {
    const auto& site = graph.sites[reader.site];
    const auto& use = site.uses[reader.occurrence];
    if (reader.site >= reader_uses.size()) return false;
    const auto& proved = reader_uses[reader.site];
    return site.region == definition.region && site.interval_start == definition.interval_start &&
           reader.occurrence < proved.size() && proved[reader.occurrence] &&
           use.HasCurrentInitialization(value.storage.versions);
  });
}

LayoutOperationEvidence::LayoutOperationEvidence(const LayoutAnalysis& graph)
    : graph_(graph), readable_(graph.tensors.size()) {
  facts_.reserve(graph.tensors.size());
  for (const auto& tensor : graph.tensors) facts_.push_back(Describe(tensor));
  std::unordered_set<const Function*> split_functions;
  for (const auto& site : graph_.sites) {
    if (As<SplitAivScopeStmt>(site.statement)) {
      split_functions.insert(graph_.regions[site.region].function.get());
    }
  }
  const auto* pass_context = PassContext::Current();
  const auto non_independent =
      graph_.program ? FindNonIndependentDeviceEntries(graph_.program) : std::unordered_set<std::string>{};
  for (const auto& region : graph_.regions) {
    auto axis = region.split_axis;
    if (!axis && region.enclosing_site)
      axis = contexts_[graph_.sites[*region.enclosing_site].region].split_axis;
    const auto& function = region.function;
    const bool selected_buffer = function->GetAttr<bool>(kAttrBufferIrSelected, false) ||
                                 function->ir_stage_ == FunctionIRStage::Buffer;
    const bool independent = graph_.program && IsDeviceFunctionType(function->func_type_) &&
                             non_independent.count(function->name_) == 0;
    const bool pypto_planner = pass_context && GetFunctionMemoryPlanner(function) == MemoryPlanner::PyPTO;
    const bool buffer_may_select =
        pass_context && pass_context->GetEnableBufferIR() && !function->HasAttr(kAttrBufferIrSelected);
    contexts_.push_back(
        {function->func_type_, axis,
         function->GetAttr<bool>(kAttrSplitAiv, false) || split_functions.count(function.get()) != 0,
         independent, pypto_planner, buffer_may_select, selected_buffer,
         function->GetAttr<bool>(kTensorRowQuantVectorsAttr)});
  }
}

void LayoutOperationEvidence::Begin(SiteId id) {
  const auto& site = graph_.sites[id];
  // Storage analysis excludes Out and opaque or nested entry boundaries.
  if (site.boundary == Boundary::Entry) {
    for (const auto tensor : site.results) readable_[tensor] = FullCoverage(tensor);
  }
}

OperationFacts LayoutOperationEvidence::ForCall(SiteId id, const CallPtr& call,
                                                std::optional<TensorId>& output) const {
  const auto& site = graph_.sites[id];
  const auto& graph = graph_;
  OperationFacts facts{site.access, std::nullopt, {}, contexts_[site.region]};
  if (site.results.size() == 1 && graph.tensors[site.results.front()].field.empty()) {
    output = site.results.front();
    facts.output = facts_[*output];
    const bool loaded = site.load &&
                        !graph.tensors[*output].storage.initialized.empty();
    facts.load_initialized = loaded && !site.retained_load;
    facts.retained_load_initialized = loaded && site.retained_load;
  }
  facts.inputs.resize(call->args_.size());
  for (size_t occurrence = 0; occurrence < site.uses.size(); ++occurrence) {
    const auto& use = site.uses[occurrence];
    if (use.kind == UseKind::Argument && use.tensor && use.slot < call->args_.size() &&
        use.operand == call->args_[use.slot] && As<TileType>(use.operand->GetType())) {
      const auto& tensor = graph.tensors[*use.tensor];
      const auto& definition = graph.sites[tensor.defined_at];
      const auto& view = tensor.storage;
      const auto alias = view.alias_of;
      bool owned_alias = false;
      if (alias && view.root && !view.memref && !view.window) {
        const auto& source = graph.tensors[*alias].storage;
        owned_alias = source.fresh && source.root == view.root && !source.memref;
      }
      facts.inputs[use.slot] = {
          facts_[*use.tensor],
          As<Call>(definition.invocation),
          Initialization(use),
          HasCurrentFullPadding(graph, {id, occurrence}),
          owned_alias,
          IsOp(call, "tile.move") && CurrentIndependentFullLoad(graph, {id, occurrence}) != nullptr};
    }
  }
  return facts;
}

std::vector<bool> LayoutOperationEvidence::InspectConfiguredReader(
    SiteId id, const backend::LayoutImplementation& implementation) const {
  const auto& site = graph_.sites[id];
  const auto call = As<Call>(site.invocation);
  const auto assign = As<AssignStmt>(site.statement);
  if (!implementation.DescribeOperation || !call || !LookupOpEntry(call->op_) || site.opaque_execution) {
    return {};
  }
  std::optional<TensorId> output;
  auto facts = ForCall(id, call, output);
  facts.ordinary_only = true;
  facts.configured_reader_query = true;
  const auto reader = implementation.DescribeOperation(call, assign ? assign->var_ : nullptr, facts);
  if (!reader.offers.empty()) return {};
  return ConfiguredReaderUses(graph_, id, reader.ordinary.direct_configured_inputs);
}

bool LayoutOperationEvidence::InputsDefined(SiteId id, const OperationFacts& facts) const {
  const auto& site = graph_.sites[id];
  if (!site.effects_and_scratch_proved) return false;
  for (const auto& use : site.uses) {
    if (!use.ReadsData()) continue;
    if (use.tensor || As<TileType>(use.operand->GetType())) {
      if (use.slot >= facts.inputs.size() ||
          facts.inputs[use.slot].initialization != OperandInitialization::Defined) return false;
    } else if (AsTensorTypeLike(use.operand->GetType()) && !site.load) {
      return false;
    }
  }
  return true;
}

bool LayoutOperationEvidence::CanPublish(SiteId id, TensorId output, const OperationFacts& facts,
                                         const OrdinaryEvidence& ordinary, bool inputs_defined,
                                         bool preserves_borrowed_backing) const {
  const bool proved_load = facts.load_initialized || facts.retained_load_initialized;
  if (!ordinary.defines_valid_result || !FullCoverage(output, proved_load) || !inputs_defined ||
      !graph_.sites[id].effects_and_scratch_proved ||
      ordinary.output.alias_argument ||
      (ordinary.output.borrowed ? !preserves_borrowed_backing : !OwnsWriteDestination(output))) {
    return false;
  }
  return graph_.sites[id].result_defines_valid || proved_load || graph_.tensors[output].storage.full_padding;
}

bool LayoutOperationEvidence::Publish(SiteId id, TensorId output, const OperationFacts& facts,
                                      const OrdinaryEvidence& ordinary, bool inputs_defined,
                                      bool preserves_borrowed_backing) {
  if (!CanPublish(id, output, facts, ordinary, inputs_defined, preserves_borrowed_backing)) return false;
  readable_[output] = true;
  return true;
}

bool LayoutOperationEvidence::PublishPadding(TensorId output) {
  const auto& storage = graph_.tensors[output].storage;
  if (!storage.full_padding || storage.fresh || !storage.root || !storage.alias_of || storage.window ||
      !readable_[*storage.alias_of] || !FullCoverage(output)) {
    return false;
  }
  const auto& source = graph_.tensors[*storage.alias_of].storage;
  // Storage analysis grants full padding only to a descriptor-only alias of
  // the current version. Fresh writers need their own ordinary write proof.
  if (storage.root != source.root || storage.memref != source.memref ||
      storage.versions.data != source.versions.data || storage.versions.opaque != source.versions.opaque) {
    return false;
  }
  readable_[output] = true;
  return true;
}

OperandInitialization LayoutOperationEvidence::Initialization(const LayoutUse& use) const {
  if (!use.tensor || !use.HasCurrentInitialization(graph_.tensors[*use.tensor].storage.versions)) {
    return OperandInitialization::Unproved;
  }
  return readable_[*use.tensor] ? OperandInitialization::Defined : OperandInitialization::Logical;
}

bool LayoutOperationEvidence::FullCoverage(TensorId id, bool allow_dynamic) const {
  const auto& value = graph_.tensors[id];
  return (facts_[id] || allow_dynamic) && !value.storage.initialized.empty() &&
         ValidExtentsEqual(value.storage.initialized, GetValidShape(value.descriptor));
}

bool LayoutOperationEvidence::OwnsWriteDestination(TensorId id) const {
  const auto& value = graph_.tensors[id];
  const auto& storage = value.storage;
  if (!storage.root || storage.alias_of || storage.window) return false;
  if (storage.fresh) return true;
  // A bounded, isolated author-pinned root can certify an unchanged
  // writer. It remains ineligible for output-layout changes.
  const auto& memref = storage.memref;
  if (!facts_[id] || !memref || !memref->is_pinned_ || memref->slot_count_ != 1 ||
      transform_utils::EvalConstInt(memref->byte_offset_) != 0) {
    return false;
  }
  const auto bytes = utils::StaticPhysicalAllocationBytes(value.descriptor, facts_[id]->declared.space);
  return bytes && memref->size_ >= *bytes;
}

}  // namespace pypto::ir::layout_analysis
