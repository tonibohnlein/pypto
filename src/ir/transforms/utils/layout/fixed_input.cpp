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

#include "src/ir/transforms/utils/layout/fixed_input.h"

#include <algorithm>
#include <utility>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/layout/copy_binding.h"
#include "src/ir/transforms/utils/layout/external_storage.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

namespace pypto::ir::layout_analysis {

using backend::layout::InputPort;
using backend::layout::Recipe;
using backend::layout::Representation;

// Bound the number of target layouts cached for any one source in this snapshot.
constexpr size_t kRepairLayoutLimit = 64;

bool AcceptsInputSource(const InputPort& port, const Representation& source) {
  if (port.native && !(source == port.layout)) return false;
  return !port.sources ||
         std::find(port.sources->begin(), port.sources->end(), source) != port.sources->end();
}

std::vector<std::optional<FixedInputBinding>> CollectFixedInputs(const LayoutAnalysis& graph,
                                                                 const backend::LayoutImplementation& target,
                                                                 const LayoutOperationEvidence& evidence,
                                                                 ExternalStorageIndex* external) {
  if (!target.DescribeFixedInput || !target.DescribeOperation || !target.DescribeConversion) return {};
  std::vector<std::optional<FixedInputBinding>> inputs(graph.sites.size());
  std::optional<ExternalStorageIndex> local_external;
  if (!external && target.DescribeOrdinaryExternalInputs) {
    local_external.emplace(graph);
    external = &*local_external;
  }
  struct CachedRepair {
    Representation layout;
    std::shared_ptr<const Recipe> recipe;
    backend::layout::ResultStorage source_storage;
  };
  std::vector<std::vector<CachedRepair>> repairs(graph.tensors.size());
  for (SiteId id = 0; id < graph.sites.size(); ++id) {
    const auto reader = FindFixedStoreInput(graph, id);
    if (!reader) continue;
    const auto& site = graph.sites[id];
    const auto& use = site.uses[reader->occurrence];
    const auto call = As<Call>(site.invocation);
    std::optional<TensorId> output;
    const auto facts = evidence.ForCall(id, call, output);
    auto port = target.DescribeFixedInput(call, facts);
    if (!port || output) continue;
    const auto& value = graph.tensors[*use.tensor];
    const auto anchor = value.defined_at;
    const auto& type = evidence.Tensor(*use.tensor);
    const auto* ordinary = external ? external->OrdinaryInput(target, *use.tensor) : nullptr;
    const auto* external_source =
        ProvesExternalRead(graph, *use.tensor, *reader, ordinary) ? ordinary : nullptr;
    if (!type || !AcceptsInputSource(*port, type->declared) || use.operand != value.definition ||
        graph.CheckPlacement(*use.tensor, anchor, *reader, external_source != nullptr) !=
            PlacementFailure::None) {
      continue;
    }
    std::shared_ptr<const Recipe> repair;
    std::optional<backend::layout::ResultStorage> source_storage;
    if (!(type->declared == port->layout)) {
      if (port->native || (!evidence.Readable(*use.tensor) && !external_source) || !value.storage.fresh ||
          value.storage.root != value.definition || value.storage.memref || value.storage.alias_of ||
          value.storage.window || !As<AssignStmt>(graph.sites[anchor].statement)) {
        continue;
      }
      auto& cached = repairs[*use.tensor];
      auto found = std::find_if(cached.begin(), cached.end(),
                                [&](const auto& item) { return item.layout == port->layout; });
      if (found == cached.end()) {
        if (cached.size() == kRepairLayoutLimit) continue;
        const auto producer = As<Call>(graph.sites[anchor].invocation);
        if (!producer) continue;
        std::optional<TensorId> produced;
        auto producer_facts = evidence.ForCall(anchor, producer, produced);
        producer_facts.ordinary_only = true;
        const auto storage =
            target.DescribeOperation(producer, value.definition, producer_facts).ordinary.output;
        const backend::layout::PlacementFacts placement{value.definition, facts.context, storage,
                                                        external_source};
        auto recipe = target.DescribeConversion(*type, type->declared, port->layout, placement);
        // The recipe must originate at this exact SSA definition. The
        // emitter may subsequently remap that checked source during rewriting.
        if (recipe && recipe->expanded_copy && recipe->expanded_copy->source == value.definition &&
            CheckCopyBinding(*recipe, value.definition, type->declared, port->layout)) {
          repair = std::make_shared<Recipe>(std::move(*recipe));
        }
        cached.push_back({port->layout, repair, storage});
        source_storage = storage;
      } else {
        repair = found->recipe;
        source_storage = found->source_storage;
      }
      if (!repair) continue;
    }
    inputs[id] = FixedInputBinding{*reader, std::move(*port), std::move(repair), external_source != nullptr,
                                   source_storage};
  }
  return inputs;
}

CallPtr BindFixedStoreInput(const LayoutAnalysis& original, UseId reader, const CallPtr& visited,
                            const ExprPtr& visited_operand, const ExprPtr& replacement) {
  const auto resolved = FindFixedStoreInput(original, reader.site);
  if (!resolved || !(*resolved == reader) || !visited || !replacement) {
    return nullptr;
  }
  const auto& site = original.sites[reader.site];
  const auto& use = site.uses[reader.occurrence];
  const auto call = As<Call>(site.invocation);
  if (LookupOpEntry(visited->op_) != LookupOpEntry(call->op_) ||
      visited->args_.size() != call->args_.size() || visited->args_[use.slot] != visited_operand) {
    return nullptr;
  }
  auto rebound = MutableCopy(visited);
  rebound->args_[use.slot] = replacement;
  return rebound;
}

bool CheckReboundFixedInput(const LayoutAnalysis& original, const ReboundFixedInput& change,
                            const LayoutAnalysis& snapshot, SiteId id,
                            const backend::LayoutImplementation& target,
                            const LayoutOperationEvidence& evidence, ExternalStorageIndex& external,
                            const std::unordered_set<const Var*>& external_copy_results) {
  const auto before = FindFixedStoreInput(original, change.original.site);
  const auto after = FindFixedStoreInput(snapshot, id);
  if (!before || !(*before == change.original) || !after || !change.operand || !target.DescribeFixedInput) {
    return false;
  }
  const auto& original_site = original.sites[before->site];
  const auto& site = snapshot.sites[id];
  if (site.statement != change.statement || !SameLogicalAccess(*original_site.access, *site.access) ||
      site.store_operands->destination_slot != original_site.store_operands->destination_slot ||
      site.store_operands->destination != original_site.store_operands->destination) {
    return false;
  }
  const auto& use = site.uses[after->occurrence];
  const auto call = As<Call>(site.invocation);
  const auto& tensor = snapshot.tensors[*use.tensor];
  if (use.slot != original_site.uses[before->occurrence].slot || use.operand != change.operand ||
      call->args_[use.slot] != change.operand || tensor.definition != change.operand) {
    return false;
  }
  std::optional<TensorId> result;
  const auto facts = evidence.ForCall(id, call, result);
  const auto port = target.DescribeFixedInput(call, facts);
  if (!port || result || !HasLayout(change.operand->GetType(), port->layout)) return false;
  if (use.HasCurrentInitialization(tensor.storage.versions)) return true;
  const auto* proof = external.OrdinaryInput(target, *use.tensor);
  const bool covered = ProvesExternalRead(snapshot, *use.tensor, *after, proof) ||
                       external_copy_results.count(tensor.definition.get());
  return covered &&
         snapshot.CheckPlacement(*use.tensor, tensor.defined_at, *after, true) == PlacementFailure::None;
}

}  // namespace pypto::ir::layout_analysis
