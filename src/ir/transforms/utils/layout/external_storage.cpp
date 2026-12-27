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

#include "src/ir/transforms/utils/layout/external_storage.h"

#include <algorithm>
#include <utility>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"

namespace pypto::ir::layout_analysis {

using backend::layout::ExternalResultProof;

ExternalStorageIndex::ExternalStorageIndex(const LayoutAnalysis& graph) : graph_(graph) {
  roots_.reserve(graph.regions.size());
  sites_.resize(graph.regions.size());
  for (RegionId region = 0; region < graph.regions.size(); ++region) {
    const auto& scope = graph.regions[region];
    roots_.push_back(scope.enclosing_site ? roots_[graph.sites[*scope.enclosing_site].region] : region);
    if (!scope.enclosing_site) domains_.emplace(scope.function.get(), region);
  }
  for (SiteId id = 0; id < graph.sites.size(); ++id) {
    const auto& site = graph.sites[id];
    const auto domain = roots_[site.region];
    sites_[domain].push_back(
        {site.statement, site.invocation, site.opaque_execution || site.boundary == Boundary::Submit});
    if (site.statement) {
      auto [entry, first] = statements_.emplace(std::pair{domain, site.statement.get()}, id);
      if (!first) entry->second.reset();
    }
  }
  for (TensorId id = 0; id < graph.tensors.size(); ++id) {
    const auto& tensor = graph.tensors[id];
    if (!tensor.field.empty()) continue;
    const auto domain = roots_[graph.sites[tensor.defined_at].region];
    auto [entry, first] = results_.emplace(std::pair{domain, tensor.definition.get()}, id);
    if (!first) entry->second.reset();
  }
}

std::optional<RegionId> ExternalStorageIndex::Domain(const Function* function) const {
  const auto found = domains_.find(function);
  return found == domains_.end() ? std::nullopt : std::optional{found->second};
}

std::optional<TensorId> ExternalStorageIndex::FindResult(RegionId domain, const Var* result) const {
  const auto found = results_.find({domain, result});
  return found == results_.end() ? std::nullopt : found->second;
}

std::optional<SiteId> ExternalStorageIndex::FindSite(RegionId domain, const Stmt* statement) const {
  const auto found = statements_.find({domain, statement});
  return found == statements_.end() ? std::nullopt : found->second;
}

const backend::layout::ExternalStorageReservation& ExternalStorageIndex::Reservation(
    const backend::LayoutImplementation& target, RegionId domain, MemorySpace space) {
  auto [cached, first] = reservations_.try_emplace({domain, space});
  auto& result = cached->second;
  if (!first || domain >= roots_.size() || roots_[domain] != domain) return result.evidence;
  if (!target.DescribeExternalStorage) {
    result.evidence.bytes = 0;
    return result.evidence;
  }
  result.evidence = target.DescribeExternalStorage(*graph_.regions[domain].function, sites_[domain], space);
  auto& evidence = result.evidence;
  if ((evidence.bytes.value_or(0) && !evidence.domain_local) ||
      (!evidence.covered_backings.empty() && !evidence.bytes.value_or(0))) {
    evidence = {};
    return evidence;
  }
  for (const auto* backing : evidence.covered_backings) {
    const auto id = FindResult(domain, backing);
    if (!id || graph_.tensors[*id].descriptor->memory_space_ != space ||
        !result.covered.insert(backing).second) {
      evidence = {};
      result.covered.clear();
      break;
    }
  }
  return evidence;
}

bool ExternalStorageIndex::CoversReservation(const backend::LayoutImplementation& target, RegionId domain,
                                             MemorySpace space, std::optional<uint64_t> bytes,
                                             const std::vector<VarPtr>& backings) {
  const auto& evidence = Reservation(target, domain, space);
  if (!bytes || evidence.bytes != bytes) return false;
  const auto& covered = reservations_.at({domain, space}).covered;
  return std::all_of(backings.begin(), backings.end(),
                     [&](const VarPtr& backing) { return covered.count(backing.get()) != 0; });
}

const ExternalResultProof* ExternalStorageIndex::OrdinaryInput(const backend::LayoutImplementation& target,
                                                               TensorId value) {
  if (!target.DescribeOrdinaryExternalInputs) return nullptr;
  if (!ordinary_inputs_) ordinary_inputs_ = target.DescribeOrdinaryExternalInputs(graph_);
  if (ordinary_inputs_->size() != graph_.tensors.size() || !(*ordinary_inputs_)[value]) return nullptr;
  const auto& proof = *(*ordinary_inputs_)[value];
  const auto& tensor = graph_.tensors[value];
  const auto domain = Domain(proof.domain.get());
  if (!domain || FindResult(*domain, proof.backing.get()) != value ||
      graph_.regions[graph_.sites[tensor.defined_at].region].function != proof.domain ||
      proof.backing != tensor.definition || tensor.storage.root != proof.backing || tensor.storage.memref ||
      tensor.storage.alias_of || tensor.storage.window || proof.space != tensor.descriptor->memory_space_ ||
      !proof.release_after || proof.protocol.empty() || !proof.readable_bytes ||
      proof.readable_bytes > proof.covered_bytes || proof.covered_bytes > proof.reservation_bytes) {
    return nullptr;
  }
  const auto bytes = utils::StaticPhysicalAllocationBytes(tensor.descriptor, proof.space);
  if (!bytes || *bytes > proof.readable_bytes ||
      !CoversReservation(target, *domain, proof.space, proof.reservation_bytes, {proof.backing})) {
    return nullptr;
  }
  return &proof;
}

bool ProvesExternalRead(const LayoutAnalysis& graph, TensorId value, UseId reader,
                        const ExternalResultProof* proof) {
  if (!proof || value >= graph.tensors.size() || reader.site >= graph.sites.size()) return false;
  const auto& site = graph.sites[reader.site];
  if (reader.occurrence >= site.uses.size()) return false;
  const auto& use = site.uses[reader.occurrence];
  return site.statement == proof->release_after && use.kind == UseKind::Argument && !use.workspace &&
         use.tensor == value && use.operand == proof->backing &&
         graph.tensors[value].definition == proof->backing;
}

bool ExternalStorageIndex::CheckReboundRead(const backend::LayoutImplementation& target, RegionId domain,
                                            const ExternalResultProof& original, const VarPtr& source,
                                            const StmtPtr& reader) {
  const auto result = FindResult(domain, source.get());
  const auto* actual = result ? OrdinaryInput(target, *result) : nullptr;
  return actual && actual->SameStorage(original) && actual->release_after == reader;
}

bool ExternalStorageIndex::CheckChangedResult(const backend::LayoutImplementation& target,
                                              const backend::layout::ExternalResultProof& proof,
                                              const CallPtr& configured) {
  const auto domain = Domain(proof.domain.get());
  if (!domain || !configured || !target.DescribeExternalStorage || !target.ValidateExternalResult ||
      proof.protocol.empty() || !proof.readable_bytes || proof.readable_bytes > proof.covered_bytes ||
      proof.covered_bytes > proof.reservation_bytes) {
    return false;
  }
  const auto value = FindResult(*domain, proof.backing.get());
  const auto release = FindSite(*domain, proof.release_after.get());
  if (!value || !release) return false;
  const auto& tensor = graph_.tensors[*value];
  const auto& site = graph_.sites[tensor.defined_at];
  const auto* ordinary = OrdinaryInput(target, *value);
  if (target.DescribeOrdinaryExternalInputs &&
      (!ordinary || !ordinary->SameStorage(proof) || ordinary->release_after != proof.release_after)) {
    return false;
  }
  const auto type = As<TileType>(configured->GetType());
  if (!type || type->memory_space_ != proof.space) return false;
  const auto bytes = utils::StaticPhysicalAllocationBytes(type, proof.space);
  if (!bytes || !*bytes || *bytes > proof.readable_bytes || type->memref_ ||
      tensor.descriptor->memory_space_ != proof.space || tensor.storage.root != proof.backing ||
      tensor.storage.memref || tensor.storage.alias_of || tensor.storage.window ||
      graph_.sites[*release].region != site.region ||
      graph_.sites[*release].interval_start != site.interval_start || *release < tensor.defined_at) {
    return false;
  }
  const auto& reserve = Reservation(target, *domain, proof.space);
  if (!reserve.domain_local || reserve.bytes != proof.reservation_bytes ||
      !reservations_.at({*domain, proof.space}).covered.count(proof.backing.get())) {
    return false;
  }
  for (const auto reader : tensor.users) {
    const auto& reader_site = graph_.sites[reader.site];
    const auto& use = reader_site.uses[reader.occurrence];
    const auto call = As<Call>(reader_site.invocation);
    const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
    if (reader.site > *release || use.kind != UseKind::Argument || use.workspace ||
        use.operand != proof.backing || !entry || entry->GetIRStage() != OpIRStage::Functional ||
        entry->GetArgEffect(use.slot, call->kwargs_) != ArgEffect::Read ||
        graph_.CheckPlacement(*value, tensor.defined_at, reader,
                              ProvesExternalRead(graph_, *value, reader, ordinary)) !=
            PlacementFailure::None) {
      return false;
    }
  }
  return target.ValidateExternalResult(graph_, configured, proof);
}

}  // namespace pypto::ir::layout_analysis
