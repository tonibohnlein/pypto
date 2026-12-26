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
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/auto_layout/bind.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

namespace pypto::ir::auto_layout {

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
  if (!proof) return false;
  const auto& site = graph.sites[reader.site];
  const auto& use = site.uses[reader.occurrence];
  return site.statement == proof->release_after && use.kind == UseKind::Argument && !use.workspace &&
         use.tensor == value && use.operand == proof->backing &&
         graph.tensors[value].definition == proof->backing;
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

namespace {

using backend::layout::Lowering;
using backend::layout::OperandInitialization;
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

bool EscapesInterval(const LayoutAnalysis& graph, const LayoutTensor& tensor) {
  const auto& definition = graph.sites[tensor.defined_at];
  return std::any_of(tensor.users.begin(), tensor.users.end(), [&](UseId user) {
    const auto& reader = graph.sites[user.site];
    return reader.region != definition.region || reader.interval_start != definition.interval_start ||
           reader.uses[user.occurrence].kind == UseKind::Yield;
  });
}

bool Accepts(const InputPort& port, const Representation& source) {
  if (port.native && !(source == port.layout)) return false;
  return !port.sources ||
         std::find(port.sources->begin(), port.sources->end(), source) != port.sources->end();
}

bool HasProvedExternalInputs(const OperationFacts& facts, const Offer& offer) {
  const auto* ordinary = facts.ordinary_external;
  const auto& changed = offer.recipe.changed_external_result;
  return ordinary && changed && ordinary->backing == changed->backing &&
         ordinary->domain == changed->domain && ordinary->release_after == changed->release_after &&
         ordinary->SameStorage(*changed);
}

bool CompleteRecipe(const Recipe& recipe) {
  if (recipe.actions.empty() || !recipe.temporaries) return false;
  const bool external = recipe.output.borrowed || recipe.output.alias_argument.has_value();
  if ((external && recipe.output.bytes) || (!external && (!recipe.output.bytes || !*recipe.output.bytes)) ||
      (recipe.output.borrowed && recipe.output.alias_argument)) {
    return false;
  }
  return std::all_of(recipe.temporaries->begin(), recipe.temporaries->end(),
                     [&](const Temporary& tmp) {
                       return tmp.first_action <= tmp.last_action && tmp.last_action < recipe.actions.size();
                     }) &&
         std::none_of(recipe.actions.begin(), std::prev(recipe.actions.end()), [](const Work& action) {
           return action.borrowed_receipt || action.configured_result || !action.layout_kwargs.empty();
         });
}

bool ValidRecipeStructure(const Offer& offer, const std::vector<std::optional<size_t>>& port_for_slot) {
  if (!CompleteRecipe(offer.recipe) || offer.recipe.expanded_copy) return false;
  const auto& actions = offer.recipe.actions;
  const auto& main = actions.back();
  if (main.argument || main.execution_layout ||
      (main.lowering != Lowering::Configured && !main.layout_kwargs.empty())) {
    return false;
  }
  if (main.borrowed_receipt && (main.lowering != Lowering::KeepOriginal || offer.recipe.output.borrowed ||
                                offer.recipe.output.alias_argument)) {
    return false;
  }
  if (offer.recipe.changed_external_result) {
    return !offer.declared && offer.recipe.output.borrowed && !offer.recipe.preserved_external_result &&
           main.lowering == Lowering::Configured;
  }
  if (const auto alias = offer.recipe.output.alias_argument) {
    return !offer.declared && actions.size() == 1 && offer.recipe.temporaries->empty() &&
           offer.inputs.size() == 1 && *alias < port_for_slot.size() && port_for_slot[*alias] &&
           offer.inputs.front().native && offer.disjoint_output_args.empty();
  }
  if (offer.declared && main.call_template) return false;
  return !(offer.declared || offer.recipe.output.borrowed) || (main.lowering == Lowering::KeepOriginal);
}

bool ValidPrivateSteps(const Offer& offer, const std::vector<std::optional<size_t>>& port_for_slot) {
  const auto& actions = offer.recipe.actions;
  const size_t main_step = actions.size() - 1;
  std::vector<const Temporary*> results(main_step);
  for (const auto& temporary : *offer.recipe.temporaries) {
    if (!temporary.adapted_argument) continue;
    if (temporary.first_action >= main_step || results[temporary.first_action] || !temporary.bytes) {
      return false;
    }
    results[temporary.first_action] = &temporary;
  }
  // Walk backward so each adapted temporary must end at its next consumer.
  std::vector<size_t> next_step(offer.inputs.size(), main_step);
  for (size_t i = main_step; i-- > 0;) {
    const auto& action = actions[i];
    if (action.lowering != Lowering::Explicit || !action.argument ||
        *action.argument >= port_for_slot.size() || !port_for_slot[*action.argument] ||
        !action.execution_layout) {
      return false;
    }
    const auto port = *port_for_slot[*action.argument];
    const auto* result = results[i];
    if (!result || result->adapted_argument != action.argument || result->last_action != next_step[port] ||
        result->space != action.execution_layout->space ||
        offer.inputs[port].layout.space != action.execution_layout->space) {
      return false;
    }
    next_step[port] = i;
  }
  return true;
}

bool CostModelRecipe(const Offer& offer, const SiteAccess& access,
                     const std::vector<std::optional<size_t>>& port_for_slot) {
  if (offer.recipe.output.alias_argument) return true;
  if (!ValidPrivateSteps(offer, port_for_slot)) return false;
  const auto& actions = offer.recipe.actions;
  const auto& main = actions.back();
  if (main.kind == WorkKind::Pointwise && !std::holds_alternative<PointwiseSiteAccess>(access)) {
    return false;
  }
  // A synthetic byte copy prices one traversal with identical addressing.
  // With one input, the last private adapter supplies the final read layout.
  if (main.kind != WorkKind::ByteCopy) return true;
  if (offer.inputs.size() != 1) return false;
  const auto& input =
      actions.size() == 1 ? offer.inputs.front().layout : *actions[actions.size() - 2].execution_layout;
  return input.SameAddressing(offer.output);
}

bool CostModelConversion(const Recipe& recipe, const Representation& from, const Representation& to) {
  if (!CompleteRecipe(recipe) || recipe.actions.size() != 1 || recipe.output.borrowed ||
      recipe.output.alias_argument || recipe.changed_external_result) {
    return false;
  }
  if (std::any_of(recipe.temporaries->begin(), recipe.temporaries->end(),
                  [](const Temporary& temporary) { return temporary.adapted_argument.has_value(); })) {
    return false;
  }
  const auto& action = recipe.actions.front();
  if (action.argument || action.execution_layout || action.configured_result || action.borrowed_receipt ||
      !action.layout_kwargs.empty() ||
      (action.lowering != Lowering::Explicit && action.lowering != Lowering::Configured)) {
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
  bool escapes = false;
  const Var* captured_external_backing = nullptr;
};

struct Request {
  UseId use;
  const InputPort* port;
  bool required = false;
};

double Cost(const PricedRecipe& recipe) {
  return std::accumulate(recipe.weighted_cycles.begin(), recipe.weighted_cycles.end(), 0.0);
}

}  // namespace

std::vector<std::optional<FixedInputBinding>> CollectFixedInputs(
    const LayoutAnalysis& graph, const backend::LayoutImplementation& target,
    const layout_analysis::LayoutOperationEvidence& evidence, ExternalStorageIndex* external) {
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
  };
  std::vector<std::vector<CachedRepair>> repairs(graph.tensors.size());
  std::unordered_map<const Function*, std::unordered_set<const Var*>> gm_bases;
  for (SiteId id = 0; id < graph.sites.size(); ++id) {
    const auto& site = graph.sites[id];
    const auto& region = graph.regions[site.region];
    auto& bases = gm_bases[region.function.get()];
    if (site.boundary == Boundary::Entry && !region.enclosing_site) {
      for (const auto& param : region.function->params_) {
        if (As<TensorType>(param->GetType())) bases.insert(param.get());
      }
    }
    if (!site.access || !std::holds_alternative<ir::StoreSiteAccess>(*site.access) || graph.IsFixed(id) ||
        site.opaque_execution) {
      continue;
    }
    const auto call = As<Call>(site.invocation);
    const auto assign = As<AssignStmt>(site.statement);
    const auto eval = As<EvalStmt>(site.statement);
    if (!call ||
        !((assign && assign->value_ == call && structural_equal(assign->var_->GetType(), call->GetType())) ||
          (eval && eval->expr_ == call))) {
      continue;
    }
    const auto destination = AsVarLike(call->args_[2]);
    if (!destination || !bases.count(destination.get())) continue;
    if (assign) bases.insert(assign->var_.get());
    std::optional<TensorId> output;
    const auto facts = evidence.ForCall(id, call, output);
    auto port = target.DescribeFixedInput(call, facts);
    if (!port || output) continue;
    for (size_t index = 0; index < site.uses.size(); ++index) {
      const auto& use = site.uses[index];
      if (use.kind != UseKind::Argument || !use.tensor || use.workspace || use.slot != 0 ||
          use.operand != call->args_[0]) {
        continue;
      }
      const UseId reader{id, index};
      const auto& value = graph.tensors[*use.tensor];
      const auto anchor = value.defined_at;
      const auto& type = evidence.Tensor(*use.tensor);
      const auto* ordinary = external ? external->OrdinaryInput(target, *use.tensor) : nullptr;
      const auto* external_source =
          ProvesExternalRead(graph, *use.tensor, reader, ordinary) ? ordinary : nullptr;
      if (!type || !Accepts(*port, type->declared) || use.operand != value.definition ||
          graph.CheckPlacement(*use.tensor, anchor, reader, external_source != nullptr) !=
              PlacementFailure::None) {
        break;
      }
      std::shared_ptr<const Recipe> repair;
      if (!(type->declared == port->layout)) {
        if (port->native || (!evidence.Readable(*use.tensor) && !external_source) || !value.storage.fresh ||
            value.storage.root != value.definition || value.storage.memref || value.storage.alias_of ||
            value.storage.window || !As<AssignStmt>(graph.sites[anchor].statement)) {
          break;
        }
        auto& cached = repairs[*use.tensor];
        auto found = std::find_if(cached.begin(), cached.end(),
                                  [&](const auto& item) { return item.layout == port->layout; });
        if (found == cached.end()) {
          if (cached.size() == kLayoutLimit) break;
          const auto producer = As<Call>(graph.sites[anchor].invocation);
          if (!producer) break;
          std::optional<TensorId> produced;
          auto producer_facts = evidence.ForCall(anchor, producer, produced);
          producer_facts.ordinary_only = true;
          const auto storage =
              target.DescribeOperation(producer, value.definition, producer_facts).ordinary.output;
          const backend::layout::PlacementFacts placement{value.definition, facts.context, storage,
                                                          external_source};
          auto recipe = target.DescribeConversion(*type, type->declared, port->layout, placement);
          if (recipe && recipe->expanded_copy &&
              CheckCopyBinding(*recipe, value.definition, type->declared, port->layout)) {
            repair = std::make_shared<Recipe>(std::move(*recipe));
          }
          cached.push_back({port->layout, repair});
        } else {
          repair = found->recipe;
        }
        if (!repair) break;
      }
      inputs[id] = FixedInputBinding{reader, std::move(*port), std::move(repair), external_source != nullptr};
      break;
    }
  }
  return inputs;
}

class InstanceBuilder {
 public:
  InstanceBuilder(LayoutAnalysis analysis, const backend::LayoutImplementation& target, bool collect_evidence,
                  bool cost_model_only = false)
      : target_(target) {
    instance_.cost_model_only_ = cost_model_only;
    if (collect_evidence) instance_.site_evidence_.resize(analysis.sites.size());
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
    evidence_.emplace(analysis);
    if (target_.SupportsConfiguredLowering() && target_.AnalyzeConfiguredOrdinary) {
      configured_ordinary_ = target_.AnalyzeConfiguredOrdinary(analysis);
      if (!configured_ordinary_.empty() && configured_ordinary_.size() != analysis.sites.size()) {
        Note(0, BuildIssue::Baseline);
        return std::move(instance_);
      }
    }
    for (TensorId id = 0; id < analysis.tensors.size(); ++id) {
      const auto& tensor = analysis.tensors[id];
      const auto& facts = evidence_->Tensor(id);
      instance_.layouts_.push_back({facts ? std::optional{facts->declared} : std::nullopt});
      instance_.fixed_storage_.push_back({FixedBytes(tensor)});
      // Storage analysis already resolves the root of an alias chain. A
      // capture of any such alias exposes the same borrowed FIFO receipt.
      if (tensor.storage.alias_of && tensor.storage.root && EscapesInterval(analysis, tensor)) {
        escaped_alias_roots_.insert(tensor.storage.root.get());
      }
    }
    instance_.fixed_memory_.resize(analysis.sites.size());
    fixed_reads_.resize(analysis.sites.size());
    stable_alias_sources_.resize(analysis.tensors.size());
    producers_.resize(analysis.tensors.size());
    for (SiteId id = 0; id < analysis.sites.size() && !limit_; ++id) CollectSite(id);
    if (!limit_ && !instance_.cost_model_only_) {
      if (!external_storage_ && target_.DescribeOrdinaryExternalInputs) external_storage_.emplace(analysis);
      fixed_inputs_ = CollectFixedInputs(analysis, target_, *evidence_,
                                         external_storage_ ? &*external_storage_ : nullptr);
      fixed_layouts_.resize(fixed_inputs_.size());
      requires_ordinary_backing_.resize(analysis.tensors.size());
      for (SiteId id = 0; id < fixed_inputs_.size(); ++id) {
        if (!fixed_inputs_[id]) continue;
        const auto& fixed = *fixed_inputs_[id];
        const auto value = *analysis.sites[id].uses[fixed.use.occurrence].tensor;
        fixed_layouts_[id] = Layout(value, fixed.port.layout, id);
        requires_ordinary_backing_[value] = requires_ordinary_backing_[value] || bool(fixed.ordinary_repair);
        instance_.fixed_memory_[id] = backend::layout::kNoExtraWorkspace;
        if (!instance_.site_evidence_.empty()) {
          auto& observed = instance_.site_evidence_[id];
          observed.scratch_unknown = false;
          if (observed.ordinary) observed.ordinary->memory = backend::layout::kNoExtraWorkspace;
        }
      }
    }
    if (!limit_) PrepareChoices();
    if (limit_) return std::move(instance_);

    CreateValues();
    if (limit_) return std::move(instance_);
    AdmitConversions();
    FixLostBaselines();
    ValidateConfiguredChoices();
    FreezeChoices();
    RetireUnusedConversions();
    if (!limit_ && BaselineLegal()) instance_.baseline_ = std::move(baseline_);
    if (!instance_.baseline_) {
      Note(baseline_failure_.value_or(0), BuildIssue::Baseline);
    } else {
      instance_.ordinary_ = instance_.Resolve(*instance_.baseline_);
      instance_.ordinary_copies_.resize(instance_.copies_.size());
      for (size_t i = 0; i < instance_.ordinary_.copies.size(); ++i) {
        instance_.ordinary_copies_[instance_.ordinary_.copies[i].binding] = i;
      }
    }
    return std::move(instance_);
  }

 private:
  void Note(SiteId site, BuildIssue issue, std::optional<Conversion> copy = std::nullopt,
            std::optional<UseId> use = std::nullopt, PlacementFailure placement = PlacementFailure::None) {
    instance_.diagnostics_.push_back({site, issue, copy, use, std::nullopt, placement});
  }

  void NoteFixed(SiteId site, FixedReason reason, std::optional<UseId> use = std::nullopt) {
    instance_.diagnostics_.push_back(
        {site, BuildIssue::Fixed, std::nullopt, use, reason, PlacementFailure::None});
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

  std::optional<PricedRecipe> WeightRecipe(Recipe recipe, const LayoutRegion& region) const {
    const auto executions = region.PricingExecutions();
    if (!executions) return std::nullopt;
    std::vector<double> weighted;
    weighted.reserve(recipe.actions.size());
    for (const auto& action : recipe.actions) {
      if (!action.estimate) return std::nullopt;
      const auto [setup, recurring] = *action.estimate;
      if (!std::isfinite(setup) || setup < 0 || !std::isfinite(recurring) || recurring < 0)
        return std::nullopt;
      // A relative score is valid only for recurring work reached on the
      // same predicate. Without an absolute count setup cannot be traded
      // against a recurring cost difference.
      if (!region.executions && setup != 0) return std::nullopt;
      const double cost = setup + static_cast<double>(*executions) * recurring;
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
    const auto& tensor = graph.tensors[pending.output];
    const auto& storage = tensor.storage;
    const bool cost_model_only = instance_.cost_model_only_;
    const bool retains_proved_inputs = HasProvedExternalInputs(facts, offer);
    if (offer.recipe.output.borrowed && (storage.memref || storage.alias_of || storage.window)) return false;
    if (offer.recipe.preserved_external_result &&
        (!offer.recipe.output.borrowed || offer.recipe.preserved_external_result != tensor.definition)) {
      return false;
    }
    if (!(offer.output == facts.output->declared) &&
        (!facts.output->fresh || offer.declared ||
         (offer.recipe.output.borrowed && !offer.recipe.changed_external_result) ||
         (!offer.recipe.actions.empty() && offer.recipe.actions.back().lowering == Lowering::KeepOriginal) ||
         (storage.initialized.empty() && !retains_proved_inputs))) {
      return false;
    }
    std::vector<std::optional<size_t>> port_for_slot(facts.inputs.size());
    for (size_t i = 0; i < offer.inputs.size(); ++i) {
      auto& port = offer.inputs[i];
      const auto& use = site.uses[pending.ports[i].occurrence];
      const auto& input = facts.inputs[use.slot].tensor;
      const auto initialization = facts.inputs[use.slot].initialization;
      port_for_slot[use.slot] = i;
      if (port.layout.space != input->declared.space) return false;
      const auto& source_site = graph.sites[graph.tensors[*use.tensor].defined_at];
      const bool fixed_port = use.fixed || source_site.interval_start != site.interval_start;
      if (retains_proved_inputs) {
        // The external payload proof is for the original native call.
        // Keep the exact input version and placement that it certified.
        if (!port.native || !(port.layout == input->declared) || !Accepts(port, input->declared) ||
            graph.CheckPlacement(*use.tensor, graph.tensors[*use.tensor].defined_at, pending.ports[i],
                                 /*separately_initialized=*/true) != PlacementFailure::None) {
          return false;
        }
      } else if (fixed_port || initialization != OperandInitialization::Defined) {
        if (!offer.declared || !(port.layout == input->declared) || offer.recipe.actions.empty() ||
            offer.recipe.actions.back().lowering != Lowering::KeepOriginal) {
          return false;
        }
        // An authored ordinary adapter can still describe existing work.
        // Unproved data can use only the original layout, and stale or fixed
        // occurrences cannot drive an independently modeled adapter.
        if ((fixed_port || initialization == OperandInitialization::Unproved) &&
            std::any_of(offer.recipe.actions.begin(), offer.recipe.actions.end(),
                        [&](const Work& action) { return action.argument == use.slot; })) {
          return false;
        }
        port.native = true;
      }
      // The declared recipe prices the authored call. Its private steps,
      // if any, start with the same ordered operands as ordinary lowering.
      if (offer.declared && !cost_model_only &&
          (!port.native || !(port.layout == input->declared) || !Accepts(port, input->declared))) {
        return false;
      }
    }
    if (!ValidRecipeStructure(offer, port_for_slot)) return false;
    if (offer.recipe.output.alias_argument && !AliasLegal(pending, facts, offer)) return false;
    const auto& main = offer.recipe.actions.back();
    const auto original = As<Call>(site.invocation);
    const auto& result = graph.tensors[pending.output].definition;
    CallPtr configured;
    if (cost_model_only) {
      if (!CostModelRecipe(offer, *site.access, port_for_slot)) return false;
    } else if (offer.declared) {
      // Account for private steps already performed by the ordinary lowering.
      if (!ValidPrivateSteps(offer, port_for_slot)) return false;
    } else {
      const auto binding = CheckOperationBinding(offer.recipe, original, result, *site.access);
      if (!binding) return false;
      configured = binding->configured_call;
      if (binding->kind == OperationBinding::RetainedCall && !offer.recipe.output.borrowed) {
        const auto tile = As<TileType>(result->GetType());
        if (!HasLayout(tile, offer.output) || tile->memref_ ||
            utils::StaticPhysicalAllocationBytes(tile, offer.output.space) != offer.recipe.output.bytes) {
          return false;
        }
      }
    }
    if (main.call_template && !offer.recipe.output.alias_argument) {
      if (offer.inputs.size() != 1) return false;
      const auto slot = site.uses[pending.ports.front().occurrence].slot;
      const auto& port = offer.inputs.front();
      if (slot != 0 || !port.native || !Accepts(port, facts.inputs[slot].tensor->declared)) {
        return false;
      }
      if (!cost_model_only &&
          (!target_.ValidateRetainedConfiguration ||
           !target_.ValidateRetainedConfiguration(original, main.call_template, result, facts))) {
        return false;
      }
    }
    if (main.lowering == Lowering::Configured && !cost_model_only) {
      if (!facts.output->fresh || storage.memref || storage.alias_of || storage.window ||
          !HasLayout(main.configured_result, offer.output)) {
        return false;
      }
      if (const auto& proof = offer.recipe.changed_external_result) {
        if (offer.output == facts.output->declared || proof->space != offer.output.space ||
            proof->domain != instance_.analysis_.regions[site.region].function ||
            !CheckChangedExternal(*proof, configured)) {
          return false;
        }
      } else if (!target_.SupportsConfiguredLowering() ||
                 utils::StaticPhysicalAllocationBytes(main.configured_result, offer.output.space) !=
                     offer.recipe.output.bytes) {
        return false;
      }
      // When every port uses the authored backing, the target can already
      // match the actual invocation. Other ports are checked after routing.
      const auto authored = std::all_of(pending.ports.begin(), pending.ports.end(), [&](const auto& use_id) {
        const auto& use = site.uses[use_id.occurrence];
        const auto& port = offer.inputs[*port_for_slot[use.slot]];
        return port.native && port.layout == facts.inputs[use.slot].tensor->declared;
      });
      if (!offer.recipe.changed_external_result && authored &&
          (!configured || !target_.CanLowerConfiguredOperation(configured, facts.context))) {
        return false;
      }
    }
    for (size_t slot : offer.disjoint_output_args) {
      // A validated explicit destination is distinct while all call inputs
      // are live. Ordinary offers still rely on the authored no-alias rule.
      if (slot >= port_for_slot.size() || !port_for_slot[slot] ||
          (!main.configured_result &&
           !site.uses[pending.ports[*port_for_slot[slot]].occurrence].forbids_output_alias)) {
        return false;
      }
    }
    return true;
  }

  bool CheckChangedExternal(const backend::layout::ExternalResultProof& proof, const CallPtr& call) const {
    if (!external_storage_) external_storage_.emplace(instance_.analysis_);
    return external_storage_->CheckChangedResult(target_, proof, call);
  }

  bool AliasLegal(const PendingSite& pending, const OperationFacts& facts, const Offer& offer) const {
    const auto& graph = instance_.analysis_;
    const auto& site = graph.sites[pending.site];
    const auto& use = site.uses[pending.ports.front().occurrence];
    const auto input_id = *use.tensor;
    const auto& source = graph.tensors[input_id];
    const auto& output = graph.tensors[pending.output];
    const auto& from = offer.inputs.front().layout;
    const auto& to = offer.output;
    const auto& input = *facts.inputs[use.slot].tensor;
    const auto& result = *facts.output;
    if (!source.storage.immutable_local || !output.storage.immutable_local ||
        source.defined_at >= pending.site || graph.sites[source.defined_at].region != site.region ||
        facts.inputs[use.slot].initialization != OperandInitialization::Defined ||
        input.valid != input.shape || result.valid != result.shape) {
      return false;
    }
    const auto bytes = FixedBytes(source);
    if (!bytes || bytes != FixedBytes(output) || bytes != instance_.fixed_storage_[input_id].bytes) {
      return false;
    }
    const auto& prototype = offer.recipe.actions.front().call_template;
    if (!prototype) {
      return stable_alias_sources_[input_id] && from == input.declared && to == result.declared &&
             from == to && input.dtype == result.dtype && input.shape == result.shape;
    }

    if (facts.context.has_split_aiv || *offer.recipe.output.alias_argument != 0 ||
        prototype->args_.size() != 1 || !prototype->args_.front() ||
        !HasLayout(prototype->args_.front()->GetType(), from) || !HasLayout(prototype->GetType(), to) ||
        !BindTypedView(prototype, prototype->args_.front(), output.definition, *site.access)) {
      return false;
    }
    return !AccessTemporary(*site.access) ||
           layout_analysis::FindPrivateTemporary(graph, pending.site).has_value();
  }

  std::optional<FixedReason> CollectPorts(const CallPtr& call, const OperationFacts& facts,
                                          std::optional<TensorId> output, SiteId id,
                                          std::vector<UseId>& ports, std::optional<UseId>& rejected) const {
    const auto& graph = instance_.analysis_;
    const auto& site = graph.sites[id];
    if (!site.access) return FixedReason::Access;
    if (graph.IsFixed(id)) return FixedReason::Boundary;
    if (!output) return FixedReason::Result;
    if (!facts.output) return FixedReason::ResultFacts;
    const auto executions = graph.regions[site.region].PricingExecutions();
    if (!executions || *executions == 0) return FixedReason::ExecutionCount;

    std::vector<std::optional<size_t>> occurrences(call->args_.size());
    for (size_t i = 0; i < site.uses.size(); ++i) {
      const auto& use = site.uses[i];
      if (use.kind != UseKind::Argument || !ReadsDataArgument(*site.access, use.slot)) continue;
      if (use.slot >= facts.inputs.size() || occurrences[use.slot] || use.workspace ||
          !facts.inputs[use.slot].tensor || !use.tensor || use.operand != call->args_[use.slot]) {
        rejected = UseId{id, i};
        return FixedReason::OperandFacts;
      }
      occurrences[use.slot] = i;
    }
    for (size_t slot = 0; slot < occurrences.size(); ++slot) {
      if (!ReadsDataArgument(*site.access, slot)) continue;
      if (!occurrences[slot]) return FixedReason::OperandFacts;
      ports.push_back({id, *occurrences[slot]});
    }
    return std::nullopt;
  }

  static bool ConflictingStorage(const ResultStorage& lhs, const ResultStorage& rhs) {
    const bool lhs_known = lhs.borrowed || lhs.bytes || lhs.alias_argument;
    const bool rhs_known = rhs.borrowed || rhs.bytes || rhs.alias_argument;
    return lhs_known && rhs_known &&
           (lhs.borrowed != rhs.borrowed || lhs.alias_argument != rhs.alias_argument ||
            (lhs.bytes && rhs.bytes && lhs.bytes != rhs.bytes));
  }

  void CheckOrdinaryEvidence(SiteId id, backend::layout::OperationDescription& description) {
    auto& ordinary = description.ordinary;
    auto agreed = ordinary.output;
    bool storage_conflict = false;
    for (const auto& offer : description.offers) {
      if (!offer.declared) continue;
      const auto& storage = offer.recipe.output;
      if (!agreed.borrowed && !agreed.bytes && !agreed.alias_argument) {
        agreed = storage;
      } else {
        storage_conflict |= ConflictingStorage(agreed, storage);
        if (!agreed.bytes) agreed.bytes = storage.bytes;
      }
    }
    if (storage_conflict) {
      ordinary.output = {};
      ordinary.defines_valid_result = false;
      ordinary.fixed_read_only_input.reset();
      ordinary.direct_configured_inputs.clear();
      // Contradictory declarations cannot serve as a selectable baseline.
      description.offers.clear();
      Note(id, BuildIssue::Offer);
    }
  }

  void CollectSite(SiteId id) {
    const auto& graph = instance_.analysis_;
    const auto& site = graph.sites[id];
    evidence_->Begin(id);
    const auto call = As<Call>(site.invocation);
    const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
    const bool opaque = OpaqueExecution(site);
    auto& memory = instance_.fixed_memory_[id];
    if (!opaque && (!site.invocation || (entry && entry->GetExecutionMemoryAccessEvidence() ==
                                                      ExecutionMemoryAccessEvidence::NoAccess))) {
      memory = backend::layout::kNoExtraWorkspace;
    }
    auto* observed = instance_.site_evidence_.empty() ? nullptr : &instance_.site_evidence_[id];
    if (observed) observed->scratch_unknown = !memory.workspace;
    if (opaque || !entry) {
      if (site.invocation)
        NoteFixed(id, opaque ? FixedReason::OpaqueExecution : FixedReason::UnregisteredCall);
      return;
    }

    const auto assign = As<AssignStmt>(site.statement);
    const auto result = assign ? assign->var_ : nullptr;
    std::optional<TensorId> output;
    auto facts = evidence_->ForCall(id, call, output);
    std::vector<UseId> ports;
    std::optional<UseId> rejected;
    const auto fixed_reason = CollectPorts(call, facts, output, id, ports, rejected);
    facts.ordinary_only = fixed_reason.has_value() || facts.context.buffer_selected;
    if (!facts.ordinary_only) {
      for (const auto port : ports) {
        const auto& use = site.uses[port.occurrence];
        const auto producer = producers_[*use.tensor];
        if (!producer || use.fixed || facts.inputs[use.slot].initialization != OperandInitialization::Defined)
          continue;
        auto& layouts = facts.inputs[use.slot].owned_source_layouts;
        for (const auto& choice : modeled_[*producer].choices) {
          const auto& recipe = choice.recipe.recipe;
          if (!recipe.proves_valid_access || !recipe.output.bytes || recipe.output.borrowed ||
              recipe.output.alias_argument ||
              std::find(layouts.begin(), layouts.end(), choice.output) != layouts.end()) {
            continue;
          }
          layouts.push_back(choice.output);
        }
      }
    }
    if (!facts.ordinary_only && output && target_.DescribeOrdinaryExternalInputs) {
      if (!external_storage_) external_storage_.emplace(graph);
      facts.ordinary_external = external_storage_->OrdinaryInput(target_, *output);
    }
    auto description = target_.DescribeOperation(call, result, facts);
    if (!configured_ordinary_.empty() && configured_ordinary_[id]) {
      const auto& configured = *configured_ordinary_[id];
      description = {configured.ordinary, {}};
      if (configured.configured_writer) instance_.authored_configured_sites_.push_back(id);
    }
    CheckOrdinaryEvidence(id, description);
    fixed_reads_[id] = description.ordinary.fixed_read_only_input;
    const auto& fixed = description.ordinary.memory;
    // A missing payload proof is allowed for a fixed bound, but stale data
    // or descriptor versions cannot certify the authored workspace geometry.
    if (fixed.workspace && (fixed.workspace->bytes == 0 ||
                            std::none_of(site.uses.begin(), site.uses.end(), [&](const auto& use) {
                              return use.workspace ||
                                     (use.kind == UseKind::Argument && use.tensor &&
                                      !graph.tensors[*use.tensor].storage.versions.Covers(use.observed));
                            }))) {
      memory.workspace = fixed.workspace;
    }
    memory.borrowed_receipt = fixed.borrowed_receipt;
    if (observed) {
      *observed = {description.ordinary, description.offers.size(), 0, !memory.workspace, facts.context};
    }
    if (output && IsOp(call, "tile.set_validshape") && evidence_->PublishPadding(*output) && observed) {
      observed->readable_result = true;
    }
    if (output) {
      const auto& storage = graph.tensors[*output].storage;
      const auto& evidence = description.ordinary.output;
      if (!storage.memref && !storage.alias_of && !storage.window && !evidence.alias_argument) {
        if (evidence.borrowed) {
          instance_.fixed_storage_[*output] = {std::nullopt, true};
        } else if (evidence.bytes && *evidence.bytes > 0) {
          instance_.fixed_storage_[*output] = evidence;
        }
      }
    }

    if (output && facts.output && description.ordinary.output.bytes &&
        !description.ordinary.output.borrowed && !description.ordinary.output.alias_argument) {
      stable_alias_sources_[*output] =
          facts.ordinary_only ||
          std::all_of(description.offers.begin(), description.offers.end(), [&](const Offer& offer) {
            if (!offer.declared && !offer.recipe.proves_valid_access) return true;
            const auto& storage = offer.recipe.output;
            return offer.output == facts.output->declared && !storage.borrowed && !storage.alias_argument &&
                   storage.bytes == description.ordinary.output.bytes;
          });
    }

    // Both publication of the ordinary result and admission of a replacement
    // use the same per-argument state. Storage already checks workspace disjointness.
    const bool inputs_defined = layout_analysis::LayoutOperationEvidence::InputsDefined(facts);
    const auto publish_readable = [&](bool unambiguous, bool preserves_borrowed_backing = false) {
      if (unambiguous && output &&
          evidence_->Publish(id, *output, facts, description.ordinary, inputs_defined,
                             preserves_borrowed_backing) &&
          observed) {
        observed->readable_result = true;
      }
    };
    if (facts.ordinary_only) {
      NoteFixed(id, fixed_reason.value_or(FixedReason::MissingOrdinaryOffer), rejected);
      // The target supplied positive ordinary evidence. Fixed sites have no
      // alternate binding to validate or price.
      publish_readable(true);
      return;
    }

    const auto& region = graph.regions[site.region];
    PendingSite pending{id, static_cast<ValueId>(*output), std::move(ports), {}};
    size_t declared = 0;
    size_t legal_declared = 0;
    const Recipe* ordinary_recipe = nullptr;
    std::vector<Offer*> legal_offers;
    const auto& ordinary = description.ordinary.output;
    const auto& value = graph.tensors[*output];
    const bool borrowed_escape =
        ordinary.borrowed && (escaped_alias_roots_.count(value.storage.root.get()) ||
                              std::any_of(value.users.begin(), value.users.end(), [&](UseId user) {
                                const auto& reader = graph.sites[user.site];
                                return reader.boundary == Boundary::Return ||
                                       (reader.boundary == Boundary::ControlFlow &&
                                        reader.uses[user.occurrence].kind == UseKind::Value);
                              }));
    pending.escapes = EscapesInterval(graph, value) || borrowed_escape;
    for (auto& offer : description.offers) {
      if (!offer.declared && (!offer.recipe.proves_valid_access ||
                              (!inputs_defined && !HasProvedExternalInputs(facts, offer)))) {
        Note(id, BuildIssue::PhysicalAccess);
        continue;
      }
      const auto& offered = offer.recipe.output;
      const bool conflicts_with_ordinary =
          offer.declared && ((ordinary.borrowed && !offered.borrowed) ||
                             (ordinary.bytes && (ordinary.borrowed || ordinary.bytes != offered.bytes)));
      // A choice's storage cannot change reservations in another interval,
      // even if two implementations return the same layout.
      if ((!offer.declared && pending.escapes && !offer.recipe.preserved_external_result) ||
          conflicts_with_ordinary || !OfferLegal(pending, facts, offer)) {
        Note(id, BuildIssue::Offer);
        continue;
      }
      if (offer.declared) {
        ++legal_declared;
        ordinary_recipe = &offer.recipe;
      }
      legal_offers.push_back(&offer);
    }
    // A retained call keeps the authored backing and any external receipt.
    // An owned configuration cannot replace an ordinary external contract.
    if (!instance_.cost_model_only_ && legal_declared == 1) {
      const bool external = ordinary.borrowed || ordinary.alias_argument || fixed.borrowed_receipt ||
                            ordinary_recipe->output.borrowed || ordinary_recipe->output.alias_argument ||
                            ordinary_recipe->actions.back().borrowed_receipt;
      legal_offers.erase(
          std::remove_if(legal_offers.begin(), legal_offers.end(),
                         [&](const Offer* offer) {
                           if (offer->declared) return false;
                           const auto lowering = offer->recipe.actions.back().lowering;
                           const bool changes_descriptor = offer->recipe.changed_external_result.has_value();
                           const bool keeps_backing =
                               changes_descriptor && ordinary_recipe->output.borrowed &&
                               !fixed.borrowed_receipt && !ordinary_recipe->actions.back().borrowed_receipt &&
                               ordinary_recipe->preserved_external_result == value.definition;
                           const bool replaces_external = lowering == Lowering::Configured &&
                                                          (changes_descriptor ? !keeps_backing : external);
                           const bool changes_retained =
                               lowering == Lowering::KeepOriginal &&
                               !RetainsResultStorage(*ordinary_recipe, offer->recipe);
                           if (!replaces_external && !changes_retained) return false;
                           Note(id, BuildIssue::Offer);
                           return true;
                         }),
          legal_offers.end());
    }
    const bool preserves_borrowed_backing = legal_declared == 1 && ordinary_recipe->output.borrowed &&
                                            ordinary_recipe->proves_valid_access &&
                                            ordinary_recipe->preserved_external_result == value.definition;
    for (auto* offer : legal_offers) {
      auto recipe = WeightRecipe(std::move(offer->recipe), region);
      if (!recipe) {
        Note(id, BuildIssue::Price);
        continue;
      }
      if (offer->declared) ++declared;
      pending.choices.push_back(
          {std::move(offer->inputs), offer->output, offer->declared, std::move(*recipe), {}});
    }
    // The ordinary result evidence is independent of whether the unchanged
    // implementation was priced or any replacement remains feasible.
    publish_readable(legal_declared <= 1, preserves_borrowed_backing);
    if (observed) observed->priced = pending.choices.size();
    if (declared != 1 || legal_declared != 1) {
      NoteFixed(id, FixedReason::MissingOrdinaryOffer);
      if (!pending.choices.empty()) Note(id, BuildIssue::Baseline);
      return;
    }
    producers_[pending.output] = modeled_.size();
    modeled_.push_back(std::move(pending));
  }

  bool FixedCaptureReads(const PendingSite& pending, const std::vector<size_t>& opaque_prefix) const {
    const auto& graph = instance_.analysis_;
    const auto& value = graph.tensors[pending.output];
    const auto& producer = graph.sites[pending.site];
    const auto& storage = value.storage;
    if (!storage.fresh || storage.root != value.definition || storage.memref || storage.alias_of ||
        storage.window) {
      return false;
    }
    return std::all_of(value.users.begin(), value.users.end(), [&](UseId user) {
      const auto& reader = graph.sites[user.site];
      const auto& use = reader.uses[user.occurrence];
      const auto& body = graph.regions[reader.region];
      const auto assign = As<AssignStmt>(reader.statement);
      const auto call = As<Call>(reader.invocation);
      // In a frozen body, observed versions can be empty. Prove that the
      // original SSA receipt is never exposed except to these fixed reads.
      if (!body.enclosing_site || !body.exit_site || body.role != RegionRole::Loop ||
          !graph.IsFixed(user.site) || !use.fixed || use.workspace || !use.forbids_output_alias ||
          use.kind != UseKind::Argument || use.tensor != pending.output || use.operand != value.definition ||
          !assign || !call || assign->value_ != call || use.slot >= call->args_.size() ||
          call->args_[use.slot] != value.definition || fixed_reads_[user.site] != use.slot) {
        return false;
      }
      const auto& header = graph.sites[*body.enclosing_site];
      const auto loop = As<ForStmt>(header.statement);
      return loop && (loop->kind_ == ForKind::Sequential || loop->kind_ == ForKind::Pipeline) &&
             header.region == producer.region && header.interval_start == producer.interval_start &&
             *body.enclosing_site > pending.site && user.site < *body.exit_site &&
             opaque_prefix[*body.exit_site] == opaque_prefix[pending.site + 1] &&
             storage.versions.Covers(use.observed);
    });
  }

  void PrepareChoices() {
    const auto& graph = instance_.analysis_;
    // Reader evidence is available only after collection. Reject unproved
    // captures before interning layouts, so they cannot affect the problem.
    std::vector<size_t> opaque_prefix;
    if (std::any_of(modeled_.begin(), modeled_.end(), [](const PendingSite& pending) {
          return pending.escapes && pending.choices.size() > 1;
        })) {
      opaque_prefix.push_back(0);
      for (SiteId id = 0; id < graph.sites.size(); ++id) {
        const auto& site = graph.sites[id];
        const auto call = As<Call>(site.invocation);
        const auto* entry = call ? LookupOpEntry(call->op_) : nullptr;
        const bool uncertain =
            OpaqueExecution(site) || site.boundary == Boundary::Scope ||
            (site.invocation &&
             (!entry || entry->GetIRStage() != OpIRStage::Functional || entry->GetCrossCoreRole() ||
              (entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::Unknown &&
               !fixed_reads_[id])));
        opaque_prefix.push_back(opaque_prefix.back() + (uncertain ? 1 : 0));
      }
    }
    for (auto& pending : modeled_) {
      if (!requires_ordinary_backing_.empty() && requires_ordinary_backing_[pending.output]) {
        // The ordinary repair reads the owned result. A same-layout alias
        // would introduce a different storage contract on that copy's edge.
        const auto declared = std::find_if(pending.choices.begin(), pending.choices.end(),
                                           [](const PendingChoice& choice) { return choice.declared; });
        const auto ordinary = declared->recipe.recipe.output;
        const auto representation = declared->output;
        const auto& original = graph.tensors[pending.output].descriptor;
        pending.choices.erase(std::remove_if(pending.choices.begin(), pending.choices.end(),
                                             [&](const PendingChoice& choice) {
                                               if (choice.declared || !(choice.output == representation))
                                                 return false;
                                               const auto& recipe = choice.recipe.recipe;
                                               const auto& configured =
                                                   recipe.actions.back().configured_result;
                                               return !(recipe.output == ordinary) ||
                                                      (configured && !structural_equal(original, configured));
                                             }),
                              pending.choices.end());
      }
      if (pending.escapes && pending.choices.size() > 1) {
        const auto declared = std::find_if(pending.choices.begin(), pending.choices.end(),
                                           [](const PendingChoice& choice) { return choice.declared; });
        const auto ordinary = declared->recipe.recipe;
        const auto output = declared->output;
        const auto owner = graph.tensors[pending.output].definition.get();
        const bool captures = ordinary.preserved_external_result.get() == owner &&
                              output == evidence_->Tensor(pending.output)->declared &&
                              FixedCaptureReads(pending, opaque_prefix);
        pending.choices.erase(
            std::remove_if(pending.choices.begin(), pending.choices.end(),
                           [&](const PendingChoice& choice) {
                             if (choice.declared ||
                                 (captures && choice.output == output &&
                                  RetainsExternalResult(ordinary, choice.recipe.recipe, owner))) {
                               return false;
                             }
                             Note(pending.site, BuildIssue::Offer);
                             return true;
                           }),
            pending.choices.end());
        if (pending.choices.size() > 1) pending.captured_external_backing = owner;
        if (!instance_.site_evidence_.empty())
          instance_.site_evidence_[pending.site].priced = pending.choices.size();
      }
      if (pending.choices.size() > std::numeric_limits<uint16_t>::max()) {
        Note(pending.site, BuildIssue::Limit);
        limit_ = true;
        return;
      }
      const auto& site = graph.sites[pending.site];
      for (auto& choice : pending.choices) {
        choice.numeric.output_layout = Layout(pending.output, choice.output, pending.site);
        choice.numeric.cost = Cost(choice.recipe);
        for (size_t i = 0; i < pending.ports.size(); ++i) {
          const auto& use = site.uses[pending.ports[i].occurrence];
          const auto value = static_cast<ValueId>(*use.tensor);
          const auto& port = choice.inputs[i];
          choice.numeric.inputs.push_back({value, Layout(value, port.layout, pending.site), port.native});
        }
      }
      if (limit_) return;
    }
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
    copy_indices_.resize(values.size());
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
          requests_[port.value][port.layout].push_back({site.ports[j], &site.choices[i].inputs[j]});
        }
      }
    }

    for (SiteId site = 0; site < graph.sites.size(); ++site) {
      for (size_t use = 0; use < graph.sites[site].uses.size(); ++use) {
        const auto& occurrence = graph.sites[site].uses[use];
        if (!occurrence.tensor || modeled_uses[site][use]) continue;
        if (site < fixed_inputs_.size() && fixed_inputs_[site] &&
            fixed_inputs_[site]->use.occurrence == use) {
          const auto& fixed = *fixed_inputs_[site];
          const auto layout = fixed_layouts_[site];
          const auto value = static_cast<ValueId>(*occurrence.tensor);
          auto& count = values[value].boundary_counts[layout];
          if (count == std::numeric_limits<int>::max()) {
            Note(site, BuildIssue::Limit);
            limit_ = true;
            return;
          }
          ++count;
          requests_[value][layout].push_back({fixed.use, &fixed.port, true});
          instance_.boundaries_.push_back({fixed.use, {value, layout, fixed.port.native}, true});
        } else {
          AddBoundary({site, use});
        }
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

  struct ProducedSource {
    TileTypePtr descriptor;
    std::optional<ResultStorage> storage;
    bool readable = false;
  };

  const ExternalResultProof* OrdinaryExternal(ValueId value, uint16_t layout) const {
    return layout == 0 && external_storage_ ? external_storage_->OrdinaryInput(target_, value) : nullptr;
  }

  ProducedSource AgreedSource(ValueId value, uint16_t layout) const {
    const auto& graph = instance_.analysis_;
    const auto& authored = graph.tensors[value];
    const auto producer = producers_[value];
    if (!producer || modeled_[*producer].fixed) {
      if (layout != 0) return {};
      const auto& storage = instance_.fixed_storage_[value];
      return {authored.descriptor, storage,
              evidence_->Readable(value) || (storage.borrowed && OrdinaryExternal(value, layout))};
    }

    ProducedSource result;
    bool first = true;
    for (const auto& choice : modeled_[*producer].choices) {
      if (choice.numeric.output_layout != layout || choice.numeric.incompatible) continue;
      const auto& recipe = choice.recipe.recipe;
      const auto& action = recipe.actions.back();
      auto descriptor = action.configured_result ? action.configured_result : authored.descriptor;
      if (recipe.output.alias_argument && action.call_template) {
        descriptor = As<TileType>(action.call_template->GetType());
      }
      if (!HasLayout(descriptor, *instance_.layouts_[value][layout]) ||
          (result.descriptor && !structural_equal(result.descriptor, descriptor))) {
        return {};
      }
      // A retained receipt can be read only when the backend proves coverage
      // and preserves its original backing. The allocation remains borrowed.
      const bool readable =
          recipe.output.borrowed
              ? (recipe.proves_valid_access &&
                 (recipe.changed_external_result ||
                  (recipe.preserved_external_result == authored.definition && evidence_->Readable(value)))) ||
                    (recipe.preserved_external_result == authored.definition &&
                     OrdinaryExternal(value, layout))
          : choice.declared ? evidence_->Readable(value)
                            : recipe.proves_valid_access;
      if (first) {
        result = {descriptor, recipe.output, readable};
        first = false;
      } else {
        if (result.storage && !(*result.storage == recipe.output)) result.storage.reset();
        result.readable &= readable;
      }
    }
    return result;
  }

  void AdmitConversions() {
    const auto& graph = instance_.analysis_;
    auto& values = instance_.numeric_.values;
    for (ValueId value = 0; value < values.size(); ++value) {
      const auto& layouts = instance_.layouts_[value];
      auto& numeric = values[value];
      std::vector<std::optional<ProducedSource>> produced(layouts.size());
      for (uint16_t to = 0; to < layouts.size(); ++to) {
        const auto& wanted = requests_[value][to];
        if (wanted.empty()) continue;
        for (uint16_t from = 0; from < layouts.size(); ++from) {
          if (!(sources_[value] & Bit(from))) continue;
          const auto anchor = graph.tensors[value].defined_at;
          const auto accepts = [&](const Request& request) {
            return (!request.required || !request.port->native || from == to) &&
                   Accepts(*request.port, *layouts[from]);
          };
          if (!std::any_of(wanted.begin(), wanted.end(), accepts) ||
              std::any_of(wanted.begin(), wanted.end(),
                          [&](const Request& request) { return request.required && !accepts(request); })) {
            continue;
          }
          if (from == to) {
            numeric.forbidden_targets[from] &= ~Bit(to);
            continue;
          }
          const Conversion copy{value, from, to};
          if (instance_.cost_model_only_ && !evidence_->Readable(value)) {
            Note(anchor, BuildIssue::PhysicalAccess, copy);
            continue;
          }
          const auto* external = OrdinaryExternal(value, from);
          auto first_failure = PlacementFailure::None;
          std::optional<UseId> failed_reader;
          const auto legal_reader = [&](const Request& request) {
            if (!accepts(request)) return false;
            const auto use = request.use;
            // Keeping a FIFO receipt proves this release occurrence only.
            // An unrelated reader cannot inherit the external read extent.
            const bool covered = ProvesExternalRead(graph, value, use, external);
            const auto failure = external && !covered ? PlacementFailure::Uninitialized
                                                      : graph.CheckPlacement(value, anchor, use, covered);
            if (failure != PlacementFailure::None && !failed_reader) {
              first_failure = failure;
              failed_reader = use;
            }
            return failure == PlacementFailure::None;
          };
          if (!std::any_of(wanted.begin(), wanted.end(), legal_reader) ||
              std::any_of(wanted.begin(), wanted.end(), [&](const Request& request) {
                return request.required && !legal_reader(request);
              })) {
            Note(anchor, BuildIssue::Placement, copy, failed_reader, first_failure);
            continue;
          }
          const auto& region = graph.regions[graph.sites[anchor].region];
          const Placement placement{anchor, region.executions};
          const auto& definition = graph.tensors[value].definition;
          PlacementFacts facts{definition, evidence_->Context(graph.sites[anchor].region)};
          if (!instance_.cost_model_only_) {
            if (!produced[from]) produced[from] = AgreedSource(value, from);
            const auto& source = *produced[from];
            if (!source.descriptor || !source.storage || !source.readable) {
              Note(anchor,
                   source.descriptor && source.storage ? BuildIssue::PhysicalAccess : BuildIssue::Conversion,
                   copy);
              continue;
            }
            facts.source_storage = source.storage;
            if (source.storage->borrowed) facts.external_source = external;
            if (!structural_equal(definition->GetType(), source.descriptor)) {
              facts.source =
                  std::make_shared<Var>(definition->name_hint_, source.descriptor, definition->span_);
            }
          }
          auto recipe =
              target_.DescribeConversion(*evidence_->Tensor(value), *layouts[from], *layouts[to], facts);
          if (recipe && !recipe->proves_valid_access) {
            Note(anchor, BuildIssue::PhysicalAccess, copy);
            continue;
          }
          bool legal = false;
          if (recipe) {
            if (instance_.cost_model_only_) {
              legal = CostModelConversion(*recipe, *layouts[from], *layouts[to]);
            } else if (CheckCopyBinding(*recipe, facts.source, *layouts[from], *layouts[to])) {
              const auto& action = recipe->actions.front();
              legal = action.lowering != Lowering::Configured ||
                      (target_.SupportsConfiguredLowering() &&
                       target_.CanLowerConfiguredOperation(
                           BindCallTemplate(action.call_template, facts.source, facts.source->span_),
                           facts.context));
            }
          }
          if (!legal) {
            Note(anchor, BuildIssue::Conversion, copy);
            continue;
          }
          auto priced = WeightRecipe(std::move(*recipe), region);
          if (!priced) {
            Note(anchor, BuildIssue::Price, copy);
            continue;
          }
          numeric.forbidden_targets[from] &= ~Bit(to);
          numeric.conversion_costs[from * layouts.size() + to] = Cost(*priced);
          copy_indices_[value].push_back(instance_.copies_.size());
          instance_.copies_.push_back(
              {copy, placement, std::move(*priced), facts.source_storage, facts.context,
               facts.external_source ? std::optional{*facts.external_source} : std::nullopt});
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
      const bool accepts = Accepts(port, *layouts[from]);
      const auto placement =
          accepts && from != demand.layout
              ? graph.CheckPlacement(
                    demand.value, anchor, use,
                    ProvesExternalRead(graph, demand.value, use, OrdinaryExternal(demand.value, from)))
              : PlacementFailure::None;
      // CheckPlacement already checks this occurrence's current logical data,
      // descriptor and opaque versions. Keep the producer's physical proof too.
      if (!accepts || placement != PlacementFailure::None) {
        // The matrix is per tensor. Blocking the cell here would also
        // remove it from readers that are eligible for the conversion.
        Note(use.site, BuildIssue::SelectiveSharing, Conversion{demand.value, from, demand.layout}, use,
             placement);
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
      NoteFixed(model.site, FixedReason::LostOrdinaryChoice);
      sources_[model.output] = Bit(0);
      for (auto use : model.ports) AddBoundary(use);
    }
    for (ValueId value = 0; value < sources_.size(); ++value) {
      if (const auto mask = instance_.numeric_.values[value].native_boundary) sources_[value] &= mask;
    }
  }

  TileTypePtr ConfiguredInput(const Demand& demand, const InputPort& port) const {
    const auto& layouts = instance_.layouts_[demand.value];
    TileTypePtr agreed;
    for (uint16_t from = 0; from < layouts.size(); ++from) {
      if (!(sources_[demand.value] & Bit(from)) || !Satisfies(demand, from) ||
          !Accepts(port, *layouts[from])) {
        continue;
      }
      TileTypePtr type;
      std::optional<ResultStorage> storage;
      if (from == demand.layout) {
        const auto source = AgreedSource(demand.value, from);
        if (!source.readable) return nullptr;
        type = source.descriptor;
        storage = source.storage;
      } else {
        for (const auto index : copy_indices_[demand.value]) {
          const auto& copy = instance_.copies_[index];
          if (copy.conversion.source == from && copy.conversion.target == demand.layout) {
            type = CopyResultType(copy.recipe.recipe);
            storage = copy.recipe.recipe.output;
            break;
          }
        }
      }
      if (!type || (agreed && !structural_equal(type, agreed))) return nullptr;
      if (port.owned_bytes &&
          (!storage || storage->borrowed || storage->alias_argument || storage->bytes != port.owned_bytes ||
           type->memref_ ||
           utils::StaticPhysicalAllocationBytes(type, port.layout.space) != port.owned_bytes)) {
        return nullptr;
      }
      agreed = std::move(type);
    }
    return agreed;
  }

  bool MatchesConfiguredInputs(const PendingSite& model, const PendingChoice& choice) const {
    const auto& action = choice.recipe.recipe.actions.back();
    if (action.lowering != Lowering::Configured || instance_.cost_model_only_) return true;
    const auto& proof = choice.recipe.recipe.changed_external_result;
    if (!proof && !target_.SupportsConfiguredLowering()) return false;
    const auto& graph = instance_.analysis_;
    const auto& site = graph.sites[model.site];
    const auto original = As<Call>(site.invocation);
    const auto call = MutableCopy(original);
    std::vector<std::pair<std::pair<ValueId, uint16_t>, ExprPtr>> rebound;
    bool authored = true;
    for (size_t i = 0; i < model.ports.size(); ++i) {
      const auto& use = site.uses[model.ports[i].occurrence];
      const auto& port = choice.inputs[i];
      const auto& demand = choice.numeric.inputs[i];
      authored &= port.native && demand.layout == 0;
      if (port.owned_bytes && graph.CheckPlacement(demand.value, graph.tensors[demand.value].defined_at,
                                                   model.ports[i]) != PlacementFailure::None) {
        return false;
      }
      if (proof && OrdinaryExternal(model.output, 0)) {
        // No other binding can reuse the target's proof for the fixed
        // original input. Rechecking the result later also rechecks its
        // actual producer in the rebound graph.
        const auto producer = producers_[demand.value];
        if (!port.native || demand.layout != 0 || (producer && !modeled_[*producer].fixed)) return false;
        continue;
      }
      const auto type = ConfiguredInput(demand, port);
      if (!type) return false;
      if (!structural_equal(type, call->args_[use.slot]->GetType())) {
        const auto operand = AsVarLike(call->args_[use.slot]);
        if (!operand) return false;
        const auto key = std::make_pair(demand.value, demand.layout);
        const auto existing =
            std::find_if(rebound.begin(), rebound.end(), [&](const auto& port) { return port.first == key; });
        if (existing == rebound.end()) {
          rebound.emplace_back(key, std::make_shared<Var>(operand->name_hint_, type, operand->span_));
          call->args_[use.slot] = rebound.back().second;
        } else {
          call->args_[use.slot] = existing->second;
        }
      }
    }
    if (authored && rebound.empty()) return true;
    const auto binding = CheckOperationBinding(choice.recipe.recipe, original,
                                               graph.tensors[model.output].definition, *site.access, call);
    return binding && binding->configured_call &&
           (proof ? CheckChangedExternal(*proof, binding->configured_call)
                  : target_.CanLowerConfiguredOperation(binding->configured_call,
                                                        evidence_->Context(site.region)));
  }

  void ValidateConfiguredChoices() {
    if (instance_.cost_model_only_) return;
    for (auto& model : modeled_) {
      if (model.fixed) continue;
      for (auto& pending : model.choices) {
        if (pending.recipe.recipe.actions.back().lowering != Lowering::Configured) continue;
        auto& choice = pending.numeric;
        for (size_t i = 0; i < choice.inputs.size(); ++i) {
          if (!GuardPort(choice.inputs[i], pending.inputs[i], model.ports[i])) choice.incompatible = true;
        }
        if (!choice.incompatible && !MatchesConfiguredInputs(model, pending)) choice.incompatible = true;
        if (choice.incompatible) Note(model.site, BuildIssue::Offer);
      }
    }
  }

  void FreezeChoices() {
    for (auto& model : modeled_) {
      if (model.fixed) continue;
      Operation op{model.output, {}};
      SiteBinding binding{model.site,
                          model.ports,
                          {},
                          model.captured_external_backing,
                          evidence_->Context(instance_.analysis_.sites[model.site].region)};
      std::optional<uint16_t> declared;
      for (auto& pending : model.choices) {
        auto& choice = pending.numeric;
        if (choice.incompatible) continue;
        bool legal = true;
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
    for (const auto& boundary : instance_.boundaries_) {
      if (!boundary.demand.native) requested[boundary.demand.value] |= Bit(boundary.demand.layout);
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
    for (const auto& boundary : instance_.boundaries_) {
      if (satisfies(boundary.demand)) continue;
      baseline_failure_ = boundary.use.site;
      return false;
    }
    return true;
  }

  // Published once in definition order. A reader still needs the original
  // version and region proof, including when it reuses a materialized copy.
  std::optional<layout_analysis::LayoutOperationEvidence> evidence_;
  mutable std::optional<ExternalStorageIndex> external_storage_;
  std::vector<std::optional<backend::layout::ConfiguredOrdinaryEvidence>> configured_ordinary_;
  std::vector<bool> stable_alias_sources_;
  std::vector<std::optional<size_t>> fixed_reads_;
  std::unordered_set<const Var*> escaped_alias_roots_;
  const backend::LayoutImplementation& target_;
  LayoutInstance instance_;
  std::vector<PendingSite> modeled_;
  std::vector<uint64_t> sources_;
  std::vector<std::optional<size_t>> producers_;
  std::vector<std::vector<size_t>> copy_indices_;
  std::vector<std::vector<std::vector<Request>>> requests_;
  std::vector<std::optional<FixedInputBinding>> fixed_inputs_;
  std::vector<uint16_t> fixed_layouts_;
  std::vector<bool> requires_ordinary_backing_;
  Assignment baseline_;
  std::optional<SiteId> baseline_failure_;
  bool limit_ = false;
};

LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis, const backend::LayoutImplementation& target,
                                   bool collect_evidence) {
  return InstanceBuilder(std::move(analysis), target, collect_evidence).Build();
}

LayoutInstance BuildLayoutCostModelForTesting(LayoutAnalysis analysis,
                                              const backend::LayoutImplementation& target,
                                              bool collect_evidence) {
  return InstanceBuilder(std::move(analysis), target, collect_evidence, true).Build();
}

LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis, const backend::Backend& backend,
                                   bool collect_evidence) {
  const auto* target = backend.GetExtension<backend::LayoutImplementation>();
  return BuildLayoutInstance(std::move(analysis), target ? *target : backend::LayoutImplementation{},
                             collect_evidence);
}

LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis) {
  const auto* context = PassContext::Current();
  const auto* backend = context ? context->TryGetBackend() : nullptr;
  if (backend) return BuildLayoutInstance(std::move(analysis), *backend);
  return BuildLayoutInstance(std::move(analysis), backend::LayoutImplementation{});
}

}  // namespace pypto::ir::auto_layout
