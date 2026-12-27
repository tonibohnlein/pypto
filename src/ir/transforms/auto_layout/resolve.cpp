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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/ir/kind_traits.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "src/ir/transforms/auto_layout/instance.h"
#include "src/ir/transforms/utils/layout/external_storage.h"

namespace pypto::ir::auto_layout {
namespace {

constexpr uint64_t Bit(uint16_t layout) { return uint64_t{1} << layout; }

using CopyKey = std::tuple<ValueId, uint16_t, uint16_t>;

CopyKey Key(const Conversion& copy) { return {copy.value, copy.source, copy.target}; }

struct Route {
  UseId use;
  ValueId value;
  std::optional<size_t> copy;
};

struct LifetimeOwners {
  bool mandatory = false;
  bool fixed_end = false;
  std::vector<Exclusion> end;
};

bool SameOwner(const Exclusion& a, const Exclusion& b) {
  if (const auto id = std::get_if<OpId>(&a)) {
    const auto other = std::get_if<OpId>(&b);
    return other && *id == *other;
  }
  const auto other = std::get_if<Conversion>(&b);
  return other && Key(std::get<Conversion>(a)) == Key(*other);
}

void AddOwner(std::vector<Exclusion>& owners, const Exclusion& owner) {
  if (std::none_of(owners.begin(), owners.end(),
                   [&](const Exclusion& other) { return SameOwner(owner, other); })) {
    owners.push_back(owner);
  }
}

class Resolver {
 public:
  Resolver(const LayoutInstance& instance, const std::vector<ResultStorage>& fixed_storage,
           const std::vector<backend::layout::FixedSiteMemory>& fixed_memory)
      : instance_(instance),
        graph_(instance.Analysis()),
        problem_(instance.Numeric()),
        fixed_storage_(fixed_storage),
        fixed_memory_(fixed_memory),
        routes_(graph_.sites.size()),
        site_ops_(graph_.sites.size()),
        producer_(problem_.values.size()),
        view_owners_(problem_.values.size()),
        omitted_temporaries_(problem_.values.size()),
        layouts_(problem_.values.size()),
        demands_(problem_.values.size()),
        copies_at_(graph_.sites.size()),
        copy_for_binding_(instance_.PhysicalCopyCount()),
        site_events_(graph_.sites.size()),
        op_events_(problem_.operations.size()),
        copy_events_(instance_.PhysicalCopyCount()),
        domains_(graph_.regions.size()),
        fixed_anchors_(graph_.regions.size()),
        staged_regions_(graph_.regions.size()),
        explicit_children_(graph_.regions.size()) {
    plan_.region_events.resize(graph_.regions.size());
    plan_.tensor_backings.resize(graph_.tensors.size());
  }

  SelectedPlan Run(const Assignment& selected) {
    if (!Index(selected)) {
      plan_.error = SolveError::InvalidAssignment;
      return std::move(plan_);
    }
    IndexEvents();
    AllocateTensors();
    ResolveCopies();
    ResolveReaders();
    ExtendBranchReservations();
    FinishLifetimes();
    return std::move(plan_);
  }

 private:
  const Choice& SelectedChoice(OpId op) const { return problem_.operations[op].choices[plan_.choices[op]]; }

  const PricedRecipe& SelectedRecipe(OpId op) const {
    return instance_.Sites()[op].choices[plan_.choices[op]];
  }

  bool Index(const Assignment& selected) {
    if (!instance_.Baseline() || selected.size() != problem_.operations.size()) return false;
    plan_.choices = selected;
    for (ValueId value = 0; value < problem_.values.size(); ++value)
      layouts_[value] = problem_.values[value].default_source;
    for (OpId op = 0; op < selected.size(); ++op) {
      const auto& operation = problem_.operations[op];
      const auto& binding = instance_.Sites()[op];
      if (selected[op] >= operation.choices.size() || producer_[operation.output] || site_ops_[binding.site])
        return false;
      const auto declared = (*instance_.Baseline())[op];
      if (binding.captured_external_backing && selected[op] != declared &&
          (operation.choices[selected[op]].output_layout != 0 ||
           !RetainsExternalResult(binding.choices[declared].recipe, binding.choices[selected[op]].recipe,
                                  binding.captured_external_backing))) {
        return false;
      }
      site_ops_[binding.site] = op;
      producer_[operation.output] = op;
      layouts_[operation.output] = SelectedChoice(op).output_layout;
      const auto& recipe = SelectedRecipe(op).recipe;
      if (recipe.output.alias_argument && recipe.actions.back().call_template) {
        if (const auto temporary = FindPrivateTemporary(graph_, binding.site)) {
          omitted_temporaries_[*temporary] = true;
        }
      }
    }
    for (size_t copy = 0; copy < instance_.Copies().size(); ++copy) {
      const auto& binding = instance_.Copies()[copy];
      if (layouts_[binding.conversion.value] == binding.conversion.source) {
        copies_.emplace(Key(binding.conversion), copy);
      }
    }
    for (OpId op = 0; op < selected.size(); ++op) {
      const auto& binding = instance_.Sites()[op];
      const auto& inputs = SelectedChoice(op).inputs;
      if (inputs.size() != binding.ports.size()) return false;
      for (size_t i = 0; i < inputs.size(); ++i) {
        if (!DemandFor(binding.ports[i], inputs[i])) return false;
      }
    }
    for (const auto& boundary : instance_.Boundaries()) {
      if (!DemandFor(boundary.use, boundary.demand)) return false;
    }
    for (size_t i = 0; i < instance_.RetainedCopies().size(); ++i) {
      const auto copy = instance_.Copies().size() + i;
      const auto& retained = instance_.RetainedCopies()[i];
      const auto value = retained.conversion.value;
      const auto producer = producer_[value];
      if (layouts_[value] != retained.conversion.source ||
          (producer && selected[*producer] != (*instance_.Baseline())[*producer])) {
        return false;
      }
      for (const auto use : retained.readers) {
        if (!RouteThroughCopy(use, copy)) return false;
      }
    }
    for (auto& copy : plan_.copies) {
      std::sort(copy.users.begin(), copy.users.end(), [](const UseId& a, const UseId& b) {
        return std::tie(a.site, a.occurrence) < std::tie(b.site, b.occurrence);
      });
    }
    for (ValueId value = 0; value < demands_.size(); ++value) {
      const auto mask = demands_[value];
      if (problem_.values[value].single_representation && (mask & (mask - 1))) return false;
    }
    return true;
  }

  bool DemandFor(UseId use, const Demand& demand) {
    const auto& numeric = problem_.values[demand.value];
    const auto source = layouts_[demand.value];
    if (graph_.sites[use.site].uses[use.occurrence].tensor != demand.value ||
        (demand.native && source != demand.layout) ||
        (!numeric.forbidden_targets.empty() && (numeric.forbidden_targets[source] & Bit(demand.layout)))) {
      return false;
    }
    demands_[demand.value] |= Bit(demand.layout);
    if (source == demand.layout) {
      routes_[use.site].push_back({use, demand.value, std::nullopt});
      return true;
    }
    const auto found = copies_.find({demand.value, source, demand.layout});
    return found != copies_.end() && RouteThroughCopy(use, found->second);
  }

  bool RouteThroughCopy(UseId use, size_t copy) {
    const auto& binding = instance_.CopyPlacementFor(copy);
    const auto value = binding.conversion.value;
    const auto producer = producer_[value];
    if (binding.source_storage &&
        !(*binding.source_storage ==
          (producer ? SelectedRecipe(*producer).recipe.output : fixed_storage_[value]))) {
      return false;
    }
    const auto* proof = binding.external_source ? &*binding.external_source : nullptr;
    const bool covered = ProvesExternalRead(graph_, value, use, proof);
    if ((proof && !covered) ||
        graph_.CheckPlacement(value, binding.placement.after, use, covered) != PlacementFailure::None) {
      return false;
    }
    if (!copy_for_binding_[copy]) {
      copy_for_binding_[copy] = plan_.copies.size();
      copies_at_[binding.placement.after].push_back(copy);
      plan_.copies.push_back({copy, 0, {}});
    }
    const auto selected = *copy_for_binding_[copy];
    plan_.copies[selected].users.push_back(use);
    routes_[use.site].push_back({use, value, selected});
    return true;
  }

  std::optional<Exclusion> CopyAllocationOwner(size_t copy) const {
    if (instance_.IsRetainedCopy(copy)) return std::nullopt;
    return instance_.Copies()[copy].conversion;
  }

  EventId Event(SiteId site, RegionId region, std::optional<Exclusion> owner = std::nullopt, size_t step = 0,
                std::optional<WorkKind> work = std::nullopt, std::optional<double> cycles = 0) {
    const auto id = plan_.events.size();
    plan_.events.push_back(
        {site, region, plan_.region_events[region]++, owner, step, work, cycles, {}, std::nullopt, {}});
    return id;
  }

  std::vector<EventId> Events(SiteId site, RegionId region, const std::optional<Exclusion>& owner,
                              const Recipe& recipe, const std::vector<double>* weighted) {
    std::vector<EventId> ids;
    for (size_t i = 0; i < recipe.actions.size(); ++i) {
      const auto cycles = weighted ? std::optional{weighted->at(i)} : std::nullopt;
      ids.push_back(Event(site, region, owner, i, recipe.actions[i].kind, cycles));
    }
    return ids;
  }

  void IndexEvents() {
    for (RegionId id = 0; id < graph_.regions.size(); ++id) {
      const auto parent = graph_.regions[id].enclosing_site;
      if (parent) {
        const auto outer = graph_.sites[*parent].region;
        domains_[id] = domains_[outer];
        staged_regions_[id] = staged_regions_[outer];
        if (const auto loop = As<ForStmt>(graph_.sites[*parent].statement)) {
          staged_regions_[id] =
              staged_regions_[id] || loop->HasAttr(kSoftwarePipelineSlotsAttr) ||
              (loop->kind_ == ForKind::Pipeline && loop->GetAttr<int>(kPipelineStagesAttr, 0) != 1);
        }
        if (graph_.regions[id].allows_local_choices) {
          explicit_children_[outer].push_back(id);
        } else {
          fixed_anchors_[id] = fixed_anchors_[outer].value_or(*parent);
        }
      } else {
        domains_[id] = id;
      }
    }
    std::vector<bool> unknown(graph_.regions.size());
    for (SiteId id = 0; id < graph_.sites.size(); ++id) {
      const auto& site = graph_.sites[id];
      const auto domain = domains_[site.region];
      if (const auto anchor = fixed_anchors_[site.region]) {
        // Fixed nested execution may touch surrounding storage. Preserve its
        // read through the enclosing event instead of inventing a new heap.
        site_events_[id] = site_events_[*anchor];
      } else if (const auto op = site_ops_[id]) {
        const auto& priced = SelectedRecipe(*op);
        op_events_[*op] = Events(id, domain, *op, priced.recipe, &priced.weighted_cycles);
        site_events_[id] = op_events_[*op].back();
      } else {
        site_events_[id] = Event(id, domain);
      }
      for (size_t copy : copies_at_[id]) {
        const auto* weighted =
            instance_.IsRetainedCopy(copy) ? nullptr : &instance_.Copies()[copy].recipe.weighted_cycles;
        // An invariant copy has an exact physical identity and no numeric
        // allocation owner that capacity repair could exclude.
        const auto& conversion = instance_.CopyPlacementFor(copy).conversion;
        copy_events_[copy] = Events(id, domain, conversion, instance_.CopyRecipeFor(copy), weighted);
      }
      if (!site_ops_[id]) {
        const auto& memory = fixed_memory_[id];
        const auto event = site_events_[id];
        if (!memory.workspace) {
          unknown[domain] = true;
        } else if (memory.workspace->bytes != 0) {
          // A fixed nested anchor can combine statements, and replicating
          // stages need a separate bound before a site-local charge is safe.
          if (!event || fixed_anchors_[site.region] || staged_regions_[site.region] ||
              !memory.workspace->space) {
            unknown[domain] = true;
          } else {
            const auto workspace = Allocate(*event, *event, memory.workspace->space, memory.workspace->bytes);
            plan_.events[*event].workspace.push_back(workspace);
          }
        }
        if (event && memory.borrowed_receipt) {
          Allocate(*event, *event, memory.borrowed_receipt, std::nullopt, std::nullopt, false, true);
        }
      }
    }
    for (RegionId id = 0; id < unknown.size(); ++id) {
      if (unknown[id]) plan_.unknown_scratch.push_back(id);
    }
  }

  BufferId Allocate(EventId first, EventId last, std::optional<MemorySpace> space,
                    std::optional<uint64_t> bytes, std::optional<Exclusion> owner = std::nullopt,
                    bool mandatory = false, bool borrowed = false) {
    const auto id = plan_.storage.size();
    const auto& begin = plan_.events[first];
    const auto& end = plan_.events[last];
    plan_.storage.push_back({begin.region, space, bytes, begin.time, end.time, {}, borrowed});
    if (owner) plan_.storage.back().owners.push_back(*owner);
    lifetime_.push_back({mandatory, false, {}});
    return id;
  }

  std::optional<Exclusion> OutputOwner(OpId op) const {
    const auto& choices = problem_.operations[op].choices;
    const auto& bindings = instance_.Sites()[op].choices;
    for (size_t i = 1; i < choices.size(); ++i) {
      const auto& a = bindings[i].recipe.output;
      const auto& b = bindings[0].recipe.output;
      if (choices[i].output_layout != choices[0].output_layout || !(a == b)) {
        return op;
      }
    }
    return std::nullopt;
  }

  void AllocateTensors() {
    // Buffer identities are scoped to one execution domain even if two
    // functions happen to reuse the same Var object in the snapshot.
    std::vector<std::unordered_map<const Var*, BufferId>> roots(graph_.regions.size());
    plan_.tensor_extent_contributors.resize(graph_.tensors.size());
    for (ValueId value = 0; value < graph_.tensors.size(); ++value) {
      const auto& tensor = graph_.tensors[value];
      const auto event = site_events_[tensor.defined_at];
      if (!event || omitted_temporaries_[value]) continue;
      auto space = tensor.descriptor->memory_space_;
      auto result = fixed_storage_[value];
      const auto op = producer_[value];
      if (op) {
        space = instance_.Layouts(value)[layouts_[value]]->space;
        if (!tensor.storage.memref) result = SelectedRecipe(*op).recipe.output;
      }
      if (result.alias_argument) {
        const auto& route = routes_[tensor.defined_at].front();
        const auto backing = plan_.tensor_backings[route.value];
        if (!op || route.copy || !backing || plan_.storage[*backing].borrowed ||
            plan_.storage[*backing].space != space ||
            (SelectedRecipe(*op).recipe.actions.front().call_template &&
             (!plan_.storage[*backing].bytes ||
              plan_.storage[*backing].bytes != fixed_storage_[value].bytes))) {
          plan_.error = SolveError::InvalidLifetime;
          continue;
        }
        plan_.tensor_backings[value] = backing;
        view_owners_[value] = *op;
        Extend(*backing, *event, *op);
        continue;
      }
      if (const auto init = tensor.carry_init) {
        const auto& initial = graph_.tensors[*init];
        const auto backing = plan_.tensor_backings[*init];
        // The allocator uses the initial value as the carry's storage
        // carrier. A mismatched explicit binding needs an ownership proof.
        if (!backing || space != plan_.storage[*backing].space ||
            (tensor.storage.memref && tensor.storage.memref != initial.storage.memref)) {
          plan_.error = SolveError::InvalidLifetime;
          continue;
        }
        plan_.tensor_backings[value] = backing;
        const auto& region = graph_.regions[graph_.sites[tensor.defined_at].region];
        const auto end = region.exit_site && graph_.sites[tensor.defined_at].boundary == Boundary::LoopEntry
                             ? site_events_[*region.exit_site]
                             : event;
        if (end) Extend(*backing, *end, std::nullopt);
        continue;
      }

      if (tensor.branch_sources) {
        const auto& sources = *tensor.branch_sources;
        if (sources.empty()) {
          result.bytes.reset();
        } else if (const auto first = plan_.tensor_backings[sources.front()];
                   first &&
                   std::all_of(sources.begin(), sources.end(),
                               [&](TensorId source) { return plan_.tensor_backings[source] == first; }) &&
                   plan_.storage[*first].space == space &&
                   (!tensor.storage.memref ||
                    tensor.storage.memref == graph_.tensors[sources.front()].storage.memref)) {
          plan_.tensor_backings[value] = first;
          Extend(*first, *event, std::nullopt);
          continue;
        }
      }

      const auto& memref = tensor.storage.memref;
      const bool mandatory = memref && (memref->is_pinned_ || memref->slot_count_ > 1);
      auto& map = roots[plan_.events[*event].region];
      const auto alias = tensor.storage.alias_of;
      const auto root = tensor.storage.root;
      std::optional<BufferId> existing;
      if (alias) existing = plan_.tensor_backings[*alias];
      if (!existing && root) {
        if (const auto found = map.find(root.get()); found != map.end()) existing = found->second;
      }

      auto& backing = plan_.tensor_backings[value];
      if (!existing) {
        plan_.tensor_extent_contributors[value] = true;
        backing = Allocate(*event, *event, space, result.bytes, op ? OutputOwner(*op) : std::nullopt,
                           mandatory, result.borrowed);
        // An ordinary owned result may get one allocation per overlapping
        // stage even when the operation proves zero extra scratch. No local
        // choices are admitted in these regions, so test their fixed storage
        // only in the spaces that a surrounding choice can affect.
        plan_.storage[*backing].unbounded_stage_storage =
            !result.borrowed && staged_regions_[graph_.sites[tensor.defined_at].region];
        if (result.borrowed && tensor.field.empty()) {
          plan_.storage[*backing].external_backing = tensor.definition.get();
        }
        if (root) map.emplace(root.get(), *backing);
      } else {
        backing = existing;
        auto& storage = plan_.storage[*backing];
        if (storage.space != space) storage.space.reset();
        // An inherited view occupies its parent's allocation. An explicit
        // window contributes its byte footprint to the common base instead.
        if (!alias || tensor.descriptor->memref_.value_or(nullptr)) {
          plan_.tensor_extent_contributors[value] = true;
          storage.bytes = storage.bytes && result.bytes
                              ? std::optional{std::max(*storage.bytes, *result.bytes)}
                              : std::nullopt;
          storage.borrowed |= result.borrowed;
        }
        lifetime_[*backing].mandatory |= mandatory;
        // A fixed in-place definition still observes this allocation here.
        Extend(*backing, *event, std::nullopt);
      }
      if (tensor.branch_sources) {
        for (const auto source : *tensor.branch_sources) {
          const auto source_backing = plan_.tensor_backings[source];
          if (source_backing && source_backing != backing) {
            branch_reservations_.emplace_back(*source_backing, *backing);
          }
        }
      }
      if (op) {
        const auto& proof = SelectedRecipe(*op).recipe.changed_external_result;
        if (proof) {
          auto& storage = plan_.storage[*backing];
          if (existing || !storage.HasExternalBacking(proof->backing.get()) || space != proof->space) {
            plan_.error = SolveError::InvalidLifetime;
            continue;
          }
          storage.external_reservation_bytes = proof->reservation_bytes;
        }
        if (proof || !result.borrowed) plan_.events[*event].write = *backing;
      }
    }
  }

  void Extend(BufferId backing, EventId event, std::optional<Exclusion> owner) {
    auto& storage = plan_.storage[backing];
    const auto& use = plan_.events[event];
    if (storage.region != use.region || storage.first > use.time) {
      plan_.error = SolveError::InvalidLifetime;
      return;
    }
    if (use.time < storage.last) return;
    auto& lifetime = lifetime_[backing];
    if (use.time > storage.last) {
      storage.last = use.time;
      lifetime.end.clear();
      lifetime.fixed_end = false;
    }
    if (!owner) {
      lifetime.fixed_end = true;
      lifetime.end.clear();
    } else if (!lifetime.fixed_end) {
      AddOwner(lifetime.end, *owner);
    }
  }

  std::vector<std::optional<BufferId>> Temporaries(const Recipe& recipe, const std::vector<EventId>& events,
                                                   std::optional<Exclusion> owner) {
    std::vector<std::optional<BufferId>> results(events.size());
    // These reservations add at coincident events. No proven workspace
    // reuse is assumed for capacity.h's maximum-scratch field.
    for (const auto& temporary : *recipe.temporaries) {
      const auto id = Allocate(events[temporary.first_action], events[temporary.last_action], temporary.space,
                               temporary.bytes, owner);
      if (temporary.adapted_argument) results[temporary.first_action] = id;
    }
    return results;
  }

  void ExtendValue(ValueId value, BufferId backing, EventId event, std::optional<Exclusion> owner) {
    if (const auto view = view_owners_[value]) {
      Extend(backing, event, *view);
      if (!owner) return;
    }
    Extend(backing, event, owner);
  }

  void ResolveCopies() {
    for (auto& selected : plan_.copies) {
      const auto& binding = instance_.CopyPlacementFor(selected.binding);
      const auto& recipe = instance_.CopyRecipeFor(selected.binding);
      const auto owner = CopyAllocationOwner(selected.binding);
      const auto& events = copy_events_[selected.binding];
      const auto [value, source, target] = binding.conversion;
      const auto root = plan_.tensor_backings[value];
      if (!root || events.empty()) {
        plan_.error = SolveError::InvalidLifetime;
        continue;
      }
      if (binding.source_storage) {
        const auto& expected = *binding.source_storage;
        const auto& live = plan_.storage[*root];
        if (live.space != instance_.Layouts(value)[source]->space || live.borrowed != expected.borrowed ||
            (expected.borrowed && !live.HasExternalBacking(graph_.tensors[value].definition.get())) ||
            (!expected.alias_argument && expected.bytes && (!live.bytes || *live.bytes < *expected.bytes))) {
          plan_.error = SolveError::InvalidLifetime;
          continue;
        }
      }
      if (const auto& proof = binding.external_source) {
        auto& storage = plan_.storage[*root];
        if (!storage.HasExternalBacking(proof->backing.get()) || storage.space != proof->space ||
            (storage.external_reservation_bytes &&
             storage.external_reservation_bytes != proof->reservation_bytes)) {
          plan_.error = SolveError::InvalidLifetime;
          continue;
        }
        storage.external_reservation_bytes = proof->reservation_bytes;
      }
      selected.backing = Allocate(events.front(), events.back(), instance_.Layouts(value)[target]->space,
                                  recipe.output.bytes, owner);
      plan_.events[events.front()].reads.push_back(*root);
      plan_.events[events.back()].write = selected.backing;
      // Only the pack reads the original representation. Later readers
      // extend the copied allocation and have no use of the source root.
      ExtendValue(value, *root, events.back(), owner);
      Temporaries(recipe, events, owner);
    }
  }

  std::optional<size_t> Adapter(const Recipe& recipe, size_t port) const {
    for (size_t i = 0; i < recipe.actions.size(); ++i) {
      if (recipe.actions[i].argument == port) return i;
    }
    return std::nullopt;
  }

  std::optional<Exclusion> ReaderOwner(OpId op, size_t port, size_t slot) const {
    const auto& choices = problem_.operations[op].choices;
    const auto& recipes = instance_.Sites()[op].choices;
    const auto read_step = [&](const Recipe& recipe) {
      return Adapter(recipe, slot).value_or(recipe.actions.size() - 1);
    };
    const auto step = read_step(recipes.front().recipe);
    for (size_t i = 1; i < choices.size(); ++i) {
      if (choices[i].inputs[port].layout != choices[0].inputs[port].layout ||
          read_step(recipes[i].recipe) != step) {
        return op;
      }
    }
    return std::nullopt;
  }

  std::optional<EventId> CaptureEnd(RegionId defining_region, SiteId reader) const {
    const auto& children = explicit_children_[defining_region];
    // Child bodies occupy contiguous site ranges. Only the first loop
    // entered from the defining region can re-execute the captured read.
    const auto next = std::upper_bound(
        children.begin(), children.end(), reader,
        [&](SiteId site, RegionId child) { return site < *graph_.regions[child].enclosing_site; });
    if (next == children.begin()) return std::nullopt;
    const auto exit = *graph_.regions[*std::prev(next)].exit_site;
    return reader < exit ? site_events_[exit] : std::nullopt;
  }

  void RecordUse(const Route& route, EventId event, std::optional<Exclusion> owner) {
    const auto backing =
        route.copy ? std::optional{plan_.copies[*route.copy].backing} : plan_.tensor_backings[route.value];
    if (!backing || *backing >= plan_.storage.size()) {
      plan_.error = SolveError::InvalidLifetime;
      return;
    }
    const auto& use = graph_.sites[route.use.site].uses[route.use.occurrence];
    if (const auto producer = producer_[route.value];
        producer && instance_.Sites()[*producer].captured_external_backing &&
        plan_.choices[*producer] != (*instance_.Baseline())[*producer] &&
        (route.copy || site_ops_[route.use.site] || use.workspace ||
         plan_.storage[*backing].space != graph_.tensors[route.value].descriptor->memory_space_ ||
         !plan_.storage[*backing].HasExternalBacking(
             instance_.Sites()[*producer].captured_external_backing))) {
      plan_.error = SolveError::InvalidLifetime;
      return;
    }
    if (use.workspace) {
      plan_.events[event].workspace.push_back(*backing);
    } else {
      plan_.events[event].reads.push_back(*backing);
      plan_.reads.push_back({route.use, event, *backing});
    }
    if (route.copy) {
      Extend(*backing, event, std::nullopt);
    } else {
      const auto& value = graph_.tensors[route.value];
      const auto defining_region = graph_.sites[value.defined_at].region;
      const auto end = CaptureEnd(defining_region, route.use.site);
      ExtendValue(route.value, *backing, end.value_or(event), owner);
    }
  }

  void ResolveReaders() {
    for (SiteId id = 0; id < routes_.size(); ++id) {
      const auto main = site_events_[id];
      if (!main) continue;
      const auto op = site_ops_[id];
      size_t i = 0;
      if (op) {
        const auto& recipe = SelectedRecipe(*op).recipe;
        const auto& events = op_events_[*op];
        const auto ports = instance_.Sites()[*op].ports.size();
        const auto call = As<Call>(graph_.sites[id].invocation);
        const auto owner =
            problem_.operations[*op].choices.size() > 1 ? std::optional<Exclusion>{*op} : std::nullopt;
        const auto results = Temporaries(recipe, events, owner);
        if (const auto receipt = recipe.actions.back().borrowed_receipt) {
          Allocate(*main, *main, *receipt, std::nullopt, std::nullopt, false, true);
        }
        std::vector<std::optional<BufferId>> adapted(call->args_.size());
        for (size_t step = 0; step + 1 < events.size(); ++step) {
          const auto slot = *recipe.actions[step].argument;
          auto& action = plan_.events[events[step]];
          if (adapted[slot]) action.reads.push_back(*adapted[slot]);
          action.write = results[step];
          adapted[slot] = action.write;
        }
        for (; i < ports; ++i) {
          if (recipe.output.alias_argument) continue;  // A view refers to bytes without reading them.
          const auto& route = routes_[id][i];
          const auto slot = graph_.sites[id].uses[route.use.occurrence].slot;
          const auto step = Adapter(recipe, slot);
          RecordUse(route, step ? events[*step] : *main, ReaderOwner(*op, i, slot));
          if (adapted[slot]) plan_.events[*main].reads.push_back(*adapted[slot]);
        }
      }
      // Boundary uses preserve the original backing even when they are on
      // a modeled statement (for example, metadata outside a port binding).
      for (; i < routes_[id].size(); ++i) {
        const auto& route = routes_[id][i];
        if (!omitted_temporaries_[route.value]) RecordUse(route, *main, std::nullopt);
      }
    }
  }

  void ExtendBranchReservations() {
    // Different branch-local sources may own a result after the join.
    // Keep their reservations separate until ownership and physical reuse
    // are proved. Reverse definition order also handles nested branch results.
    for (auto edge = branch_reservations_.rbegin(); edge != branch_reservations_.rend(); ++edge) {
      const auto [source, result] = *edge;
      auto& input = plan_.storage[source];
      const auto& output = plan_.storage[result];
      if (input.region != output.region || input.first > output.last) {
        plan_.error = SolveError::InvalidLifetime;
      } else if (output.last >= input.last) {
        input.last = output.last;
        lifetime_[source].fixed_end = true;
        lifetime_[source].end.clear();
      }
    }
  }

  void FinishLifetimes() {
    for (BufferId id = 0; id < plan_.storage.size(); ++id) {
      auto& storage = plan_.storage[id];
      const auto& lifetime = lifetime_[id];
      if (lifetime.mandatory) {
        storage.first = 0;
        storage.last = plan_.region_events[storage.region] - 1;
        storage.owners.clear();
      } else if (storage.owners.empty() && !lifetime.fixed_end) {
        // A producer or conversion owner already controls this allocation.
        // A reader alone cannot remove that reservation.
        for (const auto& owner : lifetime.end) AddOwner(storage.owners, owner);
      }
    }
  }

  const LayoutInstance& instance_;
  const LayoutAnalysis& graph_;
  const Problem& problem_;
  const std::vector<ResultStorage>& fixed_storage_;
  const std::vector<backend::layout::FixedSiteMemory>& fixed_memory_;
  SelectedPlan plan_;
  std::vector<std::vector<Route>> routes_;
  std::vector<std::optional<OpId>> site_ops_;
  std::vector<std::optional<OpId>> producer_;
  std::vector<std::optional<OpId>> view_owners_;
  std::vector<bool> omitted_temporaries_;
  std::vector<uint16_t> layouts_;
  std::vector<uint64_t> demands_;
  std::map<CopyKey, size_t> copies_;
  std::vector<std::vector<size_t>> copies_at_;
  std::vector<std::optional<size_t>> copy_for_binding_;
  std::vector<std::optional<EventId>> site_events_;
  std::vector<std::vector<EventId>> op_events_;
  std::vector<std::vector<EventId>> copy_events_;
  std::vector<RegionId> domains_;
  std::vector<std::optional<SiteId>> fixed_anchors_;
  std::vector<bool> staged_regions_;
  std::vector<std::vector<RegionId>> explicit_children_;
  std::vector<LifetimeOwners> lifetime_;
  std::vector<std::pair<BufferId, BufferId>> branch_reservations_;
};

}  // namespace

SelectedPlan LayoutInstance::Resolve(const Assignment& selected) const {
  return Resolver(*this, fixed_storage_, fixed_memory_).Run(selected);
}

std::optional<Exclusion> LayoutInstance::UniqueChangedStorageOwner(const SelectedPlan& plan, RegionId region,
                                                                   MemorySpace space) const {
  if (!Baseline() || plan.error != SolveError::None) return std::nullopt;
  const auto& ordinary = OrdinaryPlan();
  if (ordinary.error != SolveError::None) return std::nullopt;

  std::set<CopyKey> ordinary_copies;
  for (const auto& copy : plan.copies) {
    if (!IsRetainedCopy(copy.binding) && IsOrdinaryCopy(copy))
      ordinary_copies.insert(Key(Copies()[copy.binding].conversion));
  }
  std::optional<Exclusion> changed;
  for (const auto& storage : plan.storage) {
    if (storage.region != region || storage.space != space || storage.borrowed) continue;
    for (const auto& owner : storage.owners) {
      if (const auto* op = std::get_if<OpId>(&owner)) {
        if (plan.choices[*op] == ordinary.choices[*op]) continue;
      } else if (ordinary_copies.count(Key(std::get<Conversion>(owner)))) {
        continue;
      }
      if (changed && !SameOwner(*changed, owner)) return std::nullopt;
      changed = owner;
    }
  }
  return changed;
}

std::vector<MemoryRegion> SelectedPlan::MemoryRegions(const std::vector<MemoryLimit>& limits) const {
  // CheckCapacity reports InvalidLifetime for an allocation outside its
  // timeline. Use that result to stop capacity repair on unproved storage.
  const auto invalid = [] { return std::vector<MemoryRegion>{{0, 0, {}, {{0, 0, 1, 0, {}}}}}; };
  if (error != SolveError::None) return invalid();

  std::map<std::pair<RegionId, MemorySpace>, size_t> indexes;
  std::vector<bool> checked(region_events.size());
  std::vector<MemoryRegion> memory;
  for (const auto& limit : limits) {
    if (!limit.fixed_reservation || limit.region >= region_events.size() ||
        region_events[limit.region] == 0 ||
        std::binary_search(unknown_scratch.begin(), unknown_scratch.end(), limit.region) ||
        !indexes.emplace(std::pair{limit.region, limit.space}, memory.size()).second) {
      return invalid();
    }
    checked[limit.region] = true;
    // The reservation is present during every event. MemoryRegion::mandatory is a
    // separate peak bound, so the additive floor belongs on the timeline.
    memory.push_back(
        {limit.bytes, 0, std::vector<uint64_t>(region_events[limit.region], *limit.fixed_reservation), {}});
  }
  for (const auto& allocation : storage) {
    if (!checked[allocation.region]) continue;
    if (!allocation.space) return invalid();
    const auto found = indexes.find({allocation.region, *allocation.space});
    if (found == indexes.end()) continue;
    if (limits[found->second].CoversExternalBacking(allocation)) continue;
    if (!allocation.bytes || allocation.unbounded_stage_storage) return invalid();
    memory[found->second].allocations.push_back(
        {allocation.first, allocation.last, *allocation.bytes, 0, allocation.owners});
  }
  return memory;
}

}  // namespace pypto::ir::auto_layout
