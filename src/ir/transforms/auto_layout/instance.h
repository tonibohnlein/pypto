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

#ifndef PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_INSTANCE_H_
#define PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_INSTANCE_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pypto/backend/common/layout_implementation.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/auto_layout/capacity.h"
#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/utils/layout/analysis.h"

namespace pypto::ir::layout_analysis {
class LayoutOperationEvidence;
}

namespace pypto::backend {
class Backend;
}

namespace pypto::ir::auto_layout {

using backend::layout::ExternalResultProof;
using backend::layout::InputPort;
using backend::layout::Offer;
using backend::layout::Recipe;
using backend::layout::Representation;
using backend::layout::ResultStorage;
using backend::layout::Temporary;
using backend::layout::TensorFacts;
using backend::layout::Work;
using backend::layout::WorkKind;

using layout_analysis::AnalyzeLayout;
using layout_analysis::Boundary;
using layout_analysis::LayoutAnalysis;
using layout_analysis::LayoutRegion;
using layout_analysis::LayoutSite;
using layout_analysis::LayoutTensor;
using layout_analysis::PlacementFailure;
using layout_analysis::RegionId;
using layout_analysis::RegionRole;
using layout_analysis::SiteId;
using layout_analysis::TensorId;
using layout_analysis::UseId;
using layout_analysis::UseKind;

// Index the complete site inventory of one immutable program snapshot.
// Targets see ordinary, changed, and opaque sites in allocation-domain order.
class ExternalStorageIndex {
 public:
  explicit ExternalStorageIndex(const LayoutAnalysis& graph);

  [[nodiscard]] const std::vector<RegionId>& Roots() const { return roots_; }
  [[nodiscard]] std::optional<RegionId> Domain(const Function* function) const;
  [[nodiscard]] std::optional<TensorId> FindResult(RegionId domain, const Var* result) const;
  [[nodiscard]] std::optional<SiteId> FindSite(RegionId domain, const Stmt* statement) const;
  [[nodiscard]] const backend::layout::ExternalStorageReservation& Reservation(
      const backend::LayoutImplementation& target, RegionId domain, MemorySpace space);
  [[nodiscard]] bool CoversReservation(const backend::LayoutImplementation& target, RegionId domain,
                                       MemorySpace space, std::optional<uint64_t> bytes,
                                       const std::vector<VarPtr>& backings);
  [[nodiscard]] const ExternalResultProof* OrdinaryInput(const backend::LayoutImplementation& target,
                                                         TensorId value);
  [[nodiscard]] bool CheckChangedResult(const backend::LayoutImplementation& target,
                                        const backend::layout::ExternalResultProof& proof,
                                        const CallPtr& configured);

 private:
  struct IndexedReservation {
    backend::layout::ExternalStorageReservation evidence;
    std::unordered_set<const Var*> covered;
  };

  const LayoutAnalysis& graph_;
  std::vector<RegionId> roots_;
  std::unordered_map<const Function*, RegionId> domains_;
  std::vector<std::vector<backend::layout::ExternalStorageSite>> sites_;
  std::map<std::pair<RegionId, const Var*>, std::optional<TensorId>> results_;
  std::map<std::pair<RegionId, const Stmt*>, std::optional<SiteId>> statements_;
  std::map<std::pair<RegionId, MemorySpace>, IndexedReservation> reservations_;
  std::optional<std::vector<std::optional<ExternalResultProof>>> ordinary_inputs_;
};

struct Placement {
  SiteId after;
  std::optional<uint64_t> executions;  ///< Absolute execution count, when proved.
};

struct PricedRecipe {
  Recipe recipe;
  std::vector<double> weighted_cycles;  ///< Per unknown predicate occurrence if no absolute count is proved.
};

struct SiteBinding {
  SiteId site;
  std::vector<UseId> ports;
  std::vector<PricedRecipe> choices;
  const Var* captured_external_backing = nullptr;
  std::optional<backend::layout::ExecutionContext> execution = std::nullopt;
};

inline bool RetainsExternalResult(const Recipe& ordinary, const Recipe& candidate, const Var* result) {
  const auto preserves_result = [&](const Recipe& recipe) {
    return result && recipe.preserved_external_result.get() == result && recipe.output.borrowed &&
           !recipe.output.alias_argument && !recipe.output.bytes && !recipe.actions.empty() &&
           recipe.actions.back().lowering == backend::layout::Lowering::KeepOriginal &&
           !recipe.actions.back().borrowed_receipt;
  };
  return preserves_result(ordinary) && preserves_result(candidate) && ordinary.output == candidate.output;
}

struct CopyBinding {
  Conversion conversion;
  Placement placement;
  PricedRecipe recipe;
  std::optional<ResultStorage> source_storage = std::nullopt;
  std::optional<backend::layout::ExecutionContext> execution = std::nullopt;
  std::optional<ExternalResultProof> external_source = std::nullopt;
};

struct BoundaryBinding {
  UseId use;
  Demand demand;
  bool rebind = false;
};

struct FixedInputBinding {
  UseId use;
  InputPort port;
  std::shared_ptr<const Recipe> ordinary_repair;
  bool reads_borrowed_storage = false;
};

[[nodiscard]] std::vector<std::optional<FixedInputBinding>> CollectFixedInputs(
    const LayoutAnalysis& graph, const backend::LayoutImplementation& target,
    const layout_analysis::LayoutOperationEvidence& evidence, ExternalStorageIndex* external = nullptr);

/// Check the backing and the exact original read released by an external
/// proof. Other occurrences still require independent initialization.
[[nodiscard]] bool ProvesExternalRead(const LayoutAnalysis& graph, TensorId value, UseId reader,
                                      const ExternalResultProof* proof);

using BufferId = size_t;
using EventId = size_t;

struct PlanEvent {
  SiteId anchor;
  RegionId region;
  size_t time;  ///< Event position within this execution region.
  std::optional<Exclusion> owner;
  size_t step;  ///< Position within the selected recipe, if any.
  std::optional<WorkKind> work;
  double cycles;
  std::vector<BufferId> reads;
  std::optional<BufferId> write;
  std::vector<BufferId> workspace;
};

struct PlanRead {
  UseId use;
  EventId event;
  BufferId backing;
};

struct PlanCopy {
  size_t binding;
  BufferId backing;
  std::vector<UseId> users;
};

struct LiveStorage {
  RegionId region;
  std::optional<MemorySpace> space;
  std::optional<uint64_t> bytes;
  size_t first;
  size_t last;  ///< Inclusive, in region-local event positions.
  std::vector<Exclusion> owners;
  bool borrowed = false;
  // SSA identity of a directly borrowed allocation. An unresolved backing,
  // such as a temporary generated by later lowering, has no identity here.
  const Var* external_backing = nullptr;
  // One tile's bytes do not bound the backing replicated by a staged loop.
  bool unbounded_stage_storage = false;
  // Total reservation in this allocation domain and memory space.
  // Borrowed results still contribute only through their reservation.
  std::optional<uint64_t> external_reservation_bytes = std::nullopt;

  [[nodiscard]] bool HasExternalBacking(const Var* owner) const {
    return owner && external_backing == owner && borrowed && !bytes;
  }
};

struct MemoryLimit {
  RegionId region;
  MemorySpace space;
  uint64_t bytes;
  std::optional<uint64_t> fixed_reservation = 0;  ///< Absent when the allocator floor cannot be proved.
  // Index the SSA identities once for all capacity checks using this limit.
  std::unordered_set<const Var*> covered_external_backings;
  bool external_storage_is_local = false;

  [[nodiscard]] bool CoversExternalBacking(const LiveStorage& allocation) const {
    const auto owner = allocation.external_backing;
    return allocation.HasExternalBacking(owner) && allocation.region == region && allocation.space == space &&
           fixed_reservation.value_or(0) != 0 && covered_external_backings.count(owner) != 0 &&
           (!allocation.external_reservation_bytes ||
            allocation.external_reservation_bytes == fixed_reservation);
  }
};

struct SelectedPlan {
  SolveError error = SolveError::None;
  Assignment choices;
  std::vector<PlanEvent> events;
  std::vector<PlanRead> reads;
  std::vector<PlanCopy> copies;
  std::vector<LiveStorage> storage;
  std::vector<std::optional<BufferId>> tensor_backings;
  // Only these tensors contribute an allocation extent. Inherited aliases
  // and carry/branch ports can refer to a backing without defining its size.
  std::vector<bool> tensor_extent_contributors;
  std::vector<size_t> region_events;
  std::vector<RegionId> unknown_scratch;

  /// An unproved footprint in a requested region yields InvalidLifetime
  /// through CheckCapacity. The events and allocations remain inspectable.
  [[nodiscard]] std::vector<MemoryRegion> MemoryRegions(const std::vector<MemoryLimit>& limits) const;
};

enum class BuildIssue {
  Fixed,
  Offer,
  Price,
  Placement,
  Conversion,
  SelectiveSharing,
  Baseline,
  Limit,
  PhysicalAccess
};

enum class FixedReason {
  OpaqueExecution,
  UnregisteredCall,
  Access,
  Boundary,
  Result,
  ResultFacts,
  ExecutionCount,
  OperandFacts,
  MissingOrdinaryOffer,
  LostOrdinaryChoice
};

struct BuildDiagnostic {
  SiteId site;
  BuildIssue issue;
  std::optional<Conversion> conversion;
  std::optional<UseId> use;
  std::optional<FixedReason> fixed_reason;
  PlacementFailure placement_failure;
};

// Evidence from the single ordinary backend query, in analysis site order.
// A missing ordinary result means the query did not run at this site.
struct SiteBuildEvidence {
  std::optional<backend::layout::OrdinaryEvidence> ordinary;
  size_t offered = 0;
  size_t priced = 0;
  bool scratch_unknown = false;
  std::optional<backend::layout::ExecutionContext> context = std::nullopt;
  bool readable_result = false;
};

class LayoutInstance {
 public:
  [[nodiscard]] const LayoutAnalysis& Analysis() const { return analysis_; }
  [[nodiscard]] const Problem& Numeric() const { return numeric_; }
  [[nodiscard]] const std::optional<Assignment>& Baseline() const { return baseline_; }
  [[nodiscard]] const SelectedPlan& OrdinaryPlan() const { return ordinary_; }
  [[nodiscard]] bool IsOrdinaryCopy(const PlanCopy& copy) const {
    return copy.binding < ordinary_copies_.size() && ordinary_copies_[copy.binding] &&
           ordinary_.copies[*ordinary_copies_[copy.binding]].users == copy.users;
  }
  [[nodiscard]] bool HasOrdinaryCopy(size_t binding) const {
    return binding < ordinary_copies_.size() && ordinary_copies_[binding].has_value();
  }
  [[nodiscard]] const std::vector<std::optional<Representation>>& Layouts(ValueId value) const {
    return layouts_.at(value);
  }
  [[nodiscard]] const std::vector<SiteBinding>& Sites() const { return sites_; }
  [[nodiscard]] const std::vector<CopyBinding>& Copies() const { return copies_; }
  [[nodiscard]] const std::vector<BoundaryBinding>& Boundaries() const { return boundaries_; }
  [[nodiscard]] const std::vector<BuildDiagnostic>& Diagnostics() const { return diagnostics_; }
  [[nodiscard]] const std::vector<SiteBuildEvidence>& SiteEvidence() const { return site_evidence_; }
  [[nodiscard]] const std::vector<SiteId>& AuthoredConfiguredSites() const {
    return authored_configured_sites_;
  }
  [[nodiscard]] bool HasExecutableBindings() const { return !cost_model_only_; }
  [[nodiscard]] SelectedPlan Resolve(const Assignment& selected) const;

  // An overflow retry needs one changed owner in the proved domain and space.
  [[nodiscard]] std::optional<Exclusion> UniqueChangedStorageOwner(const SelectedPlan& plan, RegionId region,
                                                                   MemorySpace space) const;

 private:
  friend class InstanceBuilder;
  LayoutAnalysis analysis_;
  Problem numeric_;
  std::optional<Assignment> baseline_;
  SelectedPlan ordinary_;
  std::vector<std::optional<size_t>> ordinary_copies_;
  std::vector<std::vector<std::optional<Representation>>> layouts_;
  std::vector<SiteBinding> sites_;
  std::vector<CopyBinding> copies_;
  std::vector<BoundaryBinding> boundaries_;
  std::vector<BuildDiagnostic> diagnostics_;
  std::vector<ResultStorage> fixed_storage_;
  std::vector<backend::layout::FixedSiteMemory> fixed_memory_;
  std::vector<SiteBuildEvidence> site_evidence_;
  std::vector<SiteId> authored_configured_sites_;
  bool cost_model_only_ = false;
};

/// An absent baseline means the instance cannot be used for optimization.
/// The owned analysis still preserves the original program and diagnostics.
[[nodiscard]] LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis,
                                                 const backend::LayoutImplementation& target,
                                                 bool collect_evidence = false);
[[nodiscard]] LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis, const backend::Backend& backend,
                                                 bool collect_evidence = false);
[[nodiscard]] LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis);

/// Unit tests can exercise synthetic costs and lifetimes without executable
/// recipes. Such an instance cannot be materialized into IR.
[[nodiscard]] LayoutInstance BuildLayoutCostModelForTesting(LayoutAnalysis analysis,
                                                            const backend::LayoutImplementation& target,
                                                            bool collect_evidence = false);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_INSTANCE_H_
