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
#include <optional>
#include <vector>

#include "pypto/backend/common/layout_implementation.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/auto_layout/analysis.h"
#include "src/ir/transforms/auto_layout/capacity.h"
#include "src/ir/transforms/auto_layout/problem.h"

namespace pypto::backend {
class Backend;
}

namespace pypto::ir::auto_layout {

using backend::layout::InputPort;
using backend::layout::Offer;
using backend::layout::Recipe;
using backend::layout::Representation;
using backend::layout::ResultStorage;
using backend::layout::Temporary;
using backend::layout::TensorFacts;
using backend::layout::Work;
using backend::layout::WorkKind;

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
  bool preserves_captured_receipt = false;
};

inline bool SameOriginalMatReceipt(const Recipe& ordinary, const Recipe& candidate) {
  const auto keeps_receipt = [](const Recipe& recipe) {
    return recipe.original_mat_slot_bytes && recipe.output.borrowed && !recipe.output.alias_argument &&
           !recipe.output.bytes && !recipe.actions.empty() &&
           recipe.actions.back().kind == WorkKind::Transfer &&
           recipe.actions.back().lowering == backend::layout::Lowering::KeepOriginal &&
           !recipe.actions.back().borrowed_receipt;
  };
  return keeps_receipt(ordinary) && keeps_receipt(candidate) && ordinary.output == candidate.output &&
         ordinary.original_mat_slot_bytes == candidate.original_mat_slot_bytes;
}

struct CopyBinding {
  Conversion conversion;
  Placement placement;
  PricedRecipe recipe;
};

struct BoundaryBinding {
  UseId use;
  Demand demand;
};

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
  // The automatic C2V ring owns this backing; a proved Vec reservation
  // accounts for it together with every other receipt in that ring.
  bool automatic_c2v_receipt = false;
  // One tile's bytes do not bound the backing replicated by a staged loop.
  bool unbounded_stage_storage = false;

  [[nodiscard]] bool IsBorrowedMatReceipt() const {
    return space == MemorySpace::Mat && borrowed && !bytes && !automatic_c2v_receipt;
  }
};

struct MemoryLimit {
  RegionId region;
  MemorySpace space;
  uint64_t bytes;
  std::optional<uint64_t> reserved_c2v = 0;  ///< Absent when the automatic ring floor cannot be proved.

  [[nodiscard]] bool CoversAutomaticC2VReceipt(const LiveStorage& allocation) const {
    return allocation.automatic_c2v_receipt && allocation.region == region && allocation.space == space &&
           reserved_c2v.value_or(0) != 0;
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
  [[nodiscard]] const std::vector<std::optional<Representation>>& Layouts(ValueId value) const {
    return layouts_.at(value);
  }
  [[nodiscard]] const std::vector<SiteBinding>& Sites() const { return sites_; }
  [[nodiscard]] const std::vector<CopyBinding>& Copies() const { return copies_; }
  [[nodiscard]] const std::vector<BoundaryBinding>& Boundaries() const { return boundaries_; }
  [[nodiscard]] const std::vector<BuildDiagnostic>& Diagnostics() const { return diagnostics_; }
  [[nodiscard]] const std::vector<SiteBuildEvidence>& SiteEvidence() const { return site_evidence_; }
  [[nodiscard]] SelectedPlan Resolve(const Assignment& selected) const;

  // An overflow can exclude a choice only when a single changed owner
  // accounts for all changed owned storage in that space and domain.
  [[nodiscard]] std::optional<Exclusion> UniqueChangedStorageOwner(const SelectedPlan& plan, RegionId region,
                                                                   MemorySpace space) const;

 private:
  friend class InstanceBuilder;
  LayoutAnalysis analysis_;
  Problem numeric_;
  std::optional<Assignment> baseline_;
  std::vector<std::vector<std::optional<Representation>>> layouts_;
  std::vector<SiteBinding> sites_;
  std::vector<CopyBinding> copies_;
  std::vector<BoundaryBinding> boundaries_;
  std::vector<BuildDiagnostic> diagnostics_;
  std::vector<ResultStorage> fixed_storage_;
  std::vector<bool> fixed_scratch_unknown_;
  std::vector<SiteBuildEvidence> site_evidence_;
};

/// An absent baseline means the instance cannot be used for optimization.
/// The owned analysis still preserves the original program and diagnostics.
[[nodiscard]] LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis,
                                                 const backend::LayoutImplementation& target,
                                                 bool collect_evidence = false);
[[nodiscard]] LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis, const backend::Backend& backend,
                                                 bool collect_evidence = false);
[[nodiscard]] LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_INSTANCE_H_
