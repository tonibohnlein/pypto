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

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/auto_layout/analysis.h"
#include "src/ir/transforms/auto_layout/capacity.h"
#include "src/ir/transforms/auto_layout/problem.h"

namespace pypto::ir::auto_layout {

struct Representation {
  MemorySpace space;
  TileLayout block;
  TileLayout scatter;
  uint64_t fractal;
  // Distance between consecutive physical runs in bytes. Zero uses the
  // canonical pitch of the layout.
  uint64_t pitch_bytes = 0;
  PadValue pad = PadValue::null;
  CompactMode compact = CompactMode::null;

  [[nodiscard]] bool SameAddressing(const Representation& other) const;
  [[nodiscard]] bool operator==(const Representation& other) const;
};

struct TensorFacts {
  Representation declared;
  DataType dtype;
  std::array<uint64_t, 2> shape;
  std::array<uint64_t, 2> valid;
  bool fresh;
};

struct SiteFacts {
  SiteId site;
  TensorFacts output;
  std::vector<TensorFacts> inputs;
  uint64_t executions;
};

struct Placement {
  SiteId after;
  uint64_t executions;
};

struct InputPort {
  Representation layout;
  bool native = false;
  // Absent means any authorized source. Otherwise list every accepted
  // source, including identity if original backing is also accepted.
  std::optional<std::vector<Representation>> sources;
};

enum class WorkKind { Pointwise, Transfer, Repack, ByteCopy };
struct Work {
  WorkKind kind;
  uint64_t elements;  ///< Logical elements processed.
  uint64_t runs;      ///< Contiguous physical runs issued by this action.
  uint64_t source_pitch_bytes = 0;
  uint64_t destination_pitch_bytes = 0;
  // A private adapter changes the execution layout of this original slot.
  // Shared copies and the main operation use the frozen bindings.
  std::optional<size_t> argument;
  std::optional<Representation> execution_layout;
  std::optional<ObjectKind> scalar_op;
};

struct Temporary {
  MemorySpace space;
  uint64_t bytes;
  size_t first_action;
  size_t last_action;  ///< Inclusive offsets within this recipe.
  std::optional<size_t> adapted_argument;
};

struct Recipe {
  std::vector<Work> actions;
  std::optional<uint64_t> output_bytes;
  // An empty vector proves zero scratch. An absent answer leaves scratch unknown.
  std::optional<std::vector<Temporary>> temporaries;
};

struct Offer {
  std::vector<InputPort> inputs;
  Representation output;
  Recipe recipe;
  bool declared = false;
  std::vector<size_t> disjoint_output_args;
};

struct LayoutTarget {
  std::function<std::vector<Offer>(const SiteAccess&, const SiteFacts&)> implementations;
  std::function<std::optional<Recipe>(const TensorFacts&, const Representation&, const Representation&,
                                      const Placement&)>
      conversion;
  struct Estimate {
    double setup_once;
    double recurring_cycles;
  };
  /// Unweighted estimates per physical action, in recipe order.
  std::function<std::optional<std::vector<Estimate>>(const Recipe&)> price;
};

struct PricedRecipe {
  Recipe recipe;
  std::vector<double> weighted_cycles;
};

struct SiteBinding {
  SiteId site;
  std::vector<UseId> ports;
  std::vector<PricedRecipe> choices;
};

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
};

struct MemoryLimit {
  RegionId region;
  MemorySpace space;
  uint64_t bytes;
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

enum class BuildIssue { Fixed, Offer, Price, Placement, Conversion, SelectiveSharing, Baseline, Limit };

struct BuildDiagnostic {
  SiteId site;
  BuildIssue issue;
  std::optional<Conversion> conversion;
  std::optional<UseId> use;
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
  [[nodiscard]] SelectedPlan Resolve(const Assignment& selected) const;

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
};

/// An absent baseline means the instance cannot be used for optimization.
/// The owned analysis still preserves the original program and diagnostics.
[[nodiscard]] LayoutInstance BuildLayoutInstance(LayoutAnalysis analysis, const LayoutTarget& target);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_INSTANCE_H_
