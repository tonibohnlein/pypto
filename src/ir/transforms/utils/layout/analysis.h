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

#ifndef PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_ANALYSIS_H_
#define PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_ANALYSIS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/layout_access.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace pypto::ir::layout_analysis {

using SiteId = size_t;
using TensorId = size_t;
using RegionId = size_t;

enum class Boundary {
  None,
  Entry,
  LoopEntry,
  BranchEntry,
  Return,
  ControlFlow,
  ControlExit,
  Scope,
  Call,
  Submit,
  Tuple,
  Opaque
};
enum class UseKind { Argument, Dependency, Value, Yield, Metadata };

enum class OperandEffect { None, Unknown, ReadOnly, Read, Write, ReadWrite, DescriptorWrite };

struct StorageVersions {
  std::optional<SiteId> data;
  std::optional<SiteId> descriptor;
  std::optional<SiteId> opaque;

  [[nodiscard]] bool Covers(const StorageVersions& observed) const {
    return data >= observed.data && descriptor >= observed.descriptor && opaque >= observed.opaque;
  }
};

struct TileStorage {
  // Explicit MemRef base or compiler-owned fresh Tile identity. A missing
  // root leaves storage relationships unproved, including for parameters.
  VarPtr root;
  MemRefPtr memref;
  std::optional<TensorId> alias_of;
  bool fresh = false;
  bool window = false;
  bool full_padding = false;     ///< Full payload proof from its current padding producer.
  bool immutable_local = false;  ///< Fresh backing with only local read-only uses.
  std::optional<int64_t> row_bytes;
  std::optional<std::array<int64_t, 2>> offsets;
  // Initialized rectangle from this view's logical origin. It can differ
  // from the current valid_shape. Empty means no coverage proof.
  std::vector<ExprPtr> initialized;
  StorageVersions versions;
};

enum class PlacementFailure {
  None,
  Boundary,
  Order,
  UnknownStorage,
  Uninitialized,
  Data,
  Descriptor,
  Opaque
};

struct UseId {
  SiteId site;
  size_t occurrence;

  [[nodiscard]] bool operator==(const UseId& other) const {
    return site == other.site && occurrence == other.occurrence;
  }
};

struct LayoutUse {
  UseKind kind;
  // The original argument, dependency or result position. A tuple argument can
  // have several occurrences at this same position, one per Tile field.
  size_t slot;
  ExprPtr operand;
  std::optional<TensorId> tensor;
  bool fixed;
  bool forbids_output_alias = false;  ///< Established by the original operator's allocation contract.
  StorageVersions observed;
  bool initialized = false;  ///< The declared valid elements are current before this site's effects.
  bool workspace = false;
  OperandEffect effect = OperandEffect::None;

  [[nodiscard]] bool ReadsData() const {
    return effect == OperandEffect::Read || effect == OperandEffect::ReadWrite;
  }

  [[nodiscard]] bool MayWriteData() const {
    return effect == OperandEffect::Unknown || effect == OperandEffect::Write ||
           effect == OperandEffect::ReadWrite;
  }

  [[nodiscard]] bool HasCurrentInitialization(const StorageVersions& definition) const {
    return initialized && definition.Covers(observed);
  }
};

struct LayoutTensor {
  VarPtr definition;
  SiteId defined_at;
  size_t result_slot;
  // Empty for a direct Tile SSA definition. The first index names the
  // outermost field for a Tile inside a tuple.
  std::vector<size_t> field;
  TileTypePtr descriptor;
  ExprPtr declared_alias;
  std::vector<UseId> users;
  TileStorage storage;
  // Direct Tile carries and their results keep the init value's allocation.
  std::optional<TensorId> carry_init = std::nullopt;
  // A branch result refers to the source in whichever arm ran. An empty
  // engaged vector means one of the original sources has unproved ownership.
  std::optional<std::vector<TensorId>> branch_sources = std::nullopt;
};

enum class RegionRole { Function, Scope, Loop, Then, Else };

struct LayoutRegion {
  FunctionPtr function;
  std::optional<SiteId> enclosing_site;
  // The declared partition dimension, when this is a split execution scope.
  std::optional<int> split_axis;
  std::optional<uint64_t> executions;
  std::optional<uint64_t> local_executions = std::nullopt;
  // The parent-region event after the original structured statement's bodies.
  std::optional<SiteId> exit_site = std::nullopt;
  bool allows_local_choices = false;
  RegionRole role = RegionRole::Function;
  // Exact recurring-work multiplier per occurrence of an unknown predicate.
  // Absent for arithmetic overflow or an unmodeled bound.
  std::optional<uint64_t> relative_executions = std::nullopt;

  [[nodiscard]] std::optional<uint64_t> PricingExecutions() const {
    return executions ? executions : relative_executions;
  }
};

struct StoreOperands {
  // This index belongs to this site's uses in the current snapshot.
  std::optional<size_t> input_occurrence;
  size_t destination_slot;
  VarPtr destination;
  bool gm_write_chain = false;
};

struct LayoutSite {
  RegionId region;
  // Null at function and structured body entry. Yield sites use the original body.
  StmtPtr statement;
  StmtPtr parent_statement;
  ExprPtr invocation;
  Boundary boundary;
  std::optional<SiteAccess> access;
  std::vector<TensorId> results;
  std::vector<LayoutUse> uses;
  bool opaque_execution = false;  ///< An unmodelled nested invocation.
  AccessFailure access_failure = AccessFailure::None;
  bool retained_load = false;   ///< Ordinary result coverage, without a proof for a new GM read.
  bool blocked_suffix = false;  ///< A preceding control may not return to this site.
  SiteId interval_start = 0;    ///< First site with the same execution predicate in this region.
  std::optional<StoreOperands> store_operands = std::nullopt;
  std::optional<LoadSiteAccess> load = std::nullopt;
  // The original offset-free window source and destination, by argument slot.
  std::optional<std::array<size_t, 2>> origin_write = std::nullopt;
  bool result_allocation = false;
  bool result_defines_valid = false;
  bool result_may_write = false;
  bool effects_and_scratch_proved = false;
  bool unknown_effects = false;
};

struct LayoutAnalysis {
  ProgramPtr program;
  std::vector<LayoutRegion> regions;
  // Site indices are in execution order within each region. Child regions
  // are recorded at their enclosing site's position, without expanding calls.
  std::vector<LayoutSite> sites;
  std::vector<LayoutTensor> tensors;

  [[nodiscard]] bool IsFixed(SiteId site) const;

  /// Check a copy placed just after a site in the defining region, before
  /// the specified reader. Physical conversion support is target-owned.
  /// A validated external initialization proof can replace the local storage
  /// analysis's logical coverage, but still needs the same current versions.
  [[nodiscard]] PlacementFailure CheckPlacement(TensorId tensor, SiteId after, UseId reader,
                                                bool separately_initialized = false) const;
};

[[nodiscard]] LayoutAnalysis AnalyzeLayout(ProgramPtr program);
[[nodiscard]] LayoutAnalysis AnalyzeLayoutFunction(const FunctionPtr& function);
/// The sole Tile read of a checked store to a parameter or its write chain.
[[nodiscard]] std::optional<UseId> FindFixedStoreInput(const LayoutAnalysis& analysis, SiteId site);
[[nodiscard]] bool HasCurrentFullPadding(const LayoutAnalysis& analysis, UseId reader);
[[nodiscard]] CallPtr CurrentIndependentFullLoad(const LayoutAnalysis& analysis, UseId reader);
/// A pure allocation used only as this site's resolved temporary.
[[nodiscard]] std::optional<TensorId> FindPrivateTemporary(const LayoutAnalysis& analysis, SiteId site);

}  // namespace pypto::ir::layout_analysis

#endif  // PYPTO_SRC_IR_TRANSFORMS_UTILS_LAYOUT_ANALYSIS_H_
