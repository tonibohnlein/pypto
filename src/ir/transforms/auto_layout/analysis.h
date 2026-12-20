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

#ifndef PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_ANALYSIS_H_
#define PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_ANALYSIS_H_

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

namespace pypto::ir::auto_layout {

using SiteId = size_t;
using TensorId = size_t;
using RegionId = size_t;

enum class Boundary { None, Entry, Return, ControlFlow, Scope, Call, Submit, Tuple, Opaque };
enum class UseKind { Argument, Dependency, Value, Yield, Metadata };

struct StorageVersions {
  std::optional<SiteId> data;
  std::optional<SiteId> descriptor;
  std::optional<SiteId> opaque;
};

struct TileStorage {
  // Explicit MemRef base or compiler-owned fresh Tile identity. A missing
  // root leaves storage relationships unproved, including for parameters.
  VarPtr root;
  MemRefPtr memref;
  std::optional<TensorId> alias_of;
  bool fresh = false;
  bool window = false;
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
  bool initialized = false;
  bool workspace = false;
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
};

struct LayoutRegion {
  FunctionPtr function;
  std::optional<SiteId> enclosing_site;
  // The declared partition dimension, when this is a split execution scope.
  std::optional<int> split_axis;
  std::optional<uint64_t> executions;
};

struct LoadSiteCoverage {
  VarPtr source;
  std::vector<ExprPtr> valid;
};

struct LayoutSite {
  RegionId region;
  // Null at function and loop-body entry. Yield sites use the original body.
  StmtPtr statement;
  StmtPtr parent_statement;
  ExprPtr invocation;
  Boundary boundary;
  std::optional<SiteAccess> access;
  std::vector<TensorId> results;
  std::vector<LayoutUse> uses;
  bool opaque_execution = false;  ///< An unmodelled nested invocation.
  // A direct load covers these inferred extents if its GM source is initialized.
  std::optional<LoadSiteCoverage> load_coverage = std::nullopt;
  AccessFailure access_failure = AccessFailure::None;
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
  [[nodiscard]] PlacementFailure CheckPlacement(TensorId tensor, SiteId after, UseId reader) const;
};

[[nodiscard]] LayoutAnalysis AnalyzeLayout(ProgramPtr program);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_ANALYSIS_H_
