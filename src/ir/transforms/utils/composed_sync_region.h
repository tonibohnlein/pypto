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

#ifndef SRC_IR_TRANSFORMS_UTILS_COMPOSED_SYNC_REGION_H_
#define SRC_IR_TRANSFORMS_UTILS_COMPOSED_SYNC_REGION_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/numerical_sync_merge.h"
#include "src/ir/transforms/utils/region_crossing_query.h"
#include "src/ir/transforms/utils/retained_sync_child.h"
#include "src/ir/transforms/utils/sync_region_boundary.h"

namespace pypto::ir::sync {

// Common local-byte (and optional GM-domain) partition shared across all
// participating regions in a composition tree.
struct RegionBytePartition {
  const Function* owner = nullptr;
  std::vector<RegionByteAccess> cells;

  std::vector<size_t> OverlappingCells(const RegionByteAccess& incoming) const;
};

void CollectCompactRegionAccesses(const EventfulSyncChild& child, std::vector<RegionByteAccess>& out,
                                  bool include_ddr = true);
void CollectFiniteRegionAccesses(const ExactFiniteVecSync& finite_sync, std::vector<RegionByteAccess>& out,
                                 bool include_ddr = true);
void CollectConservativeRegionAccesses(const ConservativeSyncAnalysis& analysis, const StmtPtr& scope,
                                       std::vector<RegionByteAccess>& out, bool include_ddr = true);

std::shared_ptr<const RegionBytePartition> BuildRegionBytePartition(
    const Function* owner, const std::vector<RegionByteAccess>& accesses);

struct ConservativePortEntry {
  NumericalOrdinal ord = 0;
  bool unconditional = false;
};

// Non-killing conservative boundary ports for one partition cell.
// Writes recorded here (e.g., conservative enclosures or writes inside a
// potentially-0-trip runtime loop) generate RAW/WAR/WAW prerequisites against
// neighboring regions without populating NumericalBoundary::first_writer or
// last_writer, so they never kill earlier exit ports or suppress later entry
// ports across associative joins. Conditional sites never shadow later sites
// on the same pipe; each pipe retains all conditional alternatives up through
// the first unconditional entry (or from the last unconditional exit onward).
struct ConservativeCellPorts {
  std::map<PipeType, std::vector<ConservativePortEntry>> entry_writes;
  std::map<PipeType, std::vector<ConservativePortEntry>> exit_writes;
  std::map<PipeType, std::vector<ConservativePortEntry>> entry_readers;
  std::map<PipeType, std::vector<ConservativePortEntry>> exit_readers;
};

struct ComposedCrossing {
  NumericalEvent source;
  NumericalEvent target;
  bool conditional = false;
  bool source_unconditional = true;
  bool target_unconditional = true;
};

// Shared immutable region abstraction for mixed-provider binary composition
// (EventfulSyncChild, ExactFiniteVecSync, ConservativeSyncAnalysis).
struct ComposedSyncRegion {
  struct LeafState;

  FunctionPtr owner;
  std::shared_ptr<const RegionBytePartition> partition;
  std::shared_ptr<const NumericalNode> node;
  RegionBoundaryQuality quality = RegionBoundaryQuality::Unknown;
  bool omitted_ddr_reads = false;
  bool omitted_ddr_writes = false;
  std::shared_ptr<const ComposedSyncRegion> left;
  std::shared_ptr<const ComposedSyncRegion> right;
  NumericalOrdinal right_offset = 0;
  std::vector<ConservativeCellPorts> conservative_ports;
  // Surviving crossings across the entire composition tree in global ordinals,
  // including conditional crossings that cannot suppress later unconditional
  // crossings in ReduceCrossings.
  // Includes services already implemented inside conservative leaves, used
  // only for reachability. all_crossings contains the handoffs between leaves.
  std::vector<ComposedCrossing> conditional_crossings;
  std::vector<ComposedCrossing> all_crossings;

  // Leaf identity & provider-specific dispatch (immutable after construction).
  std::shared_ptr<const LeafState> leaf;
  std::map<size_t, std::shared_ptr<const LeafState>> leaves;

  RegionReachability Ordered(const RegionPayloadEvent& from, const RegionPayloadEvent& to) const;
  RegionReachability OrderedNumerical(NumericalEvent from, NumericalEvent to) const;
  bool OrderedLeaf(size_t leaf_id, NumericalOrdinal a, bool ac, NumericalOrdinal b, bool bc) const;
  const NumericalBoundary* Boundary(size_t cell) const;
  RegionByteBoundary QueryBytes(const RegionByteAccess& incoming,
                                const RegionEntryPrefix& prefix = {PipeType::ALL, 0}) const;
  size_t CrossingCount() const { return node ? node->crossings.size() : 0; }
  const std::vector<NumericalCrossing>& Crossings() const;
  const std::vector<ComposedCrossing>& AllCrossings() const { return all_crossings; }
  std::optional<NumericalOrdinal> ResolveOrdinal(const RegionPayloadEvent& event) const;
};

std::shared_ptr<const ComposedSyncRegion> MakeCompactSyncRegion(
    const FunctionPtr& owner, const std::shared_ptr<const EventfulSyncChild>& child,
    const std::shared_ptr<const RegionBytePartition>& partition, bool ddr_conflict_free = false);

std::shared_ptr<const ComposedSyncRegion> MakeFiniteSyncRegion(
    const FunctionPtr& owner, const std::shared_ptr<const ExactFiniteVecSync>& finite_sync,
    size_t activation, const std::shared_ptr<const RegionBytePartition>& partition,
    bool ddr_conflict_free = false);

std::shared_ptr<const ComposedSyncRegion> MakeConservativeSyncRegion(
    const FunctionPtr& owner, const ConservativeSyncAnalysis& analysis, const StmtPtr& scope,
    const std::shared_ptr<const RegionBytePartition>& partition, const std::string& target);

std::shared_ptr<const ComposedSyncRegion> ComposeSyncRegions(
    const std::shared_ptr<const ComposedSyncRegion>& left,
    const std::shared_ptr<const ComposedSyncRegion>& right, bool scalar_serial = true);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_COMPOSED_SYNC_REGION_H_
