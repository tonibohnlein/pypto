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

#ifndef SRC_IR_TRANSFORMS_UTILS_REGION_SEQUENCE_H_
#define SRC_IR_TRANSFORMS_UTILS_REGION_SEQUENCE_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "src/ir/transforms/utils/composed_sync_region.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/numerical_sync_merge.h"
#include "src/ir/transforms/utils/region_crossing_query.h"

namespace pypto::ir::sync {
struct RegionSequenceFiniteCut {
  // Outer to inner. An ordinal path is meaningful only for these frames.
  std::vector<ForStmtPtr> frames;
  std::map<size_t, std::map<std::vector<int64_t>, size_t>> positions;
};

struct RegionSequenceCompactRegion {
  std::shared_ptr<const EventfulSyncChild> child;
  size_t segment;
  NumericalOrdinal offset;
  std::vector<std::pair<PipeType, PipeType>> entry_services;
};

// Compact siblings share the finite epilogue's partition and ordinal clock.
// Each sibling occupies a contiguous range without unfolding its visits.
struct RegionSequenceProof {
  std::vector<RegionSequenceCompactRegion> compact;
  std::shared_ptr<const ComposedSyncRegion> composed_prefix;
  std::shared_ptr<const NumericalNode> prefix;
  std::shared_ptr<const ExactFiniteVecSync> epilogue;
  std::vector<RegionByteAccess> cells;
  std::vector<std::shared_ptr<const ComposedSyncRegion>> composed_cases;
  std::vector<std::shared_ptr<const NumericalNode>> cases;

  // Names are relative to the original placed owner and lexical frame.
  std::map<const Stmt*, std::pair<size_t, size_t>> compact_sites;
  std::map<const Stmt*, RegionSequenceFiniteCut> finite_cuts;

  RegionReachability OrderedOriginal(size_t activation, const RegionPayloadEvent& from,
                                     const RegionPayloadEvent& to) const;
  RegionReachability Ordered(size_t activation, NumericalEvent from, NumericalEvent to) const;
  // The caller can split a window at the published partition cuts. For each
  // exact cell the first/last readers and writers use the same ordinal clock.
  const NumericalBoundary* Boundary(size_t activation, size_t cell) const;
};
std::shared_ptr<const RegionSequenceProof> AnalyzeRegionSequence(
    const FunctionPtr& owner, const std::string& target, const SyncParameterBounds& parameters,
    const std::optional<std::pair<int64_t, int64_t>>& blocks, const std::set<size_t>& isolated,
    const SyncRegionImport* shared_import = nullptr);
FunctionPtr RealizeRegionSequence(const RegionSequenceProof& proof);
}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_REGION_SEQUENCE_H_
