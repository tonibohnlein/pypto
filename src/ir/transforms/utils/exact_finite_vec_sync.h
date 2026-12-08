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

#ifndef SRC_IR_TRANSFORMS_UTILS_EXACT_FINITE_VEC_SYNC_H_
#define SRC_IR_TRANSFORMS_UTILS_EXACT_FINITE_VEC_SYNC_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"

namespace pypto::ir::sync {

class SyncRegionImport;

inline constexpr char kFiniteVecScalarScans[] = "pypto.finite_vec_scalar_scans";
inline constexpr char kFiniteVecNestedRows[] = "pypto.finite_vec_nested_rows";
inline constexpr char kFiniteVecRepeatedMasks[] = "pypto.finite_vec_repeated_masks";

struct ExactFiniteVecByteEffect {
  MemorySpace space;
  bool write;
  std::optional<backend::BufferSyncByteWindow> definite, possible;
};

struct ExactFiniteVecOccurrence {
  StmtPtr cut;
  ForStmtPtr loop;
  int64_t visit;
  PipeType pipe;
  std::vector<std::pair<ForStmtPtr, int64_t>> frames;
  std::vector<ExactFiniteVecByteEffect> local_effects{};
  bool reads_gm = false, writes_gm = false;
};

struct ExactFiniteVecCase {
  size_t predicate_mask = 0;
  std::optional<int64_t> block;
  std::vector<ExactFiniteVecOccurrence> occurrences;
  FiniteSyncResult order;
  size_t possible_conflicts = 0;
};

// The upper closure agrees with the mandatory/native closure in every case.
// Storage selectors are deliberately unavailable for enclosed windows.
struct ExactFiniteVecSync {
  FunctionPtr owner;
  // Every execution is a prefix of this maximal trace, indexed by the
  // number of active visits. Skipped visits issue no payload.
  bool active_visit_prefix = false;
  // Every execution is a prefix of complete nested work visits. Unlike the
  // older opaque straight-line arm, no original induction digits can skip.
  bool nested_active_rows = false;
  bool masked_repeated_region = false;
  bool scalar_scans = false;
  ExprPtr block;
  // Launch interval required by loop or footprint proofs. Only `block` selects per-worker activations.
  std::optional<std::pair<int64_t, int64_t>> block_bounds;
  std::vector<ExprPtr> predicates;
  std::vector<ExactFiniteVecCase> cases;
  bool has_crossing_effects = false;
  // True when any admitted payload operand relied on an enclosure upper bound
  // without a definite first-element witness (distinct from allocator finite_minimum).
  bool has_imprecise_operands = false;
  // Every launched worker contributes its actual original visit sequence.
  bool worker_relative_counts = false;
  // Payload cuts and their lexical loop frames, including cuts with no
  // occurrences in any certified activation. The owner retains the cuts.
  std::map<const Stmt*, std::vector<ForStmtPtr>> original_frames;
};

ExactFiniteVecSync AnalyzeExactFiniteVecSync(const FunctionPtr& owner, const std::string& target,
                                             std::optional<std::pair<int64_t, int64_t>> blocks,
                                             const SyncParameterBounds& parameters = {},
                                             const std::set<size_t>& isolated = {},
                                             bool retain_crossing_effects = false,
                                             bool allow_worker_relative_counts = false,
                                             const SyncRegionImport* shared_import = nullptr);
FunctionPtr RealizeExactFiniteVecSync(const ExactFiniteVecSync& analysis);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_EXACT_FINITE_VEC_SYNC_H_
