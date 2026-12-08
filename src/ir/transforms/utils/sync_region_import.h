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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_REGION_IMPORT_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_REGION_IMPORT_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::ir {
class BufferRuntimeValidAnalysis;
}

namespace pypto::ir::sync {

// An inner bound: every execution of this payload accesses [begin,end) in
// placed Vec memory. A conservative enclosure cannot serve as this witness.
struct SyncChainAccess {
  PipeType pipe;
  int64_t begin, end;
  bool write;
};

// Owner-scoped descriptor for one formal GM Tensor parameter. Caller-dependent
// separation (SyncGmSeparation, GmAliasPartition, isolated sets) is never baked
// into SyncRegionImport; providers apply it as a lightweight overlay.
struct GmFormalInfo {
  size_t param_index = 0;
  VarPtr param;
  const Expr* memref_base = nullptr;
  ExprPtr gm_root;
  bool unique_base = true;
};

// Owner-scoped source of physical access facts shared across exact_compact,
// exact_finite_vec, exact_structured_chain, and conservative_prefix.
// All heavyweight analyses are constructed lazily on first use and cached for
// the lifetime of the owner attempt. Provider-specific views (CoordinateGraph,
// StorageClasses, caller-dependent GM separation) remain layered on top.
class SyncRegionImport {
 public:
  SyncRegionImport(FunctionPtr owner, std::string target, SyncParameterBounds parameters = {},
                   std::optional<std::pair<int64_t, int64_t>> blocks = std::nullopt);
  ~SyncRegionImport();

  SyncRegionImport(const SyncRegionImport&) = delete;
  SyncRegionImport& operator=(const SyncRegionImport&) = delete;
  SyncRegionImport(SyncRegionImport&&) noexcept;
  SyncRegionImport& operator=(SyncRegionImport&&) noexcept;

  const FunctionPtr& Owner() const { return owner_; }
  const std::string& Target() const { return target_; }
  const backend::Backend* SelectedBackend() const { return selected_; }
  const SyncParameterBounds& Parameters() const { return parameters_; }
  const std::optional<std::pair<int64_t, int64_t>>& Blocks() const { return blocks_; }

  bool Matches(const FunctionPtr& owner, const std::string& target) const {
    return owner_ == owner && target_ == target;
  }
  bool MatchesBounds(const FunctionPtr& owner, const std::string& target,
                     const SyncParameterBounds& parameters,
                     const std::optional<std::pair<int64_t, int64_t>>& blocks) const {
    return Matches(owner, target) && parameters_ == parameters && blocks_ == blocks;
  }

  const SyncControlRangeProver& Prover() const;
  const BufferRuntimeValidAnalysis& RuntimeValid() const;
  void RequireRuntimeValid() const;
  const SyncFootprintResolver& Resolver(bool resolve_peer_slots = false) const;
  void RequireScalarLayout() const;
  void RequireBufferIRProperties() const;
  const std::vector<GmFormalInfo>& GmFormals() const;

  const std::optional<backend::BufferSyncOperation>& NonPayload(const CallPtr& call) const;
  bool IsNonPayload(const CallPtr& call) const;
  const backend::BufferSyncOperation& QualifyCall(const CallPtr& call,
                                                  bool verify_readonly_gm = false) const;
  const backend::BufferSyncOperation& QualifyPayload(const CallPtr& call,
                                                     bool verify_readonly_gm = false) const;

  // Validate preconditions required by structured Vec chain analysis (AIV with
  // serialized scalar pipe, no unexported caller bounds, valid scalar layout).
  void ValidateChainContract() const;

  // Inner-bound first-element witness for structured Vec chain analysis.
  // Non-payload calls return std::nullopt; unsupported payloads throw via CHECK.
  std::optional<SyncChainAccess> ChainWitness(const StmtPtr& stmt, const CallPtr& call) const;

 private:
  FunctionPtr owner_;
  std::string target_;
  const backend::Backend* selected_ = nullptr;
  SyncParameterBounds parameters_;
  std::optional<std::pair<int64_t, int64_t>> blocks_;

  mutable std::unique_ptr<SyncControlRangeProver> prover_;
  mutable std::unique_ptr<BufferRuntimeValidAnalysis> runtime_valid_;
  mutable std::array<std::unique_ptr<SyncFootprintResolver>, 2> resolvers_;
  mutable bool scalar_layout_checked_ = false;
  mutable bool buffer_ir_verified_ = false;
  mutable std::optional<std::vector<GmFormalInfo>> gm_formals_;

  mutable std::unordered_map<const Call*, std::optional<backend::BufferSyncOperation>> non_payload_cache_;
  mutable std::array<std::unordered_map<const Call*, backend::BufferSyncOperation>, 2> call_cache_;
  mutable std::array<std::unordered_set<const Call*>, 2> payload_placement_checked_;
};

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_REGION_IMPORT_H_
