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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_GM_INVOCATION_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_GM_INVOCATION_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "pypto/ir/program.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::backend {
class Backend;
}

namespace pypto::ir::sync {

struct SyncInvocationEvidence;

// The public HOST wrapper emits task orchestration, not local PTO work.
bool IsHostOrchestrator(const FunctionPtr& function);

struct InvocationGmEffects {
  std::set<size_t> formals;
  std::set<size_t> scalar_reads;
  // Scalar address proofs that still require a bounded original host extent.
  std::set<size_t> host_extent_requirements;
  std::set<size_t> writes;
};

// Alias classes established for a particular function's tensor formals at every launch.
// Unknown formals and partitions without caller proof use the GM wildcard.
class GmAliasPartition {
 public:
  ExprPtr Representative(size_t formal) const;
  // The original packed tensor formal is read-only for each qualified
  // invocation, including the manual-dispatch stability obligations.
  bool CertifiesCachedRead(const CallPtr& call) const;
  const std::set<size_t>& IsolatedFormals() const { return isolated_; }
  const std::set<size_t>& CachedReadFormals() const { return cached_read_formals_; }
  const std::string& CachedReadRefusal() const { return cached_read_refusal_; }
  // An ordinary invocation validates the explicit ABI promise against known
  // launches. Other clients may supply a partial partition without that promise.
  std::optional<bool> ValidatedDisjointGM() const { return validated_disjoint_gm_; }
  GmAliasPartition ProjectToLocalFormals(const FunctionPtr& local,
                                         const std::map<size_t, size_t>& local_to_group) const;

 private:
  friend class InvocationGmEvidence;

  static GmAliasPartition FromEvidence(const FunctionPtr& function, const std::set<size_t>& participating,
                                       std::set<size_t> isolated);
  std::map<size_t, ExprPtr> representatives_;
  std::set<size_t> isolated_;
  std::set<ExprPtr> cached_read_roots_;
  std::set<size_t> cached_read_formals_;
  std::string cached_read_refusal_;
  std::optional<bool> validated_disjoint_gm_;
};

struct AuthoredGmPartitions {
  GmAliasPartition conservative, exact;
};

struct AuthoredGroupLaunch {
  std::optional<std::pair<int64_t, int64_t>> blocks;
  std::optional<int64_t> count;
};

struct DmaOffsetProof {
  bool aligned = false;
  std::map<VarPtr, int64_t> caller_multiples;
};

// Allocation origins at dispatch, shared by ordinary Buffer leaves and peer protocol checks.
class InvocationGmEvidence {
 public:
  InvocationGmEvidence(const ProgramPtr& program, const SyncInvocationEvidence& invocation,
                       const backend::Backend* selected_target);
  ~InvocationGmEvidence();

  const backend::Backend* SelectedTarget() const;
  ProgramPtr PrepareManagedCachedTableDependencies();
  // Diagnostic replay on private evidence. Names identify submissions in the chip entry.
  static std::vector<std::map<std::string, std::string>> AuditCachedReads(
      const ProgramPtr& original, const std::set<std::string>& readers);
  const std::set<std::string>& CallersOf(const std::string& callee) const;
  // Alignment is in elements of the GM tensor, proved across every known caller.
  const DmaOffsetProof& ProveDmaOffsetAlignment(const ExprPtr& offset, int64_t divisor);
  GmAliasPartition OrdinaryGmPartition(const FunctionPtr& leaf, bool disjoint_gm = false);
  void Check(const FunctionPtr& group, const std::set<size_t>& ordinary_formals, size_t workspace_formal);
  // After Check has qualified every caller and every ordinary formal in this endpoint.
  GmAliasPartition FifoGmPartition(const FunctionPtr& group, const std::set<size_t>& ordinary) const;
  AuthoredGroupLaunch AuthoredLaunch(const FunctionPtr& group) const;
  std::optional<SyncDispatchCoordinates> TryLaunchCoordinates(const FunctionPtr& group,
                                                              size_t workspace_formal);
  void CheckHostRankOneExtent(const FunctionPtr& group, size_t formal) const;
  void CheckScalarReads(const FunctionPtr& group, const InvocationGmEffects& effects, bool disjoint_gm) const;
  // The authored publication seam does not imply that arbitrary external
  // GM tensors are disjoint. Check the raw readers against concurrent writes
  // in each phase and prove the hidden FFTS scratch is isolated.
  // Return a GM partition valid at every launch, keyed by Group formal.
  AuthoredGmPartitions CheckAuthoredGM(const FunctionPtr& group, size_t workspace_formal,
                                   const std::vector<InvocationGmEffects>& phases, bool disjoint_gm);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_GM_INVOCATION_H_
