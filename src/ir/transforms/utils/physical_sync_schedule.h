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

#ifndef SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_SCHEDULE_H_
#define SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_SCHEDULE_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "src/ir/transforms/utils/finite_vec_activation_guard.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_commands.h"

namespace pypto::ir::sync::physical {
// Expanded statement and expression occurrences, including repeated uses of shared DAGs.
std::optional<size_t> ExpandedSyncScheduleNodes(const std::vector<StmtPtr>& statements);

inline SyncSchedulePolicy LocalSyncSchedulePolicy() {
  // Boundary specialization only clones qualified innermost bodies. Charge
  // every additional payload site and the entire expanded replacement across
  // the leaf. Diagnostic callers retain the strict no-clone policy by default.
  return {"auto_boundary", 56, 4096, false, true};
}

inline constexpr auto kExperimentalLoopPhaseMode = "experimental_loop_phase";
inline constexpr auto kExperimentalWorkerVisitMode = "experimental_worker_visit";

class LoopPhaseBudget {
 public:
  explicit LoopPhaseBudget(const SyncSchedulePolicy& policy, std::array<size_t, 2> committed = {});
  // Record every constraint before deciding. Commit only the chosen candidate.
  bool Fits(size_t payloads, size_t controls, SyncScheduleCandidateReceipt& receipt) const;
  void Commit(size_t payloads, size_t controls, SyncScheduleCandidateReceipt& receipt);
  std::array<size_t, 2> Used() const;

 private:
  std::array<size_t, 2> leaf_, remaining_, loop_;
};

// Admit and record the additional expanded control of a verified encoding.
// Earlier selections in the same emitted owner retain their existing debit.
bool TryCommitSyncControlGrowth(const FunctionPtr& incumbent, const FunctionPtr& candidate,
                                const SyncSchedulePolicy& policy, PhysicalSyncRealization& work,
                                SyncScheduleCandidateReceipt& receipt);

// Read-only handoff from complete candidate selection to the single materializer.
struct RegularLoopSchedule {
  ForStmtPtr loop;
  int64_t count, start, step, period;
  std::vector<std::pair<int64_t, int64_t>> phases;
  std::vector<std::vector<size_t>> case_cuts;
  std::set<const Call*> anchors;
  size_t payloads = 0;
};
using RegularSchedules = std::map<const ForStmt*, RegularLoopSchedule>;

struct BoundarySchedule {
  std::map<const PhysicalCuts*, std::pair<ControlForest, ControlForest>> cuts;
  ControlForest entry, exit;
};
// A prepared phase contains descriptors, never generated scalar statements.
// Keeping its per-case leaves lets the region select one invocation schedule
// before cloning payloads, without rebuilding endpoint predicates or ID maps.
struct PreparedSchedulePhase {
  int64_t first, end, period;
  bool steady;
  std::vector<CutInventory> visits;
  ControlForest entry, exit;
  // Finite logical record/wait gaps are keyed by original statement, since
  // they can include an empty token forwarding script without a Call.
  std::vector<std::map<const Stmt*, ControlForest>> statement_visits;
};
// Produce one descriptor for every emitted visit, independent of the source
// of the allocated cuts. A short tail stays in its own phase.
PreparedSchedulePhase PrepareSchedulePhase(
    int64_t first, int64_t end, int64_t period,
    const std::function<void(PreparedSchedulePhase&, int64_t)>& prepare_visit);

struct AllocatedVisitScript {
  std::vector<CallPtr> commands;
  FiniteVecActivationVisits visits;
};
ControlForest PrepareAllocatedVisitScripts(const std::vector<AllocatedVisitScript>& scripts,
                                           const ExprPtr& block, std::pair<int64_t, int64_t> domain,
                                           const std::vector<ExprPtr>& predicates, const ForStmtPtr& frame,
                                           const Span& span, size_t& guard_budget,
                                           PhysicalSyncRealization& work,
                                           std::optional<int64_t> visit = std::nullopt,
                                           const FiniteVecVisitContext* visit_context = nullptr);
struct InvocationScheduleGroup {
  size_t representative;
  Intervals intervals;
};
struct PreparedLoopSchedule {
  RegularLoopSchedule loop;
  std::string receipt_label;  // Stable original-loop label, not a generated SSA name.
  // Every version already owns its projected cuts and proved boundary motion.
  // Descriptor sharing does not reduce the emitted multiplicity charged here.
  std::vector<std::vector<PreparedSchedulePhase>> versions;
  std::vector<InvocationScheduleGroup> groups;
  bool identity = false;
  unsigned mode = 0;
};
using PreparedLoops = std::map<const ForStmt*, PreparedLoopSchedule>;
using BoundarySchedules = std::map<const ForStmt*, BoundarySchedule>;

// The selected command forests retain the original loop/cut identity. Bind
// once at the allocator boundary and consume the same descriptors for every
// version; the emitter cannot allocate, select a policy, or substitute an owner.
struct SelectedSyncSchedule {
  FunctionPtr owner;
  ExprPtr block;
  std::pair<int64_t, int64_t> blocks;
  CutInventory cuts;
  PreparedLoops loops;
  BoundarySchedules boundaries;
};

// Synchronous compile transaction: borrowed inputs/maps outlive planning and emission.
FunctionPtr CompileAssignedSyncSchedule(const FunctionPtr& owner, const std::vector<AssignedSyncCase>& cases,
                                        std::pair<int64_t, int64_t> blocks, const SyncSchedulePolicy& policy,
                                        std::vector<uint8_t>* guarded_archive = nullptr);
FunctionPtr MaterializeSelectedSchedule(const SelectedSyncSchedule& selected, PhysicalSyncRealization& work,
                                        SyncTokenNames& names, const std::string& target,
                                        const SyncSchedulePolicy& policy);
FunctionPtr ApplyDeferredPayloadFlagFolds(const FunctionPtr& function, const std::string& target,
                                          const SyncSchedulePolicy& policy, PhysicalSyncRealization& work);
// Re-encode a finished physical body. Every mutually exclusive allocation
// contributing flags must agree on the directional merge before any ID changes.
FunctionPtr PreferFixedScheduleEncoding(const FunctionPtr& logical, const FunctionPtr& physical,
                                        const std::string& target, std::pair<int64_t, int64_t> blocks,
                                        const std::vector<PhysicalSyncRealization*>& cases,
                                        const SyncParameterBounds& parameters);
FunctionPtr FoldFixedScheduleBranches(const FunctionPtr& function, const std::string& target,
                                     std::optional<std::pair<int64_t, int64_t>> blocks,
                                     std::vector<SyncEventMerge>* choices = nullptr,
                                     const SyncParameterBounds& parameters = {});
// The incumbent already owns the dependence and event-consumption proof.
// Verify that the new body implements the same command lists at its cuts.
// Only allocation-certified merges may be passed here.
bool VerifyFixedScheduleEncoding(const FunctionPtr& incumbent, const FunctionPtr& candidate,
                                 const std::string& target, const SyncParameterBounds& parameters,
                                 const std::vector<SyncEventMerge>& merges = {},
                                 const SyncNativeReservations& reservations = {},
                                 std::optional<std::pair<int64_t, int64_t>> blocks = std::nullopt,
                                 bool allow_loop_phases = false);
ExprPtr InvocationGroupGuard(const ExprPtr& block, std::pair<int64_t, int64_t> domain,
                             const Intervals& intervals, const Span& span);
std::vector<InvocationScheduleGroup> GroupInvocationSchedules(
    const std::vector<PreparedSchedulePhase>& phases, const ExprPtr& block,
    const std::vector<std::pair<int64_t, int64_t>>& domains, PhysicalSyncRealization& work,
    const std::vector<const Call*>& anchor_order = {});
void PopulateCutDomains(const FunctionPtr& owner, CutInventory& cuts, PhysicalSyncRealization& work);
BoundarySchedules PlanCommandBoundaries(const FunctionPtr& owner, CutInventory& cuts, bool enabled,
                                        PhysicalSyncRealization& work,
                                        const std::shared_ptr<GuardDomainArena>& arena = nullptr);

}  // namespace pypto::ir::sync::physical

#endif  // SRC_IR_TRANSFORMS_UTILS_PHYSICAL_SYNC_SCHEDULE_H_
