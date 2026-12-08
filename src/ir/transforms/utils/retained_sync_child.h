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

#ifndef SRC_IR_TRANSFORMS_UTILS_RETAINED_SYNC_CHILD_H_
#define SRC_IR_TRANSFORMS_UTILS_RETAINED_SYNC_CHILD_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "src/ir/transforms/utils/conservative_sync_completion.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::ir::sync {
class NativeSyncChild;
class SyncTokenNames;
class GmAliasPartition;
struct NativeSyncChildExport;
NativeSyncChildExport ExportNativeSyncChild(const CompactSyncResult& mathematics, const ForStmtPtr& scope,
                                            const std::string& target);

// Qualify prospective edge endpoints for a bank with one fixed periodic owner
// in the independently assigned child recipe. Each edge remains borrowed.
std::vector<SyncRetainedRecurringBank> FindRetainedRecurringBanks(const ForStmtPtr& child,
                                                                  const StmtPtr& recipe,
                                                                  const AssignedSyncPlan& assignment,
                                                                  const SyncRegionResourceSummary& resources);

// Check original memory demands independently of the consuming bank proof.
bool ProveRetainedRecurringHandoff(const FunctionPtr& original, const FunctionPtr& logical,
                                   const ForStmtPtr& parent, const ForStmtPtr& child, SyncDirection removed,
                                   const std::vector<SyncRetainedRecurringBank>& banks,
                                   const AssignedSyncPlan& assignment, const std::string& target,
                                   const SyncParameterBounds& parameters,
                                   const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                   const GmAliasPartition& gm, std::string* refusal = nullptr);

// Provider-owned native-only child. The existing retained numerical summary
// proves no active nonnative internal demands; all original native operations
// are qualified and have no flag claims. Consequently the ORIGINAL payload
// subtree is the exact internal recipe, with empty notification entry/exit state.
// This establishes neither payload completion at exit nor exact GM selectors.
// The first export accepts only local data effects: a supplied disjoint-GM
// premise is not inherited by a conservative may-alias parent. Caller/launch
// range-specialized analyses also remain unavailable until the parent carries
// and validates those same supplied premises.
//
// One request scans the retained source/operation inventory and the selected
// summary DAG; R independent requests currently cost O(R*N) context lookup,
// plus visited summary/interface nodes. No trip-count unfolding is performed.
//
// Context cannot be transplanted: original owner, scope, target, placement,
// alias model and caller premises remain those of the immutable mathematics.
// Eventful children need matching confinement, palette and rearm exports, which
// this type deliberately cannot represent. No detached child is reanalyzed.
class NativeSyncChild {
 public:
  const FunctionPtr& Owner() const { return mathematics_.State().input.owner; }
  const ForStmtPtr& Scope() const { return scope_; }
  void ValidateFor(const FunctionPtr& owner, const std::string& target) const;

 private:
  friend NativeSyncChildExport ExportNativeSyncChild(const CompactSyncResult&, const ForStmtPtr&,
                                                     const std::string&);
  NativeSyncChild(CompactSyncResult mathematics, ForStmtPtr scope, std::string target)
      : mathematics_(std::move(mathematics)), scope_(std::move(scope)), target_(std::move(target)) {}
  CompactSyncResult mathematics_;
  ForStmtPtr scope_;
  std::string target_;
};

// Routing hint only. LowerSync independently validates the marked token region,
// lexical descriptor bindings, entry acknowledgments and directional resources.
inline constexpr const char* kClosedSyncChildAttr = "pypto.closed_sync_child";
inline constexpr const char* kClosedSyncChildExternalPolicyAttr = "pypto.closed_sync_child_external_policy";
inline constexpr const char* kClosedSyncChildFirstVisitAttr = "pypto.closed_sync_child_first_visit";
inline constexpr const char* kClosedSyncChildSubblockAttr = "pypto.closed_sync_child_subblock";

inline uint64_t SyncDirectionBit(PipeType producer, PipeType consumer) {
  const int p = static_cast<int>(producer);
  const int c = static_cast<int>(consumer);
  if (p < 0 || c < 0 || p >= 8 || c >= 8) return 0;
  return uint64_t{1} << (static_cast<size_t>(p) * 8 + static_cast<size_t>(c));
}

// Returns true when `loop` is a sequential ForStmt whose symbolic non-negative
// SPMD start and constant bounds (`0 < stop <= step` with `step > 1`) ensure
// at most one dynamic iteration (0 or 1 trip, zero backedges).
bool IsSpmdAtMostOneTripFor(const ForStmtPtr& loop, const std::unordered_map<const Var*, ExprPtr>& ssa_defs);

// Inspect actual selected instruction effects, including implicit effects.
// Returns true only when external effects exist and every such effect reads.
struct SyncChildEffectWork {
  size_t statements = 0, expressions = 0, native_qualifications = 0;
};
bool HasReadonlyExternalSyncEffects(const ForStmtPtr& scope, FunctionType core, const std::string& target,
                                    SyncChildEffectWork* work = nullptr);
bool HasReadonlyExternalSyncEffectsInSlice(const SeqStmtsPtr& seq, size_t begin, size_t end,
                                           FunctionType core, const std::string& target,
                                           SyncChildEffectWork* work = nullptr);
SyncParameterBounds ProjectSyncParameterBounds(const FunctionPtr& owner, const FunctionPtr& binding_owner,
                                               const SyncParameterBounds& owner_bounds);

struct SyncRegionIndexWork {
  size_t source_nodes;
  size_t parameter_nodes = 0;
};
struct SyncRegionBindWork {
  size_t scope_nodes = 0;
  size_t expression_nodes = 0;
  size_t binding_definitions = 0;
  size_t ancestor_links = 0;
  size_t logical_index_nodes = 0;
};
struct SyncChildAnalysisWork {
  size_t imports = 0;
  size_t compact_analyses = 0;
  size_t recipe_binding_builds = 0;

  void Add(const SyncChildAnalysisWork& other) {
    imports += other.imports;
    compact_analyses += other.compact_analyses;
    recipe_binding_builds += other.recipe_binding_builds;
  }
};
struct SyncRegionContext {
  FunctionPtr original_owner;
  ForStmtPtr original_scope;
  std::vector<StmtPtr> ancestors;
  FunctionPtr binding_owner;
  // Shared build cost is counted once for the request batch, not per child.
  std::shared_ptr<const SyncRegionIndexWork> index_work;
  size_t query_scope_nodes = 0, binding_definitions = 0;
};
// One original-owner index per provider batch or lowering request. Queries
// walk only the requested original scope, ancestors and necessary bindings.
// No trip counts are unfolded and no process-global context cache is used.
class SyncRegionBindings {
 public:
  SyncRegionBindings(FunctionPtr owner, std::string target, SyncParameterBounds parameters = {},
                     std::optional<std::pair<int64_t, int64_t>> blocks = std::nullopt);
  SyncRegionContext Bind(const ForStmtPtr& scope,
                         SyncExternalPolicy external_policy = SyncExternalPolicy::Geometry,
                         SyncRegionBindWork* work = nullptr) const;
  SyncRegionContext BindSlice(const SeqStmtsPtr& seq, size_t begin, size_t end,
                              const ForStmtPtr& wrapped_scope,
                              SyncExternalPolicy external_policy = SyncExternalPolicy::Geometry,
                              SyncRegionBindWork* work = nullptr) const;
  const SyncControlRangeProver& Prover() const;
  size_t SourceNodes() const;
  size_t ParameterNodes() const;

 private:
  class State;
  std::shared_ptr<State> state_;
};

SyncParameterBounds ProjectEnclosingLoopBounds(const SyncRegionContext& context,
                                               const SyncControlRangeProver& prover, const StmtPtr& cut,
                                               const SyncParameterBounds& child_bounds);

struct EventfulSyncChildAttempt;
struct AutomaticSyncChildren;
class EventfulSyncChild {
 public:
  const FunctionPtr& Owner() const { return context_.original_owner; }
  const ForStmtPtr& Scope() const { return context_.original_scope; }
  const SeqStmtsPtr& WindowSeq() const { return window_seq_; }
  size_t WindowBegin() const { return window_begin_; }
  size_t WindowEnd() const { return window_end_; }
  bool IsSubblock() const { return static_cast<bool>(window_seq_); }
  const StmtPtr& LogicalRecipe() const { return logical_recipe_; }
  // Allocate token names in the enclosing owner and keep the original loop frame.
  // The binder independently checks a first-visit claim against enclosing control.
  StmtPtr FreshLogicalRecipe(SyncTokenNames& names, bool first_visit) const;
  const CompactSyncResult& ExactAnalysis() const { return mathematics_; }
  // All directional event resources that the child's physical protocol may
  // claim, including native payload reservations and synthesized ACKs.
  const std::vector<SyncDirection>& ResourceDirections() const { return resource_dirs_; }
  bool RequiresDisjointGM() const { return requires_disjoint_gm_; }
  std::map<std::string, size_t> Describe() const;
  void ValidateFor(const FunctionPtr& owner, const std::string& target) const;

 private:
  friend struct RetainedSyncChildDiagnostics;
  friend struct RetainedSyncChildDetail;
  SyncRegionContext context_;
  CompactSyncResult mathematics_;
  StmtPtr logical_recipe_;
  std::string target_;
  std::vector<SyncDirection> resource_dirs_;
  bool requires_disjoint_gm_;
  SeqStmtsPtr window_seq_;
  size_t window_begin_ = 0;
  size_t window_end_ = 0;
  EventfulSyncChild(SyncRegionContext context, CompactSyncResult mathematics, StmtPtr logical_recipe,
                    std::string target, std::vector<SyncDirection> resource_dirs, bool requires_disjoint_gm,
                    SeqStmtsPtr window_seq = nullptr, size_t window_begin = 0, size_t window_end = 0)
      : context_(std::move(context)),
        mathematics_(std::move(mathematics)),
        logical_recipe_(std::move(logical_recipe)),
        target_(std::move(target)),
        resource_dirs_(std::move(resource_dirs)),
        requires_disjoint_gm_(requires_disjoint_gm),
        window_seq_(std::move(window_seq)),
        window_begin_(window_begin),
        window_end_(window_end) {}
  friend std::shared_ptr<const EventfulSyncChild> PrepareEventfulSyncChild(const FunctionPtr&,
                                                                           const ForStmtPtr&,
                                                                           const std::string&,
                                                                           const SyncRegionBindings&);
  friend EventfulSyncChildAttempt TryPrepareEventfulSyncChild(
      const FunctionPtr&, const ForStmtPtr&, const std::string&, const SyncRegionBindings&, bool,
      const SyncParameterBounds&, const std::optional<std::pair<int64_t, int64_t>>&);
  friend AutomaticSyncChildren PrepareAutomaticSyncChildren(const FunctionPtr&, const std::string&,
                                                            const SyncParameterBounds&,
                                                            const std::optional<std::pair<int64_t, int64_t>>&,
                                                            std::optional<bool>);
};
std::shared_ptr<const EventfulSyncChild> PrepareEventfulSyncChild(const FunctionPtr& owner,
                                                                  const ForStmtPtr& scope,
                                                                  const std::string& target,
                                                                  const SyncRegionBindings& bindings);

enum class EventfulSyncChildStage { Effects, Binding, Analysis, Qualification, ExecutableExport, Ready };
const char* EventfulSyncChildStageName(EventfulSyncChildStage stage);
// An export refusal retains its successful immutable mathematics. These are
// provider-owned attempt results, not a change to the exact analysis guarantee.
struct EventfulSyncChildAttempt {
  ForStmtPtr scope;
  EventfulSyncChildStage stage = EventfulSyncChildStage::Effects;
  std::string reason;
  SyncRegionBindWork binding_work;
  SyncChildEffectWork effect_work;
  SyncChildAnalysisWork analysis_work;
  // Descriptive inclusive phase times also account for refused attempts.
  std::map<EventfulSyncChildStage, double> seconds;
  size_t logical_record_sites = 0, logical_wait_sites = 0;
  std::shared_ptr<const CompactSyncResult> mathematics;
  std::shared_ptr<const EventfulSyncChild> child;
};
EventfulSyncChildAttempt TryPrepareEventfulSyncChild(
    const FunctionPtr& owner, const ForStmtPtr& scope, const std::string& target,
    const SyncRegionBindings& bindings, bool disjoint_gm, const SyncParameterBounds& parameters = {},
    const std::optional<std::pair<int64_t, int64_t>>& blocks = std::nullopt);

// Class B straight-line exact sub-block promoted via direct 1-to-1 inline
// logical token splicing (zero fanout, zero entry rearm, zero private palette).
struct InlineExactSubBlock {
  SeqStmtsPtr window_seq;
  size_t window_begin = 0;
  size_t window_end = 0;
  std::shared_ptr<const CompactSyncResult> mathematics;
  StmtPtr spliced_seq;
  size_t record_sites = 0;
  size_t wait_sites = 0;
  CompletionSummary completion;
};

struct AutomaticSyncChildren {
  std::vector<EventfulSyncChildAttempt> attempts;
  std::vector<InlineExactSubBlock> inline_subblocks;
  size_t discovery_nodes = 0;
  size_t index_nodes = 0;
  size_t parameter_nodes = 0;
  size_t prescreen_statements = 0;
  size_t eligibility_checks = 0;
  size_t slice_statement_visits = 0;
  size_t slice_splits = 0;
  size_t use_index_builds = 0;
  size_t use_index_statements = 0;
  size_t use_index_expressions = 0;
  size_t use_index_occurrences = 0;
  size_t use_index_boundaries = 0;
  size_t use_queries = 0;
  size_t use_search_steps = 0;
  size_t preparation_attempts = 0;
  size_t owner_binding_builds = 0;
  size_t owner_footprint_builds = 0;
  SyncChildAnalysisWork analysis_work;
};
// One discovery and at most one use index and shared binding index per owner.
// Count provider attempts and analyzer construction separately from discovery.
AutomaticSyncChildren PrepareAutomaticSyncChildren(
    const FunctionPtr& owner, const std::string& target, const SyncParameterBounds& parameters = {},
    const std::optional<std::pair<int64_t, int64_t>>& blocks = std::nullopt,
    std::optional<bool> validated_disjoint_gm = std::nullopt);

// Test the original owner's slice boundaries independently of payload admission.
std::vector<std::pair<size_t, size_t>> TestIndexedSyncChildSlices(
    const FunctionPtr& owner, const SeqStmtsPtr& sequence, size_t begin, size_t end,
    const std::vector<size_t>& pure_definitions);

enum class NativeSyncChildStatus {
  Ready,
  ForeignContext,
  MissingRetainedScope,
  UnavailableSummary,
  NonNativeDemands,
  UnqualifiedOperation,
  NativeResources,
  AccessPremises
};
const char* NativeSyncChildStatusName(NativeSyncChildStatus status);
struct NativeSyncChildExport {
  NativeSyncChildStatus status = NativeSyncChildStatus::MissingRetainedScope;
  std::string reason;
  std::shared_ptr<const NativeSyncChild> child;
  size_t source_nodes = 0, summary_nodes = 0, demands = 0, operations = 0;
};
}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_RETAINED_SYNC_CHILD_H_
