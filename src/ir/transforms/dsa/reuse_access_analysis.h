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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_ANALYSIS_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_ANALYSIS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_control_flow.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"
#include "src/ir/transforms/dsa/reuse_footprint.h"

namespace pypto::ir::dsa_adapter::reuse_access {

/// An unknown effect can both observe and retain data until completion.
struct DirectionalAccess {
  AccessEndpoint endpoint;
  std::optional<PipeType> pipe;
  std::optional<ByteSpan> bytes;
  bool pure_write = false;
  bool initial_only = false;
  std::optional<VectorOverwrite> overwrite = std::nullopt;
};

// General handoffs require complete functional effects. A whole access
// established only for a specific lowering can participate in exact
// forward transfers. Chain membership and admissible transfers are
// separate properties (a descriptor can add a node without a read).
struct WholeRootCapabilities {
  bool needs_augmented_order = false;
  bool general_handoff = true;
  bool exact_vector_dma = false;

  void IncludeLoweredAccess(AccessResource resource) {
    needs_augmented_order = true;
    general_handoff = false;
    exact_vector_dma |= resource == AccessResource::VectorCompute;
  }
};

struct AllocationAccessSummary {
  std::vector<AccessEndpoint> accesses;
  /// Accesses whose range, evidence, or backend support is not established.
  /// A single one disqualifies the whole allocation from promotion.
  size_t unsupported_accesses = 0;
  WholeRootCapabilities capabilities;
};

struct RecordedOperation {
  CallPtr call;
  VarPtr result;
  AccessEndpoint endpoint;
  std::optional<AccumulatorMode> accumulator_mode;
  OperandProof proof = OperandProof::None;
};

struct AccumulatorAccess {
  CallPtr call;
  VarPtr result;
  AccessEndpoint endpoint;
  ByteSpan bytes;
  AccumulatorMode mode = AccumulatorMode::None;
};

// The first payload site is kept even when it
// cannot initialize, and any intervening payload invalidates a terminal FIX.
struct AccumulatorAccesses {
  std::optional<Site> first_payload;
  std::optional<AccumulatorAccess> first_mad;
  std::optional<AccumulatorAccess> terminal_fix;
  // Consecutive payload reads in one execution domain, indexed by root.
  std::vector<std::pair<Site, ByteSpan>> drains;
  bool unsupported = false;
};

struct IndexReadSite {
  size_t interval;
  CallPtr call;
  VarPtr result;
  AccessEndpoint endpoint;
};

// One load definition and its first recorded MAT-to-L0 use. Follow
// physical roots so descriptor-only views need no special treatment.
struct StagedTransfer {
  const Var* source;
  Site load;
  std::optional<Site> read;
  std::vector<std::pair<int32_t, int32_t>> stages;
  std::optional<Site> last_read{};
  size_t first_consumer = 0;
  size_t last_consumer = 0;
};

// A single MAT definition and last statically described MTE1 read. A
// transfer with unknown bytes can still delimit the next refill on its side.
struct MatRefillTransfer {
  std::optional<Site> load;
  std::optional<std::array<ReuseByteRows, 2>> payload;
  std::optional<Site> read;
  std::optional<ReuseByteRows> read_bytes;
  std::optional<MemorySpace> side;
  // Adjacent read and fill runs share an epoch, even across nested scopes.
  size_t fill_epoch = 0;
  size_t read_epoch = 0;
  bool partial = false;
  bool incomplete = false;
};

struct ScalarJoin {
  ExprPtr condition;
  ExprPtr yes;
  ExprPtr no;
};

struct CountedLoop {
  const ForStmt* statement;
  std::optional<uint64_t> trip_count;
  size_t node;
  // Exclusive endpoint of the loop subtree in issue-node order.
  size_t end_node = 0;
  // An upper bound per worker. Some workers may have no iteration.
  bool at_most_once = false;
  // Lowered software-pipeline regions can look sequential in the IR.
  bool has_pipeline_membership = false;
  // Includes barriers in nested regions of this loop.
  bool has_all_pipe_fence = false;
  // GM writes in this loop, including nested expressions. A missing
  // storage identity is a conservative blocker for prefetch.
  std::vector<std::pair<const Var*, std::vector<BranchChoice>>> gm_writes{};
};

constexpr size_t kLoopPlacementRecorderLimit = 64;
constexpr size_t kLoopIterationLimit = 8;

// Bits select Boolean assignments. Each entry describes one visit of the
// same counted loop. Unknown guards contribute only to may, never to must.
using VisitMasks = std::array<uint16_t, kLoopIterationLimit>;
struct ExecutionMasks {
  VisitMasks must{};
  VisitMasks may{};
  size_t visits = 0;
  size_t preceding_fences = 0;
};

// Entry evidence uses the same Boolean assignment bits as ExecutionMasks.
// An unresolved bound can contribute only to may.
struct LoopEntryMasks {
  uint16_t must = 0;
  uint16_t may = 0;
  uint16_t may_repeat = 0;  // The innermost loop may execute at least twice.
};

// ranges[i][j] covers exactly the all-pipe fences in [i, j) in this loop
// stack. The function-wide cap of 32 applies only to guarded or nested ALL
// fences. Unconditional top-level ALL fences define completion regions separately.
struct FenceIntervals {
  std::vector<size_t> nodes;
  std::vector<std::vector<VisitMasks>> ranges;
  std::vector<std::vector<VisitMasks>> possible_ranges;
};

struct MatTransferRead {
  Site site;
  size_t consumer;
  std::optional<ByteSpan> bytes;
};

// Explanation-only transfer inventory. An incomplete list cannot establish
// correspondence between all live consumer allocations.
struct MatTransferDetails {
  std::optional<ByteSpan> load_bytes;
  std::vector<MatTransferRead> reads;
  bool incomplete = false;
};

// Optional evidence sink. Its record IDs index the caller's selected operands,
// never the execution-order graph. No sink survives in the query object.
struct AccessRecorder {
  explicit AccessRecorder(std::vector<ReuseOperandAccess>& accesses) : accesses(accesses) {}

  std::vector<ReuseOperandAccess>& accesses;
  std::vector<RecordedOperation> operations;
  // Owned by the inspection batch. The production access index does not use either inventory.
  std::map<size_t, MatTransferDetails> mat_transfers;
  std::vector<AccessEndpoint> mat_gm_writes;
  const ForStmt* loop = nullptr;
  std::optional<size_t> loop_id;
  std::unordered_set<size_t> selected;
  bool track_indices = false;
  bool overflow = false;

  bool Includes(size_t interval, const std::vector<size_t>& loop_stack) {
    if (!selected.empty()) return selected.count(interval) != 0;
    if (!loop_id || loop_stack.empty() || loop_stack.back() != *loop_id) return false;
    if (accesses.size() == kLoopPlacementRecorderLimit) {
      overflow = true;
      return false;
    }
    return true;
  }
};

// Read-only facts for one pre-allocation function. The function, allocation
// plan and backend must outlive all queries. The builder finalizes the order
// once, then discards its traversal stacks and all references to output sinks.
// Endpoints borrowed by a frontier remain stable for this object's lifetime.
class AccessAnalysis {
 public:
  AccessAnalysis(const FunctionPtr& function, const AllocationPlan& plan, const backend::Backend& backend,
                 AccessRecorder* recorder, ReuseRecognitionWork* work = nullptr,
                 CallerGmDisjointness* caller = nullptr);
  AccessAnalysis(const AccessAnalysis&) = delete;
  AccessAnalysis& operator=(const AccessAnalysis&) = delete;

  const std::vector<AllocationAccessSummary>& Summaries() const { return summaries_; }
  const auto& StagedTransfers() const { return staged_transfers_; }
  const auto& MatIssueEffects() const { return mat_issue_effects_; }
  const auto& MatRefillTransfers() const { return mat_refill_transfers_; }
  const OrderIndex& Order() const { return order_; }
  const std::map<size_t, AccessResource>& AdditionalNodes() const { return additional_nodes_; }
  const std::vector<DirectionalAccess>& DirectionalAccesses(size_t interval) const;
  const std::map<size_t, AccumulatorAccesses>& AccumulatorRoots() const { return accumulator_accesses_; }
  const std::map<size_t, CountedLoop>& Loops() const { return loops_; }
  const std::map<size_t, ExprPtr>& Guards() const { return guards_; }
  const std::vector<AccessEndpoint>& ScopedFences() const { return scoped_fences_; }
  ExprPtr DefinitionOf(const VarPtr& value) const { return footprints_.Views().DefinitionOf(value); }
  const std::vector<const Var*>& BooleanParameters() const { return boolean_parameters_; }
  const FootprintAnalysis& Footprints() const { return footprints_; }
  // Execution and completion are properties of the hosting operation. Keep
  // its context even when a partial operand has no whole-root frontier.
  const AccessEndpoint* OperationAt(const Site& site) const {
    const auto* op = OperationAtNode(site.statement);
    return op && op->global_order == site.expression ? op : nullptr;
  }
  const AccessEndpoint* OperationAtNode(size_t node) const {
    const auto it = operations_.find(node);
    return it == operations_.end() ? nullptr : &it->second;
  }
  bool IsWholeVectorRead(const AllocationPlan& plan, size_t prior, const AccessEndpoint& read,
                         bool workspace = false) const;
  auto DenseVectorReads(size_t expression) const { return dense_vector_reads_.equal_range(expression); }
  const auto& IntervalsByBase() const { return footprints_.IntervalsByBase(); }
  const ExecutionMasks* ExecutionAt(size_t node) const {
    const auto it = executions_.find(node);
    return it == executions_.end() ? nullptr : &it->second;
  }
  bool HasStructuralExecution(const AccessEndpoint& access) const;
  const LoopEntryMasks* LoopEntryAt(const std::vector<size_t>& loops) const {
    const auto it = loop_entries_.find(loops);
    return it == loop_entries_.end() ? nullptr : &it->second;
  }
  const FenceIntervals* FencesIn(const std::vector<size_t>& loops) const {
    const auto it = fence_intervals_.find(loops);
    return it == fence_intervals_.end() ? nullptr : &it->second;
  }
  bool HasRepeatingLoop() const { return has_repeating_loop_; }
  bool HasEarlyExit() const { return early_exit_count_ != 0; }
  bool HasUnmodelledSync() const { return !manual_sync_.empty(); }
  // Top-level ALL barriers separate forward issues even when the guarded
  // fence index exhausts its budget. A loop backedge stays in one region.
  size_t CompletionRegion(size_t node) const;
  bool HasUnconditionalFenceBetween(size_t earlier_node, size_t later_node) const;
  bool HasSyncBetween(size_t earlier, size_t later) const;
  bool HasAllPipeFenceBetween(size_t earlier, size_t later) const;
  bool HasMatGmWriteBetween(size_t earlier, size_t later) const;
  bool IsLoopInvariantValue(const Var* var, const CountedLoop& loop) const;
  bool ExceedsDirectionalControlDepth() const { return exceeds_directional_control_depth_; }
  bool IsParameterInterval(size_t interval) const { return parameter_intervals_.count(interval) != 0; }
  bool TileEscapes(size_t interval) const { return escaping_tiles_.count(interval) != 0; }
  bool IsParameter(const Var* var) const { return parameters_.count(var) != 0; }
  bool IsReadOnlyTensorParameter(const Var* var) const {
    const auto it = read_only_tensor_parameters_.find(var);
    return it != read_only_tensor_parameters_.end() && !mat_gm_written_roots_.count(it->second);
  }
  const ScalarJoin* ScalarJoinOf(const Var* var) const {
    const auto it = scalar_joins_.find(var);
    return it == scalar_joins_.end() ? nullptr : &it->second;
  }
  int64_t StructuralBlockCount() const { return structural_block_count_; }
  // Multiple parameters naming one GM base do not establish unique caller provenance.
  std::optional<size_t> UniqueTensorParameter(const Var* base) const {
    const auto it = tensor_parameters_.find(base);
    return it == tensor_parameters_.end() ? std::nullopt : it->second;
  }
  bool IsLoopInduction(const Var* var, const AccessEndpoint& endpoint) const;
  const std::vector<IndexReadSite>& IndexReadSites() const { return index_read_sites_; }
  bool IndexReadSitesOverflow() const { return index_read_sites_.size() > kIndexReadSiteLimit; }
  bool TracksVecAccesses() const { return use_directional_policy_; }
  // Structural rules use operand 0 of a store and result 0 of a fresh writer.
  std::optional<Site> AssignmentSite(const Var* result, AccessKind phase) const;
  std::optional<size_t> DefinitionOrder(const Var* var) const;
  std::optional<size_t> DefinitionNode(const Var* var) const;
  std::optional<size_t> IntervalOf(const VarPtr& value) const { return footprints_.FindInterval(value); }
  bool IssueWritesOverflow() const { return issue_writes_.size() > kIssueWriteLimit; }
  std::optional<bool> MayWriteBetween(size_t interval, std::optional<size_t> begin, size_t end,
                                      size_t& budget, std::optional<size_t>& blocking_node,
                                      std::optional<size_t>& blocking_interval) const;
  bool IsConditionalDefinition(const Var* var, const AccessEndpoint& issue) const;
  bool DefinitionCoversPath(const Var* var, const AccessEndpoint& issue) const;

  const char* DirectionalPolicyBlocker() const;

  bool OperandsPredateStore(const CallPtr& call, const AccessEndpoint& store, const AccessEndpoint& writer,
                            std::optional<size_t> excluded_interval = std::nullopt) const;
  bool HasWholeValidityAt(const VarPtr& value, const AccessEndpoint& site,
                          bool declares_descriptor = false) const;

  bool IsExactOperandRoleEndpoint(const AccessEndpoint& access, size_t interval) const;

  bool IsProvedWholeLoad(const AccessEndpoint& access, uint64_t bytes) const;

  const char* SharedGmBlocker(const AccessEndpoint& store, const AccessEndpoint& load) const;

 private:
  class Builder;
  std::map<size_t, AccessEndpoint> operations_;
  std::multimap<size_t, Site> dense_vector_reads_;
  std::map<size_t, StagedTransfer> staged_transfers_;
  std::map<size_t, MatRefillTransfer> mat_refill_transfers_;
  std::vector<size_t> mat_gm_write_orders_;
  std::unordered_set<const Var*> mat_gm_written_roots_;
  std::unordered_map<const Var*, const Var*> read_only_tensor_parameters_;
  std::unordered_map<const Var*, ScalarJoin> scalar_joins_;
  // Null destinations denote synchronization or unresolved GM effects.
  std::vector<std::pair<AccessEndpoint, const Var*>> mat_issue_effects_;
  bool track_matrix_operands_ = false;
  FootprintAnalysis footprints_;
  const backend::Backend& backend_;
  bool use_directional_policy_;
  bool use_accumulator_policy_;

  std::map<size_t, AccessResource> additional_nodes_;
  std::vector<AllocationAccessSummary> summaries_;
  std::map<size_t, std::vector<DirectionalAccess>> directional_accesses_;
  std::unordered_set<size_t> escaping_tiles_;
  struct DescriptorUpdate {
    AccessEndpoint endpoint;
    VarPtr handle;
    std::optional<StaticRectangle> valid;
  };
  std::map<size_t, std::vector<DescriptorUpdate>> descriptor_updates_;
  std::map<size_t, AccumulatorAccesses> accumulator_accesses_;
  std::map<size_t, CountedLoop> loops_;
  std::map<size_t, ExprPtr> guards_;
  void RefineDistributedVisits(const FunctionPtr& function, CallerGmDisjointness& caller);
  void BuildExecutionMasks(ReuseRecognitionWork* work);
  bool execution_budget_exhausted_ = false;
  std::unordered_map<size_t, ExecutionMasks> executions_;
  std::map<std::vector<size_t>, LoopEntryMasks> loop_entries_;
  // The deepest lexical arm identifies the guard, but different loops
  // inside it may require incompatible inputs to enter.
  std::map<std::pair<BranchChoice, std::vector<size_t>>, bool> structural_guards_;
  int64_t structural_block_count_ = 0;
  std::map<std::vector<size_t>, FenceIntervals> fence_intervals_;
  std::vector<AccessEndpoint> scoped_fences_;
  // Keep interval membership even when the detailed fence index overflows.
  std::vector<size_t> all_pipe_fence_orders_;
  // Statement nodes in traversal order. The issue index above uses expression order.
  std::vector<size_t> unconditional_fences_;
  std::vector<const Var*> boolean_parameters_;
  std::unordered_set<const Var*> scalar_parameters_;
  std::unordered_set<const Var*> parameters_;
  std::unordered_map<const Var*, std::optional<size_t>> tensor_parameters_;
  std::unordered_map<const Var*, std::pair<std::vector<BranchChoice>, std::vector<size_t>>>
      definition_scopes_;
  static constexpr size_t kIssueWriteLimit = 256;
  static constexpr size_t kIndexReadSiteLimit = 64;
  std::vector<IndexReadSite> index_read_sites_;
  std::vector<std::pair<size_t, size_t>> issue_writes_;
  std::unordered_set<size_t> parameter_intervals_;
  struct DefinitionSite {
    size_t node;
    size_t expression;
  };
  std::unordered_map<const Var*, DefinitionSite> definition_nodes_;
  size_t early_exit_count_ = 0;
  bool exceeds_directional_control_depth_ = false;
  // Moving one root can alter reuse with other roots in the same function.
  // In a repeating loop that includes carried hazards beyond this pair.
  bool has_repeating_loop_ = false;
  std::vector<size_t> manual_sync_;
  OrderIndex order_;
};
}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_ANALYSIS_H_
