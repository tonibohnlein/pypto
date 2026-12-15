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

#ifndef PYPTO_IR_TRANSFORMS_DSA_REUSE_PENALTY_RECOGNIZER_H_
#define PYPTO_IR_TRANSFORMS_DSA_REUSE_PENALTY_RECOGNIZER_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/program.h"
#include "pypto/ir/span.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/utils/physical_access.h"

namespace pypto {
namespace backend {
class Backend;
}
namespace ir {
namespace dsa_adapter {

enum class ReusePenaltyOrigin : uint8_t {
  Legacy,
  ExplicitNdStore,
  OperandRoles,
  DirectionalWhole,
  DirectionalWindows,
  PipelineSplitStore,
  DynamicStore,
  AccumulatorFix,
  FlattenedStoreBackedge,
  RightRefill,
  GuardedAccStore,
  PipelinedAccHandoff,
};

[[nodiscard]] const char* ReusePenaltyOriginName(ReusePenaltyOrigin origin);

/// Operand coordinates use the pre-allocation recognition order. The
/// terminal site is the row_sum scratch argument, and the initial site is
/// the next visit's tile.load result.
struct PipelineTurnoverSite {
  size_t statement;
  size_t expression;
  size_t operand;
};

/// Conditional evidence can price a legal demotion of a pipeline-stage
/// separation, but never contributes a penalty to the strict problem.
struct PipelineTurnoverWitness {
  size_t terminal_interval;
  size_t initial_interval;
  size_t crossed_loop;
  int32_t group;
  int32_t terminal_stage;
  int32_t initial_stage;
  bool guard_value;
  PipelineTurnoverSite terminal;
  PipelineTurnoverSite initial;
};

/// Optional counts of work performed by one production recognition.
struct ReuseRecognitionWork {
  /// Local operand occurrences discovered in calls and opaque submits, before evidence filtering.
  size_t access_occurrences = 0;
  /// Actual pair comparisons in initial, terminal and guarded frontier construction/refinement.
  size_t frontier_dominance_comparisons = 0;
  /// Deduplicated indexed pairs considered, plus pairs offered by the supplemental rules.
  size_t candidate_pairs = 0;
  /// Endpoint pairs tested by promotion rules and store/next-generation writer checks.
  size_t endpoint_tests = 0;
  /// Whole-root control index construction, before candidate enumeration.
  size_t guard_nodes = 0;
  size_t execution_scenarios = 0;
  size_t fence_probes = 0;
  /// Cached terminal qualification states and their root-local access probes.
  size_t directional_terminal_states = 0;
  size_t directional_byte_probes = 0;
  /// Masked visit-pair tests, fence queries and partner-specific access probes.
  size_t directional_visit_pairs = 0;
  size_t directional_fence_queries = 0;
  size_t directional_intervening_probes = 0;
  /// Roots excluded by directional cache or pair work reservations.
  size_t directional_budget_fallbacks = 0;
  /// Projections or proofs switched to a conservative path or abandoned at a supported bound.
  size_t bounded_analysis_fallbacks = 0;
};

/**
 * @brief A legal but potentially costly physical-overlap relation.
 *
 * The interval indices refer to AllocationPlan::intervals. Cost is an abstract,
 * non-negative optimization priority; it is not a cycle estimate.
 */
struct RecognizedReusePenalty {
  size_t first_interval;
  size_t second_interval;
  uint64_t cost;
  /// Alternatives in first/second interval order. Empty denotes whole roots.
  std::vector<dsa::PairedReuseWindow> windows{};
  ReusePenaltyOrigin origin = ReusePenaltyOrigin::Legacy;
};

/// Recognition and conditional placement evidence travel together to the adapter.
// Interval coordinates only. The adapter maps these to solver buffer IDs
// after pool and pipeline separations have been constructed.
struct MatTransferPreference {
  uint64_t boundary;
  std::vector<size_t> roots;
  std::vector<std::pair<size_t, size_t>> opposite_sides;
  std::vector<std::pair<size_t, size_t>> avoid_overlap;
  std::vector<std::pair<size_t, size_t>> slots;
};

struct ReuseRecognition {
  std::vector<RecognizedReusePenalty> penalties;
  std::vector<PipelineTurnoverWitness> pipeline_turnovers;
  std::optional<MatTransferPreference> mat_preference;
};

/**
 * @brief How the recognizer enumerates candidate allocation pairs.
 *
 * Both strategies return the same relations. `ReferenceAllPairs` is the
 * readable specification — every allocation pair, filtered by the promotion
 * policy — and exists so tests can pin the indexed sweep the compiler runs.
 */
enum class ReuseEnumeration : uint8_t {
  IndexedSweep,
  ReferenceAllPairs,
};

/**
 * @brief Recognize the compiler's built-in DSA reuse-penalty policy.
 *
 * The recognizer emits one unit-weight relation per buffer pair for which
 * physical reuse can introduce a cross-resource WAR or WAW handoff. It keeps
 * the maximal accesses of the earlier allocation and the complete minimal
 * initial-write frontier of the later one, then promotes a pair when some
 * maximal access and some first write use two different abstract resources.
 * The original rule accepts pairs when both allocations have a complete, classified,
 * full-allocation access set and a verified initial write. Same-resource,
 * partial-view, structurally ambiguous, and uncertain handoffs remain
 * unpenalized, as do correctness and pipeline-intent separations.
 *
 * Ordering comes from a chain-cover reachability index over the statement
 * dependency graph: each abstract resource is one completion-ordered issue
 * chain, so one query costs O(1) and the whole index costs O(V + E) for a
 * fixed number of resources. The recognizer does not invoke or simulate ptoas.
 *
 * The route taxonomy is target independent. The active backend supplies the
 * issue pipe. A proved Tile-path explicit ND store can price a same-context
 * forward handoff to an exact ordinary Vec load when their GM storage is not
 * known to be shared. A2/A3 also admits exact forward Vec/DMA handoffs
 * exposed by the operand roles of unary column broadcast and fixed-mask row
 * gather. In functions without potentially repeating loops or unmodeled sync,
 * a terminal MTE3 store of a whole Vec allocation or an exact contiguous slice
 * can price reuse with a whole literal fill or an independent dense FP32 scalar
 * multiply. The counted sequential-loop rule also admits a terminal Vec store
 * and an independent whole literal fill on proved consecutive visits. An exact
 * slice preference applies only where the translated bytes overlap. A2/A3
 * Tile FIX-to-MAD handoffs use exact boxed byte windows when the first MAD
 * initializes the entire incoming allocation and can issue independently.
 * These rules retain previously recognized relations.
 */
[[nodiscard]] std::vector<RecognizedReusePenalty> RecognizeReusePenalties(
    const FunctionPtr& func, const AllocationPlan& allocation_plan, const backend::Backend& backend,
    ReuseEnumeration enumeration = ReuseEnumeration::IndexedSweep, const ProgramPtr& program = nullptr);

using ReuseByteRows = physical::ByteRows;

/// Diagnostic bounds hold when the operand executes. Missing bounds are unknown.
/// For a store they describe reads, and for a fill or a supported accumulator MAD they describe writes.
struct ReusePhysicalFootprint {
  std::optional<ReuseByteRows> logical_valid_rows;
  std::optional<ReuseByteRows> must;
  std::optional<ReuseByteRows> may;
  std::string reason;
};

/// Diagnostic records are scoped to one pre-allocation function and one pair.
/// Byte offsets are relative to the allocation base. An upper bound is not a
/// proof that every byte in that range is accessed.
struct ReuseOperandAccess {
  ReuseOperandAccess(size_t interval, size_t statement, Span span)
      : interval(interval), statement(statement), span(std::move(span)) {}

  size_t interval;
  size_t statement;
  Span span;
  std::string op;
  std::string position;
  size_t index = 0;
  size_t expression = 0;
  // Operand phase remains distinct from an unknown or metadata diagnostic effect.
  std::string phase;
  std::string view;
  std::string base;
  std::string effect;
  std::string operand_role = "not_evaluated";
  std::string legacy_reason;
  std::string issue_pipe;
  std::string resource;
  std::string footprint;
  std::optional<uint64_t> byte_offset;
  std::optional<uint64_t> byte_size;
  std::optional<uint64_t> memref_byte_offset;
  uint64_t memref_byte_size = 0;
  std::string first_write_coverage;
  // Logical MAD mode only; it does not prove physical accumulator coverage.
  std::optional<std::string> accumulator_mode;
  // Modes over the first and remaining loop iterations, or unknown when the
  // operation can be skipped or its generation cannot be resolved.
  std::optional<std::string> accumulator_first_generation;
  std::optional<std::string> accumulator_later_generations;
  // Remote source ownership is independent of destination visibility.
  std::optional<std::string> local_source_completion;
  std::string dtype;
  std::vector<std::optional<int64_t>> shape;
  std::vector<std::optional<int64_t>> valid_shape;
  std::vector<std::pair<size_t, bool>> branches;
  std::vector<size_t> loops;
  std::string store_proof = "not_evaluated";
  std::optional<int64_t> row_pitch_bytes;
  std::vector<std::optional<int64_t>> partition_shape;
  std::optional<ReusePhysicalFootprint> physical_footprint;
};

struct ReuseHandoffWitness {
  size_t old_access;
  size_t new_access;
  std::optional<size_t> crossed_loop;
  std::string reason;
  std::string local_intersection;
  std::string indexed_order;
  std::string value_dependency;
  std::string completion;
  std::string gm_base;
  std::string explicit_store_rule;
  std::string execution_path = "not_evaluated";
  std::string first_definition = "not_evaluated";
  std::string last_access = "not_evaluated";
  std::string directional_policy = "not_evaluated";
  std::optional<uint64_t> old_byte_offset;
  std::optional<uint64_t> old_byte_size;
  std::optional<uint64_t> new_byte_offset;
  std::optional<uint64_t> new_byte_size;
  // GM aliasing is separate from SSA dependence and asynchronous completion.
  std::string gm_alias = "not_evaluated";
  // (FIX destination, GM load source) formal indices proved separate at every observed call.
  std::vector<std::pair<size_t, size_t>> gm_disjoint_parameters;
  std::vector<dsa::PairedReuseWindow> shadow_windows;
  std::optional<size_t> issue_blocking_node;
  std::optional<size_t> issue_blocking_interval;
};

struct ReuseDirectionExplanation {
  size_t old_interval;
  size_t new_interval;
  bool loop_carried;
  std::string reason;
  std::vector<ReuseHandoffWitness> witnesses;
  bool witnesses_truncated = false;
};

// A scalar read of the incoming tile is used in another tile read's index.
// This establishes SSA provenance only, not freshness of aliased payload bytes.
struct ReuseIndexDependency {
  size_t writer_access;
  size_t source_read_access;
  size_t consumer_interval;
  size_t consumer_statement;
  size_t consumer_expression;
  std::optional<size_t> cast_container_statement;
  std::optional<size_t> cast_container_expression;
  std::string scope;
  std::string payload_freshness = "not_proved";
};

// Operand indices refer to the requested pair's access inventory. Windows
// use old/new order even when interval numbering is reversed.
struct ReuseActivation {
  size_t old_access;
  size_t new_access;
  std::string iteration;
  std::optional<size_t> crossed_loop;
  std::optional<dsa::PairedReuseWindow> window;
  // Same-site windows with the same ID occur together on a feasible execution.
  size_t window_group = 0;
};

struct ReusePairDetails {
  std::vector<ReuseActivation> activations;
  std::string target;
  bool buffer_ir_selected;
  bool visited_by_enumerator = false;
  std::string enumeration_reason;
  std::string pair_gate;
  std::string edge_origin = "none";
  /// Function-wide counts from the bounded store analysis, collected only on explanation requests.
  std::map<std::string, size_t> dynamic_store_decisions;
  std::vector<AllocationSeparationReason> separations;
  std::vector<ReuseOperandAccess> accesses;
  std::vector<ReuseDirectionExplanation> legacy_directions;
  std::vector<ReuseDirectionExplanation> explicit_store_directions;
  std::optional<ReuseDirectionExplanation> operand_role_direction;
  std::vector<ReuseDirectionExplanation> directional_proofs;
  /// Direct store-to-load SSA dependencies can be established on a partial
  /// window even when it has no whole-allocation frontier witness.
  std::vector<ReuseHandoffWitness> gm_dependencies;
  // Forward FIX-to-MAD evidence at hypothetical equal bases. Diagnostic only.
  std::vector<ReuseHandoffWitness> accumulator_handoffs;
  std::string index_dependency_status = "not_evaluated";
  std::vector<ReuseIndexDependency> index_dependencies;
};

struct ReusePairExplanation : ReusePairDetails {
  std::vector<RecognizedReusePenalty> production_edges;
};

struct ReuseExplanationBatch {
  std::vector<RecognizedReusePenalty> production_edges;
  std::vector<ReusePairDetails> details;
};

/// Analyze once. Preserve request order and pair-local operand numbering.
[[nodiscard]] ReuseExplanationBatch ExplainReusePenaltiesBatch(
    const FunctionPtr& func, const AllocationPlan& allocation_plan, const backend::Backend& backend,
    const std::vector<std::pair<size_t, size_t>>& pairs,
    ReuseEnumeration enumeration = ReuseEnumeration::IndexedSweep, const ProgramPtr& program = nullptr);

[[nodiscard]] ReusePairExplanation ExplainReusePenalties(
    const FunctionPtr& func, const AllocationPlan& allocation_plan, const backend::Backend& backend,
    size_t first_interval, size_t second_interval,
    ReuseEnumeration enumeration = ReuseEnumeration::IndexedSweep, const ProgramPtr& program = nullptr);

/// Testing-only limits on a query against a supplied pre-allocation placement.
inline constexpr size_t kLoopPlacementRootLimit = 32;

/// Disjoint, sorted absolute byte spans in the Vec arena. Missing means unknown.
using LoopByteSpans = std::optional<std::vector<std::pair<uint64_t, uint64_t>>>;

struct LoopPlacementAccess {
  ReuseOperandAccess operand;
  uint64_t root_base;
  LoopByteSpans translated_must;
  LoopByteSpans translated_may;
};

struct LoopPlacementWitness {
  size_t store_access;
  size_t write_access;
  std::string phase;
  std::string execution_condition;
  std::string overlap;
  LoopByteSpans raw_must;
  LoopByteSpans raw_may;
  LoopByteSpans first_must;
  LoopByteSpans first_may;
  std::string first_overwrite;
  std::string completion;
  std::string reason;
};

struct LoopPlacementLoop {
  size_t id;
  std::string span;
  std::string induction;
  std::string start;
  std::string stop;
  std::string step;
  std::optional<uint64_t> trip_count;
  std::string forward_condition;
  std::string carried_condition;
  std::string carried_status;
};

struct LoopPlacementExplanation {
  std::string validation = "not_evaluated";
  std::vector<std::string> validation_errors;
  std::optional<uint64_t> peak_vec_bytes;
  bool complete = false;
  std::string reason;
  std::optional<LoopPlacementLoop> loop;
  std::vector<LoopPlacementAccess> accesses;
  std::vector<LoopPlacementWitness> witnesses;
  /// Forward fill-to-store SSA evidence, indexed into accesses.
  std::vector<std::pair<size_t, size_t>> local_data_flow;
};

[[nodiscard]] LoopPlacementExplanation ExplainLoopPlacement(const FunctionPtr& func,
                                                            const std::map<size_t, uint64_t>& offsets,
                                                            const backend::Backend& backend);

}  // namespace dsa_adapter
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_DSA_REUSE_PENALTY_RECOGNIZER_H_
