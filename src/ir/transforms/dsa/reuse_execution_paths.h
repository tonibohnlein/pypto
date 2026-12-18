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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_EXECUTION_PATHS_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_EXECUTION_PATHS_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"

namespace pypto::ir::dsa_adapter::reuse_access {

using LoopBindings = std::vector<std::pair<const Var*, int64_t>>;

// Concrete choices for a bounded set of Boolean parameters and induction values.
struct ExecutionChoice {
  std::vector<std::pair<const Var*, bool>> booleans;
  const Var* induction = nullptr;
  std::optional<int64_t> index;
  // MAD generation analysis can evaluate two induction variables and
  // opt into checked addition for an initialization predicate.
  const Var* second_induction = nullptr;
  std::optional<int64_t> second_index;
  bool allow_checked_addition = false;
  bool allow_checked_multiplication = false;
  // Exact loop bounds can use checked arithmetic and casts without sampling data.
  bool evaluate_loop_bounds = false;
  // Structural guards can refer to any ancestor of their owning loop.
  const LoopBindings* enclosing_indices = nullptr;
};

constexpr size_t kGuardExpressionLimit = 24;
constexpr size_t kBooleanParameterLimit = 4;

struct HandoffScenario {
  ExecutionChoice before;
  ExecutionChoice after;
};

// Whole-root rules retain possible handoffs when bounded evaluation cannot
// resolve the guards. A definite exclusion must cover every execution.
enum class HandoffStatus { Possible, Impossible, Completed, Unknown };
struct HandoffClassification {
  HandoffStatus status;
  const char* blocker = nullptr;
};
HandoffClassification ClassifyHandoff(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                      const AccessEndpoint& initial, IterationRelation relation);

// Conditional evidence establishes issue ordering if the required loop
// visits occur. A caller that needs concrete execution must require Witnessed.
// Blocked excludes a positive issue witness but does not prove completion.
enum class VisitStatus { Witnessed, ConditionalOnEntry, Unknown, Impossible, Completed, Blocked };
constexpr bool HasVisitEvidence(VisitStatus result) {
  return result == VisitStatus::Witnessed || result == VisitStatus::ConditionalOnEntry;
}

VisitStatus FindVisit(const AccessAnalysis& analysis, const Site& terminal, const Site& initial,
                      IterationRelation relation, std::optional<size_t> carrying_loop = std::nullopt);

// Unknown execution can retain a possible use; it cannot establish a recurring guard.
bool MayExecuteOnSameVisit(const AccessAnalysis& analysis, const AccessEndpoint& first,
                           const AccessEndpoint& second);

enum class RecurringGuard { InvariantPredicate, ExactMasks, Unproved };
enum class RecurringGuardMode { InvariantOnly, AllowExactMasks };
RecurringGuard ClassifyRecurringGuard(const AccessAnalysis& analysis, const CountedLoop& loop,
                                      const AccessEndpoint& terminal, const AccessEndpoint& initial,
                                      RecurringGuardMode mode);

struct FixedVecInputs {
  static constexpr int64_t kWorker = 0;
  static constexpr int64_t kDefaultInteger = 0;
  static constexpr int64_t kUnitStride = 1;
  const Var* unit_stride = nullptr;

  int64_t ParameterValue(const Var* var) const { return var == unit_stride ? kUnitStride : kDefaultInteger; }
};

// Address evaluation uses only concrete local definitions and the fixed
// inputs. Before choosing inputs, bounds cannot depend on scalar parameters.
struct FixedVecValues {
  static constexpr int64_t kIndexOperandLimit = int64_t{1} << 27;
  const AccessAnalysis& analysis;
  std::map<const Var*, int64_t> locals{};
  const FixedVecInputs* inputs = nullptr;

  std::optional<int64_t> Evaluate(const ExprPtr& expression) const;
};

// Qualify the common outer arm for a straight-line store body using the
// same inputs that supplied the caller's concrete adjacent pair and windows.
VisitStatus FindFixedStoreVisit(const AccessAnalysis& analysis, const Site& anchor, size_t carrying_loop,
                                const FixedVecInputs& inputs);

// The initial endpoint must execute on the first inner visit of the next
// iteration of the named carrying loop.
VisitStatus FindSampledNextVisit(const AccessAnalysis& analysis, const AccessEndpoint& terminal,
                                 const AccessEndpoint& initial, size_t carrying_loop, size_t& budget);

// The caller shares the concrete sample result and fuel across pairs in a scope.
VisitStatus FindSampledForwardVisit(const AccessAnalysis& analysis, const Site& terminal, const Site& initial,
                                    std::optional<VisitStatus>& sample, size_t& budget);
struct DrainOverlapVisit {
  uint16_t joint_unfenced;
  uint16_t drain_must;
  uint16_t drain_may;
  uint16_t both_consumers_must;
  uint16_t either_consumer_may;
};
// Compute common execution and completion facts. The optional refill is
// an actual MTE1 issue required between the two consumers in the new proof.
std::vector<DrainOverlapVisit> DrainOverlapVisits(const AccessAnalysis& analysis, const AccessEndpoint& drain,
                                                  const AccessEndpoint& first, const AccessEndpoint& second,
                                                  const AccessEndpoint* refill = nullptr);

using IterationPair = std::pair<std::optional<int64_t>, std::optional<int64_t>>;
// Concrete adjacent visits under one already-resolved set of loop bounds.
// Only the first kLoopIterationLimit visits are examined.
std::vector<std::pair<int64_t, int64_t>> EnumerateAdjacentVisits(int64_t start, int64_t stop, int64_t step);

bool CompletionOrdered(const OrderIndex& order, const AccessEndpoint& earlier, const AccessEndpoint& later);
bool CoversControlPath(const AccessEndpoint& dominating, const AccessEndpoint& guarded);
std::optional<int64_t> EvaluateGuard(const ExprPtr& expression, const ExecutionChoice& choice,
                                     const AccessAnalysis& analysis, size_t& budget);

bool IsLoopPrefix(const std::vector<size_t>& prefix, const std::vector<size_t>& scope);

enum class LoopBoundary { First, Last };
// Bind only the suffix. A first visit may use earlier suffix bindings to
// resolve bounds. A terminal slice requires a bounded constant trip count.
bool BindLoopSuffix(const AccessAnalysis& analysis, const std::vector<size_t>& prefix,
                    const std::vector<size_t>& scope, LoopBoundary boundary, ExecutionChoice& choice,
                    LoopBindings& indices, size_t& budget);

// Unknown guards are distinct from executions that provably skip the access.
std::optional<bool> Executes(const AccessEndpoint& access, const ExecutionChoice& choice,
                             const AccessAnalysis& analysis);
std::vector<IterationPair> EnumerateIterations(const CountedLoop* loop, bool carried);
std::vector<HandoffScenario> HandoffScenarios(const DirectionalAccess& old, const DirectionalAccess& next,
                                              bool carried, const AccessAnalysis& analysis,
                                              const CountedLoop** crossed, const char** reason,
                                              bool include_bypass = false);

// Queries borrow the function-local analysis and its lazy caches. Rebuild the
// analysis after changes to the preallocation function, plan, target or caller
// program, even when the changed caller leaves this function untouched.
bool ExceedsScopedFenceLimit(const AccessAnalysis& analysis);
bool HasExactVisitMasks(const AccessAnalysis& analysis, const AccessEndpoint& endpoint);
uint16_t ExecutionBits(const AccessEndpoint& endpoint, size_t visit, uint16_t assignments,
                       const AccessAnalysis& analysis, bool possible);
bool HasUnfencedCommonVisit(const AccessAnalysis& analysis, const AccessEndpoint& load,
                            const AccessEndpoint& read);
bool PredecessorLoadCompleted(const AccessAnalysis& analysis, const AccessEndpoint& store,
                              size_t earlier_node, bool common_visit, size_t load_node);
VisitMasks OutstandingVisits(const AccessEndpoint& store, const AccessEndpoint& write,
                             const AccessAnalysis& analysis, size_t visits, uint16_t assignments,
                             bool carried, ReuseRecognitionWork* work);

// Reuse the store's scoped fence lookup across terminal fragment probes.
class StoreCompletionOnVisit {
 public:
  StoreCompletionOnVisit(const AccessAnalysis& analysis, const DirectionalAccess& store);
  bool Before(const DirectionalAccess& other, size_t visit, uint16_t assignment,
              ReuseRecognitionWork* work) const;

 private:
  const AccessAnalysis& analysis_;
  const DirectionalAccess& store_;
  const FenceIntervals* fences_;
  size_t begin_;
};

enum class CompletionState { Complete, PotentiallyOutstanding, Unknown, NotApplicable };

struct ReadCompletion {
  const char* reason;
  CompletionState state;
};

const char* CoversCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                             const AccessAnalysis& analysis, const ExecutionChoice& before,
                             const ExecutionChoice& after, bool carried);
size_t DirectionalVisits(const AccessEndpoint& endpoint, const AccessAnalysis& analysis);
bool HasUnresolvedFence(const DirectionalAccess& old, const DirectionalAccess& next,
                        const HandoffScenario& scenario, bool carried, const AccessAnalysis& analysis);
ReadCompletion StoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                   const AccessAnalysis& analysis, bool carried,
                                   const HandoffScenario& scenario = {});

// The caller proved a forward visit in one common execution prefix. Syncs
// outside that visit are irrelevant to whether this read is still pending.
ReadCompletion ForwardStoreReadCompletion(const DirectionalAccess& old, const DirectionalAccess& next,
                                          const AccessAnalysis& analysis, const ExecutionChoice& first);

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_EXECUTION_PATHS_H_
