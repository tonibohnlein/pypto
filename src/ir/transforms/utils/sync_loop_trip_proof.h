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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_LOOP_TRIP_PROOF_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_LOOP_TRIP_PROOF_H_

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"

namespace pypto::ir::sync {

// Predicates over visits of the original sequential INDEX frame. The caller
// must prove that the original increment stays representable and that the
// predicate is evaluated within a visit.
enum class OriginalVisitPhase { Every, First, Later, Last, BeforeLast, Count };
using OriginalVisitPhases = std::bitset<static_cast<size_t>(OriginalVisitPhase::Count)>;
struct OriginalVisitFrame {
  int64_t stop, step;
  static std::optional<OriginalVisitFrame> From(const ForStmt* loop);
  std::optional<int64_t> Count(int64_t start, int64_t limit) const;
  std::optional<int64_t> LastThreshold() const;
};
// A two-visit interval can match more than one phase. Keep every match
// until all workers' observations have been intersected.
OriginalVisitPhases MatchOriginalVisitInterval(int64_t first, int64_t end, int64_t count);
OriginalVisitPhases MatchOriginalVisit(int64_t visit, int64_t count, bool selected);
std::optional<OriginalVisitPhase> SelectOriginalVisitPhase(const OriginalVisitPhases& candidates,
                                                         bool allow_last);
bool ComplementaryIntegerVisitCuts(const ExprPtr& first, const ExprPtr& second);
ExprPtr BuildOriginalVisitPredicate(const ForStmtPtr& loop, OriginalVisitPhase phase, const Span& span);

// Positive-step sequential INDEX loop with literal bounds and a representable
// final increment. Clients supply their own bound on enumerated visits.
struct LiteralIndexLoop {
  int64_t start, step, count;
  static std::optional<LiteralIndexLoop> From(const ForStmt* loop, int64_t max_visits);
  ExprPtr At(int64_t ordinal, const Span& span) const;
};

// An exact row origin in one outer stripe. Inner offsets, when
// present, range from first to last in increments of step.
struct MonotoneRowStripe {
  const ForStmt* outer;
  const ForStmt* inner;
  int64_t pitch, first, last, step;
  int64_t min_row, max_row;
  auto Fields() const { return std::tie(outer, inner, pitch, first, last, step, min_row, max_row); }
  bool operator<(const MonotoneRowStripe& other) const { return Fields() < other.Fields(); }
  bool operator==(const MonotoneRowStripe& other) const { return Fields() == other.Fields(); }
};

// Symbolic integer range + optional affine/modular decomposition wrt one enclosing
// sequential ForStmt `affine_frame`.
struct SymbolicIntRange {
  int64_t lo = 0;
  int64_t hi = 0;
  ExprPtr expr;
  // Optional affine decomposition wrt one enclosing sequential ForStmt `affine_frame`:
  // - If modulus == 0: value = (symbolic_base ? symbolic_base : 0) + affine_base + affine_coeff * iv_norm
  // - If modulus > 0:  value = (affine_base + affine_coeff * iv_norm) mod modulus
  // where iv_norm = (iv - frame_start) / frame_step in [0, frame_trips).
  const ForStmt* affine_frame = nullptr;
  int64_t affine_coeff = 0;
  int64_t affine_base = 0;
  int64_t modulus = 0;
  ExprPtr symbolic_base;
  // Invocation-wide congruence: value = congruence_base + congruence_step * k.
  // A step of one carries no alignment evidence.
  int64_t congruence_step = 1;
  int64_t congruence_base = 0;
  std::optional<MonotoneRowStripe> row_stripe;

  bool is_const() const { return lo == hi; }
};

struct SyncControlRangeWork {
  size_t indexed_definitions = 0;
  size_t footprint_queries = 0;
  size_t scalar_bound_queries = 0;
  size_t fallback_definitions = 0;
};

// Original scalar formals that equal the actual positive launch width at
// every invocation. The same ABI gives each participating endpoint a logical
// block index in [0, block_count).
struct SyncDispatchCoordinates {
  std::pair<int64_t, int64_t> block_count;
  std::set<size_t> width_parameters;
};

// Shared non-wrapping __int128 range and trip-count prover for synchronization
// consumers (SyncFootprintResolver, ConservativeSyncDataflow, ClosedPrefixSync).
// Footprint operands are analyzed at the original cuts in a single scoped walk.
//
// Soundness invariants:
// - Correlated difference cancellation (e.g. (base + 64) - base) is strictly gated
//   on __int128 non-overflow of every arithmetic subexpression in start_ and stop_
//   under proved bounds.
// - Unbounded formal scalar parameters receive NO synthetic > 0 assumption.
class SyncControlRangeProver {
 public:
  using ScalarBoundOperands = std::vector<ExprPtr> (*)(const StmtPtr&, const CallPtr&);

  explicit SyncControlRangeProver(const FunctionPtr& function, const SyncParameterBounds& parameters = {},
                                  const std::optional<std::pair<int64_t, int64_t>>& blocks = std::nullopt,
                                  ScalarBoundOperands scalar_bound_operands = nullptr,
                                  const std::optional<SyncDispatchCoordinates>& dispatch = std::nullopt);
  ~SyncControlRangeProver();
  SyncControlRangeProver(SyncControlRangeProver&&) noexcept;
  SyncControlRangeProver& operator=(SyncControlRangeProver&&) noexcept;
  SyncControlRangeProver(const SyncControlRangeProver&) = delete;
  SyncControlRangeProver& operator=(const SyncControlRangeProver&) = delete;

  // True iff `loop` is proved to execute >= 1 iteration on every entry.
  bool IsPositiveTrip(const ForStmt* loop) const;
  // True iff `loop` is proved to execute <= 1 iteration on every entry (0 or 1 trip).
  bool IsAtMostOneTrip(const ForStmt* loop) const;
  // Proved ready nonnegative start and stop, positive stride, and a final
  // induction increment representable in the original coordinate type.
  bool HasSafeNonnegativeLoopBounds(const ForStmt* loop) const;

  // Matches `loop` directly or, when `loop` is a realization clone, an original
  // ForStmt with identical loop_var_ and structurally equal bounds.
  bool IsPositiveTripCompatible(const ForStmt* loop) const;

  // Query bounds + affine decomposition of `expr` under the dominating constraints
  // at `cut` (or function-level bounds if `cut == nullptr`).
  std::optional<SymbolicIntRange> LookupAtCut(const Stmt* cut, const ExprPtr& expr) const;
  // Bounds-only clients select their original scalar operands before the walk.
  // Reading that index never replays definitions or performs affine extraction.
  std::optional<std::pair<int64_t, int64_t>> LookupScalarBounds(const Stmt* cut, const Expr* expr) const;
  // Returns the supplied interval once the prover has used it to bound a block-index observation.
  std::optional<std::pair<int64_t, int64_t>> AppliedBlockBounds() const;
  SyncControlRangeWork Work() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_LOOP_TRIP_PROOF_H_
