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

#include "src/ir/transforms/utils/finite_vec_activation_guard.h"

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto::ir::sync {
namespace {
using Interval = std::pair<int64_t, int64_t>;
using Points = std::set<int64_t>;
using Run = std::pair<std::optional<int64_t>, std::optional<int64_t>>;
using Selector = std::vector<Run>;
using MaskSet = uint32_t;
static_assert((size_t{1} << kFiniteVecPredicateLimit) <= std::numeric_limits<MaskSet>::digits);

void Debit(size_t& budget) {
  CHECK(budget) << "Finite Vec activation guard exceeds its construction budget";
  --budget;
}

ExprPtr Boolean(ExprPtr left, ExprPtr right, bool all, const Span& span) {
  if (!left || !right) {
    return left ? left : right;
  }
  if (all) {
    return std::make_shared<And>(left, right, DataType::BOOL, span);
  }
  return std::make_shared<Or>(left, right, DataType::BOOL, span);
}

Selector Runs(const Points& values, Interval domain) {
  std::vector<Interval> runs;
  for (const auto value : values) {
    if (runs.empty() || __int128(runs.back().second) + 1 != value) {
      runs.emplace_back(value, value);
    } else {
      runs.back().second = value;
    }
  }
  Selector result;
  for (const auto& [first, last] : runs) {
    result.emplace_back(first == domain.first ? std::nullopt : std::make_optional(first),
                        last == domain.second ? std::nullopt : std::make_optional(last));
  }
  return result;
}

ExprPtr Bound(const ExprPtr& value, const ExprPtr& lo, const ExprPtr& hi, const Span& span) {
  if (lo && hi && structural_equal(lo, hi)) {
    return std::make_shared<Eq>(value, lo, DataType::BOOL, span);
  }
  const ExprPtr first = lo ? std::make_shared<Ge>(value, lo, DataType::BOOL, span) : nullptr;
  const ExprPtr last = hi ? std::make_shared<Le>(value, hi, DataType::BOOL, span) : nullptr;
  return Boolean(first, last, true, span);
}

ExprPtr Literal(int64_t value, const Span& span) {
  return std::make_shared<ConstInt>(value, DataType::INDEX, span);
}

template <typename Coordinate>
ExprPtr Select(const ExprPtr& value, const Selector& runs, Coordinate coordinate, const Span& span) {
  ExprPtr choice;
  for (const auto& [first, last] : runs) {
    const auto lo = first ? coordinate(*first) : nullptr;
    const auto hi = last ? coordinate(*last) : nullptr;
    choice = Boolean(choice, Bound(value, lo, hi, span), false, span);
  }
  return choice;
}

// Reduce one phase's truth table on the reachable masks at this cut. Neither
// a missing branch nor its particular predicate value is needed to select a
// command. A null expression denotes a tautology on the supplied domain.
ExprPtr SelectMasks(const std::vector<ExprPtr>& predicates, size_t bits, MaskSet active, MaskSet selected,
                    const Span& span) {
  if (active == selected) {
    return nullptr;
  }
  INTERNAL_CHECK(bits && selected && (active & selected) == selected)
      << "Invalid finite Vec activation mask selection";
  const size_t half = size_t{1} << (bits - 1);
  const auto low = (MaskSet{1} << half) - 1;
  const auto active_low = active & low, active_high = active >> half;
  const auto selected_low = selected & low, selected_high = selected >> half;
  if (!active_low) {
    return SelectMasks(predicates, bits - 1, active_high, selected_high, span);
  }
  if (!active_high) {
    return SelectMasks(predicates, bits - 1, active_low, selected_low, span);
  }
  const auto& yes = predicates[bits - 1];
  if (!selected_low) {
    return Boolean(yes, SelectMasks(predicates, bits - 1, active_high, selected_high, span), true, span);
  }
  const auto no = std::make_shared<Not>(yes, DataType::BOOL, span);
  if (!selected_high) {
    return Boolean(no, SelectMasks(predicates, bits - 1, active_low, selected_low, span), true, span);
  }
  const auto first = SelectMasks(predicates, bits - 1, active_low, selected_low, span);
  const auto last = SelectMasks(predicates, bits - 1, active_high, selected_high, span);
  if ((!first && !last) || (first && last && structural_equal(first, last))) {
    return first;
  }
  if (!first) {
    return Boolean(no, last, false, span);
  }
  if (!last) {
    return Boolean(yes, first, false, span);
  }
  return Boolean(Boolean(no, first, true, span), Boolean(yes, last, true, span), false, span);
}

}  // namespace

ExprPtr FiniteVecVisitCoordinate(const ForStmtPtr& loop, int64_t ordinal, const Span& span) {
  if (!ordinal) {
    return loop->start_;
  }
  const auto step = As<ConstInt>(loop->step_);
  CHECK(step) << "Finite Vec activation guard requires an original literal stride";
  const __int128 displacement = __int128(ordinal) * step->value_;
  CHECK(displacement >= 0 && displacement <= std::numeric_limits<int64_t>::max())
      << "Finite Vec activation guard exceeds its original INDEX representation";
  return std::make_shared<Add>(loop->start_, Literal(static_cast<int64_t>(displacement), span),
                               DataType::INDEX, span);
}

ExprPtr FiniteVecActivationGuard(const ExprPtr& block, std::pair<int64_t, int64_t> blocks,
                                 const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
                                 const FiniteVecActivationVisits& selected,
                                 const FiniteVecActivationVisits& active, const Span& span, size_t& budget) {
  if (selected == active) {
    return nullptr;
  }
  CHECK(!selected.empty()) << "Finite Vec activation guard requires a nonempty selection";
  CHECK(predicates.size() <= kFiniteVecPredicateLimit)
      << "Finite Vec activation guard exceeds the invariant predicate limit";
  const auto mask_count = size_t{1} << predicates.size();
  // Preserve each mask's worker/visit relation while finding identical
  // residual selectors across masks. Elide a bound only when the original
  // cut (and the positive original loop stride) already proves it.
  std::map<std::tuple<size_t, Points, Points>, Points> workers;
  for (const auto& [activation, visits] : selected) {
    workers[{activation.second, visits, active.at(activation)}].insert(activation.first);
  }
  std::map<size_t, Points> active_workers;
  MaskSet active_masks = 0;
  for (const auto& [activation, visits] : active) {
    CHECK(activation.second < mask_count) << "Finite Vec activation mask is outside its predicate domain";
    active_masks |= MaskSet{1} << activation.second;
    active_workers[activation.second].insert(activation.first);
  }
  std::map<std::pair<Selector, Selector>, MaskSet> phases;
  for (const auto& [shape, selected_workers] : workers) {
    const auto& [mask, visits, all_visits] = shape;
    Debit(budget);
    const auto launch =
        selected_workers == active_workers.at(mask) ? Selector{} : Runs(selected_workers, blocks);
    CHECK(visits == all_visits || (loop && !visits.empty() && !all_visits.empty()))
        << "Unavailable finite Vec visit domain";
    const auto visit =
        visits == all_visits ? Selector{} : Runs(visits, {*all_visits.begin(), *all_visits.rbegin()});
    phases[{launch, visit}] |= MaskSet{1} << mask;
  }

  ExprPtr choice;
  for (const auto& [phase, masks] : phases) {
    const auto& [launch, visit] = phase;
    CHECK(launch.empty() || block) << "Finite Vec placement lacks a dominating launch selector";
    for (size_t i = 0; i < launch.size() + visit.size(); ++i) {
      Debit(budget);
    }
    const auto worker_guard =
        Select(block, launch, [&](int64_t worker) { return Literal(worker, span); }, span);
    const auto visit_guard =
        visit.empty()
            ? nullptr
            : Select(
                  loop->loop_var_, visit,
                  [&](int64_t ordinal) { return FiniteVecVisitCoordinate(loop, ordinal, span); }, span);
    const auto mask_guard = SelectMasks(predicates, predicates.size(), active_masks, masks, span);
    const auto guard = Boolean(Boolean(mask_guard, worker_guard, true, span), visit_guard, true, span);
    if (!guard) {
      return nullptr;
    }
    choice = Boolean(choice, guard, false, span);
  }
  return choice;
}

void RequireFiniteVecGuardScope(const FunctionPtr& function) {
  const auto program =
      std::make_shared<Program>(std::vector<FunctionPtr>{function}, function->name_, function->span_);
  std::vector<Diagnostic> diagnostics;
  CreateLexicalUseAfterDefPropertyVerifier()->Verify(program, diagnostics);
  if (!diagnostics.empty()) {
    const auto& diagnostic = diagnostics.front();
    CHECK_SPAN(false, diagnostic.span)
        << "Finite Vec guard operands must be available at the command cut: " << diagnostic.message;
  }
}

}  // namespace pypto::ir::sync
