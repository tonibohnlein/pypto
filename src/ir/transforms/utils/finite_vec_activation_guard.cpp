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

#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/structural_comparison.h"

namespace pypto::ir::sync {
namespace {
using Interval = std::pair<int64_t, int64_t>;
using Points = std::set<int64_t>;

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

std::vector<Interval> Runs(const Points& values) {
  std::vector<Interval> result;
  for (const auto value : values) {
    if (result.empty() || __int128(result.back().second) + 1 != value) {
      result.emplace_back(value, value);
    } else {
      result.back().second = value;
    }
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

ExprPtr VisitCoordinate(const ForStmtPtr& loop, int64_t ordinal, const Span& span) {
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

ExprPtr Visits(const ForStmtPtr& loop, const Points& selected, const Points& active, const Span& span,
               size_t& budget) {
  if (selected == active) {
    return nullptr;
  }
  CHECK(loop && !selected.empty() && !active.empty()) << "Unavailable finite Vec visit domain";
  ExprPtr choice;
  for (const auto& [first, last] : Runs(selected)) {
    Debit(budget);
    const auto lo = first == *active.begin() ? nullptr : VisitCoordinate(loop, first, span);
    const auto hi = last == *active.rbegin() ? nullptr : VisitCoordinate(loop, last, span);
    choice = Boolean(choice, Bound(loop->loop_var_, lo, hi, span), false, span);
  }
  return choice;
}

ExprPtr Workers(const ExprPtr& block, Interval blocks, const Points& selected, const Span& span,
                size_t& budget) {
  if (__int128(selected.size()) == __int128(blocks.second) - blocks.first + 1) {
    return nullptr;
  }
  CHECK(block) << "Finite Vec placement lacks a dominating launch selector";
  ExprPtr choice;
  for (const auto& [first, last] : Runs(selected)) {
    Debit(budget);
    const auto lo = first == blocks.first ? nullptr : Literal(first, span);
    const auto hi = last == blocks.second ? nullptr : Literal(last, span);
    choice = Boolean(choice, Bound(block, lo, hi, span), false, span);
  }
  return choice;
}

ExprPtr Invariants(const std::vector<ExprPtr>& predicates, size_t mask, size_t varying, const Span& span) {
  ExprPtr guard;
  for (size_t i = 0; i < predicates.size(); ++i) {
    const auto bit = size_t{1} << i;
    if (!(varying & bit)) {
      continue;
    }
    auto term = predicates[i];
    if (!(mask & bit)) {
      term = std::make_shared<Not>(term, DataType::BOOL, span);
    }
    guard = Boolean(guard, term, true, span);
  }
  return guard;
}
}  // namespace

ExprPtr FiniteVecActivationGuard(const ExprPtr& block, std::pair<int64_t, int64_t> blocks,
                                 const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
                                 const FiniteVecActivationVisits& selected,
                                 const FiniteVecActivationVisits& active, const Span& span, size_t& budget) {
  if (selected == active) {
    return nullptr;
  }
  // Cases with the same visits can share one condition even when their
  // allocations were verified separately on many workers.
  std::map<std::tuple<size_t, Points, Points>, Points> workers;
  for (const auto& [activation, visits] : selected) {
    workers[{activation.second, visits, active.at(activation)}].insert(activation.first);
  }
  std::map<size_t, Points> active_workers;
  size_t all_set = std::numeric_limits<size_t>::max(), some_set = 0;
  for (const auto& [activation, visits] : active) {
    all_set &= activation.second;
    some_set |= activation.second;
    active_workers[activation.second].insert(activation.first);
  }
  // Only test invariant bits and launch distinctions that can still vary
  // once execution reaches the original cut.
  const auto varying = all_set ^ some_set;
  ExprPtr choice;
  for (const auto& [shape, selected_workers] : workers) {
    const auto& [mask, visits, all_visits] = shape;
    Debit(budget);
    const auto launch = selected_workers == active_workers.at(mask)
                            ? nullptr
                            : Workers(block, blocks, selected_workers, span, budget);
    auto guard = Boolean(Invariants(predicates, mask, varying, span), launch, true, span);

    guard = Boolean(guard, Visits(loop, visits, all_visits, span, budget), true, span);
    CHECK(guard) << "Finite Vec activation domains cannot be separated";
    choice = Boolean(choice, guard, false, span);
  }
  return choice;
}

}  // namespace pypto::ir::sync
