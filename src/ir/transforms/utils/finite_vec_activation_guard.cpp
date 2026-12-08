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

#include <algorithm>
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
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::ir::sync {
namespace {
using Interval = std::pair<int64_t, int64_t>;
using Points = std::set<int64_t>;
using MaskSet = std::set<size_t>;

void Debit(size_t& budget) {
  CHECK(budget) << "Finite Vec activation guard exceeds its construction budget";
  --budget;
}

ExprPtr Literal(int64_t value, const Span& span) {
  return std::make_shared<ConstInt>(value, DataType::INDEX, span);
}

std::vector<Interval> ContiguousRuns(const Points& values) {
  std::vector<Interval> runs;
  for (const auto value : values) {
    if (runs.empty() || __int128(runs.back().second) + 1 != value) {
      runs.emplace_back(value, value);
    } else {
      runs.back().second = value;
    }
  }
  return runs;
}

// Match complete per-mask truth tables, including visits with no command.
std::map<size_t, OriginalVisitPhase> MatchVisitPhases(
    const ForStmtPtr& loop, const FiniteVecVisitContext* context,
    const FiniteVecActivationVisits& selected, const FiniteVecActivationVisits& active) {
  const auto frame = OriginalVisitFrame::From(loop.get());
  if (!context || !frame || context->trip_counts.empty()) {
    return {};
  }
  OriginalVisitPhases phases;
  phases.set();
  // Keep Every in contention so a mask selected at every reachable visit
  // stays with the ordinary selector, including at a singleton cut.
  std::map<size_t, OriginalVisitPhases> matching;
  for (const auto& [activation, visits] : selected) {
    matching.try_emplace(activation.second, phases);
  }
  for (const auto& [activation, visits] : active) {
    const auto candidates = matching.find(activation.second);
    if (candidates == matching.end()) {
      continue;
    }
    const auto count = context->trip_counts.find(activation.first);
    if (count == context->trip_counts.end()) {
      return {};
    }
    const auto found = selected.find(activation);
    for (int64_t visit : visits) {
      const bool taken = found != selected.end() && found->second.count(visit);
      candidates->second &= MatchOriginalVisit(visit, count->second, taken);
    }
  }
  std::map<size_t, OriginalVisitPhase> result;
  const bool allow_last = frame->LastThreshold().has_value();
  for (const auto& [mask, candidates] : matching) {
    if (auto phase = SelectOriginalVisitPhase(candidates, allow_last);
        phase && *phase != OriginalVisitPhase::Every) {
      result.emplace(mask, *phase);
    }
  }
  return result;
}

struct RegisteredAxes {
  std::optional<physical::AxisId> block_axis;
  std::pair<int64_t, int64_t> blocks{0, 0};
  std::vector<physical::AxisId> pred_axes;
  std::optional<physical::AxisId> loop_axis;
  int64_t loop_count = 1;
};

RegisteredAxes RegisterCutAxes(const std::shared_ptr<physical::GuardDomainArena>& arena,
                               const ExprPtr& block, std::pair<int64_t, int64_t> blocks,
                               const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
                               const FiniteVecActivationVisits& active,
                               physical::AxisMotionPolicy predicate_motion) {
  RegisteredAxes axes;
  axes.blocks = blocks;
  if (block && blocks.second > blocks.first) {
    const auto block_motion = As<Var>(block) ? physical::AxisMotionPolicy::CoordinateMovable
                                             : physical::AxisMotionPolicy::PinnedToCut;
    axes.block_axis = arena->RegisterLaunchSelector(block, blocks, block_motion);
  }
  axes.pred_axes.reserve(predicates.size());
  for (const auto& pred : predicates) {
    axes.pred_axes.push_back(arena->RegisterBoolPredicate(pred, predicate_motion));
  }
  if (loop) {
    int64_t max_visit = 0;
    for (const auto& [activation, visits] : active) {
      if (!visits.empty()) max_visit = std::max(max_visit, *visits.rbegin());
    }
    if (const auto literal = LiteralIndexLoop::From(loop.get(), 1024)) {
      max_visit = std::max(max_visit, literal->count - 1);
    }
    axes.loop_count = max_visit + 1;
    if (axes.loop_count > 1) {
      const auto step = As<ConstInt>(loop->step_);
      CHECK(step && step->value_ > 0) << "Finite Vec activation guard requires an original literal stride";
      int64_t start_val = 0;
      ExprPtr start_expr;
      if (const auto cs = As<ConstInt>(loop->start_)) {
        start_val = cs->value_;
      } else {
        start_expr = loop->start_;
      }
      SyncLoopFrame frame{loop, axes.loop_count, start_val, step->value_, std::move(start_expr)};
      axes.loop_axis = arena->RegisterLoopFrame(frame, physical::AxisMotionPolicy::CoordinateMovable);
    }
  }
  return axes;
}

void AppendPredicateConstraints(physical::RadixBox& box, const std::vector<physical::AxisId>& pred_axes,
                                size_t mask) {
  for (size_t i = 0; i < pred_axes.size(); ++i) {
    const int64_t bit = (mask & (size_t{1} << i)) ? 1 : 0;
    box.constraints.push_back(physical::AxisConstraint{pred_axes[i], physical::AxisAP{bit, bit + 1, 1}});
  }
}

void AppendVisitBoxes(const RegisteredAxes& axes, const FiniteVecActivationVisits& visits_map,
                      const std::map<size_t, OriginalVisitPhase>* skip_masks,
                      std::vector<physical::RadixBox>& out, size_t* budget) {
  for (const auto& [activation, visits] : visits_map) {
    if (skip_masks && skip_masks->count(activation.second)) continue;
    if (budget) Debit(*budget);
    const auto runs = ContiguousRuns(visits);
    if (runs.empty()) continue;
    for (const auto& [r_lo, r_hi] : runs) {
      physical::RadixBox box;
      if (axes.block_axis) {
        const int64_t digit = activation.first - axes.blocks.first;
        box.constraints.push_back(
            physical::AxisConstraint{*axes.block_axis, physical::AxisAP{digit, digit + 1, 1}});
      }
      AppendPredicateConstraints(box, axes.pred_axes, activation.second);
      if (axes.loop_axis && !(r_lo == 0 && r_hi + 1 == axes.loop_count)) {
        box.constraints.push_back(
            physical::AxisConstraint{*axes.loop_axis, physical::AxisAP{r_lo, r_hi + 1, 1}});
      }
      out.push_back(std::move(box));
    }
  }
}

physical::AxisConstraint MakeLoopPhaseConstraint(const std::shared_ptr<physical::GuardDomainArena>& arena,
                                                 const ForStmtPtr& loop, OriginalVisitPhase phase) {
  const auto frame = OriginalVisitFrame::From(loop.get());
  INTERNAL_CHECK(frame) << "Original visit phase requires a valid visit frame";
  const bool is_first = (phase == OriginalVisitPhase::First || phase == OriginalVisitPhase::Later);
  const auto kind = is_first ? physical::AxisKind::LoopFirst : physical::AxisKind::LoopLast;
  const int64_t threshold = is_first ? 0 : *frame->LastThreshold();
  const physical::AxisId ax = arena->RegisterLoopBoundary(loop, kind, threshold);
  const int64_t digit = (phase == OriginalVisitPhase::First || phase == OriginalVisitPhase::Last) ? 1 : 0;
  return physical::AxisConstraint{ax, physical::AxisAP{digit, digit + 1, 1}};
}

std::vector<const Var*> CollectVarsFromExpr(const ExprPtr& expr) {
  std::set<const Var*> vars;
  class Collector final : public IRVisitor {
   public:
    explicit Collector(std::set<const Var*>& out) : out_(out) {}
    void VisitExpr_(const VarPtr& v) override { out_.insert(v.get()); }
    void VisitExpr_(const IterArgPtr& v) override { out_.insert(v.get()); }

   private:
    std::set<const Var*>& out_;
  };
  if (expr) Collector(vars).VisitExpr(expr);
  return {vars.begin(), vars.end()};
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

physical::RadixBoxGuard BuildFiniteVecActiveScope(
    const std::shared_ptr<physical::GuardDomainArena>& arena, const ExprPtr& block,
    std::pair<int64_t, int64_t> blocks, const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
    const FiniteVecActivationVisits& active, const Span& span, physical::AxisMotionPolicy predicate_motion) {
  if (active.empty()) return physical::RadixBoxGuard::False();
  const auto axes = RegisterCutAxes(arena, block, blocks, predicates, loop, active, predicate_motion);
  std::vector<physical::RadixBox> active_boxes;
  AppendVisitBoxes(axes, active, nullptr, active_boxes, nullptr);
  // If active_boxes exceeds kMaxGuardBoxes after coalescing, fall back to True()
  // as a sound overapproximation of the reachable domain (never drops predicates
  // from selected guards, only skips scope-relative elision).
  if (arena) physical::CoalesceBoxes(active_boxes, *arena);
  if (active_boxes.size() > physical::RadixBoxGuard::kMaxGuardBoxes) {
    return physical::RadixBoxGuard::True();
  }
  return physical::RadixBoxGuard::FromBoxesOrFallback(arena, std::move(active_boxes), span);
}

physical::RadixBoxGuard BuildFiniteVecActivationGuard(
    const std::shared_ptr<physical::GuardDomainArena>& arena, const ExprPtr& block,
    std::pair<int64_t, int64_t> blocks, const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
    const FiniteVecActivationVisits& selected, const FiniteVecActivationVisits& active, const Span& span,
    size_t& budget, const FiniteVecVisitContext* visit_context, physical::AxisMotionPolicy predicate_motion,
    const physical::RadixBoxGuard* prebuilt_scope) {
  if (selected == active) {
    return physical::RadixBoxGuard::True();
  }
  CHECK(!selected.empty()) << "Finite Vec activation guard requires a nonempty selection";
  CHECK(predicates.size() <= kFiniteVecPredicateLimit)
      << "Finite Vec activation guard exceeds the invariant predicate limit";
  const auto mask_count = size_t{1} << predicates.size();

  // Validate active activations and check launch/visit availability.
  std::map<size_t, Points> active_workers;
  MaskSet active_masks;
  for (const auto& [activation, visits] : active) {
    CHECK(activation.second < mask_count) << "Finite Vec activation mask is outside its predicate domain";
    active_masks.insert(activation.second);
    active_workers[activation.second].insert(activation.first);
  }
  for (const auto& [activation, visits] : selected) {
    const auto& all_visits = active.at(activation);
    CHECK(visits == all_visits || (loop && !visits.empty() && !all_visits.empty()))
        << "Unavailable finite Vec visit domain";
  }

  const auto axes = RegisterCutAxes(arena, block, blocks, predicates, loop, active, predicate_motion);
  const auto relative = MatchVisitPhases(loop, visit_context, selected, active);

  // Check that if non-relative selection distinguishes workers, a launch selector exists.
  if (!axes.block_axis) {
    std::map<size_t, Points> selected_workers;
    for (const auto& [activation, visits] : selected) {
      if (!relative.count(activation.second)) {
        selected_workers[activation.second].insert(activation.first);
      }
    }
    for (const auto& [mask, workers] : selected_workers) {
      CHECK(workers == active_workers.at(mask) || block)
          << "Finite Vec placement lacks a dominating launch selector";
    }
  }

  const physical::RadixBoxGuard active_scope =
      prebuilt_scope ? *prebuilt_scope
                     : BuildFiniteVecActiveScope(arena, block, blocks, predicates, loop, active, span,
                                                 predicate_motion);

  // Build mask-only scope for worker-relative (LoopFirst/LoopLast) guards so
  // unreachable predicate bits are simplified without splitting across workers.
  physical::RadixBoxGuard mask_scope = physical::RadixBoxGuard::True();
  if (!relative.empty() && !axes.pred_axes.empty()) {
    std::vector<physical::RadixBox> mask_boxes;
    for (size_t m : active_masks) {
      physical::RadixBox box;
      AppendPredicateConstraints(box, axes.pred_axes, m);
      mask_boxes.push_back(std::move(box));
    }
    mask_scope = physical::RadixBoxGuard::FromBoxesOrFallback(arena, std::move(mask_boxes), span);
  }

  // 1. Worker-relative inner loop phases (First/Later/Last/BeforeLast).
  physical::RadixBoxGuard relative_guard = physical::RadixBoxGuard::False();
  if (!relative.empty()) {
    std::vector<physical::RadixBox> rel_boxes;
    for (const auto& [mask, phase] : relative) {
      Debit(budget);
      physical::RadixBox box;
      AppendPredicateConstraints(box, axes.pred_axes, mask);
      box.constraints.push_back(MakeLoopPhaseConstraint(arena, loop, phase));
      rel_boxes.push_back(std::move(box));
      visit_context->used_relative_guard = true;
    }
    relative_guard = physical::RadixBoxGuard::FromBoxesOrFallback(arena, std::move(rel_boxes), span, mask_scope);
    if (!relative_guard.IsOpaque() && !mask_scope.IsOpaque() && !mask_scope.IsTautology()) {
      relative_guard = physical::SimplifyGuardGiven(relative_guard, mask_scope);
    }
  }

  // 2. General (worker, mask, visit) selection boxes.
  std::vector<physical::RadixBox> non_rel_boxes;
  AppendVisitBoxes(axes, selected, &relative, non_rel_boxes, &budget);
  physical::RadixBoxGuard non_rel_guard = physical::RadixBoxGuard::False();
  if (!non_rel_boxes.empty()) {
    non_rel_guard =
        physical::RadixBoxGuard::FromBoxesOrFallback(arena, std::move(non_rel_boxes), span, active_scope);
    if (!non_rel_guard.IsOpaque() && !active_scope.IsOpaque() && !active_scope.IsTautology()) {
      non_rel_guard = physical::SimplifyGuardGiven(non_rel_guard, active_scope);
    }
    // Rewrite outer active-row LaunchBlock intervals to LoopFirst/LoopLast when
    // experimental worker-visit context supplies an outer frame.
    if (!non_rel_guard.IsOpaque() && visit_context && visit_context->outer &&
        visit_context->outer_count >= 2 && axes.block_axis) {
      if (const auto outer_frame = OriginalVisitFrame::From(visit_context->outer.get())) {
        std::vector<physical::RadixBox> rewritten_boxes = non_rel_guard.Boxes();
        bool any_rewritten = false;
        for (auto& box : rewritten_boxes) {
          for (auto it = box.constraints.begin(); it != box.constraints.end(); ++it) {
            if (it->axis != *axes.block_axis || it->ap.stride != 1) continue;
            auto candidates = MatchOriginalVisitInterval(it->ap.first, it->ap.end, visit_context->outer_count);
            candidates.reset(static_cast<size_t>(OriginalVisitPhase::Every));
            if (const auto phase =
                    SelectOriginalVisitPhase(candidates, outer_frame->LastThreshold().has_value())) {
              *it = MakeLoopPhaseConstraint(arena, visit_context->outer, *phase);
              any_rewritten = true;
              visit_context->used_relative_guard = true;
            }
            break;
          }
        }
        if (any_rewritten) {
          non_rel_guard = physical::RadixBoxGuard::FromBoxesOrFallback(arena, std::move(rewritten_boxes),
                                                                       span, active_scope);
        }
      }
    }
  }

  if (relative_guard.IsEmpty()) return non_rel_guard;
  if (non_rel_guard.IsEmpty()) return relative_guard;
  if (auto merged = physical::UnionGuards(relative_guard, non_rel_guard)) {
    return *merged;
  }
  // Exact legal-cut fallback if combining relative and non-relative guards exceeds box budget.
  const ExprPtr e1 = physical::LowerRadixGuardToExpr(relative_guard, mask_scope, span);
  const ExprPtr e2 = physical::LowerRadixGuardToExpr(non_rel_guard, active_scope, span);
  const ExprPtr combined = std::make_shared<Or>(e1, e2, DataType::BOOL, span);
  return physical::RadixBoxGuard::ExactCutFallback(combined, CollectVarsFromExpr(combined));
}

ExprPtr FiniteVecActivationGuard(const ExprPtr& block, std::pair<int64_t, int64_t> blocks,
                                 const std::vector<ExprPtr>& predicates, const ForStmtPtr& loop,
                                 const FiniteVecActivationVisits& selected,
                                 const FiniteVecActivationVisits& active, const Span& span, size_t& budget,
                                 const FiniteVecVisitContext* visit_context) {
  auto arena = std::make_shared<physical::GuardDomainArena>();
  const auto scope = BuildFiniteVecActiveScope(arena, block, blocks, predicates, loop, active, span);
  const auto guard = BuildFiniteVecActivationGuard(arena, block, blocks, predicates, loop, selected, active,
                                                   span, budget, visit_context,
                                                   physical::AxisMotionPolicy::PinnedToCut, &scope);
  if (guard.IsTautology()) return nullptr;
  const ExprPtr expr = physical::LowerRadixGuardToExpr(guard, scope, span);
  if (const auto cb = As<ConstBool>(expr); cb && cb->value_) return nullptr;
  return expr;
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
