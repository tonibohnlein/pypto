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

// Original-cut logical export for the bounded exact Vec activation proof.
// Every generated guard must be in scope in the realized logical owner.
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/finite_vec_activation_guard.h"
#include "src/ir/transforms/utils/finite_vec_active_rows.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {
using PipeSet = std::set<PipeType>;

struct CutPlan {
  StmtPtr cut;
  ForStmtPtr loop;
  PipeType destination;
  // Only masks that execute this payload are populated.
  std::array<std::map<size_t, PipeSet>, 2> visits;
};

using CutPlans = std::map<const Stmt*, CutPlan>;

bool AddCaseCuts(const ExactFiniteVecCase& activation, size_t mask, CutPlans& plans) {
  const auto& trace = activation.occurrences;
  std::vector<PipeSet> waits(trace.size());
  std::array<std::optional<size_t>, kPipeCount> latest;
  auto edge = activation.order.demands.begin();
  for (size_t i = 0; i < trace.size(); ++i) {
    const auto& target = trace[i];
    while (edge != activation.order.demands.end() && edge->second == i) {
      const auto source = trace[edge->first].pipe;
      // A current-cut record covers the whole issued source prefix. Do
      // not export this cover if that prefix also contains a later issue.
      if (latest[static_cast<size_t>(source)] != edge->first) {
        return false;
      }
      waits[i].insert(source);
      ++edge;
    }
    latest[static_cast<size_t>(target.pipe)] = i;
    auto& plan =
        plans.try_emplace(target.cut.get(), CutPlan{target.cut, target.loop, target.pipe, {}}).first->second;
    auto& by_mask = plan.visits[target.visit != 0];
    const auto [pos, inserted] = by_mask.try_emplace(mask, waits[i]);
    if (!inserted && pos->second != waits[i]) {
      return false;
    }
  }
  INTERNAL_CHECK(edge == activation.order.demands.end()) << "Finite demand order has an unmatched issue";
  return true;
}

// Use one wait recipe at each original active cut. Adding a recurrent wait
// on the first active visit is legal only when its pipe is empty or its
// latest completion already reaches this issue. Future events cannot change
// the reachability of an earlier prefix, including the empty execution.
CutPlans ActiveVisitCuts(const ExactFiniteVecCase& activation) {
  CutPlans plans;
  const auto& trace = activation.occurrences;
  for (const auto& [a, b] : activation.order.demands) {
    const auto& destination = trace[b];
    auto& plan = plans
                     .try_emplace(destination.cut.get(),
                                  CutPlan{destination.cut, destination.loop, destination.pipe, {}})
                     .first->second;
    plan.visits[0][0].insert(trace[a].pipe);
  }
  // Each current prefix includes the demanded producer by native FIFO
  // completion order. Certify the converse for the entire union of waits.
  std::array<std::optional<size_t>, kPipeCount> latest;
  for (size_t i = 0; i < trace.size(); ++i) {
    const auto found = plans.find(trace[i].cut.get());
    if (found != plans.end()) {
      for (auto pipe : found->second.visits[0].at(0)) {
        const auto& source = latest[static_cast<size_t>(pipe)];
        CHECK(!source || activation.order.Precedes(*source, true, i, false))
            << "Uniform active-visit wait would complete an independent issue";
      }
    }
    latest[static_cast<size_t>(trace[i].pipe)] = i;
  }
  return plans;
}

ExprPtr Combine(ExprPtr a, ExprPtr b, bool conjunction, const Span& span) {
  if (!a || !b) {
    return a ? a : b;
  }
  if (conjunction) {
    return std::make_shared<And>(a, b, DataType::BOOL, span);
  }
  return std::make_shared<Or>(a, b, DataType::BOOL, span);
}

ExprPtr CasePredicate(const ExactFiniteVecSync& analysis, size_t case_index, const Span& span) {
  const auto& activation = analysis.cases.at(case_index);
  ExprPtr condition;
  if (activation.block) {
    const auto value = std::make_shared<ConstInt>(*activation.block, DataType::INDEX, span);
    condition = std::make_shared<Eq>(analysis.block, value, DataType::BOOL, span);
  }
  for (size_t i = 0; i < analysis.predicates.size(); ++i) {
    auto term = analysis.predicates[i];
    if (!(activation.predicate_mask & (size_t{1} << i))) {
      term = std::make_shared<Not>(term, DataType::BOOL, span);
    }
    condition = Combine(condition, term, true, span);
  }
  return condition;
}

class Export final : public SyncStatementMutator {
 public:
  Export(const ExactFiniteVecSync& analysis, const CutPlans& plans)
      : analysis_(analysis), plans_(plans), names_(analysis.owner) {}

  StmtPtr VisitStmt(const StmtPtr& stmt) override {
    const auto found = plans_.find(stmt.get());
    if (found == plans_.end()) {
      return SyncStatementMutator::VisitStmt(stmt);
    }
    const auto& plan = found->second;
    const auto& span = stmt->span_;
    std::vector<StmtPtr> statements;
    if (plan.visits[1].empty() || plan.visits[0] == plan.visits[1]) {
      Emit(plan.visits[0], plan.destination, span, statements);
    } else {
      INTERNAL_CHECK(plan.loop) << "A repeated synchronization cut requires its original frame";
      std::vector<StmtPtr> first, steady;
      Emit(plan.visits[0], plan.destination, span, first);
      Emit(plan.visits[1], plan.destination, span, steady);
      auto condition = std::make_shared<Eq>(plan.loop->loop_var_, plan.loop->start_, DataType::BOOL, span);
      if (first.empty()) {
        statements.push_back(Guard(std::make_shared<Not>(condition, DataType::BOOL, span), steady, span));
      } else {
        statements.push_back(std::make_shared<IfStmt>(
            condition, SeqStmts::Flatten(first, span),
            steady.empty() ? std::nullopt : std::optional<StmtPtr>(SeqStmts::Flatten(steady, span)),
            std::vector<VarPtr>{}, span));
      }
    }
    statements.push_back(stmt);
    return SeqStmts::Flatten(statements, span);
  }

 private:
  const ExactFiniteVecSync& analysis_;
  const CutPlans& plans_;
  SyncTokenNames names_;

  static StmtPtr Guard(const ExprPtr& condition, const std::vector<StmtPtr>& body, const Span& span) {
    return std::make_shared<IfStmt>(condition, SeqStmts::Flatten(body, span), std::nullopt,
                                    std::vector<VarPtr>{}, span);
  }

  void Emit(const std::map<size_t, PipeSet>& by_mask, PipeType destination, const Span& span,
            std::vector<StmtPtr>& output) {
    std::map<PipeType, std::vector<size_t>> active;
    for (const auto& [mask, pipes] : by_mask) {
      for (auto pipe : pipes) {
        active[pipe].push_back(mask);
      }
    }
    for (const auto& [source, masks] : active) {
      auto& registry = OpRegistry::GetInstance();
      const auto record = registry.Create("sync.record", {}, {{"pipe", static_cast<int>(source)}}, span);
      const auto token = std::make_shared<Var>(names_.Next(), record->GetType(), span);
      const auto wait =
          registry.Create("sync.wait", {token}, {{"dst_pipe", static_cast<int>(destination)}}, span);
      const std::vector<StmtPtr> commands{std::make_shared<AssignStmt>(token, record, span),
                                          std::make_shared<EvalStmt>(wait, span)};
      if (masks.size() == by_mask.size()) {
        output.insert(output.end(), commands.begin(), commands.end());
      } else {
        ExprPtr condition;
        for (auto mask : masks) {
          condition = Combine(condition, CasePredicate(analysis_, mask, span), false, span);
        }
        output.push_back(Guard(condition, commands, span));
      }
    }
  }
};

// A producer's completion fact survives intervening issues on its pipe. The
// bounded traces first check that the source is the latest occurrence of its
// own static cut. A token then carries precisely that fact through the
// original source control; the physical binder independently checks reuse.
using ActivationVisits = FiniteVecActivationVisits;
using Tokens = std::vector<ExprPtr>;

struct Capture {
  PipeType pipe;
  std::vector<ForStmtPtr> frames;
  bool escapes_visit = false;
};

struct CapturedWaits {
  PipeType pipe;
  ForStmtPtr loop;
  bool nested;
  ActivationVisits active;
  std::map<size_t, ActivationVisits> waits;
  std::map<PipeType, ActivationVisits> current;
  std::map<PipeType, ActivationVisits> after;
};

class CapturePlan {
 public:
  std::map<const Stmt*, size_t> records;
  std::vector<Capture> sources;
  std::map<const Stmt*, CapturedWaits> targets;

  explicit CapturePlan(const ExactFiniteVecSync& analysis) {
    for (const auto& activation : analysis.cases) {
      Append(activation, analysis.nested_active_rows, analysis.scalar_scans);
    }
    if (analysis.masked_repeated_region) MakeVisitInvariant(analysis);
    if (analysis.scalar_scans) WidenLocalBarriers(analysis);
  }

 private:
  void MakeVisitInvariant(const ExactFiniteVecSync& analysis) {
    for (auto& [cut, target] : targets) {
      for (auto& [id, selected] : target.waits) {
        for (auto& [activation, visits] : selected) visits = target.active.at(activation);
      }
    }
    for (const auto& activation : analysis.cases) {
      std::vector<std::optional<size_t>> latest(sources.size());
      const FiniteVecActivation key{0, activation.predicate_mask};
      for (size_t i = 0; i < activation.occurrences.size(); ++i) {
        const auto& payload = activation.occurrences[i];
        for (const auto& [id, selected] : targets.at(payload.cut.get()).waits) {
          CHECK_SPAN(
              !selected.count(key) || !latest[id] || activation.order.Precedes(*latest[id], true, i, false),
              payload.cut->span_)
              << "Repeated finite Vec would wait for an independent captured producer";
        }
        if (const auto record = records.find(payload.cut.get()); record != records.end()) {
          latest[record->second] = i;
        }
      }
    }
  }

  // Once a source-prefix wait is at its own pipe, an earlier barrier
  // establishes no fact beyond the prefix already seen by all records on
  // that pipe. Execute it throughout the source cut's visit domain when the
  // next issue already requires that completion, including the final seam.
  void WidenLocalBarriers(const ExactFiniteVecSync& analysis) {
    for (const auto& activation : analysis.cases) {
      const auto& trace = activation.occurrences;
      std::array<std::optional<size_t>, kPipeCount> next;
      for (size_t i = trace.size(); i-- > 0;) {
        const auto& occurrence = trace[i];
        auto& cut = targets.at(occurrence.cut.get());
        auto& issue = next[static_cast<size_t>(occurrence.pipe)];
        if (auto local = cut.after.find(occurrence.pipe);
            local != cut.after.end() && issue && activation.order.Precedes(i, true, *issue, false)) {
          local->second[{0, activation.predicate_mask}].insert(occurrence.visit);
        }
        issue = i;
      }
    }
  }

  void Append(const ExactFiniteVecCase& activation, bool nested_active_rows, bool use_current) {
    const auto& trace = activation.occurrences;
    std::map<const Stmt*, size_t> latest;
    std::array<std::optional<size_t>, kPipeCount> latest_on_pipe;
    std::array<std::vector<size_t>, kPipeCount> issues, observing_targets;
    if (use_current) {
      for (size_t i = 0; i < trace.size(); ++i) issues[static_cast<size_t>(trace[i].pipe)].push_back(i);
      for (const auto& [source, target] : activation.order.demands) {
        observing_targets[static_cast<size_t>(trace[source].pipe)].push_back(target);
      }
    }
    auto edge = activation.order.demands.begin();
    for (size_t i = 0; i < trace.size(); ++i) {
      const auto& target = trace[i];
      const bool nested = nested_active_rows && target.frames.size() > 1;
      auto& recipe =
          targets
              .try_emplace(target.cut.get(), CapturedWaits{target.pipe, target.loop, nested, {}, {}, {}, {}})
              .first->second;
      const auto coordinate = nested ? target.frames.front().second : activation.block.value_or(0);
      const FiniteVecActivation key{coordinate, activation.predicate_mask};
      recipe.active[key].insert(target.visit);
      while (edge != activation.order.demands.end() && edge->second == i) {
        const auto& source = trace[edge->first];
        if (use_current && source.loop && source.loop == target.loop && source.visit + 1 == target.visit) {
          const auto destination = static_cast<size_t>(target.pipe);
          const auto& queue = issues[destination];
          const auto next_issue = std::upper_bound(queue.begin(), queue.end(), edge->first);
          const auto& readers = observing_targets[destination];
          const auto observer = std::upper_bound(readers.begin(), readers.end(), edge->first);
          // Moving a cross-visit wait to the publication removes an entry
          // test. No intervening destination issue can see the wait; a
          // cross-pipe wait must also precede no observer of that queue.
          if (next_issue != queue.end() && *next_issue == i &&
              (source.pipe == target.pipe || observer == readers.end() || *observer >= i)) {
            targets.at(source.cut.get()).after[target.pipe][key].insert(source.visit);
            ++edge;
            continue;
          }
        }
        if (use_current && latest_on_pipe[static_cast<size_t>(source.pipe)] == edge->first) {
          // A consumer can materialize the same producer prefix if no later
          // source payload has issued. Original waits are just before a
          // payload on their destination pipe, so this cut also has no
          // intervening imported waits on that source.
          recipe.current[source.pipe][key].insert(target.visit);
          ++edge;
          continue;
        }
        CHECK_SPAN(latest.at(source.cut.get()) == edge->first, target.cut->span_)
            << "Exact finite demand needs an older occurrence of the same producer cut";
        const auto [id, inserted] = records.try_emplace(source.cut.get(), sources.size());
        if (inserted) {
          std::vector<ForStmtPtr> frames;
          for (const auto& [frame, ordinal] : source.frames) {
            frames.push_back(frame);
          }
          sources.push_back({source.pipe, std::move(frames)});
        }
        auto& capture = sources[id->second];
        capture.escapes_visit |= source.frames != target.frames;
        recipe.waits[id->second][key].insert(target.visit);
        ++edge;
      }
      latest[target.cut.get()] = i;
      latest_on_pipe[static_cast<size_t>(target.pipe)] = i;
    }
    CHECK(sources.size() <= 32) << "Exact finite completion history exceeds its source budget";
  }
};

class CaptureExport {
 public:
  CaptureExport(const ExactFiniteVecSync& analysis, const CapturePlan& plan)
      : analysis_(analysis), plan_(plan), names_(analysis.owner) {
    if (analysis.nested_active_rows) {
      rows_ = RecognizeFiniteVecActiveRows(analysis.owner, analysis.block_bounds);
      INTERNAL_CHECK(rows_) << "Missing original active-row frame";
    }
  }

  StmtPtr Run() {
    const auto& span = analysis_.owner->span_;
    std::vector<StmtPtr> statements;
    Tokens tokens;
    for (const auto& source : plan_.sources) {
      const auto call = Token("sync.completed", source.pipe, span);
      const auto variable = std::make_shared<Var>(names_.Next(), call->GetType(), span);
      statements.push_back(std::make_shared<AssignStmt>(variable, call, span));
      tokens.push_back(variable);
    }
    statements.push_back(Rewrite(analysis_.owner->body_, tokens));
    return SeqStmts::Flatten(statements, span);
  }

 private:
  const ExactFiniteVecSync& analysis_;
  const CapturePlan& plan_;
  SyncTokenNames names_;
  std::optional<FiniteVecActiveRows> rows_;
  size_t guard_budget_ = 1024;

  static CallPtr Token(const char* op, PipeType pipe, const Span& span) {
    return OpRegistry::GetInstance().Create(op, {}, {{"pipe", static_cast<int>(pipe)}}, span);
  }

  static StmtPtr Yield(const StmtPtr& body, const Tokens& facts) {
    const auto seq = As<SeqStmts>(body);
    std::vector<StmtPtr> statements = seq ? seq->stmts_ : std::vector<StmtPtr>{body};
    const auto original = statements.empty() ? nullptr : As<YieldStmt>(statements.back());
    Tokens values = original ? original->value_ : Tokens{};
    if (original) {
      statements.pop_back();
    }
    values.insert(values.end(), facts.begin(), facts.end());
    statements.push_back(std::make_shared<YieldStmt>(values, body->span_));
    return SeqStmts::Flatten(statements, body->span_);
  }

  StmtPtr Rewrite(const StmtPtr& stmt, Tokens& tokens) {
    if (const auto seq = As<SeqStmts>(stmt)) {
      return RewriteSyncSequence(seq, [&](const StmtPtr& child) { return Rewrite(child, tokens); });
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      return RewriteBranch(branch, tokens);
    }
    if (const auto loop = As<ForStmt>(stmt)) {
      return RewriteLoop(loop, tokens);
    }
    return RewriteCut(stmt, tokens);
  }

  StmtPtr RewriteBranch(const IfStmtPtr& branch, Tokens& tokens) {
    auto then_tokens = tokens;
    auto else_tokens = tokens;
    auto then_body = Rewrite(branch->then_body_, then_tokens);
    auto else_body = branch->else_body_;
    if (else_body) {
      else_body = Rewrite(*else_body, else_tokens);
    }
    auto outputs = branch->return_vars_;
    const auto& span = branch->span_;
    Tokens then_yields, else_yields;
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (then_tokens[i] == else_tokens[i]) {
        continue;
      }
      const auto output = std::make_shared<Var>(names_.Next(), tokens[i]->GetType(), span);
      outputs.push_back(output);
      then_yields.push_back(then_tokens[i]);
      else_yields.push_back(else_tokens[i]);
      tokens[i] = output;
    }
    if (!then_yields.empty()) {
      then_body = Yield(then_body, then_yields);
      const auto missing = std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span);
      else_body = Yield(else_body.value_or(missing), else_yields);
    }
    return std::make_shared<IfStmt>(branch->condition_, then_body, else_body, outputs, span,
                                    branch->leading_comments_);
  }

  StmtPtr RewriteLoop(const ForStmtPtr& loop, Tokens& tokens) {
    const auto& span = loop->span_;
    auto inside = tokens;
    auto arguments = loop->iter_args_;
    auto outputs = loop->return_vars_;
    std::vector<size_t> carried;
    for (size_t i = 0; i < tokens.size(); ++i) {
      const auto& source = plan_.sources[i];
      if (!source.escapes_visit ||
          std::find(source.frames.begin(), source.frames.end(), loop) == source.frames.end()) {
        continue;
      }
      const auto iter = std::make_shared<IterArg>(names_.Next(), tokens[i]->GetType(), tokens[i], span);
      const auto output = std::make_shared<Var>(names_.Next(), tokens[i]->GetType(), span);
      arguments.push_back(iter);
      outputs.push_back(output);
      inside[i] = iter;
      tokens[i] = output;
      carried.push_back(i);
    }
    auto rewritten = Rewrite(loop->body_, inside);
    if (!carried.empty()) {
      Tokens yields;
      for (auto id : carried) {
        yields.push_back(inside[id]);
      }
      rewritten = Yield(rewritten, yields);
    }
    return std::make_shared<ForStmt>(loop->loop_var_, loop->start_, loop->stop_, loop->step_, arguments,
                                     rewritten, outputs, span, loop->kind_, loop->attrs_,
                                     loop->leading_comments_, loop->hardware_loop_policy_);
  }

  StmtPtr RewriteCut(const StmtPtr& stmt, Tokens& tokens) {
    const auto found = plan_.targets.find(stmt.get());
    if (found == plan_.targets.end()) {
      return stmt;
    }
    const auto& cut = found->second;
    const auto& span = stmt->span_;
    std::vector<StmtPtr> statements;
    auto emit = [&](const ActivationVisits& selected, const std::vector<StmtPtr>& commands) {
      auto blocks = analysis_.block ? *analysis_.block_bounds : std::pair<int64_t, int64_t>{0, 0};
      ExprPtr selector = analysis_.block;
      if (cut.nested) {
        const auto& outer = rows_->outer;
        const auto offset = std::make_shared<Sub>(outer->loop_var_, outer->start_, DataType::INDEX, span);
        selector = std::make_shared<FloorDiv>(offset, outer->step_, DataType::INDEX, span);
        blocks = {0, rows_->count - 1};
      }
      const auto body = SeqStmts::Flatten(commands, span);
      if (auto guard = FiniteVecActivationGuard(selector, blocks, analysis_.predicates, cut.loop, selected,
                                                cut.active, span, guard_budget_)) {
        statements.push_back(
            std::make_shared<IfStmt>(guard, body, std::nullopt, std::vector<VarPtr>{}, span));
      } else {
        statements.push_back(body);
      }
    };
    auto wait = [&](const ExprPtr& value, PipeType destination) {
      const auto call = OpRegistry::GetInstance().Create("sync.wait", {value},
                                                         {{"dst_pipe", static_cast<int>(destination)}}, span);
      return std::make_shared<EvalStmt>(call, span);
    };
    // Take each current record before applying waits to the current pipe,
    // so even a same-pipe record sees the original issue cut.
    const auto current = [&](PipeType pipe, const ActivationVisits& selected) {
      const auto record = Token("sync.record", pipe, span);
      const auto variable = std::make_shared<Var>(names_.Next(), record->GetType(), span);
      emit(selected, {std::make_shared<AssignStmt>(variable, record, span), wait(variable, cut.pipe)});
    };
    if (const auto local = cut.current.find(cut.pipe); local != cut.current.end()) {
      current(local->first, local->second);
    }
    for (const auto& [pipe, selected] : cut.current) {
      if (pipe != cut.pipe) current(pipe, selected);
    }
    for (const auto& [source, selected] : cut.waits) emit(selected, {wait(tokens[source], cut.pipe)});
    statements.push_back(stmt);
    for (const auto& [destination, selected] : cut.after) {
      const auto record = Token("sync.record", cut.pipe, span);
      const auto variable = std::make_shared<Var>(names_.Next(), record->GetType(), span);
      emit(selected, {std::make_shared<AssignStmt>(variable, record, span), wait(variable, destination)});
    }
    if (const auto record = plan_.records.find(stmt.get()); record != plan_.records.end()) {
      const auto call = Token("sync.record", cut.pipe, span);
      const auto variable = std::make_shared<Var>(names_.Next(), call->GetType(), span);
      statements.push_back(std::make_shared<AssignStmt>(variable, call, span));
      tokens[record->second] = variable;
    }
    return SeqStmts::Flatten(statements, span);
  }
};

FunctionPtr ExportExactFiniteVecSync(const ExactFiniteVecSync& analysis) {
  auto result = MutableCopy(analysis.owner);
  result->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, std::string(kExactFiniteVecPolicy));
  if (analysis.scalar_scans) {
    result->attrs_.emplace_back(kFiniteVecScalarScans, true);
    const CapturePlan captures(analysis);
    result->body_ = CaptureExport(analysis, captures).Run();
    return result;
  }
  if (analysis.nested_active_rows) {
    result->attrs_.emplace_back(kFiniteVecNestedRows, true);
    const CapturePlan captures(analysis);
    result->body_ = CaptureExport(analysis, captures).Run();
    return result;
  }
  if (analysis.masked_repeated_region) {
    result->attrs_.emplace_back(kFiniteVecRepeatedMasks, true);
    const CapturePlan captures(analysis);
    result->body_ = CaptureExport(analysis, captures).Run();
    return result;
  }
  if (analysis.active_visit_prefix) {
    INTERNAL_CHECK(analysis.cases.size() == 1) << "An active visit prefix requires one maximal trace";
    const auto plans = ActiveVisitCuts(analysis.cases.front());
    result->body_ = Export(analysis, plans).VisitStmt(result->body_);
    return result;
  }
  CutPlans plans;
  bool prefixes = true;
  for (size_t mask = 0; mask < analysis.cases.size(); ++mask) {
    if (!AddCaseCuts(analysis.cases[mask], mask, plans)) {
      prefixes = false;
      break;
    }
  }
  if (prefixes) {
    result->body_ = Export(analysis, plans).VisitStmt(result->body_);
  } else {
    const CapturePlan captures(analysis);
    result->body_ = CaptureExport(analysis, captures).Run();
  }
  return result;
}

}  // namespace

FunctionPtr RealizeExactFiniteVecSync(const ExactFiniteVecSync& analysis) {
  auto result = ExportExactFiniteVecSync(analysis);
  RequireFiniteVecGuardScope(result);
  return result;
}

}  // namespace pypto::ir::sync
