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

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/exact_sync_chain.h"
#include "src/ir/transforms/utils/sync_chain_footprint.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {

constexpr int64_t kNoPreviousPipe = -1;
using Variables = std::set<const Var*>;
using ChainCuts = std::map<const Stmt*, ExactStructuredChainCut>;
using PayloadLoops = std::set<const ForStmt*>;

// To overlap every interval in a pipe/access-mode group, the target must
// begin before the smallest end and finish after the largest begin. Keep the
// two original extremal windows as witnesses. They can be disjoint from each
// other, so their intersection would give an unnecessarily strong test.
struct ExtremeWindows {
  SyncChainAccess min_end;
  SyncChainAccess max_begin;
};

using LastEffects = std::map<std::pair<PipeType, bool>, ExtremeWindows>;

// A region transfer replaces its entry history on paths with a payload and
// preserves it on empty paths. Histories are bounded by native pipe count.
struct History {
  LastEffects last;
  bool can_be_empty = true;
};

History AfterPayload(const SyncChainAccess& access) {
  History history;
  history.last.emplace(std::make_pair(access.pipe, access.write), ExtremeWindows{access, access});
  history.can_be_empty = false;
  return history;
}

History Join(History lhs, const History& rhs) {
  for (const auto& [key, bounds] : rhs.last) {
    auto [pos, inserted] = lhs.last.try_emplace(key, bounds);
    if (!inserted) {
      if (bounds.min_end.end < pos->second.min_end.end) {
        pos->second.min_end = bounds.min_end;
      }
      if (bounds.max_begin.begin > pos->second.max_begin.begin) {
        pos->second.max_begin = bounds.max_begin;
      }
    }
  }
  lhs.can_be_empty = lhs.can_be_empty || rhs.can_be_empty;
  return lhs;
}

History Exit(const History& region, const History& entry) {
  if (!region.can_be_empty) {
    return region;
  }
  return Join(entry, {region.last, false});
}

bool IsIndex(const ExprPtr& expression) {
  const auto type = As<ScalarType>(expression->GetType());
  return type && type->dtype_ == DataType::INDEX;
}

class ChainAnalysis {
 public:
  ChainAnalysis(const FunctionPtr& owner, const std::string& target) : footprints_(owner, target) {
    Bind(owner->params_);
    QualifyRegion(owner->body_, owner->return_types_.size(), true);
    AnalyzeCuts(owner->body_, {});
    CHECK(!cuts.empty()) << "Structured Vec chain requires at least one payload";
  }

  ChainCuts cuts;
  PayloadLoops payload_loops;
  std::vector<ExactStructuredChainAdjacency> adjacencies;

 private:
  SyncChainFootprints footprints_;
  Variables definitions_;
  std::map<const Var*, size_t> scope_;
  std::map<const Expr*, const Var*> readiness_;
  std::vector<const Var*> scope_stack_;
  std::map<const ForStmt*, History> loop_exits_;
  std::map<const Stmt*, SyncChainAccess> payloads_;

  template <typename VarLike>
  void Bind(const std::vector<VarLike>& values) {
    for (const auto& value : values) {
      Bind(value.get());
    }
  }

  void Bind(const Var* value) {
    CHECK(value && definitions_.insert(value).second)
        << "Structured Vec chain requires unique original SSA definitions";
    scope_.emplace(value, scope_stack_.size());
    scope_stack_.push_back(value);
  }

  void EndScope(size_t base) {
    while (scope_stack_.size() > base) {
      scope_.erase(scope_stack_.back());
      scope_stack_.pop_back();
    }
  }

  // Within the original lexical traversal, bindings leave in reverse order
  // and each SSA definition is bound only once. The last-bound input is
  // therefore a lifetime witness for every input to a proven expression.
  void RequireReady(const ExprPtr& expression) {
    std::vector<std::pair<ExprPtr, bool>> pending{{expression, false}};
    while (!pending.empty()) {
      auto [node, expanded] = std::move(pending.back());
      pending.pop_back();
      CHECK(node) << "Synchronization: missing expression";
      const auto known = readiness_.find(node.get());
      if (known != readiness_.end()) {
        CHECK_SPAN(!known->second || scope_.count(known->second), node->span_)
            << "Synchronization: scalar or descriptor use lacks a ready definition";
      } else if (const auto var = AsVarLike(node)) {
        CHECK_SPAN(scope_.count(var.get()), node->span_)
            << "Synchronization: scalar or descriptor use lacks a ready definition";
        readiness_.emplace(node.get(), var.get());
      } else if (!expanded) {
        pending.emplace_back(node, true);
        VisitSyncScalarOperands(node, [&](const ExprPtr& child) { pending.emplace_back(child, false); });
      } else {
        const Var* latest = nullptr;
        VisitSyncScalarOperands(node, [&](const ExprPtr& child) {
          const auto witness = readiness_.at(child.get());
          if (witness && (!latest || scope_.at(latest) < scope_.at(witness))) latest = witness;
        });
        readiness_.emplace(node.get(), latest);
      }
    }
  }

  using Values = std::vector<ExprPtr>;

  void QualifyTerminator(const StmtPtr& stmt, size_t arity, bool root) {
    const Values* values = nullptr;
    if (root) {
      if (const auto ret = As<ReturnStmt>(stmt)) {
        values = &ret->value_;
      }
    } else if (const auto yield = As<YieldStmt>(stmt)) {
      values = &yield->value_;
    }
    CHECK(values && values->size() == arity)
        << "Structured Vec chain needs an original terminal of matching arity";
    for (const auto& value : *values) {
      RequireReady(value);
    }
  }

  History QualifyRegion(const StmtPtr& body, size_t arity, bool root = false) {
    const auto base = scope_stack_.size();
    const auto seq = As<SeqStmts>(body);
    const auto statements = seq ? seq->stmts_ : std::vector<StmtPtr>{body};
    History result;
    bool has_terminator = false;
    for (const auto& stmt : statements) {
      CHECK(!has_terminator) << "Structured Vec chain requires a final yield or return";
      has_terminator = As<YieldStmt>(stmt) || As<ReturnStmt>(stmt);
      if (has_terminator) {
        QualifyTerminator(stmt, arity, root);
      } else {
        result = Exit(Qualify(stmt), result);
      }
    }
    CHECK(has_terminator || arity == 0) << "Structured Vec chain has an unterminated result region";
    EndScope(base);
    return result;
  }

  History Qualify(const StmtPtr& stmt) {
    if (const auto branch = As<IfStmt>(stmt)) {
      RequireReady(branch->condition_);
      const auto arity = branch->return_vars_.size();
      CHECK(branch->else_body_ || arity == 0) << "Structured Vec chain needs both result arms";
      const auto taken = QualifyRegion(branch->then_body_, arity);
      const auto skipped = branch->else_body_ ? QualifyRegion(*branch->else_body_, arity) : History{};
      Bind(branch->return_vars_);
      return Join(taken, skipped);
    }
    if (const auto loop = As<ForStmt>(stmt)) {
      return QualifyLoop(loop);
    }
    if (const auto assign = As<AssignStmt>(stmt)) {
      const auto effect = QualifyExpression(stmt, assign->value_);
      Bind(assign->var_.get());
      return effect;
    }
    const auto eval = As<EvalStmt>(stmt);
    CHECK(eval && As<Call>(eval->expr_))
        << "Structured Vec chain requires sequential payload and control statements";
    return QualifyExpression(stmt, eval->expr_);
  }

  History QualifyLoop(const ForStmtPtr& loop) {
    const auto step = As<ConstInt>(loop->step_);
    const auto arity = loop->iter_args_.size();
    CHECK(loop->kind_ == ForKind::Sequential && loop->hardware_loop_policy_ == HardwareLoopPolicy::Auto &&
          arity == loop->return_vars_.size() && step && step->value_ > 0 && IsIndex(loop->loop_var_) &&
          IsIndex(loop->start_) && IsIndex(loop->stop_) && IsIndex(loop->step_))
        << "Structured Vec chain requires a forward sequential INDEX loop";
    RequireReady(loop->start_);
    RequireReady(loop->stop_);
    for (const auto& iter_arg : loop->iter_args_) {
      RequireReady(iter_arg->initValue_);
    }
    const auto base = scope_stack_.size();
    Bind(loop->loop_var_.get());
    Bind(loop->iter_args_);
    auto output = QualifyRegion(loop->body_, arity);
    EndScope(base);
    Bind(loop->return_vars_);
    loop_exits_.emplace(loop.get(), output);
    if (!output.last.empty()) {
      payload_loops.insert(loop.get());
    }
    // Admit the zero-trip edge even when scalar bounds would rule it out.
    output.can_be_empty = true;
    return output;
  }

  History QualifyExpression(const StmtPtr& stmt, const ExprPtr& value) {
    const auto call = As<Call>(value);
    if (!call) {
      RequireReady(value);
      return {};
    }
    for (const auto& arg : call->args_) {
      RequireReady(arg);
    }
    const auto access = footprints_.Lookup(stmt, call);
    if (!access) {
      return {};
    }
    CHECK(payloads_.emplace(stmt.get(), *access).second)
        << "Structured Vec chain requires uniquely anchored payload statements";
    return AfterPayload(*access);
  }

  History AnalyzeCuts(const StmtPtr& stmt, const History& input) {
    if (const auto seq = As<SeqStmts>(stmt)) {
      auto history = input;
      for (const auto& child : seq->stmts_) {
        history = AnalyzeCuts(child, history);
      }
      return history;
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      const auto taken = AnalyzeCuts(branch->then_body_, input);
      const auto skipped = branch->else_body_ ? AnalyzeCuts(*branch->else_body_, input) : input;
      return Join(taken, skipped);
    }
    if (const auto loop = As<ForStmt>(stmt)) {
      // On every iteration the last payload comes either from the original
      // entry or from the end of some earlier nonempty visit. Empty visits
      // preserve either value. This closed set includes the backedge without
      // expanding trips or iterating over possible values of branch guards.
      const auto end = Join(input, {loop_exits_.at(loop.get()).last, false});
      AnalyzeCuts(loop->body_, end);
      return end;
    }
    const auto it = payloads_.find(stmt.get());
    if (it == payloads_.end()) {
      return input;
    }
    ProveIncoming(stmt, input, it->second);
    return AfterPayload(it->second);
  }

  void ProveIncoming(const StmtPtr& stmt, const History& input, const SyncChainAccess& target) {
    ExactStructuredChainCut cut{target.pipe, {}, input.can_be_empty};
    for (const auto& [key, bounds] : input.last) {
      ProveWitness(stmt, bounds.min_end, target);
      if (bounds.min_end.begin != bounds.max_begin.begin || bounds.min_end.end != bounds.max_begin.end) {
        ProveWitness(stmt, bounds.max_begin, target);
      }
      cut.source_pipes.insert(key.first);
    }
    cuts.emplace(stmt.get(), std::move(cut));
  }

  void ProveWitness(const StmtPtr& stmt, const SyncChainAccess& source, const SyncChainAccess& target) {
    const auto begin = std::max(source.begin, target.begin);
    const auto end = std::min(source.end, target.end);
    CHECK_SPAN(begin < end && (source.write || target.write), stmt->span_)
        << "Consecutive payloads do not have a mandatory local storage conflict";
    // The footprint provider qualifies the target's serialized scalar
    // implementation. Other same-pipe completion requires a distinct proof.
    CHECK_SPAN(source.pipe != target.pipe || source.pipe == PipeType::S, stmt->span_)
        << "Structured Vec chain cannot establish native same-pipe completion";
    adjacencies.push_back(
        {stmt, source.pipe, target.pipe, {source.begin, source.end}, {begin, end}, source.write});
  }
};

ExprPtr PipeConstant(int64_t value, const Span& span) {
  return std::make_shared<ConstInt>(value, DataType::INDEX, span);
}

bool SameHistory(const ExprPtr& a, const ExprPtr& b) {
  const auto ca = As<ConstInt>(a), cb = As<ConstInt>(b);
  return a == b || (ca && cb && ca->value_ == cb->value_);
}

StmtPtr AppendHistoryYield(const StmtPtr& body, const ExprPtr& history, const Span& span) {
  const auto seq = As<SeqStmts>(body);
  auto stmts = seq ? seq->stmts_ : std::vector<StmtPtr>{body};
  if (!stmts.empty()) {
    if (const auto yield = As<YieldStmt>(stmts.back())) {
      auto values = yield->value_;
      values.push_back(history);
      stmts.back() = std::make_shared<YieldStmt>(std::move(values), yield->span_, yield->leading_comments_);
      return std::make_shared<SeqStmts>(std::move(stmts), span);
    }
  }
  stmts.push_back(std::make_shared<YieldStmt>(std::vector<ExprPtr>{history}, span));
  return std::make_shared<SeqStmts>(std::move(stmts), span);
}

struct Rewritten {
  StmtPtr statement;
  ExprPtr history;
};

class ChainExport {
 public:
  ChainExport(const FunctionPtr& owner, const ChainCuts& cuts, const PayloadLoops& payload_loops)
      : cuts_(cuts), payload_loops_(payload_loops), names_(owner) {}

  Rewritten Rewrite(const StmtPtr& statement, const ExprPtr& history) {
    if (const auto seq = As<SeqStmts>(statement)) {
      std::vector<StmtPtr> stmts;
      auto current = history;
      for (const auto& child : seq->stmts_) {
        auto next = Rewrite(child, current);
        stmts.push_back(std::move(next.statement));
        current = std::move(next.history);
      }
      return {SeqStmts::Flatten(stmts, seq->span_), current};
    }
    if (const auto branch = As<IfStmt>(statement)) {
      return RewriteIf(branch, history);
    }
    if (const auto loop = As<ForStmt>(statement); loop && payload_loops_.count(loop.get())) {
      return RewriteLoop(loop, history);
    }
    const auto cut = cuts_.find(statement.get());
    return cut == cuts_.end() ? Rewritten{statement, history} : RewriteCut(statement, history, cut->second);
  }

 private:
  const ChainCuts& cuts_;
  const PayloadLoops& payload_loops_;
  SyncTokenNames names_;
  const TypePtr history_type_ = std::make_shared<ScalarType>(DataType::INDEX);

  Rewritten RewriteIf(const IfStmtPtr& branch, const ExprPtr& history) {
    auto taken = Rewrite(branch->then_body_, history);
    std::optional<StmtPtr> skipped_body;
    auto skipped_history = history;
    if (branch->else_body_) {
      auto skipped = Rewrite(*branch->else_body_, history);
      skipped_body = std::move(skipped.statement);
      skipped_history = std::move(skipped.history);
    }
    auto results = branch->return_vars_;
    const auto& span = branch->span_;
    if (!SameHistory(taken.history, skipped_history)) {
      const auto result = std::make_shared<Var>(names_.Next("sync_history_"), history_type_, span);
      results.push_back(result);
      taken.statement = AppendHistoryYield(taken.statement, taken.history, span);
      skipped_body =
          AppendHistoryYield(skipped_body.value_or(std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span)),
                             skipped_history, span);
      taken.history = result;
    }
    return {std::make_shared<IfStmt>(branch->condition_, taken.statement, skipped_body, std::move(results),
                                     span, branch->leading_comments_),
            taken.history};
  }

  Rewritten RewriteLoop(const ForStmtPtr& loop, const ExprPtr& history) {
    const auto& span = loop->span_;
    const auto iter = std::make_shared<IterArg>(names_.Next("sync_history_"), history_type_, history, span);
    const auto result = std::make_shared<Var>(names_.Next("sync_history_"), history_type_, span);
    auto arguments = loop->iter_args_;
    auto results = loop->return_vars_;
    arguments.push_back(iter);
    results.push_back(result);
    const auto body = Rewrite(loop->body_, iter);
    const auto with_yield = AppendHistoryYield(body.statement, body.history, span);
    return {std::make_shared<ForStmt>(loop->loop_var_, loop->start_, loop->stop_, loop->step_,
                                      std::move(arguments), with_yield, std::move(results), span, loop->kind_,
                                      loop->attrs_, loop->leading_comments_, loop->hardware_loop_policy_),
            result};
  }

  Rewritten RewriteCut(const StmtPtr& payload, const ExprPtr& history, const ExactStructuredChainCut& cut) {
    const auto& span = payload->span_;
    auto transfer = TransferAtCut(history, cut, span);
    const auto issue = transfer ? SeqStmts::Flatten({transfer, payload}, span) : payload;
    return {issue, PipeConstant(cut.target_pipe, span)};
  }

  StmtPtr TransferAtCut(const ExprPtr& history, const ExactStructuredChainCut& cut, const Span& span) {
    if (const auto known = As<ConstInt>(history)) {
      for (const auto source : cut.source_pipes) {
        if (source != cut.target_pipe && source == known->value_) {
          return MakePair(source, cut.target_pipe, span);
        }
      }
      return nullptr;
    }
    std::optional<StmtPtr> choice;
    // When every admitted history needs a crossing, the final alternative is
    // unconditional within the remaining arm. The startup and native scalar
    // paths otherwise fall through without publishing an event.
    const bool exhaustive = !cut.can_start && !cut.source_pipes.count(cut.target_pipe);
    for (auto it = cut.source_pipes.rbegin(); it != cut.source_pipes.rend(); ++it) {
      const auto source = *it;
      if (source != cut.target_pipe) {
        auto pair = MakePair(source, cut.target_pipe, span);
        if (choice || !exhaustive) {
          const auto guard = std::make_shared<Eq>(history, PipeConstant(source, span), DataType::BOOL, span);
          pair = std::make_shared<IfStmt>(guard, pair, choice, std::vector<VarPtr>{}, span);
        }
        choice = std::move(pair);
      }
    }
    return choice.value_or(nullptr);
  }

  StmtPtr MakePair(PipeType source, PipeType target, const Span& span) {
    auto& registry = OpRegistry::GetInstance();
    const auto type = std::make_shared<SyncTokenType>(source);
    const auto token = std::make_shared<Var>(names_.Next(), type, span);
    const auto record = registry.Create("sync.record", {}, {{"pipe", static_cast<int>(source)}}, span);
    const auto wait = registry.Create("sync.wait", {token}, {{"dst_pipe", static_cast<int>(target)}}, span);
    return SeqStmts::Flatten(
        {std::make_shared<AssignStmt>(token, record, span), std::make_shared<EvalStmt>(wait, span)}, span);
  }
};

}  // namespace

ExactStructuredSyncChain AnalyzeExactStructuredSyncChain(const FunctionPtr& function,
                                                         const std::string& target) {
  auto qualified = ChainAnalysis(function, target);
  ExactStructuredSyncChain analysis;
  analysis.owner_ = function;
  analysis.adjacencies_ = std::move(qualified.adjacencies);
  analysis.cuts_ = std::move(qualified.cuts);
  analysis.payload_loops_ = std::move(qualified.payload_loops);
  return analysis;
}

FunctionPtr RealizeExactStructuredSyncChain(const ExactStructuredSyncChain& analysis) {
  auto result = MutableCopy(analysis.owner_);
  const auto initial = PipeConstant(kNoPreviousPipe, result->span_);
  result->body_ = ChainExport(analysis.owner_, analysis.cuts_, analysis.payload_loops_)
                      .Rewrite(result->body_, initial)
                      .statement;
  result->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, std::string(kExactStructuredChainPolicy));
  return result;
}

}  // namespace pypto::ir::sync
