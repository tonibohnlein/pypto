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
// Recognize the actual lag-one SSA transport before allocating directional
// events. The proof is independent of the accesses that selected the tokens.
#include "src/ir/transforms/utils/rotating_prefix_sync.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
#include <set>
#include <utility>

#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/sync.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/rotating_prefix_syntax.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {
namespace {

using rotating_prefix::kRecord;
using rotating_prefix::kWait;
using rotating_prefix::NextVisit;
using rotating_prefix::Statements;
using rotating_prefix::SyncCall;
using rotating_prefix::SyncPipe;
using rotating_prefix::UnitSequentialLoop;

using rotating_prefix::FirstVisit;

// A forward ID alternates between two phases. At a reuse, the previous
// wait on that ID was issued in an earlier visit. A reverse record in
// the publishing sequence therefore captures that consuming wait on its
// FIFO; the matched reverse wait gates the new publication. The same
// proof applies at an enclosing loop's next initialization.
std::optional<RotatingPrefixRearm> ReverseBefore(const std::vector<StmtPtr>& sequence, size_t end,
                                                 PipeType source, PipeType destination) {
  for (size_t i = end; i > 1; --i) {
    const auto record = SyncCall(sequence[i - 2], kRecord);
    const auto wait = SyncCall(sequence[i - 1], kWait);
    if (record && wait && wait->args_.size() == 1 &&
        wait->args_.front() == As<AssignStmt>(sequence[i - 2])->var_ &&
        SyncPipe(record, "pipe") == destination && SyncPipe(wait, "dst_pipe") == source) {
      return RotatingPrefixRearm{sequence[i - 2], sequence[i - 1], destination, source};
    }
  }
  return std::nullopt;
}

struct RecordSite {
  StmtPtr record;
  StmtPtr anchor;
  PipeType source;
  size_t position;
};

std::optional<RecordSite> FindRecord(const std::vector<StmtPtr>& sequence, size_t limit,
                                     const ExprPtr& token) {
  for (size_t i = 1; i < limit; ++i) {
    const auto assignment = As<AssignStmt>(sequence[i]);
    if (!assignment || assignment->var_ != token) {
      continue;
    }
    const auto record = SyncCall(assignment, kRecord);
    const auto anchor = transform_utils::GetCallFromStmt(sequence[i - 1]);
    if (!record || !anchor || GetLogicalSyncKind(anchor->op_) != LogicalSyncKind::None) {
      return std::nullopt;
    }
    return RecordSite{assignment, sequence[i - 1], SyncPipe(record, "pipe"), i};
  }
  return std::nullopt;
}

class SimplifyTransport : public SyncStatementMutator {
 public:
  std::set<const Stmt*> erase;
  ForStmtPtr loop;
  IfStmtPtr next;
  YieldStmtPtr loop_yield, next_yield;
  StmtPtr VisitStmt(const StmtPtr& statement) override {
    if (erase.count(statement.get())) {
      return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, statement->span_);
    }
    return SyncStatementMutator::VisitStmt(statement);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& statement) override {
    if (loop != statement) {
      return SyncStatementMutator::VisitStmt_(statement);
    }
    auto stripped = std::make_shared<ForStmt>(*statement);
    stripped->iter_args_.clear();
    stripped->return_vars_.clear();
    stripped->body_ = VisitStmt(statement->body_);
    return stripped;
  }

  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    if (next != branch) {
      return SyncStatementMutator::VisitStmt_(branch);
    }
    auto stripped = std::make_shared<IfStmt>(*branch);
    stripped->return_vars_.clear();
    stripped->then_body_ = VisitStmt(branch->then_body_);
    stripped->else_body_.reset();
    return stripped;
  }

  StmtPtr VisitStmt_(const YieldStmtPtr& statement) override {
    if (statement != loop_yield && statement != next_yield) {
      return statement;
    }
    return std::make_shared<YieldStmt>(std::vector<ExprPtr>{}, statement->span_);
  }
};

IfStmtPtr NextBranch(const std::vector<StmtPtr>& body, const YieldStmtPtr& yield) {
  for (const auto& statement : body) {
    if (const auto branch = As<IfStmt>(statement)) {
      if (branch->return_vars_.empty() || branch->return_vars_.size() != yield->value_.size()) {
        continue;
      }
      if (std::equal(branch->return_vars_.begin(), branch->return_vars_.end(), yield->value_.begin())) {
        return branch;
      }
    }
  }
  return nullptr;
}

bool CompletedArm(const StmtPtr& arm, size_t streams) {
  const auto body = Statements(arm);
  if (body.size() != streams + 1) {
    return false;
  }
  const auto yield = As<YieldStmt>(body.back());
  if (!yield || yield->value_.size() != streams) {
    return false;
  }
  for (size_t i = 0; i < streams; ++i) {
    const auto assignment = As<AssignStmt>(body[i]);
    if (!assignment || assignment->var_ != yield->value_[i]) {
      return false;
    }
    if (!SyncCall(assignment, LogicalSyncKind::Completed)) {
      return false;
    }
  }
  return true;
}

struct WaitSite {
  StmtPtr guard;
  StmtPtr anchor;
  PipeType destination;
};

std::optional<WaitSite> FindFirstWait(const ForStmtPtr& loop, const IterArgPtr& token) {
  const auto body = Statements(loop->body_);
  for (size_t i = 0; i + 1 < body.size(); ++i) {
    const auto branch = As<IfStmt>(body[i]);
    if (!branch || !FirstVisit(branch, loop)) {
      continue;
    }
    const auto guarded = Statements(branch->then_body_);
    if (guarded.size() != 1) {
      continue;
    }
    const auto wait = SyncCall(guarded.front(), kWait);
    const auto anchor = transform_utils::GetCallFromStmt(body[i + 1]);
    if (wait && wait->args_.size() == 1 && wait->args_.front() == token && anchor &&
        GetLogicalSyncKind(anchor->op_) == LogicalSyncKind::None) {
      return WaitSite{branch, body[i + 1], SyncPipe(wait, "dst_pipe")};
    }
  }
  return std::nullopt;
}

class FindTransport : public IRVisitor {
 public:
  SimplifyTransport strip;
  std::optional<ClosedRotatingPrefixes> prefixes;
  std::set<const Var*> transported;

 protected:
  void VisitExpr(const ExprPtr&) override {}
  void VisitStmt_(const SeqStmtsPtr& sequence) override {
    for (size_t i = 0; i < sequence->stmts_.size() && !prefixes; ++i) {
      const auto& statement = sequence->stmts_[i];
      const auto loop = As<ForStmt>(statement);
      if (loop && !loop->iter_args_.empty()) {
        prefixes = Parse(loop, sequence->stmts_, i);
      }
      if (!prefixes) {
        VisitStmt(statement);
      }
    }
  }

 private:
  std::optional<ClosedRotatingPrefixes> Parse(const ForStmtPtr& loop, const std::vector<StmtPtr>& outer,
                                              size_t position) {
    const auto body = Statements(loop->body_);
    const size_t count = loop->iter_args_.size();
    if (!UnitSequentialLoop(loop) || count > 4 || body.empty() || loop->return_vars_.size() != count) {
      return std::nullopt;
    }
    const auto yield = As<YieldStmt>(body.back());
    const auto branch = yield ? NextBranch(body, yield) : nullptr;
    if (!branch || branch->return_vars_.size() != count || !branch->else_body_) {
      return std::nullopt;
    }
    if (!NextVisit(branch, loop, body) || !CompletedArm(*branch->else_body_, count)) {
      return std::nullopt;
    }
    const auto produces = Statements(branch->then_body_);
    const auto backedge = produces.empty() ? nullptr : As<YieldStmt>(produces.back());
    if (!backedge || backedge->value_.size() != count) {
      return std::nullopt;
    }

    // The positive first-use loop runs once per source visit. Its wait
    // must follow the publishing branch, and executes at its first IV.
    ForStmtPtr first_use;
    const auto prefetch = std::find(body.begin(), body.end(), branch);
    for (auto it = std::next(prefetch); it != body.end(); ++it) {
      const auto inner = As<ForStmt>(*it);
      if (inner && UnitSequentialLoop(inner)) {
        first_use = inner;
        break;
      }
    }
    if (!first_use) {
      return std::nullopt;
    }
    ClosedRotatingPrefixes candidate{nullptr, loop, first_use, {}, {}};
    std::set<const Stmt*> matched;
    std::set<const Stmt*> anchors;
    std::set<const Var*> variables;
    const auto completed_arm = Statements(*branch->else_body_);
    const auto completed_yield = As<YieldStmt>(completed_arm.back());
    for (size_t i = 0; i < count; ++i) {
      const auto& carry = loop->iter_args_[i];
      if (!As<SyncTokenType>(carry->GetType())) {
        return std::nullopt;
      }
      const auto seed = FindRecord(outer, position, carry->initValue_);
      const auto next = FindRecord(produces, produces.size() - 1, backedge->value_[i]);
      const auto wait = FindFirstWait(first_use, carry);
      if (!seed || !next || !wait || seed->source != next->source || seed->source == wait->destination) {
        return std::nullopt;
      }
      const auto initial_rearm = ReverseBefore(outer, seed->position, seed->source, wait->destination);
      const auto next_rearm = ReverseBefore(produces, next->position, next->source, wait->destination);
      if (!initial_rearm || !next_rearm) {
        return std::nullopt;
      }
      if (i == 0) {
        candidate.rearms = {*initial_rearm, *next_rearm};
      } else if (initial_rearm->record != candidate.rearms[0].record ||
                 next_rearm->record != candidate.rearms[1].record) {
        return std::nullopt;
      }
      variables.insert(carry.get());
      variables.insert(As<AssignStmt>(seed->record)->var_.get());
      variables.insert(As<AssignStmt>(next->record)->var_.get());
      variables.insert(As<Var>(completed_yield->value_[i]).get());
      variables.insert(branch->return_vars_[i].get());
      variables.insert(loop->return_vars_[i].get());
      anchors.insert(seed->anchor.get());
      anchors.insert(next->anchor.get());
      anchors.insert(wait->anchor.get());
      matched.insert(seed->record.get());
      matched.insert(next->record.get());
      matched.insert(wait->guard.get());
      candidate.streams.push_back(
          {seed->source, wait->destination, seed->anchor, next->anchor, wait->anchor});
    }
    if (matched.size() != 3 * count || anchors.size() != 3 * count || variables.size() != 6 * count) {
      return std::nullopt;
    }
    transported = std::move(variables);
    strip.erase = std::move(matched);
    strip.loop = loop;
    strip.next = branch;
    strip.loop_yield = yield;
    strip.next_yield = backedge;
    return candidate;
  }
};

class TransportControl : public IRVisitor {
 public:
  explicit TransportControl(const FunctionPtr& function) {
    const auto body = Statements(function->body_);
    if (!body.empty()) {
      terminal_return_ = As<ReturnStmt>(body.back());
    }
  }

  bool closed = true;

 protected:
  void VisitExpr(const ExprPtr&) override {}
  void VisitStmt_(const ReturnStmtPtr& statement) override { closed &= statement == terminal_return_; }
  void VisitStmt_(const BreakStmtPtr&) override { closed = false; }
  void VisitStmt_(const ContinueStmtPtr&) override { closed = false; }
  void VisitStmt_(const SeqStmtsPtr& statement) override {
    for (size_t i = 0; i < statement->stmts_.size(); ++i) {
      const auto& child = statement->stmts_[i];
      if (i + 1 < statement->stmts_.size() && As<YieldStmt>(child)) {
        closed = false;
      }
      VisitStmt(child);
    }
  }

 private:
  ReturnStmtPtr terminal_return_;
};

class EscapingTransportUses : public IRVisitor {
 public:
  explicit EscapingTransportUses(const std::set<const Var*>& captured) : captured_(captured) {}
  bool found = false;

  void VisitExpr(const ExprPtr& expression) override {
    if (!expression || found) {
      return;
    }
    const auto variable = AsVarLike(expression);
    found = variable && captured_.count(variable.get()) != 0;
    if (!found) {
      IRVisitor::VisitExpr(expression);
    }
  }

 private:
  const std::set<const Var*>& captured_;
};

class Materialize : public SyncStatementMutator {
 public:
  Materialize(const ClosedRotatingPrefixes& carry, FunctionType function_type)
      : carry_(carry), core_(function_type == FunctionType::AIC ? "aic" : "aiv") {}
  size_t sets = 0;
  size_t waits = 0;
  std::set<const Stmt*> anchors;

  StmtPtr VisitStmt(const StmtPtr& statement) override {
    for (size_t i = 0; i < carry_.rearms.size(); ++i) {
      const auto& rearm = carry_.rearms[i];
      const bool publish = statement == rearm.record;
      const bool consume = statement == rearm.wait;
      if (!publish && !consume) {
        continue;
      }
      MarkAnchor(statement);
      return i == 0 ? Command(rearm, 0, publish, statement->span_)
                    : Alternating(rearm, publish, /*next_phase=*/false, statement->span_);
    }
    auto result = SyncStatementMutator::VisitStmt(statement);
    for (const auto& stream : carry_.streams) {
      if (statement == stream.initial_producer) {
        MarkAnchor(statement);
        return SeqStmts::Flatten({result, Command(stream, 0, true, statement->span_)}, statement->span_);
      }
      if (statement == stream.next_producer) {
        MarkAnchor(statement);
        return SeqStmts::Flatten({result, Alternating(stream, true, /*next_phase=*/true, statement->span_)},
                                 statement->span_);
      }
      if (statement == stream.consumer) {
        MarkAnchor(statement);
        const auto& frame = carry_.first_use;
        const auto first = MakeEq(frame->loop_var_, frame->start_, statement->span_);
        const auto guarded = std::make_shared<IfStmt>(
            first, Alternating(stream, false, /*next_phase=*/false, statement->span_), std::nullopt,
            std::vector<VarPtr>{}, statement->span_);
        return SeqStmts::Flatten({guarded, result}, statement->span_);
      }
    }
    return result;
  }

 private:
  void MarkAnchor(const StmtPtr& statement) {
    INTERNAL_CHECK(anchors.insert(statement.get()).second) << "Rotating event cut was emitted twice";
  }

  template <typename Transaction>
  StmtPtr Command(const Transaction& stream, size_t phase, bool publish, const Span& span) {
    if (publish) {
      ++sets;
    } else {
      ++waits;
    }
    const auto call = OpRegistry::GetInstance().Create(publish ? "system.set_flag" : "system.wait_flag", {},
                                                       {{"src_pipe", static_cast<int>(stream.source)},
                                                        {"dst_pipe", static_cast<int>(stream.destination)},
                                                        {"event_id", stream.ids[phase]},
                                                        {"core_type", core_}},
                                                       span);
    return std::make_shared<EvalStmt>(call, span);
  }

  template <typename Transaction>
  StmtPtr Alternating(const Transaction& stream, bool publish, bool next_phase, const Span& span) {
    const auto two = std::make_shared<ConstInt>(2, DataType::INDEX, span);
    const auto phase = MakeFloorMod(carry_.visits->loop_var_, two, span);
    const auto even = MakeEq(phase, carry_.visits->start_, span);
    const size_t yes = next_phase ? 1 : 0;
    const auto when_even = Command(stream, yes, publish, span);
    const auto when_odd = Command(stream, 1 - yes, publish, span);
    return std::make_shared<IfStmt>(even, when_even, when_odd, std::vector<VarPtr>{}, span);
  }

  const ClosedRotatingPrefixes& carry_;
  std::string core_;
};
}  // namespace

std::optional<ClosedRotatingPrefixes> ParseClosedRotatingPrefixes(const FunctionPtr& function) {
  FindTransport finder;
  finder.VisitFunction(function);
  if (!finder.prefixes) {
    return std::nullopt;
  }
  TransportControl control(function);
  control.VisitFunction(function);
  CHECK(control.closed) << "Abrupt control can skip a consuming rotating prefix wait";
  auto stripped = std::make_shared<Function>(*function);
  stripped->body_ = finder.strip.VisitStmt(function->body_);
  EscapingTransportUses escapes(finder.transported);
  escapes.VisitFunction(stripped);
  CHECK(!escapes.found) << "Additional or escaping rotating completion use";
  CheckLogicalSync(stripped);
  finder.prefixes->stripped = stripped;
  return std::move(finder.prefixes);
}

EmittedRotatingPrefixes EmitClosedRotatingPrefixes(const FunctionPtr& physical,
                                                   const ClosedRotatingPrefixes& prefixes) {
  auto result = std::make_shared<Function>(*physical);
  Materialize emit(prefixes, physical->func_type_);
  result->body_ = emit.VisitStmt(physical->body_);
  INTERNAL_CHECK(emit.anchors.size() == 3 * prefixes.streams.size() + 2 * prefixes.rearms.size())
      << "Rotating event cut disappeared during closed-prefix realization";
  return {std::move(result), emit.sets, emit.waits};
}
}  // namespace pypto::ir::sync
