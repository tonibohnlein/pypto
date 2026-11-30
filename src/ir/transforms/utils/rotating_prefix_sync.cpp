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
#include <map>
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

using rotating_prefix::kMaxFixedReaderPhases;
using rotating_prefix::kRecord;
using rotating_prefix::kWait;
using rotating_prefix::NextVisit;
using rotating_prefix::Statements;
using rotating_prefix::SyncCall;
using rotating_prefix::SyncPipe;
using rotating_prefix::UnitSequentialLoop;

using rotating_prefix::FirstVisit;

std::optional<RotatingPrefixRearm> RearmAt(const std::vector<StmtPtr>& sequence, size_t at, PipeType source,
                                           PipeType destination) {
  if (at + 1 >= sequence.size()) {
    return std::nullopt;
  }
  const auto record = SyncCall(sequence[at], kRecord);
  const auto wait = SyncCall(sequence[at + 1], kWait);
  if (record && wait && wait->args_.size() == 1 &&
      wait->args_.front() == As<AssignStmt>(sequence[at])->var_ && SyncPipe(record, "pipe") == source &&
      SyncPipe(wait, "dst_pipe") == destination) {
    return RotatingPrefixRearm{sequence[at], sequence[at + 1], source, destination};
  }
  return std::nullopt;
}

// A forward ID alternates between two phases. At a reuse, the previous
// wait on that ID was issued in an earlier visit. A reverse record in
// the publishing sequence therefore captures that consuming wait on its
// FIFO; the matched reverse wait gates the new publication. The same
// proof applies at an enclosing loop's next initialization.
std::optional<RotatingPrefixRearm> ReverseBefore(const std::vector<StmtPtr>& sequence, size_t end,
                                                 PipeType source, PipeType destination) {
  for (size_t i = end; i > 1; --i) {
    if (const auto pair = RearmAt(sequence, i - 2, destination, source)) {
      return pair;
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
  ForStmtPtr loop, reader_loop;
  IfStmtPtr next;
  YieldStmtPtr loop_yield, next_yield;
  StmtPtr reader_yield, reader_latch;
  StmtPtr VisitStmt(const StmtPtr& statement) override {
    if (statement == reader_yield) {
      return reader_latch;
    }
    if (erase.count(statement.get())) {
      return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, statement->span_);
    }
    return SyncStatementMutator::VisitStmt(statement);
  }

  StmtPtr VisitStmt_(const ForStmtPtr& statement) override {
    if (loop != statement && reader_loop != statement) {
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
      if (branch->return_vars_.empty() || branch->return_vars_.size() > yield->value_.size()) {
        continue;
      }
      if (std::equal(branch->return_vars_.begin(), branch->return_vars_.end(), yield->value_.begin())) {
        return branch;
      }
    }
  }
  return nullptr;
}

// A retained destination->reader wait occurs on every path from the last
// overwrite to the latch. It completes a prefix including consumption of
// any release issued in this phase, before this latch can publish again.
bool CollectReaderRearms(const std::vector<StmtPtr>& body, size_t start, PipeType destination,
                         PipeType source, std::vector<RotatingPrefixRearm>& found) {
  for (size_t i = start; i < body.size(); ++i) {
    if (const auto pair = RearmAt(body, i, destination, source)) {
      found.push_back(*pair);
      return true;
    }
    if (const auto branch = As<IfStmt>(body[i]); branch && branch->else_body_) {
      const auto entry = found.size();
      if (CollectReaderRearms(Statements(branch->then_body_), 0, destination, source, found) &&
          CollectReaderRearms(Statements(*branch->else_body_), 0, destination, source, found)) {
        return true;
      }
      found.resize(entry);
    }
  }
  return false;
}

struct ReaderWaitSite {
  IfStmtPtr guard;
  StmtPtr overwrite;
  size_t position;
};

std::optional<ReaderWaitSite> FindReaderWait(const std::vector<StmtPtr>& body, const VarPtr& token,
                                             PipeType destination,
                                             const std::set<const Var*>& transported_waits) {
  std::optional<ReaderWaitSite> result;
  for (size_t i = 0; i < body.size(); ++i) {
    const auto branch = As<IfStmt>(body[i]);
    if (!branch || branch->else_body_ || !branch->return_vars_.empty()) {
      continue;
    }
    const auto arm = Statements(branch->then_body_);
    const auto wait = arm.size() == 1 ? SyncCall(arm.front(), kWait) : nullptr;
    if (!wait || wait->args_.size() != 1 || wait->args_.front() != token ||
        SyncPipe(wait, "dst_pipe") != destination) {
      continue;
    }
    size_t pos = i + 1;
    for (; pos < body.size(); ++pos) {
      const auto next_guard = As<IfStmt>(body[pos]);
      if (!next_guard || next_guard->else_body_ || !next_guard->return_vars_.empty()) {
        break;
      }
      const auto guarded = Statements(next_guard->then_body_);
      const auto next_wait = guarded.size() == 1 ? SyncCall(guarded.front(), kWait) : nullptr;
      const auto next_token =
          next_wait && next_wait->args_.size() == 1 ? AsVarLike(next_wait->args_.front()) : nullptr;
      // The payload anchor may follow other waits in this same transport.
      // A different service could gain a physical acknowledgment at its
      // original cut. Do not move our consuming wait through that cut.
      if (!next_token || !transported_waits.count(next_token.get()) ||
          SyncPipe(next_wait, "dst_pipe") != destination) {
        break;
      }
    }
    const auto operation = pos < body.size() ? transform_utils::GetCallFromStmt(body[pos]) : nullptr;
    if (result || !operation || GetLogicalSyncKind(operation->op_) != LogicalSyncKind::None) {
      return std::nullopt;
    }
    result = ReaderWaitSite{branch, body[pos], pos};
  }
  return result;
}

bool BindCompleted(const std::vector<StmtPtr>& body, size_t end, const ExprPtr& token, PipeType pipe,
                   std::set<const Stmt*>& cuts, std::set<const Var*>& variables) {
  for (size_t i = 0; i < end; ++i) {
    const auto assign = As<AssignStmt>(body[i]);
    if (assign && assign->var_ == token) {
      const auto completed = SyncCall(assign, LogicalSyncKind::Completed);
      return completed && SyncPipe(completed, "pipe") == pipe && cuts.insert(assign.get()).second &&
             variables.insert(assign->var_.get()).second;
    }
  }
  return false;
}

bool ReaderLifetimesOverlap(const ClosedReaderRelease& a, const ClosedReaderRelease& b, int64_t count) {
  // An overwrite is before its phase's reader latch. Use doubled wide
  // coordinates to compare this order without expanding the enclosing loop.
  const auto period = __int128{2} * count;
  const auto start = [](const ClosedReaderRelease& release) {
    return __int128{2} * release.reader_phase + 1;
  };
  const auto end = [period](const ClosedReaderRelease& release) {
    return __int128{2} * release.overwrite_phase + (release.crosses_visit ? period : 0);
  };
  for (const auto shift : {-period, __int128{0}, period}) {
    if (start(a) <= end(b) + shift && start(b) + shift <= end(a)) {
      return true;
    }
  }
  return false;
}

void AssignReaderLanes(std::vector<ClosedReaderRelease>& releases, int64_t phases) {
  for (size_t i = 0; i < releases.size(); ++i) {
    std::set<size_t> occupied;
    for (size_t j = 0; j < i; ++j) {
      if (ReaderLifetimesOverlap(releases[i], releases[j], phases)) {
        occupied.insert(releases[j].lane);
      }
    }
    while (occupied.count(releases[i].lane)) {
      ++releases[i].lane;
    }
  }
}

std::optional<int64_t> ReaderPhase(const ExprPtr& guard, const ClosedRotatingPrefixes& parsed,
                                   bool crosses_visit, bool publish) {
  const auto conjunction = crosses_visit ? As<And>(guard) : nullptr;
  if (crosses_visit && !conjunction) {
    return std::nullopt;
  }
  const auto phase = As<Eq>(conjunction ? conjunction->left_ : guard);
  const auto value = phase ? As<ConstInt>(phase->right_) : nullptr;
  const auto stop = As<ConstInt>(parsed.first_use->stop_)->value_;
  if (!value || phase->left_ != parsed.first_use->loop_var_ || value->dtype() != DataType::INDEX ||
      value->value_ < 0 || value->value_ >= stop) {
    return std::nullopt;
  }
  if (!crosses_visit) {
    return value->value_;
  }
  const auto& loop = parsed.visits;
  if (publish) {
    const auto next = As<Lt>(conjunction->right_);
    const auto last = next ? As<ConstInt>(next->right_) : nullptr;
    if (!last || next->left_ != loop->loop_var_ || last->dtype() != DataType::INDEX ||
        last->value_ != As<ConstInt>(loop->stop_)->value_ - 1) {
      return std::nullopt;
    }
  } else {
    const auto previous = As<Ne>(conjunction->right_);
    if (!previous || previous->left_ != loop->loop_var_ ||
        !rotating_prefix::SameIndex(previous->right_, loop->start_)) {
      return std::nullopt;
    }
  }
  return value->value_;
}

bool CanAlternateReaderReadiness(const ClosedRotatingPrefixes& parsed, const std::vector<StmtPtr>& body,
                                 size_t first_overwrite, PipeType reader, PipeType destination) {
  const auto count = As<ConstInt>(parsed.first_use->stop_)->value_;
  if (count < 2 || count % 2 != 0 || count != static_cast<int64_t>(parsed.releases.size())) {
    return false;
  }
  std::set<int64_t> waits;
  for (const auto& release : parsed.releases) {
    const auto phase = release.overwrite_phase;
    const auto previous = phase < 2 ? count - (2 - phase) : phase - 2;
    if (!waits.insert(phase).second || release.reader_phase != previous ||
        release.crosses_visit != (phase < 2)) {
      return false;
    }
  }
  // Phase p's release was recorded after the reader consumed readiness in p-2.
  // Waiting for that release before this readiness publication rearms the
  // parity ID. At an outer reset the first-visit fallback must positively
  // establish completion of the prior reader pipe to rearm both IDs.
  for (size_t i = 0; i < first_overwrite; ++i) {
    const auto branch = As<IfStmt>(body[i]);
    const auto first = branch ? As<And>(branch->condition_) : nullptr;
    const auto visit = first ? As<Eq>(first->left_) : nullptr;
    const auto phase = first ? As<Eq>(first->right_) : nullptr;
    if (!visit || !phase || branch->else_body_ || !branch->return_vars_.empty() ||
        visit->left_ != parsed.visits->loop_var_ ||
        !rotating_prefix::SameIndex(visit->right_, parsed.visits->start_) ||
        phase->left_ != parsed.first_use->loop_var_ ||
        !rotating_prefix::SameIndex(phase->right_, parsed.first_use->start_)) {
      continue;
    }
    const auto arm = Statements(branch->then_body_);
    if (arm.size() == 2 && RearmAt(arm, 0, reader, destination)) {
      return true;
    }
  }
  return false;
}

bool ParseReaderReleases(ClosedRotatingPrefixes& parsed, const std::vector<StmtPtr>& outer,
                         size_t outer_position, const std::vector<StmtPtr>& visits, const YieldStmtPtr& latch,
                         size_t readiness_count, SimplifyTransport& strip, std::set<const Stmt*>& matched,
                         std::set<const Var*>& variables) {
  const auto& first_use = parsed.first_use;
  const auto& loop = parsed.visits;
  const auto count = first_use->iter_args_.size();
  if (count == 0) {
    return readiness_count == loop->iter_args_.size();
  }
  const auto body = Statements(first_use->body_);
  const auto yield = body.empty() ? nullptr : As<YieldStmt>(body.back());
  if (!yield || count > kMaxFixedReaderPhases || body.size() <= count ||
      first_use->return_vars_.size() != count || yield->value_.size() != count ||
      As<ConstInt>(loop->stop_)->value_ < 2) {
    return false;
  }
  const auto first_use_position =
      static_cast<size_t>(std::find(visits.begin(), visits.end(), first_use) - visits.begin());
  const auto destination = parsed.streams.front().destination;
  std::optional<PipeType> reader;
  size_t cross = readiness_count;
  size_t first_overwrite = body.size();
  size_t last_overwrite = 0;
  const auto updates = body.size() - count - 1;
  std::set<int64_t> publisher_phases;
  std::set<std::pair<size_t, int64_t>> consumer_phases;
  std::set<const Var*> transported_waits;
  for (size_t i = 0; i < readiness_count; ++i) {
    transported_waits.insert(loop->iter_args_[i].get());
  }
  for (const auto& carry : first_use->iter_args_) {
    transported_waits.insert(carry.get());
  }
  for (size_t i = 0; i < count; ++i) {
    const auto& carry = first_use->iter_args_[i];
    const auto update = As<IfStmt>(body[updates + i]);
    if (!update || update->return_vars_.size() != 1 || update->return_vars_.front() != yield->value_[i] ||
        !update->else_body_) {
      return false;
    }
    const auto yes = Statements(update->then_body_);
    const auto no = Statements(*update->else_body_);
    const auto record = yes.size() == 2 ? SyncCall(yes.front(), kRecord) : nullptr;
    const auto new_value = record ? As<YieldStmt>(yes.back()) : nullptr;
    const auto old_value = no.size() == 1 ? As<YieldStmt>(no.front()) : nullptr;
    if (!new_value || new_value->value_ != std::vector<ExprPtr>{As<AssignStmt>(yes.front())->var_} ||
        !old_value || old_value->value_ != std::vector<ExprPtr>{carry}) {
      return false;
    }
    const auto source = SyncPipe(record, "pipe");
    if (source == destination || (reader && *reader != source)) {
      return false;
    }
    reader = source;
    const auto incoming = As<IterArg>(carry->initValue_);
    if (incoming) {
      if (cross >= loop->iter_args_.size() || loop->iter_args_[cross] != incoming ||
          latch->value_[cross] != first_use->return_vars_[i] ||
          !BindCompleted(outer, outer_position, incoming->initValue_, source, matched, variables)) {
        return false;
      }
      variables.insert(incoming.get());
      variables.insert(loop->return_vars_[cross++].get());
    } else if (!BindCompleted(visits, first_use_position, carry->initValue_, source, matched, variables)) {
      return false;
    }
    const auto wait = FindReaderWait(body, carry, destination, transported_waits);
    const auto pub = ReaderPhase(update->condition_, parsed, bool(incoming), true);
    const auto use =
        wait ? ReaderPhase(wait->guard->condition_, parsed, bool(incoming), false) : std::nullopt;
    // Same-visit capture follows its earlier phase. An enclosing carry is
    // consumed no later than its replacement is published in the next visit.
    if (!pub || !use || (incoming ? *use > *pub : *pub >= *use) || wait->position >= updates ||
        !publisher_phases.insert(*pub).second || !consumer_phases.emplace(wait->position, *use).second) {
      return false;
    }
    first_overwrite = std::min(first_overwrite, wait->position);
    last_overwrite = std::max(last_overwrite, wait->position);
    matched.insert(update.get());
    matched.insert(wait->guard.get());
    variables.insert(carry.get());
    variables.insert(first_use->return_vars_[i].get());
    variables.insert(update->return_vars_.front().get());
    variables.insert(As<AssignStmt>(yes.front())->var_.get());
    parsed.releases.push_back({source, destination, update->condition_, wait->guard->condition_,
                               wait->overwrite, *pub, *use, bool(incoming)});
  }
  std::vector<RotatingPrefixRearm> rearm;
  if (cross != loop->iter_args_.size() ||
      !CollectReaderRearms(body, last_overwrite + 1, destination, *reader, rearm)) {
    return false;
  }
  strip.reader_loop = first_use;
  strip.reader_yield = yield;
  parsed.reader_latch = std::make_shared<YieldStmt>(std::vector<ExprPtr>{}, yield->span_);
  strip.reader_latch = parsed.reader_latch;
  AssignReaderLanes(parsed.releases, As<ConstInt>(first_use->stop_)->value_);
  if (rearm.size() <= 4 && CanAlternateReaderReadiness(parsed, body, first_overwrite, *reader, destination)) {
    parsed.reader_readiness = std::move(rearm);
  }
  return true;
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
    const size_t arity = loop->iter_args_.size();
    if (!UnitSequentialLoop(loop) || arity > 4 + kMaxFixedReaderPhases || body.empty() ||
        loop->return_vars_.size() != arity) {
      return std::nullopt;
    }
    const auto yield = As<YieldStmt>(body.back());
    const auto branch = yield ? NextBranch(body, yield) : nullptr;
    if (!branch || yield->value_.size() != arity || branch->return_vars_.size() > 4 || !branch->else_body_) {
      return std::nullopt;
    }
    const auto count = branch->return_vars_.size();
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
    ClosedRotatingPrefixes candidate{nullptr, loop, first_use, {}, {}, {}, nullptr, {}};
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
    if (!ParseReaderReleases(candidate, outer, position, body, yield, count, strip, matched, variables)) {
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
  size_t reader_waits = 0;
  std::set<const Stmt*> anchors;

  StmtPtr VisitStmt(const StmtPtr& statement) override {
    if (statement == carry_.reader_latch) {
      MarkAnchor(statement);
      std::vector<const ClosedReaderRelease*> releases;
      for (const auto& release : carry_.releases) {
        releases.push_back(&release);
      }
      return SeqStmts::Flatten({ReleaseCommands(releases, true, statement->span_), statement},
                               statement->span_);
    }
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
    for (const auto& rearm : carry_.reader_readiness) {
      if (statement != rearm.record && statement != rearm.wait) {
        continue;
      }
      MarkAnchor(statement);
      const auto& span = statement->span_;
      if (statement == rearm.wait) {
        return SeqStmts::Flatten({}, span);
      }
      const auto both = [&](size_t phase) {
        const auto record = Command(rearm, phase, true, span);
        const auto wait = Command(rearm, phase, false, span);
        return SeqStmts::Flatten({record, wait}, span);
      };
      const auto even = PhaseEven(carry_.first_use, span);
      const auto yes = both(0);
      const auto no = both(1);
      return Guard(even, yes, span, no);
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
        return WithReaderWaits(statement, SeqStmts::Flatten({guarded, result}, statement->span_));
      }
    }
    return WithReaderWaits(statement, result);
  }

 private:
  StmtPtr Guard(const ExprPtr& guard, StmtPtr body, const Span& span,
                std::optional<StmtPtr> otherwise = std::nullopt) const {
    return std::make_shared<IfStmt>(guard, std::move(body), std::move(otherwise), std::vector<VarPtr>{},
                                    span);
  }

  ExprPtr PhaseEven(const ForStmtPtr& frame, const Span& span) const {
    const auto two = std::make_shared<ConstInt>(2, DataType::INDEX, span);
    return MakeEq(MakeFloorMod(frame->loop_var_, two, span), frame->start_, span);
  }

  StmtPtr AlternatingReleases(const std::vector<const ClosedReaderRelease*>& releases, bool publish,
                              const Span& span) {
    const auto frame = carry_.first_use;
    const auto count = As<ConstInt>(frame->stop_)->value_;
    if (count != static_cast<int64_t>(releases.size()) || count < 2 || count % 2 != 0) {
      return nullptr;
    }
    // The guards are mutually exclusive and cover this entire phase table.
    // Recognize parity lanes with one common entry/exit guard. Sparse or
    // nonperiodic tables use the original guards grouped by ID.
    std::vector<const ClosedReaderRelease*> phases(count);
    for (const auto* release : releases) {
      phases[publish ? release->reader_phase : release->overwrite_phase] = release;
    }
    if (phases[0]->lane == phases[1]->lane) {
      return nullptr;
    }
    size_t local = 0;
    for (int64_t i = 0; i < count; ++i) {
      if (phases[i]->lane != phases[i % 2]->lane) {
        return nullptr;
      }
      local += !phases[i]->crosses_visit;
    }
    const auto cutoff = publish ? static_cast<int64_t>(local) : count - static_cast<int64_t>(local);
    for (int64_t i = 0; i < count; ++i) {
      if (phases[i]->crosses_visit != (publish ? i >= cutoff : i < cutoff)) {
        return nullptr;
      }
    }
    const auto even = PhaseEven(frame, span);
    const auto yes = Command(*phases[0], 0, publish, span);
    const auto no = Command(*phases[1], 0, publish, span);
    auto commands = Guard(even, yes, span, no);
    if (local == phases.size()) {
      return commands;
    }
    const auto* cross = publish ? phases.back() : phases.front();
    const auto reaches = As<And>(publish ? cross->publish : cross->consume)->right_;
    const auto bound = std::make_shared<ConstInt>(cutoff, DataType::INDEX, span);
    const auto at_local =
        publish ? MakeLt(frame->loop_var_, bound, span) : MakeGe(frame->loop_var_, bound, span);
    return Guard(local ? MakeOr(reaches, at_local, span) : reaches, std::move(commands), span);
  }

  StmtPtr ReleaseCommands(const std::vector<const ClosedReaderRelease*>& releases, bool publish,
                          const Span& span) {
    if (const auto alternating = AlternatingReleases(releases, publish, span)) {
      return alternating;
    }
    std::map<size_t, std::pair<ExprPtr, const ClosedReaderRelease*>> lanes;
    for (const auto* release : releases) {
      const auto& guard = publish ? release->publish : release->consume;
      const auto [lane, inserted] = lanes.try_emplace(release->lane, guard, release);
      if (!inserted) {
        lane->second.first = MakeOr(lane->second.first, guard, span);
      }
    }
    std::optional<StmtPtr> otherwise;
    for (auto it = lanes.rbegin(); it != lanes.rend(); ++it) {
      const auto& [guard, release] = it->second;
      otherwise = Guard(guard, Command(*release, 0, publish, span), span, std::move(otherwise));
    }
    return *otherwise;
  }

  StmtPtr WithReaderWaits(const StmtPtr& statement, const StmtPtr& result) {
    std::vector<const ClosedReaderRelease*> releases;
    for (const auto& release : carry_.releases) {
      if (statement == release.overwrite) {
        ++reader_waits;
        releases.push_back(&release);
      }
    }
    if (releases.empty()) {
      return result;
    }
    const auto& span = statement->span_;
    return SeqStmts::Flatten({ReleaseCommands(releases, false, span), result}, span);
  }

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
    const auto even = PhaseEven(carry_.visits, span);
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
  INTERNAL_CHECK(emit.anchors.size() == 3 * prefixes.streams.size() + 2 * prefixes.rearms.size() +
                                            (prefixes.reader_latch ? 1 : 0) +
                                            2 * prefixes.reader_readiness.size() &&
                 emit.reader_waits == prefixes.releases.size())
      << "Rotating event cut disappeared during closed-prefix realization";
  return {std::move(result), emit.sets, emit.waits};
}
}  // namespace pypto::ir::sync
