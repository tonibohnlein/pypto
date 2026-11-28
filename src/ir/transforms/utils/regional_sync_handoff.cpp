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

#include "src/ir/transforms/utils/regional_sync_handoff.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/physical_sync_replay.h"
#include "src/ir/transforms/utils/sync_coordinate_eval.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"

namespace pypto::ir::sync {
namespace {

using replay::QueryQueues;
using replay::Step;
using replay::StepKind;
using Units = std::vector<std::vector<StmtPtr>>;

// Bound construction and each relational query before publishing a change.
// Sequential composition shares a work budget even for nested regions.
constexpr size_t kReplayWorkLimit = 32768;
constexpr size_t kReplayCandidateLimit = 32;
constexpr size_t kReplayDepthLimit = 128;
constexpr size_t kRegionalStateLimit = 32;
constexpr size_t kConcreteVisitLimit = 64;
// The branch, body sequence, comparison and its two scalar operands.
constexpr size_t kFirstVisitGuardNodes = 5;

std::optional<Step> ReadCommand(const CallPtr& call, FunctionType type) {
  if (!call || !call->args_.empty()) return std::nullopt;
  if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) {
    const auto source = call->GetKwarg<int>("src_pipe", -1);
    const auto dest = call->GetKwarg<int>("dst_pipe", -1);
    const auto id = call->GetKwarg<int>("event_id", -1);
    if (source < 0 || dest < 0 || static_cast<size_t>(source) >= kPipeCount ||
        static_cast<size_t>(dest) >= kPipeCount || source == dest || id < 0 ||
        call->GetKwarg<std::string>("core_type", "") != (type == FunctionType::AIC ? "aic" : "aiv"))
      return std::nullopt;
    return Step{IsOp(call, "system.set_flag") ? StepKind::Set : StepKind::Wait,
                {static_cast<PipeType>(source), static_cast<PipeType>(dest)},
                id};
  }
  const auto local = type == FunctionType::AIC
                         ? std::vector<PipeType>{PipeType::MTE2, PipeType::MTE1, PipeType::M, PipeType::FIX}
                         : std::vector<PipeType>{PipeType::MTE2, PipeType::MTE3, PipeType::V};
  for (const auto pipe : local) {
    if (IsOp(call, RequireLocalSyncBarrier(pipe, type))) {
      if (call->GetKwarg<std::string>("core_type", "") != (type == FunctionType::AIC ? "aic" : "aiv"))
        return std::nullopt;
      return Step{StepKind::Barrier, {pipe, pipe}};
    }
  }
  return std::nullopt;
}

CallPtr EvalCall(const StmtPtr& stmt) {
  const auto eval = As<EvalStmt>(stmt);
  return eval ? As<Call>(eval->expr_) : nullptr;
}

Units ReadHandoff(const std::vector<StmtPtr>& handoff, FunctionType type) {
  Units units;
  for (size_t at = 0; at < handoff.size(); ++at) {
    const auto command = ReadCommand(EvalCall(handoff[at]), type);
    if (!command) return {};
    if (command->kind == StepKind::Barrier) {
      units.push_back({handoff[at]});
      continue;
    }
    if (command->kind != StepKind::Set || at + 1 == handoff.size()) return {};
    const auto wait = ReadCommand(EvalCall(handoff[at + 1]), type);
    if (!wait || wait->kind != StepKind::Wait || wait->direction != command->direction ||
        wait->id != command->id)
      return {};
    units.push_back({handoff[at], handoff[at + 1]});
    ++at;
  }
  return units;
}

struct RegionOp {
  enum class Kind { Command, Choice, Repeat };
  Kind kind = Kind::Command;
  Step step{};
  uint32_t candidate = 0;
  uint32_t first_visit_candidates = 0;
  bool may_skip = false;
  bool at_most_one = false;
  std::vector<RegionOp> body;
  std::vector<RegionOp> alternative;
};

using Region = std::vector<RegionOp>;

// Resolve local control when coordinates are concrete. Enclosing loops with
// proved bounds expose a zero-trip edge and a repeated regional transfer.
// An unresolved predicate in such a region contributes both arms; inconsistent
// event paths or a state-space limit conservatively decline the optimization.
class RegionalProgram {
 public:
  RegionalProgram(FunctionType core, const std::string& target, const std::map<const Stmt*, uint32_t>& bits,
                  const std::map<const ForStmt*, HandoffLoop>& loops,
                  const std::map<const ForStmt*, uint32_t>& visit_candidates)
      : core_(core), target_(target), bits_(bits), loops_(loops), visit_candidates_(visit_candidates) {}

  bool Build(const SeqStmtsPtr& body) {
    if (!body || body->stmts_.empty()) return false;
    const auto terminal = As<ReturnStmt>(body->stmts_.back());
    if (!terminal || !std::all_of(terminal->value_.begin(), terminal->value_.end(),
                                  [&](const ExprPtr& value) { return PlainExpression(value); })) {
      return false;
    }
    for (size_t i = 0; i + 1 < body->stmts_.size(); ++i) {
      if (!Read(body->stmts_[i], region)) return false;
    }
    return work_ < kReplayWorkLimit;
  }

  Region region;

 private:
  FunctionType core_;
  const std::string& target_;
  const std::map<const Stmt*, uint32_t>& bits_;
  const std::map<const ForStmt*, HandoffLoop>& loops_;
  const std::map<const ForStmt*, uint32_t>& visit_candidates_;
  std::map<const Var*, ExprPtr> coordinates_;
  std::vector<std::pair<const Var*, ExprPtr>> coordinate_changes_;

  void Bind(const Var* var, ExprPtr value) {
    const auto prior = coordinates_.find(var);
    coordinate_changes_.emplace_back(var, prior == coordinates_.end() ? nullptr : prior->second);
    if (value) {
      coordinates_.insert_or_assign(var, std::move(value));
    } else {
      coordinates_.erase(var);
    }
  }

  void Restore(size_t mark) {
    while (coordinate_changes_.size() > mark) {
      auto [var, prior] = std::move(coordinate_changes_.back());
      coordinate_changes_.pop_back();
      if (prior) {
        coordinates_.insert_or_assign(var, std::move(prior));
      } else {
        coordinates_.erase(var);
      }
    }
  }

  size_t work_ = 0;
  size_t abstract_repeats_ = 0;
  std::map<const Call*, std::optional<Step>> calls_;

  // Memoize subtree costs by identity so operand DAGs are inspected once.
  // Calls and submit expressions are only admitted as qualified leaf issues.
  class ExpressionCosts : public IRVisitor {
   public:
    size_t Measure(const ExprPtr& expr) { return MeasureShape(expr).nodes; }

   protected:
    void VisitExpr(const ExprPtr& expr) override {
      if (shape_.nodes >= invalid) return;
      const auto operand = MeasureShape(expr);
      shape_.depth = std::max(shape_.depth, operand.depth + 1);
      shape_.nodes =
          shape_.depth > kReplayDepthLimit ? invalid : std::min(invalid, shape_.nodes + operand.nodes);
    }
    void VisitExpr_(const CallPtr&) override { shape_.nodes = invalid; }
    void VisitExpr_(const SubmitPtr&) override { shape_.nodes = invalid; }

   private:
    struct Shape {
      size_t nodes, depth;
    };

    static constexpr size_t invalid = kReplayWorkLimit + 1;
    std::map<const Expr*, Shape> shapes_;
    Shape shape_{};
    size_t active_depth_ = 0;

    Shape MeasureShape(const ExprPtr& expr) {
      if (const auto found = shapes_.find(expr.get()); found != shapes_.end()) {
        return found->second;
      }
      if (active_depth_ == kReplayDepthLimit || shapes_.size() >= kReplayWorkLimit) return {invalid, 0};
      const auto outer = std::exchange(shape_, Shape{1, 1});
      ++active_depth_;
      IRVisitor::VisitExpr(expr);
      --active_depth_;
      const auto measured = std::exchange(shape_, outer);
      shapes_.emplace(expr.get(), measured);
      return measured;
    }
  } expression_costs_;

  bool Read(const StmtPtr& stmt, Region& region, size_t depth = 0) {
    if (++work_ > kReplayWorkLimit || depth == kReplayDepthLimit) return false;
    if (const auto seq = As<SeqStmts>(stmt)) {
      return std::all_of(seq->stmts_.begin(), seq->stmts_.end(),
                         [&](const StmtPtr& child) { return Read(child, region, depth + 1); });
    }
    if (const auto loop = As<ForStmt>(stmt)) return ReadLoop(loop, region, depth + 1);
    if (const auto branch = As<IfStmt>(stmt)) return ReadBranch(branch, region, depth + 1);
    if (const auto yield = As<YieldStmt>(stmt)) return yield->value_.empty();
    if (const auto assign = As<AssignStmt>(stmt)) {
      if (const auto call = As<Call>(assign->value_)) {
        Bind(assign->var_.get(), nullptr);
        return ReadCall(call, stmt, region);
      }
      if (!PlainExpression(assign->value_)) return false;
      if (IsCoordinateScalar(assign->var_)) {
        auto value = Evaluate(assign->value_);
        if (value && GetScalarDtype(value) == GetScalarDtype(assign->var_)) {
          Bind(assign->var_.get(), std::move(value));
        } else {
          Bind(assign->var_.get(), nullptr);
        }
      }
      return true;
    }
    if (const auto eval = As<EvalStmt>(stmt)) {
      if (const auto call = As<Call>(eval->expr_)) return ReadCall(call, stmt, region);
      return PlainExpression(eval->expr_);
    }
    return false;
  }

  bool ReadBranch(const IfStmtPtr& branch, Region& region, size_t depth) {
    if (!branch->return_vars_.empty() || !PlainExpression(branch->condition_)) return false;
    const auto incoming = coordinate_changes_.size();
    if (const auto result = As<ConstBool>(Evaluate(branch->condition_))) {
      const auto supported = result->value_
                                 ? Read(branch->then_body_, region, depth)
                                 : (!branch->else_body_ || Read(*branch->else_body_, region, depth));
      Restore(incoming);
      return supported;
    }
    if (!abstract_repeats_) return false;
    RegionOp choice;
    choice.kind = RegionOp::Kind::Choice;
    if (!Read(branch->then_body_, choice.body, depth)) return false;
    Restore(incoming);
    if (branch->else_body_ && !Read(*branch->else_body_, choice.alternative, depth)) return false;
    Restore(incoming);
    if (!choice.body.empty() || !choice.alternative.empty()) region.push_back(std::move(choice));
    return true;
  }

  bool PlainExpression(const ExprPtr& expr) { return expression_costs_.Measure(expr) <= kReplayWorkLimit; }

  ExprPtr Evaluate(const ExprPtr& expr) {
    // Each evaluation uses the concrete bindings at this cut. The memo
    // does not outlive updates to induction variables or scalar SSA names.
    std::map<const Expr*, ExprPtr> memo;
    const auto visit = [&](const auto& self, const ExprPtr& value, size_t depth) -> ExprPtr {
      if (depth == kReplayDepthLimit || work_ >= kReplayWorkLimit) return nullptr;
      ++work_;
      if (const auto found = memo.find(value.get()); found != memo.end()) {
        return found->second;
      }
      auto folded = FoldCoordinate(value, [&](const ExprPtr& operand) -> ExprPtr {
        if (const auto var = As<Var>(operand)) {
          const auto bound = coordinates_.find(var.get());
          return bound == coordinates_.end() ? nullptr : bound->second;
        }
        return self(self, operand, depth + 1);
      });
      memo.emplace(value.get(), folded);
      return folded;
    };
    return visit(visit, expr, 0);
  }

  bool ReadLoop(const ForStmtPtr& loop, Region& region, size_t body_depth) {
    if (loop->kind_ != ForKind::Sequential || loop->hardware_loop_policy_ != HardwareLoopPolicy::Auto ||
        !loop->iter_args_.empty() || !loop->return_vars_.empty() ||
        GetScalarDtype(loop->loop_var_) != DataType::INDEX || !PlainExpression(loop->start_) ||
        !PlainExpression(loop->stop_) || !PlainExpression(loop->step_)) {
      return false;
    }
    const auto start = As<ConstInt>(Evaluate(loop->start_));
    const auto stop = As<ConstInt>(Evaluate(loop->stop_));
    const auto step = As<ConstInt>(Evaluate(loop->step_));
    const auto fact = loops_.find(loop.get());
    const auto bits =
        fact == loops_.end() ? visit_candidates_.end() : visit_candidates_.find(fact->second.original);
    const auto first_visit = bits == visit_candidates_.end() ? uint32_t{0} : bits->second;
    if (start && stop && step) {
      if (step->value_ <= 0) return false;
      if (start->value_ >= stop->value_) return true;
      const __int128 distance = static_cast<__int128>(stop->value_) - start->value_;
      const auto count = (distance + step->value_ - 1) / step->value_;
      if (start->value_ + count * step->value_ > std::numeric_limits<int64_t>::max()) return false;
      if (count <= kConcreteVisitLimit && !first_visit) {
        return ReadConcreteLoop(loop, region, body_depth, start->value_, step->value_,
                                static_cast<size_t>(count));
      }
      return ReadRepeatedLoop(loop, region, body_depth, start, first_visit, false, count == 1);
    }
    if (fact == loops_.end()) return false;
    return ReadRepeatedLoop(loop, region, body_depth, start, first_visit, !fact->second.positive_trip,
                            fact->second.at_most_one);
  }

  bool ReadConcreteLoop(const ForStmtPtr& loop, Region& region, size_t depth, int64_t start, int64_t step,
                        size_t count) {
    const auto incoming = coordinate_changes_.size();
    auto iv = start;
    for (size_t i = 0; i < count; ++i, iv += step) {
      Bind(loop->loop_var_.get(), arith::MakeConstInt(iv, DataType::INDEX));
      if (!Read(loop->body_, region, depth)) return false;
      Restore(incoming);
    }
    return true;
  }

  bool ReadRepeatedLoop(const ForStmtPtr& loop, Region& region, size_t depth, const ConstIntPtr& start,
                        uint32_t first_visit, bool may_skip, bool at_most_one) {
    RegionOp repeat;
    repeat.kind = RegionOp::Kind::Repeat;
    repeat.first_visit_candidates = first_visit;
    repeat.may_skip = may_skip;
    repeat.at_most_one = at_most_one;
    const auto incoming = coordinate_changes_.size();
    if (!at_most_one) ++abstract_repeats_;
    // Use one transfer for all visits of a repeated parent. The incoming
    // queue state and candidate mask distinguish the first visit. Unknown
    // scalar coordinates overapproximate each original branch in that body.
    Bind(loop->loop_var_.get(), at_most_one ? start : nullptr);
    if (!Read(loop->body_, repeat.body, depth)) return false;
    if (!at_most_one) --abstract_repeats_;
    Restore(incoming);
    region.push_back(std::move(repeat));
    return true;
  }

  bool ReadCall(const CallPtr& call, const StmtPtr& stmt, Region& region) {
    auto found = calls_.find(call.get());
    if (found == calls_.end()) {
      if (!std::all_of(call->args_.begin(), call->args_.end(),
                       [&](const ExprPtr& arg) { return PlainExpression(arg); }))
        return false;
      auto qualified = ReadCommand(call, core_);
      if (!qualified && !backend::QualifyBufferSyncNonPayload(call, target_)) {
        const auto payload = backend::QualifyBufferSyncOperation(call, core_, target_);
        const auto& impl = payload.Implementation();
        const auto pipe = impl.Pipe();
        if (static_cast<size_t>(pipe) >= kPipeCount || !impl.Claims().empty() ||
            !impl.ImplicitEffects().empty())
          return false;
        qualified = Step{StepKind::Payload, {pipe, pipe}};
      }
      found = calls_.emplace(call.get(), qualified).first;
    }
    if (found->second) {
      const auto candidate = bits_.find(stmt.get());
      RegionOp command;
      command.step = *found->second;
      command.candidate = candidate == bits_.end() ? 0 : candidate->second;
      region.push_back(std::move(command));
    }
    return true;
  }
};

struct PlanPair {
  QueryQueues baseline;
  QueryQueues candidate;
};

using States = std::vector<PlanPair>;

class RegionalProof {
 public:
  RegionalProof(uint32_t removed, uint32_t removed_on_first_visit)
      : removed_(removed), removed_on_first_visit_(removed_on_first_visit) {}

  bool Accepts(const Region& program, bool scalar_serial) {
    States exits{{QueryQueues(scalar_serial), QueryQueues(scalar_serial)}};
    return Transfer(program, exits, 0) && std::all_of(exits.begin(), exits.end(), [](const auto& state) {
             return state.baseline.AllConsumed() && state.candidate.AllConsumed();
           });
  }

 private:
  uint32_t removed_, removed_on_first_visit_;
  size_t work_ = 0;

  bool Transfer(const Region& region, States& states, uint32_t first_visits) {
    for (const auto& op : region) {
      if (states.size() > kReplayWorkLimit - work_) return false;
      work_ += states.size();
      switch (op.kind) {
        case RegionOp::Kind::Command:
          if (!Issue(op, states, first_visits)) return false;
          break;
        case RegionOp::Kind::Choice:
          if (!Join(op, states, first_visits)) return false;
          break;
        case RegionOp::Kind::Repeat:
          if (!Repeat(op, states, first_visits)) return false;
          break;
      }
    }
    return true;
  }

  bool Issue(const RegionOp& op, States& states, uint32_t first_visits) const {
    const auto& step = op.step;
    const auto removed = removed_ | (removed_on_first_visit_ & first_visits);
    for (auto& state : states) {
      if (step.kind == StepKind::Payload && state.baseline.IssuePrefix(step.direction.second) !=
                                                state.candidate.IssuePrefix(step.direction.second)) {
        return false;
      }
      if (!state.baseline.Apply(step)) return false;
      if (removed & op.candidate) {
        state.candidate.Skip();
      } else if (!state.candidate.Apply(step)) {
        return false;
      }
    }
    return true;
  }

  class StateSet {
   public:
    bool Include(States& pending) {
      States added;
      for (auto& state : pending) {
        auto key = QueryQueues::Canonicalize(state.baseline, state.candidate);
        if (!keys_.insert(std::move(key)).second) continue;
        if (keys_.size() > kRegionalStateLimit) return false;
        values_.push_back(state);
        added.push_back(std::move(state));
      }
      pending = std::move(added);
      return true;
    }
    States Take() { return std::move(values_); }

   private:
    std::set<std::vector<size_t>> keys_;
    States values_;
  };

  bool Join(const RegionOp& choice, States& states, uint32_t first_visits) {
    auto alternate = states;
    if (!Transfer(choice.body, states, first_visits) ||
        !Transfer(choice.alternative, alternate, first_visits)) {
      return false;
    }
    StateSet joined;
    if (!joined.Include(states) || !joined.Include(alternate)) return false;
    states = joined.Take();
    return true;
  }

  bool Repeat(const RegionOp& loop, States& states, uint32_t first_visits) {
    auto skipped = loop.may_skip ? states : States{};
    if (!Transfer(loop.body, states, first_visits | loop.first_visit_candidates)) return false;
    StateSet exits;
    if (!exits.Include(states)) return false;
    if (!loop.at_most_one) {
      // Explore each canonical backedge state once. A repeated state has
      // exactly the same future order tests and fresh-issue behavior.
      while (!states.empty()) {
        if (!Transfer(loop.body, states, first_visits) || !exits.Include(states)) return false;
      }
    }
    if (!exits.Include(skipped)) return false;
    states = exits.Take();
    return true;
  }
};

class RemoveHandoffCommands : public SyncStatementMutator {
 public:
  RemoveHandoffCommands(const std::map<const Stmt*, uint32_t>& bits, uint32_t removed,
                        const std::map<const Stmt*, const ForStmt*>& guarded)
      : bits_(bits), removed_(removed), guarded_(guarded) {}

  size_t RemovedSites() const { return removed_sites_; }
  size_t GuardedSites() const { return guarded_sites_; }
  size_t GuardNodes() const { return guards_ * kFirstVisitGuardNodes; }

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& sequence) override {
    std::vector<StmtPtr> preserved;
    preserved.reserve(sequence->stmts_.size());
    bool changed = false;
    const ForStmt* guarded_parent = nullptr;
    std::vector<StmtPtr> recurring;
    const auto flush = [&]() {
      if (recurring.empty()) return;
      const auto& span = recurring.front()->span_;
      const auto guard = MakeNe(guarded_parent->loop_var_, guarded_parent->start_, span);
      preserved.push_back(std::make_shared<IfStmt>(guard,
                                                   std::make_shared<SeqStmts>(std::move(recurring), span),
                                                   std::nullopt, std::vector<VarPtr>{}, span));
      recurring.clear();
      ++guards_;
    };
    for (const auto& stmt : sequence->stmts_) {
      const auto bit = bits_.find(stmt.get());
      if (bit != bits_.end() && (bit->second & removed_) != 0) {
        ++removed_sites_;
        changed = true;
        continue;
      }
      if (const auto site = guarded_.find(stmt.get()); site != guarded_.end()) {
        if (guarded_parent != site->second) flush();
        guarded_parent = site->second;
        recurring.push_back(stmt);
        ++guarded_sites_;
        changed = true;
        continue;
      }
      flush();
      auto next = VisitStmt(stmt);
      changed |= next != stmt;
      preserved.push_back(std::move(next));
    }
    flush();
    if (!changed) {
      return sequence;
    }
    return std::make_shared<SeqStmts>(std::move(preserved), sequence->span_);
  }

 private:
  const std::map<const Stmt*, uint32_t>& bits_;
  uint32_t removed_;
  const std::map<const Stmt*, const ForStmt*>& guarded_;
  size_t removed_sites_ = 0;
  size_t guarded_sites_ = 0;
  size_t guards_ = 0;
};

}  // namespace

void ReduceRegionalSyncHandoffs(PhysicalSyncRealization& result, const std::string& target,
                                const std::vector<HandoffEntry>& handoffs,
                                const std::map<const ForStmt*, HandoffLoop>& loops, size_t guard_node_limit) {
  if (handoffs.empty()) return;
  const auto body = As<SeqStmts>(result.function->body_);
  if (!body) return;
  const auto core = result.function->func_type_;
  const auto& execution = backend::RequireLocalSyncExecutionContract(target);
  if (!execution.set_completes_source_prefix || !execution.wait_consumes_before_advance) return;
  const auto serial = execution.scalar_prefix_serialized;

  struct Candidate {
    std::vector<StmtPtr> commands;
    const ForStmt* repeated_parent;
  };
  std::vector<Candidate> candidates;
  for (const auto& handoff : handoffs) {
    auto units = ReadHandoff(handoff.commands, core);
    if (units.size() > kReplayCandidateLimit - candidates.size()) return;
    for (auto& unit : units) candidates.push_back({std::move(unit), handoff.repeated_parent});
  }
  if (candidates.empty()) return;

  std::map<const Stmt*, uint32_t> bits;
  std::map<const ForStmt*, uint32_t> visit_candidates;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto bit = uint32_t{1} << i;
    for (const auto& stmt : candidates[i].commands) {
      if (!bits.emplace(stmt.get(), bit).second) return;
    }
    if (const auto parent = candidates[i].repeated_parent) visit_candidates[parent] |= bit;
  }
  RegionalProgram program(core, target, bits, loops, visit_candidates);
  try {
    if (!program.Build(body)) return;
  } catch (const pypto::ValueError&) {
    return;
  }

  // Try removing the full handoff and all-but-one before greedy removal.
  // Redundant services can depend on each other as a group.
  const auto all = (uint64_t{1} << candidates.size()) - 1;
  const auto accepts = [&](uint32_t mask, uint32_t first = 0) {
    size_t removed_pairs = 0;
    for (size_t i = 0; i < candidates.size(); ++i) {
      if ((mask & (uint32_t{1} << i)) && candidates[i].commands.size() == 2) ++removed_pairs;
    }
    // The optional leaf route needs a literal SET and WAIT ownership marker.
    return removed_pairs < result.set_sites && removed_pairs < result.wait_sites &&
           RegionalProof(mask, first).Accepts(program.region, serial);
  };
  auto removed = static_cast<uint32_t>(all);
  if (!accepts(removed)) {
    for (size_t i = 0; i < candidates.size(); ++i) {
      removed = static_cast<uint32_t>(all) ^ (uint32_t{1} << i);
      if (accepts(removed)) break;
      removed = 0;
    }
  }
  if (!removed) {
    for (size_t i = candidates.size(); i-- > 0;) {
      const auto trial = removed | (uint32_t{1} << i);
      if (accepts(trial)) removed = trial;
    }
  }
  uint32_t first_only = 0;
  auto guard_budget = guard_node_limit / kFirstVisitGuardNodes;
  for (size_t i = 0; i < candidates.size() && guard_budget; ++i) {
    const auto bit = uint32_t{1} << i;
    if ((removed & bit) || !candidates[i].repeated_parent) continue;
    if (accepts(removed, first_only | bit)) {
      first_only |= bit;
      --guard_budget;
    }
  }
  if (!removed && !first_only) return;

  size_t removed_pairs = 0;
  size_t removed_barriers = 0;
  std::map<const Stmt*, const ForStmt*> guarded;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto bit = uint32_t{1} << i;
    const auto& candidate = candidates[i];
    if (first_only & bit) {
      for (const auto& stmt : candidate.commands) guarded.emplace(stmt.get(), candidate.repeated_parent);
    } else if (removed & bit) {
      if (candidate.commands.size() == 1) {
        ++removed_barriers;
      } else {
        ++removed_pairs;
      }
    }
  }
  RemoveHandoffCommands rewrite(bits, removed, guarded);
  auto reduced_body = rewrite.VisitStmt(body);
  if (rewrite.RemovedSites() != 2 * removed_pairs + removed_barriers ||
      rewrite.GuardedSites() != guarded.size() || rewrite.GuardNodes() > guard_node_limit ||
      removed_barriers > result.barrier_sites) {
    return;
  }
  auto function = MutableCopy(result.function);
  function->body_ = std::move(reduced_body);
  result.function = std::move(function);
  result.set_sites -= removed_pairs;
  result.wait_sites -= removed_pairs;
  result.barrier_sites -= removed_barriers;
  result.schedule_control_growth_debit += rewrite.GuardNodes();
}

}  // namespace pypto::ir::sync
