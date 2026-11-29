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
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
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
  enum class Kind { Command, Choice, Repeat, Opaque };
  Kind kind = Kind::Command;
  Step step{};
  uint32_t candidate = 0;
  const Stmt* original_command = nullptr;
  uint32_t first_visit_candidates = 0;
  bool may_skip = false;
  bool at_most_one = false;
  std::vector<RegionOp> body;
  std::vector<RegionOp> alternative;
  std::optional<std::vector<RegionOp>> first_body;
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
                  const std::map<const ForStmt*, uint32_t>& visit_candidates,
                  const SyncControlRangeProver* ack_prover = nullptr)
      : core_(core), target_(target), bits_(bits), loops_(loops), visit_candidates_(visit_candidates),
        ack_prover_(ack_prover) {}

  bool Build(const SeqStmtsPtr& body) {
    if (!body || body->stmts_.empty()) return false;
    const auto terminal = As<ReturnStmt>(body->stmts_.back());
    if (!terminal || !std::all_of(terminal->value_.begin(), terminal->value_.end(),
                                  [&](const ExprPtr& value) { return PlainExpression(value); })) {
      return false;
    }
    for (size_t i = 0; i + 1 < body->stmts_.size(); ++i) {
      ReadOrBoundary(body->stmts_[i], region, 0);
    }
    return work_ < kReplayWorkLimit;
  }

  Region region;
  uint32_t hidden_candidates = 0;
  bool has_opaque = false;

  std::set<const Stmt*> InspectedCommands() const {
    std::set<const Stmt*> commands;
    const auto collect = [&](const auto& visit, const Region& scope) -> void {
      for (const auto& op : scope) {
        if (op.original_command) {
          commands.insert(op.original_command);
        }
        visit(visit, op.body);
        visit(visit, op.alternative);
        if (op.first_body) visit(visit, *op.first_body);
      }
    };
    collect(collect, region);
    return commands;
  }

 private:
  FunctionType core_;
  const std::string& target_;
  const std::map<const Stmt*, uint32_t>& bits_;
  const std::map<const ForStmt*, HandoffLoop>& loops_;
  const std::map<const ForStmt*, uint32_t>& visit_candidates_;
  const SyncControlRangeProver* ack_prover_;
  struct VisitPhase {
    const ForStmt* loop;
    bool first;
  };
  std::vector<VisitPhase> phases_;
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

  class HiddenCommands : public IRVisitor {
   public:
    explicit HiddenCommands(const std::map<const Stmt*, uint32_t>& bits) : bits_(bits) {}

    uint32_t found = 0;

    void VisitStmt(const StmtPtr& statement) override {
      if (const auto bit = bits_.find(statement.get()); bit != bits_.end()) {
        found |= bit->second;
      }
      IRVisitor::VisitStmt(statement);
    }

   protected:
    void VisitExpr(const ExprPtr&) override {}

   private:
    const std::map<const Stmt*, uint32_t>& bits_;
  };

  void ReadOrBoundary(const StmtPtr& statement, Region& region, size_t depth) {
    const auto previous_size = region.size();
    const auto previous_bindings = coordinate_changes_.size();
    try {
      if (Read(statement, region, depth)) {
        return;
      }
    } catch (const pypto::ValueError&) {
      // The logical/physical owner still executes this unsupported operation.
    }
    HiddenCommands hidden(bits_);
    hidden.VisitStmt(statement);
    hidden_candidates |= hidden.found;
    has_opaque = true;
    region.resize(previous_size);
    Restore(previous_bindings);
    RegionOp boundary;
    boundary.kind = RegionOp::Kind::Opaque;
    region.push_back(std::move(boundary));
  }

  bool Read(const StmtPtr& stmt, Region& region, size_t depth = 0) {
    if (++work_ > kReplayWorkLimit || depth == kReplayDepthLimit) return false;
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        if (work_ >= kReplayWorkLimit) {
          return false;
        }
        ReadOrBoundary(child, region, depth + 1);
      }
      return true;
    }
    if (const auto loop = As<ForStmt>(stmt)) return ReadLoop(loop, region, depth + 1);
    if (const auto branch = As<IfStmt>(stmt)) return ReadBranch(branch, region, depth + 1);
    if (const auto yield = As<YieldStmt>(stmt)) {
      return yield->value_.empty() ||
             (ack_prover_ && std::all_of(yield->value_.begin(), yield->value_.end(),
                                         [&](const ExprPtr& value) { return PlainExpression(value); }));
    }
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
    // Result values remain unknown after the branch. The event-only proof
    // can still inspect both control paths and all their commands.
    if ((!ack_prover_ && !branch->return_vars_.empty()) || !PlainExpression(branch->condition_)) return false;
    const auto incoming = coordinate_changes_.size();
    if (const auto result = As<ConstBool>(Evaluate(branch->condition_))) {
      const auto supported = result->value_
                                 ? Read(branch->then_body_, region, depth)
                                 : (!branch->else_body_ || Read(*branch->else_body_, region, depth));
      Restore(incoming);
      return supported;
    }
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

  // Only direct comparisons with the ready start identify first and later
  // visits of a proved positive-stride loop. Unknown coordinates still
  // contribute both branches.
  ExprPtr EvaluatePhase(const ExprPtr& expr) const {
    const auto comparison = As<BinaryExpr>(expr);
    if (!comparison || (!As<Eq>(expr) && !As<Ne>(expr))) return nullptr;
    for (const auto& phase : phases_) {
      const auto* loop = phase.loop;
      const auto matches = [&](const ExprPtr& iv, const ExprPtr& start) {
        if (iv.get() != loop->loop_var_.get()) return false;
        if (start == loop->start_) return true;
        const auto lhs = As<ConstInt>(start), rhs = As<ConstInt>(loop->start_);
        return lhs && rhs && lhs->dtype() == DataType::INDEX && rhs->dtype() == DataType::INDEX &&
               lhs->value_ == rhs->value_;
      };
      if (matches(comparison->left_, comparison->right_) || matches(comparison->right_, comparison->left_)) {
        return std::make_shared<ConstBool>(As<Eq>(expr) ? phase.first : !phase.first, expr->span_);
      }
    }
    return nullptr;
  }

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
      auto folded = EvaluatePhase(value);
      if (folded) {
        memo.emplace(value.get(), folded);
        return folded;
      }
      folded = FoldCoordinate(value, [&](const ExprPtr& operand) -> ExprPtr {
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
        (!ack_prover_ && (!loop->iter_args_.empty() || !loop->return_vars_.empty())) ||
        GetScalarDtype(loop->loop_var_) != DataType::INDEX || !PlainExpression(loop->start_) ||
        !PlainExpression(loop->stop_) || !PlainExpression(loop->step_)) {
      return false;
    }
    for (const auto& argument : loop->iter_args_) {
      if (!PlainExpression(argument->initValue_)) return false;
    }
    // Carried values are unknown at every visit. This does not hide branch
    // effects because predicates depending on such values take both paths.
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
      // In the lifetime proof, keep long outer recurrence symbolic and
      // concretize only a bounded number of short/parity-sensitive visits.
      const bool abstract_outer = ack_prover_ && body_depth == 1 && count > 4;
      if (count <= kConcreteVisitLimit && !first_visit && !abstract_outer) {
        return ReadConcreteLoop(loop, region, body_depth, start->value_, step->value_,
                                static_cast<size_t>(count));
      }
      return ReadRepeatedLoop(loop, region, body_depth, start, first_visit, false, count == 1);
    }
    if (ack_prover_ && ack_prover_->HasSafeNonnegativeLoopBounds(loop.get())) {
      return ReadRepeatedLoop(loop, region, body_depth, start, 0,
                              !ack_prover_->IsPositiveTrip(loop.get()),
                              ack_prover_->IsAtMostOneTrip(loop.get()));
    }
    if (fact == loops_.end()) {
      // Unknown sequential bounds admit a skipped visit and an arbitrary
      // number of executions. They do not authorize an IV-specific guard.
      return ReadRepeatedLoop(loop, region, body_depth, nullptr, 0, true, false);
    }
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
    // Use one transfer for all visits of a repeated parent. The incoming
    // queue state and candidate mask distinguish the first visit. Unknown
    // scalar coordinates overapproximate each original branch in that body.
    const bool model_phase = ack_prover_ && (As<ConstInt>(loop->start_) || As<Var>(loop->start_)) &&
                             ack_prover_->HasSafeNonnegativeLoopBounds(loop.get());
    const auto read = [&](Region& target, bool first) {
      Bind(loop->loop_var_.get(), (first || at_most_one) ? start : nullptr);
      if (model_phase) phases_.push_back({loop.get(), first});
      const bool supported = Read(loop->body_, target, depth);
      if (model_phase) phases_.pop_back();
      Restore(incoming);
      return supported;
    };
    if (model_phase) {
      repeat.first_body.emplace();
      if (!read(*repeat.first_body, true)) return false;
    }
    if ((!model_phase || !at_most_one) && !read(repeat.body, false)) return false;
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
    if (found->second && (!ack_prover_ || found->second->kind != StepKind::Payload)) {
      const auto candidate = bits_.find(stmt.get());
      RegionOp command;
      command.step = *found->second;
      command.candidate = candidate == bits_.end() ? 0 : candidate->second;
      command.original_command = command.candidate ? stmt.get() : nullptr;
      region.push_back(std::move(command));
    }
    return true;
  }
};

struct PlanPair {
  QueryQueues baseline;
  QueryQueues candidate;
  bool opaque = false;
};

using States = std::vector<PlanPair>;

class RegionalProof {
 public:
  RegionalProof(uint32_t removed, uint32_t removed_on_first_visit)
      : removed_(removed), removed_on_first_visit_(removed_on_first_visit) {}

  bool Accepts(const Region& program, bool scalar_serial) {
    States exits{{QueryQueues(scalar_serial), QueryQueues(scalar_serial)}};
    return Transfer(program, exits, 0) && std::all_of(exits.begin(), exits.end(), [](const auto& state) {
             return state.opaque || (state.baseline.AllConsumed() && state.candidate.AllConsumed());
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
        case RegionOp::Kind::Opaque:
          for (auto& state : states) {
            if (!state.opaque && !state.baseline.SameState(state.candidate)) {
              return false;
            }
            state.opaque = true;
          }
          break;
      }
    }
    return true;
  }

  bool Issue(const RegionOp& op, States& states, uint32_t first_visits) const {
    const auto& step = op.step;
    const auto removed = removed_ | (removed_on_first_visit_ & first_visits);
    for (auto& state : states) {
      if (state.opaque) {
        if (removed & op.candidate) {
          return false;
        }
        continue;
      }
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
        key.push_back(state.opaque);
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
    const auto& first_body = loop.first_body ? *loop.first_body : loop.body;
    if (!Transfer(first_body, states, first_visits | loop.first_visit_candidates)) return false;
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
  std::map<const ForStmt*, const ForStmt*> rewritten_loops;

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    auto rewritten = SyncStatementMutator::VisitStmt_(loop);
    if (rewritten != loop) {
      rewritten_loops.emplace(loop.get(), As<ForStmt>(rewritten).get());
    }
    return rewritten;
  }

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
    const auto available = kReplayCandidateLimit - candidates.size();
    if (!available) break;
    // Oversized entries stay in the replay as ordinary physical commands.
    if (handoff.commands.size() > 2 * available) continue;
    auto units = ReadHandoff(handoff.commands, core);
    if (units.size() > available) continue;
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

  // A command inside an opaque or pruned subtree was not replayed. Its
  // removal is unavailable even if every other comparison succeeds.
  const auto inspected = program.InspectedCommands();
  uint32_t eligible = 0;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto& commands = candidates[i].commands;
    if (std::all_of(commands.begin(), commands.end(), [&](const StmtPtr& stmt) {
          return inspected.count(stmt.get()) != 0;
        })) {
      eligible |= uint32_t{1} << i;
    }
  }
  eligible &= ~program.hidden_candidates;
  if (!eligible) return;

  // Try removing the full handoff and all-but-one before greedy removal.
  // Redundant services can depend on each other as a group.
  const auto all = eligible;
  const auto accepts = [&](uint32_t mask, uint32_t first = 0) {
    if ((mask | first) & ~eligible) {
      return false;
    }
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
      const auto bit = uint32_t{1} << i;
      if (!(eligible & bit)) continue;
      removed = all & ~bit;
      if (accepts(removed)) break;
      removed = 0;
    }
  }
  if (!removed) {
    for (size_t i = candidates.size(); i-- > 0;) {
      const auto bit = uint32_t{1} << i;
      if (!(eligible & bit)) continue;
      const auto trial = removed | bit;
      if (accepts(trial)) removed = trial;
    }
  }
  uint32_t first_only = 0;
  auto guard_budget = guard_node_limit / kFirstVisitGuardNodes;
  for (size_t i = 0; i < candidates.size() && guard_budget; ++i) {
    const auto bit = uint32_t{1} << i;
    if (!(eligible & bit) || (removed & bit) || !candidates[i].repeated_parent) continue;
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

void ReduceClosedPrefixAcks(PhysicalSyncRealization& result, const std::string& target,
                            const std::vector<std::array<StmtPtr, 2>>& acks,
                            const SyncControlRangeProver& prover,
                            std::vector<HandoffEntry>& handoffs,
                            std::map<const ForStmt*, HandoffLoop>& loops) {
  if (acks.empty()) return;
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  if (!contract.set_completes_source_prefix || !contract.wait_consumes_before_advance) return;
  const auto body = As<SeqStmts>(result.function->body_);
  if (!body) return;

  std::map<const Stmt*, uint32_t> bits;
  const auto count = std::min(acks.size(), kReplayCandidateLimit);
  for (size_t i = 0; i < count; ++i) {
    for (const auto& command : acks[i]) {
      if (!bits.emplace(command.get(), uint32_t{1} << i).second) return;
    }
  }
  const std::map<const ForStmt*, HandoffLoop> no_loops;
  const std::map<const ForStmt*, uint32_t> no_visit_candidates;
  RegionalProgram program(result.function->func_type_, target, bits, no_loops, no_visit_candidates, &prover);
  if (!program.Build(body) || program.has_opaque) return;

  uint32_t eligible = 0;
  const auto inspected = program.InspectedCommands();
  for (size_t i = 0; i < count; ++i) {
    if (inspected.count(acks[i][0].get()) && inspected.count(acks[i][1].get())) {
      eligible |= uint32_t{1} << i;
    }
  }
  if (!eligible) return;
  const auto accepts = [&](uint32_t proposed) {
    return RegionalProof(proposed, 0).Accepts(program.region, contract.scalar_prefix_serialized);
  };
  auto removed = eligible;
  if (!accepts(removed)) {
    removed = 0;
    for (size_t i = 0; i < count; ++i) {
      const auto bit = uint32_t{1} << i;
      if ((eligible & bit) && accepts(removed | bit)) removed |= bit;
    }
  }
  if (!removed) return;

  size_t removed_pairs = 0;
  for (size_t i = 0; i < count; ++i) {
    if (removed & (uint32_t{1} << i)) ++removed_pairs;
  }
  const std::map<const Stmt*, const ForStmt*> no_guards;
  RemoveHandoffCommands rewrite(bits, removed, no_guards);
  const auto reduced = rewrite.VisitStmt(body);
  if (rewrite.RemovedSites() != 2 * removed_pairs || removed_pairs > result.set_sites ||
      removed_pairs > result.wait_sites) {
    return;
  }
  auto function = MutableCopy(result.function);
  function->body_ = reduced;
  result.function = std::move(function);
  result.set_sites -= removed_pairs;
  result.wait_sites -= removed_pairs;
  result.closed_prefix_removed_ack_pairs += removed_pairs;

  // Subsequent payload-preserving handoff reduction must start from this
  // schedule. It cannot assume completion from the removed acknowledgments.
  for (const auto& [before, after] : rewrite.rewritten_loops) {
    if (auto fact = loops.extract(before); !fact.empty()) {
      fact.key() = after;
      loops.insert(std::move(fact));
    }
  }
  for (auto& handoff : handoffs) {
    auto& commands = handoff.commands;
    commands.erase(std::remove_if(commands.begin(), commands.end(), [&](const StmtPtr& command) {
                     const auto bit = bits.find(command.get());
                     return bit != bits.end() && (bit->second & removed);
                   }),
                   commands.end());
  }
}

}  // namespace pypto::ir::sync
