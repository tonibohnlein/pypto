/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include "src/ir/transforms/utils/physical_loop_return.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/finite_vec_scalar_flow.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"

namespace pypto::ir::sync {
namespace {

using Step = replay::Step;
using Kind = replay::StepKind;
using EventKey = std::tuple<PipeType, PipeType, int>;
constexpr size_t kExhaustiveInvocations = 64;
constexpr size_t kReplayBudget = 262144;
constexpr size_t kCandidateLimit = 8;
constexpr size_t kInductionStateLimit = 128;

EventKey Key(const Step& step) {
  return {step.direction.first, step.direction.second, step.id};
}

class Commands {
 public:
  Commands(FunctionType core, const std::string& target)
      : core_(core), execution_(backend::RequireLocalSyncExecutionContract(target)) {}

  std::optional<Step> Read(const CallPtr& call) const { return ReadPhysicalSyncStep(call, core_, execution_); }

  StmtPtr Issue(Step step, const Span& span) const {
    return std::make_shared<EvalStmt>(PhysicalSyncCommandCall(step, core_, span, execution_), span);
  }

 private:
  FunctionType core_;
  const backend::LocalSyncExecutionContract& execution_;

};

bool LiteralGuard(const IfStmtPtr& guard, const ForStmtPtr& loop, const LiteralIndexLoop& frame, bool set,
                  size_t& work) {
  FiniteScalarFacts values;
  for (int64_t visit = 0; visit < frame.count; ++visit) {
    values[loop->loop_var_.get()] = frame.At(visit, guard->span_);
    size_t expression_work = 0;
    const auto taken = As<ConstBool>(FoldFiniteScalarValue(guard->condition_, values, expression_work, 0));
    work += expression_work;
    CHECK(work <= kReplayBudget) << "Loop return guard nomination exceeded its proof budget";
    if (!taken || taken->value_ != (set ? visit + 1 < frame.count : visit != 0)) {
      return false;
    }
  }
  return true;
}

bool IsIndexValue(const ExprPtr& value) {
  const auto type = As<ScalarType>(value->GetType());
  return type && type->dtype_ == DataType::INDEX && (As<ConstInt>(value) || As<Var>(value));
}

bool IsSupportedRuntimeFrame(const ForStmtPtr& loop) {
  return loop->kind_ == ForKind::Sequential && loop->attrs_.empty() && loop->iter_args_.empty() &&
         loop->return_vars_.empty() && loop->body_->yield_values_.empty() &&
         loop->hardware_loop_policy_ == HardwareLoopPolicy::Auto && IsIndexValue(loop->loop_var_) &&
         IsIndexValue(loop->start_) && IsIndexValue(loop->stop_) && IsIndexValue(loop->step_);
}

// Only consider an innermost loop with one direct wait and one direct set
// guarded at their original body cuts. The old finite path keeps its literal,
// outermost-only selection. Experimental replay also certifies slot and
// activation differences in runtime-dependent literal-step scopes.
class LoopReturnInventory final : public IRVisitor {
 public:
  LoopReturnInventory(const Commands& commands, bool experimental)
      : commands_(commands), experimental_(experimental) {}
  std::map<EventKey, size_t> uses;
  std::vector<LoopReturnTrial> candidates;
  void VisitExpr(const ExprPtr&) override {}
  void VisitStmt(const StmtPtr& stmt) override {
    CHECK(depth_ < 64 && ++statement_work_ <= kReplayBudget)
        << "Loop return inventory exceeded its statement budget";
    ++depth_;
    IRVisitor::VisitStmt(stmt);
    --depth_;
  }

 protected:
  void VisitStmt_(const ForStmtPtr& loop) override {
    const size_t nested_begin = loops_seen_++;
    const bool at_root = inside_.empty();
    CHECK(inside_.size() < 64) << "Loop return inventory exceeded its nesting budget";
    inside_.emplace_back();
    enclosing_.push_back(loop);
    VisitControlFlowBody(loop->body_);
    enclosing_.pop_back();
    auto uses_inside = std::move(inside_.back());
    inside_.pop_back();
    if ((!experimental_ && !at_root) || loops_seen_ != nested_begin + 1 || !loop->body_->stmts_) {
      return;
    }
    const auto frame = LiteralIndexLoop::From(loop.get(), kFiniteScalarScanVisits);
    if ((!experimental_ && (!frame || frame->count < 4)) ||
        (experimental_ && !IsSupportedRuntimeFrame(loop))) {
      return;
    }
    FindGuards(loop, frame, uses_inside);
  }

  void VisitStmt_(const EvalStmtPtr& stmt) override {
    const auto step = commands_.Read(As<Call>(stmt->expr_));
    if (step && step->kind != Kind::Barrier) {
      const auto key = Key(*step);
      ++uses[key];
      for (auto& scope : inside_) {
        ++scope[key];
      }
    }
  }

 private:
  const Commands& commands_;
  bool experimental_;
  size_t loops_seen_ = 0;
  size_t work_ = 0;
  size_t depth_ = 0;
  size_t statement_work_ = 0;
  std::vector<ForStmtPtr> enclosing_;
  std::vector<std::map<EventKey, size_t>> inside_;

  void FindGuards(const ForStmtPtr& loop, const std::optional<LiteralIndexLoop>& frame,
                  const std::map<EventKey, size_t>& uses_inside) {
    std::map<EventKey, std::pair<StmtPtr, StmtPtr>> guards;
    for (const auto& stmt : loop->body_->stmts_->stmts_) {
      const auto branch = As<IfStmt>(stmt);
      if (!branch || branch->HasElse() || !branch->return_vars_.empty() ||
          !branch->then_body_->yield_values_.empty()) {
        continue;
      }
      const auto& body = branch->then_body_->stmts_;
      const auto eval = body && body->stmts_.size() == 1 ? As<EvalStmt>(body->stmts_.front()) : nullptr;
      const auto step = eval ? commands_.Read(As<Call>(eval->expr_)) : std::nullopt;
      if (!step || step->kind == Kind::Barrier || uses_inside.at(Key(*step)) != 2) {
        continue;
      }
      const bool set = step->kind == Kind::Set;
      if (!experimental_ && !LiteralGuard(branch, loop, *frame, set, work_)) {
        continue;
      }
      auto& [wait_guard, set_guard] = guards[Key(*step)];
      (set ? set_guard : wait_guard) = stmt;
    }
    for (const auto& [event, sites] : guards) {
      if (sites.first && sites.second) {
        const auto parent = enclosing_.empty() ? nullptr : enclosing_.back();
        candidates.push_back({nullptr, loop, parent, sites.first, sites.second, event, -1,
                              frame ? frame->count : 0});
      }
    }
  }
};

class PrimeAndDrainLoopEvent final : public SyncStatementMutator {
 public:
  PrimeAndDrainLoopEvent(const LoopReturnTrial& trial, const Commands& commands, bool guard_empty)
      : trial_(trial), commands_(commands), guard_empty_(guard_empty) {}

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    if (loop == trial_.enclosing) {
      return Wrap(loop, SyncStatementMutator::VisitStmt_(loop));
    }
    if (loop != trial_.loop) {
      return SyncStatementMutator::VisitStmt_(loop);
    }
    auto body = MutableCopy(loop->body_->stmts_);
    for (auto& stmt : body->stmts_) {
      if (stmt == trial_.wait_guard || stmt == trial_.set_guard) {
        stmt = As<IfStmt>(stmt)->then_body_->stmts_;
      }
    }
    auto steady = MutableCopy(loop);
    steady->body_ = loop->body_->WithStmts(body);
    if (trial_.enclosing) {
      return steady;
    }
    return Wrap(loop, steady);
  }

  StmtPtr Wrap(const ForStmtPtr& loop, const StmtPtr& steady) const {
    const auto [source, destination, id] = trial_.event;
    const auto& span = loop->span_;
    std::vector<StmtPtr> rewritten{commands_.Issue({Kind::Set, {source, destination}, id}, span), steady,
                                   commands_.Issue({Kind::Wait, {source, destination}, id}, span)};
    if (!guard_empty_) {
      return SeqStmts::Flatten(std::move(rewritten), span);
    }
    const auto nonempty = std::make_shared<Lt>(loop->start_, loop->stop_, DataType::BOOL, span);
    return std::make_shared<IfStmt>(nonempty, std::make_shared<ControlFlowBody>(std::move(rewritten), std::vector<ExprPtr>{}, span),
                                    std::make_shared<ControlFlowBody>(span), std::vector<VarPtr>{}, span);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& stmt) override {
    auto step = commands_.Read(As<Call>(stmt->expr_));
    if (!step || step->kind == Kind::Barrier || Key(*step) != trial_.event ||
        trial_.external_id == std::get<2>(trial_.event)) {
      return stmt;
    }
    // A lexical drain is not a causal dependency back to the producer.
    // Recolor every external use as one group before attempting replay.
    step->id = trial_.external_id;
    return commands_.Issue(*step, stmt->span_);
  }

 private:
  const LoopReturnTrial& trial_;
  const Commands& commands_;
  bool guard_empty_;
};

bool CanWrapEnclosing(const LoopReturnTrial& candidate) {
  const auto& enclosing = candidate.enclosing;
  if (!enclosing || !IsSupportedRuntimeFrame(enclosing)) {
    return false;
  }
  // Qualification also requires a positive inner trip count at every entry.
  const auto& body = enclosing->body_->stmts_->stmts_;
  return std::find(body.begin(), body.end(), candidate.loop) != body.end();
}

std::vector<LoopReturnTrial> BuildTrials(const FunctionPtr& owner, const std::string& target,
                                        const std::optional<std::vector<int>>& eligible,
                                        const SyncNativeReservations& native, bool experimental) {
  const Commands commands(owner->func_type_, target);
  LoopReturnInventory inventory(commands, experimental);
  inventory.VisitStmt(owner->body_);
  std::stable_sort(inventory.candidates.begin(), inventory.candidates.end(), [](const auto& a, const auto& b) {
    return a.literal_visits > b.literal_visits;
  });
  std::vector<LoopReturnTrial> result;
  const auto emit = [&](LoopReturnTrial trial) {
    if (result.size() >= kCandidateLimit) {
      return;
    }
    auto function = MutableCopy(owner);
    const auto& boundary = trial.enclosing ? trial.enclosing : trial.loop;
    const bool guard_empty =
        experimental && !LiteralIndexLoop::From(boundary.get(), std::numeric_limits<int64_t>::max());
    function->body_ = PrimeAndDrainLoopEvent(trial, commands, guard_empty).VisitStmt(owner->body_);
    trial.function = std::move(function);
    result.push_back(std::move(trial));
  };
  for (auto candidate : inventory.candidates) {
    const auto [source, destination, id] = candidate.event;
    const auto pool = SyncEligibleIds(owner, target, {source, destination}, eligible, native);
    if (std::find(pool.begin(), pool.end(), id) == pool.end()) {
      continue;
    }
    candidate.external_id = id;
    if (inventory.uses.at(candidate.event) > 2) {
      const auto free = std::find_if(pool.begin(), pool.end(), [&](int other) {
        return !inventory.uses.count({source, destination, other});
      });
      if (free == pool.end()) {
        continue;
      }
      candidate.external_id = *free;
    }
    if (experimental && CanWrapEnclosing(candidate)) {
      emit(candidate);
    }
    candidate.enclosing.reset();
    emit(std::move(candidate));
    if (!experimental || result.size() >= kCandidateLimit) {
      break;
    }
  }
  return result;
}

struct InvocationCase {
  FiniteScalarFacts facts;
  std::optional<int64_t> block;
  std::optional<int64_t> launch_count;
};

class CallFreeOperands final : public IRVisitor {
 public:
  void VisitExpr(const ExprPtr& expr) override {
    CHECK(depth_ < 64 && ++work_ <= 512) << "Loop return operand proof exceeded its budget";
    CHECK(!As<Call>(expr) && !As<Submit>(expr)) << "Loop return replay cannot qualify nested expression effects";
    ++depth_;
    IRVisitor::VisitExpr(expr);
    --depth_;
  }

 private:
  size_t depth_ = 0;
  size_t work_ = 0;
};

// Walk backwards from command and payload control. Binding verification has
// already established that each contributing SSA definition dominates its use.
class ReplayControlUses final : public IRVisitor {
 public:
  explicit ReplayControlUses(const FunctionPtr& owner) {
    VisitStmt(owner->body_);
    for (size_t i = 0; i < pending_.size(); ++i) {
      const auto found = definitions_.find(pending_[i]);
      if (found == definitions_.end()) continue;
      const auto& assignment = found->second;
      if (const auto call = As<Call>(assignment->value_)) {
        const bool block = IsOp(call, "buffer.get_block_idx");
        const bool width = IsOp(call, "buffer.get_block_num");
        CHECK((block || width) && call->args_.empty() && call->attrs_.empty() && call->kwargs_.empty() &&
              IsIndexValue(assignment->var_) && GetScalarDtype(call) == DataType::INDEX)
            << "Loop return cannot bound a control definition with expression effects";
        needs_block |= block;
        needs_width |= width;
      } else {
        Read(assignment->value_);
      }
    }
  }

  bool Contains(const Var* var) const { return variables_.count(var) != 0; }

  // Look through only value-preserving definitions for guard matching. A
  // dispatch query remains its own SSA value, even if two queries look alike.
  ExprPtr Definition(const ExprPtr& value) const {
    auto current = value;
    size_t depth = 0;
    while (const auto var = As<Var>(current)) {
      const auto found = definitions_.find(var.get());
      if (found == definitions_.end() || As<Call>(found->second->value_)) break;
      CHECK(++depth < 64) << "Loop return control alias chain exceeds its proof budget";
      const auto& rhs = found->second->value_;
      CHECK(GetScalarDtype(rhs) == GetScalarDtype(var))
          << "Loop return control definition changes scalar type";
      current = rhs;
    }
    return current;
  }

  bool needs_block = false;
  bool needs_width = false;

 private:
  std::unordered_set<const Var*> variables_;
  std::vector<const Var*> pending_;
  std::unordered_map<const Var*, AssignStmtPtr> definitions_;

  void Read(const ExprPtr& expr) {
    CallFreeOperands{}.VisitExpr(expr);
    VisitExpr(expr);
  }

  void VisitVarLike_(const VarPtr& var) override {
    if (variables_.insert(var.get()).second) pending_.push_back(var.get());
  }

  void VisitStmt_(const AssignStmtPtr& assignment) override {
    if (As<ScalarType>(assignment->var_->GetType())) definitions_.emplace(assignment->var_.get(), assignment);
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    Read(branch->condition_);
    VisitStmt(branch->then_body_->stmts_);
    VisitStmt(branch->else_body_->stmts_);
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    Read(loop->start_);
    Read(loop->stop_);
    Read(loop->step_);
    VisitStmt(loop->body_->stmts_);
  }

  void VisitStmt_(const EvalStmtPtr&) override {}
  void VisitStmt_(const ReturnStmtPtr&) override {}
};

// Replay the whole physical owner, so a prime that captures preceding work
// and a drain that gates later work are checked at their real payload cuts.
using PayloadFrontiers = std::vector<std::pair<const Call*, replay::Ranks>>;

std::optional<Step> ReadPayloadStep(const CallPtr& call, FunctionType core, const std::string& target) {
  CallFreeOperands effects;
  for (const auto& operand : call->args_) effects.VisitExpr(operand);
  if (backend::QualifyBufferSyncNonPayload(call, target)) return std::nullopt;
  const auto operation = backend::QualifyBufferSyncOperation(call, core, target);
  const auto& implementation = operation.Implementation();
  CHECK(implementation.ImplicitEffects().empty() && implementation.Claims().empty())
      << "Loop return replay cannot qualify native resource effects";
  const auto pipe = implementation.Pipe();
  return Step{Kind::Payload, {pipe, pipe}};
}

class InvocationReplay {
 public:
  InvocationReplay(const FunctionPtr& owner, const std::string& target, const InvocationCase& invocation,
                   const ReplayControlUses& controls, const LoopReturnTrial* incumbent, size_t& shared_work,
                   bool& exceeded_budget)
      : owner_(owner),
        target_(target),
        facts_(invocation.facts),
        invocation_(invocation),
        incumbent_(incumbent),
        controls_(controls),
        shared_work_(shared_work),
        exceeded_budget_(exceeded_budget),
        commands_(owner->func_type_, target),
        queues_(true) {}

  PayloadFrontiers Run() {
    Read(owner_->body_, 0);
    CHECK(queues_.AllConsumed()) << "Loop return replay left an event published";
    return std::move(payloads_);
  }

  bool HasRecurrence() {
    recurrence_only_ = true;
    Read(owner_->body_, 0);
    return repeated_in_scope;
  }

  size_t visits = 0;
  bool repeated_in_scope = false;

 private:
  const FunctionPtr& owner_;
  const std::string& target_;
  FiniteScalarFacts facts_;
  const InvocationCase& invocation_;
  const LoopReturnTrial* incumbent_;
  const ReplayControlUses& controls_;
  size_t& shared_work_;
  bool& exceeded_budget_;
  Commands commands_;
  replay::QueryQueues queues_;
  PayloadFrontiers payloads_;
  std::vector<size_t> ordinal_at_cut_{0};
  bool terminal_barrier_ = false;
  bool recurrence_only_ = false;
  bool target_first_ = false;
  bool target_last_ = false;

  ExprPtr Value(const ExprPtr& expr) {
    size_t work = 0;
    auto result = FoldFiniteScalarValue(expr, facts_, work, 0);
    shared_work_ += work;
    exceeded_budget_ |= shared_work_ > kReplayBudget;
    CHECK(shared_work_ <= kReplayBudget) << "Loop return scalar replay exceeded its proof budget";
    return result;
  }

  void Issue(Step step, const Call* payload = nullptr) {
    if (payload) {
      auto prefix = queues_.IssuePrefix(step.direction.second);
      // Map command-tape positions to stable payload ordinals. Added primes
      // and drains must not look like changes merely because they shift a cut.
      for (auto& rank : prefix) {
        const auto ordinal = ordinal_at_cut_.at(rank);
        INTERNAL_CHECK(rank == 0 || ordinal != 0) << "Loop return frontier does not identify a payload";
        rank = ordinal;
      }
      payloads_.emplace_back(payload, prefix);
    }
    CHECK(queues_.Apply(step)) << "Loop return event reused a bank before its previous wait completed";
    ordinal_at_cut_.push_back(payload ? payloads_.size() : 0);
  }

  void ReadCall(const CallPtr& call, size_t depth) {
    if (recurrence_only_) return;
    if (const auto command = commands_.Read(call)) {
      Issue(*command);
      return;
    }
    if (IsOp(call, "system.bar_all")) {
      CHECK(depth == 0 && call->args_.empty()) << "Loop return replay requires a terminal full barrier";
      terminal_barrier_ = true;
      return;
    }
    if (const auto payload = ReadPayloadStep(call, owner_->func_type_, target_)) {
      Issue(*payload, call.get());
    }
  }

  void ReadLoop(const ForStmtPtr& loop, size_t depth) {
    CHECK(loop->kind_ == ForKind::Sequential && loop->iter_args_.empty() && loop->return_vars_.empty() &&
              loop->body_->yield_values_.empty() && loop->hardware_loop_policy_ == HardwareLoopPolicy::Auto &&
              loop->attrs_.empty()) << "Loop return replay requires ordinary loops without carries";
    const auto start = As<ConstInt>(Value(loop->start_));
    const auto stop = As<ConstInt>(Value(loop->stop_));
    const auto step = As<ConstInt>(Value(loop->step_));
    CHECK(start && stop && step && start->dtype() == DataType::INDEX && stop->dtype() == DataType::INDEX &&
              step->dtype() == DataType::INDEX && step->value_ > 0)
        << "Loop return replay cannot bound an original induction coordinate";
    if (start->value_ >= stop->value_) {
      return;
    }
    auto bound = MutableCopy(loop);
    bound->start_ = start;
    bound->stop_ = stop;
    bound->step_ = step;
    const auto frame = LiteralIndexLoop::From(bound.get(), std::numeric_limits<int64_t>::max());
    CHECK(frame) << "Loop return exceeds the bounded nonwrapping visit proof";
    if (!recurrence_only_ && frame->count > kFiniteScalarScanVisits) {
      exceeded_budget_ = true;
      CHECK(false) << "Loop return exceeds the bounded visit replay budget";
    }
    const bool target = incumbent_ && incumbent_->loop == loop;
    const bool scope =
        incumbent_ && loop == (incumbent_->enclosing ? incumbent_->enclosing : incumbent_->loop);
    const size_t entry_visits = visits;
    if (target) {
      visits += static_cast<size_t>(recurrence_only_ ? std::min<int64_t>(frame->count, 2) : frame->count);
    }
    if (target && recurrence_only_) {
      repeated_in_scope |= scope && visits - entry_visits >= 2;
      return;
    }
    const auto incoming = facts_;
    for (int64_t ordinal = 0; ordinal < frame->count; ++ordinal) {
      facts_[loop->loop_var_.get()] = frame->At(ordinal, loop->span_);
      if (target) {
        target_first_ = ordinal == 0;
        target_last_ = ordinal + 1 == frame->count;
      }
      Read(loop->body_->stmts_, depth + 1);
      facts_ = incoming;
      if (recurrence_only_ && (repeated_in_scope || (scope && visits - entry_visits >= 2))) break;
    }
    repeated_in_scope |= scope && visits - entry_visits >= 2;
  }

  void Read(const StmtPtr& stmt, size_t depth) {
    if (!stmt || (recurrence_only_ && repeated_in_scope)) return;
    exceeded_budget_ |= ++shared_work_ > kReplayBudget;
    CHECK(depth < 64 && !exceeded_budget_) << "Loop return exceeded its invocation replay budget";
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        Read(child, depth);
      }
      return;
    }
    if (const auto returned = As<ReturnStmt>(stmt)) {
      CallFreeOperands effects;
      for (const auto& value : returned->value_) {
        effects.VisitExpr(value);
      }
      CHECK(depth == 0) << "Loop return replay requires an unconditional exit";
      terminal_barrier_ = true;
      return;
    }
    CHECK(!terminal_barrier_) << "Loop return replay encountered work after the invocation tail";
    if (const auto branch = As<IfStmt>(stmt)) {
      const auto taken = As<ConstBool>(Value(branch->condition_));
      if (incumbent_ && (branch == incumbent_->wait_guard || branch == incumbent_->set_guard)) {
        CHECK(taken && taken->value_ == !(branch == incumbent_->wait_guard ? target_first_ : target_last_))
            << "Loop return guards do not give first/last visit coverage";
      }
      CHECK(taken && branch->return_vars_.empty() && branch->then_body_->yield_values_.empty() &&
                branch->else_body_->yield_values_.empty())
          << "Loop return replay cannot qualify a branch activation";
      const auto facts = facts_;
      Read((taken->value_ ? branch->then_body_ : branch->else_body_)->stmts_, depth + 1);
      facts_ = facts;
    } else if (const auto loop = As<ForStmt>(stmt)) {
      ReadLoop(loop, depth);
    } else if (const auto assignment = As<AssignStmt>(stmt)) {
      if (const auto call = As<Call>(assignment->value_)) {
        CHECK(!commands_.Read(call)) << "Loop return replay cannot qualify a synchronization expression";
        ReadCall(call, depth);
        const auto coordinate = IsOp(call, "buffer.get_block_idx") ? invocation_.block
                              : IsOp(call, "buffer.get_block_num") ? invocation_.launch_count
                                                                    : std::nullopt;
        if (coordinate) {
          CHECK(IsIndexValue(assignment->var_) && call->args_.empty())
              << "Loop return cannot bind malformed dispatch coordinates";
          facts_.emplace(assignment->var_.get(),
                         std::make_shared<ConstInt>(*coordinate, DataType::INDEX, assignment->span_));
        }
      } else {
        CallFreeOperands{}.VisitExpr(assignment->value_);
        if (controls_.Contains(assignment->var_.get())) {
          const auto value = Value(assignment->value_);
          CHECK(value) << "Loop return replay cannot qualify a scalar assignment";
          facts_.emplace(assignment->var_.get(), value);
        }
      }
    } else if (const auto eval = As<EvalStmt>(stmt)) {
      const auto call = As<Call>(eval->expr_);
      CHECK(call) << "Loop return replay cannot qualify an effectful statement";
      ReadCall(call, depth);
    } else {
      CHECK(false) << "Loop return replay cannot qualify " << stmt->TypeName();
    }
  }
};

std::optional<std::vector<InvocationCase>> EnumerateInvocations(
    const FunctionPtr& owner, const SyncParameterBounds& parameters, const ReplayControlUses& controls,
    const std::optional<std::pair<int64_t, int64_t>>& blocks, std::optional<int64_t> launch_count) {
  std::vector<FiniteScalarFacts> cases(1);
  for (const auto& [position, range] : parameters) {
    const auto& parameter = owner->params_[position];
    const auto [first, last] = range;
    if (!controls.Contains(parameter.get())) continue;
    const auto count = __int128(last) - first + 1;
    if (count * cases.size() > kExhaustiveInvocations) return std::nullopt;
    std::vector<FiniteScalarFacts> expanded;
    for (const auto& prior : cases) {
      for (int64_t i = 0; i < count; ++i) {
        auto one = prior;
        one.emplace(parameter.get(), std::make_shared<ConstInt>(first + i, DataType::INDEX, parameter->span_));
        expanded.push_back(std::move(one));
      }
    }
    cases = std::move(expanded);
  }
  if (!controls.needs_block) {
    std::vector<InvocationCase> invocation_cases;
    invocation_cases.reserve(cases.size());
    for (auto& facts : cases) {
      invocation_cases.push_back({std::move(facts), std::nullopt, launch_count});
    }
    return invocation_cases;
  }
  const auto [first, last] = *blocks;
  const auto count = __int128(last) - first + 1;
  if (count * cases.size() > kExhaustiveInvocations) return std::nullopt;
  std::vector<InvocationCase> invocation_cases;
  for (const auto& facts : cases) {
    for (int64_t i = 0; i < count; ++i) {
      invocation_cases.push_back({facts, first + i, launch_count});
    }
  }
  return invocation_cases;
}

void ReplayCandidate(const FunctionPtr& owner, const std::string& target, const LoopReturnTrial& trial,
                     const ReplayControlUses& controls, const std::vector<InvocationCase>& invocations,
                     size_t& work, bool& exceeded_budget, LoopReturnQualification& result) {
  bool repeated_in_scope = false;
  for (const auto& invocation : invocations) {
    InvocationReplay original(owner, target, invocation, controls, &trial, work, exceeded_budget);
    InvocationReplay candidate(trial.function, target, invocation, controls, nullptr, work, exceeded_budget);
    const auto expected = original.Run();
    const auto actual = candidate.Run();
    CHECK(expected == actual) << "Loop return changed a payload completion frontier";
    repeated_in_scope |= original.repeated_in_scope;
    ++(original.visits == 0 ? result.empty : original.visits == 1 ? result.single : result.repeated);
  }
  CHECK(result.single || result.repeated) << "no active original visits in the proved invocation domain";
  CHECK(repeated_in_scope) << "no recurring visit within the selected event reuse scope";
  result.function = trial.function;
  result.reason = "same whole-owner payload completion frontiers and retired event banks";
  result.selected = true;
}

// Comparisons can be written in either order and through dominating aliases.
// Positive stride makes i != start equivalent to i > start on every visit.
class RuntimeGuards {
 public:
  RuntimeGuards(const LoopReturnTrial& trial, const ReplayControlUses& controls,
                const SyncControlRangeProver& ranges)
      : trial_(trial), controls_(controls), ranges_(ranges) {}

  bool Accepted() const {
    const auto& loop = trial_.loop;
    const auto wait = controls_.Definition(As<IfStmt>(trial_.wait_guard)->condition_);
    const auto set = controls_.Definition(As<IfStmt>(trial_.set_guard)->condition_);
    const auto unequal = As<Ne>(wait);
    if (!Less(wait, loop->start_, loop->loop_var_) &&
        !(unequal && ((Same(unequal->left_, loop->start_) && Same(unequal->right_, loop->loop_var_)) ||
                      (Same(unequal->right_, loop->start_) && Same(unequal->left_, loop->loop_var_))))) {
      return false;
    }
    const auto [left, right] = Operands(set);
    if (!left || !right) return false;
    const auto lhs = controls_.Definition(left);
    const auto rhs = controls_.Definition(right);
    if (Same(lhs, loop->loop_var_)) {
      const auto stop = ranges_.LookupAtCut(loop.get(), loop->stop_);
      const auto step = ranges_.LookupAtCut(loop.get(), loop->step_);
      if (const auto sub = As<Sub>(rhs);
          sub && IsIndex(rhs) && Same(sub->left_, loop->stop_) && Same(sub->right_, loop->step_)) {
        return stop && step && __int128(stop->lo) - step->hi >= std::numeric_limits<int64_t>::min();
      }
      const auto literal = As<ConstInt>(rhs);
      return literal && IsIndex(rhs) && stop && stop->is_const() && step && step->is_const() &&
             __int128(stop->lo) - step->lo == literal->value_;
    }
    const auto add = As<Add>(lhs);
    // The native loop's final increment was already proved representable.
    return add && IsIndex(lhs) && Same(rhs, loop->stop_) &&
           ((Same(add->left_, loop->loop_var_) && Same(add->right_, loop->step_)) ||
            (Same(add->right_, loop->loop_var_) && Same(add->left_, loop->step_)));
  }

 private:
  const LoopReturnTrial& trial_;
  const ReplayControlUses& controls_;
  const SyncControlRangeProver& ranges_;

  static bool IsIndex(const ExprPtr& value) {
    const auto type = As<ScalarType>(value->GetType());
    return type && type->dtype_ == DataType::INDEX;
  }

  bool Same(const ExprPtr& a, const ExprPtr& b) const {
    const auto lhs = controls_.Definition(a);
    const auto rhs = controls_.Definition(b);
    if (!IsIndex(lhs) || !IsIndex(rhs)) return false;
    if (lhs == rhs) return true;
    const auto left = As<ConstInt>(lhs), right = As<ConstInt>(rhs);
    return left && right && left->value_ == right->value_;
  }

  static std::pair<ExprPtr, ExprPtr> Operands(const ExprPtr& condition) {
    if (const auto lt = As<Lt>(condition)) return {lt->left_, lt->right_};
    if (const auto gt = As<Gt>(condition)) return {gt->right_, gt->left_};
    return {};
  }

  bool Less(const ExprPtr& condition, const ExprPtr& a, const ExprPtr& b) const {
    const auto [left, right] = Operands(condition);
    return left && right && Same(left, a) && Same(right, b);
  }
};

struct QueuePair {
  replay::QueryQueues baseline{true, true};
  replay::QueryQueues candidate{true, true};
};
using QueueStates = std::vector<QueuePair>;

class QueueStateSet {
 public:
  void Include(QueueStates states, QueueStates* fresh = nullptr) {
    for (auto& state : states) {
      auto key = replay::QueryQueues::Canonicalize(state.baseline, state.candidate);
      if (!keys_.insert(std::move(key)).second) continue;
      CHECK(keys_.size() <= kInductionStateLimit) << "Loop return induction exceeded its state budget";
      if (fresh) fresh->push_back(state);
      states_.push_back(std::move(state));
    }
  }

  QueueStates Take() { return std::move(states_); }

 private:
  std::set<std::vector<size_t>> keys_;
  QueueStates states_;
};

// Induct over queue states at the loop header. Fresh ranks are larger than all
// live ranks, and transfers only copy, compare or take their maxima. A jointly
// normalized state seen before therefore has the same successors for every
// remaining visit. Each possible exit is propagated to the end of the owner.
class RuntimeReturnProof {
 public:
  RuntimeReturnProof(const FunctionPtr& owner, const std::string& target, const LoopReturnTrial& trial,
                     const SyncControlRangeProver& ranges)
      : owner_(owner),
        target_(target),
        trial_(trial),
        ranges_(ranges),
        commands_(owner->func_type_, target),
        set_{Kind::Set, {std::get<0>(trial.event), std::get<1>(trial.event)}, std::get<2>(trial.event)},
        wait_{Kind::Wait, set_.direction, set_.id} {}

  void Run(const ReplayControlUses& controls) {
    Trips(trial_.loop);
    CHECK(RuntimeGuards(trial_, controls, ranges_).Accepted())
        << "Loop return guards do not give first/last visit coverage for runtime induction";
    QueueStates states(1);
    Read(owner_->body_, states, 0);
    for (const auto& state : states) {
      CHECK(state.baseline.AllConsumed() && state.candidate.AllConsumed())
          << "Loop return induction left an event published";
    }
  }

 private:
  struct VisitPhase {
    bool first;
    bool last;
  };
  struct TripBounds {
    bool may_skip;
    bool may_run;
    bool may_run_once;
    bool may_repeat;
    bool may_run_three_or_more;
  };

  const FunctionPtr& owner_;
  const std::string& target_;
  const LoopReturnTrial& trial_;
  const SyncControlRangeProver& ranges_;
  Commands commands_;
  Step set_;
  Step wait_;
  size_t work_ = 0;
  bool terminal_ = false;
  std::unordered_map<const ForStmt*, TripBounds> trip_cache_;

  void Issue(QueueStates& states, std::optional<Step> before, std::optional<Step> after,
             bool unchanged_site = false) const {
    for (auto& state : states) {
      if (before && before->kind == Kind::Payload) {
        const auto pipe = before->direction.second;
        CHECK(state.baseline.IssuePrefix(pipe) == state.candidate.IssuePrefix(pipe))
            << "Loop return changed a payload completion frontier in runtime induction";
      }
      if (unchanged_site && before && before->kind == Kind::Wait) {
        CHECK(state.baseline.PublicationCut(*before) == state.candidate.PublicationCut(*after))
            << "Loop return changed the publication consumed by another wait";
      }
      if (before) {
        CHECK(state.baseline.Apply(*before)) << "Loop return incumbent has an incomplete event lifetime";
      } else {
        state.baseline.Skip();
      }
      if (after) {
        CHECK(state.candidate.Apply(*after))
            << "Loop return event reused a bank before its previous wait completed";
      } else {
        state.candidate.Skip();
      }
    }
  }

  void CheckBank(const QueueStates& states, bool baseline, bool candidate) const {
    for (const auto& state : states) {
      CHECK((state.baseline.PublicationCut(wait_) != 0) == baseline &&
            (state.candidate.PublicationCut(wait_) != 0) == candidate)
          << "Loop return runtime induction could not establish the boundary event state";
    }
  }

  TripBounds Trips(const ForStmtPtr& loop) {
    if (const auto found = trip_cache_.find(loop.get()); found != trip_cache_.end()) return found->second;
    return trip_cache_.emplace(loop.get(), ProveTrips(loop)).first->second;
  }

  TripBounds ProveTrips(const ForStmtPtr& loop) const {
    CHECK(IsSupportedRuntimeFrame(loop)) << "Loop return cannot qualify a loop with carried state";
    if (const auto exact = LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max())) {
      return {false, true, exact->count == 1, exact->count >= 2, exact->count >= 3};
    }
    const auto start = ranges_.LookupAtCut(loop.get(), loop->start_);
    const auto stop = ranges_.LookupAtCut(loop.get(), loop->stop_);
    const auto step = ranges_.LookupAtCut(loop.get(), loop->step_);
    CHECK(start && stop && step && step->lo > 0 &&
          __int128(stop->hi) - 1 + step->hi <= std::numeric_limits<int64_t>::max())
        << "Loop return cannot bound a positive nonwrapping runtime induction coordinate";
    const auto smallest_span = __int128(stop->lo) - start->hi;
    const auto largest_span = __int128(stop->hi) - start->lo;
    return {!ranges_.IsPositiveTrip(loop.get()), largest_span > 0, smallest_span <= step->hi,
            !ranges_.IsAtMostOneTrip(loop.get()), largest_span > 2 * __int128(step->lo)};
  }

  void ReadVisit(const ForStmtPtr& loop, QueueStates& states, size_t depth, VisitPhase phase) {
    if (loop == trial_.loop) {
      CheckBank(states, !phase.first, true);
      Read(loop->body_->stmts_, states, depth + 1, &phase);
      CheckBank(states, !phase.last, true);
    } else {
      Read(loop->body_->stmts_, states, depth + 1);
    }
  }

  void ReadLoop(const ForStmtPtr& loop, QueueStates& states, size_t depth) {
    const auto trips = Trips(loop);
    QueueStateSet exits;
    if (trips.may_skip) exits.Include(states);
    if (!trips.may_run) {
      states = exits.Take();
      return;
    }
    const bool boundary = loop == (trial_.enclosing ? trial_.enclosing : trial_.loop);
    if (boundary) {
      CheckBank(states, false, false);
      Issue(states, std::nullopt, set_);
    }
    QueueStateSet positive_exits;
    if (trips.may_run_once) {
      auto single = states;
      ReadVisit(loop, single, depth, {true, true});
      positive_exits.Include(std::move(single));
    }
    if (trips.may_repeat) {
      ReadVisit(loop, states, depth, {true, false});
      QueueStateSet headers;
      QueueStates pending;
      headers.Include(std::move(states), &pending);
      while (!pending.empty()) {
        auto last = pending;
        ReadVisit(loop, last, depth, {false, true});
        positive_exits.Include(std::move(last));
        if (!trips.may_run_three_or_more) break;
        ReadVisit(loop, pending, depth, {false, false});
        auto next = std::move(pending);
        pending.clear();
        headers.Include(std::move(next), &pending);
      }
    }
    auto positive = positive_exits.Take();
    if (boundary) {
      CheckBank(positive, false, true);
      Issue(positive, std::nullopt, wait_);
      CheckBank(positive, false, false);
    }
    exits.Include(std::move(positive));
    states = exits.Take();
  }

  void ReadCall(const CallPtr& call, QueueStates& states, size_t depth, bool assignment) {
    if (auto step = commands_.Read(call)) {
      CHECK(!assignment) << "Loop return runtime induction cannot qualify a synchronization expression";
      auto replacement = *step;
      if (step->kind != Kind::Barrier && Key(*step) == trial_.event) replacement.id = trial_.external_id;
      Issue(states, step, replacement, true);
    } else if (IsOp(call, "system.bar_all")) {
      CHECK(depth == 0 && !assignment && call->args_.empty())
          << "Loop return runtime induction requires a terminal full barrier";
      terminal_ = true;
    } else if (const auto payload = ReadPayloadStep(call, owner_->func_type_, target_)) {
      Issue(states, payload, payload);
    }
  }

  void Read(const StmtPtr& stmt, QueueStates& states, size_t depth, const VisitPhase* phase = nullptr) {
    if (!stmt || states.empty()) return;
    work_ += states.size();
    CHECK(depth < 64 && work_ <= kReplayBudget) << "Loop return induction exceeded its transfer budget";
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) Read(child, states, depth, phase);
      return;
    }
    if (const auto returned = As<ReturnStmt>(stmt)) {
      CallFreeOperands effects;
      for (const auto& value : returned->value_) effects.VisitExpr(value);
      CHECK(depth == 0) << "Loop return induction requires an unconditional exit";
      terminal_ = true;
      return;
    }
    CHECK(!terminal_) << "Loop return induction encountered work after the invocation tail";
    if (const auto branch = As<IfStmt>(stmt)) {
      CHECK(branch->return_vars_.empty() && branch->then_body_->yield_values_.empty() &&
            branch->else_body_->yield_values_.empty())
          << "Loop return induction cannot qualify a branch with carried state";
      if (branch == trial_.wait_guard || branch == trial_.set_guard) {
        INTERNAL_CHECK(phase) << "Loop return phase missing at a nominated guard";
        const auto& command = branch == trial_.wait_guard ? wait_ : set_;
        const bool present = !(branch == trial_.wait_guard ? phase->first : phase->last);
        Issue(states, present ? std::make_optional(command) : std::nullopt, command);
      } else {
        auto other = states;
        Read(branch->then_body_->stmts_, states, depth + 1, phase);
        Read(branch->else_body_->stmts_, other, depth + 1, phase);
        QueueStateSet joined;
        joined.Include(std::move(states));
        joined.Include(std::move(other));
        states = joined.Take();
      }
    } else if (const auto loop = As<ForStmt>(stmt)) {
      ReadLoop(loop, states, depth);
    } else if (const auto assignment = As<AssignStmt>(stmt)) {
      if (const auto call = As<Call>(assignment->value_)) {
        ReadCall(call, states, depth, true);
      } else {
        CallFreeOperands{}.VisitExpr(assignment->value_);
      }
    } else if (const auto eval = As<EvalStmt>(stmt)) {
      const auto call = As<Call>(eval->expr_);
      CHECK(call) << "Loop return induction cannot qualify an effectful statement";
      ReadCall(call, states, depth, false);
    } else {
      CHECK(false) << "Loop return induction cannot qualify " << stmt->TypeName();
    }
  }
};

bool HasRuntimeRecurrence(const FunctionPtr& owner, const std::string& target, const LoopReturnTrial& trial,
                          const ReplayControlUses& controls, const SyncParameterBounds& parameters,
                          const std::optional<std::pair<int64_t, int64_t>>& blocks,
                          std::optional<int64_t> launch_count) {
  // Profitability needs an actual recurrent execution. Endpoint witnesses
  // serve that purpose only. The queue proof covers the complete domain.
  std::unordered_map<size_t, size_t> axes;
  const size_t initial_axis = blocks && blocks->first != blocks->second ? 1 : 0;
  for (const auto& [index, range] : parameters) {
    if (range.first != range.second && controls.Contains(owner->params_[index].get()) &&
        initial_axis + axes.size() < 6) {
      axes.emplace(index, initial_axis + axes.size());
    }
  }
  const size_t corners = size_t{1} << (initial_axis + axes.size());
  size_t work = 0;
  for (size_t probe = 0; probe < corners && work < kReplayBudget; ++probe) {
    InvocationCase invocation{{}, std::nullopt, launch_count};
    if (blocks) invocation.block = (probe & 1) ? blocks->second : blocks->first;
    for (const auto& [index, range] : parameters) {
      const auto& formal = owner->params_[index];
      if (controls.Contains(formal.get())) {
        const auto axis = axes.find(index);
        const bool use_maximum = axis != axes.end() && ((probe >> axis->second) & 1);
        const auto value = use_maximum ? range.second : range.first;
        invocation.facts.emplace(formal.get(),
                                 std::make_shared<ConstInt>(value, DataType::INDEX, formal->span_));
      }
    }
    bool exceeded_budget = false;
    try {
      if (InvocationReplay(owner, target, invocation, controls, &trial, work, exceeded_budget)
              .HasRecurrence()) {
        return true;
      }
    } catch (const pypto::ValueError&) {
      // Try the other endpoint if the first does not provide a usable witness.
    } catch (const pypto::TypeError&) {
    }
  }
  return false;
}

}  // namespace

std::optional<LoopReturnTrial> BuildFiniteLoopReturnTrial(
    const FunctionPtr& owner, const std::string& target, const std::optional<std::vector<int>>& eligible,
    const SyncNativeReservations& native) {
  auto trials = BuildTrials(owner, target, eligible, native, false);
  return trials.empty() ? std::nullopt : std::make_optional(std::move(trials.front()));
}

LoopReturnQualification QualifyLoopReturn(
    const FunctionPtr& owner, const std::string& target, const SyncParameterBounds& parameters,
    const std::optional<std::vector<int>>& eligible, const SyncNativeReservations& native,
    std::optional<std::pair<int64_t, int64_t>> blocks, std::optional<int64_t> launch_count) {
  LoopReturnQualification result;
  result.function = owner;
  try {
    CHECK(owner && (owner->func_type_ == FunctionType::AIC || owner->func_type_ == FunctionType::AIV))
        << "Loop return replay requires one physical AIC or AIV owner";
    const auto trials = BuildTrials(owner, target, eligible, native, true);
    if (trials.empty()) {
      result.reason = "no stable guarded return ID with a qualified bank";
      return result;
    }
    verify_structural_bindings(owner);
    const ReplayControlUses controls(owner);
    for (const auto& [position, range] : parameters) {
      CHECK(position < owner->params_.size()) << "Loop return replay formal bound is outside the signature";
      CHECK(IsIndexValue(owner->params_[position])) << "Loop return replay needs INDEX formal bounds";
      CHECK(range.second >= range.first) << "Loop return replay formal bound is empty";
    }
    CHECK(!launch_count || *launch_count > 0) << "Loop return replay requires a positive launch width";
    if (!blocks && launch_count && *launch_count > 0) {
      blocks = {0, *launch_count - 1};
    }
    CHECK(!blocks || (blocks->first >= 0 && blocks->second >= blocks->first &&
                      (!launch_count || blocks->second < *launch_count)))
        << "Loop return block bounds disagree with the launch width";
    CHECK((!controls.needs_block || blocks) && (!controls.needs_width || launch_count))
        << "Loop return replay cannot bound dispatch coordinates";
    const auto invocations = EnumerateInvocations(owner, parameters, controls, blocks, launch_count);
    std::unique_ptr<SyncControlRangeProver> ranges;
    const auto& RangeProof = [&]() -> const SyncControlRangeProver& {
      if (!ranges) {
        std::optional<SyncDispatchCoordinates> dispatch;
        if (launch_count) dispatch = SyncDispatchCoordinates{{*launch_count, *launch_count}, {}};
        ranges = std::make_unique<SyncControlRangeProver>(owner, parameters, blocks, nullptr, dispatch);
      }
      return *ranges;
    };
    size_t work = 0;
    for (const auto& trial : trials) {
      LoopReturnQualification attempt;
      attempt.function = owner;
      attempt.scope = trial.enclosing ? "enclosing loop" : "original loop";
      try {
        if (trial.enclosing && !trial.literal_visits) {
          CHECK(RangeProof().IsPositiveTrip(trial.loop.get()))
              << "Loop return cannot establish a positive inner trip count for the enclosing scope";
        }
        bool exceeded_budget = !invocations || work >= kReplayBudget;
        if (!exceeded_budget) {
          try {
            ReplayCandidate(owner, target, trial, controls, *invocations, work, exceeded_budget, attempt);
          } catch (const pypto::ValueError&) {
            if (!exceeded_budget) throw;
          }
        }
        if (exceeded_budget) {
          attempt.empty = attempt.single = attempt.repeated = 0;
          RuntimeReturnProof(owner, target, trial, RangeProof()).Run(controls);
          CHECK(HasRuntimeRecurrence(owner, target, trial, controls, parameters, blocks, launch_count))
              << "Loop return runtime induction found no recurring visit within the selected event reuse "
                 "scope";
          attempt.function = trial.function;
          attempt.reason =
              "runtime-trip induction preserves whole-owner payload frontiers and retired event banks";
          attempt.selected = true;
        }
      } catch (const pypto::ValueError& error) {
        attempt.reason = error.what();
      } catch (const pypto::TypeError& error) {
        attempt.reason = error.what();
      }
      const auto label = (trial.enclosing ? trial.enclosing : trial.loop)->loop_var_->name_hint_;
      auto tried = std::make_pair(label + " (" + attempt.scope + ')', attempt.reason);
      auto history = std::move(result.candidates);
      if ((!result.selected && attempt.selected) || history.empty()) {
        result = std::move(attempt);
      }
      history.push_back(std::move(tried));
      result.candidates = std::move(history);
      if (result.selected && !trial.enclosing) {
        // The two scopes of a nominated loop can be compared on the same
        // invocation domain. Later return IDs need not be tried after success.
        break;
      }
    }
  } catch (const pypto::ValueError& error) {
    result.reason = error.what();
  } catch (const pypto::TypeError& error) {
    result.reason = error.what();
  }
  return result;
}

}  // namespace pypto::ir::sync
