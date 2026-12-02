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

// Bounded interpretation of actual tokens over their original activation
// domains. Allocation and resource checking are supplied by FiniteLowering;
// command-site specialization is verified by replay before publication.
#include "src/ir/transforms/utils/finite_vec_token_binding.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/finite_vec_activation_guard.h"
#include "src/ir/transforms/utils/fold_uniform_sync_branches.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"

namespace pypto::ir::sync {
namespace {

constexpr size_t kSourceLimit = 2048;
constexpr size_t kTraceLimit = 262144;
constexpr size_t kRecipeLimit = 4096;
constexpr int64_t kBlockLimit = 64;
constexpr int64_t kVisitLimit = 64;

using Activation = FiniteVecActivation;
using TokenMap = std::map<const Expr*, ExprPtr>;
using ValueMap = std::map<const Expr*, int64_t>;

struct Cut {
  StmtPtr original;
  ForStmtPtr loop;
  int64_t visit;
  bool block_ready;
};

enum class CommandKind { Set, Wait, Barrier };
using Command = std::tuple<CommandKind, PipeType, PipeType, int>;
using Commands = std::vector<Command>;
using Event = std::tuple<const Call*, Command>;

bool IsToken(const ExprPtr& expression) {
  return static_cast<bool>(As<SyncTokenType>(expression->GetType()));
}

int64_t Index(__int128 value) {
  CHECK(value >= std::numeric_limits<int64_t>::min() && value <= std::numeric_limits<int64_t>::max())
      << "Finite token activation overflows its original INDEX representation";
  return static_cast<int64_t>(value);
}

class Control final : public IRVisitor {
 public:
  Control(const FunctionPtr& owner, const std::string& target) : owner_(owner), target_(target) {
    VisitStmt(owner->body_);
  }

  std::vector<ExprPtr> predicates;
  VarPtr block;

  void VisitStmt(const StmtPtr& stmt) override {
    CHECK(seen_.size() < kSourceLimit && seen_.insert(stmt.get()).second)
        << "Finite tokens require a bounded source tree with distinct static cuts";
    IRVisitor::VisitStmt(stmt);
  }
  void VisitExpr(const ExprPtr&) override {}

  bool Taken(const ExprPtr& condition, const ValueMap& values, size_t mask, size_t& work) const {
    Debit(work);
    if (const auto literal = As<ConstBool>(condition)) {
      return literal->value_;
    }
    if (const auto index = Predicate(condition)) {
      return (mask & (size_t{1} << *index)) != 0;
    }
    if (const auto negation = As<Not>(condition)) {
      return !Taken(negation->operand_, values, mask, work);
    }
    if (const auto conjunction = As<And>(condition)) {
      return Taken(conjunction->left_, values, mask, work) && Taken(conjunction->right_, values, mask, work);
    }
    if (const auto disjunction = As<Or>(condition)) {
      return Taken(disjunction->left_, values, mask, work) || Taken(disjunction->right_, values, mask, work);
    }
    const auto root = As<BinaryExpr>(condition);
    CHECK(root) << "Finite token activation needs an original pure predicate";
    const auto lhs = Coordinate(root->left_, values, work), rhs = Coordinate(root->right_, values, work);
    if (As<Eq>(condition)) {
      return lhs == rhs;
    }
    if (As<Lt>(condition)) {
      return lhs < rhs;
    }
    if (As<Le>(condition)) {
      return lhs <= rhs;
    }
    if (As<Ge>(condition)) {
      return lhs >= rhs;
    }
    CHECK(As<Gt>(condition)) << "Finite token activation comparison is unavailable";
    return lhs > rhs;
  }

  int64_t Coordinate(const ExprPtr& value, const ValueMap& values, size_t& work) const {
    Debit(work);
    const auto type = As<ScalarType>(value->GetType());
    CHECK(type && type->dtype_ == DataType::INDEX) << "Finite token activation requires INDEX coordinates";
    if (const auto literal = As<ConstInt>(value)) {
      return literal->value_;
    }
    if (const auto variable = values.find(value.get()); variable != values.end()) {
      return variable->second;
    }
    if (const auto sum = As<Add>(value)) {
      return Index(__int128(Coordinate(sum->left_, values, work)) + Coordinate(sum->right_, values, work));
    }
    if (const auto difference = As<Sub>(value)) {
      return Index(__int128(Coordinate(difference->left_, values, work)) -
                   Coordinate(difference->right_, values, work));
    }
    CHECK_SPAN(false, value->span_) << "Finite token activation coordinate has no established value";
    return 0;
  }

  static void Debit(size_t& work) {
    CHECK(++work <= kTraceLimit) << "Finite token combined trace expansion budget exceeded";
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& statement) override {
    if (IsToken(statement->var_)) {
      return;
    }
    if (const auto call = As<Call>(statement->value_)) {
      CHECK(backend::QualifyBufferSyncNonPayload(call, target_))
          << "Finite tokens require a descriptor or pure scalar assignment";
      PureOperands(call);
      if (IsOp(call, "buffer.get_block_idx")) {
        CHECK(!block && depth_ == 0) << "Finite tokens need a single original root block coordinate";
        block = statement->var_;
      }
    } else {
      RequirePure(statement->value_);
    }
  }

  void VisitStmt_(const EvalStmtPtr& statement) override {
    const auto call = As<Call>(statement->expr_);
    CHECK(call) << "Finite tokens require original direct operations";
    if (!IsOp(call, "sync.wait")) {
      PureOperands(call);
    }
  }

  void VisitStmt_(const ReturnStmtPtr& statement) override {
    CHECK(depth_ == 0) << "Finite tokens require a terminal root return";
    for (const auto& result : statement->value_) {
      RequirePure(result);
    }
  }

  void VisitStmt_(const IfStmtPtr& branch) override {
    RequirePure(branch->condition_);
    Register(branch->condition_);
    ++depth_;
    IRVisitor::VisitStmt_(branch);
    --depth_;
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    RequirePure(loop->start_);
    RequirePure(loop->stop_);
    RequirePure(loop->step_);
    ++depth_;
    IRVisitor::VisitStmt_(loop);
    --depth_;
  }

 private:
  FunctionPtr owner_;
  std::string target_;
  std::set<const Stmt*> seen_;
  std::set<const Expr*> scanned_;
  size_t depth_ = 0;
  size_t scalar_work_ = 0;

  void RequirePure(const ExprPtr& expression) {
    scalar_work_ += CheckSyncScalarReadiness(expression, [](const auto&) { return true; });
    CHECK(scalar_work_ <= kTraceLimit) << "Finite token scalar expression DAG exceeds its work budget";
  }

  void PureOperands(const CallPtr& call) {
    for (const auto& argument : call->args_) {
      RequirePure(argument);
    }
  }

  std::optional<size_t> Predicate(const ExprPtr& condition) const {
    for (size_t i = 0; i < predicates.size(); ++i) {
      if (structural_equal(predicates[i], condition)) {
        return i;
      }
    }
    return std::nullopt;
  }

  void Register(const ExprPtr& condition) {
    if (!scanned_.insert(condition.get()).second) {
      return;
    }
    CHECK(scanned_.size() <= kSourceLimit) << "Finite token predicate DAG exceeds its source budget";
    if (const auto greater = As<Gt>(condition);
        greater && As<ConstInt>(greater->right_) &&
        std::find(owner_->params_.begin(), owner_->params_.end(), greater->left_) != owner_->params_.end()) {
      if (!Predicate(condition)) {
        CHECK(predicates.size() < kFiniteVecPredicateLimit)
            << "Finite token invariant predicate budget exceeded";
        predicates.push_back(condition);
      }
    } else if (const auto not_value = As<Not>(condition)) {
      Register(not_value->operand_);
    } else if (As<And>(condition) || As<Or>(condition)) {
      const auto operands = As<BinaryExpr>(condition);
      Register(operands->left_);
      Register(operands->right_);
    }
  }
};

CallPtr CommandCall(const Command& command, const Span& span) {
  const auto [kind, source, dest, id] = command;
  auto& ops = OpRegistry::GetInstance();
  if (kind == CommandKind::Barrier) {
    const auto name = RequireLocalSyncBarrier(source, FunctionType::AIV);
    CHECK(name) << "Finite Vec barrier pipe is unavailable";
    return ops.Create(name, {}, {{"core_type", std::string("aiv")}}, span);
  }
  return ops.Create(kind == CommandKind::Set ? "system.set_flag" : "system.wait_flag", {},
                    {{"src_pipe", static_cast<int>(source)},
                     {"dst_pipe", static_cast<int>(dest)},
                     {"event_id", id},
                     {"core_type", std::string("aiv")}},
                    span);
}

std::optional<Command> ReadCommand(const CallPtr& call) {
  const bool set = IsOp(call, "system.set_flag");
  if (set || IsOp(call, "system.wait_flag")) {
    return Command{set ? CommandKind::Set : CommandKind::Wait,
                   static_cast<PipeType>(call->GetKwarg<int>("src_pipe")),
                   static_cast<PipeType>(call->GetKwarg<int>("dst_pipe")), call->GetKwarg<int>("event_id")};
  }
  for (const auto pipe : {PipeType::V, PipeType::MTE2, PipeType::MTE3}) {
    if (IsOp(call, RequireLocalSyncBarrier(pipe, FunctionType::AIV))) {
      return Command{CommandKind::Barrier, pipe, pipe, 0};
    }
  }
  return std::nullopt;
}

class Trace {
 public:
  Trace(const FunctionPtr& owner, const Control& control, const std::string& target, Activation activation,
        size_t& work, bool replay)
      : control_(control), target_(target), activation_(activation), work_(work), replay_(replay) {
    input.owner = owner;
    input.hardware_target = target;
    input.segments.emplace_back();
    const auto yield = Read(owner->body_);
    CHECK(!yield) << "Finite token owner yielded outside a source region";
    if (!replay_) {
      auto body = MutableCopy(owner);
      body->body_ = SeqStmts::Flatten(flat_, owner->span_);
      flat_owner = body;
    }
  }

  CompactSyncInput input;
  FunctionPtr flat_owner;
  std::vector<Cut> cuts;
  // One entry for each payload and each actual logical command cut.
  // For a replay, literal hardware commands replace the logical indices.
  std::vector<std::pair<const Call*, std::optional<size_t>>> positions;
  std::vector<Event> events;

 private:
  const Control& control_;
  std::string target_;
  Activation activation_;
  size_t& work_;
  bool replay_;
  bool returned_ = false;
  ForStmtPtr loop_;
  int64_t visit_ = 0;
  ValueMap values_;
  TokenMap tokens_;
  std::vector<StmtPtr> flat_;

  void AddCut(const StmtPtr& original, const StmtPtr& flattened) {
    positions.emplace_back(nullptr, cuts.size());
    cuts.push_back({original, loop_, visit_, values_.count(control_.block.get()) != 0});
    flat_.push_back(flattened);
  }

  ExprPtr Value(const ExprPtr& expression) const {
    Control::Debit(work_);
    if (const auto binding = tokens_.find(expression.get()); binding != tokens_.end()) {
      return binding->second;
    }
    const auto call = As<Call>(expression);
    CHECK(call) << "Finite token use has no actual SSA definition";
    if (IsOp(call, "sync.completed")) {
      return call;
    }
    CHECK(IsOp(call, "sync.join")) << "Finite token expression is unavailable";
    auto result = MutableCopy(call);
    for (auto& arg : result->args_) {
      arg = Value(arg);
    }
    return result;
  }

  void Assign(const AssignStmtPtr& statement) {
    if (IsToken(statement->var_)) {
      CHECK(!replay_) << "A logical token survived physical emission";
      const auto call = As<Call>(statement->value_);
      const auto value = IsOp(call, "sync.record") ? statement->value_ : Value(statement->value_);
      const auto name = "finite_sync_value_" + std::to_string(cuts.size());
      const auto var = std::make_shared<Var>(name, statement->var_->GetType(), statement->span_);
      tokens_[statement->var_.get()] = var;
      AddCut(statement, std::make_shared<AssignStmt>(var, value, statement->span_));
    } else if (statement->var_ == control_.block) {
      values_.emplace(statement->var_.get(), activation_.first);
    }
  }

  void Evaluate(const EvalStmtPtr& statement) {
    const auto call = As<Call>(statement->expr_);
    CHECK(call) << "Finite tokens require original direct operations";
    if (IsOp(call, "sync.wait")) {
      CHECK(!replay_) << "A logical wait survived physical emission";
      auto wait = MutableCopy(call);
      wait->args_[0] = Value(call->args_[0]);
      AddCut(statement, std::make_shared<EvalStmt>(wait, statement->span_));
      return;
    }
    if (backend::QualifyBufferSyncNonPayload(call, target_)) {
      return;
    }
    if (replay_) {
      if (const auto command = ReadCommand(call)) {
        events.emplace_back(nullptr, *command);
      } else {
        events.emplace_back(call.get(), Command{});
      }
    } else {
      auto native = MutableCopy(call);
      const auto operation = backend::QualifyBufferSyncOperation(call, FunctionType::AIV, target_);
      input.segments.front().sites.push_back({native, nullptr, operation.Implementation().Pipe(), {}});
      flat_.push_back(std::make_shared<EvalStmt>(native, statement->span_));
      positions.emplace_back(call.get(), std::nullopt);
    }
  }

  std::vector<ExprPtr> YieldValues(const YieldStmtPtr& yield, size_t count) const {
    CHECK((yield ? yield->value_.size() : 0) == count) << "Finite token region result arity mismatch";
    std::vector<ExprPtr> result;
    if (yield) {
      for (const auto& value : yield->value_) {
        CHECK(IsToken(value)) << "Finite token regions require token-only result transport";
        result.push_back(Value(value));
      }
    }
    return result;
  }

  void Loop(const ForStmtPtr& loop) {
    CHECK(!loop_ && loop->kind_ == ForKind::Sequential &&
          loop->hardware_loop_policy_ == HardwareLoopPolicy::Auto &&
          loop->iter_args_.size() == loop->return_vars_.size())
        << "Finite token recurrence requires one ordinary source loop frame";
    const auto start = control_.Coordinate(loop->start_, values_, work_);
    const auto stop = control_.Coordinate(loop->stop_, values_, work_);
    const auto step = control_.Coordinate(loop->step_, values_, work_);
    CHECK(step > 0) << "Finite token recurrence needs positive loop stride";
    std::vector<ExprPtr> carries;
    for (const auto& argument : loop->iter_args_) {
      CHECK(IsToken(argument)) << "Finite token recurrence requires token-only loop carries";
      carries.push_back(Value(argument->initValue_));
    }
    loop_ = loop;
    for (auto coordinate = start; coordinate < stop; coordinate = Index(__int128(coordinate) + step)) {
      CHECK(visit_ < kVisitLimit) << "Finite token loop visit budget exceeded";
      values_[loop->loop_var_.get()] = coordinate;
      for (size_t i = 0; i < carries.size(); ++i) {
        tokens_[loop->iter_args_[i].get()] = carries[i];
      }
      carries = YieldValues(Read(loop->body_), carries.size());
      ++visit_;
    }
    values_.erase(loop->loop_var_.get());
    for (size_t i = 0; i < carries.size(); ++i) {
      tokens_[loop->return_vars_[i].get()] = carries[i];
    }
    loop_.reset();
    visit_ = 0;
  }

  YieldStmtPtr Read(const StmtPtr& stmt) {
    Control::Debit(work_);
    CHECK(!returned_) << "Finite token owner has statements after its terminal return";
    if (const auto seq = As<SeqStmts>(stmt)) {
      YieldStmtPtr result;
      for (const auto& child : seq->stmts_) {
        CHECK(!result) << "Finite token region has an early yield";
        result = Read(child);
      }
      return result;
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      const auto taken = control_.Taken(branch->condition_, values_, activation_.second, work_);
      const auto yielded = taken                ? Read(branch->then_body_)
                           : branch->else_body_ ? Read(*branch->else_body_)
                                                : nullptr;
      const auto values = YieldValues(yielded, branch->return_vars_.size());
      for (size_t i = 0; i < values.size(); ++i) {
        tokens_[branch->return_vars_[i].get()] = values[i];
      }
    } else if (const auto loop = As<ForStmt>(stmt)) {
      Loop(loop);
    } else if (const auto eval = As<EvalStmt>(stmt)) {
      Evaluate(eval);
    } else if (const auto assign = As<AssignStmt>(stmt)) {
      Assign(assign);
    } else if (const auto yield = As<YieldStmt>(stmt)) {
      return yield;
    } else {
      CHECK(As<ReturnStmt>(stmt) && !loop_) << "Unqualified finite token source statement";
      returned_ = true;
    }
    return nullptr;
  }
};

struct Placement {
  StmtPtr cut;
  ForStmtPtr loop;
  bool block_ready;
  std::map<Commands, FiniteVecActivationVisits> variants;
};

using PlacementMap = std::map<const Stmt*, Placement>;

std::vector<Event> AddPlan(const Trace& trace, const FlatPhysicalSyncPlan& plan, Activation activation,
                           PlacementMap& placements) {
  std::vector<Commands> commands(trace.cuts.size());
  for (const auto& handoff : plan.handoffs) {
    commands.at(handoff.publication)
        .emplace_back(CommandKind::Set, handoff.source, handoff.destination, handoff.id);
    commands.at(handoff.consumption)
        .emplace_back(CommandKind::Wait, handoff.source, handoff.destination, handoff.id);
  }
  for (const auto& [cut, pipe] : plan.barriers) {
    commands.at(cut).emplace_back(CommandKind::Barrier, pipe, pipe, 0);
  }
  for (size_t i = 0; i < trace.cuts.size(); ++i) {
    const auto& cut = trace.cuts[i];
    auto& placement =
        placements.try_emplace(cut.original.get(), Placement{cut.original, cut.loop, cut.block_ready, {}})
            .first->second;
    CHECK(placement.loop == cut.loop && placement.block_ready == cut.block_ready)
        << "Finite token cut has incompatible source scopes";
    placement.variants[commands[i]][activation].insert(cut.visit);
  }
  std::vector<Event> proof;
  for (const auto& [payload, index] : trace.positions) {
    if (index) {
      for (const auto& command : commands[*index]) {
        proof.emplace_back(nullptr, command);
      }
    } else {
      proof.emplace_back(payload, Command{});
    }
  }
  return proof;
}

using Interval = std::pair<int64_t, int64_t>;

class Emit final : public SyncStatementMutator {
 public:
  Emit(const Control& control, Interval blocks, const PlacementMap& placements)
      : control_(control), blocks_(blocks), placements_(placements) {}

  PhysicalSyncRealization result;

  StmtPtr VisitStmt(const StmtPtr& statement) override {
    if (const auto found = placements_.find(statement.get()); found != placements_.end()) {
      return CommandsAt(found->second);
    }
    if (const auto eval = As<EvalStmt>(statement); eval && IsOp(As<Call>(eval->expr_), "sync.wait")) {
      return Empty(statement->span_);
    }
    if (const auto assign = As<AssignStmt>(statement); assign && IsToken(assign->var_)) {
      return Empty(statement->span_);
    }
    return SyncStatementMutator::VisitStmt(statement);
  }

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    auto result_loop = MutableCopy(loop);
    result_loop->body_ = VisitStmt(loop->body_);
    Filter(result_loop->iter_args_);
    Filter(result_loop->return_vars_);
    return result_loop;
  }

  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    auto updated = MutableCopy(As<IfStmt>(SyncStatementMutator::VisitStmt_(branch)));
    Filter(updated->return_vars_);
    if (NoCommands(updated->then_body_) && (!updated->else_body_ || NoCommands(*updated->else_body_))) {
      return Empty(branch->span_);
    }
    return updated;
  }

  StmtPtr VisitStmt_(const YieldStmtPtr& yield) override {
    auto updated = MutableCopy(yield);
    Filter(updated->value_);
    return updated;
  }

 private:
  const Control& control_;
  Interval blocks_;
  const PlacementMap& placements_;
  size_t guard_budget_ = kRecipeLimit;

  static StmtPtr Empty(const Span& span) { return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, span); }

  static bool NoCommands(const StmtPtr& statement) {
    const auto seq = As<SeqStmts>(statement);
    return seq && seq->stmts_.empty();
  }

  template <typename Item>
  static void Filter(std::vector<Item>& values) {
    values.erase(std::remove_if(values.begin(), values.end(), IsToken), values.end());
  }

  StmtPtr CommandsAt(const Placement& placement) {
    const auto& span = placement.cut->span_;
    FiniteVecActivationVisits active;
    for (const auto& [commands, variants] : placement.variants) {
      for (const auto& [activation, visits] : variants) {
        active[activation].insert(visits.begin(), visits.end());
      }
    }
    std::vector<StmtPtr> commands;
    for (const auto& [steps, variants] : placement.variants) {
      if (steps.empty()) {
        continue;
      }
      std::vector<StmtPtr> body;
      for (const auto& step : steps) {
        switch (std::get<0>(step)) {
          case CommandKind::Set:
            ++result.set_sites;
            break;
          case CommandKind::Wait:
            ++result.wait_sites;
            break;
          case CommandKind::Barrier:
            ++result.barrier_sites;
            break;
        }
        body.push_back(std::make_shared<EvalStmt>(CommandCall(step, span), span));
      }
      auto sequence = SeqStmts::Flatten(body, span);
      const auto block = placement.block_ready ? control_.block : nullptr;
      if (const auto condition = FiniteVecActivationGuard(block, blocks_, control_.predicates, placement.loop,
                                                          variants, active, span, guard_budget_)) {
        sequence = std::make_shared<IfStmt>(condition, sequence, std::nullopt, std::vector<VarPtr>{}, span);
      }
      commands.push_back(sequence);
    }
    return SeqStmts::Flatten(commands, span);
  }
};
}  // namespace

PhysicalSyncRealization BindFiniteVecCaptures(const FunctionPtr& owner, const std::string& target,
                                              const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                              const BindFlatVecTokens& allocate) {
  CHECK(owner && owner->func_type_ == FunctionType::AIV)
      << "Finite token binding requires a qualified Vec owner";
  const Control control(owner, target);
  CHECK(!control.block || (blocks && blocks->first >= 0 && blocks->first <= blocks->second &&
                           blocks->second < std::numeric_limits<int64_t>::max() &&
                           blocks->second - blocks->first < kBlockLimit))
      << "Finite tokens need a complete bounded original launch domain";
  const auto domain = control.block ? *blocks : Interval{0, 0};
  PlacementMap placements;
  std::map<Activation, std::vector<Event>> proof;
  const size_t predicate_count = size_t{1} << control.predicates.size();
  size_t work = 0;
  for (auto worker = domain.first; worker <= domain.second; ++worker) {
    for (size_t mask = 0; mask < predicate_count; ++mask) {
      const Activation activation{worker, mask};
      Trace trace(owner, control, target, activation, work, false);
      const auto plan = allocate(trace.flat_owner, std::move(trace.input));
      proof.emplace(activation, AddPlan(trace, plan, activation, placements));
    }
  }
  Emit emitter(control, domain, placements);
  auto physical = MutableCopy(owner);
  physical->body_ = emitter.VisitStmt(owner->body_);
  emitter.result.function = FoldEquivalentSyncBranches(physical, target, &emitter.result);
  // Re-read the emitted guards; exact equality with the allocated tape
  // preserves both the actual token cuts and the allocator's reuse proof.
  for (const auto& [activation, expected] : proof) {
    const auto observed = Trace(emitter.result.function, control, target, activation, work, true);
    INTERNAL_CHECK(observed.events == expected) << "Finite token command placement changed an allocated cut";
  }
  return std::move(emitter.result);
}

}  // namespace pypto::ir::sync
