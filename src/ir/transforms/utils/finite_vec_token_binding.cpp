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
// command-site specialization is checked for lexical scope and replayed
// before publication.
#include "src/ir/transforms/utils/finite_vec_token_binding.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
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
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/finite_vec_activation_guard.h"
#include "src/ir/transforms/utils/finite_vec_active_rows.h"
#include "src/ir/transforms/utils/finite_vec_repeated_region.h"
#include "src/ir/transforms/utils/finite_vec_scalar_flow.h"
#include "src/ir/transforms/utils/fold_uniform_sync_branches.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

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
  std::optional<int64_t> outer_visit;
};

using CommandKind = replay::StepKind;
using Command = replay::Step;
using Commands = std::vector<Command>;
using Event = std::tuple<const Call*, Command>;
using EventKey = std::tuple<PipeType, PipeType, int>;
using PayloadOrigins = std::map<const Call*, const Call*>;

EventKey Key(const Command& command) {
  const auto [source, destination] = command.direction;
  return {source, destination, command.id};
}

struct FiniteScriptOrder {
  bool operator()(const Commands& lhs, const Commands& rhs) const {
    // Preserve the established ordering of mutually exclusive scripts when
    // grouping them into emitted guards.
    const auto key = [](const Command& command) {
      const auto kind = command.kind == CommandKind::Set ? 0 : command.kind == CommandKind::Wait ? 1 : 2;
      return std::tuple{kind, command.direction, command.id};
    };
    return std::lexicographical_compare(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
                                        [&](const auto& a, const auto& b) { return key(a) < key(b); });
  }
};
using FiniteVariants = std::map<Commands, FiniteVecActivationVisits, FiniteScriptOrder>;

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
  Control(const FunctionPtr& owner, const std::string& target,
          const std::optional<std::pair<int64_t, int64_t>>& blocks)
      : owner_(owner), target_(target) {
    scalar_scans = owner->GetAttr<bool>(kFiniteVecScalarScans);
    if (scalar_scans) {
      for (const auto& param : owner->params_) ready_.insert(param.get());
    }
    if (owner->GetAttr<bool>(kFiniteVecNestedRows)) {
      active_rows = RecognizeFiniteVecActiveRows(owner, blocks);
      CHECK(active_rows && active_rows->count <= static_cast<int64_t>(kFiniteVecPredicateLimit))
          << "Finite token binding needs a complete bounded active-row prefix";
    }
    if (owner->GetAttr<bool>(kFiniteVecRepeatedMasks)) {
      repeated = RecognizeFiniteVecRepeatedRegion(owner, blocks);
      CHECK(repeated) << "Finite token binding needs the original repeated mask region";
      for (const auto& arm : repeated->masks) masks.insert(arm->condition_.get());
      RequireSkippedCarryIdentity();
    }
    VisitStmt(owner->body_);
    if (active_rows) {
      for (int64_t visit = 0; visit < active_rows->count; ++visit) {
        predicates.push_back(active_rows->HasVisit(visit, owner->span_));
      }
    }
  }

  std::vector<ExprPtr> predicates;
  bool scalar_scans = false;
  VarPtr block;
  std::optional<FiniteVecActiveRows> active_rows;
  std::optional<FiniteVecRepeatedRegion> repeated;
  std::set<const Expr*> masks;

  void VisitStmt(const StmtPtr& stmt) override {
    CHECK(seen_.size() < kSourceLimit && seen_.insert(stmt.get()).second)
        << "Finite tokens require a bounded source tree with distinct static cuts";
    IRVisitor::VisitStmt(stmt);
  }
  void VisitExpr(const ExprPtr&) override {}

  std::optional<bool> ScalarTaken(const ExprPtr& condition, const FiniteScalarFacts& facts, size_t mask,
                                  size_t& work) const {
    Debit(work);
    if (const auto mode = Predicate(condition)) return (mask & (size_t{1} << *mode)) != 0;
    if (const auto neg = As<Not>(condition)) {
      const auto inner = ScalarTaken(neg->operand_, facts, mask, work);
      return inner ? std::optional<bool>(!*inner) : std::nullopt;
    }
    if (const auto binary = As<BinaryExpr>(condition); binary && (As<And>(condition) || As<Or>(condition))) {
      const auto lhs = ScalarTaken(binary->left_, facts, mask, work);
      const auto rhs = ScalarTaken(binary->right_, facts, mask, work);
      if (lhs && rhs) return As<And>(condition) ? *lhs && *rhs : *lhs || *rhs;
      return std::nullopt;
    }
    const auto value = As<ConstBool>(FiniteScalarValue(condition, facts));
    return value ? std::optional<bool>(value->value_) : std::nullopt;
  }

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
    if (active_rows || repeated) {
      if (const auto definition = scalar_definitions_.find(value.get());
          definition != scalar_definitions_.end()) {
        return Coordinate(definition->second, values, work);
      }
      if (const auto product = As<Mul>(value)) {
        const auto left = Coordinate(product->left_, values, work);
        return Index(__int128(left) * Coordinate(product->right_, values, work));
      }
      if (const auto minimum = As<Min>(value)) {
        return std::min(Coordinate(minimum->left_, values, work), Coordinate(minimum->right_, values, work));
      }
      if (const auto division = As<FloorDiv>(value)) {
        const auto lhs = Coordinate(division->left_, values, work);
        const auto rhs = Coordinate(division->right_, values, work);
        CHECK(lhs >= 0 && rhs > 0) << "Finite active-row ordinal needs a nonnegative dividend";
        return lhs / rhs;
      }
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
      if (scalar_scans) {
        ready_.insert(statement->var_.get());
      }
      return;
    }
    if (scalar_scans && IsOp(As<Call>(statement->value_), "buffer.read")) {
      const auto call = As<Call>(statement->value_);
      CHECK(As<ScalarType>(statement->var_->GetType()) &&
            backend::QualifyBufferSyncOperation(call, FunctionType::AIV, target_)
                .Implementation()
                .ProducesReadyScalar())
          << "Finite token scan needs a qualified blocking scalar read";
      PureOperands(call);
      ready_.insert(statement->var_.get());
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
      if ((active_rows || repeated) && IsActiveRowsIndex(statement->var_)) {
        CHECK(scalar_definitions_.emplace(statement->var_.get(), statement->value_).second)
            << "Finite active rows require original unique scalar definitions";
      }
    }
    if (scalar_scans) ready_.insert(statement->var_.get());
  }

  void VisitStmt_(const EvalStmtPtr& statement) override {
    const auto call = As<Call>(statement->expr_);
    CHECK(call) << "Finite tokens require original direct operations";
    if (!IsOp(call, "sync.wait") || scalar_scans) {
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
    if (scalar_scans) {
      if (depth_ == 0 && HasNativePayload(branch) && !Predicate(branch->condition_)) {
        CHECK(predicates.size() < kFiniteVecPredicateLimit) << "Finite scan scalar mode budget exceeded";
        predicates.push_back(branch->condition_);
      }
      const auto incoming = ready_;
      ++depth_;
      VisitStmt(branch->then_body_);
      ready_ = incoming;
      if (branch->else_body_) VisitStmt(*branch->else_body_);
      ready_ = incoming;
      --depth_;
      for (const auto& result : branch->return_vars_) ready_.insert(result.get());
      return;
    }
    if (!active_rows) {
      if (!masks.count(branch->condition_.get())) Register(branch->condition_);
      ++depth_;
      IRVisitor::VisitStmt_(branch);
      --depth_;
      return;
    }
    if (branch == active_rows->arm) {
      ++active_rows_depth_;
      ++depth_;
      VisitStmt(branch->then_body_);
      --depth_;
      --active_rows_depth_;
      return;
    }
    if (active_rows_depth_ && branch->return_vars_.empty() && !branch->else_body_ &&
        IsOnlyWait(branch->then_body_)) {
      // Synthesized waits may distinguish original loop digits. The row
      // extent is intentionally unavailable here: the work prefix already
      // accounts for its only influence on payload activity.
      CheckSyncScalarReadiness(branch->condition_, [&](const VarPtr& value) {
        return value == active_rows->block || active_coordinates_.count(value.get()) != 0;
      });
      return;
    }
    CHECK(active_rows_depth_ &&
          IsImpliedActiveRowGuard(*active_rows, branch->condition_, scalar_definitions_))
        << "Finite token inner guard lacks an original active-row implication";
    ++depth_;
    VisitStmt(branch->then_body_);
    --depth_;
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    RequirePure(loop->start_);
    RequirePure(loop->stop_);
    RequirePure(loop->step_);
    if (scalar_scans) {
      CHECK(As<ConstInt>(loop->start_) && As<ConstInt>(loop->stop_) && As<ConstInt>(loop->step_))
          << "Finite token scalar scans need fixed original loop bounds";
      auto incoming = ready_;
      ready_.insert(loop->loop_var_.get());
      for (const auto& carry : loop->iter_args_) {
        RequirePure(carry->initValue_);
        ready_.insert(carry.get());
      }
      ++depth_;
      VisitStmt(loop->body_);
      --depth_;
      ready_ = std::move(incoming);
      for (const auto& result : loop->return_vars_) ready_.insert(result.get());
      return;
    }
    ++depth_;
    CHECK(active_coordinates_.insert(loop->loop_var_.get()).second) << "Duplicate finite token loop variable";
    IRVisitor::VisitStmt_(loop);
    active_coordinates_.erase(loop->loop_var_.get());
    --depth_;
  }

  void VisitStmt_(const YieldStmtPtr& yield) override {
    if (scalar_scans)
      for (const auto& result : yield->value_) RequirePure(result);
  }

 private:
  FunctionPtr owner_;
  std::string target_;
  std::set<const Stmt*> seen_;
  std::set<const Expr*> scanned_;
  std::map<const Expr*, ExprPtr> scalar_definitions_;
  std::set<const Var*> active_coordinates_;
  std::set<const Var*> ready_;
  size_t active_rows_depth_ = 0;
  size_t depth_ = 0;
  size_t scalar_work_ = 0;

  bool HasNativePayload(const StmtPtr& statement) const {
    if (!statement) return false;
    if (const auto seq = As<SeqStmts>(statement)) {
      return std::any_of(seq->stmts_.begin(), seq->stmts_.end(),
                         [&](const auto& child) { return HasNativePayload(child); });
    }
    if (const auto loop = As<ForStmt>(statement)) return HasNativePayload(loop->body_);
    if (const auto branch = As<IfStmt>(statement)) {
      return HasNativePayload(branch->then_body_) || HasNativePayload(branch->else_body_.value_or(nullptr));
    }
    if (const auto assign = As<AssignStmt>(statement)) return IsOp(As<Call>(assign->value_), "buffer.read");
    if (const auto eval = As<EvalStmt>(statement)) {
      const auto call = As<Call>(eval->expr_);
      return call && !IsOp(call, "sync.wait") && !backend::QualifyBufferSyncNonPayload(call, target_);
    }
    return false;
  }

  static YieldStmtPtr TerminalYield(const StmtPtr& statement) {
    if (const auto sequence = As<SeqStmts>(statement)) {
      return sequence->stmts_.empty() ? nullptr : As<YieldStmt>(sequence->stmts_.back());
    }
    return As<YieldStmt>(statement);
  }

  void RequireSkippedCarryIdentity() const {
    const auto& region = *repeated;
    const auto& incoming = region.loop->iter_args_;
    const auto backedge = TerminalYield(region.loop->body_);
    CHECK(incoming.empty() || (backedge && backedge->value_.size() == incoming.size()))
        << "Repeated Vec skipped visits require explicit loop token yields";
    for (size_t i = 0; i < incoming.size(); ++i) {
      auto next = backedge->value_[i];
      for (const auto& mask : region.masks) {
        if (next == incoming[i]) break;
        const auto& outputs = mask->return_vars_;
        const auto result = std::find(outputs.begin(), outputs.end(), next);
        const auto alternate = TerminalYield(mask->else_body_.value_or(nullptr));
        const auto active = TerminalYield(mask->then_body_);
        CHECK(result != outputs.end() && alternate && active && alternate->value_.size() == outputs.size() &&
              active->value_.size() == outputs.size() &&
              alternate->value_[result - outputs.begin()] == incoming[i])
            << "Repeated Vec skipped visits must preserve each incoming loop token";
        next = active->value_[result - outputs.begin()];
      }
    }
  }

  static bool IsOnlyWait(const StmtPtr& statement) {
    if (const auto sequence = As<SeqStmts>(statement)) {
      return std::all_of(sequence->stmts_.begin(), sequence->stmts_.end(), IsOnlyWait);
    }
    const auto eval = As<EvalStmt>(statement);
    return eval && IsOp(As<Call>(eval->expr_), "sync.wait");
  }

  void RequirePure(const ExprPtr& expression) {
    scalar_work_ += CheckSyncScalarReadiness(
        expression, [&](const auto& var) { return !scalar_scans || ready_.count(var.get()); });
    CHECK(scalar_work_ <= kTraceLimit) << "Finite token scalar expression DAG exceeds its work budget";
  }

  void PureOperands(const CallPtr& call) {
    for (const auto& argument : call->args_) {
      RequirePure(argument);
    }
  }

  std::optional<size_t> Predicate(const ExprPtr& condition) const {
    const auto canonical = repeated ? RepeatedRegionMode(owner_, condition, scalar_definitions_) : nullptr;
    for (size_t i = 0; i < predicates.size(); ++i) {
      if (structural_equal(predicates[i], canonical ? canonical : condition)) {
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
    if (repeated) {
      if (const auto mode = RepeatedRegionMode(owner_, condition, scalar_definitions_)) {
        if (!Predicate(mode)) {
          CHECK(predicates.size() < kFiniteVecPredicateLimit)
              << "Finite token invariant predicate budget exceeded";
          predicates.push_back(mode);
        }
        return;
      }
      CHECK(As<ConstBool>(condition) || As<Not>(condition) || As<And>(condition) || As<Or>(condition))
          << "Repeated finite Vec token branch lacks a qualified immutable invocation mode";
    }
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

std::optional<Command> ReadCommand(const CallPtr& call) {
  const bool set = IsOp(call, "system.set_flag");
  if (set || IsOp(call, "system.wait_flag")) {
    CHECK(call->args_.empty() && call->attrs_.empty() && call->kwargs_.size() == 4 &&
          call->GetKwarg<std::string>("core_type", "") == "aiv")
        << "Finite placement changed a literal Vec flag";
    return Command{set ? CommandKind::Set : CommandKind::Wait,
                   {static_cast<PipeType>(call->GetKwarg<int>("src_pipe")),
                    static_cast<PipeType>(call->GetKwarg<int>("dst_pipe"))},
                   call->GetKwarg<int>("event_id")};
  }
  for (const auto pipe : {PipeType::V, PipeType::MTE2, PipeType::MTE3}) {
    if (IsOp(call, RequireLocalSyncBarrier(pipe, FunctionType::AIV))) {
      CHECK(call->args_.empty() && call->attrs_.empty() && call->kwargs_.size() == 1 &&
            call->GetKwarg<std::string>("core_type", "") == "aiv")
          << "Finite placement changed a literal Vec barrier";
      return Command{CommandKind::Barrier, {pipe, pipe}, 0};
    }
  }
  return std::nullopt;
}

using Ranks = std::array<size_t, kPipeCount>;

// A positive literal scan can issue its first-only synchronization
// commands once, before entering the loop. Descriptor/coordinate setup
// before the leading commands issues no payload. Keep the original tape
// comparison after emission, including the allocator's ID lifetime proof.
class HoistScanEntryCommands final : public SyncStatementMutator {
 public:
  explicit HoistScanEntryCommands(const std::string& target) : target_(target) {}

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    const auto rewritten = As<ForStmt>(SyncStatementMutator::VisitStmt_(loop));
    const auto frame = LiteralIndexLoop::From(loop.get(), kFiniteScalarScanVisits);
    const auto body = As<SeqStmts>(rewritten->body_);
    if (!frame || frame->count <= 1 || !body) return rewritten;
    std::vector<StmtPtr> before, retained;
    bool at_entry = true;
    for (const auto& statement : body->stmts_) {
      if (at_entry) {
        const auto branch = As<IfStmt>(statement);
        if (branch && !branch->else_body_ && branch->return_vars_.empty() &&
            CommandsOnly(branch->then_body_) && FirstVisit(branch, loop, *frame)) {
          before.push_back(branch->then_body_);
          continue;
        }
        at_entry = ReadySetup(statement);
      }
      retained.push_back(statement);
    }
    if (before.empty()) return rewritten;
    auto steady = MutableCopy(rewritten);
    steady->body_ = SeqStmts::Flatten(std::move(retained), loop->span_);
    before.push_back(steady);
    return SeqStmts::Flatten(std::move(before), loop->span_);
  }

 private:
  const std::string& target_;

  bool ReadySetup(const StmtPtr& statement) const {
    if (const auto assign = As<AssignStmt>(statement)) {
      const auto call = As<Call>(assign->value_);
      return !call || static_cast<bool>(backend::QualifyBufferSyncNonPayload(call, target_));
    }
    const auto eval = As<EvalStmt>(statement);
    const auto call = eval ? As<Call>(eval->expr_) : nullptr;
    return call && backend::QualifyBufferSyncNonPayload(call, target_);
  }

  static bool CommandsOnly(const StmtPtr& statement) {
    if (const auto seq = As<SeqStmts>(statement)) {
      return !seq->stmts_.empty() && std::all_of(seq->stmts_.begin(), seq->stmts_.end(), CommandsOnly);
    }
    const auto eval = As<EvalStmt>(statement);
    return eval && As<Call>(eval->expr_) && ReadCommand(As<Call>(eval->expr_)).has_value();
  }

  static bool FirstVisit(const IfStmtPtr& branch, const ForStmtPtr& loop, const LiteralIndexLoop& frame) {
    FiniteScalarFacts facts;
    for (int64_t i = 0; i < frame.count; ++i) {
      facts[loop->loop_var_.get()] = frame.At(i, branch->span_);
      const auto taken = As<ConstBool>(FiniteScalarValue(branch->condition_, facts));
      if (!taken || taken->value_ != (i == 0)) return false;
    }
    return true;
  }
};

// Only a direct, single-command guard can be made unconditional. Its truth
// table must cover the literal loop regardless of block, mode or scalar data.
struct LoopEventBoundary {
  ForStmtPtr loop;
  StmtPtr wait_guard, set_guard;
  EventKey event;
  int64_t visits;
};

class LoopEventBoundaries final : public IRVisitor {
 public:
  std::map<EventKey, size_t> uses;
  std::vector<LoopEventBoundary> candidates;
  void VisitExpr(const ExprPtr&) override {}

 protected:
  void VisitStmt_(const ForStmtPtr& loop) override {
    if (inside_) {
      nested_ = true;
      VisitStmt(loop->body_);
      return;
    }
    std::map<EventKey, size_t> inside;
    inside_ = &inside;
    nested_ = false;
    VisitStmt(loop->body_);
    inside_ = nullptr;
    // Two added pairs cost four commands. Require at least twice that
    // many removed checks even on the shortest admitted execution.
    const auto frame = LiteralIndexLoop::From(loop.get(), kFiniteScalarScanVisits);
    const auto body = As<SeqStmts>(loop->body_);
    if (nested_ || !frame || frame->count < 4 || !body) {
      return;
    }
    std::map<EventKey, std::pair<StmtPtr, StmtPtr>> guards;
    for (const auto& stmt : body->stmts_) {
      const auto branch = As<IfStmt>(stmt);
      if (!branch || branch->else_body_ || !branch->return_vars_.empty()) {
        continue;
      }
      auto single = branch->then_body_;
      if (const auto seq = As<SeqStmts>(single); seq && seq->stmts_.size() == 1) {
        single = seq->stmts_[0];
      }
      const auto eval = As<EvalStmt>(single);
      const auto call = eval ? As<Call>(eval->expr_) : nullptr;
      const auto command = call ? ReadCommand(call) : std::nullopt;
      if (!command || command->kind == CommandKind::Barrier || inside.at(Key(*command)) != 2) {
        continue;
      }
      const bool is_set = command->kind == CommandKind::Set;
      if (!IsBoundaryGuard(branch, loop, *frame, is_set)) {
        continue;
      }
      auto& [wait, set] = guards[Key(*command)];
      (is_set ? set : wait) = stmt;
    }
    for (const auto& [event, sites] : guards) {
      const auto& [wait, set] = sites;
      if (wait && set) {
        candidates.push_back({loop, wait, set, event, frame->count});
      }
    }
  }

  void VisitStmt_(const EvalStmtPtr& stmt) override {
    const auto call = As<Call>(stmt->expr_);
    const auto command = call ? ReadCommand(call) : std::nullopt;
    if (!command || command->kind == CommandKind::Barrier) {
      return;
    }
    ++uses[Key(*command)];
    if (inside_) {
      ++(*inside_)[Key(*command)];
    }
  }

 private:
  std::map<EventKey, size_t>* inside_ = nullptr;
  bool nested_ = false;
  size_t work_ = 0;

  bool IsBoundaryGuard(const IfStmtPtr& guard, const ForStmtPtr& loop, const LiteralIndexLoop& frame,
                       bool is_set) {
    FiniteScalarFacts values;
    for (int64_t visit = 0; visit < frame.count; ++visit) {
      values[loop->loop_var_.get()] = frame.At(visit, guard->span_);
      size_t expression_work = 0;
      const auto taken = As<ConstBool>(FoldFiniteScalarValue(guard->condition_, values, expression_work, 0));
      work_ += expression_work;
      CHECK(work_ <= kTraceLimit) << "Finite loop event guard nomination exceeds its proof budget";
      if (!taken || taken->value_ != (is_set ? visit + 1 < frame.count : visit != 0)) {
        return false;
      }
    }
    return true;
  }
};

class PrimeAndDrainLoopEvent final : public SyncStatementMutator {
 public:
  PrimeAndDrainLoopEvent(const LoopEventBoundary& boundary, int external_id)
      : boundary_(boundary), external_id_(external_id) {}

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    if (loop != boundary_.loop) {
      return SyncStatementMutator::VisitStmt_(loop);
    }
    // Both sites are direct body children and dominate every actual visit.
    // Keep all payload cuts and the existing inter-visit transfers in place.
    auto body = MutableCopy(As<SeqStmts>(loop->body_));
    for (auto& stmt : body->stmts_) {
      if (stmt == boundary_.wait_guard || stmt == boundary_.set_guard) {
        stmt = As<IfStmt>(stmt)->then_body_;
      }
    }
    auto steady = MutableCopy(loop);
    steady->body_ = SeqStmts::Flatten(body->stmts_, body->span_);
    const auto [source, destination, id] = boundary_.event;
    const auto publish = PhysicalSyncCommandCall({replay::StepKind::Set, {source, destination}, id},
                                                 FunctionType::AIV, loop->span_);
    const auto drain = PhysicalSyncCommandCall({replay::StepKind::Wait, {source, destination}, id},
                                               FunctionType::AIV, loop->span_);
    return SeqStmts::Flatten({std::make_shared<EvalStmt>(publish, loop->span_), steady,
                              std::make_shared<EvalStmt>(drain, loop->span_)},
                             loop->span_);
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& stmt) override {
    const auto call = As<Call>(stmt->expr_);
    auto command = call ? ReadCommand(call) : std::nullopt;
    if (!command || command->kind == CommandKind::Barrier || Key(*command) != boundary_.event) {
      return stmt;
    }
    // A lexical drain is not an ordering path back to the producer. Give
    // both ends of every external use a different bank as a single group.
    command->id = external_id_;
    return std::make_shared<EvalStmt>(PhysicalSyncCommandCall(*command, FunctionType::AIV, stmt->span_),
                                      stmt->span_);
  }

 private:
  const LoopEventBoundary& boundary_;
  int external_id_;
};

struct CompletionFrontiers {
  std::array<Ranks, kPipeCount> gates{};
  Ranks issued{};
  std::vector<Ranks> starts;

  Ranks Capture(PipeType pipe) const {
    const auto p = static_cast<size_t>(pipe);
    auto ranks = gates[p];
    ranks[p] = issued[p];
    return ranks;
  }

  void Wait(PipeType pipe, const Ranks& fact) {
    auto& gate = gates[static_cast<size_t>(pipe)];
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = std::max(gate[i], fact[i]);
  }

  void Payload(PipeType pipe) {
    const auto p = static_cast<size_t>(pipe);
    if (pipe == PipeType::S) gates[p][p] = issued[p];
    starts.push_back(gates[p]);
    ++issued[p];
  }
};

std::vector<Ranks> PhysicalFrontiers(const std::vector<Event>& events,
                                     const std::map<const Call*, PipeType>& pipes,
                                     bool verify_reuse = false) {
  struct Publication {
    Ranks payloads;
    Ranks waits;
  };
  CompletionFrontiers order;
  std::map<EventKey, Publication> pending;
  std::map<EventKey, size_t> consumed;
  std::array<Ranks, kPipeCount> wait_ancestors{};
  Ranks waits{};
  for (const auto& [payload, command] : events) {
    if (payload) {
      order.Payload(pipes.at(payload));
      continue;
    }
    const auto [source, destination] = command.direction;
    const auto key = Key(command);
    const auto from = static_cast<size_t>(source), to = static_cast<size_t>(destination);
    switch (command.kind) {
      case CommandKind::Set:
        // Apply the finite allocator's consumption-ancestry criterion to
        // the actual tape. An earlier lexical wait is insufficient.
        CHECK(!verify_reuse || wait_ancestors[from][to] >= consumed[key])
            << "Repeated Vec publication is not causally after its previous consumption";
        CHECK(pending.emplace(key, Publication{order.Capture(source), wait_ancestors[from]}).second)
            << "Repeated Vec publication overwrites an existing event";
        break;
      case CommandKind::Wait: {
        const auto found = pending.find(key);
        CHECK(found != pending.end()) << "Repeated Vec wait has no publication";
        order.Wait(destination, found->second.payloads);
        if (verify_reuse) {
          for (size_t i = 0; i < kPipeCount; ++i) {
            wait_ancestors[to][i] = std::max(wait_ancestors[to][i], found->second.waits[i]);
          }
          wait_ancestors[to][to] = consumed[key] = ++waits[to];
        }
        pending.erase(found);
        break;
      }
      case CommandKind::Barrier:
        order.Wait(source, order.Capture(source));
        break;
      case CommandKind::Payload:
        INTERNAL_CHECK(false) << "Finite command tape has an unbound payload";
        break;
    }
  }
  CHECK(pending.empty()) << "Repeated Vec physical replay leaves an event live";
  return std::move(order.starts);
}

class Trace {
 public:
  Trace(const FunctionPtr& owner, const Control& control, const std::string& target, Activation activation,
        size_t& work, bool replay, bool sparse = false, const PayloadOrigins* origins = nullptr)
      : control_(control),
        target_(target),
        activation_(activation),
        work_(work),
        replay_(replay),
        sparse_(sparse),
        origins_(origins) {
    if (control_.active_rows) {
      size_t remaining = activation_.second;
      int64_t active = 0;
      while (remaining) {
        ++active;
        remaining >>= 1;
      }
      const auto& rows = *control_.active_rows;
      // All scalar valuations with this prefix length traverse the same
      // schedule. One coordinate witness suffices to replay that case.
      values_[rows.extent.get()] = active ? rows.Origin(activation_.first, active - 1) + 1 : 0;
    }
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
  std::vector<int64_t> position_visits;
  std::vector<Event> events;
  CompletionFrontiers logical_order;
  std::set<const Stmt*> stale_waits;
  std::map<const Call*, PipeType> pipes;

 private:
  const Control& control_;
  std::string target_;
  Activation activation_;
  size_t& work_;
  bool replay_;
  bool sparse_;
  const PayloadOrigins* origins_;
  bool returned_ = false;
  ForStmtPtr loop_;
  int64_t visit_ = 0;
  std::optional<int64_t> outer_visit_;
  ValueMap values_;
  FiniteScalarFacts scalar_facts_;
  TokenMap tokens_;
  std::map<const Expr*, std::pair<PipeType, Ranks>> facts_;
  std::set<const Expr*> completed_;
  std::vector<StmtPtr> flat_;

  void AddCut(const StmtPtr& original, const StmtPtr& flattened) {
    positions.emplace_back(nullptr, cuts.size());
    if (control_.repeated) position_visits.push_back(loop_ ? visit_ : -1);
    cuts.push_back({original, loop_, visit_, values_.count(control_.block.get()) != 0, outer_visit_});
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
      if (control_.repeated || control_.scalar_scans) {
        if (IsOp(call, "sync.record")) {
          const auto pipe = RequireSyncPipeKwarg(call, "pipe");
          facts_.emplace(var.get(), std::make_pair(pipe, logical_order.Capture(pipe)));
        } else if (const auto fact = facts_.find(value.get()); fact != facts_.end()) {
          facts_.emplace(var.get(), fact->second);
        } else {
          CHECK(IsOp(As<Call>(value), "sync.completed") || completed_.count(value.get()))
              << "Repeated finite Vec requires single captured facts";
          completed_.insert(var.get());
        }
      }
      AddCut(statement, std::make_shared<AssignStmt>(var, value, statement->span_));
    } else if (control_.scalar_scans && As<ScalarType>(statement->var_->GetType())) {
      if (const auto call = As<Call>(statement->value_); IsOp(call, "buffer.read")) {
        NativePayload(call, statement->span_);
      }
      scalar_facts_[statement->var_.get()] = FiniteScalarValue(statement->value_, scalar_facts_);
    } else if (statement->var_ == control_.block) {
      const auto worker = control_.repeated ? control_.repeated->workers.first : activation_.first;
      values_.emplace(statement->var_.get(), worker);
    }
  }

  void Evaluate(const EvalStmtPtr& statement) {
    const auto call = As<Call>(statement->expr_);
    CHECK(call) << "Finite tokens require original direct operations";
    if (IsOp(call, "sync.wait")) {
      CHECK(!replay_) << "A logical wait survived physical emission";
      auto wait = MutableCopy(call);
      wait->args_[0] = Value(call->args_[0]);
      if (control_.repeated || control_.scalar_scans) {
        if (const auto fact = facts_.find(wait->args_[0].get()); fact != facts_.end()) {
          const auto& [source, ranks] = fact->second;
          const auto destination = RequireSyncPipeKwarg(call, "dst_pipe");
          if (source == destination &&
              ranks[static_cast<size_t>(source)] < logical_order.issued[static_cast<size_t>(source)]) {
            stale_waits.insert(statement.get());
          }
          logical_order.Wait(destination, ranks);
        } else {
          CHECK(IsOp(As<Call>(wait->args_[0]), "sync.completed") || completed_.count(wait->args_[0].get()))
              << "Repeated finite Vec wait must use a captured or completed fact";
        }
      }
      AddCut(statement, std::make_shared<EvalStmt>(wait, statement->span_));
      return;
    }
    if (backend::QualifyBufferSyncNonPayload(call, target_)) {
      return;
    }
    NativePayload(call, statement->span_);
  }

  void NativePayload(const CallPtr& call, const Span& span) {
    if (replay_) {
      if (const auto command = ReadCommand(call)) {
        events.emplace_back(nullptr, *command);
      } else {
        const auto found = origins_ ? origins_->find(call.get()) : PayloadOrigins::const_iterator{};
        events.emplace_back(origins_ && found != origins_->end() ? found->second : call.get(), Command{});
      }
    } else {
      auto native = MutableCopy(call);
      const auto operation = backend::QualifyBufferSyncOperation(call, FunctionType::AIV, target_);
      const auto pipe = operation.Implementation().Pipe();
      input.segments.front().sites.push_back({native, nullptr, pipe, {}});
      pipes.emplace(call.get(), pipe);
      if (control_.repeated || control_.scalar_scans) {
        logical_order.Payload(pipe);
      }
      flat_.push_back(std::make_shared<EvalStmt>(native, span));
      positions.emplace_back(call.get(), std::nullopt);
      if (control_.repeated) position_visits.push_back(loop_ ? visit_ : -1);
    }
  }

  std::vector<ExprPtr> YieldValues(const YieldStmtPtr& yield, size_t count) const {
    CHECK((yield ? yield->value_.size() : 0) == count) << "Finite token region result arity mismatch";
    std::vector<ExprPtr> result;
    if (yield) {
      for (const auto& value : yield->value_) {
        result.push_back(CarryValue(value));
      }
    }
    return result;
  }

  ExprPtr CarryValue(const ExprPtr& value) const {
    if (IsToken(value)) return Value(value);
    if (control_.scalar_scans) return FiniteScalarValue(value, scalar_facts_);
    CHECK(control_.repeated && replay_) << "Finite token regions require token-only result transport";
    return std::make_shared<ConstInt>(control_.Coordinate(value, values_, work_), DataType::INDEX,
                                      value->span_);
  }

  void BindCarry(const VarPtr& result, const ExprPtr& value) {
    if (IsToken(result)) {
      tokens_[result.get()] = value;
    } else if (control_.scalar_scans) {
      scalar_facts_[result.get()] = value;
    } else {
      values_[result.get()] = As<ConstInt>(value)->value_;
    }
  }

  bool MaskTaken() const {
    if (!sparse_) return visit_ < activation_.first;
    const auto& region = *control_.repeated;
    const auto count = region.Count(region.workers.first);
    // Spread the same number of active visits through the original positions
    // to exercise idle leading/intervening visits in emitted SSA.
    return (visit_ + 1) * activation_.first / count > visit_ * activation_.first / count;
  }

  void Loop(const ForStmtPtr& loop) {
    CHECK((!loop_ || (control_.active_rows && !outer_visit_ && As<ConstInt>(loop->start_) &&
                      As<ConstInt>(loop->stop_) && As<ConstInt>(loop->step_))) &&
          loop->kind_ == ForKind::Sequential && loop->hardware_loop_policy_ == HardwareLoopPolicy::Auto &&
          loop->iter_args_.size() == loop->return_vars_.size())
        << "Finite token recurrence requires one ordinary source loop frame";
    const auto start = control_.Coordinate(loop->start_, values_, work_);
    const auto stop = control_.Coordinate(loop->stop_, values_, work_);
    const auto step = control_.Coordinate(loop->step_, values_, work_);
    CHECK(step > 0) << "Finite token recurrence needs positive loop stride";
    std::vector<ExprPtr> carries;
    for (const auto& argument : loop->iter_args_) {
      carries.push_back(CarryValue(argument->initValue_));
    }
    const auto previous = std::exchange(loop_, loop);
    const auto previous_visit = std::exchange(visit_, 0);
    if (previous) {
      outer_visit_ = previous_visit;
    }
    for (auto coordinate = start; coordinate < stop; coordinate = Index(__int128(coordinate) + step)) {
      const auto limit = control_.scalar_scans ? kFiniteScalarScanVisits : kVisitLimit;
      CHECK(visit_ < limit) << "Finite token loop visit budget exceeded";
      values_[loop->loop_var_.get()] = coordinate;
      if (control_.scalar_scans) {
        scalar_facts_[loop->loop_var_.get()] =
            std::make_shared<ConstInt>(coordinate, DataType::INDEX, loop->span_);
      }
      for (size_t i = 0; i < carries.size(); ++i) {
        BindCarry(loop->iter_args_[i], carries[i]);
      }
      carries = YieldValues(Read(loop->body_), carries.size());
      ++visit_;
    }
    values_.erase(loop->loop_var_.get());
    for (size_t i = 0; i < carries.size(); ++i) {
      BindCarry(loop->return_vars_[i], carries[i]);
    }
    loop_ = previous;
    visit_ = previous_visit;
    if (previous) {
      outer_visit_.reset();
    }
  }

  void ScalarBranch(const IfStmtPtr& branch) {
    auto evaluate = [&](const StmtPtr& arm) {
      const auto yielded = arm ? Read(arm) : nullptr;
      return YieldValues(yielded, branch->return_vars_.size());
    };
    std::vector<ExprPtr> values;
    const auto taken = control_.ScalarTaken(branch->condition_, scalar_facts_, activation_.second, work_);
    if (taken) {
      values = evaluate(*taken ? branch->then_body_ : branch->else_body_.value_or(nullptr));
    } else {
      CHECK(IsFiniteScalarValueRegion(branch)) << "Finite token scan has a data-dependent payload guard";
      const auto incoming = scalar_facts_;
      auto then_values = evaluate(branch->then_body_);
      scalar_facts_ = incoming;
      values = JoinFiniteScalarValues(std::move(then_values), evaluate(branch->else_body_.value_or(nullptr)));
      scalar_facts_ = incoming;
    }
    for (size_t i = 0; i < values.size(); ++i) BindCarry(branch->return_vars_[i], values[i]);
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
      if (control_.scalar_scans) {
        ScalarBranch(branch);
        return nullptr;
      }
      const bool masked = control_.repeated && control_.masks.count(branch->condition_.get());
      const auto taken =
          masked ? MaskTaken() : control_.Taken(branch->condition_, values_, activation_.second, work_);
      const auto yielded = taken                ? Read(branch->then_body_)
                           : branch->else_body_ ? Read(*branch->else_body_)
                                                : nullptr;
      const auto values = YieldValues(yielded, branch->return_vars_.size());
      for (size_t i = 0; i < values.size(); ++i) {
        BindCarry(branch->return_vars_[i], values[i]);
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
  bool nested;
  FiniteVariants variants;
};

using PlacementMap = std::map<const Stmt*, Placement>;

std::vector<Event> AddPlan(const Trace& trace, const FlatPhysicalSyncPlan& plan, Activation activation,
                           PlacementMap& placements, bool active_rows,
                           std::vector<int64_t>* event_visits = nullptr) {
  const auto commands = FlatSyncPlacementScripts(plan, trace.cuts.size());
  for (size_t i = 0; i < trace.cuts.size(); ++i) {
    const auto& cut = trace.cuts[i];
    auto& placement =
        placements
            .try_emplace(cut.original.get(),
                         Placement{cut.original, cut.loop, cut.block_ready, cut.outer_visit.has_value(), {}})
            .first->second;
    CHECK(placement.loop == cut.loop && placement.block_ready == cut.block_ready &&
          placement.nested == cut.outer_visit.has_value())
        << "Finite token cut has incompatible source scopes";
    auto key = activation;
    if (active_rows) {
      key.first = cut.outer_visit.value_or(0);
    }
    placement.variants[commands[i]][key].insert(cut.visit);
  }
  std::vector<Event> proof;
  for (size_t i = 0; i < trace.positions.size(); ++i) {
    const auto& [payload, index] = trace.positions[i];
    if (index) {
      for (const auto& command : commands[*index]) {
        proof.emplace_back(nullptr, command);
        if (event_visits) event_visits->push_back(trace.position_visits[i]);
      }
    } else {
      proof.emplace_back(payload, Command{});
      if (event_visits) event_visits->push_back(trace.position_visits[i]);
    }
  }
  return proof;
}

using Proofs = std::map<Activation, std::vector<Event>>;

// Remove the fresh first and last pairs, then restore the original ID for
// external transfers. Exact tape equality proves that every retained command
// matches the same original use at the same payload cut, including skipped
// loop arms. The physical replay separately checks the fresh pairs.
bool PreservesOriginalTape(const std::vector<Event>& observed, const std::vector<Event>& original,
                           const LoopEventBoundary& boundary, int external_id, bool& exercised) {
  const auto [source, destination, id] = boundary.event;
  const EventKey external{source, destination, external_id};
  const auto ring_commands = 2 * static_cast<size_t>(boundary.visits + 1);
  auto expected = original.begin();
  size_t visited = 0;
  for (const auto& [payload, issued] : observed) {
    auto command = issued;
    if (!payload && command.kind != CommandKind::Barrier) {
      const auto key = Key(command);
      if (key == boundary.event) {
        const auto ordinal = visited++;
        if (ordinal < 2 || ordinal >= ring_commands - 2) {
          continue;
        }
      } else if (key == external) {
        command.id = id;
      }
    }
    if (expected == original.end() || *expected++ != Event{payload, command}) {
      return false;
    }
  }
  exercised |= visited != 0;
  return expected == original.end() && (visited == 0 || visited == ring_commands);
}

// The incumbent tape is already bound by FiniteLowering. It is the
// completion-order reference even when the optional trial is refused.
void TryLoopEventBoundary(PhysicalSyncRealization& incumbent, const Control& control,
                          const std::string& target, const std::optional<std::vector<int>>& eligible,
                          const SyncNativeReservations& native, const std::map<const Call*, PipeType>& pipes,
                          const Proofs& proof) {
  LoopEventBoundaries inventory;
  inventory.VisitStmt(incumbent.function->body_);
  const LoopEventBoundary* best = nullptr;
  int external_id = -1;
  for (const auto& candidate : inventory.candidates) {
    if (best && best->visits >= candidate.visits) {
      continue;
    }
    const auto& [source, destination, id] = candidate.event;
    int spare = id;
    if (inventory.uses.at(candidate.event) > 2) {
      const auto pool = SyncEligibleIds(incumbent.function, target, {source, destination}, eligible, native);
      const auto free = std::find_if(pool.begin(), pool.end(), [&](int other) {
        return !inventory.uses.count({source, destination, other});
      });
      if (free == pool.end()) {
        continue;
      }
      spare = *free;
    }
    best = &candidate;
    external_id = spare;
  }
  if (!best) {
    return;
  }
  auto trial = MutableCopy(incumbent.function);
  trial->body_ = PrimeAndDrainLoopEvent(*best, external_id).VisitStmt(trial->body_);
  RequireFiniteVecGuardScope(trial);
  size_t work = 0;
  bool exercised = false;
  for (const auto& [activation, expected] : proof) {
    const auto observed = Trace(trial, control, target, activation, work, true);
    if (!PreservesOriginalTape(observed.events, expected, *best, external_id, exercised) ||
        PhysicalFrontiers(observed.events, pipes, true) != PhysicalFrontiers(expected, pipes)) {
      return;
    }
  }
  if (!exercised) {
    return;
  }
  if (incumbent.region_resources) {
    auto resources = std::make_shared<SyncRegionResourceSummary>(*incumbent.region_resources);
    const auto [source, destination, id] = best->event;
    resources->consuming[{source, destination}].insert(external_id);
    incumbent.region_resources = std::move(resources);
  }
  incumbent.function = trial;
  ++incumbent.set_sites;
  ++incumbent.wait_sites;
  ++incumbent.scheduled_loops;
  incumbent.schedule_boundary_commands += 2;
  incumbent.finite_minimum = false;
  SyncScheduleCandidateReceipt receipt{"<function>", "boundary", "selected",
                                       "primed and drained a finite loop-carried event"};
  receipt.selected = true;
  incumbent.schedule_choices.push_back(std::move(receipt));
}

// A shorter active subsequence has the same payload prefix, event
// publications and consumptions as the maximal allocated tape. Finish only
// its still-live events after all payload issues. These waits cannot change
// any payload prerequisite or require another publication of an event ID.
void CloseRepeatedPrefixes(const std::vector<Event>& longest, const std::vector<int64_t>& visits,
                           int64_t count, size_t mode, Proofs& proof, FiniteVariants& drains) {
  std::set<std::tuple<PipeType, PipeType, int>> pending;
  std::vector<Event> prefix;
  size_t cursor = 0;
  for (int64_t n = 0; n <= count; ++n) {
    while (cursor < longest.size() && visits[cursor] < n) {
      const auto& [payload, command] = longest[cursor];
      CHECK(visits[cursor] >= 0) << "Repeated Vec root has a command outside its active visits";
      if (!payload) {
        if (command.kind == CommandKind::Set) {
          CHECK(pending.insert(Key(command)).second)
              << "Repeated Vec allocation publishes an already live event";
        } else if (command.kind == CommandKind::Wait) {
          CHECK(pending.erase(Key(command)) == 1) << "Repeated Vec allocation consumes an unavailable event";
        }
      }
      prefix.push_back(longest[cursor++]);
    }
    Commands closing;
    for (const auto& [source, destination, id] : pending) {
      closing.push_back({CommandKind::Wait, {source, destination}, id});
    }
    auto& expected = proof.emplace(Activation{n, mode}, prefix).first->second;
    for (const auto& command : closing) expected.emplace_back(nullptr, command);
    drains[closing][{n, mode}].insert(0);
  }
  CHECK(cursor == longest.size() && pending.empty()) << "Repeated Vec maximal allocation left a live event";
}

using Interval = std::pair<int64_t, int64_t>;

class FiniteBodyCalls final : public IRVisitor {
 public:
  std::vector<CallPtr> calls;
  bool nested = false;

  void VisitStmt(const StmtPtr& statement) override {
    if (const auto call = transform_utils::GetCallFromStmt(statement)) calls.push_back(call);
    IRVisitor::VisitStmt(statement);
  }
  void VisitStmt_(const ForStmtPtr&) override { nested = true; }
  void VisitExpr(const ExprPtr&) override {}
};

class Emit final : public PhysicalSyncCutMaterializer {
 public:
  Emit(const FunctionPtr& owner, const Control& control, Interval blocks, const PlacementMap& placements,
       const FiniteVariants& drains, const std::string& target, const SyncSchedulePolicy& policy)
      : control_(control),
        blocks_(blocks),
        placements_(placements),
        drains_(drains),
        target_(target),
        names_(owner),
        policy_(policy),
        growth_(policy) {}

  PhysicalSyncRealization result;
  PayloadOrigins origins;

  // Consume allocated scripts, including empty activations and the exit
  // drains, before walking source statements or constructing per-cut IfStmts.
  void Prepare() {
    shared_ = true;
    if (control_.repeated) {
      PrepareRepeatedFrame(control_.repeated->loop);
      loops_.try_emplace(control_.repeated->loop.get());
    }
    for (const auto& [cut, placement] : placements_) {
      auto scripts = Describe(placement.variants, placement.cut->span_);
      if (placement.loop) {
        loops_[placement.loop.get()].push_back(&placement);
        scripts_.emplace(cut, std::move(scripts));
      } else {
        root_cuts_.emplace(cut, PrepareCut(placement, scripts));
      }
    }
    for (const auto& [frame, cuts] : loops_) {
      const auto literal = LiteralIndexLoop::From(frame, kVisitLimit);
      const auto count = literal ? literal->count : 0;
      rolled_.emplace(frame, physical::PrepareSchedulePhase(0, count, 1, [&](auto& phase, int64_t) {
                        auto& visit = phase.statement_visits.emplace_back();
                        for (const auto* placement : cuts) {
                          const auto cut = placement->cut.get();
                          visit.emplace(cut, PrepareCut(*placement, scripts_.at(cut)));
                        }
                      }));
    }
    if (control_.repeated) {
      // The active count is a loop result, so its guard belongs at the exit.
      const auto& loop = control_.repeated->loop;
      auto& phase = rolled_.at(loop.get());
      const auto& span = loop->span_;
      phase.end = control_.repeated->Count(control_.repeated->workers.first);
      phase.exit = physical::PrepareAllocatedVisitScripts(
          Describe(drains_, span), active_count_,
          {0, control_.repeated->Count(control_.repeated->workers.first)}, control_.predicates, nullptr, span,
          guard_budget_, result);
      const auto label = loop->loop_var_->name_hint_ + "#0";
      result.schedule_choices.push_back(
          {label, policy_.mode, "ineligible", "sparse original visits use a carried active ordinal"});
      auto& receipt = result.schedule_choices.emplace_back(
          SyncScheduleCandidateReceipt{label, "guarded", "fallback", "shared finite visit and exit scripts"});
      receipt.selected = true;
    }
  }

 protected:
  StmtPtr PlacementAt(const StmtPtr& statement) override {
    if (const auto found = placements_.find(statement.get()); found != placements_.end()) {
      if (phase_) return EmitForest(phase_->at(statement.get()), statement->span_);
      if (shared_) {
        const auto& loop = found->second.loop;
        const auto& cuts = loop ? rolled_.at(loop.get()).statement_visits.front() : root_cuts_;
        return EmitForest(cuts.at(statement.get()), statement->span_);
      }
      return CommandsAt(found->second);
    }
    if (const auto eval = As<EvalStmt>(statement); eval && IsOp(As<Call>(eval->expr_), "sync.wait")) {
      return Empty(statement->span_);
    }
    if (const auto assign = As<AssignStmt>(statement); assign && IsToken(assign->var_)) {
      return Empty(statement->span_);
    }
    return nullptr;
  }

  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    auto result_loop = MutableCopy(loop);
    if (control_.repeated && loop == control_.repeated->loop) {
      return RepeatedLoop(result_loop);
    }
    if (shared_ && loops_.count(loop.get())) {
      if (auto phase = TryPhases(loop, loops_.at(loop.get()))) return phase;
    }
    result_loop->body_ = VisitStmt(loop->body_);
    Filter(result_loop->iter_args_);
    Filter(result_loop->return_vars_);
    return result_loop;
  }

  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    auto updated = MutableCopy(As<IfStmt>(SyncStatementMutator::VisitStmt_(branch)));
    Filter(updated->return_vars_);
    if (const auto mask = mask_outputs_.find(branch.get()); mask != mask_outputs_.end()) {
      const auto& path = control_.repeated->masks;
      const auto position = std::find(path.begin(), path.end(), branch);
      INTERNAL_CHECK(position != path.end()) << "Missing original repeated Vec mask";
      const auto next = std::next(position);
      const auto& span = branch->span_;
      ExprPtr active =
          next == path.end()
              ? ExprPtr(std::make_shared<Add>(ordinal_, IndexValue(1, span), DataType::INDEX, span))
              : ExprPtr(mask_outputs_.at(next->get()));
      updated->then_body_ = WithCountYield(updated->then_body_, active);
      updated->else_body_ = WithCountYield(updated->else_body_.value_or(Empty(span)), ordinal_);
      updated->return_vars_.push_back(mask->second);
      return updated;
    }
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
  const FiniteVariants& drains_;
  const std::string& target_;
  SyncTokenNames names_;
  const SyncSchedulePolicy& policy_;
  physical::LoopPhaseBudget growth_;
  bool shared_ = false;
  using StatementForest = std::map<const Stmt*, physical::ControlForest>;
  StatementForest root_cuts_;
  std::map<const ForStmt*, physical::PreparedSchedulePhase> rolled_;
  const StatementForest* phase_ = nullptr;
  std::map<const Stmt*, std::vector<physical::AllocatedVisitScript>> scripts_;
  std::map<const ForStmt*, std::vector<const Placement*>> loops_;
  size_t loop_ordinal_ = 0;
  IterArgPtr ordinal_;
  ForStmtPtr ordinal_domain_;
  VarPtr active_count_;
  std::map<const IfStmt*, VarPtr> mask_outputs_;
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

  static ExprPtr IndexValue(int64_t value, const Span& span) {
    return std::make_shared<ConstInt>(value, DataType::INDEX, span);
  }

  static StmtPtr WithCountYield(const StmtPtr& body, const ExprPtr& count) {
    const auto seq = As<SeqStmts>(body);
    auto statements = seq ? seq->stmts_ : std::vector<StmtPtr>{body};
    std::vector<ExprPtr> yields;
    if (!statements.empty()) {
      if (const auto previous = As<YieldStmt>(statements.back())) {
        yields = previous->value_;
        statements.pop_back();
      }
    }
    yields.push_back(count);
    statements.push_back(std::make_shared<YieldStmt>(yields, body->span_));
    return SeqStmts::Flatten(std::move(statements), body->span_);
  }

  void PrepareRepeatedFrame(const ForStmtPtr& loop) {
    const auto& region = *control_.repeated;
    const auto maximum = region.Count(region.workers.first);
    const auto& span = loop->span_;
    const auto index_type = std::make_shared<ScalarType>(DataType::INDEX);
    ordinal_ =
        std::make_shared<IterArg>(names_.Next("finite_active_visit_"), index_type, IndexValue(0, span), span);
    for (const auto& mask : region.masks) {
      mask_outputs_.emplace(
          mask.get(), std::make_shared<Var>(names_.Next("finite_active_visit_"), index_type, mask->span_));
    }
    // This synthetic frame only describes the guard coordinate to the shared
    // selector emitter. The physical owner keeps its one original work loop.
    ordinal_domain_ = std::make_shared<ForStmt>(ordinal_, IndexValue(0, span), IndexValue(maximum, span),
                                                IndexValue(1, span), std::vector<IterArgPtr>{}, Empty(span),
                                                std::vector<VarPtr>{}, span);
    active_count_ = std::make_shared<Var>(names_.Next("finite_active_count_"), index_type, span);
  }

  StmtPtr RepeatedLoop(const std::shared_ptr<ForStmt>& loop) {
    const auto& region = *control_.repeated;
    const auto maximum = region.Count(region.workers.first);
    const auto& span = loop->span_;
    if (!ordinal_) PrepareRepeatedFrame(loop);
    loop->body_ = WithCountYield(VisitStmt(loop->body_), mask_outputs_.at(region.masks.front().get()));
    Filter(loop->iter_args_);
    Filter(loop->return_vars_);
    loop->iter_args_.push_back(ordinal_);
    loop->return_vars_.push_back(active_count_);
    const auto exit = shared_ ? EmitForest(rolled_.at(region.loop.get()).exit, span)
                              : EmitVariants(drains_, active_count_, {0, maximum}, nullptr, span);
    return SeqStmts::Flatten({loop, exit}, span);
  }

  std::tuple<ExprPtr, Interval, ForStmtPtr> CutFrame(const Placement& placement) const {
    const auto& span = placement.cut->span_;
    ExprPtr block = placement.block_ready ? control_.block : nullptr;
    auto domain = blocks_;
    auto loop = placement.loop;
    if (control_.repeated) {
      domain = {0, 0};
      block = nullptr;
      loop = placement.loop ? ordinal_domain_ : nullptr;
    } else if (control_.active_rows) {
      domain = {0, 0};
      block = nullptr;
      if (placement.nested) {
        const auto& outer = control_.active_rows->outer;
        const auto difference = std::make_shared<Sub>(outer->loop_var_, outer->start_, DataType::INDEX, span);
        block = std::make_shared<FloorDiv>(difference, outer->step_, DataType::INDEX, span);
        domain.second = control_.active_rows->count - 1;
      }
    }
    return {block, domain, loop};
  }

  StmtPtr CommandsAt(const Placement& placement) {
    const auto [block, domain, loop] = CutFrame(placement);
    return EmitVariants(placement.variants, block, domain, loop, placement.cut->span_);
  }

  static std::vector<physical::AllocatedVisitScript> Describe(const FiniteVariants& variants,
                                                              const Span& span) {
    std::vector<physical::AllocatedVisitScript> scripts;
    for (const auto& [steps, activations] : variants) {
      auto& script = scripts.emplace_back();
      script.visits = activations;
      for (const auto& step : steps) {
        script.commands.push_back(PhysicalSyncCommandCall(step, FunctionType::AIV, span));
      }
    }
    return scripts;
  }

  physical::ControlForest PrepareCut(const Placement& placement,
                                     const std::vector<physical::AllocatedVisitScript>& scripts,
                                     std::optional<int64_t> visit = std::nullopt) {
    const auto [block, domain, loop] = CutFrame(placement);
    return physical::PrepareAllocatedVisitScripts(scripts, block, domain, control_.predicates, loop,
                                                  placement.cut->span_, guard_budget_, result, visit);
  }

  StmtPtr EmitForest(const physical::ControlForest& commands, const Span& span) {
    // The bounded finite reader knows the original activation and live
    // ordinal. Keep those expressions inline for its independent readback.
    return SeqStmts::Flatten(
        physical::MaterializeFrozenCommands(commands, names_, result, physical::RadixBoxGuard::True(),
                                            /*share_scalar_bindings=*/false),
        span);
  }

  // Repeating a script requires the full activation map to repeat, including
  // empty and absent cuts. Looking only at nonempty scripts would merge visits
  // where the same payload branch has a different launch mask.
  static bool HasPeriod(const std::vector<const Placement*>& placements, int64_t count, int64_t period) {
    for (const auto* placement : placements) {
      for (const auto& [steps, activations] : placement->variants) {
        for (const auto& [key, points] : activations) {
          for (int64_t visit = period; visit < count; ++visit) {
            if (points.count(visit) != points.count(visit % period)) return false;
          }
        }
      }
    }
    return true;
  }

  StmtPtr TryPhases(const ForStmtPtr& loop, const std::vector<const Placement*>& placements) {
    const auto label = loop->loop_var_->name_hint_ + "#" + std::to_string(loop_ordinal_++);
    SyncScheduleCandidateReceipt receipt{label, policy_.mode, "ineligible", ""};
    auto finish = [&](StmtPtr replacement) {
      if (replacement) {
        receipt.selected = true;
        receipt.status = "selected_forced";
      } else {
        auto& fallback = result.schedule_choices.emplace_back(SyncScheduleCandidateReceipt{
            label, "guarded", "fallback", "retained original finite visit frame"});
        fallback.selected = true;
      }
      result.schedule_choices.push_back(receipt);
      return replacement;
    };
    const auto frame = LiteralIndexLoop::From(loop.get(), kVisitLimit);
    FiniteBodyCalls source;
    source.VisitStmt(loop->body_);
    const auto token_only = [](const auto& var) { return IsToken(var); };
    if (control_.scalar_scans || control_.repeated || source.nested || !frame || !loop->attrs_.empty() ||
        loop->hardware_loop_policy_ != HardwareLoopPolicy::Auto ||
        !std::all_of(loop->iter_args_.begin(), loop->iter_args_.end(), token_only) ||
        !std::all_of(loop->return_vars_.begin(), loop->return_vars_.end(), token_only)) {
      receipt.reason = "requires an innermost literal visit frame with no physical carries";
      return finish(nullptr);
    }
    const auto count = frame->count;
    if (count < 2) {
      receipt.reason = "fewer than two original visits";
      return finish(nullptr);
    }
    const bool inner = placements.front()->nested;
    int64_t period = !inner && count <= 4 ? count : 0;
    if (inner) {
      for (int64_t trial = 2; trial <= 4 && trial <= count; ++trial) {
        if (HasPeriod(placements, count, trial)) {
          period = trial;
          break;
        }
      }
    }
    if (!period || __int128(period) * frame->step > std::numeric_limits<int64_t>::max() ||
        HasPeriod(placements, count, 1)) {
      receipt.reason = "no finite visit variation in a short loop or a proved inner period";
      return finish(nullptr);
    }
    const auto end = count / period * period;
    const auto copies = period + count - end;
    const auto payloads = std::count_if(source.calls.begin(), source.calls.end(), [&](const auto& call) {
      return !IsOp(call, "sync.record") && !IsOp(call, "sync.wait") && !IsOp(call, "sync.join") &&
             !IsOp(call, "sync.completed") && !backend::QualifyBufferSyncNonPayload(call, target_);
    });
    receipt.payload_sites = copies * payloads;
    const size_t extra_payloads = (copies - 1) * payloads;
    if (!growth_.Fits(extra_payloads, 0, receipt)) return finish(nullptr);
    auto prepare = [&](int64_t first, int64_t last, int64_t stride) {
      return physical::PrepareSchedulePhase(first, last, stride, [&](auto& phase, int64_t residue) {
        auto& cuts = phase.statement_visits.emplace_back();
        for (const auto* placement : placements) {
          const auto cut = placement->cut.get();
          cuts.emplace(cut, PrepareCut(*placement, scripts_.at(cut), first + residue));
        }
      });
    };
    std::vector<physical::PreparedSchedulePhase> phases{prepare(0, end, period)};
    if (end < count) phases.push_back(prepare(end, count, count - end));
    PayloadOrigins origins_before;
    std::vector<StmtPtr> replacement;
    for (const auto& phase : phases) {
      replacement.push_back(EmitPhase(loop, phase, *frame, origins_before));
    }
    const auto nodes = physical::ExpandedSyncScheduleNodes(replacement);
    if (!nodes) {
      receipt.status = "cost_unproved";
      receipt.reason = "expanded replacement size overflow";
      return finish(nullptr);
    }
    receipt.control_node_bound = *nodes;
    if (!growth_.Fits(extra_payloads, *nodes, receipt)) return finish(nullptr);
    growth_.Commit(extra_payloads, *nodes, receipt);
    origins.merge(origins_before);
    result.schedule_payload_growth_debit = growth_.Used()[0];
    result.schedule_control_growth_debit = growth_.Used()[1];
    ++result.regular_schedule_loops;
    result.regular_schedule_body_copies += copies;
    result.regular_schedule_payload_copies += receipt.payload_sites;
    return finish(SeqStmts::Flatten(std::move(replacement), loop->span_));
  }

  StmtPtr EmitPhase(const ForStmtPtr& loop, const physical::PreparedSchedulePhase& phase,
                    const LiteralIndexLoop& frame, PayloadOrigins& pending) {
    const auto& span = loop->span_;
    const auto iv =
        std::make_shared<Var>(names_.Next("finite_phase_visit_"), loop->loop_var_->GetType(), span);
    std::vector<StmtPtr> visits;
    for (int64_t i = 0; i < phase.period; ++i) {
      phase_ = &phase.statement_visits[i];
      auto body = VisitStmt(loop->body_);
      phase_ = nullptr;
      const auto seq = As<SeqStmts>(body);
      if (seq && !seq->stmts_.empty() && As<YieldStmt>(seq->stmts_.back())) {
        auto without_yield = MutableCopy(seq);
        without_yield->stmts_.pop_back();
        body = without_yield;
      }
      ExprPtr coordinate = iv;
      if (i) {
        const auto offset = Index(__int128(i) * frame.step);
        coordinate = std::make_shared<Add>(iv, IndexValue(offset, span), DataType::INDEX, span);
      }
      auto cloned =
          DeepClone(body, {{loop->loop_var_.get(), coordinate}}, true, [&](const std::string& name) {
            return names_.Next(name + "_finite_phase_");
          }).cloned_body;
      FiniteBodyCalls before, after;
      before.VisitStmt(body);
      after.VisitStmt(cloned);
      INTERNAL_CHECK(before.calls.size() == after.calls.size()) << "Finite phase clone changed call sites";
      for (size_t j = 0; j < before.calls.size(); ++j) {
        pending.emplace(after.calls[j].get(), before.calls[j].get());
      }
      visits.push_back(cloned);
    }
    visits.push_back(std::make_shared<YieldStmt>(std::vector<ExprPtr>{}, span));
    return std::make_shared<ForStmt>(iv, frame.At(phase.first, span), frame.At(phase.end, span),
                                     IndexValue(Index(__int128(phase.period) * frame.step), span),
                                     std::vector<IterArgPtr>{}, SeqStmts::Flatten(std::move(visits), span),
                                     std::vector<VarPtr>{}, span);
  }

  StmtPtr EmitVariants(const FiniteVariants& variants_by_script, const ExprPtr& block, Interval domain,
                       const ForStmtPtr& loop, const Span& span) {
    FiniteVecActivationVisits active;
    for (const auto& [commands, variants] : variants_by_script) {
      for (const auto& [activation, visits] : variants) {
        active[activation].insert(visits.begin(), visits.end());
      }
    }
    std::vector<StmtPtr> commands;
    for (const auto& [steps, variants] : variants_by_script) {
      if (steps.empty()) {
        continue;
      }
      for (const auto& step : steps) {
        switch (step.kind) {
          case CommandKind::Set:
            ++result.set_sites;
            break;
          case CommandKind::Wait:
            ++result.wait_sites;
            break;
          case CommandKind::Barrier:
            ++result.barrier_sites;
            break;
          case CommandKind::Payload:
            INTERNAL_CHECK(false) << "Finite command placement has an unbound payload";
            break;
        }
      }
      auto sequence = MaterializeSyncPlacementScript(steps, FunctionType::AIV, span);
      if (const auto condition = FiniteVecActivationGuard(block, domain, control_.predicates, loop, variants,
                                                          active, span, guard_budget_)) {
        sequence = std::make_shared<IfStmt>(condition, sequence, std::nullopt, std::vector<VarPtr>{}, span);
      }
      commands.push_back(sequence);
    }
    return SeqStmts::Flatten(commands, span);
  }
};
// A barrier would complete newer independent issues. Publish the captured
// fact at its original source cut, acquire it on a separate async queue, and
// return that prefix to the original destination. The full payload frontier
// test below decides whether the relay queue brings any additional order.
class RepeatedRelay final : public SyncStatementMutator {
 public:
  RepeatedRelay(const FunctionPtr& owner, const std::set<const Stmt*>& selected, PipeType relay)
      : selected_(selected), relay_(relay), names_(owner) {}

  StmtPtr VisitStmt(const StmtPtr& statement) override {
    if (!selected_.count(statement.get())) return SyncStatementMutator::VisitStmt(statement);
    const auto call = As<Call>(As<EvalStmt>(statement)->expr_);
    const auto dest = RequireSyncPipeKwarg(call, "dst_pipe");
    if (relay_ == dest) return statement;
    const auto& span = statement->span_;
    auto& registry = OpRegistry::GetInstance();
    auto wait = [&](const ExprPtr& fact, PipeType pipe) {
      return std::make_shared<EvalStmt>(
          registry.Create("sync.wait", {fact}, {{"dst_pipe", static_cast<int>(pipe)}}, span), span);
    };
    const auto capture = registry.Create("sync.record", {}, {{"pipe", static_cast<int>(relay_)}}, span);
    const auto fact = std::make_shared<Var>(names_.Next(), capture->GetType(), span);
    return SeqStmts::Flatten(
        {wait(call->args_[0], relay_), std::make_shared<AssignStmt>(fact, capture, span), wait(fact, dest)},
        span);
  }

 private:
  const std::set<const Stmt*>& selected_;
  PipeType relay_;
  SyncTokenNames names_;
};

struct RepeatedReference {
  std::vector<std::vector<Ranks>> modes;
  std::set<const Stmt*> stale_waits;
};

PhysicalSyncRealization BindCaptures(const FunctionPtr& owner, const std::string& target,
                                     const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                     const BindFlatVecTokens& allocate,
                                     const std::optional<std::vector<int>>& eligible,
                                     bool optimize_boundaries, const SyncSchedulePolicy& policy,
                                     RepeatedReference* reference, bool use_relay) {
  CHECK(owner && owner->func_type_ == FunctionType::AIV)
      << "Finite token binding requires a qualified Vec owner";
  const Control control(owner, target, blocks);
  CHECK(!control.block || (blocks && blocks->first >= 0 && blocks->first <= blocks->second &&
                           blocks->second < std::numeric_limits<int64_t>::max() &&
                           blocks->second - blocks->first < kBlockLimit))
      << "Finite tokens need a complete bounded original launch domain";
  const auto domain = control.block ? *blocks : Interval{0, 0};
  PlacementMap placements;
  Proofs proof;
  FiniteVariants drains;
  SyncNativeReservations native;
  std::map<const Call*, PipeType> pipes;
  const size_t predicate_count = size_t{1} << control.predicates.size();
  size_t work = 0;
  auto bind = [&](Activation activation) {
    Trace trace(owner, control, target, activation, work, false);
    const auto plan = allocate(trace.flat_owner, std::move(trace.input));
    auto events = AddPlan(trace, plan, activation, placements, control.active_rows.has_value());
    if (control.scalar_scans) {
      CHECK(PhysicalFrontiers(events, trace.pipes) == trace.logical_order.starts)
          << "Scalar scan literal commands cannot realize the exact captured completion frontier";
    }
    if (optimize_boundaries && !control.active_rows) {
      for (const auto& [direction, ids] : plan.resources.reservations) {
        native[direction].insert(ids.begin(), ids.end());
      }
      pipes.merge(trace.pipes);
    }
    proof.emplace(activation, std::move(events));
  };
  if (control.active_rows) {
    const auto workers = control.active_rows->block ? domain : Interval{0, 0};
    for (auto worker = workers.first; worker <= workers.second; ++worker) {
      for (size_t count = 0; count <= static_cast<size_t>(control.active_rows->count); ++count) {
        bind({worker, (size_t{1} << count) - 1});
      }
    }
  } else if (control.repeated) {
    const auto maximum = control.repeated->Count(domain.first);
    for (size_t mode = 0; mode < predicate_count; ++mode) {
      Trace trace(owner, control, target, {maximum, mode}, work, false);
      if (!use_relay) {
        reference->stale_waits.insert(trace.stale_waits.begin(), trace.stale_waits.end());
        reference->modes.push_back(trace.logical_order.starts);
      }
    }
    CHECK(reference->modes.size() == predicate_count)
        << "Repeated Vec relay changed the invocation mode partition";
    for (size_t mode = 0; mode < predicate_count; ++mode) {
      Trace trace(owner, control, target, {maximum, mode}, work, false);
      const auto plan = allocate(trace.flat_owner, std::move(trace.input));
      std::vector<int64_t> visits;
      const auto longest = AddPlan(trace, plan, {0, mode}, placements, false, &visits);
      CHECK(PhysicalFrontiers(longest, trace.pipes) == reference->modes[mode])
          << "Repeated Vec literal commands cannot realize the exact captured completion frontier";
      CloseRepeatedPrefixes(longest, visits, maximum, mode, proof, drains);
    }
  } else {
    for (auto worker = domain.first; worker <= domain.second; ++worker) {
      for (size_t mask = 0; mask < predicate_count; ++mask) {
        bind({worker, mask});
      }
    }
  }
  auto emit = [&](Emit& emitter) -> FunctionPtr {
    auto physical = MutableCopy(owner);
    physical->body_ = emitter.VisitStmt(owner->body_);
    if (control.scalar_scans) {
      physical->body_ = HoistScanEntryCommands(target).VisitStmt(physical->body_);
    }
    emitter.result.function = FoldEquivalentSyncBranches(physical, target, &emitter.result);
    RequireFiniteVecGuardScope(emitter.result.function);
    return physical;
  };
  // Re-read the emitted guards and literal commands for every activation.
  // The expected tape came from the flat allocator's original-use, palette
  // and reuse checks in that activation, including its native reservations.
  auto verify = [&](const Emit& emitter, size_t& replay_work) {
    for (const auto& [activation, expected] : proof) {
      const Trace observed(emitter.result.function, control, target, activation, replay_work, true, false,
                           &emitter.origins);
      if (observed.events != expected) return false;
      if (control.repeated) {
        const Trace sparse(emitter.result.function, control, target, activation, replay_work, true, true);
        if (sparse.events != expected) return false;
      }
    }
    return true;
  };
  // Shared loop preparation consumes the allocator inventory before the
  // incumbent's statement emitter is allowed to lower a per-cut selector.
  const bool experimental = policy.mode == physical::kExperimentalLoopPhaseMode;
  std::optional<Emit> trial;
  FunctionPtr raw_trial;
  std::string refusal;
  if (experimental) {
    try {
      trial.emplace(owner, control, domain, placements, drains, target, policy);
      trial->Prepare();
      raw_trial = emit(*trial);
      auto replay_work = work;
      if (!verify(*trial, replay_work)) {
        refusal = "allocated finite payload or command tape disagrees after phase replay";
      } else if (trial->origins.empty()) {
        return std::move(trial->result);
      }
    } catch (const pypto::ValueError& error) {
      refusal = error.what();
    }
  }
  Emit emitter(owner, control, domain, placements, drains, target, policy);
  const auto raw_incumbent = emit(emitter);
  const bool matches = verify(emitter, work);
  if (control.repeated) {
    CHECK(matches) << "Repeated Vec command placement disagrees with the allocated active prefix";
  } else if (control.active_rows) {
    CHECK(matches) << "Finite active-row script is not uniform over the qualified worker class";
  } else {
    INTERNAL_CHECK(matches) << "Finite token command placement changed an allocated cut";
  }
  if (trial && refusal.empty()) {
    if (physical::VerifyFixedScheduleEncoding(raw_incumbent, raw_trial, target, {}, {}, native, blocks,
                                              /*allow_loop_phases=*/true)) {
      return std::move(trial->result);
    }
    refusal = "expanded visits did not prove the same finite payload operands and literal command cuts";
  }
  if (trial) {
    std::set<std::string> refused;
    for (auto& receipt : trial->result.schedule_choices) {
      if (receipt.selected && receipt.reason == "shared finite visit and exit scripts") {
        receipt.reason = "retained incumbent after shared script replay refused: " + refusal;
      }
      if (!receipt.selected || receipt.mode != physical::kExperimentalLoopPhaseMode) continue;
      refused.insert(receipt.loop);
      receipt.selected = false;
      receipt.status = "equivalence_unproved";
      receipt.reason = refusal;
      receipt.leaf_after = receipt.leaf_before;
    }
    for (const auto& label : refused) {
      auto& rolled = trial->result.schedule_choices.emplace_back(
          SyncScheduleCandidateReceipt{label, "guarded", "fallback", "retained verified finite encoding"});
      rolled.selected = true;
    }
    emitter.result.schedule_choices = std::move(trial->result.schedule_choices);
    if (emitter.result.schedule_choices.empty() && !refusal.empty()) {
      emitter.result.schedule_choices.push_back({"<function>", policy.mode, "equivalence_unproved", refusal});
      auto& rolled = emitter.result.schedule_choices.emplace_back(SyncScheduleCandidateReceipt{
          "<function>", "guarded", "fallback", "retained verified finite encoding"});
      rolled.selected = true;
    }
  }
  if (optimize_boundaries && !control.repeated && !control.active_rows) {
    try {
      TryLoopEventBoundary(emitter.result, control, target, eligible, native, pipes, proof);
    } catch (const pypto::ValueError&) {
      // Nomination, replay, and spare-bank qualification have finite proof
      // budgets. Refusal of this optional trial keeps the verified incumbent.
    }
  }
  return std::move(emitter.result);
}

}  // namespace

PhysicalSyncRealization BindFiniteVecCaptures(const FunctionPtr& owner, const std::string& target,
                                              const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                              const BindFlatVecTokens& allocate,
                                              const std::optional<std::vector<int>>& eligible,
                                              bool optimize_boundaries, const SyncSchedulePolicy& policy) {
  RepeatedReference reference;
  try {
    return BindCaptures(owner, target, blocks, allocate, eligible, optimize_boundaries, policy, &reference,
                        false);
  } catch (const pypto::ValueError&) {
    if (reference.stale_waits.empty()) throw;
    const auto baseline = std::current_exception();
    // A2/A3 Vec DMA queues both support local directional flags. The normal
    // finite allocator still qualifies both directions, reserves IDs, and
    // checks consuming-event reuse before any tape can be selected.
    for (const auto pipe : {PipeType::MTE2, PipeType::MTE3}) {
      const auto candidate = RepeatedRelay(owner, reference.stale_waits, pipe).VisitFunction(owner);
      try {
        return BindCaptures(candidate, target, blocks, allocate, eligible, optimize_boundaries, policy,
                            &reference, true);
      } catch (const pypto::ValueError&) {
        continue;
      }
    }
    std::rethrow_exception(baseline);
  }
}

}  // namespace pypto::ir::sync
