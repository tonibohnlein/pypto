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

#ifndef SRC_IR_TRANSFORMS_UTILS_FOLD_UNIFORM_SYNC_BRANCHES_H_
#define SRC_IR_TRANSFORMS_UTILS_FOLD_UNIFORM_SYNC_BRANCHES_H_

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/regional_sync_handoff.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"

namespace pypto::ir::sync {

using ClosedPrefixUniformArms = std::map<const IfStmt*, std::vector<ClosedPrefixCommandSite>>;

// Encoding only. A branch can go away when its evaluation is total and both
// arms execute exactly the same sequence of literal local instructions, even
// when this equality only becomes visible after folding a nested decision.
// No payload, SSA definition, control transfer, ID change, or crossing of an
// original payload cut is admitted. Each arm and predicate query has a small
// fixed inspection bound independent of the invocation's trip or worker range.
class FoldUniformSyncBranches : public SyncStatementMutator {
 public:
  FoldUniformSyncBranches(const FunctionPtr& function, const std::string& target,
                          const ClosedPrefixCommandOverlay* overlay = nullptr,
                          const ClosedPrefixUniformArms* requested = nullptr)
      : target_(target), overlay_(overlay), requested_(requested) {
    for (const auto& parameter : function->params_) {
      if (IsIntegerScalar(parameter)) {
        ready_.insert(parameter.get());
      }
    }
  }

  size_t InspectedStatements() const { return inspected_statements_; }
  size_t InspectedExpressions() const { return inspected_expressions_; }
  size_t FoldedBranches() const { return folded_branches_; }
  ClosedPrefixUniformArms TakeArmSelections() { return std::move(arm_selections_); }

  StmtPtr VisitStmt(const StmtPtr& statement) override {
    if (depth_ == kTraversalDepth) {
      return statement;
    }
    ++depth_;
    ++inspected_statements_;
    auto rewritten = SyncStatementMutator::VisitStmt(statement);
    --depth_;
    return rewritten;
  }

 protected:
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    const bool inserted = ready_.insert(loop->loop_var_.get()).second;
    auto rewritten = SyncStatementMutator::VisitStmt_(loop);
    if (inserted) {
      ready_.erase(loop->loop_var_.get());
    }
    return rewritten;
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& statement) override {
    if (!IsIntegerScalar(statement->var_)) {
      return statement;
    }
    // A comparison on a payload result may still impose readiness before
    // issuing an identical command sequence. Only track proven ready data.
    size_t remaining = kPredicateWork;
    bool ready = TotalPredicate(statement->value_, remaining, /*defined_value=*/true);
    if (const auto call = As<Call>(statement->value_);
        call && call->args_.empty() && call->kwargs_.empty() && call->attrs_.empty()) {
      const auto query = backend::QualifyBufferSyncNonPayload(call, target_);
      ready |= query && query->Kind() == backend::BufferSyncOperationKind::ReadyScalar;
    }
    if (ready) {
      ready_.insert(statement->var_.get());
    }
    return statement;
  }

  StmtPtr VisitStmt_(const SeqStmtsPtr& sequence) override {
    // Keep the original nesting. Repeated flattening would copy the same
    // leaves at each ancestor and is unnecessary for physical command order.
    std::vector<StmtPtr> statements;
    for (size_t i = 0; i < sequence->stmts_.size(); ++i) {
      const auto& before = sequence->stmts_[i];
      auto after = VisitStmt(before);
      if (statements.empty() && after != before) {
        statements.reserve(sequence->stmts_.size());
        statements.insert(statements.end(), sequence->stmts_.begin(),
                          sequence->stmts_.begin() + static_cast<std::ptrdiff_t>(i));
      }
      if (!statements.empty() || after != before) {
        statements.push_back(std::move(after));
      }
    }
    if (statements.empty()) {
      return sequence;
    }
    auto rewritten = MutableCopy(sequence);
    rewritten->stmts_ = std::move(statements);
    return rewritten;
  }

  StmtPtr VisitStmt_(const IfStmtPtr& original) override {
    const auto branch = As<IfStmt>(SyncStatementMutator::VisitStmt_(original));
    if (!branch->else_body_ || !branch->return_vars_.empty() || !branch->leading_comments_.empty()) {
      return branch;
    }
    if (overlay_) {
      SelectOverlayArm(branch);
      return branch;
    }
    std::vector<StmtPtr> then_commands, else_commands;
    size_t remaining = kArmWork;
    bool then_yield = false, else_yield = false;
    if (!ReadCommands(branch->then_body_, then_commands, remaining, then_yield) || then_commands.empty() ||
        !ReadCommands(*branch->else_body_, else_commands, remaining, else_yield) ||
        !std::equal(then_commands.begin(), then_commands.end(), else_commands.begin(), else_commands.end(),
                    SameCommand)) {
      return branch;
    }
    remaining = kPredicateWork;
    if (!TotalPredicate(branch->condition_, remaining)) {
      return branch;
    }
    ++folded_branches_;
    if (then_commands.size() == 1) {
      return then_commands.front();
    }
    return std::make_shared<SeqStmts>(std::move(then_commands), branch->span_);
  }

 private:
  static constexpr size_t kTraversalDepth = 128;
  static constexpr size_t kArmWork = 16;
  static constexpr size_t kPredicateWork = 16;
  const std::string& target_;
  const ClosedPrefixCommandOverlay* overlay_;
  const ClosedPrefixUniformArms* requested_;
  ClosedPrefixUniformArms arm_selections_;
  // SSA definitions retain their identity and dominance after command folding.
  std::set<const Var*> ready_;
  size_t depth_ = 0;
  size_t inspected_statements_ = 0;
  size_t inspected_expressions_ = 0;
  size_t folded_branches_ = 0;

  void SelectOverlayArm(const IfStmtPtr& branch) {
    if (requested_ && !requested_->count(branch.get())) {
      return;
    }
    std::vector<ClosedPrefixCommandSite> then_sites, else_sites;
    size_t remaining = kArmWork;
    bool then_yield = false, else_yield = false;
    if (!ReadOverlayCommands(branch->then_body_, then_sites, remaining, then_yield) || then_sites.empty() ||
        !ReadOverlayCommands(*branch->else_body_, else_sites, remaining, else_yield) ||
        !std::equal(then_sites.begin(), then_sites.end(), else_sites.begin(), else_sites.end(),
                    [&](const ClosedPrefixCommandSite& a, const ClosedPrefixCommandSite& b) {
                      const auto& left = overlay_->at(a.cut).at(a.slot);
                      const auto& right = overlay_->at(b.cut).at(b.slot);
                      return left.kind == right.kind && left.direction == right.direction &&
                             left.id == right.id;
                    })) {
      return;
    }
    remaining = kPredicateWork;
    if (TotalPredicate(branch->condition_, remaining)) {
      if (requested_) {
        const auto& selected = requested_->at(branch.get());
        if (selected != then_sites && selected != else_sites) {
          return;
        }
        arm_selections_.emplace(branch.get(), selected);
        ++folded_branches_;
        return;
      }
      arm_selections_.emplace(branch.get(), std::move(then_sites));
      ++folded_branches_;
    }
  }

  bool ReadOverlayCommands(const StmtPtr& statement, std::vector<ClosedPrefixCommandSite>& sites,
                           size_t& remaining, bool& terminated) {
    if (!statement || !remaining || terminated || !statement->leading_comments_.empty()) {
      return false;
    }
    --remaining;
    ++inspected_statements_;
    if (const auto seq = As<SeqStmts>(statement)) {
      return std::all_of(seq->stmts_.begin(), seq->stmts_.end(), [&](const StmtPtr& child) {
        return ReadOverlayCommands(child, sites, remaining, terminated);
      });
    }
    if (const auto yield = As<YieldStmt>(statement)) {
      terminated = true;
      return yield->value_.empty();
    }
    if (const auto branch = As<IfStmt>(statement)) {
      const auto chosen = arm_selections_.find(branch.get());
      if (chosen == arm_selections_.end() || chosen->second.size() > remaining) {
        return false;
      }
      remaining -= chosen->second.size();
      sites.insert(sites.end(), chosen->second.begin(), chosen->second.end());
      return true;
    }
    const auto commands = overlay_->find(statement.get());
    if (commands == overlay_->end() ||
        (commands->second.size() > 1 && commands->second.size() - 1 > remaining)) {
      return false;
    }
    for (size_t slot = 0; slot < commands->second.size(); ++slot) {
      sites.push_back({statement.get(), slot});
    }
    if (commands->second.size() > 1) {
      remaining -= commands->second.size() - 1;
    }
    return true;
  }

  bool ReadCommands(const StmtPtr& statement, std::vector<StmtPtr>& commands, size_t& remaining,
                    bool& terminated) {
    if (!statement || !remaining || terminated || !statement->leading_comments_.empty()) {
      return false;
    }
    --remaining;
    ++inspected_statements_;
    if (const auto seq = As<SeqStmts>(statement)) {
      return std::all_of(seq->stmts_.begin(), seq->stmts_.end(), [&](const StmtPtr& child) {
        return ReadCommands(child, commands, remaining, terminated);
      });
    }
    if (const auto yield = As<YieldStmt>(statement)) {
      // Empty arm terminator. Never retain a yield outside the arm.
      terminated = true;
      return yield->value_.empty();
    }
    const auto eval = As<EvalStmt>(statement);
    const auto call = eval ? As<Call>(eval->expr_) : nullptr;
    // The registered pipeline flags and pipe barriers are statements with
    // UnknownType, which is the native sync registry's no-result convention.
    if (!call || !call->args_.empty() || !call->attrs_.empty() || !As<UnknownType>(call->GetType())) {
      return false;
    }
    const bool flag = IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag");
    if (!flag && !core_affinity::IsPipeBarrier(call)) {
      return false;
    }
    const auto core = call->GetKwarg<std::string>("core_type", "");
    if (core != "aic" && core != "aiv") {
      return false;
    }
    // All physical fields must be the canonical fields compared below.
    if (flag) {
      if (call->kwargs_.size() != 4 || call->GetKwarg<int>("event_id", -1) < 0 ||
          call->GetKwarg<int>("src_pipe", -1) < 0 || call->GetKwarg<int>("dst_pipe", -1) < 0) {
        return false;
      }
    } else if (call->kwargs_.size() != 1) {
      return false;
    }
    commands.push_back(statement);
    return true;
  }

  static bool SameCommand(const StmtPtr& left, const StmtPtr& right) {
    const auto a = As<Call>(As<EvalStmt>(left)->expr_);
    const auto b = As<Call>(As<EvalStmt>(right)->expr_);
    return a->op_->name_ == b->op_->name_ &&
           a->GetKwarg<int>("event_id", -1) == b->GetKwarg<int>("event_id", -1) &&
           a->GetKwarg<int>("src_pipe", -1) == b->GetKwarg<int>("src_pipe", -1) &&
           a->GetKwarg<int>("dst_pipe", -1) == b->GetKwarg<int>("dst_pipe", -1) &&
           a->GetKwarg<std::string>("core_type", "") == b->GetKwarg<std::string>("core_type", "");
  }

  static bool IsIntegerScalar(const ExprPtr& value) {
    const auto type = As<ScalarType>(value->GetType());
    return type &&
           (type->dtype_ == DataType::BOOL || type->dtype_ == DataType::INDEX || type->dtype_.IsInt());
  }

  bool TotalPredicate(const ExprPtr& value, size_t& remaining, bool defined_value = false) {
    if (!value || !remaining) {
      return false;
    }
    --remaining;
    ++inspected_expressions_;
    if (!IsIntegerScalar(value)) {
      return false;
    }
    if (const auto variable = AsVarLike(value)) {
      return ready_.count(variable.get()) != 0;
    }
    if (As<ConstInt>(value) || As<ConstBool>(value)) {
      return true;
    }
    if (const auto negation = As<Not>(value)) {
      return TotalPredicate(negation->operand_, remaining, defined_value);
    }
    if (const auto cast = As<Cast>(value)) {
      return TotalPredicate(cast->operand_, remaining, defined_value);
    }
    const auto binary = As<BinaryExpr>(value);
    if (!binary) return false;
    const auto divisor = As<ConstInt>(binary->right_);
    const bool fixed_division =
        (As<FloorDiv>(value) || As<FloorMod>(value)) && divisor && divisor->value_ > 0;
    // Arithmetic in an earlier SSA definition has already executed. Retain
    // inline arithmetic guards and definitions with an unproved divisor.
    const bool ready_arithmetic =
        defined_value && (As<Add>(value) || As<Sub>(value) || As<Mul>(value) || fixed_division);
    if (!As<Eq>(value) && !As<Ne>(value) && !As<Lt>(value) && !As<Le>(value) && !As<Gt>(value) &&
        !As<Ge>(value) && !As<And>(value) && !As<Or>(value) && !ready_arithmetic) {
      return false;
    }
    return TotalPredicate(binary->left_, remaining, defined_value) &&
           TotalPredicate(binary->right_, remaining, defined_value);
  }
};

inline FunctionPtr FoldEquivalentSyncBranches(const FunctionPtr& function, const std::string& target,
                                              PhysicalSyncRealization* work = nullptr) {
  FoldUniformSyncBranches fold(function, target);
  auto body = fold.VisitStmt(function->body_);
  if (work) {
    work->control_statement_visits += fold.InspectedStatements();
    work->control_expression_visits += fold.InspectedExpressions();
    work->simplified_guard_sites += fold.FoldedBranches();
  }
  if (body == function->body_) {
    return function;
  }
  auto rewritten = MutableCopy(function);
  rewritten->body_ = std::move(body);
  return rewritten;
}

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_FOLD_UNIFORM_SYNC_BRANCHES_H_
