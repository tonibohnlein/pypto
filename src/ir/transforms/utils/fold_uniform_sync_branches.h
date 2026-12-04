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
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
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
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"

namespace pypto::ir::sync {

using ClosedPrefixUniformArms = std::map<const IfStmt*, std::vector<ClosedPrefixCommandSite>>;
using SyncGuardRangeProof = std::function<bool(const Stmt*, const ExprPtr&)>;

// Encoding only. A branch can go away when its evaluation is total and both
// arms execute exactly the same sequence of literal local instructions, even
// when this equality only becomes visible after folding a nested decision.
// No payload, SSA definition, control transfer, ID change, or crossing of an
// original payload cut is admitted. Each arm and predicate query has a small
// fixed inspection bound independent of the invocation's trip or worker range.
// At final emission the same rules can encode adjacent decisions and simplify
// arithmetic at its original guard, after schedule and event binding.
class FoldUniformSyncBranches : public SyncStatementMutator {
 public:
  FoldUniformSyncBranches(const FunctionPtr& function, const std::string& target,
                          const ClosedPrefixCommandOverlay* overlay = nullptr,
                          const ClosedPrefixUniformArms* requested = nullptr,
                          bool final_encoding = false, bool coalesce_disjoint_flags = false,
                          std::vector<SyncEventMerge>* event_preferences = nullptr,
                          SyncGuardRangeProof prove_range = {}, bool signed_floor_only = false)
      : target_(target), overlay_(overlay), requested_(requested), final_encoding_(final_encoding),
        coalesce_disjoint_flags_(coalesce_disjoint_flags), event_preferences_(event_preferences),
        prove_range_(std::move(prove_range)), signed_floor_only_(signed_floor_only) {
    for (const auto& parameter : function->params_) {
      if (IsSyncPredicateScalar(parameter)) {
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
    if (!IsSyncPredicateScalar(statement->var_)) {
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
      auto combined = final_encoding_ && !signed_floor_only_ && i
                          ? CombineAdjacent(statements.empty() ? sequence->stmts_[i - 1] : statements.back(),
                                            after, sequence->stmts_[i - 1].get())
                          : nullptr;
      if (statements.empty() && (combined || after != before)) {
        statements.reserve(sequence->stmts_.size());
        statements.insert(statements.end(), sequence->stmts_.begin(),
                          sequence->stmts_.begin() + static_cast<std::ptrdiff_t>(i));
      }
      if (combined) {
        statements.back() = std::move(combined);
      } else if (!statements.empty() || after != before) {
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
    auto branch = As<IfStmt>(SyncStatementMutator::VisitStmt_(original));
    if (final_encoding_ && branch->leading_comments_.empty() && branch->return_vars_.empty()) {
      size_t remaining = kPredicateWork;
      auto condition = EncodeCondition(branch->condition_, remaining);
      if (condition != branch->condition_) {
        size_t arm_work = kArmWork;
        std::vector<StmtPtr> commands;
        if (ReadArm(branch->then_body_, commands, arm_work) &&
            (!branch->else_body_ || ReadArm(*branch->else_body_, commands, arm_work)) && !commands.empty()) {
          auto rewritten = MutableCopy(branch);
          rewritten->condition_ = std::move(condition);
          branch = std::move(rewritten);
          ++folded_branches_;
        }
      }
    }
    if (signed_floor_only_ || !branch->else_body_ || !branch->return_vars_.empty() ||
        !branch->leading_comments_.empty()) {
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
  const bool final_encoding_, coalesce_disjoint_flags_;
  std::vector<SyncEventMerge>* event_preferences_;
  SyncGuardRangeProof prove_range_;
  const bool signed_floor_only_;
  ClosedPrefixUniformArms arm_selections_;
  // SSA definitions retain their identity and dominance after command folding.
  std::set<const Var*> ready_;
  size_t depth_ = 0;
  size_t inspected_statements_ = 0;
  size_t inspected_expressions_ = 0;
  size_t folded_branches_ = 0;

  static bool IsSignedScalar(DataType dtype) { return dtype == DataType::INDEX || dtype.IsSignedInt(); }

  static bool FitsSigned(__int128 value, DataType dtype) {
    if (!IsSignedScalar(dtype)) return false;
    const auto limit = static_cast<__int128>(1) << (dtype.GetBit() - 1);
    return -limit <= value && value < limit;
  }

  static ConstIntPtr LiteralThreshold(const ExprPtr& expr, DataType dtype) {
    if (const auto constant = As<ConstInt>(expr)) {
      return constant->dtype() == dtype && FitsSigned(constant->value_, dtype) ? constant : nullptr;
    }
    const auto addition = As<Add>(expr);
    const auto left = addition ? As<ConstInt>(addition->left_) : nullptr;
    const auto right = addition ? As<ConstInt>(addition->right_) : nullptr;
    if (!left || !right || GetScalarDtype(addition) != dtype || left->dtype() != dtype ||
        right->dtype() != dtype || !FitsSigned(left->value_, dtype) || !FitsSigned(right->value_, dtype)) {
      return nullptr;
    }
    const auto sum = static_cast<__int128>(left->value_) + right->value_;
    if (!FitsSigned(sum, dtype)) return nullptr;
    return std::make_shared<ConstInt>(static_cast<int64_t>(sum), dtype, expr->span_);
  }

  // floor(x / d) >= k iff x >= d*k for a positive d. Normalize each
  // ordered comparison to a cut before scaling the threshold. The dividend
  // stays at the original cut and replacement adds no runtime arithmetic.
  ExprPtr EncodeCondition(const ExprPtr& condition, size_t& remaining) {
    if (!remaining) return condition;
    --remaining;
    ++inspected_expressions_;
    if (const auto negation = As<Not>(condition)) {
      auto operand = EncodeCondition(negation->operand_, remaining);
      if (operand == negation->operand_) return condition;
      return std::make_shared<Not>(std::move(operand), DataType::BOOL, condition->span_);
    }
    const auto binary = As<BinaryExpr>(condition);
    if (!binary) return condition;
    if (As<And>(binary) || As<Or>(binary)) {
      auto left = EncodeCondition(binary->left_, remaining);
      auto right = EncodeCondition(binary->right_, remaining);
      if (left == binary->left_ && right == binary->right_) return condition;
      if (As<And>(binary)) return std::make_shared<And>(left, right, DataType::BOOL, condition->span_);
      return std::make_shared<Or>(left, right, DataType::BOOL, condition->span_);
    }
    if (!signed_floor_only_ && !As<Ge>(condition) && !As<Lt>(condition)) return condition;
    const auto cut = ReadSignedCut(condition, signed_floor_only_);
    if (cut && !signed_floor_only_ && cut->split <= 0) return condition;
    const auto division = cut ? As<FloorDiv>(cut->value) : nullptr;
    if (!division) return condition;
    const auto dtype = GetScalarDtype(division);
    const auto dividend_type = As<ScalarType>(division->left_->GetType());
    const auto divisor = As<ConstInt>(division->right_);
    if (!divisor || divisor->value_ <= 0 || divisor->dtype() != dtype ||
        !FitsSigned(divisor->value_, dtype) || !dividend_type || dividend_type->dtype_ != dtype) {
      return condition;
    }
    const auto scaled = static_cast<__int128>(divisor->value_) * cut->split;
    size_t available = kPredicateWork;
    // Reuse the original dividend expression in place. The fixed-schedule
    // certificate independently checks any earlier evaluation introduced
    // by subsequent arm folding.
    if (!FitsSigned(scaled, dtype) || !TotalPredicate(division->left_, available, /*defined_value=*/true)) {
      return condition;
    }
    auto bound = std::make_shared<ConstInt>(static_cast<int64_t>(scaled), dtype, condition->span_);
    if (cut->upper) return std::make_shared<Ge>(division->left_, bound, DataType::BOOL, condition->span_);
    return std::make_shared<Lt>(division->left_, bound, DataType::BOOL, condition->span_);
  }

  bool ReadyCutPredicate(const ExprPtr& condition) {
    size_t remaining = kPredicateWork;
    if (TotalPredicate(condition, remaining)) return true;
    // Some finite cut tests encode the literal threshold as an addition.
    const auto comparison = As<BinaryExpr>(condition);
    if (!comparison || (!As<Lt>(condition) && !As<Le>(condition) && !As<Gt>(condition) &&
                        !As<Ge>(condition))) {
      return false;
    }
    const auto type = As<ScalarType>(comparison->left_->GetType());
    remaining = kPredicateWork;
    return type && LiteralThreshold(comparison->right_, type->dtype_) &&
           TotalPredicate(comparison->left_, remaining);
  }

  struct SignedCut {
    ExprPtr value;
    __int128 split;
    bool upper;
  };

  static std::optional<SignedCut> ReadSignedCut(const ExprPtr& condition, bool allow_reversed = false) {
    const bool lt = static_cast<bool>(As<Lt>(condition));
    const bool le = static_cast<bool>(As<Le>(condition));
    const bool gt = static_cast<bool>(As<Gt>(condition));
    const bool ge = static_cast<bool>(As<Ge>(condition));
    if (!lt && !le && !gt && !ge) return std::nullopt;
    const auto compare = As<BinaryExpr>(condition);
    const auto left_type = As<ScalarType>(compare->left_->GetType());
    const auto right_type = As<ScalarType>(compare->right_->GetType());
    if (!left_type || !right_type || left_type->dtype_ != right_type->dtype_) return std::nullopt;
    const auto dtype = left_type->dtype_;
    if (const auto threshold = LiteralThreshold(compare->right_, dtype)) {
      return SignedCut{compare->left_, static_cast<__int128>(threshold->value_) + (le || gt), gt || ge};
    }
    const auto reversed = allow_reversed ? LiteralThreshold(compare->left_, dtype) : nullptr;
    if (reversed) return SignedCut{compare->right_, static_cast<__int128>(reversed->value_) + (lt || ge), lt || le};
    return std::nullopt;
  }

  bool SameScalar(const ExprPtr& left, const ExprPtr& right, size_t& remaining) {
    if (!remaining) return false;
    --remaining;
    ++inspected_expressions_;
    if (left == right) return true;
    if (left->GetKind() != right->GetKind() || GetScalarDtype(left) != GetScalarDtype(right)) return false;
    // A reference to an induction or carried value compares at the SSA
    // binder. Its definition (including the IterArg initializer) is opaque.
    if (const auto literal = As<ConstInt>(left)) return literal->value_ == As<ConstInt>(right)->value_;
    if (const auto boolean = As<ConstBool>(left)) return boolean->value_ == As<ConstBool>(right)->value_;
    if (const auto unary = As<UnaryExpr>(left)) {
      return SameScalar(unary->operand_, As<UnaryExpr>(right)->operand_, remaining);
    }
    if (const auto binary = As<BinaryExpr>(left)) {
      const auto other = As<BinaryExpr>(right);
      return SameScalar(binary->left_, other->left_, remaining) &&
             SameScalar(binary->right_, other->right_, remaining);
    }
    return false;
  }

  bool SamePredicate(const ExprPtr& left, const ExprPtr& right) {
    size_t remaining = kPredicateWork;
    return SameScalar(left, right, remaining);
  }

  bool Complementary(const ExprPtr& left, const ExprPtr& right) {
    const auto not_left = As<Not>(left);
    const auto not_right = As<Not>(right);
    if ((not_left && SamePredicate(not_left->operand_, right)) ||
        (not_right && SamePredicate(left, not_right->operand_))) {
      return true;
    }
    const auto a = ReadSignedCut(left);
    const auto b = ReadSignedCut(right);
    return a && b && a->upper != b->upper && a->split == b->split && SamePredicate(a->value, b->value);
  }

  bool InspectArmPredicate(const ExprPtr& value, size_t& remaining) {
    if (!remaining) return false;
    --remaining;
    ++inspected_expressions_;
    if (!IsSyncPredicateScalar(value)) return false;
    if (AsVarLike(value) || As<ConstInt>(value) || As<ConstBool>(value)) return true;
    if (const auto unary = As<UnaryExpr>(value)) return InspectArmPredicate(unary->operand_, remaining);
    const auto binary = As<BinaryExpr>(value);
    return binary && InspectArmPredicate(binary->left_, remaining) &&
           InspectArmPredicate(binary->right_, remaining);
  }

  bool ReadArm(const StmtPtr& body, std::vector<StmtPtr>& commands, size_t& remaining) {
    // Strip a result-free arm's empty terminator. Nested arms keep their
    // original body and terminator when selected as a single tree.
    bool terminated = false;
    return ReadCommands(body, commands, remaining, terminated, /*allow_nested_guards=*/true);
  }

  bool SameArm(const StmtPtr& left, const StmtPtr& right) {
    ++inspected_statements_;
    if (left == right) return true;
    if (left->GetKind() != right->GetKind()) return false;
    // Called only on trees already admitted by ReadArm's joint work bound.
    if (const auto seq = As<SeqStmts>(left)) {
      const auto other = As<SeqStmts>(right);
      return std::equal(seq->stmts_.begin(), seq->stmts_.end(), other->stmts_.begin(), other->stmts_.end(),
                        [this](const StmtPtr& a, const StmtPtr& b) { return SameArm(a, b); });
    }
    if (const auto a = As<IfStmt>(left)) {
      const auto b = As<IfStmt>(right);
      return a->else_body_.has_value() == b->else_body_.has_value() &&
             SamePredicate(a->condition_, b->condition_) && SameArm(a->then_body_, b->then_body_) &&
             (!a->else_body_ || SameArm(*a->else_body_, *b->else_body_));
    }
    return As<YieldStmt>(left) || SameCommand(left, right);
  }

  struct GuardedFlag {
    std::vector<ExprPtr> guards;
    StmtPtr effect;
    bool inline_arithmetic = false;
  };

  bool FlagGuardReady(const ExprPtr& guard, const Stmt* cut, bool& inline_arithmetic) {
    if (ReadyCutPredicate(guard)) return true;
    const auto compare = As<BinaryExpr>(guard);
    const auto difference = compare ? As<Sub>(compare->left_) : nullptr;
    if (!prove_range_ || !compare || (!ReadSignedCut(guard) && !As<Eq>(guard) && !As<Ne>(guard)) ||
        !difference || !LiteralThreshold(compare->right_, GetScalarDtype(difference))) {
      return false;
    }
    size_t remaining = kPredicateWork;
    if (!TotalPredicate(difference->left_, remaining) || !TotalPredicate(difference->right_, remaining) ||
        !prove_range_(cut, difference)) {
      return false;
    }
    inline_arithmetic = true;
    return true;
  }

  std::optional<GuardedFlag> ReadGuardedFlag(StmtPtr stmt, const Stmt* cut, size_t& remaining) {
    GuardedFlag result;
    while (remaining && stmt && stmt->leading_comments_.empty()) {
      --remaining;
      ++inspected_statements_;
      if (const auto branch = As<IfStmt>(stmt)) {
        if (branch->else_body_ || !branch->return_vars_.empty() ||
            !FlagGuardReady(branch->condition_, cut, result.inline_arithmetic)) {
          return std::nullopt;
        }
        result.guards.push_back(branch->condition_);
        stmt = branch->then_body_;
      } else if (const auto seq = As<SeqStmts>(stmt)) {
        if (seq->stmts_.size() != 1) {
          if (seq->stmts_.size() != 2) return std::nullopt;
          const auto end = As<YieldStmt>(seq->stmts_.back());
          if (!end || !end->value_.empty() || !end->leading_comments_.empty()) return std::nullopt;
        }
        stmt = seq->stmts_.front();
      } else {
        std::vector<StmtPtr> commands;
        bool yield = false;
        const auto eval = As<EvalStmt>(stmt);
        const auto call = eval ? As<Call>(eval->expr_) : nullptr;
        if (result.guards.empty() || (!IsOp(call, "system.set_flag") && !IsOp(call, "system.wait_flag")) ||
            !ReadCommands(stmt, commands, remaining, yield)) {
          return std::nullopt;
        }
        result.effect = stmt;
        return result;
      }
    }
    return std::nullopt;
  }

  // A failed disjointness query leaves the two literal commands intact.
  // A known split or singleton is sufficient without assuming reachability
  // or a particular value for the other ready conjuncts.
  bool Disjoint(const ExprPtr& left, const ExprPtr& right) {
    if (Complementary(left, right)) return true;
    const auto a = ReadSignedCut(left), b = ReadSignedCut(right);
    if (a && b && a->upper != b->upper && SamePredicate(a->value, b->value)) {
      return a->upper ? a->split >= b->split : b->split >= a->split;
    }
    const auto excludes = [&](const ExprPtr& equality, const std::optional<SignedCut>& interval) {
      const auto eq = As<Eq>(equality);
      if (!eq || !interval) return false;
      const auto literal = LiteralThreshold(eq->right_, GetScalarDtype(interval->value));
      return literal && SamePredicate(eq->left_, interval->value) &&
             (interval->upper ? literal->value_ < interval->split : literal->value_ >= interval->split);
    };
    return excludes(left, b) || excludes(right, a);
  }

  StmtPtr CombineDisjointFlags(const StmtPtr& first, const StmtPtr& second, const Stmt* cut) {
    size_t remaining = kArmWork;
    const auto a = ReadGuardedFlag(first, cut, remaining);
    const auto b = ReadGuardedFlag(second, cut, remaining);
    if (!a || !b) return nullptr;
    const auto left = As<Call>(As<EvalStmt>(a->effect)->expr_);
    const auto right = As<Call>(As<EvalStmt>(b->effect)->expr_);
    const int src = left->GetKwarg<int>("src_pipe"), dst = left->GetKwarg<int>("dst_pipe");
    const int scalar = static_cast<int>(PipeType::S);
    if (left->op_ != right->op_ || src != right->GetKwarg<int>("src_pipe") ||
        dst != right->GetKwarg<int>("dst_pipe") ||
        ((a->inline_arithmetic || b->inline_arithmetic) && (src == scalar || dst == scalar)) ||
        left->GetKwarg<std::string>("core_type") != right->GetKwarg<std::string>("core_type") ||
        !std::any_of(a->guards.begin(), a->guards.end(), [&](const auto& x) {
          return std::any_of(b->guards.begin(), b->guards.end(), [&](const auto& y) { return Disjoint(x, y); });
        })) {
      return nullptr;
    }
    const int left_id = left->GetKwarg<int>("event_id"), right_id = right->GetKwarg<int>("event_id");
    const auto [lo, hi] = std::minmax(left_id, right_id);
    if (lo != hi) {
      if (event_preferences_) event_preferences_->emplace_back(static_cast<PipeType>(src),
                                                                 static_cast<PipeType>(dst), lo, hi);
      return nullptr;
    }
    const auto& span = first->span_;
    const auto conjunction = [&](const auto& guards) {
      auto condition = guards.front();
      for (size_t i = 1; i < guards.size(); ++i) {
        condition = std::make_shared<And>(condition, guards[i], DataType::BOOL, span);
      }
      return condition;
    };
    auto either = std::make_shared<Or>(conjunction(a->guards), conjunction(b->guards), DataType::BOOL, span);
    ++folded_branches_;
    return std::make_shared<IfStmt>(either, a->effect, std::nullopt, std::vector<VarPtr>{}, span);
  }

  StmtPtr CombineAdjacent(const StmtPtr& first, const StmtPtr& second, const Stmt* cut) {
    const auto a = As<IfStmt>(first);
    const auto b = As<IfStmt>(second);
    if (!a || !b || a->else_body_ || b->else_body_ || !a->return_vars_.empty() || !b->return_vars_.empty() ||
        !a->leading_comments_.empty() || !b->leading_comments_.empty()) {
      return nullptr;
    }
    const auto disjoint = [&]() -> StmtPtr {
      return coalesce_disjoint_flags_ ? CombineDisjointFlags(first, second, cut) : nullptr;
    };
    if (!ReadyCutPredicate(a->condition_) || !ReadyCutPredicate(b->condition_)) return disjoint();
    const bool same = SamePredicate(a->condition_, b->condition_);
    if (!same && !Complementary(a->condition_, b->condition_)) {
      return disjoint();
    }
    size_t remaining = kArmWork;
    std::vector<StmtPtr> left, right;
    if (!ReadArm(a->then_body_, left, remaining) || left.empty() ||
        !ReadArm(b->then_body_, right, remaining) || right.empty()) {
      return nullptr;
    }
    if (!same && !std::equal(left.begin(), left.end(), right.begin(), right.end(),
                             [this](const StmtPtr& l, const StmtPtr& r) { return SameArm(l, r); })) {
      return disjoint();
    }
    ++folded_branches_;
    if (!same && left.size() == 1) return left.front();
    if (same) left.insert(left.end(), right.begin(), right.end());
    auto body = std::make_shared<SeqStmts>(std::move(left), first->span_);
    if (!same) return body;
    auto combined = MutableCopy(a);
    combined->then_body_ = std::move(body);
    return combined;
  }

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
                    bool& terminated, bool allow_nested_guards = false) {
    if (!statement || !remaining || terminated || !statement->leading_comments_.empty()) {
      return false;
    }
    --remaining;
    ++inspected_statements_;
    if (const auto seq = As<SeqStmts>(statement)) {
      return std::all_of(seq->stmts_.begin(), seq->stmts_.end(), [&](const StmtPtr& child) {
        return ReadCommands(child, commands, remaining, terminated, allow_nested_guards);
      });
    }
    if (const auto yield = As<YieldStmt>(statement)) {
      // Empty arm terminator. Never retain a yield outside the arm.
      terminated = true;
      return yield->value_.empty();
    }
    if (const auto branch = As<IfStmt>(statement); allow_nested_guards && branch) {
      size_t predicate_work = kPredicateWork;
      std::vector<StmtPtr> nested;
      if (!branch->return_vars_.empty() || !InspectArmPredicate(branch->condition_, predicate_work) ||
          !ReadArm(branch->then_body_, nested, remaining) ||
          (branch->else_body_ && !ReadArm(*branch->else_body_, nested, remaining)) || nested.empty()) {
        return false;
      }
      commands.push_back(statement);
      return true;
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

  bool TotalPredicate(const ExprPtr& value, size_t& remaining, bool defined_value = false) {
    const size_t before = remaining;
    const bool ready = IsReadySyncPredicate(value, ready_, remaining, defined_value);
    inspected_expressions_ += before - remaining;
    return ready;
  }
};

inline FunctionPtr FoldEquivalentSyncBranches(const FunctionPtr& function, const std::string& target,
                                              PhysicalSyncRealization* work = nullptr,
                                              bool final_encoding = false, bool coalesce_disjoint_flags = false,
                                              std::vector<SyncEventMerge>* event_preferences = nullptr,
                                              SyncGuardRangeProof prove_range = {}, bool signed_floor_only = false) {
  FoldUniformSyncBranches fold(function, target, nullptr, nullptr, final_encoding, coalesce_disjoint_flags,
                               event_preferences, std::move(prove_range), signed_floor_only);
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

// Keep the already allocated body if its final guard encoding cannot be
// certified without changing any literal command or original cut.
FunctionPtr FoldVerifiedSyncBranches(const FunctionPtr& function, const std::string& target,
                                     PhysicalSyncRealization* work, const SyncParameterBounds& parameters,
                                     std::optional<std::pair<int64_t, int64_t>> blocks = std::nullopt,
                                     const SyncNativeReservations& reservations = {},
                                     bool incumbent_already_encoded = false);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_FOLD_UNIFORM_SYNC_BRANCHES_H_
