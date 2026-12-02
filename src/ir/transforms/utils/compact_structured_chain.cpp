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

// Optional encoding of a bound structured-chain plan. This reads the actual
// commands, including their assigned IDs. It never recompiles memory effects
// or changes the dynamic command sequence.
#include <algorithm>
#include <array>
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
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/exact_sync_chain.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace {

constexpr int64_t kNoPredecessor = -1;
constexpr size_t kRegionBudget = 256;
constexpr size_t kTailCloneNodeLimit = 256;
constexpr size_t kTailClonePayloadLimit = 8;
constexpr int64_t kMinTailTrips = 8;
using Statements = std::vector<StmtPtr>;
using Range = std::pair<int64_t, int64_t>;

Statements Items(const StmtPtr& statement) {
  if (const auto seq = As<SeqStmts>(statement)) {
    return seq->stmts_;
  }
  return {statement};
}

CallPtr Operation(const StmtPtr& statement) {
  if (const auto evaluation = As<EvalStmt>(statement)) {
    return As<Call>(evaluation->expr_);
  }
  if (const auto assignment = As<AssignStmt>(statement)) {
    return As<Call>(assignment->value_);
  }
  return nullptr;
}

int64_t Index(__int128 value) {
  CHECK(value >= std::numeric_limits<int64_t>::min() && value <= std::numeric_limits<int64_t>::max())
      << "Compact chain arithmetic exceeds the original INDEX range";
  return static_cast<int64_t>(value);
}

ExprPtr Number(int64_t value, const Span& span) {
  return std::make_shared<ConstInt>(value, DataType::INDEX, span);
}

bool IsIndex(const ExprPtr& value) {
  const auto type = As<ScalarType>(value->GetType());
  return type && type->dtype_ == DataType::INDEX;
}

ExprPtr TakeYield(Statements& statements) {
  const auto yield = !statements.empty() ? As<YieldStmt>(statements.back()) : nullptr;
  CHECK(yield && yield->value_.size() == 1) << "Compact chain needs one original history result";
  statements.pop_back();
  return yield->value_[0];
}

class PrefixLimits {
 public:
  PrefixLimits(const FunctionPtr& owner, const ForStmtPtr& loop, int64_t stop)
      : owner_(owner), loop_(loop), stop_(stop) {
    ranges_.emplace(loop->loop_var_.get(), Range{0, stop - 1});
  }

  ExprPtr Limit(const Statements& prefix, const ExprPtr& predicate) {
    for (const auto& statement : prefix) {
      const auto definition = As<AssignStmt>(statement);
      CHECK(definition && IsIndex(definition->var_)) << "Compact activity prefix must be pure INDEX work";
      const auto range = Bounds(definition->value_);
      CHECK(ranges_.emplace(definition->var_.get(), range).second)
          << "Compact activity prefix requires original SSA definitions";
      definitions_.emplace(definition->var_.get(), definition->value_);
    }
    const auto less = As<Lt>(predicate);
    CHECK(less && IsIndex(less->right_) &&
          std::find(owner_->params_.begin(), owner_->params_.end(), less->right_) != owner_->params_.end())
        << "Compact activity must compare an increasing counter to an invariant original bound";
    const auto divisor = Divisor(less->left_);
    const auto& span = predicate->span_;
    const auto cap = 1 + (stop_ - 1) / divisor;
    CHECK(__int128(cap) * divisor <= std::numeric_limits<int64_t>::max())
        << "Compact activation bound multiplication may overflow";
    const auto lower = std::make_shared<Max>(less->right_, Number(0, span), DataType::INDEX, span);
    const auto clamped = std::make_shared<Min>(lower, Number(cap, span), DataType::INDEX, span);
    ExprPtr extent = divisor == 1
                         ? ExprPtr(clamped)
                         : std::make_shared<Mul>(clamped, Number(divisor, span), DataType::INDEX, span);
    if (stop_ % divisor) {
      extent = std::make_shared<Min>(extent, Number(stop_, span), DataType::INDEX, span);
    }
    return extent;
  }

 private:
  FunctionPtr owner_;
  ForStmtPtr loop_;
  int64_t stop_;
  std::map<const Expr*, Range> ranges_;
  std::map<const Expr*, ExprPtr> definitions_;
  size_t budget_ = kRegionBudget;

  void Debit() {
    CHECK(budget_) << "Compact chain prefix arithmetic exceeds its proof budget";
    --budget_;
  }

  Range Bounds(const ExprPtr& value) {
    Debit();
    CHECK(IsIndex(value)) << "Unqualified active-prefix arithmetic type";
    if (const auto constant = As<ConstInt>(value)) {
      return {constant->value_, constant->value_};
    }
    if (const auto found = ranges_.find(value.get()); found != ranges_.end()) {
      return found->second;
    }
    const auto binary = As<BinaryExpr>(value);
    CHECK(binary) << "Unqualified active-prefix scalar definition";
    const auto [a, b] = Bounds(binary->left_);
    const auto [c, d] = Bounds(binary->right_);
    if (As<Add>(value)) {
      return {Index(__int128(a) + c), Index(__int128(b) + d)};
    }
    if (As<Sub>(value)) {
      return {Index(__int128(a) - d), Index(__int128(b) - c)};
    }
    if (As<Mul>(value)) {
      const std::array<__int128, 4> products{__int128(a) * c, __int128(a) * d, __int128(b) * c,
                                             __int128(b) * d};
      const auto ends = std::minmax_element(products.begin(), products.end());
      return {Index(*ends.first), Index(*ends.second)};
    }
    CHECK(As<FloorDiv>(value) && a >= 0 && c == d && c > 0)
        << "Compact activity needs total nonnegative index division";
    return {a / c, b / c};
  }

  int64_t Divisor(const ExprPtr& value) {
    Debit();
    if (value == loop_->loop_var_) {
      return 1;
    }
    if (const auto definition = definitions_.find(value.get()); definition != definitions_.end()) {
      return Divisor(definition->second);
    }
    const auto divide = As<FloorDiv>(value);
    const auto factor = divide ? As<ConstInt>(divide->right_) : nullptr;
    CHECK(factor && factor->value_ > 0) << "Original activity does not select a contiguous active prefix";
    return Index(__int128(factor->value_) * Divisor(divide->left_));
  }
};

struct Pair {
  Statements commands;
  int64_t source = kNoPredecessor;
  int64_t destination = kNoPredecessor;
};

Pair HistoryArm(const StmtPtr& statement, const VarPtr& history, int64_t pipe, size_t& budget) {
  CHECK(budget) << "Compact chain predecessor dispatch exceeds its proof budget";
  --budget;
  if (const auto branch = As<IfStmt>(statement)) {
    const auto equality = As<Eq>(branch->condition_);
    const auto compared = equality ? As<ConstInt>(equality->right_) : nullptr;
    CHECK(compared && equality->left_ == history && branch->return_vars_.empty())
        << "Compact chain needs the actual predecessor dispatch";
    if (compared->value_ == pipe) {
      return HistoryArm(branch->then_body_, history, pipe, budget);
    }
    return branch->else_body_ ? HistoryArm(*branch->else_body_, history, pipe, budget) : Pair{};
  }
  const auto leaves = Items(statement);
  if (leaves.empty()) {
    return {};
  }
  CHECK(leaves.size() == 2) << "Compact chain requires one existing matched pair at its entry";
  const auto set = As<EvalStmt>(leaves[0]), wait = As<EvalStmt>(leaves[1]);
  const auto publication = set ? As<Call>(set->expr_) : nullptr;
  const auto consumption = wait ? As<Call>(wait->expr_) : nullptr;
  CHECK(IsOp(publication, "system.set_flag") && IsOp(consumption, "system.wait_flag"))
      << "Compact chain cannot relocate other physical commands";
  const auto source = publication->GetKwarg<int>("src_pipe", -1);
  const auto destination = publication->GetKwarg<int>("dst_pipe", -1);
  const auto id = publication->GetKwarg<int>("event_id", -1);
  CHECK(source == pipe && source != destination && destination >= 0 && destination < PipeType::ALL &&
        id >= 0 && publication->args_.empty() && consumption->args_.empty() &&
        source == consumption->GetKwarg<int>("src_pipe", -1) &&
        destination == consumption->GetKwarg<int>("dst_pipe", -1) &&
        id == consumption->GetKwarg<int>("event_id", -1) &&
        publication->GetKwarg<std::string>("core_type", "") == "aiv" &&
        consumption->GetKwarg<std::string>("core_type", "") == "aiv")
      << "Compact chain requires a matched pair from the selected predecessor";
  return {leaves, source, destination};
}

class NoHistoryUse final : public IRVisitor {
 public:
  explicit NoHistoryUse(const std::set<const Var*>& removed) : removed_(removed) {}

  void VisitExpr(const ExprPtr& expression) override {
    if (expression && visited_.insert(expression.get()).second) {
      constexpr size_t kExpressionBudget = 4096;
      CHECK(visited_.size() <= kExpressionBudget) << "Compacted region exceeds its expression budget";
      IRVisitor::VisitExpr(expression);
    }
  }

 protected:
  void VisitVarLike_(const VarPtr& variable) override {
    CHECK(!removed_.count(variable.get())) << "Compacted history still has an original use";
  }

 private:
  const std::set<const Var*>& removed_;
  std::set<const Expr*> visited_;
};

// Only resolve the guard created by this compactor. Original payload
// predicates, including the branch choosing the outgoing direction, survive.
class ContinuationBody final : public SyncStatementMutator {
 public:
  ContinuationBody(const ExprPtr& guard, bool taken) : guard_(guard), taken_(taken) {}

 protected:
  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    if (branch->condition_ != guard_) {
      return SyncStatementMutator::VisitStmt_(branch);
    }
    return taken_ ? branch->then_body_ : SeqStmts::Flatten({}, branch->span_);
  }

 private:
  const ExprPtr& guard_;
  bool taken_;
};

class Compactor {
 public:
  Compactor(const FunctionPtr& owner, std::string target, const SyncParameterBounds& parameters,
            const std::optional<Range>& blocks, const SyncSchedulePolicy& policy,
            PhysicalSyncRealization& work)
      : owner_(owner),
        target_(std::move(target)),
        prover_(owner, parameters, blocks),
        names_(owner),
        policy_(policy),
        work_(work) {}

  FunctionPtr Run() {
    auto root = Items(owner_->body_);
    CHECK(root.size() >= 2 && As<ReturnStmt>(root.back())) << "Compact chain requires a terminal root loop";
    const auto loop = As<ForStmt>(root[root.size() - 2]);
    CHECK(loop && loop->kind_ == ForKind::Sequential && loop->iter_args_.size() == 1 &&
          loop->return_vars_.size() == 1 && prover_.HasSafeNonnegativeLoopBounds(loop.get()))
        << "Compact chain needs one checked forward history loop";
    const auto initial = As<ConstInt>(loop->iter_args_[0]->initValue_);
    const auto upper = As<ConstInt>(loop->stop_), step = As<ConstInt>(loop->step_);
    CHECK(initial && upper && upper->value_ > 0 && step && step->value_ > 0 &&
          (initial->value_ == kNoPredecessor || (initial->value_ >= 0 && initial->value_ < PipeType::ALL)))
        << "Compact chain needs literal stride and an original initial history";
    history_ = loop->iter_args_[0];
    removed_.insert(history_.get());
    removed_.insert(loop->return_vars_[0].get());

    auto active = Items(loop->body_);
    auto next_history = TakeYield(active);
    Statements induction_prefix;
    auto end = loop->stop_;
    if (const auto branch = !active.empty() ? As<IfStmt>(active.back()) : nullptr;
        IsActivePrefix(branch, next_history)) {
      active.pop_back();
      end = PrefixLimits(owner_, loop, upper->value_).Limit(active, branch->condition_);
      induction_prefix = std::move(active);
      active = Items(branch->then_body_);
      next_history = TakeYield(active);
      removed_.insert(branch->return_vars_[0].get());
    }
    PrepareEntry(active);
    const auto entry = Transfer(initial->value_);
    if (initial->value_ != kNoPredecessor) {
      int64_t native = kNoPredecessor;
      for (size_t i = 0; i + 2 < root.size(); ++i) {
        native = Step(root[i], native);
      }
      CHECK(native == initial->value_) << "Initial history differs from its actual entering payload";
    }
    const auto span = loop->span_;
    if (end == loop->stop_) {
      return Peel(root, loop, active, next_history, entry);
    }
    CHECK(entry.commands.empty() && initial->value_ == kNoPredecessor)
        << "Guarded compact prefix has an unsupported entry pair";
    const auto bound = std::make_shared<Var>(names_.Next("sync_active_end_"), end->GetType(), span);
    const auto bound_definition = std::make_shared<AssignStmt>(bound, end, span);
    const auto threshold = std::make_shared<Sub>(bound, loop->step_, DataType::INDEX, span);
    const auto continuation = std::make_shared<Lt>(loop->loop_var_, threshold, DataType::BOOL, span);
    induction_prefix.push_back(AtExits(active, next_history, kNoPredecessor, continuation, span));
    const auto body = SeqStmts::Flatten(induction_prefix, span);
    try {
      if (const auto peeled = PeelActiveTail(loop, bound, threshold, continuation, body, end)) {
        if (const auto result = FinishClone(root, {bound_definition, peeled})) return result;
      }
    } catch (const pypto::ValueError&) {
      LOG_DEBUG << "Compact chain retained its original body after optional tail validation refused";
    }
    return Finish(root, {bound_definition, WithoutHistory(loop, loop->start_, bound, body)});
  }

 private:
  FunctionPtr owner_;
  std::string target_;
  SyncControlRangeProver prover_;
  SyncTokenNames names_;
  const SyncSchedulePolicy& policy_;
  PhysicalSyncRealization& work_;
  VarPtr history_;
  std::set<const Var*> removed_;
  StmtPtr dispatch_;
  int64_t target_pipe_ = kNoPredecessor;
  size_t budget_ = kRegionBudget;
  size_t payloads_ = 0;

  FunctionPtr Finish(Statements root, const Statements& replacement) const {
    root.insert(root.end() - 2, replacement.begin(), replacement.end());
    root.erase(root.end() - 2);
    auto result = MutableCopy(owner_);
    result->body_ = SeqStmts::Flatten(root, owner_->span_);
    NoHistoryUse(removed_).VisitStmt(result->body_);
    return result;
  }

  bool CanDuplicatePayloads() const {
    return !policy_.no_clone && work_.schedule_payload_growth_debit <= policy_.max_extra_payload_sites &&
           payloads_ <= policy_.max_extra_payload_sites - work_.schedule_payload_growth_debit &&
           work_.schedule_control_growth_debit < policy_.max_extra_control_nodes;
  }

  FunctionPtr FinishClone(const Statements& root, const Statements& replacement) const {
    const auto nodes =
        physical::ExpandedSyncScheduleNodes(Items(SeqStmts::Flatten(replacement, owner_->span_)));
    if (!nodes || *nodes > policy_.max_extra_control_nodes - work_.schedule_control_growth_debit) {
      return nullptr;
    }
    auto result = Finish(root, replacement);
    work_.schedule_payload_growth_debit += payloads_;
    work_.schedule_control_growth_debit += *nodes;
    return result;
  }

  bool IsActivePrefix(const IfStmtPtr& branch, const ExprPtr& output) const {
    if (!branch || branch->return_vars_.size() != 1 || branch->return_vars_[0] != output ||
        !branch->else_body_) {
      return false;
    }
    const auto skipped = Items(*branch->else_body_);
    const auto yield = skipped.size() == 1 ? As<YieldStmt>(skipped.front()) : nullptr;
    return yield && yield->value_.size() == 1 && yield->value_[0] == history_;
  }

  bool PureAssignment(const StmtPtr& statement) {
    const auto assign = As<AssignStmt>(statement);
    if (!assign || As<Call>(assign->value_)) {
      return false;
    }
    const size_t nodes = CheckSyncScalarReadiness(assign->value_, [](const auto&) { return true; });
    CHECK(nodes <= budget_) << "Compact chain scalar assignments exceed the proof budget";
    budget_ -= nodes;
    return true;
  }

  // Return the actual most recent native payload, ignoring only qualified
  // descriptor instructions, scalar arithmetic and already-allocated flags.
  int64_t Step(const StmtPtr& statement, int64_t previous) {
    CHECK(budget_) << "Compact chain payload inventory exceeds its proof budget";
    --budget_;
    if (PureAssignment(statement)) {
      return previous;
    }
    const auto call = Operation(statement);
    CHECK(call) << "Compact chain requires an original straight-line payload cut";
    if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag") ||
        backend::QualifyBufferSyncNonPayload(call, target_)) {
      return previous;
    }
    ++payloads_;
    const auto native = backend::QualifyBufferSyncOperation(call, FunctionType::AIV, target_);
    return static_cast<int64_t>(native.Implementation().Pipe());
  }

  void PrepareEntry(Statements& statements) {
    const auto entry = std::find_if_not(statements.begin(), statements.end(),
                                        [&](const auto& stmt) { return PureAssignment(stmt); });
    CHECK(entry != statements.end() && As<IfStmt>(*entry))
        << "Original loop has no predecessor condition to compact";
    dispatch_ = *entry;
    const auto next =
        std::find_if_not(entry + 1, statements.end(), [&](const auto& stmt) { return PureAssignment(stmt); });
    CHECK(next != statements.end()) << "Predecessor dispatch has no original following payload";
    target_pipe_ = Step(*next, kNoPredecessor);
    CHECK(target_pipe_ >= 0) << "Compact predecessor dispatch must be followed by a native payload";
    payloads_ = 0;
    statements.erase(entry);
  }

  Pair Transfer(int64_t source) {
    auto pair = HistoryArm(dispatch_, history_, source, budget_);
    CHECK((source == kNoPredecessor && pair.commands.empty()) ||
          (source >= 0 && pair.source == source && pair.destination == target_pipe_))
        << "Original chain entry does not select the expected physical direction";
    return pair;
  }

  static ForStmtPtr WithoutHistory(const ForStmtPtr& loop, const ExprPtr& start, const ExprPtr& end,
                                   const StmtPtr& body) {
    auto result = MutableCopy(loop);
    result->start_ = start;
    result->stop_ = end;
    result->body_ = body;
    result->iter_args_.clear();
    result->return_vars_.clear();
    return result;
  }

  int64_t Last(const Statements& statements, int64_t prior) {
    for (const auto& statement : statements) {
      prior = Step(statement, prior);
    }
    return prior;
  }

  StmtPtr AtExits(Statements statements, const ExprPtr& output, int64_t prior, const ExprPtr& continuation,
                  const Span& span) {
    CHECK(budget_) << "Compact chain terminal tree exceeds its proof budget";
    --budget_;
    if (const auto pipe = As<ConstInt>(output)) {
      CHECK(Last(statements, prior) == pipe->value_ && pipe->value_ >= 0)
          << "Terminal history differs from its actual predecessor payload";
      auto pair = Transfer(pipe->value_);
      statements.push_back(std::make_shared<IfStmt>(continuation, SeqStmts::Flatten(pair.commands, span),
                                                    std::nullopt, std::vector<VarPtr>{}, span));
    } else {
      const auto tail = !statements.empty() ? As<IfStmt>(statements.back()) : nullptr;
      CHECK(tail && tail->else_body_ && tail->return_vars_.size() == 1 && tail->return_vars_[0] == output)
          << "Compact chain terminal selection has no original predecessor arms";
      statements.pop_back();
      prior = Last(statements, prior);
      auto then_body = Items(tail->then_body_), else_body = Items(*tail->else_body_);
      const auto then_pipe = TakeYield(then_body), else_pipe = TakeYield(else_body);
      removed_.insert(tail->return_vars_[0].get());
      statements.push_back(std::make_shared<IfStmt>(
          tail->condition_, AtExits(std::move(then_body), then_pipe, prior, continuation, tail->span_),
          AtExits(std::move(else_body), else_pipe, prior, continuation, tail->span_), std::vector<VarPtr>{},
          tail->span_, tail->leading_comments_));
    }
    statements.push_back(std::make_shared<YieldStmt>(std::vector<ExprPtr>{}, span));
    return SeqStmts::Flatten(statements, span);
  }

  StmtPtr PeelActiveTail(const ForStmtPtr& loop, const VarPtr& bound, const ExprPtr& threshold,
                         const ExprPtr& continuation, const StmtPtr& body, const ExprPtr& active_end) {
    if (!CanDuplicatePayloads() || loop->hardware_loop_policy_ != HardwareLoopPolicy::Auto ||
        payloads_ > kTailClonePayloadLimit || !IsIndex(loop->loop_var_) || !IsIndex(loop->start_) ||
        !IsIndex(loop->step_) || !IsIndex(loop->stop_)) {
      return nullptr;
    }
    const auto start = prover_.LookupAtCut(loop.get(), loop->start_);
    if (!start || start->lo < 0) {
      return nullptr;
    }
    const auto step = As<ConstInt>(loop->step_)->value_;
    const auto original_end = As<ConstInt>(loop->stop_)->value_;
    const auto extent = prover_.LookupAtCut(loop.get(), active_end);
    const int64_t end = extent ? std::min(extent->hi, original_end) : original_end;
    if (start->lo >= end) {
      return nullptr;
    }
    // Require enough potential saved tests to justify one additional copy
    // of the payload body. A short proven invocation domain stays compact.
    // At run time the entry test covers empty and one-visit prefixes.
    const auto visits = (__int128(end) - start->lo + step - 1) / step;
    const int64_t min_visits = std::max(kMinTailTrips, 2 * static_cast<int64_t>(payloads_) + 2);
    if (visits < min_visits) {
      return nullptr;
    }

    const auto tail = ContinuationBody(continuation, false).VisitStmt(body);
    const auto nodes = physical::ExpandedSyncScheduleNodes({tail});
    if (!nodes || *nodes > kTailCloneNodeLimit) {
      return nullptr;
    }

    const auto& span = loop->span_;
    const auto type = loop->loop_var_->GetType();
    // For a nonempty invocation, visits below end - step are precisely the
    // nonfinal visits. They still execute the existing matched transfer at
    // the exit of the selected arm. A carry of the last steady IV avoids
    // computing a new division or induction addition on each visit.
    auto steady = Items(ContinuationBody(continuation, true).VisitStmt(body));
    INTERNAL_CHECK(!steady.empty() && As<YieldStmt>(steady.back())) << "Missing compact chain loop yield";
    steady.back() = std::make_shared<YieldStmt>(std::vector<ExprPtr>{loop->loop_var_}, span);
    auto prefix = MutableCopy(WithoutHistory(loop, loop->start_, threshold, SeqStmts::Flatten(steady, span)));
    const auto seed = std::make_shared<Sub>(loop->start_, loop->step_, DataType::INDEX, span);
    const auto previous = std::make_shared<Var>(names_.Next("sync_last_steady_iv_"), type, span);
    prefix->iter_args_.push_back(
        std::make_shared<IterArg>(names_.Next("sync_tail_carry_"), type, seed, span));
    prefix->return_vars_.push_back(previous);

    // start and end are nonnegative, so subtracting the positive stride is
    // representable. The final addition is either the original loop's
    // proved-safe increment or exactly the original start for one visit.
    const auto iv = std::make_shared<Var>(names_.Next("sync_tail_iv_"), type, span);
    const auto next = std::make_shared<Add>(previous, loop->step_, DataType::INDEX, span);
    const auto tail_iv = std::make_shared<AssignStmt>(iv, next, span);
    const auto clone = DeepClone(tail, {{loop->loop_var_.get(), iv}}, true,
                                 [&](const auto&) { return names_.Next("sync_tail_"); });
    const auto nonempty = std::make_shared<Lt>(loop->start_, bound, DataType::BOOL, span);
    const auto region = SeqStmts::Flatten({prefix, tail_iv, clone.cloned_body}, span);
    return std::make_shared<IfStmt>(nonempty, region, std::nullopt, std::vector<VarPtr>{}, span);
  }

  FunctionPtr Peel(const Statements& root, const ForStmtPtr& loop, const Statements& active,
                   const ExprPtr& history, const Pair& entry) {
    const auto frame = LiteralIndexLoop::From(loop.get(), std::numeric_limits<int64_t>::max());
    const auto last = As<ConstInt>(history);
    CHECK(frame && frame->count > 0 && last) << "Compact unconditional chain needs a positive literal frame";
    payloads_ = 0;
    CHECK(Last(active, kNoPredecessor) == last->value_ && payloads_ <= 2 && active.size() <= 16)
        << "Peeling a compact startup would exceed its payload growth budget";
    if (frame->count > 1 && !CanDuplicatePayloads()) return owner_;
    const auto following = Transfer(last->value_);
    const auto& span = loop->span_;
    // A single peeled body duplicates at most two static payload sites.
    // The steady body preserves their original counters and flag operands.
    auto prefix = entry.commands;
    auto clone = DeepClone(SeqStmts::Flatten(active, span), {{loop->loop_var_.get(), loop->start_}}, true,
                           [&](const auto&) { return names_.Next("sync_first_"); });
    prefix.push_back(clone.cloned_body);
    if (frame->count > 1) {
      auto steady = following.commands;
      steady.insert(steady.end(), active.begin(), active.end());
      steady.push_back(std::make_shared<YieldStmt>(std::vector<ExprPtr>{}, span));
      prefix.push_back(
          WithoutHistory(loop, frame->At(1, span), loop->stop_, SeqStmts::Flatten(steady, span)));
      if (const auto result = FinishClone(root, prefix)) return result;
      return owner_;
    }
    return Finish(root, prefix);
  }
};
}  // namespace

FunctionPtr CompactBoundStructuredChain(const FunctionPtr& owner, const std::string& target,
                                        const SyncParameterBounds& parameters,
                                        const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                        const SyncSchedulePolicy& policy, PhysicalSyncRealization& work) {
  if (!owner || owner->func_type_ != FunctionType::AIV ||
      owner->GetAttr<std::string>(kAttrAutosyncAnalysisPolicy) != kExactStructuredChainPolicy) {
    return owner;
  }
  try {
    return Compactor(owner, target, parameters, blocks, policy, work).Run();
  } catch (const pypto::ValueError&) {
    return owner;
  }
}

}  // namespace pypto::ir::sync
