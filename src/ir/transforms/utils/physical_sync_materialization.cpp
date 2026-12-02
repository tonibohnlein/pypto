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

#include <algorithm>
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
#include "pypto/ir/arith/analyzer.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/deep_clone_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/sync_token_names.h"

namespace pypto::ir::sync {
namespace physical {
// Encode two equal generated command guards surrounding a native payload
// and, optionally, the allocated flag immediately after it.
// Record only verified command recipes, never original branch statements.
class PayloadGuardEncoding {
 public:
  PayloadGuardEncoding(FunctionType core, const std::string& target, const SyncSchedulePolicy& policy,
                       PhysicalSyncRealization& work)
      : core_(core), target_(target), policy_(policy), work_(work) {}
  void Record(const StmtPtr& statement);
  StmtPtr Fold(const StmtPtr& sequence);
  StmtPtr Apply(const std::array<StmtPtr, 4>& cuts);

 private:
  FunctionType core_;
  const std::string& target_;
  const SyncSchedulePolicy& policy_;
  PhysicalSyncRealization& work_;
  std::set<IfStmtPtr> command_guards_;
  std::set<EvalStmtPtr> allocated_flags_;

  bool CanCopyPayload() const;
  void NominateFlagGaps(const SeqStmtsPtr& sequence);
  std::optional<size_t> PayloadCopyCost(const EvalStmtPtr& eval) const;
  StmtPtr FactorPayloadGuard(const StmtPtr& first, const StmtPtr& gap, const EvalStmtPtr& flag,
                             const StmtPtr& second);
};

bool PayloadGuardEncoding::CanCopyPayload() const {
  return !policy_.no_clone && work_.schedule_payload_growth_debit < policy_.max_extra_payload_sites &&
         work_.schedule_control_growth_debit < policy_.max_extra_control_nodes;
}

void PayloadGuardEncoding::Record(const StmtPtr& statement) {
  if (!CanCopyPayload()) return;
  if (const auto branch = As<IfStmt>(statement)) {
    command_guards_.insert(branch);
  } else if (const auto sequence = As<SeqStmts>(statement)) {
    for (const auto& child : sequence->stmts_) Record(child);
  } else if (const auto eval = As<EvalStmt>(statement)) {
    const auto call = As<Call>(eval->expr_);
    if ((IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) && call->args_.empty() &&
        call->attrs_.empty() && eval->leading_comments_.empty() && call->kwargs_.size() == 4 &&
        call->GetKwarg<int>("src_pipe", -1) >= 0 && call->GetKwarg<int>("dst_pipe", -1) >= 0 &&
        call->GetKwarg<int>("event_id", -1) >= 0 &&
        call->GetKwarg<std::string>("core_type", "") == (core_ == FunctionType::AIC ? "aic" : "aiv")) {
      allocated_flags_.insert(eval);
    }
  }
}

static bool IsSimpleValue(const ExprPtr& value, size_t& remaining, bool predicate) {
  if (!value || !remaining) return false;
  --remaining;
  if (predicate) {
    const auto scalar = As<ScalarType>(value->GetType());
    if (!scalar ||
        (scalar->dtype_ != DataType::BOOL && scalar->dtype_ != DataType::INDEX && !scalar->dtype_.IsInt())) {
      return false;
    }
  }
  if (AsVarLike(value)) {
    if (predicate) return true;
    // The expanded schedule census counts a tensor variable's dimensions
    // and a loop-carried variable's initializer at each operand occurrence.
    if (const auto tensor = As<TensorType>(value->GetType());
        tensor && !std::all_of(tensor->shape_.begin(), tensor->shape_.end(),
                               [&](const ExprPtr& dim) { return IsSimpleValue(dim, remaining, false); })) {
      return false;
    }
    const auto carried = As<IterArg>(value);
    return !carried || IsSimpleValue(carried->initValue_, remaining, false);
  }
  if (As<ConstInt>(value) || As<ConstBool>(value) || As<ConstFloat>(value)) return true;
  if (const auto tuple = As<MakeTuple>(value); !predicate && tuple) {
    return std::all_of(tuple->elements_.begin(), tuple->elements_.end(),
                       [&](const ExprPtr& element) { return IsSimpleValue(element, remaining, false); });
  }
  if (const auto cast = As<Cast>(value)) return IsSimpleValue(cast->operand_, remaining, predicate);
  if (const auto negation = As<Not>(value)) return IsSimpleValue(negation->operand_, remaining, predicate);
  if (!As<Eq>(value) && !As<Ne>(value) && !As<Lt>(value) && !As<Le>(value) && !As<Gt>(value) &&
      !As<Ge>(value) && !As<And>(value) && !As<Or>(value) &&
      (predicate || (!As<Add>(value) && !As<Sub>(value) && !As<Mul>(value)))) {
    return false;
  }
  const auto binary = As<BinaryExpr>(value);
  return IsSimpleValue(binary->left_, remaining, predicate) &&
         IsSimpleValue(binary->right_, remaining, predicate);
}

static bool FlatCommands(const StmtPtr& statement, size_t& remaining, std::vector<StmtPtr>& commands) {
  if (!remaining || !statement->leading_comments_.empty()) return false;
  --remaining;
  if (const auto seq = As<SeqStmts>(statement)) {
    return std::all_of(seq->stmts_.begin(), seq->stmts_.end(),
                       [&](const StmtPtr& child) { return FlatCommands(child, remaining, commands); });
  }
  const auto eval = As<EvalStmt>(statement);
  const auto call = eval ? As<Call>(eval->expr_) : nullptr;
  if (!IsOp(call, "system.set_flag") && !IsOp(call, "system.wait_flag") &&
      !core_affinity::IsPipeBarrier(call))
    return false;
  commands.push_back(statement);
  return true;
}

std::optional<size_t> PayloadGuardEncoding::PayloadCopyCost(const EvalStmtPtr& eval) const {
  constexpr size_t kOperandNodes = 24;
  const auto call = As<Call>(eval->expr_);
  if (!call || !As<VoidType>(call->GetType()) || !call->attrs_.empty() ||
      !backend::BufferNativeOperation(call)) {
    return std::nullopt;
  }
  size_t remaining = kOperandNodes;
  if (!std::all_of(call->args_.begin(), call->args_.end(),
                   [&](const ExprPtr& arg) { return IsSimpleValue(arg, remaining, false); })) {
    return std::nullopt;
  }
  try {
    const auto operation = backend::QualifyBufferSyncOperation(call, core_, target_);
    const auto& native = operation.Implementation();
    if (operation.Result().behavior != BufferResultBehavior::None || native.ProducesReadyScalar() ||
        native.Pipe() == PipeType::S || !native.ImplicitEffects().empty() || !native.Claims().empty() ||
        std::any_of(operation.ArgumentEffects().begin(), operation.ArgumentEffects().end(),
                    [](const BufferArgEffect& effect) {
                      return effect.metadata == BufferAccess::Write ||
                             effect.metadata == BufferAccess::ReadWrite;
                    })) {
      return std::nullopt;
    }
  } catch (const pypto::ValueError&) {
    return std::nullopt;
  }
  // One extra evaluation and call, with a conservative allowance for
  // the new arm's sequence wrapper.
  return kOperandNodes - remaining + 3;
}

StmtPtr PayloadGuardEncoding::FactorPayloadGuard(const StmtPtr& first, const StmtPtr& gap,
                                                 const EvalStmtPtr& flag, const StmtPtr& second) {
  const auto left = As<IfStmt>(first), right = As<IfStmt>(second);
  const auto payload = As<EvalStmt>(gap);
  if (!left || !right || !payload || !command_guards_.count(left) || !command_guards_.count(right) ||
      left->else_body_ || right->else_body_ || !left->leading_comments_.empty() ||
      !right->leading_comments_.empty() || !payload->leading_comments_.empty())
    return nullptr;
  size_t predicate_room = 16;
  if (!IsSimpleValue(left->condition_, predicate_room, true) ||
      !SameControl(left->condition_, right->condition_))
    return nullptr;
  std::vector<StmtPtr> before, after;
  size_t command_room = 16;
  if (!FlatCommands(left->then_body_, command_room, before) || before.empty() ||
      !FlatCommands(right->then_body_, command_room, after) || after.empty())
    return nullptr;
  const auto copy_cost = PayloadCopyCost(payload);
  constexpr size_t kFlagCopyCost = 2;  // One evaluation and call, without operands.
  const size_t control_cost = copy_cost.value_or(0) + (flag ? kFlagCopyCost : 0);
  if (!copy_cost || control_cost > policy_.max_extra_control_nodes - work_.schedule_control_growth_debit)
    return nullptr;

  // The same ready predicate is evaluated once. Both arms execute a
  // distinct occurrence of the payload and its optional flag, with literal
  // operands, direction and ID preserved.
  before.push_back(payload);
  if (flag) before.push_back(flag);
  before.insert(before.end(), after.begin(), after.end());
  const auto clone = [](const EvalStmtPtr& original) {
    return std::make_shared<EvalStmt>(MutableCopy(As<Call>(original->expr_)), original->span_);
  };
  StmtPtr otherwise = clone(payload);
  if (flag) {
    otherwise = std::make_shared<SeqStmts>(std::vector<StmtPtr>{otherwise, clone(flag)}, payload->span_);
  }
  ++work_.simplified_guard_sites;
  ++work_.schedule_payload_growth_debit;
  work_.schedule_control_growth_debit += control_cost;
  return std::make_shared<IfStmt>(left->condition_,
                                  std::make_shared<SeqStmts>(std::move(before), left->span_), otherwise,
                                  std::vector<VarPtr>{}, left->span_);
}

StmtPtr PayloadGuardEncoding::Fold(const StmtPtr& materialized) {
  const auto stmts = As<SeqStmts>(materialized);
  if (!stmts || !CanCopyPayload() || command_guards_.empty()) return materialized;
  std::vector<StmtPtr> output;
  for (size_t i = 0; i < stmts->stmts_.size();) {
    const auto encoded =
        i + 2 < stmts->stmts_.size() && CanCopyPayload()
            ? FactorPayloadGuard(stmts->stmts_[i], stmts->stmts_[i + 1], nullptr, stmts->stmts_[i + 2])
            : nullptr;
    if (encoded) {
      if (output.empty()) output.insert(output.end(), stmts->stmts_.begin(), stmts->stmts_.begin() + i);
      output.push_back(encoded);
      i += 3;
    } else {
      if (!output.empty()) output.push_back(stmts->stmts_[i]);
      ++i;
    }
  }
  const auto selected = output.empty() ? stmts : std::make_shared<SeqStmts>(std::move(output), stmts->span_);
  if (CanCopyPayload()) NominateFlagGaps(selected);
  return selected;
}

void PayloadGuardEncoding::NominateFlagGaps(const SeqStmtsPtr& sequence) {
  const auto& body = sequence->stmts_;
  for (size_t i = 0; i + 3 < body.size(); ++i) {
    const auto left = As<IfStmt>(body[i]), right = As<IfStmt>(body[i + 3]);
    const auto flag = As<EvalStmt>(body[i + 2]);
    if (left && right && As<EvalStmt>(body[i + 1]) && flag && command_guards_.count(left) &&
        command_guards_.count(right) && allocated_flags_.count(flag) &&
        SameControl(left->condition_, right->condition_)) {
      work_.deferred_payload_flag_folds.push_back({left, body[i + 1], flag, right});
    }
  }
}

StmtPtr PayloadGuardEncoding::Apply(const std::array<StmtPtr, 4>& cuts) {
  if (!CanCopyPayload()) return nullptr;
  Record(cuts[0]);
  Record(cuts[2]);
  Record(cuts[3]);
  const auto flag = As<EvalStmt>(cuts[2]);
  return flag && allocated_flags_.count(flag) ? FactorPayloadGuard(cuts[0], cuts[1], flag, cuts[3]) : nullptr;
}

// DeepClone may flatten sequences while rebinding loop coordinates. Preserve
// deferred provenance only when the sequence of non-wrapper statements
// still corresponds by occurrence and kind.
static void RebindDeferredFlagGaps(const StmtPtr& original, const StmtPtr& clone, size_t first,
                                   PhysicalSyncRealization& work) {
  auto& gaps = work.deferred_payload_flag_folds;
  if (first == gaps.size()) return;
  class Occurrences final : public IRVisitor {
   public:
    std::vector<StmtPtr> statements;
    void VisitStmt(const StmtPtr& statement) override {
      if (!As<SeqStmts>(statement)) statements.push_back(statement);
      IRVisitor::VisitStmt(statement);
    }
    void VisitExpr(const ExprPtr&) override {}
  } prior, rebound;
  prior.VisitStmt(original);
  rebound.VisitStmt(clone);
  std::map<const Stmt*, StmtPtr> clones;
  if (prior.statements.size() == rebound.statements.size()) {
    for (size_t i = 0; i < prior.statements.size(); ++i) {
      const auto& before = prior.statements[i];
      const auto& after = rebound.statements[i];
      if (before->GetKind() != after->GetKind() || !clones.emplace(before.get(), after).second) {
        clones.clear();
        break;
      }
    }
  }
  auto output = gaps.begin() + first;
  for (auto it = output; it != gaps.end(); ++it) {
    if (std::all_of(it->begin(), it->end(), [&](const StmtPtr& cut) { return clones.count(cut.get()); })) {
      for (size_t i = 0; i < it->size(); ++i) (*output)[i] = clones.at((*it)[i].get());
      ++output;
    }
  }
  gaps.erase(output, gaps.end());
}

// Bind already selected physical cuts. The only local encoding choice
// preserves the exact per-visit payload and flag word.
class ScheduleMaterializer : public IRMutator {
  struct LoopRange {
    VarPtr var;
    int64_t start, step, last;
  };
  const CutInventory& inventory_;
  SyncTokenNames& names_;
  PhysicalSyncRealization& work_;
  FunctionType core_;
  const std::string& target_;
  const SyncSchedulePolicy& policy_;
  PayloadGuardEncoding encoding_;
  const BoundarySchedule* schedule_ = nullptr;
  ExprPtr block_;
  const PreparedLoops* regular_ = nullptr;
  const BoundarySchedules* boundary_ = nullptr;
  std::pair<int64_t, int64_t> blocks_{};
  std::vector<LoopRange> loop_ranges_;

  StmtPtr VisitStmt_(const SeqStmtsPtr& sequence) override {
    return encoding_.Fold(IRMutator::VisitStmt_(sequence));
  }

  static std::optional<bool> ProvePredicate(arith::Analyzer& analyzer, const ExprPtr& predicate) {
    auto simplified = analyzer.Simplify(predicate);
    if (auto known = As<ConstBool>(simplified)) return known->value_;
    if (analyzer.CanProve(simplified)) return true;
    if (analyzer.CanProve(MakeNot(simplified))) return false;
    return std::nullopt;
  }

  static bool IsFirstIterationPredicate(const ExprPtr& predicate, const LoopRange& loop) {
    if (!predicate) return false;
    try {
      arith::Analyzer at_first, after_first;
      at_first.Bind(loop.var, loop.start, loop.start + 1);
      after_first.Bind(loop.var, loop.start + loop.step, loop.last + 1);
      return ProvePredicate(at_first, predicate) == true && ProvePredicate(after_first, predicate) == false;
    } catch (const StructuralComparisonUnsupported&) {
      return false;
    }
  }
  StmtPtr EmitRegular(const PreparedLoopSchedule& selected) {
    const auto& plan = selected.loop;
    const auto& groups = selected.groups;
    auto emit_group = [&](size_t version) {
      const auto& phases = selected.versions[version];
      std::vector<StmtPtr> output;
      auto emit = [&](const PreparedSchedulePhase& prepared) {
        const auto first = prepared.first, end = prepared.end, period = prepared.period;
        const auto steady = prepared.steady;
        std::vector<StmtPtr> bodies;
        auto phase_iv = std::make_shared<Var>(
            names_.Next(plan.loop->loop_var_->name_hint_ + (steady ? "_sync_steady_" : "_sync_boundary_")),
            plan.loop->loop_var_->GetType(), plan.loop->span_);
        const auto copies = period;
        for (int64_t residue = 0; residue < copies; ++residue) {
          const auto& cuts = prepared.visits[residue];
          ScheduleMaterializer payload(cuts, names_, work_, core_, target_, policy_);
          const size_t first_deferred = work_.deferred_payload_flag_folds.size();
          if (copies == 1 && (end - first) >= 2 && plan.loop->loop_var_) {
            const int64_t loop_start =
                static_cast<int64_t>(__int128(plan.start) + __int128(first) * plan.step);
            const int64_t loop_last =
                static_cast<int64_t>(__int128(plan.start) + __int128(end - 1) * plan.step);
            payload.loop_ranges_.push_back(LoopRange{plan.loop->loop_var_, loop_start, plan.step, loop_last});
          }
          auto body = payload.VisitStmt(plan.loop->body_);
          // Empty yield belongs to the new enclosing group, not each copied visit.
          class NoYield : public IRMutator {
            StmtPtr VisitStmt_(const YieldStmtPtr& y) override {
              return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, y->span_);
            }
          };
          body = NoYield().VisitStmt(body);
          ExprPtr coordinate = phase_iv;
          if (residue) {
            auto variable = std::make_shared<Var>(names_.Next("sync_visit_"), plan.loop->loop_var_->GetType(),
                                                  plan.loop->span_);
            auto offset = std::make_shared<ConstInt>(residue * plan.step, DataType::INDEX, plan.loop->span_);
            bodies.push_back(std::make_shared<AssignStmt>(
                variable, std::make_shared<Add>(coordinate, offset, DataType::INDEX, plan.loop->span_),
                plan.loop->span_));
            coordinate = variable;
          }
          const auto cloned =
              DeepClone(body, {{plan.loop->loop_var_.get(), coordinate}}, true, [&](const std::string& name) {
                return names_.Next(name + "_sync_visit_");
              }).cloned_body;
          RebindDeferredFlagGaps(body, cloned, first_deferred, work_);
          bodies.push_back(cloned);
          ++work_.regular_schedule_body_copies;
          work_.regular_schedule_payload_copies += plan.payloads;
        }
        bodies.push_back(std::make_shared<YieldStmt>(std::vector<ExprPtr>{}, plan.loop->span_));
        auto bound = [&](int64_t digit) {
          return std::make_shared<ConstInt>(
              static_cast<int64_t>(__int128(plan.start) + __int128(digit) * plan.step), DataType::INDEX,
              plan.loop->span_);
        };
        auto loop = std::make_shared<ForStmt>(
            phase_iv, selected.identity ? plan.loop->start_ : bound(first),
            selected.identity ? plan.loop->stop_ : bound(end),
            selected.identity
                ? plan.loop->step_
                : std::make_shared<ConstInt>(period * plan.step, DataType::INDEX, plan.loop->span_),
            std::vector<IterArgPtr>{}, SeqStmts::Flatten(std::move(bodies), plan.loop->span_),
            std::vector<VarPtr>{}, plan.loop->span_, ForKind::Sequential);
        const auto entry = MaterializeFrozenCommands(prepared.entry, names_, work_);
        output.insert(output.end(), entry.begin(), entry.end());
        output.push_back(loop);
        const auto exit = MaterializeFrozenCommands(prepared.exit, names_, work_);
        output.insert(output.end(), exit.begin(), exit.end());
      };
      for (const auto& phase : phases) emit(phase);
      return SeqStmts::Flatten(std::move(output), plan.loop->span_);
    };
    if (groups.empty()) return emit_group(0);
    StmtPtr result = emit_group(groups.size() - 1);
    const auto& block = block_;
    for (size_t i = groups.size() - 1; i-- > 0;)
      result = std::make_shared<IfStmt>(
          InvocationGroupGuard(block, blocks_, groups[i].intervals, plan.loop->span_), emit_group(i), result,
          std::vector<VarPtr>{}, plan.loop->span_);
    return result;
  }
  StmtPtr WrapForests(const StmtPtr& payload, const ControlForest& before, const ControlForest& after) {
    auto statements = MaterializeFrozenCommands(before, names_, work_);
    const auto tail = MaterializeFrozenCommands(after, names_, work_);
    for (const auto& command : statements) encoding_.Record(command);
    for (const auto& command : tail) encoding_.Record(command);
    statements.push_back(payload);
    statements.insert(statements.end(), tail.begin(), tail.end());
    return std::make_shared<SeqStmts>(statements, payload->span_);
  }
  StmtPtr Wrap(const StmtPtr& payload, const PhysicalCuts& cuts) {
    const auto found = schedule_ ? schedule_->cuts.find(&cuts) : decltype(schedule_->cuts)::const_iterator{};
    const auto* selected = schedule_ && found != schedule_->cuts.end() ? &found->second : nullptr;
    return WrapForests(payload, selected ? selected->first : cuts.before,
                       selected ? selected->second : cuts.after);
  }
  StmtPtr VisitStmt_(const ForStmtPtr& loop) override {
    if (regular_) {
      if (auto found = regular_->find(loop.get()); found != regular_->end()) {
        return EmitRegular(found->second);
      }
    }
    std::optional<LoopRange> pushed_range;
    if (loop->kind_ == ForKind::Sequential && loop->iter_args_.empty() && loop->return_vars_.empty()) {
      const auto type = As<ScalarType>(loop->loop_var_->GetType());
      const auto start = As<ConstInt>(loop->start_), stop = As<ConstInt>(loop->stop_),
                 step = As<ConstInt>(loop->step_);
      if (type && type->dtype_ == DataType::INDEX && start && stop && step && step->value_ > 0 &&
          start->value_ < stop->value_) {
        const __int128 count = (__int128(stop->value_) - start->value_ + step->value_ - 1) / step->value_;
        if (count >= 2 && count <= std::numeric_limits<int64_t>::max()) {
          const __int128 last = __int128(start->value_) + (count - 1) * step->value_;
          if (last + step->value_ <= std::numeric_limits<int64_t>::max())
            pushed_range =
                LoopRange{loop->loop_var_, start->value_, step->value_, static_cast<int64_t>(last)};
        }
      }
    }
    if (pushed_range) loop_ranges_.push_back(*pushed_range);
    const auto pop_range = [&]() {
      if (pushed_range) loop_ranges_.pop_back();
    };

    const auto found = boundary_ ? boundary_->find(loop.get()) : BoundarySchedules::const_iterator{};
    if (!boundary_ || found == boundary_->end()) {
      auto visited = IRMutator::VisitStmt_(loop);
      pop_range();
      return visited;
    }
    const auto& plan = found->second;
    auto output = MaterializeFrozenCommands(plan.entry, names_, work_);
    const auto* previous = schedule_;
    schedule_ = &plan;
    auto body = VisitStmt(loop->body_);
    schedule_ = previous;
    pop_range();
    output.push_back(std::make_shared<ForStmt>(
        loop->loop_var_, loop->start_, loop->stop_, loop->step_, loop->iter_args_, body, loop->return_vars_,
        loop->span_, loop->kind_, loop->attrs_, loop->leading_comments_, loop->hardware_loop_policy_));
    auto exit = MaterializeFrozenCommands(plan.exit, names_, work_);
    output.insert(output.end(), exit.begin(), exit.end());
    return SeqStmts::Flatten(std::move(output), loop->span_);
  }
  static const Call* ArmCall(StmtPtr arm) {
    while (auto seq = As<SeqStmts>(arm)) {
      size_t end = seq->stmts_.size();
      if (end > 0) {
        if (const auto yield = As<YieldStmt>(seq->stmts_[end - 1]); yield && yield->value_.empty()) {
          --end;
        }
      }
      if (end == 0) return nullptr;
      for (size_t i = 0; i + 1 < end; ++i) {
        const auto assign = As<AssignStmt>(seq->stmts_[i]);
        if (!assign) return nullptr;
        if (!As<ScalarType>(assign->var_->GetType()) && !IsOp(As<Call>(assign->value_), "buffer.slot")) {
          return nullptr;
        }
      }
      arm = seq->stmts_[end - 1];
    }
    const auto eval = As<EvalStmt>(arm);
    return eval ? As<Call>(eval->expr_).get() : nullptr;
  }
  StmtPtr VisitStmt_(const EvalStmtPtr& statement) override {
    return ApplyCut(statement, As<Call>(statement->expr_));
  }
  StmtPtr VisitStmt_(const AssignStmtPtr& statement) override {
    return ApplyCut(statement, As<Call>(statement->value_));
  }
  StmtPtr ApplyCut(const StmtPtr& statement, const CallPtr& call) {
    const auto found = inventory_.find(call.get());
    return found == inventory_.end() ? statement : Wrap(statement, *found->second);
  }
  StmtPtr VisitStmt_(const IfStmtPtr& statement) override {
    const auto found = inventory_.find(ArmCall(statement->then_body_));
    if (found == inventory_.end() || !statement->else_body_) {
      // A resolved single-arm payload is still a validity-guarded occurrence.
      // Apply its cut inside the arm; only paired matrix initialization macros
      // use the shared command cut around a branch.
      return IRMutator::VisitStmt_(statement);
    }
    const auto other = inventory_.find(ArmCall(*statement->else_body_));
    CHECK(other != inventory_.end() && other->second == found->second)
        << "Invocation initialization alternatives have incompatible command cuts";
    const auto& cuts = *found->second;
    const auto sel_it = schedule_ ? schedule_->cuts.find(&cuts) : decltype(schedule_->cuts)::const_iterator{};
    const auto* selected = schedule_ && sel_it != schedule_->cuts.end() ? &sel_it->second : nullptr;
    ControlForest raw_before = selected ? selected->first : cuts.before;
    const ControlForest& after = selected ? selected->second : cuts.after;
    ControlForest before;
    for (const auto& node : raw_before) FlattenControlSequence(node, before, work_);
    if (!before.empty() && !loop_ranges_.empty() && statement->return_vars_.empty()) {
      for (auto it = loop_ranges_.rbegin(); it != loop_ranges_.rend(); ++it) {
        if (!IsFirstIterationPredicate(statement->condition_, *it)) continue;
        ControlForest moved_reversed;
        while (!before.empty() && !before.back()->guard.IsTautology() && before.back()->alternative.empty() &&
               before.back()->guard.IsFirstIterationOf(it->var, it->start, it->step)) {
          moved_reversed.insert(moved_reversed.end(), before.back()->body.rbegin(),
                                before.back()->body.rend());
          before.pop_back();
        }
        if (!moved_reversed.empty()) {
          ControlForest moved(moved_reversed.rbegin(), moved_reversed.rend());
          auto prefix = MaterializeFrozenCommands(moved, names_, work_);
          prefix.push_back(statement->then_body_);
          auto merged_then = SeqStmts::Flatten(std::move(prefix), statement->then_body_->span_);
          auto rewritten = std::make_shared<IfStmt>(statement->condition_, merged_then, statement->else_body_,
                                                    statement->return_vars_, statement->span_);
          return WrapForests(rewritten, before, after);
        }
        break;
      }
    }
    return WrapForests(statement, before, after);
  }

 public:
  ScheduleMaterializer(const CutInventory& inventory, SyncTokenNames& names, PhysicalSyncRealization& work,
                       FunctionType core, const std::string& target, const SyncSchedulePolicy& policy)
      : inventory_(inventory),
        names_(names),
        work_(work),
        core_(core),
        target_(target),
        policy_(policy),
        encoding_(core, target, policy, work) {}
  ScheduleMaterializer(const CutInventory& inventory, const ExprPtr& block, const PreparedLoops& regular,
                       const BoundarySchedules& boundaries, std::pair<int64_t, int64_t> blocks,
                       PhysicalSyncRealization& work, SyncTokenNames& names, FunctionType core,
                       const std::string& target, const SyncSchedulePolicy& policy)
      : inventory_(inventory),
        names_(names),
        work_(work),
        core_(core),
        target_(target),
        policy_(policy),
        encoding_(core, target, policy, work),
        block_(block),
        regular_(&regular),
        boundary_(&boundaries),
        blocks_(blocks) {}
};

FunctionPtr MaterializeSelectedSchedule(const SelectedSyncSchedule& selected, PhysicalSyncRealization& work,
                                        SyncTokenNames& names, const std::string& target,
                                        const SyncSchedulePolicy& policy) {
  return ScheduleMaterializer(selected.cuts, selected.block, selected.loops, selected.boundaries,
                              selected.blocks, work, names, selected.owner->func_type_, target, policy)
      .VisitFunction(selected.owner);
}

FunctionPtr ApplyDeferredPayloadFlagFolds(const FunctionPtr& function, const std::string& target,
                                          const SyncSchedulePolicy& policy, PhysicalSyncRealization& work) {
  if (policy.defer_payload_flag_folds || work.deferred_payload_flag_folds.empty()) return function;
  const auto candidates = std::exchange(work.deferred_payload_flag_folds, {});
  if (policy.no_clone || work.schedule_payload_growth_debit >= policy.max_extra_payload_sites ||
      work.schedule_control_growth_debit >= policy.max_extra_control_nodes)
    return function;

  class DeferredFolds final : public SyncStatementMutator {
   public:
    DeferredFolds(const FunctionPtr& owner, const std::string& target, const SyncSchedulePolicy& policy,
                  PhysicalSyncRealization& work, const std::vector<std::array<StmtPtr, 4>>& candidates)
        : encoding_(owner->func_type_, target, policy, work) {
      for (const auto& candidate : candidates) roots_.emplace(candidate[0].get(), &candidate);
    }

   protected:
    StmtPtr VisitStmt_(const SeqStmtsPtr& sequence) override {
      // Resolve inner candidates first. Preserve sequence boundaries and
      // occurrence identity when rebuilding ancestors of a selected fold.
      auto body = sequence->stmts_;
      for (auto& statement : body) statement = VisitStmt(statement);
      std::vector<StmtPtr> output;
      for (size_t i = 0; i < body.size();) {
        StmtPtr folded;
        if (i + 3 < body.size()) {
          const auto root = roots_.find(body[i].get());
          if (root != roots_.end() &&
              std::equal(root->second->begin(), root->second->end(), body.begin() + i)) {
            folded = encoding_.Apply(*root->second);
          }
        }
        if (folded) {
          if (output.empty()) output.insert(output.end(), body.begin(), body.begin() + i);
          output.push_back(folded);
          i += 4;
        } else {
          if (!output.empty()) output.push_back(body[i]);
          ++i;
        }
      }
      if (output.empty() && body == sequence->stmts_) return sequence;
      return std::make_shared<SeqStmts>(output.empty() ? std::move(body) : std::move(output),
                                        sequence->span_);
    }

   private:
    PayloadGuardEncoding encoding_;
    std::map<const Stmt*, const std::array<StmtPtr, 4>*> roots_;
  };
  auto body = DeferredFolds(function, target, policy, work, candidates).VisitStmt(function->body_);
  if (body == function->body_) return function;
  auto rewritten = MutableCopy(function);
  rewritten->body_ = std::move(body);
  return rewritten;
}

}  // namespace physical

}  // namespace pypto::ir::sync
