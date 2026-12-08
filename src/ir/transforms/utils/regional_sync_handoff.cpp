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
#include <iterator>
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
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/physical_sync_replay.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/sync_control_flow.h"
#include "src/ir/transforms/utils/sync_coordinate_eval.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"

namespace pypto::ir::sync {
namespace {

using replay::QueryQueues;
using replay::Step;
using replay::StepKind;
using Units = std::vector<std::vector<StmtPtr>>;
using ReassignedIds = std::map<ClosedPrefixCommandSite, int>;
using CandidateBits = std::map<ClosedPrefixCommandSite, uint32_t>;

// Bound construction and each relational query before publishing a change.
// Sequential composition shares a work budget even for nested regions.
constexpr size_t kReplayWorkLimit = 32768;
constexpr size_t kReplayCandidateLimit = 32;
constexpr size_t kReassignmentQueryLimit = 8;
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
  ClosedPrefixCommandSite original_command;
  const IfStmt* original_choice = nullptr;
  uint32_t first_visit_candidates = 0;
  bool may_skip = false;
  bool at_most_one = false;
  std::vector<RegionOp> body;
  std::vector<RegionOp> alternative;
  std::optional<std::vector<RegionOp>> first_body;
};

using Region = std::vector<RegionOp>;

struct RecurringVisitPredicates {
  ForStmtPtr parent;
  ExprPtr first;
  ExprPtr has_next;
};

// Resolve local control when coordinates are concrete. Enclosing loops with
// proved bounds expose a zero-trip edge and a repeated regional transfer.
// An unresolved predicate in such a region contributes both arms; inconsistent
// event paths or a state-space limit conservatively decline the optimization.
class RegionalProgram {
 public:
  RegionalProgram(FunctionType core, const std::string& target, const CandidateBits& bits,
                  const std::map<const ForStmt*, HandoffLoop>& loops,
                  const std::map<const ForStmt*, uint32_t>& visit_candidates,
                  const SyncControlRangeProver* ack_prover = nullptr,
                  const ClosedPrefixCommandOverlay* overlay = nullptr, bool verify_only = false,
                  const RetainedRegionResourceContracts* retained = nullptr,
                  const SyncNativeReservations* reserved = nullptr,
                  const RecurringVisitPredicates* recurrence = nullptr)
      : core_(core),
        target_(target),
        bits_(bits),
        loops_(loops),
        visit_candidates_(visit_candidates),
        ack_prover_(ack_prover),
        overlay_(overlay),
        verify_only_(verify_only),
        retained_(retained),
        reserved_(reserved),
        recurrence_(recurrence) {}

  bool Build(const SeqStmtsPtr& body) {
    if (!body || body->stmts_.empty()) return false;
    const auto terminal = As<ReturnStmt>(body->stmts_.back());
    if (!terminal || !std::all_of(terminal->value_.begin(), terminal->value_.end(),
                                  [&](const ExprPtr& value) { return PlainExpression(value); })) {
      return false;
    }
    for (size_t i = 0; i + 1 < body->stmts_.size(); ++i) {
      ReadOrBoundary(body->stmts_[i], region, 0);
      if (verify_only_ && has_opaque) {
        return false;
      }
    }
    for (const auto& bank : native_banks_) {
      if (explicit_banks_.count(bank)) return false;
    }
    return work_ < kReplayWorkLimit && (!recurrence_ || replayed_parent_);
  }

  Region region;
  uint32_t hidden_candidates = 0;
  bool has_opaque = false;

  std::set<ClosedPrefixCommandSite> InspectedCommands() const {
    std::set<ClosedPrefixCommandSite> commands;
    const auto collect = [&](const auto& visit, const Region& scope) -> void {
      for (const auto& op : scope) {
        if (op.candidate && op.original_command.cut) {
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
  const CandidateBits& bits_;
  const std::map<const ForStmt*, HandoffLoop>& loops_;
  const std::map<const ForStmt*, uint32_t>& visit_candidates_;
  const SyncControlRangeProver* ack_prover_;
  const ClosedPrefixCommandOverlay* overlay_;
  bool verify_only_;
  const RetainedRegionResourceContracts* retained_;
  const SyncNativeReservations* reserved_;
  const RecurringVisitPredicates* recurrence_;
  std::optional<std::pair<bool, bool>> visit_predicates_;
  bool replayed_parent_ = false;
  using Bank = std::pair<SyncDirection, int>;
  std::set<Bank> native_banks_, explicit_banks_;

  // In an event-only query an instruction's scratch bytes have no command
  // lifetime. Its private signals can be omitted only when every fixed bank
  // is reserved against recoloring and absent from the explicit command tape.
  // With a materialized owner the entire explicit tape is visible, so collect
  // its fixed native banks directly and compare them with all explicit flags.
  bool InspectMaterializedBanks() const { return verify_only_ && !overlay_; }

  bool HasReservedSignals(const backend::BufferSyncImplementation& impl) {
    const auto claims = impl.Claims();
    if (!reserved_ && !InspectMaterializedBanks()) return claims.empty() && impl.ImplicitEffects().empty();
    for (const auto& claim : claims) {
      if (claim.pool.kind != pypto::sync::ResourceKind::PipelineEvent ||
          claim.source != pypto::sync::IsaIdSource::Fixed || claim.ids.empty())
        return false;
      const SyncDirection direction{claim.pool.src, claim.pool.dst};
      for (const auto id : claim.ids) {
        if (reserved_) {
          const auto allowed = reserved_->find(direction);
          if (allowed == reserved_->end() || !allowed->second.count(id)) return false;
        }
        native_banks_.emplace(direction, id);
      }
    }
    return true;
  }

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
    explicit HiddenCommands(const CandidateBits& bits) : bits_(bits) {}

    uint32_t found = 0;

    void VisitStmt(const StmtPtr& statement) override {
      for (auto bit = bits_.lower_bound({statement.get(), 0});
           bit != bits_.end() && bit->first.cut == statement.get(); ++bit) {
        found |= bit->second;
      }
      IRVisitor::VisitStmt(statement);
    }

   protected:
    void VisitExpr(const ExprPtr&) override {}

   private:
    const CandidateBits& bits_;
  };

  struct ThresholdAssumption {
    VarPtr bound;
    int64_t threshold;
    bool above;
  };
  std::optional<ThresholdAssumption> threshold_assumption_;

  // Preserve a repeated decision on an invariant SSA bound within this
  // sequence. Both possible values enter the join. Data-dependent guards
  // outside this single threshold remain nondeterministic.
  static std::optional<ThresholdAssumption> Threshold(const ExprPtr& condition) {
    const auto cmp = As<BinaryExpr>(condition);
    if (!cmp || (!As<Lt>(condition) && !As<Gt>(condition))) return {};
    const bool less = static_cast<bool>(As<Lt>(condition));
    const auto bound = As<Var>(less ? cmp->right_ : cmp->left_);
    const auto threshold = As<ConstInt>(less ? cmp->left_ : cmp->right_);
    if (!bound || GetScalarDtype(bound) != DataType::INDEX || !threshold ||
        threshold->dtype() != DataType::INDEX)
      return {};
    return ThresholdAssumption{bound, threshold->value_, true};
  }

  bool ReadThresholdSuffix(const std::vector<StmtPtr>& stmts, size_t begin, Region& region, size_t depth) {
    if (!reserved_ || threshold_assumption_) return false;
    const auto guard = As<IfStmt>(stmts[begin]);
    const auto split = guard ? Threshold(guard->condition_) : std::nullopt;
    if (!split) return false;
    // Limit the discovery scan. Avoid doubling the proof unless at least
    // two commands or payload regions reuse this decision.
    const auto matches = [&](const StmtPtr& stmt) {
      const auto branch = As<IfStmt>(stmt);
      const auto other = branch ? Threshold(branch->condition_) : std::nullopt;
      return other && other->threshold == split->threshold && other->bound == split->bound;
    };
    if (std::none_of(stmts.begin() + begin + 1, stmts.begin() + std::min(stmts.size(), begin + 32), matches))
      return false;
    class Definitions : public var_collectors::VarDefUseCollector {
     public:
      explicit Definitions(size_t& work) : work_(work) {}
      void VisitStmt(const StmtPtr& stmt) override {
        if (depth_ == kReplayDepthLimit || work_ >= kReplayWorkLimit) {
          exhausted = true;
          return;
        }
        ++depth_;
        ++work_;
        var_collectors::VarDefUseCollector::VisitStmt(stmt);
        --depth_;
      }
      bool exhausted = false;

     private:
      void VisitExpr(const ExprPtr&) override {}
      size_t& work_;
      size_t depth_ = 0;
    } defs(work_);
    for (size_t i = begin; i < stmts.size() && !defs.exhausted; ++i) defs.VisitStmt(stmts[i]);
    if (defs.exhausted) return false;
    if (defs.var_defs.count(split->bound.get())) return false;
    RegionOp choice;
    choice.kind = RegionOp::Kind::Choice;
    const auto incoming = coordinate_changes_.size();
    for (const bool above : {true, false}) {
      threshold_assumption_ = *split;
      threshold_assumption_->above = above;
      auto& arm = above ? choice.body : choice.alternative;
      for (size_t i = begin; i < stmts.size() && work_ < kReplayWorkLimit; ++i)
        ReadOrBoundary(stmts[i], arm, depth);
      Restore(incoming);
      threshold_assumption_.reset();
    }
    for (const auto* variable : defs.var_defs) Bind(variable, nullptr);
    region.push_back(std::move(choice));
    return true;
  }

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
    if (!bits_.empty()) {
      HiddenCommands hidden(bits_);
      hidden.VisitStmt(statement);
      hidden_candidates |= hidden.found;
    }
    has_opaque = true;
    region.resize(previous_size);
    Restore(previous_bindings);
    RegionOp boundary;
    boundary.kind = RegionOp::Kind::Opaque;
    region.push_back(std::move(boundary));
  }

  bool Read(const StmtPtr& stmt, Region& region, size_t depth = 0) {
    if (++work_ > kReplayWorkLimit || depth == kReplayDepthLimit) return false;
    if (overlay_) {
      if (const auto commands = overlay_->find(stmt.get()); commands != overlay_->end()) {
        for (size_t slot = 0; slot < commands->second.size(); ++slot) {
          AppendCommand(commands->second[slot], {stmt.get(), slot}, region);
        }
        return true;
      }
    }
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (size_t i = 0; i < seq->stmts_.size(); ++i) {
        if (work_ >= kReplayWorkLimit) {
          return false;
        }
        if (ReadThresholdSuffix(seq->stmts_, i, region, depth + 1)) break;
        ReadOrBoundary(seq->stmts_[i], region, depth + 1);
      }
      return true;
    }
    if (const auto loop = As<ForStmt>(stmt)) return ReadLoop(loop, region, depth + 1);
    if (const auto branch = As<IfStmt>(stmt)) return ReadBranch(branch, region, depth + 1);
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

  bool ReadBody(const ControlFlowBodyPtr& body, Region& region, size_t depth) {
    if (!Read(body->stmts_, region, depth)) return false;
    return body->yield_values_.empty() ||
           (ack_prover_ && std::all_of(body->yield_values_.begin(), body->yield_values_.end(),
                                       [&](const ExprPtr& value) { return PlainExpression(value); }));
  }

  bool ReadBranch(const IfStmtPtr& branch, Region& region, size_t depth) {
    // Result values remain unknown after the branch. The event-only proof
    // can still inspect both control paths and all their commands.
    if ((!ack_prover_ && !branch->return_vars_.empty()) || !PlainExpression(branch->condition_)) return false;
    const auto incoming = coordinate_changes_.size();
    if (const auto result = As<ConstBool>(Evaluate(branch->condition_))) {
      const auto supported =
          ReadBody(result->value_ ? branch->then_body_ : branch->else_body_, region, depth);
      Restore(incoming);
      return supported;
    }
    RegionOp choice;
    choice.kind = RegionOp::Kind::Choice;
    choice.original_choice = branch.get();
    if (!ReadBody(branch->then_body_, choice.body, depth)) return false;
    Restore(incoming);
    if (!ReadBody(branch->else_body_, choice.alternative, depth)) return false;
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
      if (visit_predicates_) {
        if (value == recurrence_->first || value == recurrence_->has_next) {
          return std::make_shared<ConstBool>(
              value == recurrence_->first ? visit_predicates_->first : visit_predicates_->second,
              value->span_);
        }
        if (const auto neg = As<Not>(value)) {
          if (const auto result = As<ConstBool>(self(self, neg->operand_, depth + 1)))
            return std::make_shared<ConstBool>(!result->value_, value->span_);
        }
      }
      if (threshold_assumption_) {
        if (const auto neg = As<Not>(value)) {
          if (const auto result = As<ConstBool>(self(self, neg->operand_, depth + 1)))
            return std::make_shared<ConstBool>(!result->value_, value->span_);
        }
        const auto cmp = As<BinaryExpr>(value);
        const bool less = static_cast<bool>(As<Lt>(value));
        if (cmp && (less || As<Gt>(value)) &&
            (less ? cmp->right_ : cmp->left_) == threshold_assumption_->bound) {
          const auto lhs = As<ConstInt>(self(self, less ? cmp->left_ : cmp->right_, depth + 1));
          if (lhs && (threshold_assumption_->above ? lhs->value_ <= threshold_assumption_->threshold
                                                   : lhs->value_ >= threshold_assumption_->threshold)) {
            return std::make_shared<ConstBool>(threshold_assumption_->above, value->span_);
          }
        }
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
    if (recurrence_ && loop == recurrence_->parent) return ReadRecurringParent(loop, region, body_depth);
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
      return ReadRepeatedLoop(loop, region, body_depth, start, 0, !ack_prover_->IsPositiveTrip(loop.get()),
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

  // Include zero visits, one visit, and first/middle*/last. Each body is
  // bounded independently. The repeat keeps the actual outstanding events
  // across every backedge, including the one entering the last visit.
  bool ReadRecurringParent(const ForStmtPtr& loop, Region& region, size_t depth) {
    if (replayed_parent_ || visit_predicates_) return false;
    replayed_parent_ = true;
    const auto before = work_;
    size_t maximum_work = before;
    const auto read = [&](Region& target, bool first, bool has_next) {
      const auto incoming = coordinate_changes_.size();
      work_ = before;
      visit_predicates_.emplace(first, has_next);
      const bool supported = ReadBody(loop->body_, target, depth) && work_ < kReplayWorkLimit;
      maximum_work = std::max(maximum_work, work_);
      Restore(incoming);
      visit_predicates_.reset();
      return supported;
    };
    RegionOp positive, multiple, middle;
    positive.kind = multiple.kind = RegionOp::Kind::Choice;
    middle.kind = RegionOp::Kind::Repeat;
    middle.may_skip = true;
    if (!read(multiple.alternative, true, false) || !read(multiple.body, true, true) ||
        !read(middle.body, false, true))
      return false;
    multiple.body.push_back(std::move(middle));
    if (!read(multiple.body, false, false)) return false;
    positive.body.push_back(std::move(multiple));
    region.push_back(std::move(positive));
    work_ = maximum_work;
    return true;
  }

  bool ReadConcreteLoop(const ForStmtPtr& loop, Region& region, size_t depth, int64_t start, int64_t step,
                        size_t count) {
    const auto incoming = coordinate_changes_.size();
    auto iv = start;
    for (size_t i = 0; i < count; ++i, iv += step) {
      Bind(loop->loop_var_.get(), arith::MakeConstInt(iv, DataType::INDEX));
      if (!ReadBody(loop->body_, region, depth)) return false;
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
      const bool supported = ReadBody(loop->body_, target, depth);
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
        if (static_cast<size_t>(pipe) >= kPipeCount ||
            ((!verify_only_ || InspectMaterializedBanks()) && !HasReservedSignals(impl)))
          return false;
        qualified = Step{StepKind::Payload, {pipe, pipe}};
      }
      found = calls_.emplace(call.get(), qualified).first;
    }
    if (found->second && (!ack_prover_ || found->second->kind != StepKind::Payload)) {
      if (retained_ && !retained_->Allows(stmt.get(), *found->second)) {
        return false;
      }
      AppendCommand(*found->second, {stmt.get(), 0}, region);
    }
    return true;
  }

  void AppendCommand(const Step& step, ClosedPrefixCommandSite site, Region& region) {
    if ((reserved_ || InspectMaterializedBanks()) &&
        (step.kind == StepKind::Set || step.kind == StepKind::Wait)) {
      explicit_banks_.emplace(step.direction, step.id);
    }
    const auto candidate = bits_.find(site);
    RegionOp command;
    command.step = step;
    command.candidate = candidate == bits_.end() ? 0 : candidate->second;
    if (command.candidate || ack_prover_) {
      command.original_command = site;
    }
    region.push_back(std::move(command));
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
  RegionalProof(uint32_t removed, uint32_t removed_on_first_visit, const IfStmt* taken = nullptr)
      : removed_(removed), removed_on_first_visit_(removed_on_first_visit), taken_(taken) {}
  RegionalProof(uint32_t removed, const ReassignedIds& reassigned)
      : removed_(removed), removed_on_first_visit_(0), reassigned_(&reassigned) {}
  explicit RegionalProof(const std::map<ClosedPrefixCommandSite, size_t>& original_pairs)
      : removed_(0), removed_on_first_visit_(0), original_pairs_(&original_pairs) {}

  bool Accepts(const Region& program, bool scalar_serial) {
    States exits{{QueryQueues(scalar_serial, reassigned_ != nullptr),
                  QueryQueues(scalar_serial, reassigned_ != nullptr)}};
    return Transfer(program, exits, 0) && std::all_of(exits.begin(), exits.end(), [](const auto& state) {
             return state.opaque || (state.baseline.AllConsumed() && state.candidate.AllConsumed());
           });
  }

 private:
  uint32_t removed_, removed_on_first_visit_;
  const IfStmt* taken_ = nullptr;
  const ReassignedIds* reassigned_ = nullptr;
  const std::map<ClosedPrefixCommandSite, size_t>* original_pairs_ = nullptr;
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
    auto replacement = step;
    size_t pair = 0;
    if (original_pairs_ && (step.kind == StepKind::Set || step.kind == StepKind::Wait)) {
      const auto found = original_pairs_->find(op.original_command);
      if (found == original_pairs_->end()) {
        return false;
      }
      pair = found->second;
    }
    if (reassigned_) {
      if (const auto id = reassigned_->find(op.original_command); id != reassigned_->end()) {
        replacement.id = id->second;
      }
    }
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
      // A recolored bank must still deliver the exact dynamic publication
      // at each kept wait. The induced graph can then only lose ACK edges.
      if (reassigned_ && step.kind == StepKind::Wait && !(removed & op.candidate) &&
          state.baseline.PublicationCut(step) != state.candidate.PublicationCut(replacement)) {
        return false;
      }
      if (!state.baseline.Apply(step, nullptr, 0, nullptr, 0, pair)) return false;
      if (removed & op.candidate) {
        state.candidate.Skip();
      } else if (!state.candidate.Apply(replacement, nullptr, 0, nullptr, 0, pair)) {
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
        // The transfer owns pending. Normalize each reaching state here so
        // both the exit copy and the next iteration see the same bank ranks.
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
    if (taken_ && choice.original_choice == taken_) return Transfer(choice.body, states, first_visits);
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
  using Replacements = std::map<const Stmt*, StmtPtr>;

  RemoveHandoffCommands(const CandidateBits& bits, uint32_t removed,
                        const std::map<const Stmt*, const ForStmt*>& guarded,
                        const Replacements* replacements = nullptr)
      : bits_(bits), removed_(removed), guarded_(guarded), replacements_(replacements) {}

  size_t RemovedSites() const { return removed_sites_; }
  size_t ReassignedSites() const { return reassigned_sites_; }
  size_t GuardedSites() const { return guarded_sites_; }
  size_t GuardNodes() const { return guards_ * kFirstVisitGuardNodes + exit_guard_nodes_; }
  // Commands are dropped on the proved exit only. Keep their original order
  // and literal bank assignments when that exit was skipped.
  void GuardOnSkippedExit(uint32_t mask, const ExprPtr& condition, size_t nodes) {
    exit_mask_ = mask;
    skipped_exit_ = MakeNot(condition, condition->span_);
    exit_guard_size_ = nodes + 3;  // if, sequence, negation
  }
  std::map<const ForStmt*, const ForStmt*> rewritten_loops;

 protected:
  StmtPtr VisitStmt_(const EvalStmtPtr& statement) override {
    if (replacements_) {
      if (const auto found = replacements_->find(statement.get()); found != replacements_->end()) {
        ++reassigned_sites_;
        return found->second;
      }
    }
    return statement;
  }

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
      if (exit_mask_) {
        std::vector<StmtPtr> specialized;
        for (size_t i = 0; i < recurring.size();) {
          if (!(bits_.at({recurring[i].get(), 0}) & exit_mask_)) {
            specialized.push_back(recurring[i++]);
            continue;
          }
          const size_t begin = i++;
          while (i < recurring.size() && (bits_.at({recurring[i].get(), 0}) & exit_mask_)) ++i;
          std::vector<StmtPtr> skipped(recurring.begin() + begin, recurring.begin() + i);
          specialized.push_back(
              MakeResultlessIf(skipped_exit_, SeqStmts::Flatten(skipped, span), std::nullopt, span));
          exit_guard_nodes_ += exit_guard_size_;
        }
        recurring = std::move(specialized);
      }
      const auto guard = MakeNe(guarded_parent->loop_var_, guarded_parent->start_, span);
      preserved.push_back(MakeResultlessIf(guard, std::make_shared<SeqStmts>(std::move(recurring), span),
                                           std::nullopt, span));
      recurring.clear();
      ++guards_;
    };
    for (const auto& stmt : sequence->stmts_) {
      const auto bit = bits_.find({stmt.get(), 0});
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
  const CandidateBits& bits_;
  uint32_t removed_;
  const std::map<const Stmt*, const ForStmt*>& guarded_;
  const Replacements* replacements_;
  size_t removed_sites_ = 0;
  size_t reassigned_sites_ = 0;
  size_t guarded_sites_ = 0;
  size_t guards_ = 0;
  uint32_t exit_mask_ = 0;
  ExprPtr skipped_exit_;
  size_t exit_guard_nodes_ = 0, exit_guard_size_ = 0;
};

struct InvariantExit {
  const IfStmt* branch;
  uint32_t recurring_candidates;
  size_t predicate_nodes;
};

// Reusing the exit condition at the next entry requires the same truth value
// on every visit, including the first. Only invocation-ready definitions
// dominating a top-level repeated region may contribute to that condition.
std::optional<InvariantExit> FindInvariantExit(const FunctionPtr& function, const SeqStmtsPtr& body,
                                               const std::map<const ForStmt*, HandoffLoop>& loops,
                                               const std::map<const ForStmt*, uint32_t>& visit_candidates,
                                               uint32_t first_only) {
  constexpr size_t kPredicateBudget = 16;
  std::set<const Var*> ready;
  for (const auto& param : function->params_) ready.insert(param.get());
  for (const auto& stmt : body->stmts_) {
    size_t remaining = kPredicateBudget;
    if (const auto assign = As<AssignStmt>(stmt)) {
      if (IsReadySyncPredicate(assign->value_, ready, remaining, true)) ready.insert(assign->var_.get());
      continue;
    }
    const auto loop = As<ForStmt>(stmt);
    if (!loop) continue;
    const auto fact = loops.find(loop.get());
    if (fact == loops.end()) continue;
    const auto phases = visit_candidates.find(fact->second.original);
    if (phases == visit_candidates.end()) continue;
    const auto local = phases->second & first_only;
    const auto& body = loop->body_->stmts_->stmts_;
    if (!local || body.empty()) continue;
    const auto exit = As<IfStmt>(body.back());
    if (!exit || !IsReadySyncPredicate(exit->condition_, ready, remaining)) continue;
    return InvariantExit{exit.get(), local, kPredicateBudget - remaining};
  }
  return std::nullopt;
}

struct ForwardPair {
  ClosedPrefixSitePair sites;
  Step publication;
};

struct Reassignment {
  ReassignedIds ids;
  std::vector<SyncAllocationAttemptReceipt> receipts;
};

Reassignment TryReassignForAckRemoval(const FunctionPtr& function, const std::string& target,
                                      const std::vector<ForwardPair>& pairs,
                                      const std::vector<std::optional<Step>>& acknowledgments,
                                      SyncNativeReservations unavailable,
                                      const std::optional<std::vector<int>>& restricted_ids,
                                      uint32_t eligible, const Region& region, bool scalar_serial,
                                      uint32_t& removed) {
  std::map<SyncDirection, std::vector<const ForwardPair*>> pairs_by_direction;
  std::map<std::pair<SyncDirection, int>, size_t> bank_uses;
  for (const auto& pair : pairs) {
    const auto& set = pair.publication;
    pairs_by_direction[set.direction].push_back(&pair);
    ++bank_uses[{set.direction, set.id}];
  }

  Reassignment selected;
  size_t remaining_queries = kReassignmentQueryLimit;
  for (size_t i = 0; i < std::min(acknowledgments.size(), kReplayCandidateLimit) && remaining_queries; ++i) {
    const auto bit = uint32_t{1} << i;
    if (!(eligible & ~removed & bit)) continue;
    const auto& ack = acknowledgments[i];
    if (!ack || ack->kind != StepKind::Set) continue;
    const SyncDirection direction{ack->direction.second, ack->direction.first};
    const auto pairs = pairs_by_direction.find(direction);
    if (pairs == pairs_by_direction.end()) continue;
    // Any free ID has the same replay behavior. The target/user palette
    // order supplies a deterministic representative.
    const auto free = SyncEligibleIds(function, target, direction, restricted_ids, unavailable);
    if (free.empty()) continue;
    const auto id = free.front();
    for (const auto* pair : pairs->second) {
      const auto& [set, wait] = pair->sites;
      const auto old_id = pair->publication.id;
      // Moving all visits of the only site on a bank cannot break its
      // self-recurrence. Try splitting banks shared by different sites.
      if (bank_uses.at({direction, old_id}) < 2 || selected.ids.count(set)) continue;
      auto trial = selected.ids;
      trial.emplace(set, id);
      trial.emplace(wait, id);
      --remaining_queries;
      if (RegionalProof(removed | bit, trial).Accepts(region, scalar_serial)) {
        removed |= bit;
        unavailable[direction].insert(id);
        --bank_uses.at({direction, old_id});
        selected.ids = std::move(trial);
        selected.receipts.push_back(
            {direction.first, direction.second, "closed_prefix_rearm_alternative",
             "Reassigned " + std::to_string(old_id) + " to free ID " + std::to_string(id)});
        break;
      }
      if (!remaining_queries) break;
    }
  }
  return selected;
}

ClosedPrefixAckSelection SelectAckEdits(
    const FunctionPtr& function, const std::string& target, const SyncControlRangeProver& prover,
    const std::vector<ClosedPrefixSitePair>& acks, const std::vector<ForwardPair>& forward_pairs,
    const std::vector<std::optional<Step>>& publications, const SyncNativeReservations& unavailable_ids,
    const std::optional<std::vector<int>>& restricted_ids, const ClosedPrefixCommandOverlay* overlay,
    const RetainedRegionResourceContracts* retained = nullptr) {
  if (acks.empty()) return {};
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  if (!contract.set_completes_source_prefix || !contract.wait_consumes_before_advance) return {};
  const auto body = As<SeqStmts>(function->body_);
  if (!body) return {};

  CandidateBits bits;
  const auto count = std::min(acks.size(), kReplayCandidateLimit);
  for (size_t i = 0; i < count; ++i) {
    for (const auto& site : acks[i]) {
      if (!bits.emplace(site, uint32_t{1} << i).second) return {};
    }
  }
  const std::map<const ForStmt*, HandoffLoop> no_loops;
  const std::map<const ForStmt*, uint32_t> no_visit_candidates;
  RegionalProgram program(function->func_type_, target, bits, no_loops, no_visit_candidates, &prover, overlay,
                          false, retained, &unavailable_ids);
  if (!program.Build(body) || program.has_opaque) return {};

  uint32_t eligible = 0;
  const auto inspected = program.InspectedCommands();
  for (size_t i = 0; i < count; ++i) {
    if (inspected.count(acks[i][0]) && inspected.count(acks[i][1])) {
      eligible |= uint32_t{1} << i;
    }
  }
  if (!eligible) return {};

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
  auto reassigned = removed == eligible
                        ? Reassignment{}
                        : TryReassignForAckRemoval(function, target, forward_pairs, publications,
                                                   unavailable_ids, restricted_ids, eligible, program.region,
                                                   contract.scalar_prefix_serialized, removed);
  ClosedPrefixAckSelection selected;
  selected.reassigned = std::move(reassigned.ids);
  selected.receipts = std::move(reassigned.receipts);
  for (size_t i = 0; i < count; ++i) {
    if (removed & (uint32_t{1} << i)) {
      selected.removed.push_back(acks[i]);
    }
  }
  return selected;
}

RemoveHandoffCommands::Replacements RebindFlags(const ClosedPrefixEventAlternatives& alternatives,
                                                const ReassignedIds& ids) {
  RemoveHandoffCommands::Replacements replacements;
  if (ids.empty()) return replacements;
  for (const auto& pair : alternatives.forward_pairs) {
    for (const auto& statement : pair) {
      const auto id = ids.find({statement.get(), 0});
      if (id == ids.end()) continue;
      const auto call = EvalCall(statement);
      auto kwargs = call->kwargs_;
      for (auto& [name, value] : kwargs) {
        if (name == "event_id") {
          value = id->second;
          break;
        }
      }
      auto replacement = OpRegistry::GetInstance().Create(call->op_->name_, call->args_, kwargs, call->span_);
      replacements.emplace(statement.get(),
                           std::make_shared<EvalStmt>(std::move(replacement), statement->span_));
    }
  }
  return replacements;
}

ForStmtPtr DirectRecurrenceLoop(const SeqStmtsPtr& body, const ForStmtPtr& original) {
  ForStmtPtr found;
  for (const auto& statement : body->stmts_) {
    const auto loop = As<ForStmt>(statement);
    if (!loop || loop->loop_var_ != original->loop_var_) {
      continue;
    }
    if (found || loop->kind_ != ForKind::Sequential ||
        loop->hardware_loop_policy_ != HardwareLoopPolicy::Auto || loop->start_ != original->start_ ||
        loop->step_ != original->step_ || loop->stop_ != original->stop_) {
      return nullptr;
    }
    found = loop;
  }
  return found;
}

struct RecurrenceAnchor {
  StmtPtr statement;
  ExprPtr condition;
  SeqStmtsPtr scope;
  struct Coordinate {
    VarPtr iv;
    LiteralIndexLoop loop;
    int64_t ordinal;
  };
  std::vector<Coordinate> coordinates;
};

std::optional<RecurrenceAnchor> BindRecurrenceAnchor(const ForStmtPtr& child,
                                                     const SyncRetainedEventEndpoint& endpoint,
                                                     ExprPtr active) {
  const auto& frames = endpoint.visits;
  if (frames.empty() || frames.front().first->loop_var_ != child->loop_var_) {
    return {};
  }
  auto scope = child;
  std::vector<RecurrenceAnchor::Coordinate> coordinates;
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto& [original, ordinal] = frames[i];
    if (i != 0) {
      scope = DirectRecurrenceLoop(scope->body_->stmts_, original);
    }
    if (!scope) {
      return {};
    }
    const auto trip = LiteralIndexLoop::From(scope.get(), std::numeric_limits<int64_t>::max());
    if (!trip || ordinal < 0 || ordinal >= trip->count) {
      return {};
    }
    const auto& span = scope->span_;
    active = MakeAnd(active, MakeEq(scope->loop_var_, trip->At(ordinal, span), span), span);
    coordinates.push_back({scope->loop_var_, *trip, ordinal});
  }
  StmtPtr found;
  for (const auto& statement : scope->body_->stmts_->stmts_) {
    const auto assign = As<AssignStmt>(statement);
    const auto operation = assign ? As<Call>(assign->value_) : EvalCall(statement);
    if (operation == endpoint.operation) {
      if (found) {
        return {};
      }
      found = statement;
    }
  }
  if (!found) {
    return {};
  }
  return RecurrenceAnchor{found, std::move(active), scope->body_->stmts_, std::move(coordinates)};
}

struct RecurrenceFlag {
  RecurrenceAnchor anchor;
  ExprPtr parent_active;
  Step command;
  StmtPtr guarded;
};

bool IsRecurrenceCoordinate(const ExprPtr& expression, size_t& remaining, size_t depth) {
  if (!expression || !remaining || depth == kReplayDepthLimit || !IsCoordinateScalar(expression)) {
    return false;
  }
  --remaining;
  if (As<Var>(expression) || As<ConstInt>(expression) || As<ConstBool>(expression)) {
    return true;
  }
  if (const auto negation = As<Not>(expression)) {
    return IsRecurrenceCoordinate(negation->operand_, remaining, depth + 1);
  }
  const auto binary = As<BinaryExpr>(expression);
  return binary && physical::IsCommandCoordinateBinary(expression) &&
         IsRecurrenceCoordinate(binary->left_, remaining, depth + 1) &&
         IsRecurrenceCoordinate(binary->right_, remaining, depth + 1);
}

// Look only inside the contiguous command gap at this payload. Pure scalar
// bindings may feed its guards. Payloads and control with results end the gap.
bool IsRecurrenceCommandTree(const StmtPtr& statement, FunctionType core, size_t& remaining,
                             size_t depth = 0) {
  if (!remaining || depth == kReplayDepthLimit) {
    return false;
  }
  --remaining;
  if (const auto sequence = As<SeqStmts>(statement)) {
    return std::all_of(sequence->stmts_.begin(), sequence->stmts_.end(), [&](const auto& child) {
      return IsRecurrenceCommandTree(child, core, remaining, depth + 1);
    });
  }
  if (const auto branch = As<IfStmt>(statement)) {
    return branch->return_vars_.empty() &&
           IsRecurrenceCommandTree(branch->then_body_->stmts_, core, remaining, depth + 1) &&
           (!branch->HasElse() ||
            IsRecurrenceCommandTree(branch->else_body_->stmts_, core, remaining, depth + 1));
  }
  if (const auto assignment = As<AssignStmt>(statement)) {
    return IsCoordinateScalar(assignment->var_) &&
           IsRecurrenceCoordinate(assignment->value_, remaining, depth + 1);
  }
  return ReadCommand(EvalCall(statement), core).has_value();
}

std::vector<StmtPtr> RecurrenceCommandGap(const RecurrenceFlag& flag, FunctionType core) {
  constexpr size_t kGapNodeLimit = 128;
  size_t work = kGapNodeLimit;
  const auto& statements = flag.anchor.scope->stmts_;
  const auto anchor = std::find(statements.begin(), statements.end(), flag.anchor.statement);
  if (anchor == statements.end()) {
    return {};
  }
  auto begin = anchor, end = anchor;
  if (flag.command.kind == StepKind::Set) {
    begin = ++end;
    while (end != statements.end() && IsRecurrenceCommandTree(*end, core, work)) {
      ++end;
    }
  } else {
    while (begin != statements.begin() && IsRecurrenceCommandTree(*std::prev(begin), core, work)) {
      --begin;
    }
  }
  return work ? std::vector<StmtPtr>(begin, end) : std::vector<StmtPtr>{};
}

class RecurrenceGuardEvaluator {
 public:
  RecurrenceGuardEvaluator(ExprPtr active, size_t& work) : active_(std::move(active)), work_(work) {}

  std::map<const Var*, ExprPtr> coordinates;

  ConstBoolPtr Predicate(const ExprPtr& expression) { return As<ConstBool>(Evaluate(expression, 0)); }

  size_t Checkpoint() const { return bindings_.size(); }

  void Restore(size_t checkpoint) {
    while (bindings_.size() > checkpoint) {
      const auto* variable = bindings_.back();
      coordinates.erase(variable);
      bindings_.pop_back();
    }
  }

  std::optional<int64_t> Bind(const AssignStmtPtr& statement) {
    const auto folded = Evaluate(statement->value_, 0);
    const auto integer = As<ConstInt>(folded);
    const auto boolean = As<ConstBool>(folded);
    if ((!integer && !boolean) || GetScalarDtype(statement->var_) != GetScalarDtype(folded) ||
        !coordinates.emplace(statement->var_.get(), folded).second) {
      return {};
    }
    bindings_.push_back(statement->var_.get());
    return integer ? integer->value_ : static_cast<int64_t>(boolean->value_);
  }

 private:
  ExprPtr active_;
  size_t& work_;
  std::vector<const Var*> bindings_;

  ExprPtr Evaluate(const ExprPtr& expression, size_t depth) {
    if (!work_ || depth == kReplayDepthLimit) {
      return nullptr;
    }
    --work_;
    if (expression == active_) {
      return std::make_shared<ConstBool>(true, expression->span_);
    }
    if (const auto negate = As<Not>(expression)) {
      const auto value = As<ConstBool>(Evaluate(negate->operand_, depth + 1));
      return value ? std::make_shared<ConstBool>(!value->value_, expression->span_) : nullptr;
    }
    return FoldCoordinate(expression, [&](const ExprPtr& operand) -> ExprPtr {
      if (const auto var = As<Var>(operand)) {
        const auto found = coordinates.find(var.get());
        return found != coordinates.end() ? found->second : nullptr;
      }
      return Evaluate(operand, depth + 1);
    });
  }
};

// Return the unique old guard which can be opened to reach the flag at this
// exact point. The gap comparison still decides whether changing it is legal.
IfStmtPtr RecurrenceClippedGuard(const std::vector<StmtPtr>& gap, const RecurrenceFlag& flag,
                                 FunctionType core, size_t& work) {
  RecurrenceGuardEvaluator evaluator(flag.parent_active, work);
  for (const auto& [iv, loop, ordinal] : flag.anchor.coordinates) {
    evaluator.coordinates.emplace(iv.get(), loop.At(ordinal, iv->span_));
  }
  IfStmtPtr found;
  size_t matches = 0;
  const auto visit = [&](auto&& self, const StmtPtr& statement, IfStmtPtr disabled, bool valid) -> bool {
    if (const auto sequence = As<SeqStmts>(statement)) {
      for (const auto& child : sequence->stmts_) {
        valid = self(self, child, disabled, valid);
      }
    } else if (const auto branch = As<IfStmt>(statement)) {
      const auto known = evaluator.Predicate(branch->condition_);
      const bool taken = known && known->value_;
      const auto checkpoint = evaluator.Checkpoint();
      self(self, branch->then_body_->stmts_, taken ? disabled : branch,
           valid && known && (taken || (!disabled && !branch->HasElse())));
      evaluator.Restore(checkpoint);
      if (branch->HasElse()) {
        self(self, branch->else_body_->stmts_, disabled, valid && known && !taken);
        evaluator.Restore(checkpoint);
      }
    } else if (const auto assignment = As<AssignStmt>(statement)) {
      return valid && evaluator.Bind(assignment).has_value();
    } else if (ReadCommand(EvalCall(statement), core) == flag.command) {
      ++matches;
      if (valid) {
        found = std::move(disabled);
      }
    }
    return valid;
  };
  bool valid = true;
  for (const auto& statement : gap) {
    valid = visit(visit, statement, nullptr, valid);
  }
  return matches == 1 ? found : nullptr;
}

class ExtendRecurrenceGuard : public SyncStatementMutator {
 public:
  explicit ExtendRecurrenceGuard(const std::map<const IfStmt*, ExprPtr>& additions) : additions_(additions) {}

 protected:
  StmtPtr VisitStmt_(const IfStmtPtr& branch) override {
    const auto found = additions_.find(branch.get());
    if (found == additions_.end()) {
      return SyncStatementMutator::VisitStmt_(branch);
    }
    return std::make_shared<IfStmt>(MakeOr(branch->condition_, found->second, branch->condition_->span_),
                                    VisitControlFlowBody(branch->then_body_),
                                    VisitControlFlowBody(branch->else_body_), branch->return_vars_,
                                    branch->span_, branch->leading_comments_);
  }

 private:
  const std::map<const IfStmt*, ExprPtr>& additions_;
};

struct RecurrenceGapTape {
  std::vector<Step> commands;
  std::vector<std::pair<const AssignStmt*, int64_t>> scalar_bindings;
};

bool ReadRecurrenceGap(const StmtPtr& statement, FunctionType core, RecurrenceGuardEvaluator& evaluator,
                       RecurrenceGapTape& tape) {
  if (const auto sequence = As<SeqStmts>(statement)) {
    return std::all_of(sequence->stmts_.begin(), sequence->stmts_.end(),
                       [&](const auto& child) { return ReadRecurrenceGap(child, core, evaluator, tape); });
  }
  if (const auto branch = As<IfStmt>(statement)) {
    const auto known = evaluator.Predicate(branch->condition_);
    if (!known) {
      return false;
    }
    const auto checkpoint = evaluator.Checkpoint();
    const auto& selected = known->value_ ? branch->then_body_ : branch->else_body_;
    const bool verified = ReadRecurrenceGap(selected->stmts_, core, evaluator, tape);
    evaluator.Restore(checkpoint);
    return verified;
  }
  if (const auto assignment = As<AssignStmt>(statement)) {
    const auto value = evaluator.Bind(assignment);
    if (!value) {
      return false;
    }
    tape.scalar_bindings.emplace_back(assignment.get(), *value);
    return true;
  }
  const auto command = ReadCommand(EvalCall(statement), core);
  if (!command) {
    return false;
  }
  tape.commands.push_back(*command);
  return true;
}

bool VerifyRecurrenceGap(const std::vector<StmtPtr>& before, const std::vector<StmtPtr>& after,
                         const std::vector<const RecurrenceFlag*>& flags, FunctionType core, size_t& work) {
  const auto& first_flag = *flags.front();
  const auto& coordinates = first_flag.anchor.coordinates;
  constexpr size_t kMaxCoordinateTuples = 128;
  size_t available = kMaxCoordinateTuples;
  for (const auto& axis : coordinates) {
    if (axis.loop.count <= 0 || static_cast<uint64_t>(axis.loop.count) > available) {
      return false;
    }
    available /= static_cast<size_t>(axis.loop.count);
  }

  // When the parent guard is false, every added disjunct is false and the
  // old gap is unchanged. Replay the complete original child coordinate box
  // with the parent guard true, and keep the order of every other command.
  RecurrenceGuardEvaluator evaluator(first_flag.parent_active, work);
  const auto same_tape = [&]() {
    RecurrenceGapTape old, now;
    std::vector<Step> extensions;
    for (const auto* flag : flags) {
      if (flag->parent_active != first_flag.parent_active) {
        return false;
      }
      const auto predicate = evaluator.Predicate(flag->anchor.condition);
      if (!predicate) {
        return false;
      }
      if (predicate->value_) {
        extensions.push_back(flag->command);
      }
    }
    const auto read = [&](const auto& gap, auto& tape) {
      const auto checkpoint = evaluator.Checkpoint();
      const bool verified = std::all_of(gap.begin(), gap.end(), [&](const auto& statement) {
        return ReadRecurrenceGap(statement, core, evaluator, tape);
      });
      evaluator.Restore(checkpoint);
      return verified;
    };
    if (!read(before, old) || !read(after, now)) {
      return false;
    }
    const auto insertion =
        first_flag.command.kind == StepKind::Set ? old.commands.begin() : old.commands.end();
    old.commands.insert(insertion, extensions.begin(), extensions.end());
    return old.commands == now.commands && old.scalar_bindings == now.scalar_bindings;
  };
  const auto visit = [&](auto&& self, size_t depth) -> bool {
    if (depth == coordinates.size()) {
      return same_tape();
    }
    const auto& [iv, loop, ordinal] = coordinates[depth];
    (void)ordinal;
    for (int64_t visit = 0; visit < loop.count; ++visit) {
      evaluator.coordinates[iv.get()] = loop.At(visit, iv->span_);
      if (!self(self, depth + 1)) {
        return false;
      }
    }
    return true;
  };
  return visit(visit, 0);
}

std::vector<StmtPtr> CoalesceRecurrenceGap(const std::vector<StmtPtr>& gap,
                                           const std::vector<const RecurrenceFlag*>& flags,
                                           FunctionType core) {
  size_t work = kReplayWorkLimit;
  std::map<const IfStmt*, const RecurrenceFlag*> clipped;
  for (const auto* flag : flags) {
    const auto guard = RecurrenceClippedGuard(gap, *flag, core, work);
    if (!guard || !clipped.emplace(guard.get(), flag).second) {
      return {};
    }
  }
  const auto before = work;
  for (const bool exact : {false, true}) {
    work = before;
    std::map<const IfStmt*, ExprPtr> additions;
    for (const auto& [guard, flag] : clipped) {
      additions.emplace(guard, exact ? flag->anchor.condition : flag->parent_active);
    }
    ExtendRecurrenceGuard extend(additions);
    std::vector<StmtPtr> candidate;
    for (const auto& statement : gap) {
      candidate.push_back(extend.VisitStmt(statement));
    }
    if (VerifyRecurrenceGap(gap, candidate, flags, core, work)) {
      return candidate;
    }
  }
  return {};
}

struct RecurrenceEncoding {
  std::map<const Stmt*, StmtPtr> replacements;
  std::vector<StmtPtr> added, replaced;
  size_t set_sites = 0, wait_sites = 0;
};

RecurrenceEncoding EncodeRecurrenceFlags(const std::vector<RecurrenceFlag>& flags, FunctionType core,
                                         bool coalesce) {
  using Group = std::pair<StmtPtr, StepKind>;
  std::map<Group, std::vector<const RecurrenceFlag*>> groups;
  for (const auto& flag : flags) {
    groups[{flag.anchor.statement, flag.command.kind}].push_back(&flag);
  }
  std::map<Group, std::vector<StmtPtr>> gaps;
  std::map<const Stmt*, size_t> owners;
  if (coalesce) {
    for (const auto& [group, grouped_flags] : groups) {
      auto gap = RecurrenceCommandGap(*grouped_flags.front(), core);
      for (const auto& command : gap) {
        ++owners[command.get()];
      }
      gaps.emplace(group, std::move(gap));
    }
  }

  RecurrenceEncoding encoding;
  std::map<StmtPtr, std::pair<std::vector<StmtPtr>, std::vector<StmtPtr>>> adjacent;
  for (const auto& [group, grouped_flags] : groups) {
    const auto& [anchor, kind] = group;
    if (const auto found = gaps.find(group); found != gaps.end() && !found->second.empty()) {
      const auto& gap = found->second;
      if (std::all_of(gap.begin(), gap.end(),
                      [&](const auto& command) { return owners.at(command.get()) == 1; })) {
        const auto candidate = CoalesceRecurrenceGap(gap, grouped_flags, core);
        if (!candidate.empty()) {
          for (size_t i = 0; i < gap.size(); ++i) {
            if (gap[i] != candidate[i]) {
              encoding.replacements.emplace(gap[i].get(), candidate[i]);
              encoding.replaced.push_back(gap[i]);
              encoding.added.push_back(candidate[i]);
            }
          }
          continue;
        }
      }
    }
    auto& [before, after] = adjacent[anchor];
    for (const auto* flag : grouped_flags) {
      (kind == StepKind::Set ? after : before).push_back(flag->guarded);
      encoding.added.push_back(flag->guarded);
      ++(kind == StepKind::Set ? encoding.set_sites : encoding.wait_sites);
    }
  }
  for (auto& [cut, commands] : adjacent) {
    auto& [before, after] = commands;
    before.push_back(cut);
    before.insert(before.end(), after.begin(), after.end());
    encoding.replacements.emplace(cut.get(), SeqStmts::Flatten(std::move(before), cut->span_));
  }
  return encoding;
}

// All incumbent commands using a transported bank must belong to the exact
// retained assignment. Even a dynamic ID in its direction excludes motion.
class RecurringBankInventory : public IRVisitor {
 public:
  RecurringBankInventory(const ForStmt* child, SyncDirection direction, std::set<int> ids,
                         const RetainedRegionResourceContracts& retained)
      : child_(child), direction_(direction), ids_(std::move(ids)), retained_(retained) {}

  bool Qualified() const { return !collision_ && sets_ == ids_ && waits_ == ids_; }

 protected:
  void VisitExpr(const ExprPtr&) override {}
  void VisitStmt_(const EvalStmtPtr& stmt) override {
    const auto call = EvalCall(stmt);
    const bool set = IsOp(call, "system.set_flag");
    if (!set && !IsOp(call, "system.wait_flag")) {
      return;
    }
    const SyncDirection direction{static_cast<PipeType>(call->GetKwarg<int>("src_pipe", -1)),
                                  static_cast<PipeType>(call->GetKwarg<int>("dst_pipe", -1))};
    if (direction != direction_) {
      return;
    }
    const auto id = call->GetKwarg<int>("event_id", -1);
    if (!call->args_.empty() || id < 0) {
      collision_ = true;
      return;
    }
    if (!ids_.count(id)) {
      return;
    }
    const auto owner = retained_.command_owners.find(stmt.get());
    collision_ |= owner == retained_.command_owners.end() || owner->second != child_;
    (set ? sets_ : waits_).insert(id);
  }

 private:
  const ForStmt* child_;
  SyncDirection direction_;
  std::set<int> ids_, sets_, waits_;
  const RetainedRegionResourceContracts& retained_;
  bool collision_ = false;
};

class RewriteRecurrenceCommands : public SyncStatementMutator {
 public:
  explicit RewriteRecurrenceCommands(const std::map<const Stmt*, StmtPtr>& replacements)
      : replacements_(replacements) {}

  size_t applications = 0;

 protected:
  StmtPtr VisitStmt_(const EvalStmtPtr& stmt) override { return Replace(stmt); }
  StmtPtr VisitStmt_(const AssignStmtPtr& stmt) override { return Replace(stmt); }
  StmtPtr VisitStmt_(const IfStmtPtr& stmt) override {
    const auto replaced = Replace(stmt);
    return replaced != stmt ? replaced : SyncStatementMutator::VisitStmt_(stmt);
  }

 private:
  const std::map<const Stmt*, StmtPtr>& replacements_;
  StmtPtr Replace(const StmtPtr& stmt) {
    const auto replacement = replacements_.find(stmt.get());
    if (replacement == replacements_.end()) {
      return stmt;
    }
    ++applications;
    return replacement->second;
  }
};

std::optional<std::array<StmtPtr, 2>> RecurrenceIncumbent(const HandoffEntry& entry, const ForStmtPtr& parent,
                                                          const ForStmtPtr& child, SyncDirection direction,
                                                          FunctionType core) {
  const auto& body = parent->body_->stmts_->stmts_;
  std::optional<std::array<StmtPtr, 2>> result;
  for (const auto& unit : ReadHandoff(entry.commands, core)) {
    if (unit.size() != 2 || ReadCommand(EvalCall(unit.front()), core)->direction != direction) {
      continue;
    }
    const auto found = std::find(body.begin(), body.end(), unit.front());
    const auto child_at = std::find(body.begin(), body.end(), child);
    if (result || found == body.end() || std::next(found) >= child_at || *std::next(found) != unit.back()) {
      return {};
    }
    result = std::array<StmtPtr, 2>{unit.front(), unit.back()};
  }
  return result;
}

bool VerifyRecurringEventLifetimes(const FunctionPtr& candidate, const ForStmtPtr& emitted_parent,
                                   const ExprPtr& first, const ExprPtr& has_next, const std::string& target,
                                   const SyncNativeReservations& reserved, std::string& refusal) {
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  if (!contract.set_completes_source_prefix || !contract.wait_consumes_before_advance) return false;
  const RecurringVisitPredicates recurrence{emitted_parent, first, has_next};
  const CandidateBits no_candidates;
  const std::map<const ForStmt*, HandoffLoop> no_loops;
  const std::map<const ForStmt*, uint32_t> no_visit_candidates;
  const SyncControlRangeProver prover(candidate);
  RegionalProgram program(candidate->func_type_, target, no_candidates, no_loops, no_visit_candidates,
                          &prover, nullptr, false, nullptr, &reserved, &recurrence);
  if (!program.Build(As<SeqStmts>(candidate->body_)) || program.has_opaque) {
    refusal = "Recurring event replay could not qualify every command and visit";
    return false;
  }
  if (!RegionalProof(0, 0).Accepts(program.region, contract.scalar_prefix_serialized)) {
    refusal = "A recurring bank lacks a proved publication, consumption or safe republication";
    return false;
  }
  return true;
}

}  // namespace

bool RetainedRegionResourceContracts::Allows(const Stmt* command, const replay::Step& step) const {
  const auto owner = command_owners.find(command);
  if (owner == command_owners.end() ||
      (step.kind != replay::StepKind::Set && step.kind != replay::StepKind::Wait)) {
    return true;
  }
  const auto& resource = scopes.at(owner->second);
  const auto direction = resource.consuming.find(step.direction);
  return direction != resource.consuming.end() && direction->second.count(step.id);
}

bool ExtendRetainedRecurringHandoff(PhysicalSyncRealization& result, const std::string& target,
                                    const HandoffEntry& entry,
                                    const std::vector<SyncRetainedRecurringBank>& banks,
                                    const SyncNativeReservations& native,
                                    const RetainedRegionResourceContracts& retained, size_t control_budget,
                                    std::string& refusal) {
  refusal = "Missing original parent or child recurrence frame";
  if (!entry.repeated_parent || !entry.child || banks.empty()) {
    return false;
  }
  const auto root = As<SeqStmts>(result.function->body_);
  const auto parent = root ? DirectRecurrenceLoop(root, entry.repeated_parent) : nullptr;
  if (!parent || !parent->iter_args_.empty() || !parent->return_vars_.empty() ||
      GetScalarDtype(parent->loop_var_) != DataType::INDEX) {
    return false;
  }
  for (const auto& bound : {parent->start_, parent->stop_, parent->step_}) {
    if (GetScalarDtype(bound) != DataType::INDEX || (!As<ConstInt>(bound) && !As<Var>(bound))) {
      return false;
    }
  }
  const auto child = DirectRecurrenceLoop(parent->body_->stmts_, entry.child);
  if (!child) {
    return false;
  }
  const auto direction = banks.front().direction;
  const auto core = result.function->func_type_;
  refusal = "No unique physical entry pair for the selected direction";
  const auto incumbent = RecurrenceIncumbent(entry, parent, child, direction, core);
  if (!incumbent) {
    return false;
  }
  std::set<int> ids;
  refusal = "Child bank overlaps another physical command or native reservation";
  for (const auto& bank : banks) {
    const auto reserved = native.find(bank.direction);
    if (bank.direction != direction || !ids.insert(bank.id).second ||
        (reserved != native.end() && reserved->second.count(bank.id))) {
      return false;
    }
  }
  RecurringBankInventory inventory(entry.child.get(), direction, std::move(ids), retained);
  inventory.VisitStmt(root);
  if (!inventory.Qualified()) {
    return false;
  }

  const auto& span = parent->span_;
  const auto first = MakeEq(parent->loop_var_, parent->start_, span);
  const auto after_first = MakeNot(first, span);
  // The original loop proof establishes nonnegative signed INDEX bounds and
  // a positive stride. Subtraction avoids speculative overflow of iv + step.
  const auto has_next = MakeLt(parent->loop_var_, MakeSub(parent->stop_, parent->step_, span), span);
  std::vector<RecurrenceFlag> flags;
  refusal = "An extended endpoint is no longer a direct original payload cut";
  for (const auto& bank : banks) {
    for (const bool publish : {false, true}) {
      const auto& parent_active = publish ? has_next : after_first;
      auto anchor =
          BindRecurrenceAnchor(child, publish ? bank.publish_after : bank.consume_before, parent_active);
      if (!anchor) {
        return false;
      }
      const auto& at = anchor->statement->span_;
      const Step step{publish ? StepKind::Set : StepKind::Wait, direction, bank.id};
      auto guarded = MakeResultlessIf(anchor->condition,
                                      std::make_shared<EvalStmt>(PhysicalSyncCommandCall(step, core, at), at),
                                      std::nullopt, at);
      flags.push_back({std::move(*anchor), parent_active, step, std::move(guarded)});
    }
  }
  const auto entry_guard = MakeResultlessIf(
      first, SeqStmts::Flatten({(*incumbent)[0], (*incumbent)[1]}, span), std::nullopt, span);
  for (const bool coalesce : {true, false}) {
    // Scalar-pipe flags can themselves bracket scalar issue. Keep the exact
    // insertion cut for those directions.
    const bool can_coalesce = coalesce && direction.first != PipeType::S && direction.second != PipeType::S;
    auto encoding = EncodeRecurrenceFlags(flags, core, can_coalesce);
    encoding.replacements.emplace((*incumbent)[0].get(), entry_guard);
    encoding.replacements.emplace((*incumbent)[1].get(), SeqStmts::Flatten({}, span));
    encoding.added.push_back(entry_guard);
    encoding.replaced.insert(encoding.replaced.end(), incumbent->begin(), incumbent->end());
    const bool folded = encoding.set_sites < banks.size() || encoding.wait_sites < banks.size();
    const auto before = physical::ExpandedSyncScheduleNodes(encoding.replaced);
    const auto after = physical::ExpandedSyncScheduleNodes(encoding.added);
    const auto growth =
        before && after && *after >= *before ? std::make_optional(*after - *before) : std::nullopt;
    if (!growth || *growth > control_budget) {
      refusal = "Extended endpoints exceed the schedule control budget";
      if (folded) {
        continue;
      }
      return false;
    }
    RewriteRecurrenceCommands rewrite(encoding.replacements);
    auto candidate = MutableCopy(result.function);
    candidate->body_ = rewrite.VisitStmt(root);
    const auto next_parent = DirectRecurrenceLoop(As<SeqStmts>(candidate->body_), parent);
    if (rewrite.applications != encoding.replacements.size() || !next_parent) {
      refusal = "Physical recurrence rewrite does not have unique lexical cuts";
      if (folded) {
        continue;
      }
      return false;
    }
    if (!VerifyRecurringEventLifetimes(candidate, next_parent, first, has_next, target, native, refusal)) {
      if (folded) {
        continue;
      }
      return false;
    }
    result.function = std::move(candidate);
    result.set_sites += encoding.set_sites;
    result.wait_sites += encoding.wait_sites;
    result.schedule_control_growth_debit += *growth;
    refusal.clear();
    return true;
  }
  return false;
}

bool VerifyClosedPrefixEventPlan(const FunctionPtr& function, const std::string& target,
                                 const SyncControlRangeProver& prover,
                                 const ClosedPrefixCommandOverlay& overlay,
                                 const std::map<ClosedPrefixCommandSite, size_t>& original_pairs) {
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  if (!contract.set_completes_source_prefix || !contract.wait_consumes_before_advance) {
    return false;
  }
  const auto body = As<SeqStmts>(function->body_);
  const CandidateBits no_candidates;
  const std::map<const ForStmt*, HandoffLoop> no_loops;
  const std::map<const ForStmt*, uint32_t> no_visit_candidates;
  // Native banks are already excluded from the overlay. Omitting native
  // payloads here cannot create a causal relay for a synthetic lane.
  RegionalProgram program(function->func_type_, target, no_candidates, no_loops, no_visit_candidates, &prover,
                          &overlay, true);
  return program.Build(body) && !program.has_opaque &&
         RegionalProof(original_pairs).Accepts(program.region, contract.scalar_prefix_serialized);
}

bool VerifyMaterializedEventLifetimes(const FunctionPtr& function, const std::string& target,
                                      const SyncControlRangeProver& prover) {
  const auto& contract = backend::RequireLocalSyncExecutionContract(target);
  if (!contract.set_completes_source_prefix || !contract.wait_consumes_before_advance) return false;
  const CandidateBits candidates;
  const std::map<const ForStmt*, HandoffLoop> loops;
  const std::map<const ForStmt*, uint32_t> first;
  RegionalProgram program(function->func_type_, target, candidates, loops, first, &prover, nullptr, true);
  return program.Build(As<SeqStmts>(function->body_)) && !program.has_opaque &&
         RegionalProof(0, 0).Accepts(program.region, contract.scalar_prefix_serialized);
}

void ReduceRegionalSyncHandoffs(PhysicalSyncRealization& result, const std::string& target,
                                const std::vector<HandoffEntry>& handoffs,
                                const std::map<const ForStmt*, HandoffLoop>& loops, size_t guard_node_limit,
                                const RetainedRegionResourceContracts* retained) {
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
    for (auto& unit : units) candidates.push_back({std::move(unit), handoff.repeated_parent.get()});
  }
  if (candidates.empty()) return;

  CandidateBits bits;
  std::map<const ForStmt*, uint32_t> visit_candidates;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto bit = uint32_t{1} << i;
    for (const auto& stmt : candidates[i].commands) {
      if (!bits.emplace(ClosedPrefixCommandSite{stmt.get(), 0}, bit).second) return;
    }
    if (const auto parent = candidates[i].repeated_parent) visit_candidates[parent] |= bit;
  }
  RegionalProgram program(core, target, bits, loops, visit_candidates, nullptr, nullptr, false, retained);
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
    if (std::all_of(commands.begin(), commands.end(),
                    [&](const StmtPtr& stmt) { return inspected.count({stmt.get(), 0}) != 0; })) {
      eligible |= uint32_t{1} << i;
    }
  }
  eligible &= ~program.hidden_candidates;
  if (!eligible) return;

  // Try removing the full handoff and all-but-one before greedy removal.
  // Redundant services can depend on each other as a group.
  const auto all = eligible;
  const auto accepts = [&](uint32_t mask, uint32_t first = 0, const IfStmt* taken = nullptr) {
    if ((mask | first) & ~eligible) {
      return false;
    }
    size_t removed_pairs = 0;
    for (size_t i = 0; i < candidates.size(); ++i) {
      if ((mask & (uint32_t{1} << i)) && candidates[i].commands.size() == 2) ++removed_pairs;
    }
    // The optional leaf route needs a literal SET and WAIT ownership marker.
    return removed_pairs < result.set_sites && removed_pairs < result.wait_sites &&
           RegionalProof(mask, first, taken).Accepts(program.region, serial);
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
  // A terminal branch controlled by invocation-invariant SSA has the same
  // outcome on every visit. The existing reduction covers the skipped case.
  // Re-query the taken exit, retaining the cold entry and every event check.
  // Spend at most one extra bounded set of subset queries per invocation.
  if (first_only && guard_budget) {
    if (const auto exit = FindInvariantExit(result.function, body, loops, visit_candidates, first_only)) {
      const auto local = exit->recurring_candidates;
      auto mask = local;
      if (!accepts(removed | mask, first_only, exit->branch)) {
        mask = 0;
        for (size_t i = 0; i < candidates.size(); ++i) {
          const auto bit = uint32_t{1} << i;
          if ((local & bit) && accepts(removed | mask | bit, first_only, exit->branch)) mask |= bit;
        }
      }
      const size_t nodes = exit->predicate_nodes;
      // At most one new branch per unit; adjacent units share a branch.
      size_t groups = 0;
      for (size_t i = 0; i < candidates.size(); ++i) groups += (mask >> i) & 1;
      if (mask && groups * (nodes + 3) <= guard_budget * kFirstVisitGuardNodes)
        rewrite.GuardOnSkippedExit(mask, exit->branch->condition_, nodes);
    }
  }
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

ClosedPrefixAckSelection SelectClosedPrefixAcks(const FunctionPtr& function, const std::string& target,
                                                const SyncControlRangeProver& prover,
                                                const ClosedPrefixCommandOverlay& overlay,
                                                const std::vector<ClosedPrefixSitePair>& acks,
                                                const std::vector<ClosedPrefixSitePair>& forward_pairs,
                                                const SyncNativeReservations& unavailable_ids,
                                                const std::optional<std::vector<int>>& restricted_ids) {
  const auto step_at = [&](ClosedPrefixCommandSite site) -> std::optional<Step> {
    const auto cut = overlay.find(site.cut);
    if (cut == overlay.end() || site.slot >= cut->second.size()) {
      return std::nullopt;
    }
    return cut->second[site.slot];
  };
  std::vector<std::optional<Step>> publications;
  const auto count = std::min(acks.size(), kReplayCandidateLimit);
  for (size_t i = 0; i < count; ++i) {
    publications.push_back(step_at(acks[i][0]));
  }
  std::vector<ForwardPair> pairs;
  for (const auto& pair : forward_pairs) {
    const auto set = step_at(pair[0]);
    const auto wait = step_at(pair[1]);
    if (!set || !wait || set->kind != StepKind::Set || wait->kind != StepKind::Wait ||
        set->direction != wait->direction || set->id != wait->id) {
      return {};
    }
    pairs.push_back({pair, *set});
  }
  return SelectAckEdits(function, target, prover, acks, pairs, publications, unavailable_ids, restricted_ids,
                        &overlay);
}

void ReduceClosedPrefixAcks(PhysicalSyncRealization& result, const std::string& target,
                            const std::vector<std::array<StmtPtr, 2>>& acks,
                            const SyncControlRangeProver& prover,
                            const ClosedPrefixEventAlternatives& alternatives,
                            std::vector<HandoffEntry>& handoffs, std::map<const ForStmt*, HandoffLoop>& loops,
                            const RetainedRegionResourceContracts* retained) {
  if (acks.empty()) return;
  const auto body = As<SeqStmts>(result.function->body_);
  if (!body) return;
  const auto core = result.function->func_type_;
  std::vector<ClosedPrefixSitePair> sites;
  std::vector<std::optional<Step>> publications;
  const auto count = std::min(acks.size(), kReplayCandidateLimit);
  for (size_t i = 0; i < count; ++i) {
    const auto& pair = acks[i];
    sites.push_back({ClosedPrefixCommandSite{pair[0].get(), 0}, ClosedPrefixCommandSite{pair[1].get(), 0}});
    publications.push_back(ReadCommand(EvalCall(pair[0]), core));
  }
  std::vector<ForwardPair> forward_pairs;
  for (const auto& pair : alternatives.forward_pairs) {
    const auto set = ReadCommand(EvalCall(pair[0]), core);
    const auto wait = ReadCommand(EvalCall(pair[1]), core);
    if (!set || !wait || set->kind != StepKind::Set || wait->kind != StepKind::Wait ||
        set->direction != wait->direction || set->id != wait->id) {
      forward_pairs.clear();
      break;
    }
    forward_pairs.push_back(
        {{ClosedPrefixCommandSite{pair[0].get(), 0}, ClosedPrefixCommandSite{pair[1].get(), 0}}, *set});
  }
  const auto selected =
      SelectAckEdits(result.function, target, prover, sites, forward_pairs, publications,
                     alternatives.unavailable_ids, alternatives.restricted_ids, nullptr, retained);
  const auto removed_pairs = selected.removed.size();
  if (!removed_pairs) return;
  CandidateBits bits;
  for (const auto& ack : selected.removed) {
    for (const auto& site : ack) {
      bits.emplace(site, uint32_t{1});
    }
  }
  const std::map<const Stmt*, const ForStmt*> no_guards;
  const auto replacements = RebindFlags(alternatives, selected.reassigned);
  RemoveHandoffCommands rewrite(bits, 1, no_guards, &replacements);
  const auto reduced = rewrite.VisitStmt(body);
  if (rewrite.RemovedSites() != 2 * removed_pairs || removed_pairs > result.set_sites ||
      removed_pairs > result.wait_sites || rewrite.ReassignedSites() != replacements.size()) {
    return;
  }
  auto function = MutableCopy(result.function);
  function->body_ = reduced;
  result.function = std::move(function);
  result.set_sites -= removed_pairs;
  result.wait_sites -= removed_pairs;
  result.closed_prefix_removed_ack_pairs += removed_pairs;
  result.reserved_lanes += selected.receipts.size();
  result.allocation_attempts.insert(result.allocation_attempts.end(), selected.receipts.begin(),
                                    selected.receipts.end());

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
    commands.erase(std::remove_if(commands.begin(), commands.end(),
                                  [&](const StmtPtr& command) {
                                    const auto bit = bits.find({command.get(), 0});
                                    return bit != bits.end();
                                  }),
                   commands.end());
    for (auto& command : commands) {
      if (const auto replacement = replacements.find(command.get()); replacement != replacements.end()) {
        command = replacement->second;
      }
    }
  }
}

}  // namespace pypto::ir::sync
