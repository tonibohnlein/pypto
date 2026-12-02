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

#include "src/ir/transforms/utils/exact_finite_vec_sync.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/core/logging.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/transforms/utils/finite_vec_activation_guard.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"

namespace pypto::ir::sync {
namespace {

// This fallback expands only small regions. Separate limits bound source
// control, dynamic trace size and the number of immutable predicate cases.
constexpr int64_t kMaxVisits = 64;
constexpr size_t kMaxPayloads = 256;
constexpr size_t kMaxStatements = 512;
constexpr size_t kMaxTraceWork = 65536;
constexpr int64_t kMaxLaunchCases = 64;
constexpr size_t kMaxScalarWork = 8192;
using Window = backend::BufferSyncByteWindow;

struct GmWindow {
  const Expr* descriptor = nullptr;
  bool isolated = false;
  std::optional<SymbolicIntRange> column;
  int64_t width = 0;
};

struct Effect {
  MemorySpace space;
  bool write;
  std::optional<Window> must;
  std::optional<Window> may;
  GmWindow gm;
};

struct Payload {
  PipeType pipe;
  std::vector<Effect> effects;
};

bool Intersects(const Window& a, const Window& b) { return a.begin < b.end && b.begin < a.end; }

enum class Conflict { None, Possible, Mandatory };

// Columns are in one original ND descriptor. A common symbolic base
// cancels only after the shared control prover has established each affine
// expression and its non-wrapping source semantics.
bool DisjointColumns(const GmWindow& a, const ExactFiniteVecOccurrence& ao, const GmWindow& b,
                     const ExactFiniteVecOccurrence& bo) {
  if (!a.column || !b.column) {
    return false;
  }
  const auto& x = *a.column;
  const auto& y = *b.column;
  if (__int128(x.hi) + a.width <= y.lo || __int128(y.hi) + b.width <= x.lo) {
    return true;
  }
  if (!x.affine_frame || x.affine_frame != ao.loop.get() || y.affine_frame != bo.loop.get() ||
      ao.loop != bo.loop || x.modulus || y.modulus || !structural_equal(x.symbolic_base, y.symbolic_base)) {
    return false;
  }
  const __int128 lhs = x.affine_base + __int128(x.affine_coeff) * ao.visit;
  const __int128 rhs = y.affine_base + __int128(y.affine_coeff) * bo.visit;
  return lhs + a.width <= rhs || rhs + b.width <= lhs;
}

bool PossibleGmConflict(const GmWindow& a, const ExactFiniteVecOccurrence& ao, const GmWindow& b,
                        const ExactFiniteVecOccurrence& bo) {
  if (!a.descriptor || !b.descriptor) {
    return true;
  }
  if (a.descriptor != b.descriptor) {
    return !a.isolated && !b.isolated;
  }
  return !DisjointColumns(a, ao, b, bo);
}

Conflict CompareEffects(const Payload& lhs, const ExactFiniteVecOccurrence& ao, const Payload& rhs,
                        const ExactFiniteVecOccurrence& bo) {
  bool possible = false;
  for (const auto& a : lhs.effects) {
    for (const auto& b : rhs.effects) {
      if (a.space != b.space || !(a.write || b.write)) {
        continue;
      }
      if (a.space == MemorySpace::DDR) {
        possible |= PossibleGmConflict(a.gm, ao, b.gm, bo);
      } else if (a.must && b.must && Intersects(*a.must, *b.must)) {
        return Conflict::Mandatory;
      } else {
        possible |= !a.may || !b.may || Intersects(*a.may, *b.may);
      }
    }
  }
  return possible ? Conflict::Possible : Conflict::None;
}

bool IsIndex(const ExprPtr& value) {
  const auto scalar = As<ScalarType>(value->GetType());
  return scalar && scalar->dtype_ == DataType::INDEX;
}

class Footprints {
 public:
  Footprints(const FunctionPtr& owner, const std::string& target,
             const std::optional<std::pair<int64_t, int64_t>>& blocks, const SyncParameterBounds& parameters,
             const std::set<size_t>& isolated)
      : target_(target),
        prover_(owner, parameters, blocks),
        resolver_(owner, &prover_, false, target),
        valid_(owner, /*collect_guards=*/true, /*check_payload_capacity=*/false, {}, parameters,
               /*collect_nonempty_operands=*/true),
        nonempty_transfers_(valid_.NonEmptyTransfers()) {
    std::map<const Expr*, size_t> base_counts;
    for (const auto& parameter : owner->params_) {
      if (const auto tensor = As<TensorType>(parameter->GetType())) {
        ++base_counts[Base(parameter, tensor)];
      }
    }
    for (auto index : isolated) {
      const auto& parameter = owner->params_.at(index);
      if (const auto tensor = As<TensorType>(parameter->GetType());
          tensor && base_counts.at(Base(parameter, tensor)) == 1) {
        isolated_.insert(parameter.get());
      }
    }
    auto program = std::make_shared<Program>(std::vector<FunctionPtr>{owner}, owner->name_, owner->span_);
    std::vector<Diagnostic> diagnostics;
    CreateBufferIRPropertyVerifier()->Verify(program, diagnostics);
    for (const auto& diagnostic : diagnostics) {
      CHECK(diagnostic.severity != DiagnosticSeverity::Error) << diagnostic.message;
    }
    if (const auto& issue = valid_.issue()) {
      CHECK_SPAN(false, issue->call->span_) << issue->message;
    }
  }

  std::optional<std::pair<int64_t, int64_t>> AppliedBlockBounds() const {
    return prover_.AppliedBlockBounds();
  }

  Payload Lookup(const Stmt* cut, const CallPtr& call) const {
    const auto operation = backend::QualifyBufferSyncOperation(call, FunctionType::AIV, target_);
    const auto& implementation = operation.Implementation();
    const auto first = implementation.FirstElement();
    CHECK(first != backend::VecFirstElement::Unavailable)
        << "No mandatory footprint contract for " << call->op_->name_;
    const bool dma = first == backend::VecFirstElement::NonEmptyTransfer;
    CHECK_SPAN(valid_.ProvesNonemptyVecOperands(call), call->span_)
        << "Exact finite Vec needs positive active operand extents at the original cut";
    if (dma) {
      RequirePositiveTransfer(call);
    }

    Payload result{implementation.Pipe(), {}};
    resolver_.RequireWorkspaceSeparation(operation);
    for (const auto& effect : implementation.ImplicitEffects()) {
      if (effect.data != BufferAccess::None) {
        result.effects.push_back(
            {effect.space,
             effect.data != BufferAccess::Read,
             effect.exact_footprint ? std::optional<Window>{{effect.begin, effect.end}} : std::nullopt,
             Window{effect.begin, effect.end},
             {}});
      }
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto mode = operation.ArgumentEffects()[i].data;
      if (mode != BufferAccess::None) {
        result.effects.push_back(Operand(cut, call, i, mode, dma));
      }
    }
    return result;
  }

 private:
  std::string target_;
  SyncControlRangeProver prover_;
  SyncFootprintResolver resolver_;
  BufferRuntimeValidAnalysis valid_;
  std::unordered_set<const Call*> nonempty_transfers_;
  std::set<const Expr*> isolated_;

  static const Expr* Base(const VarPtr& param, const TensorTypePtr& type) {
    const auto base = type->memref_.value_or(nullptr);
    return base ? base->base_.get() : param.get();
  }

  GmWindow GmAccess(const Stmt* cut, const CallPtr& call, size_t index) const {
    GmWindow result;
    const auto* view = resolver_.ViewOf(call->args_[index]);
    if (!view || !view->gm_descriptor) {
      return result;
    }
    result.descriptor = view->gm_descriptor.get();
    result.isolated = isolated_.count(result.descriptor);
    const auto type = As<TensorType>(view->gm_descriptor->GetType());
    const auto shape = As<MakeTuple>(call->args_[2]);
    if (!type || type->tensor_view_ || type->shape_.size() != 2 ||
        !backend::IsDenseBufferTransferDtype(type->dtype_) || !shape || shape->elements_.size() != 2) {
      return result;
    }
    const auto columns = As<ConstInt>(shape->elements_[1]);
    const auto capacity = As<ConstInt>(type->shape_[1]);
    const auto position = FootprintRangeOperands(call)[1];
    const auto block_elements = 32 / type->dtype_.GetByte();
    if (columns && capacity && columns->value_ > 0 && columns->value_ % block_elements == 0 &&
        capacity->value_ % block_elements == 0 && position) {
      const auto range = prover_.LookupAtCut(cut, position);
      if (range && range->lo >= 0 && range->congruence_base % block_elements == 0 &&
          range->congruence_step % block_elements == 0 &&
          __int128(range->hi) + columns->value_ <= capacity->value_) {
        result.column = range;
        result.width = columns->value_;
      }
    }
    return result;
  }

  void RequirePositiveTransfer(const CallPtr& call) const {
    const auto shape = As<MakeTuple>(call->args_.at(2));
    CHECK(shape && !shape->elements_.empty() &&
          (nonempty_transfers_.count(call.get()) ||
           std::all_of(shape->elements_.begin(), shape->elements_.end(),
                       [](const auto& extent) {
                         const auto literal = As<ConstInt>(extent);
                         return literal && literal->value_ > 0;
                       })))
        << "Exact finite Vec needs a proved nonempty DMA at the original cut";
  }

  Effect Operand(const Stmt* cut, const CallPtr& call, size_t index, BufferAccess mode, bool dma) const {
    const auto& operand = call->args_[index];
    const auto buffer = As<BufferType>(operand->GetType());
    if (!buffer) {
      CHECK(dma && As<TensorType>(operand->GetType())) << "Unknown exact finite Vec payload effect";
      // Unknown GM base, extent or view can alias any other GM access.
      return {MemorySpace::DDR, mode != BufferAccess::Read, {}, {}, GmAccess(cut, call, index)};
    }
    const auto* view = resolver_.ViewOf(operand);
    CHECK(buffer->memory_space_ == MemorySpace::Vec && view && view->fixed_vec_origin && view->byte_hull &&
          !view->peer_borrow && buffer->dtype_.GetBit() % 8 == 0 && view->row_pitch_bytes > 0)
        << "Exact finite Vec needs a placed byte-addressable operand with stationary origin";
    // Native qualification guarantees this element under the use-site
    // positivity proof. The full physical hull encloses tails and pitches.
    const auto origin = view->base_byte_offset;
    const auto end = __int128(origin) + buffer->dtype_.GetByte();
    CHECK(origin >= view->byte_hull->begin && end <= view->byte_hull->end)
        << "Exact finite Vec first-element witness exceeds the placed footprint";
    return {MemorySpace::Vec,
            mode != BufferAccess::Read,
            Window{origin, static_cast<int64_t>(end)},
            view->byte_hull,
            {}};
  }
};

struct LoopExtent {
  int64_t count;
  int64_t start;
  int64_t step;
  bool block_start;
};

template <typename Predicate>
bool AllDirectStatements(const StmtPtr& body, Predicate accepts) {
  const auto seq = As<SeqStmts>(body);
  return seq ? std::all_of(seq->stmts_.begin(), seq->stmts_.end(), accepts) : accepts(body);
}

// A terminal loop whose only payloads are in one optional straight-line arm.
// Scalar and descriptor statements still pass the ordinary readiness and
// validity checks. The condition can vary arbitrarily between visits.
const IfStmt* OptionalVisitArm(const FunctionPtr& owner) {
  const auto root = As<SeqStmts>(owner->body_);
  if (!root) return nullptr;
  ForStmtPtr loop;
  for (const auto& stmt : root->stmts_) {
    if (const auto candidate = As<ForStmt>(stmt); candidate && !loop) {
      loop = candidate;
    } else if (!As<AssignStmt>(stmt) && !As<ReturnStmt>(stmt)) {
      return nullptr;
    }
  }
  const auto body = loop ? As<SeqStmts>(loop->body_) : nullptr;
  if (!body) return nullptr;
  const IfStmt* arm = nullptr;
  for (const auto& stmt : body->stmts_) {
    if (const auto branch = As<IfStmt>(stmt); branch && !arm) {
      if (branch->else_body_ &&
          !AllDirectStatements(*branch->else_body_, [](const auto& s) { return bool(As<YieldStmt>(s)); })) {
        return nullptr;
      }
      if (!AllDirectStatements(branch->then_body_, [](const auto& s) {
            return As<AssignStmt>(s) || As<EvalStmt>(s) || As<YieldStmt>(s);
          })) {
        return nullptr;
      }
      arm = branch.get();
    } else if (!As<AssignStmt>(stmt) && !As<YieldStmt>(stmt)) {
      return nullptr;
    }
  }
  return arm;
}

class RegionInventory {
 public:
  RegionInventory(ExactFiniteVecSync& analysis, const Footprints& footprints, const std::string& target,
                  const std::optional<std::pair<int64_t, int64_t>>& blocks)
      : analysis_(analysis), footprints_(footprints), target_(target), blocks_(blocks) {
    optional_arm_ = OptionalVisitArm(analysis_.owner);
    for (const auto& parameter : analysis_.owner->params_) {
      Bind(parameter);
    }
    Visit(analysis_.owner->body_, false, false);
  }

  const IfStmt* ActiveVisitArm() const { return analysis_.active_visit_prefix ? optional_arm_ : nullptr; }
  std::map<const Stmt*, Payload> payloads;
  std::map<const ForStmt*, LoopExtent> loops;
  std::map<const IfStmt*, size_t> guards;
  std::map<const IfStmt*, int64_t> loop_guards;

 private:
  ExactFiniteVecSync& analysis_;
  const Footprints& footprints_;
  const std::string& target_;
  std::optional<std::pair<int64_t, int64_t>> blocks_;
  std::set<const Stmt*> statements_;
  ExprPtr ready_block_;
  ForStmtPtr active_loop_;
  std::set<const Var*> bound_, definitions_;
  std::vector<const Var*> scope_;
  const IfStmt* optional_arm_ = nullptr;
  bool returned_ = false;
  size_t scalar_work_ = 0;

  void Bind(const VarPtr& variable) {
    CHECK(variable && definitions_.insert(variable.get()).second)
        << "Exact finite Vec requires unique SSA definitions";
    bound_.insert(variable.get());
    scope_.push_back(variable.get());
  }

  void RequireReady(const ExprPtr& value) {
    scalar_work_ +=
        CheckSyncScalarReadiness(value, [this](const VarPtr& var) { return bound_.count(var.get()); });
    CHECK(scalar_work_ <= kMaxScalarWork) << "Exact finite Vec scalar readiness work budget exceeded";
  }

  void VisitScope(const StmtPtr& stmt, bool inside_loop, bool inside_branch, const VarPtr& coordinate = {}) {
    const auto checkpoint = scope_.size();
    if (coordinate) {
      Bind(coordinate);
    }
    Visit(stmt, inside_loop, inside_branch);
    while (scope_.size() > checkpoint) {
      bound_.erase(scope_.back());
      scope_.pop_back();
    }
  }

  void Visit(const StmtPtr& stmt, bool inside_loop, bool inside_branch) {
    CHECK(statements_.size() < kMaxStatements && statements_.insert(stmt.get()).second)
        << "Exact finite Vec source size or duplicated statement exceeds its qualified contract";
    CHECK(!returned_) << "Exact finite Vec needs a terminal return";
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) {
        Visit(child, inside_loop, inside_branch);
      }
    } else if (const auto branch = As<IfStmt>(stmt)) {
      CHECK(branch->return_vars_.empty()) << "Exact finite Vec needs control-only branches";
      RequireReady(branch->condition_);
      BindGuard(branch);
      VisitScope(branch->then_body_, inside_loop, true);
      if (branch->else_body_) {
        VisitScope(*branch->else_body_, inside_loop, true);
      }
    } else if (const auto loop = As<ForStmt>(stmt)) {
      CHECK(!inside_loop) << "Exact finite Vec requires one original loop frame at a cut";
      RequireReady(loop->start_);
      RequireReady(loop->stop_);
      RequireReady(loop->step_);
      loops.emplace(loop.get(), Loop(loop));
      active_loop_ = loop;
      VisitScope(loop->body_, true, inside_branch, loop->loop_var_);
      active_loop_.reset();
    } else if (const auto assign = As<AssignStmt>(stmt)) {
      if (const auto call = As<Call>(assign->value_)) {
        for (const auto& argument : call->args_) {
          RequireReady(argument);
        }
        CHECK(backend::QualifyBufferSyncNonPayload(call, target_))
            << "Exact finite Vec requires descriptor and scalar definitions before payload effects";
        if (!inside_loop && !inside_branch && IsOp(call, "buffer.get_block_idx")) {
          // A launch guard may be needed at any cut in the final plan.
          CHECK(!ready_block_ && payloads.empty())
              << "Exact finite Vec needs one block coordinate dominating all payloads";
          ready_block_ = assign->var_;
        }
      } else {
        RequireReady(assign->value_);
      }
      Bind(assign->var_);
    } else if (const auto eval = As<EvalStmt>(stmt)) {
      const auto call = As<Call>(eval->expr_);
      CHECK(call) << "Exact finite Vec requires explicit operations";
      for (const auto& argument : call->args_) {
        RequireReady(argument);
      }
      if (!backend::QualifyBufferSyncNonPayload(call, target_)) {
        auto payload = footprints_.Lookup(stmt.get(), call);
        if (analysis_.active_visit_prefix) {
          // The trace counts active visits. Their source induction values can
          // have gaps, so ordinal-based affine disjointness cannot apply.
          for (auto& effect : payload.effects) {
            if (effect.gm.column) effect.gm.column->affine_frame = nullptr;
          }
        }
        payloads.emplace(stmt.get(), std::move(payload));
      }
    } else if (const auto ret = As<ReturnStmt>(stmt)) {
      CHECK(!inside_loop && !inside_branch) << "Exact finite Vec needs a root return";
      for (const auto& value : ret->value_) {
        RequireReady(value);
      }
      returned_ = true;
    } else {
      const auto yield = As<YieldStmt>(stmt);
      CHECK(yield && yield->value_.empty()) << "Unqualified exact finite Vec source control";
    }
  }

  void BindGuard(const IfStmtPtr& branch) {
    if (analysis_.active_visit_prefix) return;
    if (const auto equal = As<Eq>(branch->condition_);
        equal && active_loop_ && equal->left_ == active_loop_->loop_var_ && As<ConstInt>(equal->right_)) {
      const auto value = As<ConstInt>(equal->right_);
      loop_guards.emplace(branch.get(), value->value_);
      if (loops.at(active_loop_.get()).block_start) {
        CHECK(blocks_ && blocks_->second < std::numeric_limits<int64_t>::max() &&
              blocks_->second - blocks_->first < kMaxLaunchCases)
            << "Exact finite Vec launch-case budget exceeded";
        analysis_.block = active_loop_->start_;
      }
      return;
    }
    const auto predicate = As<Gt>(branch->condition_);
    const bool invariant = predicate && IsIndex(predicate->left_) && As<ConstInt>(predicate->right_) &&
                           std::find(analysis_.owner->params_.begin(), analysis_.owner->params_.end(),
                                     predicate->left_) != analysis_.owner->params_.end();
    if (!invariant && branch.get() == optional_arm_) {
      analysis_.active_visit_prefix = true;
      return;
    }
    CHECK(invariant) << "Exact finite Vec needs an immutable original integer guard";
    guards.emplace(branch.get(), Guard(branch->condition_));
  }

  size_t Guard(const ExprPtr& condition) {
    // A single original comparison has one truth value across its visits.
    // Reusing structurally equal comparisons avoids introducing impossible
    // transitions between guards on the same SSA formal.
    auto& predicates = analysis_.predicates;
    for (size_t i = 0; i < predicates.size(); ++i) {
      if (structural_equal(predicates[i], condition)) {
        return i;
      }
    }
    CHECK(predicates.size() < kFiniteVecPredicateLimit) << "Exact finite Vec predicate budget exceeded";
    predicates.push_back(condition);
    return predicates.size() - 1;
  }

  LoopExtent Loop(const ForStmtPtr& loop) {
    const auto step = As<ConstInt>(loop->step_), stop = As<ConstInt>(loop->stop_);
    CHECK(loop->kind_ == ForKind::Sequential && loop->hardware_loop_policy_ == HardwareLoopPolicy::Auto &&
          loop->iter_args_.empty() && loop->return_vars_.empty() && step && step->value_ > 0 && stop &&
          IsIndex(loop->loop_var_) && IsIndex(loop->start_) && IsIndex(loop->stop_) && IsIndex(loop->step_))
        << "Exact finite Vec needs a bounded forward INDEX loop with no data carries";
    auto lo = int64_t{0}, hi = int64_t{0};
    const auto start = As<ConstInt>(loop->start_);
    if (start) {
      lo = hi = start->value_;
    } else {
      CHECK(loop->start_ == ready_block_ && blocks_ && blocks_->first >= 0)
          << "Exact finite Vec loop start lacks a dominating bounded launch coordinate";
      analysis_.block_bounds = blocks_;
      std::tie(lo, hi) = *blocks_;
    }
    const auto count = [&](int64_t start) -> __int128 {
      return start >= stop->value_ ? 0 : (__int128(stop->value_) - start - 1) / step->value_ + 1;
    };
    const auto visits = count(lo);
    if (visits != count(hi) && optional_arm_) analysis_.active_visit_prefix = true;
    CHECK((analysis_.active_visit_prefix || visits == count(hi)) && visits <= kMaxVisits &&
          __int128(hi) + visits * step->value_ <= std::numeric_limits<int64_t>::max())
        << "Exact finite Vec loop count varies by invocation or exceeds its qualified bound";
    return {static_cast<int64_t>(visits), lo, step->value_, !start};
  }
};

bool IsTaken(const IfStmtPtr& branch, const RegionInventory& inventory, const ExactFiniteVecCase& activation,
             const ForStmtPtr& loop, int64_t visit) {
  if (const auto guard = inventory.loop_guards.find(branch.get()); guard != inventory.loop_guards.end()) {
    const auto& extent = inventory.loops.at(loop.get());
    const auto start = extent.block_start ? activation.block.value() : extent.start;
    const auto value = __int128(start) + __int128(extent.step) * visit;
    return value == guard->second;
  }
  return activation.predicate_mask & (size_t{1} << inventory.guards.at(branch.get()));
}

void Trace(const StmtPtr& stmt, const RegionInventory& inventory, ExactFiniteVecCase& activation,
           size_t& work, const ForStmtPtr& parent = nullptr, int64_t visit = 0) {
  CHECK(++work <= kMaxTraceWork) << "Exact finite Vec combined control expansion budget exceeded";
  if (const auto seq = As<SeqStmts>(stmt)) {
    for (const auto& child : seq->stmts_) {
      Trace(child, inventory, activation, work, parent, visit);
    }
  } else if (const auto branch = As<IfStmt>(stmt)) {
    if (branch.get() == inventory.ActiveVisitArm() || IsTaken(branch, inventory, activation, parent, visit)) {
      Trace(branch->then_body_, inventory, activation, work, parent, visit);
    } else if (branch->else_body_) {
      Trace(*branch->else_body_, inventory, activation, work, parent, visit);
    }
  } else if (const auto loop = As<ForStmt>(stmt)) {
    const auto count = inventory.loops.at(loop.get()).count;
    for (int64_t i = 0; i < count; ++i) {
      Trace(loop->body_, inventory, activation, work, loop, i);
    }
  } else if (const auto found = inventory.payloads.find(stmt.get()); found != inventory.payloads.end()) {
    CHECK(activation.occurrences.size() < kMaxPayloads) << "Exact finite Vec occurrence budget exceeded";
    activation.occurrences.push_back({stmt, parent, visit, found->second.pipe});
  }
}

void AnalyzeCase(ExactFiniteVecCase& activation, const RegionInventory& inventory) {
  FiniteSyncInput lower;
  std::vector<Demand> uncertain;
  const auto& trace = activation.occurrences;
  for (size_t b = 0; b < trace.size(); ++b) {
    lower.occurrences.push_back({trace[b].pipe, true, {}, {}});
    for (size_t a = 0; a < b; ++a) {
      switch (CompareEffects(inventory.payloads.at(trace[a].cut.get()), trace[a],
                             inventory.payloads.at(trace[b].cut.get()), trace[b])) {
        case Conflict::None:
          break;
        case Conflict::Mandatory:
          lower.prerequisites.emplace_back(a, b);
          break;
        case Conflict::Possible:
          uncertain.emplace_back(a, b);
          break;
      }
    }
  }
  auto order = AnalyzeFiniteSync(lower);
  // Both graphs use the finite service's native event graph. Every
  // uncertain hazard is forward, so testing the upper generators in the
  // lower closure is sufficient for equality of their entire closures.
  for (const auto& [a, b] : uncertain) {
    CHECK_SPAN(order.Precedes(a, true, b, false), trace[b].cut->span_)
        << "Possible physical conflict reaches an issue outside the mandatory/native closure";
  }
  activation.possible_conflicts = uncertain.size();
  activation.order = std::move(order);
}

}  // namespace

ExactFiniteVecSync AnalyzeExactFiniteVecSync(const FunctionPtr& owner, const std::string& target,
                                             std::optional<std::pair<int64_t, int64_t>> blocks,
                                             const SyncParameterBounds& parameters,
                                             const std::set<size_t>& isolated) {
  CHECK(owner && owner->func_type_ == FunctionType::AIV && owner->ir_stage_ == FunctionIRStage::Buffer)
      << "Exact finite Vec requires a placed AIV owner";
  backend::RequireLocalSyncExecutionContract(target);
  ExactFiniteVecSync result;
  result.owner = owner;
  const Footprints footprints(owner, target, blocks, parameters, isolated);
  const RegionInventory inventory(result, footprints, target, blocks);
  CHECK(!inventory.payloads.empty()) << "Exact finite Vec requires payload effects";
  // Footprint qualification can use the launch interval even for literal loops.
  // LowerSync must revalidate the interval of either proof after logical export.
  if (const auto applied = footprints.AppliedBlockBounds()) {
    result.block_bounds = applied;
  }
  const auto cases = size_t{1} << result.predicates.size();
  const auto blocks_to_visit = result.block ? *result.block_bounds : std::pair<int64_t, int64_t>{0, 0};
  size_t trace_work = 0;
  for (int64_t block = blocks_to_visit.first; block <= blocks_to_visit.second; ++block) {
    for (size_t mask = 0; mask < cases; ++mask) {
      auto& activation = result.cases.emplace_back();
      if (result.block) {
        activation.block = block;
      }
      activation.predicate_mask = mask;
      Trace(owner->body_, inventory, activation, trace_work);
      AnalyzeCase(activation, inventory);
    }
  }
  return result;
}

}  // namespace pypto::ir::sync
