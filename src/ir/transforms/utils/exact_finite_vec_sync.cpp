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
#include "src/ir/transforms/utils/finite_vec_active_rows.h"
#include "src/ir/transforms/utils/finite_vec_repeated_region.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"

namespace pypto::ir::sync {
namespace {

// This fallback expands only small regions. Separate limits bound source
// control, dynamic trace size and the number of immutable predicate cases.
constexpr int64_t kMaxVisits = 64;
constexpr size_t kMaxPayloads = 256;
constexpr size_t kMaxNestedPayloads = 512;
constexpr size_t kMaxStatements = 512;
constexpr size_t kMaxTraceWork = 65536;
constexpr int64_t kMaxLaunchCases = 64;
constexpr size_t kMaxScalarWork = 8192;
using Window = backend::BufferSyncByteWindow;

struct GmAxis {
  std::optional<SymbolicIntRange> origin;
  int64_t extent = 0;
};
struct GmWindow {
  const Expr* descriptor = nullptr;
  bool isolated = false;
  GmAxis row, column;
  ExprPtr row_coordinate;
  int64_t row_limit = 0, row_count = 0, row_alignment = 1;
  bool independent_visits = false;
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

// Row and column intervals are in one original dense GM descriptor. A common symbolic base
// cancels only after the shared control prover has established each affine
// expression and its non-wrapping source semantics.
bool DisjointAxis(const GmAxis& a, const ExactFiniteVecOccurrence& ao, const GmAxis& b,
                  const ExactFiniteVecOccurrence& bo) {
  if (!a.origin || !b.origin) {
    return false;
  }
  const auto& x = *a.origin;
  const auto& y = *b.origin;
  if (__int128(x.hi) + a.extent <= y.lo || __int128(y.hi) + b.extent <= x.lo) {
    return true;
  }
  auto relative = [](const auto& range, const auto& occurrence) -> std::optional<__int128> {
    if (!range.affine_frame) {
      return range.is_const() ? std::optional<__int128>(range.lo) : std::nullopt;
    }
    for (const auto& [frame, visit] : occurrence.frames) {
      if (frame.get() == range.affine_frame) {
        return __int128(range.affine_base) + __int128(range.affine_coeff) * visit;
      }
    }
    return std::nullopt;
  };
  if (x.modulus || y.modulus || !structural_equal(x.symbolic_base, y.symbolic_base)) {
    return false;
  }
  const auto lhs = relative(x, ao), rhs = relative(y, bo);
  return lhs && rhs && (*lhs + a.extent <= *rhs || *rhs + b.extent <= *lhs);
}

bool PossibleGmConflict(const GmWindow& a, const ExactFiniteVecOccurrence& ao, const GmWindow& b,
                        const ExactFiniteVecOccurrence& bo) {
  if (!a.descriptor || !b.descriptor) {
    return true;
  }
  if (a.descriptor != b.descriptor) {
    return !a.isolated && !b.isolated;
  }
  if (a.independent_visits && b.independent_visits && ao.loop == bo.loop && ao.visit != bo.visit) {
    return false;
  }
  return !DisjointAxis(a.row, ao, b.row, bo) && !DisjointAxis(a.column, ao, b.column, bo);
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
      if (mode != BufferAccess::None &&
          !(first == backend::VecFirstElement::RowReductionWithoutScratch && i == 1)) {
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
        result.column = {range, columns->value_};
      }
    }
    const auto row_capacity = As<ConstInt>(type->shape_[0]);
    const auto row_offset = FootprintRangeOperands(call)[0];
    const auto literal_rows = As<ConstInt>(shape->elements_[0]);
    const auto row_bound = literal_rows
                               ? std::optional<SymbolicIntRange>(
                                     {literal_rows->value_, literal_rows->value_, shape->elements_[0]})
                               : prover_.LookupAtCut(cut, shape->elements_[0]);
    // Dense full-pitch output vectors have one contiguous DMA burst. Wider
    // rows must keep the standard aligned ND column geometry above.
    const auto local = As<BufferType>(call->args_[IsOp(call, "buffer.load") ? 3 : 0]->GetType());
    const auto column_offset = As<ConstInt>(position);
    const bool dense_column = columns && capacity && columns->value_ == 1 && capacity->value_ == 1 &&
                              column_offset && column_offset->value_ == 0 &&
                              backend::IsColumnVectorBufferGeometry(local) && literal_rows &&
                              literal_rows->value_ > 0 && literal_rows->value_ % block_elements == 0;
    if (row_capacity && row_offset && literal_rows && literal_rows->value_ > 0 &&
        (result.column.origin || dense_column)) {
      result.row_coordinate = row_offset;
      result.row_count = literal_rows->value_;
      result.row_limit = row_capacity->value_;
      result.row_alignment = dense_column ? block_elements : 1;
    }
    if (row_capacity && row_bound && row_offset && (result.column.origin || dense_column)) {
      const auto row = prover_.LookupAtCut(cut, row_offset);
      if (row && row->lo >= 0 && row_bound->lo > 0 && row_bound->hi > 0 &&
          (!dense_column ||
           (row->congruence_base % block_elements == 0 && row->congruence_step % block_elements == 0)) &&
          __int128(row->hi) + row_bound->hi <= row_capacity->value_) {
        result.row = {row, row_bound->hi};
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
    nested_rows_ = RecognizeFiniteVecActiveRows(analysis_.owner, blocks);
    repeated_ = RecognizeFiniteVecRepeatedRegion(analysis_.owner, blocks);
    optional_arm_ = nested_rows_ ? nested_rows_->arm.get() : OptionalVisitArm(analysis_.owner);
    analysis_.nested_active_rows = nested_rows_.has_value();
    analysis_.masked_repeated_region = repeated_.has_value();
    analysis_.active_visit_prefix = analysis_.nested_active_rows || analysis_.masked_repeated_region;
    for (const auto& parameter : analysis_.owner->params_) {
      Bind(parameter);
    }
    Visit(analysis_.owner->body_, false, false);
    if (repeated_) ProveIndependentVisits();
  }

  const IfStmt* ActiveVisitArm() const { return analysis_.active_visit_prefix ? optional_arm_ : nullptr; }
  size_t PayloadBudget() const { return nested_rows_ || repeated_ ? kMaxNestedPayloads : kMaxPayloads; }
  std::set<const IfStmt*> implied;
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
  std::optional<FiniteVecActiveRows> nested_rows_;
  std::optional<FiniteVecRepeatedRegion> repeated_;
  std::map<const Expr*, ExprPtr> scalar_definitions_;
  bool inside_active_rows_ = false;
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
      const bool previous = inside_active_rows_;
      inside_active_rows_ |= nested_rows_ && branch == nested_rows_->arm;
      VisitScope(branch->then_body_, inside_loop, true);
      inside_active_rows_ = previous;
      if (branch->else_body_ && !implied.count(branch.get())) {
        VisitScope(*branch->else_body_, inside_loop, true);
      }
    } else if (const auto loop = As<ForStmt>(stmt)) {
      CHECK(!inside_loop || (inside_active_rows_ && nested_rows_ && active_loop_ == nested_rows_->outer &&
                             As<ConstInt>(loop->start_)))
          << "Exact finite Vec requires a bounded original frame at a nested row cut";
      RequireReady(loop->start_);
      RequireReady(loop->stop_);
      RequireReady(loop->step_);
      loops.emplace(loop.get(), Loop(loop));
      const auto previous = std::exchange(active_loop_, loop);
      VisitScope(loop->body_, true, inside_branch, loop->loop_var_);
      active_loop_ = previous;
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
        scalar_definitions_.emplace(assign->var_.get(), assign->value_);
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
        if (analysis_.active_visit_prefix && !analysis_.nested_active_rows) {
          // The trace counts active visits. Their source induction values can
          // have gaps, so ordinal-based affine disjointness cannot apply.
          for (auto& effect : payload.effects) {
            for (auto axis : {&effect.gm.row, &effect.gm.column}) {
              if (axis->origin) {
                axis->origin->affine_frame = nullptr;
              }
            }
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

  void ProveIndependentVisits() {
    struct Transfer {
      Effect* effect;
      std::vector<Window> rows;
    };
    std::vector<Transfer> transfers;
    for (auto& [cut, payload] : payloads) {
      for (auto& effect : payload.effects) {
        if (effect.space == MemorySpace::DDR) transfers.push_back({&effect, {}});
      }
    }
    size_t work = 0;
    const auto& frame = *repeated_;
    for (int64_t worker = frame.workers.first; worker <= frame.workers.second; ++worker) {
      const auto count = frame.Count(worker);
      for (auto& transfer : transfers) transfer.rows.clear();
      for (int64_t visit = 0; visit < count; ++visit) {
        FiniteVecCoordinateFold fold(scalar_definitions_, frame.block, frame.loop->loop_var_, worker,
                                     frame.Coordinate(worker, visit));
        for (auto& [effect, rows] : transfers) {
          const auto& gm = effect->gm;
          const auto origin = fold.At(gm.row_coordinate);
          CHECK(origin && gm.descriptor && *origin >= 0 && *origin % gm.row_alignment == 0 &&
                __int128(*origin) + gm.row_count <= gm.row_limit)
              << "Repeated finite Vec needs checked original GM row bands";
          rows.push_back({*origin, *origin + gm.row_count});
        }
      }
      for (const auto& a : transfers) {
        if (!a.effect->write) continue;
        for (const auto& b : transfers) {
          const auto& x = a.effect->gm;
          const auto& y = b.effect->gm;
          if (x.descriptor != y.descriptor) {
            CHECK(x.isolated || y.isolated) << "Repeated finite Vec has unresolved cross-formal GM alias";
            continue;
          }
          for (int64_t i = 0; i < count; ++i) {
            for (int64_t j = 0; j < count; ++j) {
              CHECK(++work <= 4 * 1024 * 1024) << "Repeated finite Vec GM geometry budget exceeded";
              CHECK(i == j || !Intersects(a.rows[i], b.rows[j]))
                  << "Repeated finite Vec has overlapping GM rows in distinct original visits";
            }
          }
        }
      }
    }
    for (auto& transfer : transfers) transfer.effect->gm.independent_visits = true;
  }

  void BindRepeatedGuard(const IfStmtPtr& branch) {
    const auto& masks = repeated_->masks;
    if (std::find(masks.begin(), masks.end(), branch) != masks.end()) {
      implied.insert(branch.get());
      return;
    }
    const auto canonical = RepeatedRegionMode(analysis_.owner, branch->condition_, scalar_definitions_);
    CHECK(canonical) << "Repeated finite Vec payload arm changes across original visits";
    guards.emplace(branch.get(), Guard(canonical));
  }

  void BindGuard(const IfStmtPtr& branch) {
    if (repeated_) {
      BindRepeatedGuard(branch);
      return;
    }
    if (nested_rows_) {
      if (branch == nested_rows_->arm) {
        return;
      }
      CHECK(inside_active_rows_ &&
            IsImpliedActiveRowGuard(*nested_rows_, branch->condition_, scalar_definitions_))
          << "Nested finite Vec guard has no active-row implication at its original cut";
      implied.insert(branch.get());
      return;
    }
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
           size_t& work, std::vector<std::pair<ForStmtPtr, int64_t>>& frames) {
  const auto parent = frames.empty() ? nullptr : frames.back().first;
  const auto visit = frames.empty() ? 0 : frames.back().second;
  CHECK(++work <= kMaxTraceWork) << "Exact finite Vec combined control expansion budget exceeded";
  if (const auto seq = As<SeqStmts>(stmt)) {
    for (const auto& child : seq->stmts_) {
      Trace(child, inventory, activation, work, frames);
    }
  } else if (const auto branch = As<IfStmt>(stmt)) {
    if (branch.get() == inventory.ActiveVisitArm() || inventory.implied.count(branch.get()) ||
        IsTaken(branch, inventory, activation, parent, visit)) {
      Trace(branch->then_body_, inventory, activation, work, frames);
    } else if (branch->else_body_) {
      Trace(*branch->else_body_, inventory, activation, work, frames);
    }
  } else if (const auto loop = As<ForStmt>(stmt)) {
    const auto count = inventory.loops.at(loop.get()).count;
    for (int64_t i = 0; i < count; ++i) {
      frames.emplace_back(loop, i);
      Trace(loop->body_, inventory, activation, work, frames);
      frames.pop_back();
    }
  } else if (const auto found = inventory.payloads.find(stmt.get()); found != inventory.payloads.end()) {
    CHECK(activation.occurrences.size() < inventory.PayloadBudget())
        << "Exact finite Vec occurrence budget exceeded";
    activation.occurrences.push_back({stmt, parent, visit, found->second.pipe, frames});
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
      std::vector<std::pair<ForStmtPtr, int64_t>> frames;
      Trace(owner->body_, inventory, activation, trace_work, frames);
      AnalyzeCase(activation, inventory);
    }
  }
  return result;
}

}  // namespace pypto::ir::sync
