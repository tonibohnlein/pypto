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
#include <array>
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

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_scalar_recipes.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/core/logging.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/verifier/verifier.h"
#include "src/ir/transforms/utils/finite_vec_activation_guard.h"
#include "src/ir/transforms/utils/finite_vec_active_rows.h"
#include "src/ir/transforms/utils/finite_vec_repeated_region.h"
#include "src/ir/transforms/utils/finite_vec_scalar_flow.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_region_import.h"
#include "src/ir/transforms/utils/sync_scalar_readiness.h"

namespace pypto::ir::sync {
namespace {

// This fallback expands bounded regions. Total dynamic work is bounded by
// kMaxPayloads and kMaxTraceWork rather than a low 64-visit ceiling.
constexpr int64_t kMaxVisits = 256;
constexpr size_t kMaxPayloads = 512;
constexpr size_t kMaxNestedPayloads = 512;
constexpr size_t kMaxScalarScanPayloads = 4096;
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
  const Expr* byte_root = nullptr;
  std::optional<GmTransferFootprint> transfer;
  bool isolated = false;
  GmAxis row, column;
  ExprPtr row_coordinate;
  int64_t row_limit = 0, row_count = 0, row_alignment = 1;
  bool independent_visits = false;
};

struct ScalarPoint {
  ExprPtr row, column;
  int64_t base, rows, columns, row_stride, column_stride, bytes;
};

struct Effect {
  MemorySpace space;
  bool write;
  std::optional<Window> must;
  std::optional<Window> may;
  GmWindow gm;
  std::optional<ScalarPoint> point = {};
};

struct Payload {
  PipeType pipe;
  std::vector<Effect> effects;
};

bool Intersects(const Window& a, const Window& b) { return a.begin < b.end && b.begin < a.end; }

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
  if (a.transfer && b.transfer && !a.transfer->MayOverlap(*b.transfer)) return false;
  if (a.descriptor != b.descriptor) {
    if (a.byte_root && a.byte_root == b.byte_root) return true;
    return !a.isolated && !b.isolated;
  }
  if (a.independent_visits && b.independent_visits && ao.loop == bo.loop && ao.visit != bo.visit) {
    return false;
  }
  return !DisjointAxis(a.row, ao, b.row, bo) && !DisjointAxis(a.column, ao, b.column, bo);
}

bool IsIndex(const ExprPtr& value) {
  const auto scalar = As<ScalarType>(value->GetType());
  return scalar && scalar->dtype_ == DataType::INDEX;
}

class Footprints {
 public:
  Footprints(const FunctionPtr& owner, const std::string& target,
             const std::optional<std::pair<int64_t, int64_t>>& blocks, const SyncParameterBounds& parameters,
             const std::set<size_t>& isolated, const SyncRegionImport* shared_import = nullptr)
      : owned_import_(shared_import && shared_import->MatchesBounds(owner, target, parameters, blocks)
                          ? nullptr
                          : std::make_unique<SyncRegionImport>(owner, target, parameters, blocks)),
        import_(owned_import_ ? *owned_import_ : *shared_import),
        prover_(import_.Prover()),
        resolver_(import_.Resolver(/*resolve_peer_slots=*/false)),
        valid_(import_.RuntimeValid()),
        nonempty_transfers_(valid_.NonEmptyTransfers()) {
    for (auto index : isolated) {
      CHECK(index < owner->params_.size()) << "Isolated GM formal index out of range";
    }
    for (const auto& formal : import_.GmFormals()) {
      if (isolated.count(formal.param_index) && formal.unique_base) {
        isolated_.insert(formal.param.get());
      }
    }
    import_.RequireBufferIRProperties();
    import_.RequireRuntimeValid();
  }

  std::optional<std::pair<int64_t, int64_t>> AppliedBlockBounds() const {
    return prover_.AppliedBlockBounds();
  }

  bool IsNonPayload(const CallPtr& call) const { return import_.IsNonPayload(call); }

  Payload Lookup(const Stmt* cut, const CallPtr& call, bool scalar_scans, bool crossing_bytes = false) const {
    const auto& operation = import_.QualifyCall(call);
    const auto& implementation = operation.Implementation();
    const auto first = implementation.FirstElement();
    const bool dma = first == backend::VecFirstElement::NonEmptyTransfer;
    const auto pattern =
        scalar_scans ? operation.VecBytePattern(0) : backend::VecNativeBytePattern::Enclosure;
    const bool point = pattern == backend::VecNativeBytePattern::ScalarPoint;
    const bool insert = pattern == backend::VecNativeBytePattern::InsertRow;
    CHECK(operation.VecBytePattern(0) != backend::VecNativeBytePattern::InsertRow || scalar_scans ||
          crossing_bytes)
        << "Finite Vec insertion needs scalar-scan or crossing byte-window resolution";
    CHECK_SPAN(point || valid_.ProvesNonemptyVecOperands(call), call->span_)
        << "Exact finite Vec needs positive active operand extents at the original cut";
    if (dma) RequirePositiveTransfer(call);

    Payload result{implementation.Pipe(), {}};
    resolver_.RequireWorkspaceSeparation(operation);
    if (insert) resolver_.RequireVecTransferPlacement(operation);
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
      const auto& contract = implementation.OperandContract(i);
      if (mode != BufferAccess::None &&
          !(first == backend::VecFirstElement::RowReductionWithoutScratch && i == 1)) {
        auto effect = Operand(cut, call, i, mode, dma, contract);
        // Parent crossings need the native byte window even when this child
        // proves its internal order without a scalar scan.
        if ((scalar_scans || crossing_bytes) && effect.space == MemorySpace::Vec) {
          if (point) {
            AddPoint(call, effect);
          } else {
            const auto exact = insert ? resolver_.ExactVecInsertRowWindow(operation, i)
                                      : DenseNativeWindow(call, i, operation.VecBytePattern(i));
            CHECK(!insert || exact) << "Finite Vec insertion needs an exact qualified native row interval";
            if (exact) effect.must = effect.may = exact;
          }
        }
        result.effects.push_back(std::move(effect));
      }
    }
    return result;
  }

 private:
  std::unique_ptr<SyncRegionImport> owned_import_;
  const SyncRegionImport& import_;
  const SyncControlRangeProver& prover_;
  const SyncFootprintResolver& resolver_;
  const BufferRuntimeValidAnalysis& valid_;
  std::unordered_set<const Call*> nonempty_transfers_;
  std::set<const Expr*> isolated_;

  GmWindow GmAccess(const Stmt* cut, const CallPtr& call, size_t index) const {
    GmWindow result;
    const auto* view = resolver_.ViewOf(call->args_[index]);
    if (!view || !view->gm_descriptor) {
      return result;
    }
    result.descriptor = view->gm_descriptor.get();
    result.byte_root = view->gm_byte_root.get();
    // The existing isolation proof covers the formal; it cannot separate two
    // handles derived from that formal.
    result.isolated = isolated_.count(result.byte_root);
    const auto access = IsOp(call, "buffer.load") ? BufferAccess::Read : BufferAccess::Write;
    result.transfer =
        resolver_.ResolveOperand(cut, call, index, access, MemorySpace::DDR, false, false).gm_transfer;
    const auto type = As<TensorType>(view->gm_descriptor->GetType());
    const auto shape = As<MakeTuple>(call->args_[2]);
    if (view->gm_descriptor != view->gm_byte_root || !backend::HasPackedNdGmLayout(type) ||
        type->shape_.size() != 2 || !backend::IsDenseBufferTransferDtype(type->dtype_) || !shape ||
        shape->elements_.size() != 2) {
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

  void AddPoint(const CallPtr& call, Effect& effect) const {
    const auto* view = resolver_.ViewOf(call->args_[0]);
    const auto layout = backend::GetBufferScalarPointLayout(view->type, call->args_[1]);
    const auto point = As<MakeTuple>(call->args_[1]);
    CHECK(layout && point && point->elements_.size() == 2 &&
          layout->row_stride * view->type->dtype_.GetByte() == view->row_pitch_bytes &&
          !resolver_.OverlapsDynamicValid(MemorySpace::Vec, *view->byte_hull))
        << "Finite scalar point requires its static native pitch and validity";
    const auto& shape = view->type->valid_shape_.empty() ? view->type->shape_ : view->type->valid_shape_;
    effect.point = ScalarPoint{point->elements_[0],
                               point->elements_[1],
                               view->base_byte_offset,
                               shape[0],
                               shape[1],
                               layout->row_stride,
                               layout->col_stride,
                               static_cast<int64_t>(view->type->dtype_.GetByte())};
  }

  std::optional<Window> DenseNativeWindow(const CallPtr& call, size_t i,
                                          backend::VecNativeBytePattern pattern) const {
    const auto& operand = call->args_[i];
    const auto type = As<BufferType>(operand->GetType());
    const auto* view = resolver_.ViewOf(operand);
    if (!type || !view || !view->byte_hull || !backend::IsAlignedDenseVecBufferGeometry(type, type->pad_))
      return std::nullopt;
    int64_t columns = 0;
    using Pattern = backend::VecNativeBytePattern;
    if (pattern == Pattern::Transfer) {
      const auto shape = As<MakeTuple>(call->args_[2]);
      if (!shape || shape->elements_.size() != 2 || !valid_.ProvesExactVecTransferShape(call))
        return std::nullopt;
      const auto rows = As<ConstInt>(shape->elements_[0]), cols = As<ConstInt>(shape->elements_[1]);
      if (!rows || !cols || rows->value_ != 1 || type->shape_[0] != 1 ||
          __int128(cols->value_) * type->dtype_.GetByte() % 32 != 0)
        return std::nullopt;
      columns = cols->value_;
    } else if (pattern == Pattern::StaticDense ||
               (pattern == Pattern::PaddedSingleRow && type->shape_[0] == 1 &&
                type->shape_ == type->valid_shape_)) {
      return resolver_.ExactFullWindow(operand);
    } else {
      return std::nullopt;
    }
    const auto bytes = type->dtype_.GetByte();
    const auto lo = __int128(view->base_byte_offset);
    const auto hi = lo + __int128(columns) * bytes;
    CHECK(columns > 0 && columns <= type->shape_[1] && lo >= view->byte_hull->begin &&
          hi <= view->byte_hull->end)
        << "Finite Vec native row access exceeds its placed storage";
    return Window{static_cast<int64_t>(lo), static_cast<int64_t>(hi)};
  }

  Effect Operand(const Stmt* cut, const CallPtr& call, size_t index, BufferAccess mode, bool dma,
                 const backend::BufferOperandSyncContract& contract) const {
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
    auto may = *view->byte_hull;
    if (contract.may_read && contract.read_granularity_bytes > 0) {
      const auto* selected = import_.SelectedBackend();
      const uint64_t ub_capacity =
          selected ? selected->GetMemSize(MemorySpace::Vec) : uint64_t{192 * 1024};
      may = WidenVecReadWindowForGranularity(*view, may, contract.read_granularity_bytes, ub_capacity);
    }
    std::optional<Window> must;
    if (contract.witnesses_first_element) {
      // Native qualification guarantees this element under the use-site
      // positivity proof. The full physical hull encloses tails and pitches.
      const auto origin = view->base_byte_offset;
      const auto end = __int128(origin) + buffer->dtype_.GetByte();
      CHECK(origin >= may.begin && end <= may.end)
          << "Exact finite Vec first-element witness exceeds the placed footprint";
      must = Window{origin, static_cast<int64_t>(end)};
    }
    return {MemorySpace::Vec, mode != BufferAccess::Read, must, may, {}};
  }
};

struct LoopExtent {
  int64_t count;
  int64_t start;
  int64_t step;
  bool block_start;
  std::optional<OriginalVisitFrame> worker_frame;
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
  const auto body = loop ? loop->body_->stmts_ : nullptr;
  if (!body) return nullptr;
  const IfStmt* arm = nullptr;
  for (const auto& stmt : body->stmts_) {
    if (const auto branch = As<IfStmt>(stmt); branch && !arm) {
      if (!branch->else_body_->stmts_->stmts_.empty()) {
        return nullptr;
      }
      if (!AllDirectStatements(branch->then_body_->stmts_,
                               [](const auto& s) { return As<AssignStmt>(s) || As<EvalStmt>(s); })) {
        return nullptr;
      }
      arm = branch.get();
    } else if (!As<AssignStmt>(stmt)) {
      return nullptr;
    }
  }
  return arm;
}

bool HasFiniteScalarPayload(const FunctionPtr& owner) {
  class Visitor final : public IRVisitor {
   public:
    bool found = false;

   protected:
    void VisitStmt_(const AssignStmtPtr& stmt) override {
      found |= IsOp(As<Call>(stmt->value_), "buffer.read");
    }
    void VisitExpr(const ExprPtr&) override {}
  } visits;
  visits.VisitFunction(owner);
  return visits.found;
}

class RegionInventory {
 public:
  RegionInventory(ExactFiniteVecSync& analysis, const Footprints& footprints, const std::string& target,
                  const std::optional<std::pair<int64_t, int64_t>>& blocks,
                  bool allow_worker_relative_counts)
      : analysis_(analysis), footprints_(footprints), target_(target), blocks_(blocks),
        allow_worker_relative_counts_(allow_worker_relative_counts) {
    nested_rows_ = RecognizeFiniteVecActiveRows(analysis_.owner, blocks);
    repeated_ = RecognizeFiniteVecRepeatedRegion(analysis_.owner, blocks);
    analysis_.scalar_scans = !nested_rows_ && !repeated_ && HasFiniteScalarPayload(analysis_.owner);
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
  size_t PayloadBudget() const {
    if (analysis_.scalar_scans) return kMaxScalarScanPayloads;
    return nested_rows_ || repeated_ ? kMaxNestedPayloads : kMaxPayloads;
  }
  std::set<const IfStmt*> implied;
  std::map<const Stmt*, Payload> payloads;
  std::map<const ForStmt*, LoopExtent> loops;
  std::map<const IfStmt*, size_t> guards;
  std::map<const IfStmt*, int64_t> loop_guards;
  std::set<const IfStmt*> value_arms;

 private:
  ExactFiniteVecSync& analysis_;
  const Footprints& footprints_;
  const std::string& target_;
  std::optional<std::pair<int64_t, int64_t>> blocks_;
  bool allow_worker_relative_counts_;
  std::set<const Stmt*> statements_;
  ExprPtr ready_block_;
  ForStmtPtr active_loop_;
  std::vector<ForStmtPtr> frames_;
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

  void VisitScope(const ControlFlowBodyPtr& body, bool inside_loop, bool inside_branch,
                  const ForStmtPtr& loop = {}) {
    const auto checkpoint = scope_.size();
    if (loop) {
      frames_.push_back(loop);
      Bind(loop->loop_var_);
      for (const auto& carry : loop->iter_args_) Bind(carry);
    }
    Visit(body->stmts_, inside_loop, inside_branch);
    CHECK(analysis_.scalar_scans || body->yield_values_.empty())
        << "Unqualified exact finite Vec source control";
    for (const auto& value : body->yield_values_) RequireReady(value);
    if (loop) {
      frames_.pop_back();
    }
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
      CHECK(analysis_.scalar_scans || branch->return_vars_.empty())
          << "Exact finite Vec needs control-only branches";
      RequireReady(branch->condition_);
      BindGuard(branch);
      const bool previous = inside_active_rows_;
      inside_active_rows_ |= nested_rows_ && branch == nested_rows_->arm;
      VisitScope(branch->then_body_, inside_loop, true);
      inside_active_rows_ = previous;
      if (branch->HasElse() && !implied.count(branch.get())) {
        VisitScope(branch->else_body_, inside_loop, true);
      }
      for (const auto& result : branch->return_vars_) BindScalarResult(result);
    } else if (const auto loop = As<ForStmt>(stmt)) {
      // A crossing query consumes original visit tuples directly. The
      // standalone emitter still requires its own qualified loop encoding.
      const bool concrete_crossing = analysis_.has_crossing_effects && !analysis_.active_visit_prefix &&
                                     As<ConstInt>(loop->start_) && As<ConstInt>(loop->stop_) &&
                                     As<ConstInt>(loop->step_);
      CHECK(!inside_loop || concrete_crossing ||
            (inside_active_rows_ && nested_rows_ && active_loop_ == nested_rows_->outer &&
             As<ConstInt>(loop->start_)))
          << "Exact finite Vec requires a bounded original frame at a nested row cut";
      RequireReady(loop->start_);
      RequireReady(loop->stop_);
      RequireReady(loop->step_);
      for (const auto& carry : loop->iter_args_) RequireReady(carry->initValue_);
      loops.emplace(loop.get(), Loop(loop));
      const auto previous = std::exchange(active_loop_, loop);
      VisitScope(loop->body_, true, inside_branch, loop);
      active_loop_ = previous;
      for (const auto& result : loop->return_vars_) BindScalarResult(result);
    } else if (const auto assign = As<AssignStmt>(stmt)) {
      if (const auto call = As<Call>(assign->value_)) {
        for (const auto& argument : call->args_) {
          RequireReady(argument);
        }
        if (analysis_.scalar_scans && IsOp(call, "buffer.read")) {
          CHECK(As<ScalarType>(assign->var_->GetType())) << "Finite Vec read must define one ready scalar";
          payloads.emplace(stmt.get(), footprints_.Lookup(stmt.get(), call, true));
        } else {
          CHECK(footprints_.IsNonPayload(call))
              << "Exact finite Vec requires descriptor and scalar definitions before payload effects";
        }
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
      if (!footprints_.IsNonPayload(call)) {
        auto payload =
            footprints_.Lookup(stmt.get(), call, analysis_.scalar_scans, analysis_.has_crossing_effects);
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
      CHECK(false) << "Unqualified exact finite Vec source control";
    }
    if (analysis_.has_crossing_effects && payloads.count(stmt.get())) {
      analysis_.original_frames.emplace(stmt.get(), frames_);
    }
  }

  void BindScalarResult(const VarPtr& result) {
    CHECK(analysis_.scalar_scans && As<ScalarType>(result->GetType()))
        << "Finite scan transport requires plain scalar results";
    Bind(result);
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
    if (analysis_.scalar_scans) {
      if (IsFiniteScalarValueRegion(branch)) {
        value_arms.insert(branch.get());
      } else if (!active_loop_) {
        guards.emplace(branch.get(), Guard(branch->condition_));
      }
      return;
    }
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
    const auto is_invariant_cmp = [&](const ExprPtr& expr) -> bool {
      const auto check = [&](const ExprPtr& lhs, const ExprPtr& rhs) {
        return IsIndex(lhs) && As<ConstInt>(rhs) &&
               std::find(analysis_.owner->params_.begin(), analysis_.owner->params_.end(), lhs) !=
                   analysis_.owner->params_.end();
      };
      if (const auto cmp = As<Gt>(expr)) return check(cmp->left_, cmp->right_);
      if (const auto cmp = As<Ge>(expr)) return check(cmp->left_, cmp->right_);
      if (const auto cmp = As<Lt>(expr)) return check(cmp->left_, cmp->right_);
      if (const auto cmp = As<Le>(expr)) return check(cmp->left_, cmp->right_);
      if (const auto cmp = As<Eq>(expr)) return check(cmp->left_, cmp->right_);
      if (const auto cmp = As<Ne>(expr)) return check(cmp->left_, cmp->right_);
      return false;
    };
    const bool invariant = is_invariant_cmp(branch->condition_);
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
          (analysis_.scalar_scans || (loop->iter_args_.empty() && loop->return_vars_.empty())) && step &&
          step->value_ > 0 && stop && IsIndex(loop->loop_var_) && IsIndex(loop->start_) &&
          IsIndex(loop->stop_) && IsIndex(loop->step_))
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
    if (analysis_.scalar_scans) {
      CHECK(start && loop->iter_args_.size() == loop->return_vars_.size() &&
            std::all_of(loop->iter_args_.begin(), loop->iter_args_.end(),
                        [](const auto& carry) { return As<ScalarType>(carry->GetType()) != nullptr; }))
          << "Exact finite scalar scans need fixed bounds and scalar-only recurrences";
    }
    const auto count = [&](int64_t start) -> __int128 {
      return start >= stop->value_ ? 0 : (__int128(stop->value_) - start - 1) / step->value_ + 1;
    };
    const auto visits = count(lo);
    if (visits != count(hi) && optional_arm_) analysis_.active_visit_prefix = true;
    const auto limit = analysis_.scalar_scans ? kFiniteScalarScanVisits : kMaxVisits;
    if (!start && visits != count(hi) && allow_worker_relative_counts_ && !analysis_.active_visit_prefix &&
        !analysis_.has_crossing_effects && !analysis_.scalar_scans) {
      CHECK(hi < std::numeric_limits<int64_t>::max() && hi - lo < kMaxLaunchCases)
          << "Worker-relative Vec launch interval exceeds the binding budget";
      const auto frame = OriginalVisitFrame::From(loop.get());
      INTERNAL_CHECK(frame) << "Missing original bounded INDEX frame";
      for (auto worker = lo; worker <= hi; ++worker) {
        CHECK(frame->Count(worker, limit))
            << "Worker-relative loop exceeds its visit budget or original INDEX representation";
      }
      analysis_.block = ready_block_;
      analysis_.worker_relative_counts = true;
      return {static_cast<int64_t>(visits), lo, step->value_, true, frame};
    }
    CHECK((analysis_.active_visit_prefix || visits == count(hi)) && visits <= limit &&
          __int128(hi) + visits * step->value_ <= std::numeric_limits<int64_t>::max())
        << "Exact finite Vec loop count varies by invocation or exceeds its qualified bound";
    return {static_cast<int64_t>(visits), lo, step->value_, !start, std::nullopt};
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
      Trace(branch->then_body_->stmts_, inventory, activation, work, frames);
    } else if (branch->HasElse()) {
      Trace(branch->else_body_->stmts_, inventory, activation, work, frames);
    }
  } else if (const auto loop = As<ForStmt>(stmt)) {
    const auto& extent = inventory.loops.at(loop.get());
    const auto count = extent.worker_frame
                           ? extent.worker_frame->Count(activation.block.value(), kMaxVisits).value()
                           : extent.count;
    for (int64_t i = 0; i < count; ++i) {
      frames.emplace_back(loop, i);
      Trace(loop->body_->stmts_, inventory, activation, work, frames);
      frames.pop_back();
    }
  } else if (const auto found = inventory.payloads.find(stmt.get()); found != inventory.payloads.end()) {
    CHECK(activation.occurrences.size() < inventory.PayloadBudget())
        << "Exact finite Vec occurrence budget exceeded";
    activation.occurrences.push_back({stmt, parent, visit, found->second.pipe, frames});
  }
}

class ScalarScanTrace {
 public:
  ScalarScanTrace(const RegionInventory& inventory, ExactFiniteVecCase& activation, size_t& work)
      : inventory_(inventory), activation_(activation), work_(work) {}

  std::vector<Payload> payloads;
  void Run(const StmtPtr& body) {
    FiniteScalarFacts facts;
    Read(body, facts);
  }

 private:
  const RegionInventory& inventory_;
  ExactFiniteVecCase& activation_;
  size_t& work_;
  std::vector<std::pair<ForStmtPtr, int64_t>> frames_;

  std::vector<ExprPtr> ReadRegion(const ControlFlowBodyPtr& body, FiniteScalarFacts& facts) {
    Read(body->stmts_, facts);
    std::vector<ExprPtr> values;
    for (const auto& value : body->yield_values_) {
      values.push_back(FiniteScalarValue(value, facts));
    }
    return values;
  }

  void Read(const StmtPtr& stmt, FiniteScalarFacts& facts) {
    CHECK(++work_ <= kMaxTraceWork) << "Exact scalar scans exceed the combined control budget";
    if (const auto seq = As<SeqStmts>(stmt)) {
      for (const auto& child : seq->stmts_) Read(child, facts);
      return;
    }
    if (const auto branch = As<IfStmt>(stmt)) {
      Branch(branch, facts);
    } else if (const auto loop = As<ForStmt>(stmt)) {
      Loop(loop, facts);
    } else {
      if (const auto found = inventory_.payloads.find(stmt.get()); found != inventory_.payloads.end()) {
        AddPayload(stmt, found->second, facts);
      }
      if (const auto assign = As<AssignStmt>(stmt); assign && As<ScalarType>(assign->var_->GetType())) {
        facts[assign->var_.get()] = FiniteScalarValue(assign->value_, facts);
      }
    }
  }

  void Branch(const IfStmtPtr& branch, FiniteScalarFacts& facts) {
    auto evaluate = [&](const ControlFlowBodyPtr& arm) {
      auto inside = facts;
      return ReadRegion(arm, inside);
    };
    std::vector<ExprPtr> results;
    if (const auto guard = inventory_.guards.find(branch.get()); guard != inventory_.guards.end()) {
      results = evaluate((activation_.predicate_mask & (size_t{1} << guard->second)) ? branch->then_body_
                                                                                     : branch->else_body_);
    } else if (const auto taken = As<ConstBool>(FiniteScalarValue(branch->condition_, facts))) {
      results = evaluate(taken->value_ ? branch->then_body_ : branch->else_body_);
    } else {
      CHECK(inventory_.value_arms.count(branch.get()))
          << "Finite scalar-dependent payload inside a scan has no original static case";
      results = JoinFiniteScalarValues(evaluate(branch->then_body_), evaluate(branch->else_body_));
    }
    AssignFiniteScalarResults(branch->return_vars_, results, facts);
  }

  void Loop(const ForStmtPtr& loop, FiniteScalarFacts& facts) {
    const auto& extent = inventory_.loops.at(loop.get());
    std::vector<ExprPtr> carried;
    for (const auto& it : loop->iter_args_) carried.push_back(FiniteScalarValue(it->initValue_, facts));
    for (int64_t i = 0; i < extent.count; ++i) {
      auto inside = facts;
      const auto coordinate = static_cast<int64_t>(__int128(extent.start) + __int128(i) * extent.step);
      inside.emplace(loop->loop_var_.get(),
                     std::make_shared<ConstInt>(coordinate, DataType::INDEX, loop->span_));
      for (size_t j = 0; j < carried.size(); ++j) inside[loop->iter_args_[j].get()] = carried[j];
      frames_.emplace_back(loop, i);
      carried = ReadRegion(loop->body_, inside);
      CHECK(carried.size() == loop->iter_args_.size()) << "Finite scan loop carry arity mismatch";
      frames_.pop_back();
    }
    AssignFiniteScalarResults(loop->return_vars_, carried, facts);
  }

  void AddPayload(const StmtPtr& stmt, Payload payload, const FiniteScalarFacts& facts) {
    CHECK(payloads.size() < inventory_.PayloadBudget()) << "Exact finite scalar scan payload budget exceeded";
    for (auto& effect : payload.effects) {
      if (!effect.point) continue;
      const auto& point = *effect.point;
      const auto row = As<ConstInt>(FiniteScalarValue(point.row, facts));
      const auto col = As<ConstInt>(FiniteScalarValue(point.column, facts));
      CHECK(row && col && row->value_ >= 0 && col->value_ >= 0 && row->value_ < point.rows &&
            col->value_ < point.columns)
          << "Finite scan scalar point lacks a static in-bounds coordinate";
      const auto begin = __int128(point.base) + (__int128(row->value_) * point.row_stride +
                                                 __int128(col->value_) * point.column_stride) *
                                                    point.bytes;
      CHECK(begin >= effect.may->begin && begin + point.bytes <= effect.may->end)
          << "Finite scan scalar point exceeds placed storage";
      effect.must = effect.may =
          Window{static_cast<int64_t>(begin), static_cast<int64_t>(begin + point.bytes)};
    }
    const auto loop = frames_.empty() ? nullptr : frames_.back().first;
    const auto visit = frames_.empty() ? 0 : frames_.back().second;
    activation_.occurrences.push_back({stmt, loop, visit, payload.pipe, frames_});
    payloads.push_back(std::move(payload));
  }
};

// Each source pipe completes in issue order. For a target access it is enough
// to retain the latest conflicting read and write of each pipe, even when
// thousands of earlier visits touch the same storage. Store one-based issue
// indices so zero denotes no preceding access.
using PipeFrontier = std::array<size_t, kPipeCount>;

class ByteAccessIndex {
 public:
  explicit ByteAccessIndex(const std::vector<int64_t>& boundaries)
      : boundaries_(boundaries), tree_(4 * boundaries.size()) {}

  size_t Latest(const Window& window) const {
    const auto [begin, end] = Range(window);
    return Query(1, 0, boundaries_.size() - 1, begin, end);
  }

  void Record(const Window& window, size_t issue) {
    const auto [begin, end] = Range(window);
    Update(1, 0, boundaries_.size() - 1, begin, end, issue);
  }

 private:
  struct Node {
    size_t full = 0;    // Latest access covering every byte of this node.
    size_t latest = 0;  // Latest access intersecting any byte of this node.
  };
  const std::vector<int64_t>& boundaries_;
  std::vector<Node> tree_;

  std::pair<size_t, size_t> Range(const Window& window) const {
    const auto offset = [&](int64_t byte) {
      return std::lower_bound(boundaries_.begin(), boundaries_.end(), byte) - boundaries_.begin();
    };
    return {offset(window.begin), offset(window.end)};
  }

  size_t Query(size_t node, size_t lo, size_t hi, size_t begin, size_t end) const {
    if (begin <= lo && hi <= end) return tree_[node].latest;
    auto result = tree_[node].full;
    const auto mid = lo + (hi - lo) / 2;
    if (begin < mid) result = std::max(result, Query(2 * node, lo, mid, begin, end));
    if (end > mid) result = std::max(result, Query(2 * node + 1, mid, hi, begin, end));
    return result;
  }

  void Update(size_t node, size_t lo, size_t hi, size_t begin, size_t end, size_t issue) {
    tree_[node].latest = issue;
    if (begin <= lo && hi <= end) {
      tree_[node].full = issue;
      return;
    }
    const auto mid = lo + (hi - lo) / 2;
    if (begin < mid) Update(2 * node, lo, mid, begin, end, issue);
    if (end > mid) Update(2 * node + 1, mid, hi, begin, end, issue);
  }
};

using AccessKind = std::pair<PipeType, bool>;  // Pipe and is-write.

std::optional<Window> LocalWindow(const Effect& effect, bool upper) {
  if (!upper) return effect.must;
  return effect.may.value_or(
      Window{std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()});
}

class FiniteConflictIndex {
 public:
  explicit FiniteConflictIndex(const std::vector<ExactFiniteVecOccurrence>& trace)
      : trace_(trace), gm_queries_left_(kMaxTraceWork + 16 * trace.size()) {}

  void CollectBounds(const Payload& payload) {
    for (const auto& effect : payload.effects) {
      if (effect.space == MemorySpace::DDR) continue;
      for (bool upper : {false, true}) {
        const auto window = LocalWindow(effect, upper);
        if (!window || window->begin >= window->end) continue;
        auto& points = coordinates_[effect.space];
        points.push_back(window->begin);
        points.push_back(window->end);
      }
    }
  }

  void FinishBounds() {
    for (auto& item : coordinates_) {
      auto& points = item.second;
      std::sort(points.begin(), points.end());
      points.erase(std::unique(points.begin(), points.end()), points.end());
    }
  }

  std::array<PipeFrontier, 2> Predecessors(const Payload& payload, size_t b) {
    std::array<PipeFrontier, 2> found{};
    for (const auto& effect : payload.effects) {
      if (effect.space == MemorySpace::DDR) {
        QueryExternal(effect, b, found[1]);
        continue;
      }
      for (bool upper : {false, true}) {
        const auto window = LocalWindow(effect, upper);
        const auto group = local_.find({effect.space, upper});
        if (!window || window->begin >= window->end || group == local_.end()) continue;
        for (const auto& [kind, index] : group->second) {
          if (effect.write || kind.second) {
            auto& rank = found[upper][static_cast<size_t>(kind.first)];
            rank = std::max(rank, index.Latest(*window));
          }
        }
      }
    }
    return found;
  }

  void Record(const Payload& payload, size_t b) {
    for (const auto& effect : payload.effects) {
      const AccessKind kind{payload.pipe, effect.write};
      if (effect.space == MemorySpace::DDR) {
        external_[kind].push_back({b, &effect.gm});
        continue;
      }
      for (bool upper : {false, true}) {
        const auto window = LocalWindow(effect, upper);
        if (!window || window->begin >= window->end) continue;
        auto& group = local_[{effect.space, upper}];
        auto& index = group.try_emplace(kind, coordinates_.at(effect.space)).first->second;
        index.Record(*window, b + 1);
      }
    }
  }

 private:
  const std::vector<ExactFiniteVecOccurrence>& trace_;
  std::map<MemorySpace, std::vector<int64_t>> coordinates_;
  std::map<std::pair<MemorySpace, bool>, std::map<AccessKind, ByteAccessIndex>> local_;
  struct GmAccess {
    size_t index;
    const GmWindow* window;
  };
  std::map<AccessKind, std::vector<GmAccess>> external_;
  size_t gm_queries_left_;

  // GM uses symbolic rows and columns. Search only prior GM accesses,
  // newest first per pipe, stopping at an already stronger predecessor.
  void QueryExternal(const Effect& effect, size_t b, PipeFrontier& found) {
    for (const auto& [kind, history] : external_) {
      if (!effect.write && !kind.second) continue;
      auto& latest = found[static_cast<size_t>(kind.first)];
      for (auto it = history.rbegin(); it != history.rend() && it->index + 1 > latest; ++it) {
        // Long sequences of disjoint symbolic rectangles can defeat a
        // reverse search. Once the case budget is spent, leave the current
        // candidate possible. Upper/lower closure equality still decides.
        if (gm_queries_left_ == 0) {
          latest = it->index + 1;
          break;
        }
        --gm_queries_left_;
        if (PossibleGmConflict(*it->window, trace_[it->index], effect.gm, trace_[b])) {
          latest = it->index + 1;
          break;
        }
      }
    }
  }
};

void AnalyzeCase(ExactFiniteVecCase& activation, const RegionInventory& inventory,
                 bool retain_crossing_effects, const std::vector<Payload>* scalar_payloads = nullptr) {
  FiniteSyncInput lower;
  std::vector<Demand> uncertain;
  const auto& trace = activation.occurrences;
  const auto access = [&](size_t i) -> const Payload& {
    return scalar_payloads ? scalar_payloads->at(i) : inventory.payloads.at(trace[i].cut.get());
  };
  FiniteConflictIndex index(trace);
  for (size_t i = 0; i < trace.size(); ++i) index.CollectBounds(access(i));
  index.FinishBounds();
  std::optional<size_t> previous_scalar;
  for (size_t b = 0; b < trace.size(); ++b) {
    const auto pipe = trace[b].pipe;
    if (scalar_payloads && pipe == PipeType::S) {
      if (previous_scalar) lower.native_order.emplace_back(*previous_scalar, b);
      previous_scalar = b;
    }
    lower.occurrences.push_back({pipe, true, {}, {}});
    const auto predecessors = index.Predecessors(access(b), b);
    index.Record(access(b), b);
    if (retain_crossing_effects) {
      for (const auto& effect : access(b).effects) {
        if (effect.space == MemorySpace::DDR) {
          activation.occurrences[b].writes_gm |= effect.write;
          activation.occurrences[b].reads_gm |= !effect.write;
        } else {
          activation.occurrences[b].local_effects.push_back(
              {effect.space, effect.write, effect.must, effect.may});
        }
      }
    }
    for (size_t p = 0; p < kPipeCount; ++p) {
      const auto mandatory = predecessors[0][p], possible = predecessors[1][p];
      CHECK_SPAN(mandatory <= possible, trace[b].cut->span_)
          << "Mandatory physical predecessor falls outside the possible conflict frontier";
      if (mandatory) lower.prerequisites.emplace_back(mandatory - 1, b);
      if (possible > mandatory) uncertain.emplace_back(possible - 1, b);
    }
  }
  // The upper frontier includes local enclosures and possible GM aliases.
  // Checking its latest producer per pipe proves containment of all earlier
  // generators by native completion order on that pipe.
  auto order = AnalyzeFiniteSync(lower);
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
                                             const std::set<size_t>& isolated, bool retain_crossing_effects,
                                             bool allow_worker_relative_counts,
                                             const SyncRegionImport* shared_import) {
  CHECK(owner && owner->func_type_ == FunctionType::AIV && owner->ir_stage_ == FunctionIRStage::Buffer)
      << "Exact finite Vec requires a placed AIV owner";
  backend::RequireLocalSyncExecutionContract(target);
  ExactFiniteVecSync result;
  result.owner = owner;
  result.has_crossing_effects = retain_crossing_effects;
  const Footprints footprints(owner, target, blocks, parameters, isolated, shared_import);
  const RegionInventory inventory(result, footprints, target, blocks, allow_worker_relative_counts);
  CHECK(!inventory.payloads.empty()) << "Exact finite Vec requires payload effects";
  for (const auto& [_, payload] : inventory.payloads) {
    for (const auto& effect : payload.effects) {
      if (effect.space != MemorySpace::DDR && !effect.must && !effect.point) {
        result.has_imprecise_operands = true;
      }
    }
  }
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
      if (result.scalar_scans) {
        ScalarScanTrace trace(inventory, activation, trace_work);
        trace.Run(owner->body_);
        AnalyzeCase(activation, inventory, retain_crossing_effects, &trace.payloads);
      } else {
        std::vector<std::pair<ForStmtPtr, int64_t>> frames;
        Trace(owner->body_, inventory, activation, trace_work, frames);
        AnalyzeCase(activation, inventory, retain_crossing_effects);
      }
    }
  }
  return result;
}

}  // namespace pypto::ir::sync
