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
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_layout_spec.h"
#include "pypto/backend/ascend/vec_to_mat_boundary.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/vec_to_mat_handoff.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/auto_layout/model.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/declared_allocation.h"
#include "pypto/ir/transforms/utils/implicit_vec_scratch.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/packed_fp4_cast.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/auto_layout/extraction_internal.h"
#include "src/ir/transforms/auto_layout/input_use.h"
#include "src/ir/transforms/auto_layout/nz_register_producer.h"
#include "src/ir/transforms/auto_layout/vec_pipe_storage.h"
#include "src/ir/transforms/auto_layout/vec_to_mat_cost.h"
#include "src/ir/transforms/utils/nz_mat_load_window.h"
#include "src/ir/transforms/utils/packed_fifo_sources.h"
#include "src/ir/transforms/utils/vec_fifo_source_facts.h"

namespace pypto {
namespace ir {
namespace auto_layout {

namespace detail {

namespace {

std::unordered_set<std::string> RegisteredOpNames(std::initializer_list<const char*> names) {
  std::unordered_set<std::string> registered;
  registered.reserve(names.size());
  const auto& registry = OpRegistry::GetInstance();
  for (const auto* name : names) {
    registered.insert(registry.GetOp(name)->name_);
  }
  return registered;
}

}  // namespace

std::string CleanName(const std::string& name_hint) { return auto_name::GetBaseName(name_hint); }

std::string TileLayoutPrefix(const ProgramPtr& program, const std::string& function, bool qualify_function,
                             std::optional<size_t> site) {
  const bool plain_name =
      !function.empty() && function.front() != '$' && function.find('.') == std::string::npos;
  if (site.has_value()) {
    const std::string index = std::to_string(*site);
    if (plain_name) {
      const std::string candidate = function + "_" + index;
      if (!program->GetFunction(candidate)) return candidate + ".";
    }
    // A length-prefixed name keeps the reserved namespace unambiguous even
    // for IR function names containing separators.
    return "$site." + std::to_string(function.size()) + "." + function + "." + index + ".";
  }
  if (!qualify_function) return {};
  if (plain_name) return function + ".";
  return "$func." + std::to_string(function.size()) + "." + function + ".";
}

TensorLayout TensorTypeLayout(const TensorTypePtr& tensor_type) {
  if (!tensor_type || !tensor_type->tensor_view_.has_value()) {
    return TensorLayout::ND;
  }
  return tensor_type->tensor_view_->layout;
}

std::vector<StmtPtr> IterChildStmts(const StmtPtr& stmt) {
  if (!stmt) {
    return {};
  }
  if (auto seq = As<SeqStmts>(stmt)) {
    return seq->stmts_;
  }
  if (auto control = As<ControlFlowStmt>(stmt)) {
    std::vector<StmtPtr> bodies;
    control->ForEachBody([&](const ControlFlowBodyPtr& body) { bodies.push_back(body->stmts_); });
    return bodies;
  }
  if (auto split = As<SplitAivScopeStmt>(stmt)) {
    return {split->body_};
  }
  if (auto scope = As<ScopeStmt>(stmt)) {
    return scope->body_ ? std::vector<StmtPtr>{scope->body_} : std::vector<StmtPtr>{};
  }
  return {};
}

std::optional<std::vector<int64_t>> StaticShape(const std::vector<ExprPtr>& exprs) {
  std::vector<int64_t> dims;
  dims.reserve(exprs.size());
  for (const auto& e : exprs) {
    auto ci = As<ConstInt>(e);
    if (!ci) {
      return std::nullopt;
    }
    dims.push_back(ci->value_);
  }
  return dims;
}

std::vector<std::pair<size_t, VarPtr>> TileOperands(const CallPtr& call) {
  std::vector<std::pair<size_t, VarPtr>> operands;
  for (size_t i = 0; i < call->args_.size(); ++i) {
    if (auto var = AsVarLike(call->args_[i]); var && As<TileType>(var->GetType())) {
      operands.emplace_back(i, std::move(var));
    }
  }
  return operands;
}

bool IsTileWorkspace(const CallPtr& call, size_t index) {
  const auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(call->op_->name_)) return false;
  const auto& op = registry.GetEntry(call->op_->name_);
  return op.IsWorkspaceArg(index) || op.GetLaneInvariantArgKind(index) == LaneInvariantArg::Scratch;
}

bool PreservesTileDescriptors(const CallPtr& call) {
  if (IsOp(call, "tile.reshape") || IsOp(call, "tile.reinterpret_view") || IsOp(call, "tile.full") ||
      IsDensePackedFp4DnCast(call)) {
    return true;
  }
  if (!IsOp(call, "tile.cast") || call->args_.empty()) return false;
  const auto source = As<TileType>(call->args_[0]->GetType());
  const auto result = As<TileType>(call->GetType());
  return source && result && (source->dtype_.IsPackedFp4() || result->dtype_.IsPackedFp4());
}

bool CanCopySingletonRowSum(const CallPtr& call) {
  if (!IsOp(call, "tile.row_sum") || call->args_.empty()) return false;
  const auto source = As<TileType>(call->args_[0]->GetType());
  const auto result = As<TileType>(call->GetType());
  if (!source || !result || source->dtype_ != result->dtype_ ||
      EffectiveTileLayout(source) != LayoutSpec::ColMajorFlat() ||
      EffectiveTileLayout(result) != LayoutSpec::ColMajorFlat()) {
    return false;
  }
  const auto dtype = source->dtype_;
  if (dtype != DataType::INT16 && dtype != DataType::INT32 && dtype != DataType::FP16 &&
      dtype != DataType::FP32) {
    return false;
  }
  const int bytes = DTypeByteWidthSafe(dtype);
  const auto shape = StaticShape(source->shape_);
  if (!shape || shape->size() != 2 || (*shape)[0] <= 1 || (*shape)[1] != 1 ||
      (*shape)[0] % (32 / bytes) != 0 || StaticShape(result->shape_) != shape) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*source);
  if (!view.stride.empty() || view.start_offset || view.compact != CompactMode::null ||
      view.pad != PadValue::null) {
    return false;
  }
  const auto valid = StaticShape(view.valid_shape);
  return valid && valid->size() == 2 && (*valid)[0] > 0 && (*valid)[0] <= (*shape)[0] && (*valid)[1] == 1 &&
         StaticShape(tile_view_semantics::GetEffectiveTileView(*result).valid_shape) == valid;
}

ValueNode VecTransposeGeometry(const TileTypePtr& tile) {
  ValueNode geometry;
  geometry.shape = StaticShape(tile->shape_).value_or(std::vector<int64_t>{});
  geometry.dtype = tile->dtype_;
  geometry.memory_space = tile->GetMemorySpace().value_or(MemorySpace::Vec);
  geometry.has_dense_vec_span = backend::HasDenseTileSpan(*tile);
  return geometry;
}

bool HasCanonicalRowStride(const TileView& view, const ValueNode& value) {
  return view.stride.size() == 2 && value.shape.size() == 2 &&
         value.current_layout == LayoutSpec::RowMajorFlat() && IsConstValue(view.stride[0], value.shape[1]) &&
         IsConstValue(view.stride[1], 1);
}

std::optional<size_t> TileBackingOperand(const CallPtr& call) {
  // TSETVAL returns its destination, including writes through an earlier alias.
  if (op_predicates::IsBufferAliasingViewOp(call->op_->name_) || IsOp(call, "tile.write")) {
    return 0;
  }
  return ResultAliasedArgIndex(call);
}

bool AliasesFirstTileOperand(const CallPtr& call) { return TileBackingOperand(call) == 0; }

const std::unordered_set<std::string>& RowReductionOps() {
  static const auto kOps = RegisteredOpNames({"tile.row_sum", "tile.row_max", "tile.row_min", "tile.row_prod",
                                              "tile.row_argmax", "tile.row_argmin"});
  return kOps;
}

const std::unordered_set<std::string>& ColReductionOps() {
  static const auto kOps = RegisteredOpNames({"tile.col_sum", "tile.col_max", "tile.col_min", "tile.col_prod",
                                              "tile.col_argmax", "tile.col_argmin"});
  return kOps;
}

const std::unordered_set<std::string>& OtherRowExpandOps() {
  static const auto kOps = RegisteredOpNames({"tile.row_expand", "tile.row_expand_sub", "tile.row_expand_mul",
                                              "tile.row_expand_div", "tile.row_expand_max",
                                              "tile.row_expand_min", "tile.row_expand_expdif"});
  return kOps;
}

const std::unordered_set<std::string>& ColExpandOps() {
  static const auto kOps = RegisteredOpNames(
      {"tile.col_expand", "tile.col_expand_mul", "tile.col_expand_add", "tile.col_expand_div",
       "tile.col_expand_sub", "tile.col_expand_max", "tile.col_expand_min", "tile.col_expand_expdif"});
  return kOps;
}

std::optional<TileLayout> RequiredInputTileLayout(const backend::Backend* be, const std::string& op_name,
                                                  size_t input_index) {
  if (be == nullptr) {
    return std::nullopt;
  }
  const auto* spec = be->GetTileLayoutSpec(op_name);
  if (spec == nullptr || input_index >= spec->input_layouts.size()) {
    return std::nullopt;
  }
  return spec->input_layouts[input_index];
}

}  // namespace detail

namespace {

using detail::CleanName;
using detail::ColExpandOps;
using detail::ColReductionOps;
using detail::IsTileWorkspace;
using detail::IterChildStmts;
using detail::OtherRowExpandOps;
using detail::RequiredInputTileLayout;
using detail::RowReductionOps;
using detail::StaticShape;
using detail::TileOperands;

/// Disjoint-set union keyed directly on `const Var*` pointer identity.
class VarUnionFind {
 public:
  const Var* Find(const Var* x) {
    if (x == nullptr) {
      return nullptr;
    }
    auto it = parent_.find(x);
    if (it == parent_.end()) {
      parent_.emplace(x, x);
      return x;
    }
    const Var* root = x;
    while (parent_[root] != root) {
      root = parent_[root];
    }
    const Var* cur = x;
    while (cur != root) {
      const Var* next = parent_[cur];
      parent_[cur] = root;
      cur = next;
    }
    return root;
  }

  const Var* Union(const Var* a, const Var* b) {
    const Var* ra = Find(a);
    const Var* rb = Find(b);
    if (ra == nullptr) return rb;
    if (rb == nullptr) return ra;
    if (ra != rb) {
      parent_[rb] = ra;
    }
    return ra;
  }

 private:
  std::unordered_map<const Var*, const Var*> parent_;
};

const backend::Backend* GetConfiguredBackend() {
  if (const auto* context = PassContext::Current()) return context->TryGetBackend();
  return backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr;
}

std::pair<std::vector<int64_t>, bool> TensorShapeWithDynamicFallback(const std::vector<ExprPtr>& exprs,
                                                                     int64_t default_dyn = 128) {
  std::vector<int64_t> dims;
  dims.reserve(exprs.size());
  bool is_static = true;
  for (const auto& e : exprs) {
    if (auto ci = As<ConstInt>(e)) {
      dims.push_back(ci->value_);
    } else {
      dims.push_back(default_dyn);
      is_static = false;
    }
  }
  return {std::move(dims), is_static};
}

std::optional<int64_t> EvalScalarExpr(const ExprPtr& expr,
                                      const std::unordered_map<const Var*, ExprPtr>& scalar_defs,
                                      int depth = 0) {
  if (!expr || depth > 64) {
    return std::nullopt;
  }
  if (auto ci = As<ConstInt>(expr)) {
    return ci->value_;
  }
  if (auto v = AsVarLike(expr)) {
    auto it = scalar_defs.find(v.get());
    if (it != scalar_defs.end()) {
      return EvalScalarExpr(it->second, scalar_defs, depth + 1);
    }
    return std::nullopt;
  }
  if (auto add = As<Add>(expr)) {
    auto lhs = EvalScalarExpr(add->left_, scalar_defs, depth + 1);
    auto rhs = EvalScalarExpr(add->right_, scalar_defs, depth + 1);
    return (lhs && rhs) ? std::optional<int64_t>(*lhs + *rhs) : std::nullopt;
  }
  if (auto sub = As<Sub>(expr)) {
    auto lhs = EvalScalarExpr(sub->left_, scalar_defs, depth + 1);
    auto rhs = EvalScalarExpr(sub->right_, scalar_defs, depth + 1);
    if (!lhs || !rhs) return std::nullopt;
    return *lhs - *rhs;
  }
  if (auto mul = As<Mul>(expr)) {
    auto lhs = EvalScalarExpr(mul->left_, scalar_defs, depth + 1);
    auto rhs = EvalScalarExpr(mul->right_, scalar_defs, depth + 1);
    return (lhs && rhs) ? std::optional<int64_t>(*lhs * *rhs) : std::nullopt;
  }
  if (auto fdiv = As<FloorDiv>(expr)) {
    auto lhs = EvalScalarExpr(fdiv->left_, scalar_defs, depth + 1);
    auto rhs = EvalScalarExpr(fdiv->right_, scalar_defs, depth + 1);
    if (!lhs || !rhs || *rhs <= 0) return std::nullopt;
    const int64_t quotient = *lhs / *rhs;
    return *lhs % *rhs < 0 ? quotient - 1 : quotient;
  }
  if (auto min_e = As<Min>(expr)) {
    auto lhs = EvalScalarExpr(min_e->left_, scalar_defs, depth + 1);
    auto rhs = EvalScalarExpr(min_e->right_, scalar_defs, depth + 1);
    return (lhs && rhs) ? std::optional<int64_t>(std::min(*lhs, *rhs)) : std::nullopt;
  }
  if (auto max_e = As<Max>(expr)) {
    auto lhs = EvalScalarExpr(max_e->left_, scalar_defs, depth + 1);
    auto rhs = EvalScalarExpr(max_e->right_, scalar_defs, depth + 1);
    return (lhs && rhs) ? std::optional<int64_t>(std::max(*lhs, *rhs)) : std::nullopt;
  }
  return std::nullopt;
}

int64_t RangeTripCount(int64_t start, int64_t stop, int64_t step) {
  if (step == 0 || (step > 0 && start >= stop) || (step < 0 && start <= stop)) return 0;
  const auto start_bits = static_cast<uint64_t>(start);
  const auto stop_bits = static_cast<uint64_t>(stop);
  const auto step_bits = static_cast<uint64_t>(step);
  const auto span = step > 0 ? stop_bits - start_bits : start_bits - stop_bits;
  const auto stride = step > 0 ? step_bits : uint64_t{0} - step_bits;
  return static_cast<int64_t>(
      std::min<uint64_t>(1 + (span - 1) / stride, std::numeric_limits<int64_t>::max()));
}

std::optional<int64_t> StaticForTripCount(const ForStmtPtr& op,
                                          const std::unordered_map<const Var*, ExprPtr>& scalar_defs) {
  const auto start = EvalScalarExpr(op->start_, scalar_defs);
  const auto stop = EvalScalarExpr(op->stop_, scalar_defs);
  const auto step = EvalScalarExpr(op->step_, scalar_defs);
  if (!start || !stop || !step || *step == 0) return std::nullopt;
  return RangeTripCount(*start, *stop, *step);
}

int64_t InvocationCount(int64_t enclosing, int64_t repetitions) {
  if (enclosing <= 0 || repetitions <= 0) return 0;
  constexpr int64_t max_count = std::numeric_limits<int64_t>::max();
  return enclosing > max_count / repetitions ? max_count : enclosing * repetitions;
}

void AccumulateInvocations(int64_t& total, int64_t count) {
  total += std::min(count, std::numeric_limits<int64_t>::max() - total);
}

bool IsTileMatmulOp(const CallPtr& call) {
  return IsOp(call, "tile.matmul") || IsOp(call, "tile.matmul_acc") || IsOp(call, "tile.matmul_bias");
}

bool IsTileMxMatmulOp(const CallPtr& call) {
  return IsOp(call, "tile.matmul_mx") || IsOp(call, "tile.matmul_mx_acc") ||
         IsOp(call, "tile.matmul_mx_bias");
}

bool IsWholeTensorFlatten(const CallPtr& call) {
  if (!IsOp(call, "tensor.reshape") || call->args_.size() < 2) {
    return false;
  }
  auto src_type = AsTensorTypeLike(call->args_[0]->GetType());
  if (!src_type) {
    return false;
  }
  auto src_shape = StaticShape(src_type->shape_);
  if (!src_shape.has_value()) {
    return false;
  }
  auto shape_tuple = As<MakeTuple>(call->args_[1]);
  if (!shape_tuple || shape_tuple->elements_.size() != 1) {
    return false;
  }
  auto flat_ext = As<ConstInt>(shape_tuple->elements_[0]);
  if (!flat_ext) {
    return false;
  }
  int64_t prod = 1;
  for (int64_t d : *src_shape) {
    if (d <= 0 || prod > std::numeric_limits<int64_t>::max() / d) return false;
    prod *= d;
  }
  return prod == flat_ext->value_;
}

// A whole flatten keeps the backing bytes but gives them a different logical
// index space. Follow ordinary SSA copies in the function. Any other exposure
// (including tuples, control-flow carries, and call/return boundaries) must
// preserve the backing's declared layout unless it only warms those bytes.
class WholeFlattenUses : public IRVisitor {
 public:
  std::unordered_set<ExprPtr> escaped_sources;

 private:
  void VisitStmt_(const AssignStmtPtr& assign) override {
    if (auto call = As<Call>(assign->value_); IsWholeTensorFlatten(call)) {
      flat_sources_.emplace(assign->var_.get(), call->args_[0]);
      IRVisitor::VisitExpr_(call);
      return;
    }
    if (auto rhs = AsVarLike(assign->value_)) {
      if (auto flat = flat_sources_.find(rhs.get()); flat != flat_sources_.end()) {
        flat_sources_.emplace(assign->var_.get(), flat->second);
        return;
      }
    }
    IRVisitor::VisitStmt_(assign);
  }

  void VisitVarLike_(const VarPtr& var) override {
    if (auto flat = flat_sources_.find(var.get()); flat != flat_sources_.end()) {
      escaped_sources.insert(flat->second);
    }
    IRVisitor::VisitVarLike_(var);
  }

  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "prefetch.async_prefetch") && call->args_.size() == 2 && AsVarLike(call->args_[0])) {
      // Only the flat source operand of async_prefetch is layout agnostic.
      VisitExpr(call->args_[1]);
      for (const auto& [_, attr] : call->attrs_) {
        ForEachAttrExpr(attr, [this](const ExprPtr& expr) { VisitExpr(expr); });
      }
      return;
    }
    // Normal pass input binds the reshape result to a Var. Treat an inline
    // reshape conservatively when there is no SSA descriptor to track.
    if (IsWholeTensorFlatten(call)) escaped_sources.insert(call->args_[0]);
    IRVisitor::VisitExpr_(call);
  }

  std::unordered_map<const Var*, ExprPtr> flat_sources_;
};

// OptimizeOrchTensors materializes inherited strides on sliced device formals.
// Selecting a complete matrix from a dense bank yields the same ND strides as
// an implicit matrix descriptor. A window into a wider plane keeps its pitch.
bool HasImplicitOrDenseNdStrides(const TensorType& tensor) {
  const auto& view = tensor.tensor_view_;
  if (!view || view->stride.empty()) return true;
  const size_t rank = tensor.shape_.size();
  if (view->layout != TensorLayout::ND || view->stride.size() != rank) return false;
  int64_t expected = 1;
  for (size_t i = rank; i > 0; --i) {
    const auto stride = As<ConstInt>(view->stride[i - 1]);
    const auto extent = As<ConstInt>(tensor.shape_[i - 1]);
    if (!stride || stride->value_ != expected || !extent || extent->value_ <= 0) return false;
    if (i > 1) {
      if (expected > std::numeric_limits<int64_t>::max() / extent->value_) return false;
      expected *= extent->value_;
    }
  }
  return true;
}

std::optional<std::vector<int64_t>> IsNzCompatibleTensorType(const TypePtr& type, size_t max_rank = 3) {
  if (IsA<DistributedTensorType>(type)) {
    return std::nullopt;
  }
  auto tensor_type = As<TensorType>(type);
  if (!tensor_type || tensor_view_semantics::IsNzBlocked(*tensor_type)) {
    return std::nullopt;
  }
  if (!HasImplicitOrDenseNdStrides(*tensor_type) ||
      (tensor_type->tensor_view_ &&
       (tensor_type->tensor_view_->c0 || !tensor_type->tensor_view_->valid_shape.empty()))) {
    return std::nullopt;
  }
  auto shape = StaticShape(tensor_type->shape_);
  if (!shape || shape->size() < 2 || shape->size() > max_rank ||
      std::any_of(shape->begin(), shape->end(), [](int64_t extent) { return extent <= 0; })) {
    return std::nullopt;
  }
  if (!IsNzCompatibleShape({(*shape)[shape->size() - 2], shape->back()}, tensor_type->dtype_)) {
    return std::nullopt;
  }
  return shape;
}

bool HasDenseLogicalInputLayout(const TensorTypePtr& tensor) {
  if (!tensor || IsA<DistributedTensorType>(tensor) || tensor->dtype_.IsPackedFp4()) return false;
  const auto& view = tensor->tensor_view_;
  return !view || ((view->layout == TensorLayout::ND || view->layout == TensorLayout::NZ) &&
                   !view->nz_blocked && !view->c0 && HasImplicitOrDenseNdStrides(*tensor) &&
                   view->valid_shape.empty() && view->pad == PadValue::null);
}

bool IsAlignedSingletonMatrixShape(const std::vector<int64_t>& shape, DataType dtype) {
  if (shape.size() <= 2 || !std::all_of(shape.begin(), shape.end() - 2, [](int64_t dim) { return dim == 1; }))
    return false;
  const int64_t rows = shape[shape.size() - 2];
  const int64_t cols = shape.back();
  if (!IsNzCompatibleShape({rows, cols}, dtype)) return false;
  return rows <= std::numeric_limits<int64_t>::max() / cols / DTypeByteWidth(dtype);
}

bool IsNzCompatibleTensorSliceCall(const CallPtr& call, const TypePtr& tensor_type, size_t max_rank = 3) {
  auto shape = IsNzCompatibleTensorType(tensor_type, max_rank);
  auto tt = As<TensorType>(tensor_type);
  if (!shape.has_value() || !tt || call->args_.size() < 3) {
    return false;
  }
  const size_t rank = shape->size();
  auto shapes_arg = As<MakeTuple>(call->args_[1]);
  auto offsets_arg = As<MakeTuple>(call->args_[2]);
  if (!shapes_arg || !offsets_arg || shapes_arg->elements_.size() != rank ||
      offsets_arg->elements_.size() != rank) {
    return false;
  }
  auto shapes_static = StaticShape(shapes_arg->elements_);
  if (!shapes_static || (*shapes_static)[rank - 2] != (*shape)[rank - 2] ||
      (*shapes_static)[rank - 1] != (*shape)[rank - 1]) {
    return false;
  }
  if (!IsConstValue(offsets_arg->elements_[rank - 2], 0) ||
      !IsConstValue(offsets_arg->elements_[rank - 1], 0)) {
    return false;
  }
  // NZ blocking folds the leading axes into one batch coordinate. After any
  // leading axis spans multiple planes, the more minor axes must remain whole
  // for this window to denote a contiguous run of complete matrices.
  bool spans_planes = false;
  for (size_t axis = 0; axis + 2 < rank; ++axis) {
    const int64_t count = (*shapes_static)[axis];
    const int64_t extent = (*shape)[axis];
    if (count <= 0 || count > extent ||
        (spans_planes && (count != extent || !IsConstValue(offsets_arg->elements_[axis], 0)))) {
      return false;
    }
    if (auto offset = As<ConstInt>(offsets_arg->elements_[axis]);
        offset && (offset->value_ < 0 || offset->value_ > extent - count)) {
      return false;
    }
    spans_planes |= count > 1;
  }
  if (call->args_.size() >= 4) {
    if (auto valid_arg = As<MakeTuple>(call->args_[3]); valid_arg && !valid_arg->elements_.empty()) {
      if (valid_arg->elements_.size() != rank || StaticShape(valid_arg->elements_) != shapes_static) {
        return false;
      }
    }
  }
  if (call->args_.size() >= 5) {
    auto drop_arg = As<MakeTuple>(call->args_[4]);
    if (!drop_arg) {
      return false;
    }
    for (const auto& d_expr : drop_arg->elements_) {
      auto ci = As<ConstInt>(d_expr);
      if (!ci || ci->value_ < 0 || ci->value_ + 2 >= static_cast<int64_t>(rank) ||
          (*shapes_static)[ci->value_] != 1) {
        return false;
      }
    }
  }
  return true;
}

/// Owns scalar fact maps and builds `tensor_view_semantics::NzOffsetFacts` cleanly.
struct NzFactContext {
  std::unordered_map<const Var*, ExprPtr> scalar_defs;
  std::unordered_map<const Var*, scalar_offset_facts::LoopRange> loop_ranges;
  std::unordered_set<const Var*> non_neg_vars;
  VarPtr non_neg_placeholder;

  NzFactContext()
      : non_neg_placeholder(std::make_shared<Var>(
            "_nz_nonneg_param", std::make_shared<ScalarType>(DataType::INDEX), Span::unknown())) {
    non_neg_vars.insert(non_neg_placeholder.get());
  }

  void SeedParamStep(const VarPtr& param, int64_t step) {
    if (step > 1 && (step % 8) == 0) {
      non_neg_vars.insert(param.get());
      scalar_defs[param.get()] =
          MakeMul(non_neg_placeholder, std::make_shared<ConstInt>(step, DataType::INDEX, Span::unknown()),
                  Span::unknown());
    }
  }

  [[nodiscard]] tensor_view_semantics::NzOffsetFacts Facts() const {
    tensor_view_semantics::NzOffsetFacts facts;
    facts.definition = [this](const VarPtr& v) -> ExprPtr {
      auto it = scalar_defs.find(v.get());
      return it == scalar_defs.end() ? nullptr : it->second;
    };
    facts.loop_range = [this](const VarPtr& v) -> scalar_offset_facts::LoopRange {
      auto it = loop_ranges.find(v.get());
      return it == loop_ranges.end() ? scalar_offset_facts::LoopRange{} : it->second;
    };
    facts.is_non_negative = [this](const VarPtr& v) { return non_neg_vars.count(v.get()) != 0; };
    return facts;
  }
};

bool CheckNzDivisibleAndNonNeg(const ExprPtr& expr, int64_t divisor,
                               const tensor_view_semantics::NzOffsetFacts& facts) {
  if (auto ci = As<ConstInt>(expr)) {
    return ci->value_ >= 0 && (ci->value_ % divisor) == 0;
  }
  int mul_budget = tensor_view_semantics::kNzDivideStepBudget;
  int sign_budget = tensor_view_semantics::kNzDivideStepBudget;
  return tensor_view_semantics::IsProvableMultipleOf(expr, divisor, facts, &mul_budget) &&
         tensor_view_semantics::IsProvableNonNegative(expr, facts, &sign_budget);
}

bool IsNzCompatibleValidShape(const ExprPtr& valid_arg, size_t rank, int c0,
                              const tensor_view_semantics::NzOffsetFacts& facts) {
  auto vt = As<MakeTuple>(valid_arg);
  if (!vt || vt->elements_.size() != rank) {
    return false;
  }
  for (size_t i = 0; i + 2 < rank; ++i) {
    auto ci = As<ConstInt>(vt->elements_[i]);
    if (!ci || ci->value_ <= 0) {
      return false;
    }
  }
  auto v_cols = As<ConstInt>(vt->elements_[rank - 1]);
  if (!v_cols || v_cols->value_ <= 0 || (v_cols->value_ % c0) != 0) {
    return false;
  }
  const ExprPtr& v_rows = vt->elements_[rank - 2];
  if (auto ci = As<ConstInt>(v_rows)) {
    return ci->value_ > 0 && (ci->value_ % 16) == 0;
  }
  int budget = tensor_view_semantics::kNzDivideStepBudget;
  return tensor_view_semantics::IsProvableMultipleOf(v_rows, 16, facts, &budget);
}

// Codegen reads valid_shape, which may describe fewer elements than the
// allocated tile. Use the nominal extent as an upper bound on a symbolic tail.
std::optional<std::vector<int64_t>> MatLoadShape(const TensorTypePtr& tensor, const MakeTuplePtr& nominal,
                                                 const MakeTuplePtr& valid) {
  if (!tensor || !nominal || !valid || valid->elements_.size() != nominal->elements_.size()) {
    return std::nullopt;
  }
  auto shape = StaticShape(nominal->elements_);
  if (!shape) return std::nullopt;
  for (size_t i = 0; i < shape->size(); ++i) {
    if (const auto extent = As<ConstInt>(valid->elements_[i])) (*shape)[i] = extent->value_;
  }
  if (tensor_view_semantics::IsNzBlocked(*tensor)) {
    if (shape->size() != tensor_view_semantics::kNzBlockedRank) return std::nullopt;
    const auto& dims = *shape;
    return std::vector<int64_t>{dims[0], dims[2] * dims[3], dims[1] * dims[4]};
  }
  return shape;
}

bool IsNzCompatibleTileLoadCall(const CallPtr& call, const TypePtr& tensor_type,
                                const tensor_view_semantics::NzOffsetFacts& facts,
                                const LayoutCostModel& model) {
  auto shape = IsNzCompatibleTensorType(tensor_type);
  auto tt = As<TensorType>(tensor_type);
  if (!shape.has_value() || !tt || call->args_.size() < 3) {
    return false;
  }
  const MemorySpace target_mem = GetMemorySpaceKwarg(call->kwargs_, "target_memory", MemorySpace::Vec);
  if (target_mem != MemorySpace::Mat && target_mem != MemorySpace::Vec) {
    return false;
  }
  const size_t rank = shape->size();
  auto offsets_arg = As<MakeTuple>(call->args_[1]);
  auto shapes_arg = As<MakeTuple>(call->args_[2]);
  if (!offsets_arg || !shapes_arg || offsets_arg->elements_.size() != rank ||
      shapes_arg->elements_.size() != rank) {
    return false;
  }
  auto shapes_static = StaticShape(shapes_arg->elements_);
  auto c0_opt = TryC0Elements(tt->dtype_);
  if (!shapes_static.has_value() || !c0_opt.has_value() || *c0_opt <= 0 ||
      !IsNzCompatibleShape(*shapes_static, tt->dtype_)) {
    return false;
  }
  const int c0 = *c0_opt;
  if (target_mem == MemorySpace::Vec) {
    if (rank == 3 && (*shapes_static)[0] != 1) {
      return false;
    }
    for (size_t i = 0; i + 2 < rank; ++i) {
      int budget = tensor_view_semantics::kNzDivideStepBudget;
      if (!tensor_view_semantics::IsProvableNonNegative(offsets_arg->elements_[i], facts, &budget)) {
        return false;
      }
    }
  }
  if (!CheckNzDivisibleAndNonNeg(offsets_arg->elements_[rank - 2], 16, facts) ||
      !CheckNzDivisibleAndNonNeg(offsets_arg->elements_[rank - 1], c0, facts)) {
    return false;
  }
  MakeTuplePtr part_tuple = shapes_arg;
  if (call->args_.size() >= 4) {
    if (target_mem == MemorySpace::Vec) {
      auto valid_arg = As<MakeTuple>(call->args_[3]);
      if (!valid_arg || StaticShape(valid_arg->elements_) != shapes_static) {
        return false;
      }
      part_tuple = valid_arg;
    } else {
      if (!IsNzCompatibleValidShape(call->args_[3], rank, c0, facts)) {
        return false;
      }
      part_tuple = As<MakeTuple>(call->args_[3]);
    }
  }
  const auto window = NzLoadWindow(tt, part_tuple);
  // Vec transfers keep their independent conservative gap restriction.
  const auto encoding =
      target_mem == MemorySpace::Mat ? model.GetNzMatLoadEncoding() : backend::NzMatLoadEncoding::Gap16;
  return window && backend::NzMatLoadInstructions(encoding, *window).has_value();
}

// Alignment is established by the caller. Match the lowering proof before offering NZ.
bool NzStoreWindowFits(const MakeTuplePtr& offsets, const TensorTypePtr& tensor, const TileTypePtr& tile,
                       const tensor_view_semantics::NzOffsetFacts& facts) {
  const auto& span = offsets->span_;
  const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, span);
  for (size_t axis = 0; axis + 2 < tensor->shape_.size(); ++axis) {
    if (!scalar_offset_facts::IsProvableWindowWithin(offsets->elements_[axis], one, tensor->shape_[axis],
                                                     facts)) {
      return false;
    }
  }
  const auto physical =
      tensor_view_semantics::BlockNzOffsets(offsets->elements_, tensor->shape_, tensor->dtype_, span, facts);
  const auto sizes = tensor_view_semantics::NzStorePartitionShape(tile->shape_, tensor->dtype_, span);
  const auto parent = tensor_view_semantics::BlockNzShape(tensor->shape_, tensor->dtype_, span);
  return !tensor_view_semantics::FirstUnprovenNzStoreAxis(physical, sizes, parent, facts, span);
}

// Both store engines must write one full tile per window, with unit
// leading extents. The callers prove engine-specific alignment before
// checking physical bounds with NzStoreWindowFits.
MakeTuplePtr NzStoreOffsets(const CallPtr& call, size_t rank, const std::vector<int64_t>& tile_shape,
                            const tensor_view_semantics::NzOffsetFacts& facts) {
  if (GetIntKwarg(call->kwargs_, "atomic", 0) != 0 || call->HasKwarg("pre_quant") ||
      call->GetKwarg<bool>("pre_relu", false)) {
    return nullptr;
  }
  auto offsets_arg = As<MakeTuple>(call->args_[1]);
  if (!offsets_arg || offsets_arg->elements_.size() != rank) {
    return nullptr;
  }
  if (call->args_.size() == 4) {
    auto win_arg = As<MakeTuple>(call->args_[3]);
    if (!win_arg) {
      return nullptr;
    }
    auto win_shape = StaticShape(win_arg->elements_);
    std::vector<int64_t> expected_win(rank - 2, 1);
    expected_win.push_back(tile_shape[0]);
    expected_win.push_back(tile_shape[1]);
    if (!win_shape.has_value() || *win_shape != expected_win) {
      return nullptr;
    }
  }
  for (size_t i = 0; i + 2 < rank; ++i) {
    int budget = tensor_view_semantics::kNzDivideStepBudget;
    if (!tensor_view_semantics::IsProvableNonNegative(offsets_arg->elements_[i], facts, &budget)) {
      return nullptr;
    }
  }
  return offsets_arg;
}

bool IsNzCompatibleVecTileStoreCall(const CallPtr& call, const TypePtr& tensor_type,
                                    const tensor_view_semantics::NzOffsetFacts& facts) {
  auto shape = IsNzCompatibleTensorType(tensor_type);
  auto tt = As<TensorType>(tensor_type);
  if (!shape.has_value() || !tt || (call->args_.size() != 3 && call->args_.size() != 4)) {
    return false;
  }
  auto tile_type = As<TileType>(call->args_[0]->GetType());
  if (!tile_type || tile_type->GetMemorySpace() != MemorySpace::Vec || tile_type->dtype_ != tt->dtype_) {
    return false;
  }
  auto tile_shape = StaticShape(tile_type->shape_);
  if (!tile_shape.has_value() || tile_shape->size() != 2) {
    return false;
  }
  if (tile_type->tile_view_.has_value() && !tile_type->tile_view_->valid_shape.empty() &&
      StaticShape(tile_type->tile_view_->valid_shape) != tile_shape) {
    return false;
  }
  auto c0_opt = TryC0Elements(tt->dtype_);
  if (!c0_opt.has_value()) {
    return false;
  }
  const int c0 = *c0_opt;
  if ((*tile_shape)[0] <= 0 || ((*tile_shape)[0] % 16) != 0 || (*tile_shape)[1] <= 0 ||
      ((*tile_shape)[1] % c0) != 0) {
    return false;
  }
  const size_t rank = shape->size();
  const auto offsets_arg = NzStoreOffsets(call, rank, *tile_shape, facts);
  if (!offsets_arg) return false;
  return CheckNzDivisibleAndNonNeg(offsets_arg->elements_[rank - 2], 16, facts) &&
         CheckNzDivisibleAndNonNeg(offsets_arg->elements_[rank - 1], c0, facts) &&
         NzStoreWindowFits(offsets_arg, tt, tile_type, facts);
}

bool IsNzCompatibleTileStoreCall(const CallPtr& call, const TypePtr& tensor_type,
                                 const tensor_view_semantics::NzOffsetFacts& facts,
                                 const LayoutCostModel& model) {
  auto tile_type = !call->args_.empty() ? As<TileType>(call->args_[0]->GetType()) : nullptr;
  if (tile_type && tile_type->GetMemorySpace() == MemorySpace::Vec) {
    return IsNzCompatibleVecTileStoreCall(call, tensor_type, facts);
  }
  auto shape = IsNzCompatibleTensorType(tensor_type);
  auto tt = As<TensorType>(tensor_type);
  if (!shape.has_value() || !tt || (call->args_.size() != 3 && call->args_.size() != 4)) {
    return false;
  }
  if (!tile_type || tile_type->dtype_ != DataType::FP32 || tt->dtype_ != DataType::FP32 ||
      tile_type->GetMemorySpace() != MemorySpace::Acc ||
      EffectiveTileLayout(tile_type) != LayoutSpec::FractalAccNZ()) {
    return false;
  }
  auto tile_shape = StaticShape(tile_type->shape_);
  if (!tile_shape.has_value() || tile_shape->size() != 2) {
    return false;
  }
  if (tile_type->tile_view_.has_value() && !tile_type->tile_view_->valid_shape.empty() &&
      StaticShape(tile_type->tile_view_->valid_shape) != tile_shape) {
    return false;
  }
  const size_t rank = shape->size();
  // AutoLayout runs after matmul tiling. Bound the tile written by this call,
  // which may cover only part of a wider destination's column axis.
  if ((*tile_shape)[0] <= 0 || ((*tile_shape)[0] % 16) != 0 || (*tile_shape)[0] > 65535 ||
      !model.SupportsAccNzStoreColumns((*tile_shape)[1]) || ((*tile_shape)[1] % 16) != 0 ||
      (*tile_shape)[0] != (*shape)[rank - 2]) {
    return false;
  }
  const auto offsets_arg = NzStoreOffsets(call, rank, *tile_shape, facts);
  if (!offsets_arg) return false;
  if (!IsConstValue(offsets_arg->elements_[rank - 2], 0)) {
    return false;
  }
  return CheckNzDivisibleAndNonNeg(offsets_arg->elements_[rank - 1], 16, facts) &&
         NzStoreWindowFits(offsets_arg, tt, tile_type, facts);
}

bool FuncContainsTileExpands(const StmtPtr& stmt) {
  if (!stmt) {
    return false;
  }
  auto check_expr = [](auto& self, const ExprPtr& expr) -> bool {
    if (!expr) return false;
    if (auto call = As<Call>(expr)) {
      if (IsOp(call, "tile.expands")) return true;
      for (const auto& arg : call->args_) {
        if (self(self, arg)) return true;
      }
    } else if (auto sub = As<Submit>(expr)) {
      for (const auto& arg : sub->args_) {
        if (self(self, arg)) return true;
      }
    }
    return false;
  };
  if (auto as = As<AssignStmt>(stmt)) {
    if (check_expr(check_expr, as->value_)) return true;
  } else if (auto es = As<EvalStmt>(stmt)) {
    if (check_expr(check_expr, es->expr_)) return true;
  } else if (auto rs = As<ReturnStmt>(stmt)) {
    for (const auto& val : rs->value_) {
      if (check_expr(check_expr, val)) return true;
    }
  }
  for (const auto& child : IterChildStmts(stmt)) {
    if (FuncContainsTileExpands(child)) return true;
  }
  return false;
}

using GmNames = OrchCallAnalysis::GmNames;

bool HasFixedGmSignature(const FunctionPtr& func) {
  return func->HasAttr(kAttrExternalSource) || func->requires_runtime_binding_;
}

// Assign solver names to IR definitions in program order. Keep the first unqualified
// spelling for existing name-based cost options, then disambiguate unrelated storage.
GmNames MakeGmDefinitionNames(const ProgramPtr& program) {
  std::vector<std::pair<std::string, VarPtr>> definitions;
  auto collect = [&](const FunctionPtr& func, const VarPtr& var) {
    if (AsTensorTypeLike(var->GetType())) {
      definitions.emplace_back(func->name_, var);
    }
  };
  auto walk = [&](auto& self, const FunctionPtr& func, const StmtPtr& stmt) -> void {
    if (auto assign = As<AssignStmt>(stmt)) {
      collect(func, assign->var_);
    } else if (auto loop = As<ForStmt>(stmt)) {
      for (const auto& iter : loop->iter_args_) collect(func, iter);
      for (const auto& result : loop->return_vars_) collect(func, result);
    } else if (auto loop = As<WhileStmt>(stmt)) {
      for (const auto& iter : loop->iter_args_) collect(func, iter);
      for (const auto& result : loop->return_vars_) collect(func, result);
    } else if (auto branch = As<IfStmt>(stmt)) {
      for (const auto& result : branch->return_vars_) collect(func, result);
    }
    for (const auto& child : IterChildStmts(stmt)) self(self, func, child);
  };
  // Preserve the user-facing spellings of orchestration interface and allocation
  // names ahead of internal kernel parameters with common hints like "out".
  for (const auto& [_, func] : program->functions_) {
    if (func->func_type_ == FunctionType::Orchestration) {
      for (const auto& param : func->params_) collect(func, param);
      walk(walk, func, func->body_);
    }
  }
  for (const auto& [_, func] : program->functions_) {
    if (func->func_type_ != FunctionType::Orchestration) {
      for (const auto& param : func->params_) collect(func, param);
      walk(walk, func, func->body_);
    }
  }
  std::unordered_set<std::string> reserved;
  for (const auto& [_, var] : definitions) reserved.insert(CleanName(var->name_hint_));
  std::unordered_set<std::string> used;
  std::unordered_map<std::string, size_t> next_suffix;
  GmNames names;
  for (const auto& [func_name, var] : definitions) {
    if (names.count(var.get()) != 0) continue;
    const std::string base = CleanName(var->name_hint_);
    std::string name = base;
    if (used.count(name) != 0) {
      const std::string qualified = func_name + "." + base;
      name = qualified;
      auto [suffix, _] = next_suffix.try_emplace(qualified, 1);
      while (reserved.count(name) != 0 || used.count(name) != 0) {
        name = qualified + "." + std::to_string(suffix->second++);
      }
    }
    used.insert(name);
    names.emplace(var.get(), std::move(name));
  }
  return names;
}

class GmBindings {
 public:
  GmBindings(const ProgramPtr& program, const FunctionPtr& func, const GmNames& definitions,
             const std::vector<std::optional<std::string>>& overrides, const std::string& site = {})
      : program_(program),
        definitions_(definitions),
        scope_(func->name_ + site),
        is_specialized_(!site.empty()) {
    for (size_t i = 0; i < func->params_.size(); ++i) {
      const auto& param = func->params_[i];
      if (!AsTensorTypeLike(param->GetType())) continue;
      const auto& override_name = i < overrides.size() ? overrides[i] : std::nullopt;
      names_[param.get()] = override_name.value_or(DefinitionName(param.get()));
    }
    Walk(func->body_);
    for (auto& [_, name] : names_) name = Canonical(name);
    WholeFlattenUses flattens;
    flattens.VisitFunction(func);
    for (const auto& source : flattens.escaped_sources) {
      if (auto name = Resolve(source)) escaped_flatten_backings_.insert(*name);
    }
  }

  const GmNames& Names() const { return names_; }

  std::unordered_set<std::string> Roots(const ExprPtr& expr) {
    std::unordered_set<std::string> roots;
    CollectTensorRoots(expr, expr->GetType(), roots);
    return roots;
  }

  std::optional<std::string> Resolve(const ExprPtr& expr) {
    auto name = Resolve(expr, {});
    return name ? std::optional<std::string>(Canonical(*name)) : std::nullopt;
  }

  void RecordReturnedStorage(const StmtPtr& stmt, std::unordered_set<std::string>& outputs) {
    if (!stmt) return;
    if (auto ret = As<ReturnStmt>(stmt)) {
      for (const auto& value : ret->value_) CollectTensorRoots(value, value->GetType(), outputs);
    }
    for (const auto& child : IterChildStmts(stmt)) RecordReturnedStorage(child, outputs);
  }

  void PinLayouts(OrchCallAnalysis& analysis, bool track_named_inputs = false) const {
    for (const auto& name : escaped_flatten_backings_) {
      analysis.nz_ineligible_names.insert(name);
      analysis.dn_ineligible_names.insert(name);
      if (track_named_inputs) {
        analysis.nz_restrictions.try_emplace(name,
                                             "a whole-tensor flatten exposes the backing's element order");
      }
    }
    for (const auto& name : pinned_) {
      analysis.nz_ineligible_names.insert(Canonical(name));
      analysis.dn_ineligible_names.insert(Canonical(name));
      if (track_named_inputs) {
        analysis.nz_restrictions.try_emplace(Canonical(name),
                                             "control-flow alternatives bind different storage");
      }
    }
  }

  std::string OmittedArgument(const ExprPtr& call, size_t param) {
    auto [it, _] = call_ids_.try_emplace(call.get(), call_ids_.size());
    return "$" + scope_ + ".call." + std::to_string(it->second) + ".out." + std::to_string(param);
  }

 private:
  std::string DefinitionName(const Var* var) const {
    const auto& name = definitions_.at(var);
    return is_specialized_ ? "$" + scope_ + ".gm." + name : name;
  }

  std::string Canonical(std::string name) const {
    auto it = forwarded_.find(name);
    while (it != forwarded_.end()) {
      name = it->second;
      it = forwarded_.find(name);
    }
    return name;
  }

  std::optional<std::string> ResolveCall(const ExprPtr& expr, const OpPtr& op,
                                         const std::vector<ExprPtr>& args, std::vector<size_t> path) {
    auto global = As<GlobalVar>(op);
    if (!global) {
      auto call = As<Call>(expr);
      if (!call || !path.empty() || IsOp(call, "tensor.reshape") || IsOp(call, "tensor.transpose")) {
        return std::nullopt;
      }
      auto index = ResultAliasedArgIndex(call);
      if (!index && (IsOp(call, "tensor.slice") || IsOp(call, "tensor.view"))) index = 0;
      if (index && *index < args.size()) {
        // A layout-changing view has its own descriptor. Its operand is pinned
        // by the consumer eligibility checks.
        auto src = AsTensorTypeLike(args[*index]->GetType());
        auto dst = AsTensorTypeLike(call->GetType());
        if (src && dst && detail::TensorTypeLayout(src) == detail::TensorTypeLayout(dst)) {
          return Resolve(args[*index], {});
        }
      }
      return std::nullopt;
    }

    const auto callee = program_->GetFunction(global->name_);
    if (!callee) return std::nullopt;
    auto returned = return_lineage::ReturnedParamIndices(callee, program_);
    size_t slot = 0;
    if (callee->return_types_.size() == 1 && As<TupleType>(callee->return_types_.front())) {
      if (As<Submit>(expr)) {
        if (path.empty() || path.back() != 0) return std::nullopt;
        path.pop_back();
      }
      if (path.size() != 1) return std::nullopt;
      returned = return_lineage::ReturnedTupleElementParamIndices(callee, program_);
      slot = path.back();
    } else if (!path.empty()) {
      if (path.size() != 1) return std::nullopt;
      slot = path.back();
    }
    if (slot >= returned.size()) return std::nullopt;
    const auto param_index = returned[slot];
    if (!param_index.has_value()) return std::nullopt;
    const size_t param = *param_index;
    return param < args.size() ? Resolve(args[param], {})
                               : std::optional<std::string>(OmittedArgument(expr, param));
  }

  std::optional<std::string> Resolve(const ExprPtr& expr, std::vector<size_t> path) {
    if (auto var = AsVarLike(expr)) {
      if (path.empty()) {
        auto it = names_.find(var.get());
        if (it != names_.end()) return Canonical(it->second);
      } else if (auto it = tuples_.find(var.get()); it != tuples_.end()) {
        return Resolve(it->second, std::move(path));
      }
    } else if (auto item = As<TupleGetItemExpr>(expr); item && item->index_ >= 0) {
      path.push_back(static_cast<size_t>(item->index_));
      return Resolve(item->tuple_, std::move(path));
    } else if (auto tuple = As<MakeTuple>(expr); tuple && !path.empty()) {
      size_t index = path.back();
      path.pop_back();
      if (index < tuple->elements_.size()) return Resolve(tuple->elements_[index], std::move(path));
    } else if (auto call = As<Call>(expr)) {
      return ResolveCall(call, call->op_, call->args_, std::move(path));
    } else if (auto submit = As<Submit>(expr)) {
      return ResolveCall(submit, submit->op_, submit->args_, std::move(path));
    }
    return std::nullopt;
  }

  using Yields = std::vector<std::vector<ExprPtr>>;

  // Tuple phis may contain any number of independent tensor descriptors.
  // Keep those alternatives at the declared layout when we cannot forward the
  // tuple as one value. Later projections get their own pinned identities.
  void CollectTensorRoots(const ExprPtr& expr, const TypePtr& type, std::unordered_set<std::string>& roots,
                          std::vector<size_t> path = {}) {
    if (auto tuple = As<TupleType>(type)) {
      for (size_t i = 0; i < tuple->types_.size(); ++i) {
        auto element = path;
        element.insert(element.begin(), i);
        CollectTensorRoots(expr, tuple->types_[i], roots, std::move(element));
      }
    } else if (AsTensorTypeLike(type)) {
      if (auto key = Resolve(expr, std::move(path))) roots.insert(Canonical(*key));
    }
  }

  // The synthetic name of a phi describes a dynamic selection. Only unanimous
  // alternatives may forward to a storage identity, even when name hints match.
  void BindPhi(const VarPtr& result, const Yields& yields, size_t index, const ExprPtr& initial = nullptr,
               const std::optional<std::string>& self = std::nullopt) {
    if (!AsTensorTypeLike(result->GetType())) {
      if (As<TupleType>(result->GetType())) {
        if (initial) CollectTensorRoots(initial, initial->GetType(), pinned_);
        for (const auto& values : yields) {
          if (index < values.size()) CollectTensorRoots(values[index], values[index]->GetType(), pinned_);
        }
      }
      return;
    }
    std::set<std::string> alternatives;
    bool unknown = yields.empty();
    auto add_alternative = [&](const ExprPtr& expr) {
      auto name = Resolve(expr);
      if (!name) {
        unknown = true;
      } else if (name != self) {
        alternatives.insert(*name);
      }
    };
    if (initial) add_alternative(initial);
    for (const auto& values : yields) {
      add_alternative(index < values.size() ? values[index] : nullptr);
    }
    const auto key = DefinitionName(result.get());
    if (!unknown && alternatives.size() == 1) {
      names_[result.get()] = *alternatives.begin();
      if (self) forwarded_.emplace(*self, *alternatives.begin());
      return;
    }
    names_[result.get()] = key;
    pinned_.insert(key);
    pinned_.insert(alternatives.begin(), alternatives.end());
    if (self) pinned_.insert(*self);
  }

  template <typename Loop>
  void WalkLoop(const Loop& loop) {
    for (const auto& iter : loop->iter_args_) {
      if (AsTensorTypeLike(iter->GetType())) names_[iter.get()] = DefinitionName(iter.get());
    }
    Walk(loop->body_->stmts_);
    const Yields yields{loop->body_->yield_values_};
    for (size_t i = 0; i < loop->return_vars_.size() && i < loop->iter_args_.size(); ++i) {
      const auto& iter = loop->iter_args_[i];
      std::optional<std::string> self;
      if (AsTensorTypeLike(iter->GetType())) self = DefinitionName(iter.get());
      BindPhi(loop->return_vars_[i], yields, i, iter->initValue_, self);
    }
  }

  void Walk(const StmtPtr& stmt) {
    if (auto assign = As<AssignStmt>(stmt)) {
      const auto& var = assign->var_;
      if (AsTensorTypeLike(var->GetType())) {
        auto name = Resolve(assign->value_);
        if (name) {
          names_[var.get()] = *name;
        } else {
          auto key = DefinitionName(var.get());
          names_[var.get()] = key;
          auto call = As<Call>(assign->value_);
          if (!call || !IsOp(call, "tensor.create")) pinned_.insert(std::move(key));
        }
      } else if (As<TupleType>(var->GetType())) {
        tuples_[var.get()] = assign->value_;
      }
    } else if (auto launch = As<SimtLaunchStmt>(stmt)) {
      for (size_t i = 0; i < launch->results_.size(); ++i) {
        const auto& result = launch->results_[i];
        if (!AsTensorTypeLike(result->GetType())) continue;
        if (auto name = Resolve(launch->args_.at(launch->result_param_indices_.at(i)))) {
          names_[result.get()] = *name;
        }
      }
    } else if (auto loop = As<ForStmt>(stmt)) {
      WalkLoop(loop);
      return;
    } else if (auto loop = As<WhileStmt>(stmt)) {
      WalkLoop(loop);
      return;
    } else if (auto branch = As<IfStmt>(stmt)) {
      Walk(branch->then_body_->stmts_);
      Yields yields{branch->then_body_->yield_values_};
      if (branch->HasElse()) {
        Walk(branch->else_body_->stmts_);
        yields.push_back(branch->else_body_->yield_values_);
      }
      for (size_t i = 0; i < branch->return_vars_.size(); ++i) BindPhi(branch->return_vars_[i], yields, i);
      return;
    }
    for (const auto& child : IterChildStmts(stmt)) Walk(child);
  }

  const ProgramPtr& program_;
  const GmNames& definitions_;
  std::string scope_;
  bool is_specialized_;
  GmNames names_;
  std::unordered_map<const Var*, ExprPtr> tuples_;
  std::unordered_map<std::string, std::string> forwarded_;
  std::unordered_set<std::string> pinned_;
  std::unordered_set<std::string> escaped_flatten_backings_;
  std::unordered_map<const Expr*, size_t> call_ids_;
};

std::unordered_set<std::string> CollectFuncExpandsGmNames(const FunctionPtr& func, const GmNames& gm_names) {
  if (!FuncContainsTileExpands(func->body_)) {
    return {};
  }
  std::unordered_set<std::string> names;
  for (const auto& param : func->params_) {
    if (AsTensorTypeLike(param->GetType())) {
      names.insert(gm_names.at(param.get()));
    }
  }
  auto walk = [&](auto& self, const StmtPtr& stmt) -> void {
    if (auto as = As<AssignStmt>(stmt)) {
      if (AsTensorTypeLike(as->var_->GetType())) {
        if (auto call = As<Call>(as->value_); call && IsOp(call, "tensor.create")) {
          names.insert(gm_names.at(as->var_.get()));
        }
      }
    }
    for (const auto& child : IterChildStmts(stmt)) {
      self(self, child);
    }
  };
  walk(walk, func->body_);
  return names;
}

struct FuncGmIneligible {
  std::unordered_set<std::string> nz;
  std::unordered_set<std::string> dn;
  std::unordered_set<std::string> written;
  std::unordered_map<std::string, std::string> nz_restrictions;
};

FuncGmIneligible CollectFuncGmIneligible(const FunctionPtr& func, const LayoutCostModel& model,
                                         const GmNames& gm_names,
                                         const std::map<std::pair<std::string, size_t>, int64_t>& param_steps,
                                         bool track_named_inputs,
                                         const std::unordered_set<std::string>& named_matrix_inputs) {
  FuncGmIneligible out;
  NzFactContext fact_ctx;
  std::unordered_set<const Call*> singleton_views;
  std::unordered_set<std::string> singleton_backings;

  auto collect_facts = [&](auto& self, const StmtPtr& stmt) -> void {
    if (auto as = As<AssignStmt>(stmt)) {
      if (As<ScalarType>(as->var_->GetType())) {
        fact_ctx.scalar_defs[as->var_.get()] = as->value_;
        if (auto call = As<Call>(as->value_);
            call && (IsOp(call, "tile.get_block_idx") || IsOp(call, "tile.get_block_num"))) {
          fact_ctx.non_neg_vars.insert(as->var_.get());
        }
      } else if (auto call = As<Call>(as->value_); call && AsTensorTypeLike(as->var_->GetType())) {
        const auto& name = gm_names.at(as->var_.get());
        if (named_matrix_inputs.count(name) && detail::IsDenseSingletonMatrixView(call)) {
          const auto source = gm_names.find(AsVarLike(call->args_[0]).get());
          const auto lhs = As<TensorType>(as->var_->GetType());
          const auto result = As<TensorType>(call->GetType());
          if (source != gm_names.end() && source->second == name && HasDenseLogicalInputLayout(lhs) &&
              detail::TensorTypeLayout(lhs) == TensorLayout::ND && lhs->dtype_ == result->dtype_ &&
              lhs->memref_ == result->memref_ &&
              tile_view_semantics::ShapeExprListsEquivalent(lhs->shape_, result->shape_)) {
            singleton_views.insert(call.get());
            singleton_backings.insert(name);
          }
        } else if (IsOp(call, "tensor.reshape") || IsOp(call, "tensor.transpose")) {
          out.nz.insert(name);
          out.dn.insert(name);
        } else if (IsOp(call, "tensor.create") &&
                   !IsNzCompatibleTensorType(as->var_->GetType()).has_value()) {
          out.nz.insert(name);
        }
      }
    } else if (auto fs = As<ForStmt>(stmt)) {
      fact_ctx.loop_ranges[fs->loop_var_.get()] = {fs->start_, fs->stop_, fs->step_};
    }
    for (const auto& child : IterChildStmts(stmt)) self(self, child);
  };
  collect_facts(collect_facts, func->body_);

  for (size_t idx = 0; idx < func->params_.size(); ++idx) {
    const auto& param = func->params_[idx];
    if (auto tt = AsTensorTypeLike(param->GetType())) {
      const auto& name = gm_names.at(param.get());
      if (HasFixedGmSignature(func) || IsA<DistributedTensorType>(param->GetType())) {
        out.nz.insert(name);
        out.dn.insert(name);
      } else {
        const auto shape = StaticShape(tt->shape_);
        const bool projected = singleton_backings.count(name) && HasDenseLogicalInputLayout(tt) && shape &&
                               IsAlignedSingletonMatrixShape(*shape, tt->dtype_);
        if (!projected && !IsNzCompatibleTensorType(param->GetType()).has_value()) out.nz.insert(name);
        if (!shape || shape->size() != 2) out.dn.insert(name);
      }
    } else if (As<ScalarType>(param->GetType())) {
      auto it = param_steps.find({func->name_, idx});
      if (it != param_steps.end()) {
        fact_ctx.SeedParamStep(param, it->second);
      }
    }
  }

  auto pin_unknown_matrix_use = [&](const ExprPtr& expr) {
    if (named_matrix_inputs.empty()) return;
    var_collectors::VarDefUseCollector refs;
    refs.VisitExpr(expr);
    for (const auto* var : refs.var_uses) {
      if (const auto name = gm_names.find(var);
          name != gm_names.end() && named_matrix_inputs.count(name->second)) {
        out.nz.insert(name->second);
      }
    }
  };
  const auto facts = fact_ctx.Facts();
  auto check_expr = [&](auto& self, const ExprPtr& expr) -> void {
    if (!expr) return;
    if (As<MakeTuple>(expr)) pin_unknown_matrix_use(expr);
    if (auto sub = As<Submit>(expr)) {
      for (const auto& arg : sub->args_) {
        self(self, arg);
        pin_unknown_matrix_use(arg);
        if (track_named_inputs) {
          const auto var = AsVarLike(arg);
          if (auto root = gm_names.find(var.get()); root != gm_names.end()) {
            out.nz_restrictions.try_emplace(root->second, "unmodeled submit to '" + sub->op_->name_ + "'");
          }
        }
      }
      return;
    }
    auto call = As<Call>(expr);
    if (!call) return;
    for (const auto& arg : call->args_) {
      self(self, arg);
    }
    if (As<GlobalVar>(call->op_)) {
      for (const auto& arg : call->args_) pin_unknown_matrix_use(arg);
      if (track_named_inputs) {
        for (const auto& arg : call->args_) {
          const auto var = AsVarLike(arg);
          if (auto root = gm_names.find(var.get()); root != gm_names.end()) {
            out.nz_restrictions.try_emplace(root->second,
                                            "unmodeled in-core call to '" + call->op_->name_ + "'");
          }
        }
      }
      return;
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      auto arg_v = AsVarLike(call->args_[i]);
      if (!arg_v || !AsTensorTypeLike(arg_v->GetType())) {
        pin_unknown_matrix_use(call->args_[i]);
        continue;
      }
      auto name = gm_names.find(arg_v.get());
      if (name == gm_names.end()) continue;
      bool ok_nz = false;
      bool ok_dn = false;
      if (IsOp(call, "tensor.create")) {
        ok_nz = IsNzCompatibleTensorType(call->GetType()).has_value();
        ok_dn = true;
      } else if (IsOp(call, "tensor.reshape") && i == 0) {
        ok_nz = IsWholeTensorFlatten(call);
        if (track_named_inputs) {
          out.nz_restrictions.try_emplace(name->second, "tensor.reshape changes the matrix coordinates");
        }
      } else if (IsOp(call, "tensor.slice") && i == 0) {
        ok_nz = IsNzCompatibleTensorSliceCall(call, arg_v->GetType());
      } else if (i == 0 && singleton_views.count(call.get())) {
        ok_nz = true;
      } else if (IsOp(call, "tile.load") && i == 0) {
        ok_nz = IsNzCompatibleTileLoadCall(call, arg_v->GetType(), facts, model);
        const MemorySpace target_mem = GetMemorySpaceKwarg(call->kwargs_, "target_memory", MemorySpace::Vec);
        ok_dn = (target_mem == MemorySpace::Vec);
      } else if (IsOp(call, "tile.store") && i == 2) {
        out.written.insert(name->second);
        // ExtractStore can rewrite the source representation only for a named tile.
        const auto source = AsVarLike(call->args_.front());
        const auto src_tile = source ? As<TileType>(source->GetType()) : nullptr;
        ok_nz = src_tile && IsNzCompatibleTileStoreCall(call, arg_v->GetType(), facts, model);
        ok_dn = src_tile && src_tile->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec;
      }
      if (!ok_nz) {
        out.nz.insert(name->second);
        if (track_named_inputs) {
          out.nz_restrictions.try_emplace(name->second,
                                          "incompatible '" + call->op_->name_ + "' in '" + func->name_ + "'");
        }
      }
      if (!ok_dn) {
        out.dn.insert(name->second);
      }
    }
  };

  auto check_stmt = [&](auto& self, const StmtPtr& stmt) -> void {
    if (auto as = As<AssignStmt>(stmt)) {
      check_expr(check_expr, as->value_);
    } else if (auto es = As<EvalStmt>(stmt)) {
      check_expr(check_expr, es->expr_);
    } else if (auto launch = As<SimtLaunchStmt>(stmt)) {
      // SIMT storage specialization accepts ND/DN descriptors, never blocked NZ.
      for (const int slot : launch->result_param_indices_) {
        const auto root = gm_names.find(AsVarLike(launch->args_.at(slot)).get());
        if (root != gm_names.end()) out.written.insert(root->second);
      }
      for (const auto& arg : launch->args_) {
        const auto root = gm_names.find(AsVarLike(arg).get());
        if (root == gm_names.end()) continue;
        out.nz.insert(root->second);
        if (track_named_inputs) {
          out.nz_restrictions.try_emplace(root->second,
                                          "SIMT storage operand of '" + launch->callee_->name_ + "'");
        }
      }
    } else if (auto rs = As<ReturnStmt>(stmt)) {
      for (const auto& val : rs->value_) {
        check_expr(check_expr, val);
      }
    }
    for (const auto& child : IterChildStmts(stmt)) {
      self(self, child);
    }
  };
  check_stmt(check_stmt, func->body_);
  return out;
}

class OrchAnalyzer {
 public:
  OrchAnalyzer(const ProgramPtr& program, const GmNames& definitions, bool track_named_inputs = false,
               std::optional<int64_t> host_world_size = std::nullopt)
      : program_(program),
        definitions_(definitions),
        track_named_inputs_(track_named_inputs),
        host_world_size_(host_world_size) {}

  void Walk(const FunctionPtr& func) {
    in_host_func_ = func->level_.has_value() && LevelToLinquLevel(*func->level_) >= 3;
    host_whole_matrix_vars_.clear();
    host_rank_stack_params_.clear();
    host_shard_offsets_.clear();
    const auto caller = analysis_.call_arg_names.find(func->name_);
    const std::vector<std::optional<std::string>> empty;
    const auto& overrides = caller != analysis_.call_arg_names.end() ? caller->second : empty;
    GmBindings bindings(program_, func, definitions_, overrides);
    if (caller == analysis_.call_arg_names.end()) {
      bindings.RecordReturnedStorage(func->body_, analysis_.external_outputs);
    }
    bindings_ = &bindings;
    bindings.PinLayouts(analysis_, track_named_inputs_);
    analysis_.gm_names.insert(bindings.Names().begin(), bindings.Names().end());
    for (size_t i = 0; i < func->params_.size(); ++i) {
      const auto& param = func->params_[i];
      auto name = bindings.Names().find(param.get());
      if (name != bindings.Names().end()) {
        if (in_host_func_) {
          host_whole_matrix_vars_.insert(param.get());
          if (caller == analysis_.call_arg_names.end()) {
            host_rank_stack_params_.insert(param.get());
            if (track_named_inputs_) {
              if (auto shape = IsNzCompatibleTensorType(param->GetType(), 4)) {
                host_input_shapes_.emplace(name->second, std::move(*shape));
              }
            }
          }
        }
        if (caller == analysis_.call_arg_names.end() && func->param_directions_[i] != ParamDirection::In) {
          analysis_.external_outputs.insert(name->second);
        }
        if (track_named_inputs_ && func->param_directions_[i] != ParamDirection::In) {
          analysis_.written_storage.insert(name->second);
        }
        if (HasFixedGmSignature(func)) Pin(name->second, "fixed parameter layout in '" + func->name_ + "'");
      }
      auto step_it = analysis_.param_steps.find({func->name_, i});
      if (step_it != analysis_.param_steps.end() && step_it->second > 1) {
        var_steps_[param.get()] = step_it->second;
      }
    }
    auto count = analysis_.call_counts.find(func->name_);
    mult_ = count != analysis_.call_counts.end() ? count->second : 1;
    WalkStmt(func->body_);
    bindings_ = nullptr;
  }

  OrchCallAnalysis Result() && {
    for (const auto& [name, visits] : fixed_dispatches_) {
      analysis_.projected_dispatches[name] += static_cast<double>(visits.size());
    }
    return std::move(analysis_);
  }

 private:
  void Pin(const std::string& name, const std::string& reason = {}) {
    analysis_.nz_ineligible_names.insert(name);
    analysis_.dn_ineligible_names.insert(name);
    if (track_named_inputs_ && !reason.empty()) analysis_.nz_restrictions.try_emplace(name, reason);
  }

  std::optional<int64_t> ArgAlignmentStep(const ExprPtr& arg) {
    if (auto v = AsVarLike(arg)) {
      auto it = var_steps_.find(v.get());
      if (it != var_steps_.end()) {
        return it->second;
      }
    }
    auto c_val = EvalScalarExpr(arg, scalar_defs_);
    if (c_val.has_value() && *c_val >= 0) {
      if (*c_val == 0) return int64_t{0};
      if ((*c_val % 8) == 0) return c_val;
    }
    return std::nullopt;
  }

  int64_t CallCoreMultiplier(const ExprPtr& expr) {
    if (auto sub = As<Submit>(expr); sub && sub->core_num_.has_value()) {
      auto val = EvalScalarExpr(*sub->core_num_, scalar_defs_);
      return val.has_value() ? std::max<int64_t>(1, *val) : 1;
    }
    if (auto call = As<Call>(expr); call && call->HasAttr(kAttrCoreNum)) {
      auto core_expr = call->GetAttr<ExprPtr>(kAttrCoreNum, nullptr);
      if (core_expr) {
        auto val = EvalScalarExpr(core_expr, scalar_defs_);
        return val.has_value() ? std::max<int64_t>(1, *val) : 1;
      }
    }
    return 1;
  }

  void RecordHostProjection(const ExprPtr& expr, const VarPtr& arg, const TypePtr& formal_type,
                            const std::string& root, int64_t invocations) {
    const auto input = host_input_shapes_.find(root);
    const auto projection = IsNzCompatibleTensorType(arg->GetType());
    const bool is_matrix = input != host_input_shapes_.end() && input->second.size() == 2;
    const auto device_expr = As<Call>(expr) ? As<Call>(expr)->GetAttr<ExprPtr>(kAttrDevice, nullptr)
                                            : As<Submit>(expr)->GetAttr<ExprPtr>(kAttrDevice, nullptr);
    const auto device = EvalScalarExpr(device_expr, scalar_defs_);
    if (is_matrix) {
      if (projection != input->second) {
        Pin(root, "device dispatch must forward the complete HOST matrix");
        return;
      }
      const auto rank = AsVarLike(ResolveScalarDefinition(device_expr));
      // With a single configured worker, an unpinned dispatch resolves to it
      // and a canonical range(world_size()) loop has only rank zero.
      if (host_world_size_ != 1 ||
          (device_expr && device != 0 && (!rank || !world_size_indices_.count(rank.get())))) {
        Pin(root, "whole-matrix HOST input requires a proven single-device dispatch");
        return;
      }
    } else {
      if (input == host_input_shapes_.end() || !host_shard_offsets_.count(arg.get()) || !projection ||
          projection->size() + 1 != input->second.size() ||
          !std::equal(projection->begin(), projection->end(), input->second.begin() + 1)) {
        analysis_.nz_restrictions.try_emplace(root, "device dispatch must select a complete rank shard");
        return;
      }
      if (host_world_size_ && *host_world_size_ != input->second.front()) {
        analysis_.nz_restrictions.try_emplace(root,
                                              "rank-indexed bank extent must match the HOST world size");
        return;
      }
    }
    const auto layout = detail::TensorTypeLayout(AsTensorTypeLike(formal_type));
    const auto [old, inserted] = host_dispatch_layouts_.try_emplace(root, layout);
    if (!inserted && old->second != layout) {
      analysis_.nz_restrictions.try_emplace(root,
                                            "device dispatches disagree on the declared storage layout");
    }
    if (is_matrix) {
      fixed_dispatches_[root].emplace(0, 0);
      if (!device_expr) analysis_.unpinned_host_matrix_dispatches[root].push_back(expr.get());
      return;
    }
    const auto& shard_expr = host_shard_offsets_.at(arg.get());
    if (auto index = AsVarLike(ResolveScalarDefinition(shard_expr));
        !host_world_size_ && index && world_size_indices_.count(index.get())) {
      analysis_.unknown_rank_counts.insert(root);
    }
    const auto fixed_shard = EvalScalarExpr(shard_expr, scalar_defs_);
    if (fixed_shard && device) {
      fixed_dispatches_[root].emplace(*device, *fixed_shard);
    } else {
      // Without a fixed projection and device, every dispatch may fetch new
      // bytes. Rereads inside the CHIP can still receive the normal discount.
      analysis_.projected_dispatches[root] += static_cast<double>(invocations);
    }
  }

  void RecordGlobalCall(const ExprPtr& expr, const std::string& name, const std::vector<ExprPtr>& args) {
    const int64_t call_mult = InvocationCount(mult_, CallCoreMultiplier(expr));
    if (analysis_.call_order.count(name) == 0) {
      analysis_.call_order[name] = analysis_.call_order.size();
    }
    AccumulateInvocations(analysis_.call_counts[name], call_mult);

    std::vector<std::optional<std::string>> resolved;
    resolved.reserve(args.size());
    for (const auto& arg : args) {
      resolved.push_back(bindings_->Resolve(arg));
    }
    const auto callee = program_->GetFunction(name);
    if (callee) {
      if (track_named_inputs_ && args.size() != callee->params_.size()) {
        // Before IO canonicalization, an omitted Out can shift the actuals.
        // A positional guess cannot authorize repacking any of them.
        for (const auto& arg : args) {
          for (const auto& root : bindings_->Roots(arg)) {
            Pin(root, "call to '" + name + "' omits a formal argument");
          }
        }
      }
      for (size_t i = 0; track_named_inputs_ && i < std::min(resolved.size(), callee->params_.size()); ++i) {
        const auto& root = resolved[i];
        if (!root) continue;
        if (callee->param_directions_[i] != ParamDirection::In) {
          analysis_.written_storage.insert(*root);
        }
        // Both ends of a call describe the same projected matrix. Equal byte
        // sizes alone do not establish identical NZ block boundaries.
        const auto actual = IsNzCompatibleTensorType(args[i]->GetType(), 4);
        const auto formal = IsNzCompatibleTensorType(callee->params_[i]->GetType(), 4);
        const auto actual_tensor = AsTensorTypeLike(args[i]->GetType());
        const auto formal_tensor = AsTensorTypeLike(callee->params_[i]->GetType());
        if (!actual || !formal || actual != formal || !HasDenseLogicalInputLayout(actual_tensor) ||
            !HasDenseLogicalInputLayout(formal_tensor) || actual_tensor->dtype_ != formal_tensor->dtype_) {
          analysis_.nz_restrictions.try_emplace(
              *root, "incompatible tensor parameter " + std::to_string(i) + " of '" + name + "'");
        }
      }
      for (size_t i = resolved.size(); i < callee->params_.size(); ++i) {
        auto omitted = bindings_->OmittedArgument(expr, i);
        Pin(omitted);
        resolved.emplace_back(std::move(omitted));
      }
    }
    if (!callee || HasFixedGmSignature(callee)) {
      for (const auto& arg : args) {
        if (track_named_inputs_) {
          for (const auto& root : bindings_->Roots(arg)) Pin(root, "opaque consumer '" + name + "'");
        } else if (const auto root = bindings_->Resolve(arg)) {
          Pin(*root);
        }
      }
    }
    const auto [first, inserted_call] = analysis_.call_arg_names.try_emplace(name, resolved);
    if (callee && !IsInCoreType(callee->func_type_) && !inserted_call) {
      // The writer emits a single body for orchestration helpers. If formals
      // bind different storage at different sites, require the declared ABI at
      // those positions before analyzing the shared body under its first binding.
      for (size_t i = 0; i < std::min(first->second.size(), resolved.size()); ++i) {
        const auto& first_binding = first->second[i];
        const auto& current_binding = resolved[i];
        if (first_binding != current_binding) {
          const auto reason = "shared parameter of '" + name + "' binds different storage across calls";
          if (first_binding.has_value()) Pin(*first_binding, reason);
          if (current_binding.has_value()) Pin(*current_binding, reason);
        }
      }
    }

    for (size_t p_idx = 0; p_idx < args.size(); ++p_idx) {
      const auto key = std::make_pair(name, p_idx);
      if (invalid_param_steps_.count(key) != 0) {
        continue;
      }
      auto step = ArgAlignmentStep(args[p_idx]);
      if (!step.has_value()) {
        invalid_param_steps_.insert(key);
        analysis_.param_steps.erase(key);
      } else {
        auto it = analysis_.param_steps.find(key);
        analysis_.param_steps[key] =
            (it == analysis_.param_steps.end()) ? *step : std::gcd(it->second, *step);
      }
    }

    if (in_host_func_ && callee && (!callee->level_.has_value() || LevelToLinquLevel(*callee->level_) < 3)) {
      const bool is_chip_dispatch = callee->level_ == Level::CHIP && callee->role_ == Role::Orchestrator;
      const bool has_device = [&]() {
        if (auto c = As<Call>(expr)) return c->HasAttr(kAttrDevice);
        if (auto s = As<Submit>(expr)) return s->HasAttr(kAttrDevice);
        return false;
      }();
      for (size_t i = 0; i < args.size() && i < resolved.size(); ++i) {
        const auto& name_opt = resolved[i];
        if (!name_opt.has_value()) continue;
        const auto input = host_input_shapes_.find(*name_opt);
        const bool is_matrix = input != host_input_shapes_.end() && input->second.size() == 2;
        const bool is_device_dispatch =
            track_named_inputs_ ? is_chip_dispatch && (has_device || is_matrix) : has_device;
        analysis_.dn_ineligible_names.insert(*name_opt);
        auto arg_v = AsVarLike(args[i]);
        const bool whole_host = arg_v && host_whole_matrix_vars_.count(arg_v.get()) != 0;
        if (!is_device_dispatch || !whole_host) {
          analysis_.nz_ineligible_names.insert(*name_opt);
          if (track_named_inputs_) {
            analysis_.nz_restrictions.try_emplace(
                *name_opt, "dispatch to '" + name + "' does not forward a whole HOST matrix");
          }
        } else if (track_named_inputs_ && i < callee->params_.size()) {
          RecordHostProjection(expr, arg_v, callee->params_[i]->GetType(), *name_opt, call_mult);
        }
      }
    }

    auto& sites = analysis_.call_sites[name];
    auto& idx_map = site_index_[name];
    auto [site_it, inserted] = idx_map.emplace(resolved, sites.size());
    if (inserted) {
      sites.push_back(OrchCallAnalysis::CallSite{std::move(resolved), call_mult, {}, {expr.get()}});
    } else {
      auto& site = sites[site_it->second];
      AccumulateInvocations(site.multiplicity, call_mult);
      site.calls.push_back(expr.get());
    }
  }

  ExprPtr DirectHostShardOffset(const CallPtr& call, const VarPtr& source,
                                const std::vector<int64_t>& bank_shape) const {
    // The runtime indexes a StackedDeviceTensor once. It accepts a scalar
    // rank index followed by full slices and returns a DeviceTensor.
    if (bank_shape.size() < 3 || !source || !host_rank_stack_params_.count(source.get()) ||
        call->args_.size() != 5) {
      return nullptr;
    }
    const auto drop = As<MakeTuple>(call->args_[4]);
    if (!drop || drop->elements_.size() != 1 || !IsConstValue(drop->elements_[0], 0)) return nullptr;
    const auto window = As<MakeTuple>(call->args_[1]);
    const auto offsets = As<MakeTuple>(call->args_[2]);
    if (!window || !offsets || offsets->elements_.size() != bank_shape.size()) return nullptr;
    const auto shape = StaticShape(window->elements_);
    if (!shape || shape->size() != bank_shape.size() || shape->front() != 1 ||
        !std::equal(shape->begin() + 1, shape->end(), bank_shape.begin() + 1) ||
        !std::all_of(offsets->elements_.begin() + 1, offsets->elements_.end(),
                     [](const ExprPtr& offset) { return IsConstValue(offset, 0); })) {
      return nullptr;
    }
    return offsets->elements_[0];
  }

  void RecordLocalTensorCall(const CallPtr& call, const VarPtr& assign_var) {
    if (IsOp(call, "tensor.create") && assign_var) {
      const auto& name = bindings_->Names().at(assign_var.get());
      if (in_host_func_) {
        Pin(name);
      } else {
        analysis_.internal_buffers.insert(name);
        if (!IsNzCompatibleTensorType(assign_var->GetType()).has_value()) {
          analysis_.nz_ineligible_names.insert(name);
        }
      }
      return;
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto& arg = call->args_[i];
      auto source = bindings_->Resolve(arg);
      if (!source) {
        if (track_named_inputs_) {
          for (const auto& root : bindings_->Roots(arg)) {
            Pin(root, "unmodeled tuple argument to '" + call->op_->name_ + "'");
          }
        }
        continue;
      }
      const bool ok_nz =
          (IsOp(call, "tensor.reshape") && i == 0 && IsWholeTensorFlatten(call)) ||
          (IsOp(call, "tensor.slice") && i == 0 &&
           IsNzCompatibleTensorSliceCall(call, arg->GetType(), in_host_func_ && track_named_inputs_ ? 4 : 3));
      if (track_named_inputs_ && IsOp(call, "tensor.reshape")) {
        analysis_.nz_restrictions.try_emplace(*source, "tensor.reshape changes the matrix coordinates");
      }
      const auto arg_var = AsVarLike(arg);
      if (in_host_func_ && track_named_inputs_ && IsOp(call, "tensor.slice")) {
        const auto input = host_input_shapes_.find(*source);
        if (input != host_input_shapes_.end()) {
          const auto rank =
              ok_nz && assign_var ? DirectHostShardOffset(call, arg_var, input->second) : nullptr;
          if (rank) {
            host_shard_offsets_.emplace(assign_var.get(), rank);
          } else {
            analysis_.nz_restrictions.try_emplace(
                *source, "HOST must index the original rank bank once with a whole-shard selection");
          }
        }
      }
      if (in_host_func_ && assign_var && arg_var && IsOp(call, "tensor.slice") && ok_nz &&
          host_whole_matrix_vars_.count(arg_var.get()) != 0) {
        host_whole_matrix_vars_.insert(assign_var.get());
      }
      analysis_.dn_ineligible_names.insert(*source);
      if (!ok_nz) {
        analysis_.nz_ineligible_names.insert(*source);
        if (track_named_inputs_) {
          analysis_.nz_restrictions.try_emplace(
              *source, IsOp(call, "tensor.slice") ? "tensor.slice does not preserve both matrix axes"
                                                  : "incompatible consumer '" + call->op_->name_ + "'");
        }
        if (!IsOp(call, "tensor.slice")) analysis_.reshaped_names.insert(*source);
      }
      if (assign_var) {
        if (auto target = bindings_->Resolve(assign_var)) {
          analysis_.dn_ineligible_names.insert(*target);
          if (!ok_nz || IsOp(call, "tensor.reshape")) analysis_.nz_ineligible_names.insert(*target);
        }
      }
    }
  }

  void RecordCalls(const ExprPtr& expr, const VarPtr& assign_var = nullptr) {
    if (assign_var && As<ScalarType>(assign_var->GetType())) {
      scalar_defs_[assign_var.get()] = expr;
    }
    if (auto sub = As<Submit>(expr)) {
      if (auto gv = As<GlobalVar>(sub->op_)) {
        RecordGlobalCall(sub, gv->name_, sub->args_);
      } else if (track_named_inputs_) {
        for (const auto& arg : sub->args_) {
          for (const auto& root : bindings_->Roots(arg)) {
            Pin(root, "unmodeled submit to '" + sub->op_->name_ + "'");
          }
        }
      }
      for (const auto& arg : sub->args_) {
        RecordCalls(arg);
      }
    } else if (auto call = As<Call>(expr)) {
      if (auto gv = As<GlobalVar>(call->op_)) {
        RecordGlobalCall(call, gv->name_, call->args_);
      } else {
        RecordLocalTensorCall(call, assign_var);
      }
      for (const auto& arg : call->args_) {
        RecordCalls(arg);
      }
    }
  }

  void WalkStmt(const StmtPtr& stmt) {
    if (!stmt) return;
    if (auto fs = As<ForStmt>(stmt)) {
      auto start_val = EvalScalarExpr(fs->start_, scalar_defs_);
      auto step_val = EvalScalarExpr(fs->step_, scalar_defs_);
      if (start_val && *start_val >= 0 && step_val && *step_val > 0 && (*step_val % 8) == 0 &&
          (*start_val % *step_val) == 0) {
        var_steps_[fs->loop_var_.get()] = *step_val;
      }
      const int64_t prev_mult = mult_;
      const bool world_size_loop =
          in_host_func_ && track_named_inputs_ && IsConstValue(fs->start_, 0) && IsConstValue(fs->step_, 1) &&
          IsOp(As<Call>(ResolveScalarDefinition(fs->stop_)), "pld.system.world_size");
      const int64_t trip_count =
          world_size_loop ? host_world_size_.value_or(1) : StaticForTripCount(fs, scalar_defs_).value_or(1);
      if (world_size_loop) world_size_indices_.insert(fs->loop_var_.get());
      mult_ = InvocationCount(prev_mult, trip_count);
      WalkStmt(fs->body_->stmts_);
      mult_ = prev_mult;
      if (world_size_loop) world_size_indices_.erase(fs->loop_var_.get());
      return;
    } else if (auto as = As<AssignStmt>(stmt)) {
      RecordCalls(as->value_, as->var_);
      if (auto source = AsVarLike(as->value_); source && host_whole_matrix_vars_.count(source.get())) {
        host_whole_matrix_vars_.insert(as->var_.get());
        if (host_rank_stack_params_.count(source.get())) host_rank_stack_params_.insert(as->var_.get());
        if (auto shard = host_shard_offsets_.find(source.get()); shard != host_shard_offsets_.end()) {
          host_shard_offsets_.emplace(as->var_.get(), shard->second);
        }
      }
    } else if (auto es = As<EvalStmt>(stmt)) {
      RecordCalls(es->expr_);
    } else if (auto rs = As<ReturnStmt>(stmt)) {
      for (const auto& val : rs->value_) {
        RecordCalls(val);
      }
    }
    for (const auto& child : IterChildStmts(stmt)) {
      WalkStmt(child);
    }
  }

  ExprPtr ResolveScalarDefinition(ExprPtr expr) const {
    // FlattenCallExpr can hoist world_size() out of a bound. Follow SSA
    // bindings without guessing the result of any other dynamic expression.
    for (int depth = 0; depth < 64; ++depth) {
      auto var = AsVarLike(expr);
      auto definition = scalar_defs_.find(var.get());
      if (!var || definition == scalar_defs_.end()) break;
      expr = definition->second;
    }
    return expr;
  }

  const ProgramPtr& program_;
  const GmNames& definitions_;
  bool track_named_inputs_;
  std::optional<int64_t> host_world_size_;
  std::unordered_set<const Var*> world_size_indices_;
  GmBindings* bindings_ = nullptr;
  OrchCallAnalysis analysis_;
  int64_t mult_ = 1;
  std::unordered_map<const Var*, ExprPtr> scalar_defs_;
  std::unordered_map<const Var*, int64_t> var_steps_;
  std::set<std::pair<std::string, size_t>> invalid_param_steps_;
  std::unordered_map<std::string, std::map<std::vector<std::optional<std::string>>, size_t>> site_index_;
  bool in_host_func_ = false;
  std::unordered_set<const Var*> host_whole_matrix_vars_;
  std::unordered_set<const Var*> host_rank_stack_params_;
  std::unordered_map<std::string, std::vector<int64_t>> host_input_shapes_;
  std::unordered_map<std::string, TensorLayout> host_dispatch_layouts_;
  std::unordered_map<const Var*, ExprPtr> host_shard_offsets_;
  std::unordered_map<std::string, std::set<std::pair<int64_t, int64_t>>> fixed_dispatches_;
};

std::vector<LayoutSpec> AdmissibleTileLayouts(const TileTypePtr& tile_type) {
  const auto current = EffectiveTileLayout(tile_type);
  if (tile_type->dtype_.IsPackedFp4() || current.fractal == tile_view_semantics::kMXScaleFractal) {
    return {current};
  }
  const auto space = tile_type->GetMemorySpace();
  if (space == MemorySpace::Mat || space == MemorySpace::Left || space == MemorySpace::Right) {
    const LayoutSpec other =
        (current == LayoutSpec::FractalNZ()) ? LayoutSpec::FractalZN() : LayoutSpec::FractalNZ();
    return {current, other};
  }
  if (space == MemorySpace::Acc) {
    return {LayoutSpec::FractalAccNZ()};
  }
  return {current};
}

// A copy is inserted after its definition. Operand and result allocations
// overlap during an operation, and its last-use operands can be released before
// the conversion workspace is needed.
struct UnmodeledVecTile {
  size_t definition;
  size_t last;
  int64_t bytes;
  int64_t conversion_invocations;
  std::optional<std::string> registered_name;
  size_t execution_domain;
};

// A projected tuple slot may select several physical allocations across
// branches or loop iterations. Each allocation can reach the last projected
// read, while the projection descriptor itself consumes no Vec memory.
struct ProjectedVecStorage {
  std::unordered_set<std::string> names;
  std::unordered_set<std::string> descriptors;
  std::unordered_set<size_t> unmodeled;
  bool unknown_source = false;
  bool has_nondense_view = false;
};

void RecordVecMemoryRegion(LayoutProblemInstance& instance, VecMemoryRegion region,
                           const std::unordered_map<std::string, size_t>& definitions,
                           const std::unordered_map<std::string, size_t>& other_uses, size_t event_count,
                           uint64_t reserved_bytes, std::vector<UnmodeledVecTile>& unmodeled_tiles,
                           const std::vector<std::pair<size_t, int64_t>>& implicit_scratch,
                           const std::unordered_map<const Var*, ProjectedVecStorage>& projected_storage) {
  const size_t count = region.operation_positions.size();
  if (region.capacity == 0) return;
  std::unordered_map<std::string, size_t> first_uses;
  auto record = [&](const std::string& name, size_t position) {
    const auto* node = instance.FindValue(name);
    if (!node || node->memory_space != MemorySpace::Vec) return;
    auto& first = first_uses.try_emplace(name, position).first->second;
    first = std::min(first, position);
    auto& last = region.last_uses[name];
    last = std::max(last, position);
  };
  for (size_t i = 0; i < count; ++i) {
    const auto& op = instance.operations[region.first_operation + i];
    const size_t position = region.operation_positions[i];
    for (const auto& input : op.inputs) record(input, position);
    // Additional stores have a synthetic Vec result for the solver only.
    if (op.op_name != "tile.store") record(op.output, position);
  }
  for (const auto& [name, position] : other_uses) record(name, position);
  const bool track_repack_sources = instance.cost_model.SupportsAnyVecToMat();
  if (track_repack_sources) region.other_uses = other_uses;
  if (first_uses.empty() && region.pipe_storage.kind == VecMemoryRegion::PipeStorageKind::None) return;
  for (const auto& [_, group] : projected_storage) {
    size_t last = 0;
    for (const auto& name : group.names) {
      if (auto it = region.last_uses.find(name); it != region.last_uses.end()) {
        const auto def = definitions.find(name);
        const size_t first = def == definitions.end() ? first_uses.at(name) : def->second;
        last = std::max(last, region.EffectiveLastUse(first, it->second));
      }
    }
    for (const auto index : group.unmodeled) {
      const auto& tile = unmodeled_tiles[index];
      last = std::max(last, region.EffectiveLastUse(tile.definition, tile.last));
    }
    for (const auto& name : group.names) {
      auto def = definitions.find(name);
      if (region.last_uses.count(name) || def != definitions.end()) {
        record(name, def == definitions.end() ? last : std::max(last, def->second));
      }
    }
    for (const auto index : group.unmodeled) unmodeled_tiles[index].last = last;
    if (!group.unknown_source) {
      for (const auto& descriptor : group.descriptors) region.backings.try_emplace(descriptor);
    }
  }
  for (size_t i = count; i > 0; --i) {
    const auto& output = instance.operations[region.first_operation + i - 1].output;
    if (const auto it = region.backings.find(output); it != region.backings.end()) {
      const size_t last = region.last_uses.at(output);
      for (const auto& backing : it->second) {
        auto& backing_last = region.last_uses[backing];
        backing_last = std::max(backing_last, last);
      }
    }
  }

  std::vector<int64_t> original_bytes(event_count + 1, 0);
  original_bytes.front() = static_cast<int64_t>(reserved_bytes);
  for (const auto& [position, bytes] : implicit_scratch) {
    original_bytes[position] += bytes;
    original_bytes[position + 1] -= bytes;
  }
  for (const auto& tile : unmodeled_tiles) {
    if (tile.registered_name) continue;
    original_bytes[tile.definition] += tile.bytes;
    original_bytes[region.EffectiveLastUse(tile.definition, tile.last) + 1] -= tile.bytes;
  }
  for (auto& [name, last] : region.last_uses) {
    auto it = definitions.find(name);
    const size_t definition = it != definitions.end() ? it->second : first_uses.at(name);
    last = region.EffectiveLastUse(definition, last);
    const size_t copy = definition == 0 ? 0 : definition + 1;
    region.copy_positions.emplace(name, copy);
    if (region.backings.count(name) == 0) {
      const auto& value = instance.values.at(name);
      const int64_t bytes = value.PhysicalVecByteSize(value.current_layout);
      if (track_repack_sources) region.allocation_definitions.emplace(name, definition);
      original_bytes[definition] += bytes;
      original_bytes[last + 1] -= bytes;
    }
  }
  original_bytes.pop_back();
  std::partial_sum(original_bytes.begin(), original_bytes.end(), original_bytes.begin());
  for (const auto& [name, copy] : region.copy_positions) {
    if (copy > region.last_uses.at(name)) continue;
    const auto occupied = static_cast<uint64_t>(original_bytes[copy]);
    instance.values.at(name).vec_conversion_headroom = region.capacity - std::min(region.capacity, occupied);
  }
  region.original_bytes = std::move(original_bytes);
  instance.vec_memory_regions.push_back(std::move(region));
}

/// An explicitly Cube-owned flag-only loop has no tile, pipe, or buffer
/// effects. Every flag is consumed in its own iteration. A corresponding
/// AIV loop would disable autosync across the entire generated AIV function.
bool IsIsolatedCubeFlagLoop(const ForStmtPtr& loop) {
  if (loop->kind_ != ForKind::Sequential || loop->GetHardwareLoopPolicy() != HardwareLoopPolicy::Auto ||
      !loop->attrs_.empty() || !loop->iter_args_.empty() || !loop->return_vars_.empty())
    return false;
  const auto start = As<ConstInt>(loop->start_);
  const auto stop = As<ConstInt>(loop->stop_);
  const auto step = As<ConstInt>(loop->step_);
  if (!start || !stop || !step || start->value_ != 0 || stop->value_ <= 0 || step->value_ != 1) return false;
  const auto& body = loop->body_->stmts_->stmts_;
  if (body.empty() || body.size() % 2 != 0) return false;
  const auto get_flag = [](const StmtPtr& stmt) -> CallPtr {
    const auto eval = As<EvalStmt>(stmt);
    const auto call = eval ? As<Call>(eval->expr_) : nullptr;
    return call && call->args_.empty() && call->attrs_.empty() ? call : nullptr;
  };
  for (size_t i = 0; i < body.size(); i += 2) {
    const auto set = get_flag(body[i]);
    const auto wait = get_flag(body[i + 1]);
    if (!IsOp(set, "system.set_flag") || !IsOp(wait, "system.wait_flag")) return false;
    const auto core = set->GetKwarg<std::string>("core_type", "");
    const int event = set->GetKwarg<int>("event_id", -1);
    const int from = set->GetKwarg<int>("src_pipe", -1);
    const int to = set->GetKwarg<int>("dst_pipe", -1);
    if (core != "aic" || event < 0 || from < 0 || to < 0 || from == to ||
        core != wait->GetKwarg<std::string>("core_type", "") ||
        event != wait->GetKwarg<int>("event_id", -1) || from != wait->GetKwarg<int>("src_pipe", -1) ||
        to != wait->GetKwarg<int>("dst_pipe", -1))
      return false;
  }
  return true;
}

class VecToMatPlacementConstraints : public IRVisitor {
 public:
  std::unordered_map<const Var*, size_t> tile_reads;
  std::unordered_map<const Var*, std::vector<CallPtr>> mx_right_inputs;
  bool uses_manual_flags = false;
  bool uses_unscoped_control = false;
  bool uses_explicit_split_or_pipe = false;

  void Analyze(const StmtPtr& body) {
    if (const auto seq = As<SeqStmts>(body)) {
      for (const auto& stmt : seq->stmts_) {
        if (const auto loop = As<ForStmt>(stmt); loop && IsIsolatedCubeFlagLoop(loop)) {
          cube_flag_loops_.insert(loop.get());
        }
      }
    }
    VisitStmt(body);
  }

 private:
  std::unordered_set<const ForStmt*> cube_flag_loops_;

  void VisitVarLike_(const VarPtr& var) override {
    if (As<TileType>(var->GetType())) ++tile_reads[var.get()];
  }
  void VisitStmt_(const AssignStmtPtr& stmt) override { VisitExpr(stmt->value_); }

  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.matmul_mx") && call->args_.size() == 4) {
      if (const auto rhs = AsVarLike(call->args_[2])) mx_right_inputs[rhs.get()].push_back(call);
    }
    if (IsOp(call, "system.set_flag") || IsOp(call, "system.wait_flag")) {
      uses_manual_flags = true;
    }
    // The scoped exception requires proof that the only authored pipeline
    // control is the isolated Cube loop. Exclude other system operations
    // and authored cross-core traffic when applying that exception.
    const auto& name = call->op_->name_;
    uses_unscoped_control |= name.rfind("system.", 0) == 0 || name.rfind("tile.tpush_", 0) == 0 ||
                             name.rfind("tile.tpop_", 0) == 0 || IsOp(call, "tile.aic_gather") ||
                             IsOp(call, "tile.aiv_shard");
    uses_explicit_split_or_pipe |=
        IsOp(call, "system.aic_initialize_pipe") || IsOp(call, "system.aiv_initialize_pipe");
    IRVisitor::VisitExpr_(call);
  }

  void VisitStmt_(const ForStmtPtr& stmt) override {
    if (cube_flag_loops_.count(stmt.get())) {
      uses_manual_flags = true;
    } else {
      IRVisitor::VisitStmt_(stmt);
    }
  }

  void VisitStmt_(const SplitAivScopeStmtPtr& stmt) override {
    uses_explicit_split_or_pipe = true;
    IRVisitor::VisitStmt_(stmt);
  }
};

struct NativeFifoWriter {
  std::string reader_id;
  std::shared_ptr<const NzRegisterProducerPlan> plan;
};

struct InputLayoutRoots {
  std::unordered_set<std::string> nz;
  std::unordered_set<std::string> reusable;
  std::unordered_set<std::string> singleton_matrices;
  std::unordered_map<std::string, TensorTypePtr> host_inputs;
  std::string host_entry;
  std::map<size_t, std::string> host_slots;
};

void ValidateExtractionPolicy(const LayoutExtractionPolicy& policy) {
  CHECK(!policy.host_world_size || *policy.host_world_size > 0)
      << "AutoLayout host_world_size must be positive";
  if (const auto& force = policy.forced_vec_to_mat) {
    CHECK(force->source == LayoutSpec::RowMajorFlat() || force->source.IsVecToMatNz())
        << "Forced Vec-to-Mat source must be ND, plain NZ, or RowPlusOne NZ";
    CHECK(!force->register_producer || force->source.IsVecToMatNz())
        << "A forced NZ register producer requires an NZ Vec-to-Mat source";
  }
}

detail::FallbackHandoffKind FallbackHandoffKindFor(const OperationNode& op, size_t source_slot) {
  const auto& registry = OpRegistry::GetInstance();
  if (op.op_name == registry.GetOp("tile.assemble")->name_) {
    INTERNAL_CHECK(source_slot == 1) << "Vec-to-Mat insertion has an invalid source slot";
    return detail::FallbackHandoffKind::Insert;
  }
  INTERNAL_CHECK(source_slot == 0 && (op.op_name == registry.GetOp("tile.move")->name_ ||
                                      op.op_name == registry.GetOp("tile.tpush_to_aic")->name_ ||
                                      op.op_name == registry.GetOp("tile.aic_gather")->name_))
      << "Unsupported fallback handoff '" << op.op_name << "' at source slot " << source_slot;
  return detail::FallbackHandoffKind::Move;
}

struct LayoutExtractionState {
  LayoutProblemInstance& instance;
  std::vector<LayoutCostModel::LoadPrice> declared_prices;
  std::vector<NativeFifoWriter> native_fifo_writers;
  std::unordered_set<std::string> consumed_values;
  size_t op_counter = 0;
};

class PostInferInstanceExtractor {
 public:
  PostInferInstanceExtractor(const ProgramPtr& program, const InputLayoutRoots& input_roots,
                             const OrchCallAnalysis& orch, const LayoutExtractionPolicy& policy,
                             LayoutExtractionState& state, std::string tile_prefix, int64_t call_multiplier,
                             const GmNames& gm_names)
      : model_(state.instance.cost_model),
        backend_(model_.GetBackend()),
        program_(program),
        input_roots_(input_roots),
        orch_(orch),
        policy_(policy),
        state_(state),
        instance_(state.instance),
        tile_prefix_(std::move(tile_prefix)),
        loop_multiplier_(std::max<int64_t>(1, call_multiplier)),
        gm_names_(gm_names) {}

  void Extract(const FunctionPtr& func, LayoutWritebackBindings* bindings,
               const scalar_offset_facts::ScalarOffsetFacts& insert_facts,
               const NzRegisterProducerPlans* register_producers = nullptr,
               const SplitFifoSlots* repack_sites = nullptr, const SplitFifoSlots* split_slots = nullptr) {
    split_slots_ = split_slots;
    split_repack_sites_ = repack_sites;
    register_producers_ = register_producers;
    bindings_ = bindings;
    insert_facts_ = &insert_facts;
    const auto* spec = backend_ ? backend_->GetExtension<backend::AscendLayoutSpec>() : nullptr;
    const auto* cross_core = backend_ ? backend_->GetExtension<backend::AscendCrossCoreSpec>() : nullptr;
    models_gather_adapter_ =
        cross_core && cross_core->requires_vto_c_fractal_adapt && func->func_type_ == FunctionType::InCore;
    using Transfer = backend::VecToMatTransfer;
    if (spec && (spec->supports_mx_right_transpose_view || model_.SupportsAnyVecToMat())) {
      VecToMatPlacementConstraints constraints;
      constraints.Analyze(func->body_);
      tile_reads_ = std::move(constraints.tile_reads);
      can_plan_aiv_insert_ = model_.SupportsVecToMat(Transfer::AivInsert) &&
                             func->func_type_ == FunctionType::AIV && !constraints.uses_manual_flags;
      const auto split = func->GetSplitMode();
      // The gather carries its enclosing region's mode. A function mixing
      // NONE and UP_DOWN regions has no single function-wide split mode.
      can_plan_split_gather_ = model_.SupportsVecToMat(Transfer::SplitGather) &&
                               func->func_type_ == FunctionType::InCore && !constraints.uses_manual_flags &&
                               func->GetAttr<bool>(kAttrSplitAiv, false);
      const bool unsplit =
          func->func_type_ == FunctionType::InCore && !constraints.uses_explicit_split_or_pipe &&
          !func->GetAttr<bool>(kAttrSplitAiv, false) && (!split || *split == SplitMode::None);
      can_plan_mixed_fifo_ = model_.SupportsVecToMat(Transfer::UnsplitFifo) && unsplit &&
                             (!constraints.uses_manual_flags || !constraints.uses_unscoped_control);
      has_manual_flags_ = constraints.uses_manual_flags;
      has_explicit_pipe_or_split_ = constraints.uses_explicit_split_or_pipe ||
                                    func->GetAttr<bool>(kAttrSplitAiv, false) ||
                                    (split && *split != SplitMode::None);
      if (unsplit && !has_manual_flags_ && spec->supports_mx_right_transpose_view) rhs_view_ = spec;
      if (rhs_view_ || (bindings_ && bindings_->collect_vec_to_mat_diagnostics)) {
        mx_right_inputs_ = std::move(constraints.mx_right_inputs);
      }
    }
    for (size_t i = 0; i < func->params_.size(); ++i) {
      RegisterGmVar(func->params_[i], true, i);
    }
    if (can_plan_aiv_insert_ || can_plan_mixed_fifo_ ||
        (split_slots_ && !split_slots_->empty() && func->func_type_ == FunctionType::AIV)) {
      vec_fifo_source_facts_.Analyze(func->body_, nullptr, /*track_insert_windows=*/can_plan_aiv_insert_);
    }
    RegisterGmDefinitions(func->body_);
    auto pipe = backend_ ? detail::AnalyzeVecPipeStorage(func, *backend_) : detail::VecPipeAnalysis{};
    // The automatic FIXPIPE mode is shared by every payload on the pipe.
    // Only one unsplit, one-way transfer can choose a mode independently.
    if (cross_core && cross_core->supports_c2v_fixpipe_epilogue && !has_manual_flags_ &&
        !has_explicit_pipe_or_split_ && pipe.storage.kind == VecMemoryRegion::PipeStorageKind::Automatic &&
        pipe.storage.direction_mask == core_affinity::kDirMaskC2V && pipe.popped_vec.size() == 1) {
      configurable_c2v_ = pipe.popped_vec.front().get();
    }
    AnalyzeVecTiles(func);
    for (const auto& formal : func->params_) {
      if (As<TileType>(formal->GetType())) RegisterTileVar(formal, std::nullopt);
    }
    const size_t begin = instance_.operations.size();
    vec_memory_.first_operation = begin;
    WalkStmt(func->body_);
    FinalizeMutableVecConfigs(begin);
    FinalizeVecValidity();
    FinalizeVecLoopPrices(pipe);
    FinalizeTransposeViews();
    FinalizeMatFifoViews();
    FinalizeRhsTransposes();
    FinalizeSplitGathers();
    if (backend_) {
      vec_memory_.capacity = backend_->GetMemSize(MemorySpace::Vec);
      ModelPipeStorage(std::move(pipe));
      uint64_t reserved_bytes = vec_memory_.pipe_storage.kind == VecMemoryRegion::PipeStorageKind::Authored
                                    ? vec_memory_.pipe_storage.vec_bytes
                                    : 0;
      // Pinned bases cannot be reused by the allocator, even across disjoint
      // live ranges. Reserve their entire footprint once, excluding their SSA
      // descriptors from the ordinary, lifetime-based allocation charges.
      bool has_declared = false;
      for (const auto& [var, name] : var_to_name_) {
        if (GetDeclaredAlloc(var->GetType()) && instance_.values.at(name).memory_space == MemorySpace::Vec) {
          vec_memory_.backings.try_emplace(name);
          has_declared = true;
        }
      }
      for (const auto& [var, index] : unmodeled_vec_vars_) {
        if (GetDeclaredAlloc(var->GetType())) {
          unmodeled_vec_tiles_[index].bytes = 0;
          has_declared = true;
        }
      }
      if (has_declared) {
        const uint64_t pinned = DeclaredVecAllocationBytes(func, backend_);
        reserved_bytes =
            std::min(reserved_bytes, vec_memory_.capacity) + std::min(pinned, vec_memory_.capacity);
      }
      RecordVecMemoryRegion(instance_, std::move(vec_memory_), vec_definitions_, vec_other_uses_,
                            vec_position_ + 1, reserved_bytes, unmodeled_vec_tiles_, implicit_vec_scratch_,
                            projected_vec_storage_);
    }
    if (bindings) {
      auto& site = bindings->sites[tile_prefix_];
      site.value_names = std::move(var_to_name_);
      site.standalone_handoffs = std::move(standalone_handoffs_);
      site.begin = begin;
      site.end = instance_.operations.size();
    }
  }

 private:
  void ModelPipeStorage(detail::VecPipeAnalysis facts) {
    auto& pipe = vec_memory_.pipe_storage;
    pipe = std::move(facts.storage);
    pipe.mandatory_vec_bytes = pipe.vec_bytes;
    if (!pipe.vec_bytes) return;
    for (const auto& pop : facts.popped_vec) {
      if (auto it = var_to_name_.find(pop.get()); it != var_to_name_.end()) {
        vec_memory_.backings.try_emplace(it->second);
      }
      if (auto it = unmodeled_vec_vars_.find(pop.get()); it != unmodeled_vec_vars_.end()) {
        unmodeled_vec_tiles_[it->second].bytes = 0;
      }
    }
    if (const auto* ctx = PassContext::Current(); ctx && ctx->GetMemoryPlanner() != MemoryPlanner::PyPTO) {
      return;
    }
    // A read of an allocated Vec result needs at least one buffer outside
    // the ring even if later values can reuse it. Use the logical byte count
    // as a lower bound so source pitch or allocator alignment cannot inflate it.
    for (const auto& var : facts.allocated_vec) {
      if (!tile_reads_.count(var.get()) || GetDeclaredAlloc(var->GetType())) continue;
      if (const auto bytes = cross_core_pipe::TryGetTileSlotSizeBytes(var->GetType())) {
        pipe.mandatory_vec_bytes = std::max(pipe.mandatory_vec_bytes, pipe.vec_bytes + *bytes);
      }
    }
    // A prior numerical cast owns Vec storage; it is not a view of the
    // popped payload. A widening cast that the backend forbids in-place
    // guarantees overlapping storage for that operand and its destination,
    // irrespective of allocator reuse elsewhere or the selected handoffs.
    std::unordered_set<const Var*> cast_results;
    for (const auto& stmt : facts.casts) {
      const auto cast = As<Call>(stmt->value_);
      const auto source = AsVarLike(cast->args_.front());
      const auto result = stmt->var_;
      if (source && cast_results.count(source.get()) && tile_reads_.count(result.get()) &&
          !GetDeclaredAlloc(source->GetType()) && !GetDeclaredAlloc(result->GetType())) {
        const auto alias = backend_->GetOpAliasRule(cast);
        const auto src_tile = As<TileType>(source->GetType());
        const auto dst_tile = As<TileType>(result->GetType());
        if (alias && alias->forbidden_output_alias_args &&
            std::count(alias->forbidden_output_alias_args->begin(), alias->forbidden_output_alias_args->end(),
                       0U) &&
            src_tile && dst_tile && src_tile->GetMemorySpace() == MemorySpace::Vec &&
            dst_tile->GetMemorySpace() == MemorySpace::Vec) {
          const auto source_bytes = cross_core_pipe::TryGetTileSlotSizeBytes(src_tile);
          const auto result_bytes = cross_core_pipe::TryGetTileSlotSizeBytes(dst_tile);
          if (source_bytes && result_bytes) {
            pipe.mandatory_vec_bytes =
                std::max(pipe.mandatory_vec_bytes, pipe.vec_bytes + *source_bytes + *result_bytes);
          }
        }
      }
      cast_results.insert(result.get());
    }
  }

  void AliasVecStorage(const VarPtr& result, const VarPtr& input) {
    if (!result || !input) return;
    const auto output_type = As<TileType>(result->GetType());
    const auto input_type = As<TileType>(input->GetType());
    if (output_type && output_type->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec &&
        input_type && input_type->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec) {
      vec_storage_.Union(result.get(), input.get());
    }
  }

  void AliasVecStorageExpression(const VarPtr& result, const ExprPtr& input) {
    if (auto source = AsVarLike(input)) {
      AliasVecStorage(result, source);
    } else if (const auto type = As<TileType>(result->GetType());
               type && type->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec &&
               As<TupleGetItemExpr>(input)) {
      vec_projection_aliases_.emplace_back(result, input);
    }
  }

  void BindVecValueAlias(const VarPtr& result, const VarPtr& input) {
    AliasVecStorage(result, input);
    if (const auto modeled = var_to_name_.find(input.get()); modeled != var_to_name_.end()) {
      var_to_name_[result.get()] = modeled->second;
    } else if (const auto allocation = unmodeled_vec_vars_.find(input.get());
               allocation != unmodeled_vec_vars_.end()) {
      unmodeled_vec_vars_.emplace(result.get(), allocation->second);
    }
  }

  // Process each projected expression and slot once across all queries. A
  // previous alias stands for the same possible backing group. A null alias
  // denotes a write through an inline projection with no result SSA binding.
  using VecProjectionAliases = std::map<std::pair<const Expr*, std::vector<size_t>>, const Var*>;

  void TraceVecProjection(const Var* alias, const ExprPtr& expression, VecProjectionAliases& projections,
                          std::optional<size_t> read_position = std::nullopt,
                          std::unordered_set<const Var*>* metadata_targets = nullptr) {
    auto& writes = metadata_targets ? *metadata_targets : vec_written_vars_;
    auto resolve = [&](auto& self, const ExprPtr& expr, std::vector<size_t> path) -> void {
      if (!expr) return;
      auto [prior, inserted] = projections.try_emplace(std::make_pair(expr.get(), path), alias);
      if (!inserted) {
        if (alias && prior->second) {
          vec_storage_.Union(alias, prior->second);
        } else if (const auto* written = alias ? alias : prior->second) {
          writes.insert(written);
        }
        return;
      }
      if (auto item = As<TupleGetItemExpr>(expr)) {
        path.push_back(static_cast<size_t>(item->index_));
        self(self, item->tuple_, std::move(path));
      } else if (auto tuple = As<MakeTuple>(expr);
                 tuple && !path.empty() && path.back() < tuple->elements_.size()) {
        const auto index = path.back();
        path.pop_back();
        self(self, tuple->elements_[index], std::move(path));
      } else if (auto var = AsVarLike(expr)) {
        const auto type = As<TileType>(var->GetType());
        if (path.empty() && type && type->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec) {
          if (read_position) {
            RecordOtherVecUse(var, *read_position);
            inline_vec_sources_.insert(var.get());
          } else if (alias) {
            vec_storage_.Union(alias, var.get());
            if (!var_to_name_.count(var.get()) && !unmodeled_vec_vars_.count(var.get())) {
              unresolved_vec_projections_.insert(alias);
            }
          } else {
            writes.insert(var.get());
          }
        } else if (auto sources = vec_tuple_sources_.find(var.get()); sources != vec_tuple_sources_.end()) {
          for (const auto& source : sources->second) self(self, source, path);
        } else if (alias) {
          unresolved_vec_projections_.insert(alias);
        }
      } else if (alias) {
        unresolved_vec_projections_.insert(alias);
      }
    };
    resolve(resolve, expression, {});
  }

  static bool WritesVecOperand(const CallPtr& call, size_t index) {
    const auto* entry = LookupOpEntry(call->op_);
    if (!entry) return true;  // An opaque call can write through a tile argument.
    if (entry->GetIRStage() == OpIRStage::Buffer) {
      const auto access = entry->GetBufferArgEffect(index).data;
      return access == BufferAccess::Write || access == BufferAccess::ReadWrite;
    }
    return IsTileWorkspace(call, index) || ArgEffectWrites(entry->GetArgEffect(index, call->kwargs_));
  }

  struct RhsWriteEvent {
    size_t position;
    const Var* storage;
  };

  // Track effects on the same timeline used for UB pressure. Barriers and
  // unclassified calls are opaque even when they lack explicit Vec arguments.
  void RecordRhsEffects(const CallPtr& call) {
    if (!rhs_view_ || mx_right_inputs_.empty()) return;
    const size_t position = vec_position_ + 1;
    const auto* entry = LookupOpEntry(call->op_);
    const auto& name = call->op_->name_;
    if (!entry || !call->attrs_.empty() || (name.rfind("tile.", 0) != 0 && name.rfind("tensor.", 0) != 0) ||
        op_predicates::IsTPush(call) || op_predicates::IsTPop(call) ||
        entry->GetExecutionMemoryAccessEvidence() == ExecutionMemoryAccessEvidence::Unknown) {
      rhs_fences_.push_back(position);
      return;
    }
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto& arg = call->args_[i];
      const auto tile = As<TileType>(arg->GetType());
      if (!tile || tile->GetMemorySpace().value_or(MemorySpace::Vec) != MemorySpace::Vec ||
          !WritesVecOperand(call, i)) {
        continue;
      }
      if (const auto var = AsVarLike(arg)) {
        rhs_writes_.push_back({position, var.get()});
      } else {
        rhs_fences_.push_back(position);
      }
    }
  }

  void RecordVecAccesses(const CallPtr& call) {
    RecordRhsEffects(call);
    if (IsOp(call, "tile.set_validshape") && call->args_.size() == 3) {
      const auto tile = As<TileType>(call->args_.front()->GetType());
      if (tile && tile->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec) {
        vec_validity_adjustments_.push_back(call->args_.front());
      }
    }
    for (size_t index = 0; index < call->args_.size(); ++index) {
      const auto& arg = call->args_[index];
      if (auto type = As<TileType>(arg->GetType());
          type && type->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec) {
        if (As<TupleGetItemExpr>(arg)) {
          vec_projected_reads_.emplace_back(arg, vec_position_ + 1);
          if (WritesVecOperand(call, index)) vec_written_projections_.push_back(arg);
        } else if (auto var = AsVarLike(arg); var && WritesVecOperand(call, index)) {
          vec_written_vars_.insert(var.get());
        }
      }
    }
  }

  // Projected tuples and set_validshape may invalidate a seemingly dense
  // operand, including across a loop backedge. Price only after both analyses.
  void FinalizeVecLoopPrices(const detail::VecPipeAnalysis& pipe) {
    // A received FIFO descriptor is bound by TPOP. Even a full incoming
    // tile cannot be replaced with a local allocation descriptor.
    for (const auto& pop : pipe.popped_vec) {
      if (auto* node = LookupTileValue(pop.get())) nonlocal_vec_handles_.insert(node->name);
    }
    for (const auto& [index, traversal] : vec_loop_operations_) {
      auto& op = instance_.operations[index];
      const auto& dst = instance_.values.at(op.output);
      const auto dense = [&](const std::string& name) {
        const auto& value = instance_.values.at(name);
        return value.has_dense_vec_span && !value.is_strided_subview && !value.is_vec_slice &&
               !value.has_mutated_vec_validity && value.shape == dst.shape &&
               value.dtype == traversal.input_dtype;
      };
      if (!std::all_of(op.inputs.begin(), op.inputs.end(), dense)) continue;
      for (auto& config : op.configs) {
        // Price the operands actually read by the instruction. A private
        // adapter or conversion gives even an external input a local tile.
        bool uniform = true;
        bool local = true;
        for (size_t slot = 0; slot < op.inputs.size(); ++slot) {
          const auto layout = config.ExecutionInputLayout(slot);
          uniform &= layout == config.output_layout;
          const auto& name = op.inputs[slot];
          if (nonlocal_vec_handles_.count(name) && layout == instance_.values.at(name).current_layout) {
            local = false;
          }
        }
        if (!uniform) continue;
        config.op_cost_cycles = model_.EstimateVecLoopCost(dst, config.output_layout, traversal, local);
        if (config.output_layout == dst.current_layout) {
          state_.declared_prices.at(index).cycles = config.op_cost_cycles;
        }
      }
    }
  }

  void FinalizeVecValidity() {
    if (vec_validity_adjustments_.empty()) return;
    std::unordered_set<const Var*> roots;
    bool has_unknown_target = false;
    for (const auto& expression : vec_validity_adjustments_) {
      VecProjectionAliases paths;
      std::unordered_set<const Var*> targets;
      TraceVecProjection(nullptr, expression, paths, std::nullopt, &targets);
      has_unknown_target |= targets.empty();
      for (const auto* target : targets) roots.insert(vec_storage_.Find(target));
    }
    // Runtime validity edits follow aliases but do not change the pass's
    // data-write, allocation, or layout-feasibility rules.
    for (const auto& [var, name] : var_to_name_) {
      auto& value = instance_.values.at(name);
      if (value.memory_space == MemorySpace::Vec &&
          (has_unknown_target || roots.count(vec_storage_.Find(var)))) {
        value.has_mutated_vec_validity = true;
      }
    }
  }

  void FinalizeMutableVecConfigs(size_t first_op) {
    // Backedge definitions can occur after the projection in source order.
    // Resolve inline readers latest-first so shared tuple paths are visited
    // only for the last use. They extend the actual slot's allocation.
    VecProjectionAliases read_paths;
    for (auto it = vec_projected_reads_.rbegin(); it != vec_projected_reads_.rend(); ++it) {
      TraceVecProjection(nullptr, it->first, read_paths, it->second);
    }
    VecProjectionAliases projections;
    for (const auto& [result, expression] : vec_projection_aliases_) {
      TraceVecProjection(result.get(), expression, projections);
    }
    for (const auto& projection : vec_written_projections_) {
      TraceVecProjection(nullptr, projection, projections);
    }
    if (vec_written_vars_.empty() && vec_projection_aliases_.empty() && inline_vec_sources_.empty()) return;
    std::unordered_set<const Var*> written_roots;
    for (const auto* var : vec_written_vars_) written_roots.insert(vec_storage_.Find(var));
    for (const auto& [result, _] : vec_projection_aliases_) {
      auto& group = projected_vec_storage_[vec_storage_.Find(result.get())];
      if (const auto* node = LookupTileValue(result.get())) group.descriptors.insert(node->name);
    }
    for (const auto* var : inline_vec_sources_) projected_vec_storage_.try_emplace(vec_storage_.Find(var));
    for (const auto* var : unresolved_vec_projections_) {
      projected_vec_storage_.at(vec_storage_.Find(var)).unknown_source = true;
    }
    std::unordered_set<std::string> pinned;
    for (const auto& [var, name] : var_to_name_) {
      const auto* root = vec_storage_.Find(var);
      if (written_roots.count(root) != 0) {
        instance_.values.at(name).has_mutable_vec_backing = true;
      }
      // Tuple descriptors can be observed by projections outside the layout
      // model. Keep the representation of each projected slot consistent.
      if (auto group = projected_vec_storage_.find(root); group != projected_vec_storage_.end()) {
        group->second.names.insert(name);
        if (const auto tile = As<TileType>(var->GetType())) {
          const auto& value = instance_.values.at(name);
          const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
          if (value.current_layout == LayoutSpec::RowMajorFlat() &&
              ((view.start_offset && !IsConstValue(view.start_offset, 0)) ||
               (!view.stride.empty() && !detail::HasCanonicalRowStride(view, value)))) {
            group->second.has_nondense_view = true;
          }
        }
        pinned.insert(name);
      }
    }
    for (const auto& [var, index] : unmodeled_vec_vars_) {
      if (unmodeled_vec_tiles_[index].registered_name) continue;
      if (auto group = projected_vec_storage_.find(vec_storage_.Find(var));
          group != projected_vec_storage_.end()) {
        group->second.unmodeled.insert(index);
      }
    }
    for (const auto& [_, group] : projected_vec_storage_) {
      bool strided = group.unknown_source || !group.unmodeled.empty() || group.has_nondense_view;
      bool slice = false;
      bool dense = true;
      for (const auto& name : group.names) {
        const auto& node = instance_.values.at(name);
        strided |= node.is_strided_subview;
        slice |= node.is_vec_slice;
        dense &= node.has_dense_vec_span;
      }
      // A projection's printed descriptor does not encode the parent's pitch.
      // Apply the most restrictive possible geometry to it and its views;
      // independently allocated roots retain their own descriptor.
      for (const auto& name : group.names) {
        if (!group.descriptors.count(name) && !vec_memory_.backings.count(name)) continue;
        auto& node = instance_.values.at(name);
        node.is_strided_subview |= strided;
        node.is_vec_slice |= slice;
        node.has_dense_vec_span &= dense;
        if (strided && !model_.SupportsStridedVecRelayout()) node.admissible_layouts = {node.current_layout};
      }
    }
    // Record adapter geometry here. The finalizer charges it once, after
    // all implementation replacements and pruning are complete.
    for (size_t index = first_op; index < instance_.operations.size(); ++index) {
      auto& op = instance_.operations[index];
      const auto& output = instance_.values.at(op.output);
      const auto reserved = vec_storage_inputs_.find(op.op_id);
      const bool control = IsVecControlTransfer(op);
      auto configure = [&](OperatorConfig& cfg) {
        if (cfg.vec_to_mat_source) {
          const size_t slot = *cfg.vec_to_mat_source;
          const auto& input = instance_.values.at(op.inputs[slot]);
          const auto execution = cfg.ExecutionInputLayout(slot);
          // Alias analysis can discover a write after the handoff was built.
          // The private pack already exists, so discard the stale shared one.
          if (input.has_mutable_vec_backing && cfg.HasSharedVecToMatPack()) return false;
          const bool local_pack = execution != cfg.input_layouts[slot];
          if (input.is_strided_subview || input.is_vec_slice ||
              (execution != input.current_layout &&
               !(local_pack
                     ? model_.GetVecConversionStorage(input, input.current_layout, execution).has_value()
                     : model_.SupportsVecTileConversion(input, input.current_layout, execution)))) {
            return false;
          }
        }
        if (op.op_name == "tile.move" && !op.inputs.empty() && pinned.count(op.inputs.front()) &&
            !model_.IsValidMoveConfig(instance_.values.at(op.inputs.front()), output,
                                      cfg.input_layouts.front(), cfg.output_layout)) {
          return false;
        }
        // Preserve physical descriptors throughout a mutable alias group. A
        // converted view or write target would redirect later writes to a copy.
        if ((output.has_mutable_vec_backing || pinned.count(output.name) != 0) &&
            cfg.output_layout != output.current_layout) {
          // A load defines fresh storage, so it can first use its native
          // transfer layout and initialize the backing that its aliases expect.
          if (op.op_name != "tile.load" ||
              !IsFlatVecTransposePair(cfg.output_layout, output.current_layout) ||
              !model_.SupportsVecTileConversion(output, cfg.output_layout, output.current_layout)) {
            return false;
          }
          cfg.local_vec_load_layout = cfg.output_layout;
          cfg.output_layout = output.current_layout;
        }
        detail::InputUseSetter uses(cfg);
        for (size_t i = 0; i < op.inputs.size(); ++i) {
          const auto& input = instance_.values.at(op.inputs[i]);
          if (!input.has_mutable_vec_backing) continue;
          const auto required = cfg.input_layouts[i];
          if (required == input.current_layout) continue;
          if (control || (reserved != vec_storage_inputs_.end() && reserved->second.count(i) != 0) ||
              !model_.SupportsVecTileConversion(input, input.current_layout, required)) {
            return false;
          }
          const auto source = cfg.required_source_input == i ? cfg.RequiredSourceLayout() : std::nullopt;
          uses.Set(i, {input.current_layout, source, required});
        }
        return true;
      };
      std::vector<OperatorConfig> supported;
      supported.reserve(op.configs.size());
      for (auto& cfg : op.configs) {
        if (configure(cfg)) supported.push_back(std::move(cfg));
      }
      if (supported.empty() && !op.configs.empty() && op.configs.front().vec_to_mat_source &&
          (op.op_name == "tile.move" || op.op_name == "tile.assemble")) {
        // The projection's logical descriptor passed the initial boundary check,
        // but its resolved backing cannot supply any selected route. Preserve
        // the backend's ordinary transfer and account for its private NZ adapter.
        const auto slot = *op.configs.front().vec_to_mat_source;
        const auto& input = instance_.values.at(op.inputs[slot]);
        const auto price =
            detail::PriceFallbackHandoff(model_, input, output, FallbackHandoffKindFor(op, slot));
        if (price.packed_bytes > 0) {
          implicit_vec_scratch_.emplace_back(vec_memory_.operation_positions[index - first_op],
                                             price.packed_bytes);
        }
        std::vector<LayoutSpec> inputs;
        for (const auto& name : op.inputs) inputs.push_back(instance_.values.at(name).current_layout);
        supported.push_back(OperatorConfig{op.op_id, op.op_name, std::move(inputs), output.current_layout,
                                           price.cycles, "Backend Vec-to-Mat transfer"});
      }
      op.configs = std::move(supported);
    }
  }

  void RegisterGmVar(const VarPtr& param, bool formal = false, size_t param_index = 0) {
    auto tt = AsTensorTypeLike(param->GetType());
    if (!tt) {
      return;
    }
    const bool is_distributed = IsA<DistributedTensorType>(param->GetType());
    auto [shape, is_static] = TensorShapeWithDynamicFallback(tt->shape_);
    if (shape.empty()) {
      return;
    }
    auto name_it = gm_names_.find(param.get());
    if (name_it == gm_names_.end()) return;
    std::string name = name_it->second;
    // A device formal describes one matrix. The GM decision represents the
    // entire public input, including any bank ranks not used by this site.
    bool selectable_host_projection = false;
    const auto declared_layout = LayoutSpec::Tensor(detail::TensorTypeLayout(tt));
    if (auto input = input_roots_.host_inputs.find(name);
        input != input_roots_.host_inputs.end() && orch_.projected_dispatches.count(name) &&
        orch_.nz_ineligible_names.count(name) == 0 && orch_.reshaped_names.count(name) == 0 &&
        HasDenseLogicalInputLayout(tt) && tt->dtype_ == input->second->dtype_) {
      const auto input_shape = IsNzCompatibleTensorType(input->second, 4);
      if (input_shape && is_static && shape.size() == 2 &&
          std::equal(shape.begin(), shape.end(), input_shape->end() - 2)) {
        selectable_host_projection = true;
        shape = *input_shape;
      }
    }
    // The supplier starts with logical ND bytes even where a device formal
    // contains an authored NZ preference. A proven projection can reopen it.
    const LayoutSpec cur_layout = selectable_host_projection ? LayoutSpec::ND() : declared_layout;
    const bool is_ext_out = orch_.external_outputs.count(name) != 0;
    const bool is_reusable =
        input_roots_.reusable.count(name) != 0 ||
        (input_roots_.nz.empty() && (input_roots_.reusable.count(CleanName(param->name_hint_)) ||
                                     input_roots_.reusable.count(param->name_hint_)));
    // Reuse affects amortization. Changing a caller-owned buffer also requires
    // explicit permission to change the input or output representation.
    const bool owned = orch_.internal_buffers.count(name) != 0;
    // A packed FP4 layout change retargets the dtype's carrier axis. This
    // pass can keep a declared packed descriptor but cannot reuse its shape
    // to introduce a different GM layout.
    const bool allow_relayout =
        !is_distributed && !tt->dtype_.IsPackedFp4() && tt->dtype_ != DataType::FP8E8M0 &&
        !IsMxTensorLayout(cur_layout.tensor_layout) &&
        (is_ext_out
             ? model_.allow_external_output_relayout
             : (owned ||
                (formal && (policy_.allow_external_input_relayout || selectable_host_projection ||
                            (input_roots_.host_inputs.count(name) == 0 && input_roots_.nz.count(name))))));
    // The logical NZ selection pipeline reaches this point before blocking. Only
    // private, dense, unaliased-by-opaque-code storage may shed its declared layout.
    const auto& view = tt->tensor_view_;
    const bool compact_dn_stride = cur_layout == LayoutSpec::DN() && is_static && shape.size() == 2 && view &&
                                   StaticShape(view->stride) == std::vector<int64_t>{1, shape[0]};
    const bool private_dense = policy_.reselect_internal_layouts && owned && !is_ext_out && allow_relayout &&
                               is_static && view && !view->nz_blocked &&
                               (view->stride.empty() || compact_dn_stride) && view->valid_shape.empty() &&
                               view->pad == PadValue::null && orch_.reshaped_names.count(name) == 0;
    const bool reopen =
        private_dense && ((cur_layout == LayoutSpec::NZ() && orch_.nz_ineligible_names.count(name) == 0) ||
                          (cur_layout == LayoutSpec::DN() && orch_.dn_ineligible_names.count(name) == 0));
    const bool allow_nz =
        !is_distributed && is_static && (cur_layout == LayoutSpec::ND() || reopen) &&
        orch_.reshaped_names.count(name) == 0 && orch_.nz_ineligible_names.count(name) == 0 &&
        (selectable_host_projection || IsNzCompatibleShape(shape, tt->dtype_) ||
         (input_roots_.host_inputs.count(name) == 0 && input_roots_.nz.count(name) &&
          HasDenseLogicalInputLayout(tt) && IsAlignedSingletonMatrixShape(shape, tt->dtype_))) &&
        allow_relayout;
    // Promoting a host argument to DN changes its physical strides. Only introduce
    // DN for buffers owned by the orchestration, where the pass controls both ends.
    const bool allow_dn = owned && !is_ext_out && !is_distributed && is_static && shape.size() == 2 &&
                          (cur_layout == LayoutSpec::ND() || cur_layout == LayoutSpec::DN() || reopen) &&
                          orch_.reshaped_names.count(name) == 0 &&
                          orch_.dn_ineligible_names.count(name) == 0 && allow_relayout;
    std::vector<LayoutSpec> adm_list{cur_layout};
    if (reopen) adm_list.push_back(LayoutSpec::ND());
    if (allow_dn && cur_layout != LayoutSpec::DN()) {
      adm_list.push_back(LayoutSpec::DN());
    }
    if (allow_nz && cur_layout != LayoutSpec::NZ()) {
      adm_list.push_back(LayoutSpec::NZ());
    }

    if (const ValueNode* prev = instance_.FindValue(name); prev != nullptr) {
      if (!formal) {
        // A local alias shares the registered storage even when its logical
        // shape is smaller than the backing allocation.
        var_to_name_[param.get()] = name;
        return;
      }
      if (prev->current_layout == cur_layout && prev->dtype == tt->dtype_ && prev->shape == shape) {
        var_to_name_[param.get()] = name;
        std::vector<LayoutSpec> common;
        for (const auto& lay : prev->admissible_layouts) {
          if (std::find(adm_list.begin(), adm_list.end(), lay) != adm_list.end()) {
            common.push_back(lay);
          }
        }
        if (common.empty()) {
          common.push_back(prev->current_layout);
        }
        if (common != prev->admissible_layouts) {
          ValueNode updated = *prev;
          updated.admissible_layouts = std::move(common);
          instance_.AddValue(std::move(updated));
        }
        return;
      }
      if (prev->admissible_layouts.size() != 1 || prev->admissible_layouts[0] != prev->current_layout) {
        ValueNode updated = *prev;
        updated.admissible_layouts = {prev->current_layout};
        instance_.AddValue(std::move(updated));
      }
      name = "$" + tile_prefix_ + "gm.formal." + std::to_string(param_index);
      adm_list = {cur_layout};
    }

    var_to_name_[param.get()] = name;
    ValueNode node;
    node.name = name;
    node.shape = std::move(shape);
    node.dtype = tt->dtype_;
    node.memory_space = MemorySpace::DDR;
    node.current_layout = cur_layout;
    node.admissible_layouts = std::move(adm_list);
    node.producer_op_id = std::nullopt;
    node.is_reusable_weight = is_reusable;
    node.is_external_output = is_ext_out;
    node.is_named_nz_input = input_roots_.nz.count(name) != 0;
    instance_.AddValue(std::move(node));
  }

  void RegisterGmDefinitions(const StmtPtr& stmt) {
    if (auto assign = As<AssignStmt>(stmt)) {
      RegisterGmVar(assign->var_);
    } else if (auto loop = As<ForStmt>(stmt)) {
      for (const auto& arg : loop->iter_args_) RegisterGmVar(arg);
      for (const auto& result : loop->return_vars_) RegisterGmVar(result);
    } else if (auto loop = As<WhileStmt>(stmt)) {
      for (const auto& arg : loop->iter_args_) RegisterGmVar(arg);
      for (const auto& result : loop->return_vars_) RegisterGmVar(result);
    } else if (auto branch = As<IfStmt>(stmt)) {
      for (const auto& result : branch->return_vars_) RegisterGmVar(result);
    }
    for (const auto& child : IterChildStmts(stmt)) RegisterGmDefinitions(child);
  }

  static std::optional<std::pair<std::vector<int64_t>, int>> IsVecNzTileShapeEligible(const VarPtr& var) {
    auto tile_type = As<TileType>(var->GetType());
    if (!tile_type) return std::nullopt;
    const MemorySpace space = tile_type->GetMemorySpace().value_or(MemorySpace::Vec);
    if (space != MemorySpace::Vec || EffectiveTileLayout(tile_type) != LayoutSpec::RowMajorFlat()) {
      return std::nullopt;
    }
    auto shape = StaticShape(tile_type->shape_);
    auto c0_opt = TryC0Elements(tile_type->dtype_);
    if (!shape.has_value() || !c0_opt.has_value() || shape->size() != 2 || (*shape)[0] <= 0 ||
        (*shape)[1] <= 0 || *c0_opt <= 0 || ((*shape)[0] % 16) != 0 || ((*shape)[1] % *c0_opt) != 0) {
      return std::nullopt;
    }
    if (tile_type->tile_view_.has_value() && !tile_type->tile_view_->valid_shape.empty() &&
        StaticShape(tile_type->tile_view_->valid_shape) != shape) {
      return std::nullopt;
    }
    return std::make_pair(*shape, *c0_opt);
  }

  void ClassifyVecCallRoles(const CallPtr& call, const VarPtr& lhs) {
    const std::string& op_name = call->op_->name_;
    for (const auto& [index, var] : TileOperands(call)) {
      if (IsTileWorkspace(call, index)) {
        vec_tmp_vars_.insert(var.get());
      } else {
        vec_non_tmp_vars_.insert(var.get());
        if (IsOp(call, "tile.reshape")) vec_non_row_expand_consumer_vars_.insert(var.get());
      }
    }
    if (lhs && As<TileType>(lhs->GetType()) && !IsOp(call, "tile.create")) {
      vec_non_tmp_vars_.insert(lhs.get());
    }
    if (lhs && As<TileType>(lhs->GetType()) && IsOp(call, "tile.create")) {
      vec_non_row_expand_consumer_vars_.insert(lhs.get());
    }
    if (lhs && RowReductionOps().count(op_name) != 0) {
      vec_row_reduction_vars_.insert(lhs.get());
    }
    if (IsOp(call, "tile.row_expand_add") && call->args_.size() >= 2) {
      if (auto v = AsVarLike(call->args_[1])) {
        vec_row_expand_add_vars_.insert(v.get());
      }
    }
  }

  void AnalyzeVecTiles(const FunctionPtr& func) {
    vec_tmp_vars_.clear();
    vec_non_tmp_vars_.clear();
    vec_row_expand_add_vars_.clear();
    vec_non_row_expand_consumer_vars_.clear();
    vec_row_reduction_vars_.clear();
    vec_nz_eligible_vars_.clear();
    nz_fact_ctx_ = NzFactContext{};

    const auto& tensor_vars = var_to_name_;
    std::unordered_map<const Var*, std::vector<const Var*>> assign_aliases;
    VarUnionFind uf;
    std::unordered_set<const Var*> disqualified;
    std::vector<const Var*> disqualified_order;
    auto mark_disqualified = [&](const Var* v) {
      if (v != nullptr && disqualified.insert(v).second) {
        disqualified_order.push_back(v);
      }
    };
    std::unordered_map<const Var*, std::pair<std::vector<int64_t>, int>> comp_sig;

    for (size_t idx = 0; idx < func->params_.size(); ++idx) {
      const auto& param = func->params_[idx];
      if (As<ScalarType>(param->GetType())) {
        auto it = orch_.param_steps.find({func->name_, idx});
        if (it != orch_.param_steps.end()) {
          nz_fact_ctx_.SeedParamStep(param, it->second);
        }
      } else if (As<TileType>(param->GetType())) {
        mark_disqualified(param.get());
        vec_non_row_expand_consumer_vars_.insert(param.get());
      }
    }

    auto scan_facts = [&](auto& self, const StmtPtr& stmt) -> void {
      if (auto as = As<AssignStmt>(stmt)) {
        if (As<ScalarType>(as->var_->GetType())) {
          nz_fact_ctx_.scalar_defs[as->var_.get()] = as->value_;
          if (auto call = As<Call>(as->value_);
              call && (IsOp(call, "tile.get_block_idx") || IsOp(call, "tile.get_block_num"))) {
            nz_fact_ctx_.non_neg_vars.insert(as->var_.get());
          }
        }
      } else if (auto fs = As<ForStmt>(stmt)) {
        nz_fact_ctx_.loop_ranges[fs->loop_var_.get()] = {fs->start_, fs->stop_, fs->step_};
        for (const auto& ia : fs->iter_args_) {
          if (As<TileType>(ia->GetType())) {
            mark_disqualified(ia.get());
            vec_non_row_expand_consumer_vars_.insert(ia.get());
            if (auto iv = AsVarLike(ia->initValue_)) {
              mark_disqualified(iv.get());
              vec_non_row_expand_consumer_vars_.insert(iv.get());
            }
          }
        }
        for (size_t i = 0; i < fs->return_vars_.size() && i < fs->iter_args_.size(); ++i) {
          if (As<TileType>(fs->return_vars_[i]->GetType())) {
            mark_disqualified(fs->return_vars_[i].get());
            vec_non_row_expand_consumer_vars_.insert(fs->return_vars_[i].get());
          }
        }
      } else if (auto ws = As<WhileStmt>(stmt)) {
        for (const auto& ia : ws->iter_args_) {
          if (As<TileType>(ia->GetType())) {
            mark_disqualified(ia.get());
            vec_non_row_expand_consumer_vars_.insert(ia.get());
            if (auto iv = AsVarLike(ia->initValue_)) {
              mark_disqualified(iv.get());
              vec_non_row_expand_consumer_vars_.insert(iv.get());
            }
          }
        }
        for (size_t i = 0; i < ws->return_vars_.size() && i < ws->iter_args_.size(); ++i) {
          if (As<TileType>(ws->return_vars_[i]->GetType())) {
            mark_disqualified(ws->return_vars_[i].get());
            vec_non_row_expand_consumer_vars_.insert(ws->return_vars_[i].get());
          }
        }
      } else if (auto ifs = As<IfStmt>(stmt)) {
        for (const auto& rv : ifs->return_vars_) {
          if (As<TileType>(rv->GetType())) {
            mark_disqualified(rv.get());
            vec_non_row_expand_consumer_vars_.insert(rv.get());
          }
        }
      }
      for (const auto& child : IterChildStmts(stmt)) {
        self(self, child);
      }
    };
    scan_facts(scan_facts, func->body_);
    const auto facts = nz_fact_ctx_.Facts();

    auto union_nz = [&](const Var* u, const Var* v) {
      const Var* ru = uf.Find(u);
      const Var* rv = uf.Find(v);
      if (ru == rv) return;
      const Var* r = uf.Union(ru, rv);
      const Var* other = (r == ru) ? rv : ru;
      if (disqualified.count(ru) != 0 || disqualified.count(rv) != 0) {
        mark_disqualified(r);
      }
      auto it_r = comp_sig.find(r);
      auto it_o = comp_sig.find(other);
      if (it_r != comp_sig.end() && it_o != comp_sig.end() && it_r->second != it_o->second) {
        mark_disqualified(r);
      } else if (it_o != comp_sig.end() && it_r == comp_sig.end()) {
        comp_sig.emplace(r, it_o->second);
      }
    };

    auto check_tile_eligible = [&](const VarPtr& var) {
      auto sig = IsVecNzTileShapeEligible(var);
      if (!sig.has_value()) {
        mark_disqualified(var.get());
        return;
      }
      const Var* r = uf.Find(var.get());
      auto it = comp_sig.find(r);
      if (it != comp_sig.end() && it->second != *sig) {
        mark_disqualified(r);
      } else {
        comp_sig.emplace(r, *sig);
      }
    };

    auto check_load_or_store_nz = [&](const CallPtr& call, const VarPtr& tile_var, const ExprPtr& gm_arg,
                                      bool is_store) {
      auto tt = As<TileType>(tile_var->GetType());
      if (!tt || tt->GetMemorySpace().value_or(MemorySpace::Vec) != MemorySpace::Vec) {
        return;
      }
      check_tile_eligible(tile_var);
      auto gm_v = AsVarLike(gm_arg);
      const ValueNode* gm_node = nullptr;
      if (gm_v) {
        auto it = tensor_vars.find(gm_v.get());
        if (it != tensor_vars.end()) {
          gm_node = instance_.FindValue(it->second);
        }
      }
      const bool gm_allows_nz =
          gm_node != nullptr &&
          std::find(gm_node->admissible_layouts.begin(), gm_node->admissible_layouts.end(),
                    LayoutSpec::NZ()) != gm_node->admissible_layouts.end();
      const bool nz_ok = gm_allows_nz && gm_v &&
                         (is_store ? IsNzCompatibleVecTileStoreCall(call, gm_v->GetType(), facts)
                                   : IsNzCompatibleTileLoadCall(call, gm_v->GetType(), facts, model_));
      if (!nz_ok) {
        mark_disqualified(tile_var.get());
      }
    };

    size_t c2v_stores = 0;
    auto visit_call = [&](const CallPtr& call, const VarPtr& lhs) {
      ClassifyVecCallRoles(call, lhs);
      if (lhs && lhs.get() == configurable_c2v_) {
        const auto src = call->args_.empty() ? nullptr : As<TileType>(call->args_.front()->GetType());
        if (!IsOp(call, "tile.move") || !src || src->GetMemorySpace() != MemorySpace::Acc ||
            call->HasKwarg("blayout") || call->HasKwarg("slayout")) {
          configurable_c2v_ = nullptr;
        } else if (src->dtype_ == DataType::FP32) {
          // Configured NZ2NZ writes FP32 in standard 512-byte boxes.
          check_tile_eligible(lhs);
          return;
        }
      }
      const std::string& op_name = call->op_->name_;
      if (IsOp(call, "tile.load") && lhs && As<TileType>(lhs->GetType())) {
        check_load_or_store_nz(call, lhs, !call->args_.empty() ? call->args_[0] : nullptr, false);
      } else if (IsOp(call, "tile.store") && call->args_.size() >= 3) {
        if (auto tv = AsVarLike(call->args_[0]); tv && As<TileType>(tv->GetType())) {
          if (tv.get() == configurable_c2v_) ++c2v_stores;
          check_load_or_store_nz(call, tv, call->args_[2], true);
        }
      } else if ((IsOp(call, "tile.create") || IsOp(call, "tile.full")) && lhs &&
                 As<TileType>(lhs->GetType())) {
        mark_disqualified(lhs.get());
      } else if (op_name.rfind("tile.", 0) == 0) {
        std::vector<VarPtr> data_tiles;
        for (const auto& [index, var] : TileOperands(call)) {
          if (!IsTileWorkspace(call, index)) data_tiles.push_back(var);
        }
        if (lhs && As<TileType>(lhs->GetType())) {
          data_tiles.push_back(lhs);
        }
        for (const auto& tv : data_tiles) {
          check_tile_eligible(tv);
        }
        for (size_t i = 1; i < data_tiles.size(); ++i) {
          union_nz(data_tiles[0].get(), data_tiles[i].get());
        }
        if (!data_tiles.empty() && !backend::CanFlattenVecNzPointwise(call)) {
          mark_disqualified(data_tiles[0].get());
        }
      }
    };

    auto scan_calls = [&](auto& self, const StmtPtr& stmt) -> void {
      if (auto as = As<AssignStmt>(stmt)) {
        if (auto call = As<Call>(as->value_)) {
          visit_call(call, as->var_);
        } else if (auto rv = AsVarLike(as->value_); rv && As<TileType>(as->var_->GetType())) {
          union_nz(as->var_.get(), rv.get());
          assign_aliases[as->var_.get()].push_back(rv.get());
          assign_aliases[rv.get()].push_back(as->var_.get());
        }
      } else if (auto es = As<EvalStmt>(stmt)) {
        if (auto call = As<Call>(es->expr_)) {
          visit_call(call, nullptr);
        }
      } else if (auto rs = As<ReturnStmt>(stmt)) {
        for (const auto& val : rs->value_) {
          if (auto call = As<Call>(val)) {
            visit_call(call, nullptr);
          } else if (auto tv = AsVarLike(val); tv && As<TileType>(tv->GetType())) {
            vec_non_row_expand_consumer_vars_.insert(tv.get());
          }
        }
      } else {
        auto mark_yields = [&](const ControlFlowBodyPtr& body) {
          for (const auto& val : body->yield_values_) {
            if (auto tv = AsVarLike(val); tv && As<TileType>(tv->GetType())) {
              mark_disqualified(tv.get());
              vec_non_row_expand_consumer_vars_.insert(tv.get());
            }
          }
        };
        if (auto branch = As<IfStmt>(stmt)) {
          mark_yields(branch->then_body_);
          mark_yields(branch->else_body_);
        }
        auto mark_loop_inits = [&](const auto& loop) {
          mark_yields(loop->body_);
          for (const auto& ia : loop->iter_args_) {
            if (auto init = AsVarLike(ia->initValue_); init && As<TileType>(ia->GetType())) {
              mark_disqualified(init.get());
              vec_non_row_expand_consumer_vars_.insert(init.get());
            }
          }
        };
        if (auto fs = As<ForStmt>(stmt)) mark_loop_inits(fs);
        if (auto ws = As<WhileStmt>(stmt)) mark_loop_inits(ws);
      }
      for (const auto& child : IterChildStmts(stmt)) {
        self(self, child);
      }
    };
    scan_calls(scan_calls, func->body_);

    // Native NZ DMA consumes the boxed descriptor. The pointwise path
    // requires a flat view that PTOAS cannot form from a boxed TPOP.
    if (configurable_c2v_ && (!c2v_stores || tile_reads_[configurable_c2v_] != c2v_stores)) {
      mark_disqualified(configurable_c2v_);
    }

    // Propagate non-row-expand consumer usage across Var aliases so aliased row vectors
    // consumed outside `tile.row_expand_add` never receive `ROW_BCAST_FLAT`.
    std::vector<const Var*> aliases_to_visit(vec_non_row_expand_consumer_vars_.begin(),
                                             vec_non_row_expand_consumer_vars_.end());
    for (size_t i = 0; i < aliases_to_visit.size(); ++i) {
      auto aliases = assign_aliases.find(aliases_to_visit[i]);
      if (aliases == assign_aliases.end()) continue;
      for (const auto* alias : aliases->second) {
        if (vec_non_row_expand_consumer_vars_.insert(alias).second) {
          aliases_to_visit.push_back(alias);
        }
      }
    }

    for (const Var* v : vec_tmp_vars_) {
      if (vec_non_tmp_vars_.count(v) != 0) {
        mark_disqualified(v);
      }
    }
    std::unordered_set<const Var*> disq_roots;
    for (const Var* v : disqualified_order) {
      disq_roots.insert(uf.Find(v));
    }
    for (const Var* v : vec_non_tmp_vars_) {
      if (vec_tmp_vars_.count(v) == 0 && disq_roots.count(uf.Find(v)) == 0) {
        vec_nz_eligible_vars_.insert(v);
      }
    }
  }

  std::vector<LayoutSpec> AdmissibleVecTileLayouts(const VarPtr& var) {
    auto tile_type = As<TileType>(var->GetType());
    const LayoutSpec cur_layout = EffectiveTileLayout(tile_type);
    if (tile_type->dtype_.IsPackedFp4() || cur_layout.fractal == tile_view_semantics::kMXScaleFractal ||
        (vec_tmp_vars_.count(var.get()) != 0 && vec_non_tmp_vars_.count(var.get()) == 0)) {
      return {cur_layout};
    }
    auto shape = StaticShape(tile_type->shape_);
    if (!shape.has_value() || shape->size() != 2) {
      return {cur_layout};
    }
    const int64_t m_dim = (*shape)[0];
    const int64_t n_dim = (*shape)[1];
    const int bpe = DTypeByteWidthSafe(tile_type->dtype_);
    if (n_dim == 1 && (m_dim > 1 || vec_row_reduction_vars_.count(var.get()) != 0)) {
      std::vector<LayoutSpec> candidates{cur_layout};
      const bool valid_ok = !tile_type->tile_view_.has_value() ||
                            tile_type->tile_view_->valid_shape.empty() ||
                            StaticShape(tile_type->tile_view_->valid_shape) == shape;
      if (cur_layout == LayoutSpec::ColMajorFlat() && vec_row_expand_add_vars_.count(var.get()) != 0 &&
          vec_non_row_expand_consumer_vars_.count(var.get()) == 0 && m_dim > 1 && bpe > 0 &&
          ((m_dim * bpe) % 32) == 0 && IsTRowExpandAddDataType(tile_type->dtype_) && valid_ok) {
        candidates.push_back(LayoutSpec::RowBcastFlat());
      }
      return candidates;
    }
    if (m_dim == 1 && vec_row_reduction_vars_.count(var.get()) == 0) {
      return {cur_layout};
    }
    std::vector<LayoutSpec> candidates{cur_layout};
    const LayoutSpec other =
        cur_layout == LayoutSpec::RowMajorFlat() ? LayoutSpec::ColMajorFlat() : LayoutSpec::RowMajorFlat();
    if (var.get() == configurable_c2v_ ||
        model_.SupportsVecTileConversion(detail::VecTransposeGeometry(tile_type), cur_layout, other)) {
      candidates.push_back(other);
    }
    if (vec_nz_eligible_vars_.count(var.get()) != 0) {
      candidates.push_back(LayoutSpec::FractalNZ());
    }
    return candidates;
  }

  // Distinct SSA definitions can share a name hint, including a generated suffix.
  // A scratch allocation defines a value without advancing the operation counter.
  std::string FreshValueName(const std::string& hint) {
    if (instance_.FindValue(hint) == nullptr) return hint;
    const std::string base = hint + "_" + std::to_string(state_.op_counter);
    std::string candidate = base;
    while (instance_.FindValue(candidate) != nullptr) {
      candidate = base + "_" + std::to_string(next_value_suffix_++);
    }
    return candidate;
  }

  const ValueNode* RegisterTileVar(const VarPtr& var, const std::optional<std::string>& producer_op_id,
                                   const std::vector<std::string>& op_inputs = {},
                                   bool is_strided_subview = false, bool is_vec_slice = false) {
    auto tile_type = As<TileType>(var->GetType());
    if (!tile_type) return nullptr;
    auto shape = StaticShape(tile_type->shape_);
    if (!shape.has_value()) return nullptr;
    for (const auto& inp : op_inputs) {
      state_.consumed_values.insert(inp);
    }
    std::string name = tile_prefix_ + CleanName(var->name_hint_);
    if (instance_.FindValue(name) != nullptr) {
      name = FreshValueName(tile_prefix_ + var->name_hint_);
    }
    var_to_name_[var.get()] = name;
    const MemorySpace space = tile_type->GetMemorySpace().value_or(MemorySpace::Vec);
    const LayoutSpec cur_layout = EffectiveTileLayout(tile_type);
    std::vector<LayoutSpec> admissible;
    // A pinned slot exposes its representation to other handles. Strided
    // views also retain it when the target cannot materialize the relayout.
    if ((space == MemorySpace::Vec && GetDeclaredAlloc(tile_type)) ||
        (is_strided_subview && !model_.SupportsStridedVecRelayout())) {
      admissible = {cur_layout};
    } else if (space == MemorySpace::Vec) {
      admissible = AdmissibleVecTileLayouts(var);
      if (!producer_op_id.has_value()) {
        std::vector<LayoutSpec> filtered;
        for (const auto& lay : admissible) {
          if (lay != LayoutSpec::FractalNZ()) filtered.push_back(lay);
        }
        if (filtered.empty()) filtered.push_back(cur_layout);
        admissible = std::move(filtered);
      }
    } else {
      admissible = AdmissibleTileLayouts(tile_type);
    }
    if (std::find(admissible.begin(), admissible.end(), cur_layout) == admissible.end()) {
      admissible.insert(admissible.begin(), cur_layout);
    }
    ValueNode node;
    node.name = name;
    node.shape = std::move(*shape);
    node.dtype = tile_type->dtype_;
    node.memory_space = space;
    node.current_layout = cur_layout;
    node.admissible_layouts = std::move(admissible);
    node.producer_op_id = producer_op_id;
    node.is_strided_subview = is_strided_subview;
    node.has_dense_vec_span = space == MemorySpace::Vec && backend::HasDenseTileSpan(*tile_type);
    if (space == MemorySpace::Mat || space == MemorySpace::Left || space == MemorySpace::Right) {
      node.has_dense_matrix_span = backend::HasDenseTileSpan(*tile_type);
    }
    node.is_vec_slice = is_vec_slice;
    const bool track_conversion_domain =
        space == MemorySpace::Vec && (can_plan_aiv_insert_ || can_plan_mixed_fifo_);
    if (track_conversion_domain) vec_definition_domains_.emplace(name, vec_execution_domain_);
    if (space == MemorySpace::Vec && !producer_op_id) {
      node.conversion_invocations = InvocationCount(model_.expected_uses, loop_multiplier_);
      // A generic consumer can introduce an operand whose producer has no layout factor.
      size_t definition = vec_position_;
      if (auto it = unmodeled_vec_vars_.find(var.get()); it != unmodeled_vec_vars_.end()) {
        auto& tile = unmodeled_vec_tiles_[it->second];
        if (tile.registered_name) {
          var_to_name_[var.get()] = *tile.registered_name;
          return instance_.FindValue(*tile.registered_name);
        }
        definition = tile.definition;
        if (track_conversion_domain) vec_definition_domains_.at(name) = tile.execution_domain;
        // Writeback places a shared conversion at the definition, which may
        // execute less often than the consumer that first registers the tile.
        node.conversion_invocations = tile.conversion_invocations;
        vec_other_uses_[name] = tile.last;
        tile.registered_name = name;
      }
      nonlocal_vec_handles_.insert(name);
      vec_definitions_.emplace(name, definition);
    }
    instance_.AddValue(std::move(node));
    return instance_.FindValue(name);
  }

  std::string MakeOpId(const std::string& var_hint, const std::string& tag) {
    return tile_prefix_ + "op_" + std::to_string(state_.op_counter++) + "_" + var_hint + "_" + tag;
  }

  void RecordVecBacking(const ValueNode& view, const ValueNode& input) {
    if (view.memory_space != MemorySpace::Vec || input.memory_space != MemorySpace::Vec) return;
    auto& backings = vec_memory_.backings[view.name];
    if (std::find(backings.begin(), backings.end(), input.name) == backings.end()) {
      backings.push_back(input.name);
    }
  }

  static bool IsVecControlTransfer(const OperationNode& op) {
    return op.op_name == "control.if_join" || op.op_name == kVecLoopInitOp || op.op_name == kVecLoopYieldOp;
  }

  void AddOperation(OperationNode operation, LayoutCostModel::LoadPrice declared_price = {0}) {
    // Even a pure loop or join can carry a descriptor from a different region.
    if (IsVecControlTransfer(operation)) nonlocal_vec_handles_.insert(operation.output);
    state_.declared_prices.push_back(declared_price);
    vec_memory_.operation_positions.push_back(++vec_position_);
    ++vec_position_;  // The writer inserts conversion instructions after the operation.
    instance_.operations.push_back(std::move(operation));
  }

  void ExtractLoad(const AssignStmtPtr& op, const CallPtr& rhs) {
    if (rhs->args_.empty()) return;
    auto src_arg = AsVarLike(rhs->args_[0]);
    if (!src_arg || var_to_name_.count(src_arg.get()) == 0) return;
    const std::string src_name = var_to_name_.at(src_arg.get());
    const std::string op_id = MakeOpId(op->var_->name_hint_, "load");
    const ValueNode* dst_node = RegisterTileVar(op->var_, op_id, {src_name});
    const ValueNode* src_node = instance_.FindValue(src_name);
    if (!src_node || !dst_node) return;

    std::optional<ValueNode> projected_source;
    if (input_roots_.host_inputs.count(src_name)) {
      if (auto projected_shape = StaticShape(AsTensorTypeLike(src_arg->GetType())->shape_);
          projected_shape && *projected_shape != src_node->shape) {
        projected_source = *src_node;
        projected_source->shape = std::move(*projected_shape);
      }
    }
    const auto& load_source = projected_source ? *projected_source : *src_node;

    const auto facts = nz_fact_ctx_.Facts();
    OperationNode op_node;
    op_node.op_id = op_id;
    op_node.op_name = rhs->op_->name_;
    op_node.inputs = {src_name};
    op_node.output = dst_node->name;
    op_node.invocations = InvocationCount(model_.expected_uses, loop_multiplier_);
    if (projected_source) {
      if (auto visits = orch_.projected_dispatches.find(src_name);
          visits != orch_.projected_dispatches.end()) {
        // A rank receives its layer bank. Counting each layer as potentially
        // fresh avoids crediting an unrelated layer as an L2 reread.
        const double layers = src_node->shape.size() == 4 ? static_cast<double>(src_node->shape[1]) : 1.0;
        op_node.projected_mte2_source_bytes =
            static_cast<double>(load_source.ByteSize()) * visits->second * layers;
      }
    }

    const auto tensor = AsTensorTypeLike(src_arg->GetType());
    const auto part = rhs->args_.size() >= 4 ? As<MakeTuple>(rhs->args_[3]) : nullptr;
    const auto nominal = rhs->args_.size() >= 3 ? As<MakeTuple>(rhs->args_[2]) : nullptr;
    const auto window = NzLoadWindow(tensor, part ? part : nominal);
    // Price the transferred partition consistently for ND and NZ. Preserve
    // the allocation shape on the solver value for capacity and writeback.
    std::optional<ValueNode> valid_tile;
    if (dst_node->memory_space == MemorySpace::Mat) {
      if (auto shape = MatLoadShape(tensor, nominal, part ? part : nominal);
          shape && *shape != dst_node->shape) {
        valid_tile = *dst_node;
        valid_tile->shape = std::move(*shape);
      }
    }
    if (valid_tile) op_node.mte2_partition_bytes = valid_tile->ByteSize();
    const auto& load_tile = valid_tile ? *valid_tile : *dst_node;
    for (const auto& s_lay : src_node->admissible_layouts) {
      for (const auto& d_lay : dst_node->admissible_layouts) {
        const auto addressing = model_.ResolveLoadAddressing(load_source, load_tile, s_lay, d_lay, window);
        if (!addressing) {
          continue;
        }
        if (!dst_node->dtype.IsPackedFp4() && dst_node->memory_space == MemorySpace::Vec &&
            s_lay == LayoutSpec::NZ() &&
            !IsNzCompatibleTileLoadCall(rhs, src_arg->GetType(), facts, model_)) {
          continue;
        }
        // A mutable load may redirect its native result into a different
        // backing. The addressing and price describe the native transfer.
        const auto price = model_.EstimateLoadPrice(load_source, load_tile, s_lay, addressing->nz);
        op_node.configs.push_back(OperatorConfig{op_id,
                                                 rhs->op_->name_,
                                                 {s_lay},
                                                 d_lay,
                                                 price.cycles,
                                                 "GM(" + s_lay.ShortName() + ")->" +
                                                     MemorySpaceToString(dst_node->memory_space) + " (" +
                                                     std::string(addressing->transfer) + ")"});
        op_node.configs.back().issue_cycles = price.issue_cycles;
      }
    }
    LayoutCostModel::LoadPrice declared_price;
    const auto source_layout = src_node->current_layout;
    const auto addressing =
        model_.ResolveLoadAddressing(load_source, load_tile, source_layout, dst_node->current_layout, window);
    if (addressing) {
      declared_price = model_.EstimateLoadPrice(load_source, load_tile, source_layout, addressing->nz);
    } else if (source_layout == LayoutSpec::NZ() && load_tile.memory_space == MemorySpace::Mat) {
      // The authored path still transfers the partition, even when its NZ
      // instruction count is unknown to layout extraction.
      declared_price = {load_tile.ByteSize() / model_.GmToMatCosts().nz_bytes_per_cycle};
    } else {
      declared_price = model_.EstimateLoadPrice(load_source, load_tile, source_layout, std::nullopt);
    }
    AddOperation(std::move(op_node), declared_price);
  }

  void ExtractTransposeView(const AssignStmtPtr& op, const CallPtr& rhs) {
    if (rhs->args_.empty()) return;
    auto src_arg = AsVarLike(rhs->args_[0]);
    if (!src_arg || var_to_name_.count(src_arg.get()) == 0) return;
    const std::string src_name = var_to_name_.at(src_arg.get());
    const std::string op_id = MakeOpId(op->var_->name_hint_, "tview");
    const auto* src_node = instance_.FindValue(src_name);
    if (!src_node) return;
    const auto* dst_node =
        RegisterTileVar(op->var_, op_id, {src_name}, src_node->is_strided_subview, src_node->is_vec_slice);
    if (!dst_node) return;
    RecordVecBacking(*dst_node, *src_node);
    vec_storage_inputs_[op_id].insert(0);

    OperationNode op_node;
    op_node.op_id = op_id;
    op_node.op_name = rhs->op_->name_;
    op_node.inputs = {src_name};
    op_node.output = dst_node->name;
    op_node.invocations = InvocationCount(model_.expected_uses, loop_multiplier_);
    auto has_adm = [](const ValueNode* node, const LayoutSpec& lay) {
      return std::find(node->admissible_layouts.begin(), node->admissible_layouts.end(), lay) !=
             node->admissible_layouts.end();
    };
    const std::pair<LayoutSpec, LayoutSpec> pairs[] = {
        {LayoutSpec::FractalNZ(), LayoutSpec::FractalZN()},
        {LayoutSpec::FractalZN(), LayoutSpec::FractalNZ()},
    };
    for (const auto& [s_lay, d_lay] : pairs) {
      if (has_adm(src_node, s_lay) && has_adm(dst_node, d_lay)) {
        op_node.configs.push_back(OperatorConfig{
            op_id,
            rhs->op_->name_,
            {s_lay},
            d_lay,
            0.0,
            "Zero-copy metadata view (" + s_lay.ShortName() + " -> " + d_lay.ShortName() + ")"});
      }
    }
    if (op_node.configs.empty()) {
      op_node.configs.push_back(OperatorConfig{op_id,
                                               rhs->op_->name_,
                                               {src_node->current_layout},
                                               dst_node->current_layout,
                                               0.0,
                                               "Zero-copy metadata view (" +
                                                   src_node->current_layout.ShortName() + " -> " +
                                                   dst_node->current_layout.ShortName() + ")"});
    }
    AddOperation(std::move(op_node));
  }

  VecToMatSiteDiagnostic* HandoffDiagnostic(const CallPtr& call) {
    const auto it = handoff_diagnostic_indices_.find(call.get());
    return it == handoff_diagnostic_indices_.end() ? nullptr
                                                   : &bindings_->vec_to_mat_diagnostics.at(it->second);
  }

  bool AllowsOrdinaryHandoffWithFlags(const CallPtr& call) const {
    if (!can_plan_mixed_fifo_ || !IsOp(call, "tile.move") || call->args_.size() != 1) return false;
    const auto source_var = AsVarLike(call->args_[0]);
    const auto source = As<TileType>(call->args_[0]->GetType());
    const auto target = As<TileType>(call->GetType());
    const auto& spec = backend_->RequireExtension<backend::AscendLayoutSpec>();
    if (!source || !target ||
        !backend::SupportsVecToMatEndpoint(spec, backend::VecToMatTransfer::UnsplitFifo, *source, *target))
      return false;
    const auto shape = StaticShape(source->shape_);
    const auto reads = tile_reads_.find(source_var.get());
    // This changes only the producer's pitch. Expansion constructs the
    // single unsplit pop and slot from the unchanged Mat result descriptor.
    // There can be no remaining use of the Vec SSA value on the Cube side.
    return shape && shape == StaticShape(target->shape_) &&
           shape == StaticShape(tile_view_semantics::GetEffectiveTileView(*source).valid_shape) &&
           shape == StaticShape(tile_view_semantics::GetEffectiveTileView(*target).valid_shape) &&
           reads != tile_reads_.end() && reads->second == 1;
  }

  void RecordHandoffSite(const CallPtr& call, const VarPtr& result = nullptr) {
    if (!bindings_ || !bindings_->collect_vec_to_mat_diagnostics || HandoffDiagnostic(call)) return;
    using Reason = VecToMatRejection;
    using Transfer = backend::VecToMatTransfer;
    const bool insert = IsOp(call, "tile.assemble");
    const bool push = IsOp(call, "tile.tpush_to_aic");
    const bool gather = IsOp(call, "tile.aic_gather");
    const bool move = IsOp(call, "tile.move");
    const size_t source_arg = insert ? 1 : 0;
    if ((!move && !insert && !push && !gather) || call->args_.size() <= source_arg) return;
    const auto source = As<TileType>(call->args_[source_arg]->GetType());
    const auto target = As<TileType>(insert ? call->args_.front()->GetType() : call->GetType());
    if (!source || source->GetMemorySpace() != MemorySpace::Vec ||
        (!push && (!target || (target->GetMemorySpace() != MemorySpace::Mat &&
                               target->GetMemorySpace() != MemorySpace::Left &&
                               target->GetMemorySpace() != MemorySpace::Right))))
      return;

    const bool mx_right = result && mx_right_inputs_.count(result.get());
    const auto transfer = insert   ? Transfer::AivInsert
                          : push   ? Transfer::SplitFifo
                          : gather ? Transfer::SplitGather
                                   : Transfer::UnsplitFifo;
    const auto* spec = backend_ ? backend_->GetExtension<backend::AscendLayoutSpec>() : nullptr;
    Reason reason = Reason::UntrackedOperand;
    if (!spec || (mx_right ? !spec->supports_mx_right_transpose_view
                           : !spec->vec_to_mat.Transfer(transfer).Available())) {
      reason = Reason::UnsupportedTarget;
    } else if (has_manual_flags_ && !AllowsOrdinaryHandoffWithFlags(call)) {
      reason = Reason::ManualFlags;
    } else if (has_explicit_pipe_or_split_ && move) {
      reason = Reason::ExplicitPipeOrSplit;
    } else if (pending_pipeline_lowering_ || (insert && !can_plan_aiv_insert_) ||
               (move && !mx_right && !can_plan_mixed_fifo_) || (gather && !can_plan_split_gather_)) {
      reason = Reason::OutsideSupportedRegion;
    } else if (!mx_right && !backend::NativeVecToMatPanelColumns(source->dtype_)) {
      reason = Reason::UnsupportedPayloadOrLayout;
    } else if (mx_right) {
      reason = Reason::MissingPrivateChain;
    }
    const auto ordinal = bindings_->vec_to_mat_diagnostics.size();
    const auto key =
        tile_prefix_ + "handoff_" + std::to_string(ordinal) + (result ? "_" + result->name_hint_ : "");
    handoff_diagnostic_indices_.emplace(call.get(), ordinal);
    bindings_->vec_to_mat_diagnostics.push_back({key, {}, call->op_->name_, reason, {}, mx_right});
  }

  void SetHandoffReason(const CallPtr& call, VecToMatRejection reason) {
    if (auto* diag = HandoffDiagnostic(call)) diag->reason = reason;
  }

  void BindHandoffOperation(const CallPtr& call, const std::string& operation) {
    if (auto* diag = HandoffDiagnostic(call)) diag->operation = operation;
  }

  struct VecToMatHandoffSpec {
    CallPtr call;
    size_t source_slot = 0;
    VarPtr source_var;
    std::string value_name;
    const ValueNode* output = nullptr;
    MakeTuplePtr offsets = nullptr;
    TileTypePtr joined_slot = nullptr;
  };

  void SetHandoffInput(OperatorConfig& config, size_t slot, const detail::InputUse& use,
                       const ProducerImplementation* writer, const NzRegisterProducerPlan* plan) const {
    detail::InputUseSetter(config).Set(slot, use);
    config.vec_to_mat_source = slot;
    if (!writer) return;

    const auto& pitch = writer->output_layout;
    const bool padded = pitch == LayoutSpec::FractalNZRowPlusOne();
    INTERNAL_CHECK(padded || pitch == LayoutSpec::FractalNZ())
        << "Unsupported physical Vec-to-Mat producer layout";
    INTERNAL_CHECK(plan && writer->output_type && EffectiveTileLayout(writer->output_type) == pitch)
        << "Vec-to-Mat producer implementation and output type disagree";
    config.direct_nz_write = padded ? NzWritePitch::RowPlusOne : NzWritePitch::Plain;
    if (padded) {
      const auto allocation = register_allocation_positions_.find(plan->allocation.get());
      INTERNAL_CHECK(allocation != register_allocation_positions_.end() &&
                     allocation->second <= vec_position_ + 1)
          << "Padded Vec-to-Mat producer has no valid allocation event";
      config.register_padding_begin = allocation->second;
    }
    config.ValidateVecToMatHandoff();
  }

  bool BuildVecToMatConfigs(OperationNode& op, const VecToMatHandoffSpec& handoff,
                            const ProducerCapabilities* cap,
                            const backend::VecToMatBoundary* boundary = nullptr,
                            backend::VecToMatHandoff incumbent = backend::VecToMatHandoff::Unsupported) {
    INTERNAL_CHECK(handoff.joined_slot || boundary);
    auto& value = instance_.values.at(handoff.value_name);
    const bool split = handoff.joined_slot != nullptr;
    const auto& output = *handoff.output;
    const bool same_domain = !split && vec_definition_domains_.at(value.name) == vec_execution_domain_;
    const auto source = As<TileType>(handoff.source_var->GetType());
    const bool partial_window =
        boundary && handoff.offsets && !has_explicit_pipe_or_split_ && same_domain &&
        vec_fifo_source_facts_.HasStableInitializedInsertSource(handoff.call) &&
        boundary->CanRepackPartialWindow(*source, *insert_facts_) &&
        (!pending_pipeline_lowering_ ||
         IsConstValue(tile_view_semantics::GetEffectiveTileView(*source).valid_shape[0], value.shape[0]));
    if (!split && cap && cap->requires_whole_tile_read_coverage &&
        ((!handoff.offsets && value.shape != output.shape) ||
         tile_reads_.at(handoff.source_var.get()) != std::max(size_t{1}, cap->plan->shared_readers) ||
         !same_domain || (cap->plan->shared_readers && pending_pipeline_lowering_) ||
         !register_allocation_positions_.count(cap->plan->allocation.get()))) {
      cap = nullptr;
    }
    SetHandoffReason(handoff.call, VecToMatRejection::PitchRejected);
    if (!cap) {
      if (auto* diag = HandoffDiagnostic(handoff.call)) {
        const auto reason =
            has_manual_flags_ ? VecToMatRejection::ManualFlags : VecToMatRejection::NoProducerImplementation;
        diag->route_rejections.emplace("register-nz", reason);
        diag->route_rejections.emplace("register-row-plus-one", reason);
      }
    }
    const bool native_writer = cap && cap->HasModeledProducer(value);
    if (native_writer) value.shared_vec_to_mat_readers = cap->plan->shared_readers;
    // A coupled writer or prepacked tile fixes the physical source. An
    // ordinary flat input can first transpose a column-major Vec load.
    const auto& current = value.current_layout;
    const auto producer_constraint = cap || current.IsVecToMatNz() ? std::optional{current} : std::nullopt;
    const bool coupled_writer = cap && !native_writer;
    const bool can_share =
        same_domain && !coupled_writer && !value.has_mutable_vec_backing && !value.has_mutated_vec_validity;
    if (split) value.has_dense_vec_span = true;  // Discovery proved a full, contiguous lane.
    const auto transfer_cycles = detail::EstimateVecToMatTransfer(model_, value, output, split).TotalCycles();
    const auto* plan = cap ? cap->plan.get() : nullptr;
    std::vector<LayoutSpec> inputs;
    inputs.reserve(op.inputs.size());
    for (const auto& name : op.inputs) inputs.push_back(instance_.values.at(name).current_layout);
    const auto emit = [&](const detail::InputUse& use, const ProducerImplementation* writer = nullptr) {
      OperatorConfig config{op.op_id, op.op_name, inputs, output.current_layout, transfer_cycles, {}};
      SetHandoffInput(config, handoff.source_slot, use, writer, plan);
      const auto physical = config.PhysicalHandoffLayout();
      config.notes = (writer ? "Vec-to-Mat direct register producer " : "Vec-to-Mat ") + physical.ShortName();
      if (coupled_writer) {
        const auto& written = config.direct_nz_write ? physical : current;
        config.op_cost_cycles += EstimateOutlinedVecToMatStores(model_, *plan, value, written);
      }
      op.configs.push_back(std::move(config));
    };

    const auto protocol =
        IsOp(handoff.call, "tile.assemble") ? VecToMatProtocol::AivInsert : VecToMatProtocol::MixedFifo;
    const auto* force = policy_.forced_vec_to_mat && policy_.forced_vec_to_mat->protocol == protocol
                            ? &*policy_.forced_vec_to_mat
                            : nullptr;
    const auto allows_existing_writer = [&](const LayoutSpec& pitch) {
      return !force || (!force->register_producer && force->source == pitch);
    };
    const auto accepts_nz = [&](const TileType& tile) {
      if (split) {
        const auto transfer = IsOp(handoff.call, "tile.aic_gather") ? backend::VecToMatTransfer::SplitGather
                                                                    : backend::VecToMatTransfer::SplitFifo;
        return backend::AcceptsSplitFifoSource(backend_->RequireExtension<backend::AscendLayoutSpec>(),
                                               transfer, tile, *handoff.joined_slot);
      }
      return boundary->Classify(tile) == backend::VecToMatHandoff::DirectNZ;
    };
    if (split) {
      if (current.IsVecToMatNz() && accepts_nz(*source) && allows_existing_writer(current))
        emit({current, producer_constraint, std::nullopt});
    } else if (allows_existing_writer(current) &&
               boundary->CanTransferWithoutRepack(incumbent,
                                                  vec_fifo_source_facts_.HasFullDenseSource(handoff.call))) {
      emit({current, producer_constraint, std::nullopt});
    }

    const auto source_view = tile_view_semantics::GetEffectiveTileView(*source);
    // A short one-panel ND insert is legal even when its rows cannot form
    // an NZ panel. Check the full physical shape before constructing either pitch.
    const auto source_shape = StaticShape(source->shape_);
    const bool can_repack_nz =
        current == LayoutSpec::RowMajorFlat() && source_shape && source_shape->size() == 2 &&
        IsNzCompatibleShape(*source_shape, source->dtype_) && !value.is_strided_subview &&
        !value.is_vec_slice && (!source_view.start_offset || IsConstValue(source_view.start_offset, 0)) &&
        (source_view.stride.empty() || detail::HasCanonicalRowStride(source_view, value)) &&
        (partial_window ||
         tile_view_semantics::ShapeExprListsEquivalent(source_view.valid_shape, source->shape_));
    if (can_repack_nz) {
      for (const auto& pitch : {LayoutSpec::FractalNZ(), LayoutSpec::FractalNZRowPlusOne()}) {
        if (partial_window && pitch.compact != CompactMode::null) continue;
        auto view = source_view;
        view.stride.clear();
        view.blayout = pitch.blayout;
        view.slayout = pitch.slayout;
        view.compact = pitch.compact;
        const TileType packed(source->shape_, source->dtype_, std::nullopt, view, MemorySpace::Vec);
        if (!accepts_nz(packed)) continue;
        value.vec_to_mat_repack_pitches.Add(pitch.compact);
        if (!allows_existing_writer(pitch) || !model_.GetVecConversionStorage(value, current, pitch))
          continue;
        if (can_share && model_.SupportsVecTileConversion(value, current, pitch))
          emit({pitch, current, std::nullopt});
        emit({current, producer_constraint, pitch});
      }
    } else if (auto* diag = HandoffDiagnostic(handoff.call)) {
      diag->route_rejections.emplace("plain", VecToMatRejection::UnprovedSource);
      diag->route_rejections.emplace("row-plus-one", VecToMatRejection::UnprovedSource);
    }
    if (cap && (!force || force->register_producer)) {
      for (const auto& impl : cap->implementations) {
        if (force && force->source != impl.output_layout) continue;
        if (!accepts_nz(*impl.output_type)) continue;
        // Native direct demand remains flat until the complete reader group is finalized.
        const auto required = native_writer ? std::optional{impl.output_layout} : producer_constraint;
        emit({current, required, std::nullopt}, &impl);
      }
    }
    if (cap && bindings_ && !op.configs.empty())
      bindings_->nz_register_producers.emplace(op.op_id, cap->plan);
    if (native_writer && !op.configs.empty()) {
      value.has_native_fifo_writer = true;
      state_.native_fifo_writers.push_back({op.op_id, cap->plan});
    }
    if (force) {
      CHECK_SPAN(!op.configs.empty(), handoff.call->span_)
          << (split ? "Requested split FIFO producer layout is unavailable"
              : force->register_producer
                  ? "Forced direct NZ register producer is unavailable for this insertion"
                  : "Forced Vec-to-Mat layout is unavailable for this insertion geometry");
    }
    if (!op.configs.empty()) BindHandoffOperation(handoff.call, op.op_id);
    return !op.configs.empty();
  }

  bool AddVecToMatConfigs(OperationNode& op, const CallPtr& call, size_t source_slot,
                          const VarPtr& source_var, const ValueNode& output,
                          const MakeTuplePtr& offsets = nullptr) {
    if (offsets ? !can_plan_aiv_insert_ : !can_plan_mixed_fifo_) return false;
    if (has_manual_flags_ && !AllowsOrdinaryHandoffWithFlags(call)) return false;
    const auto source = As<TileType>(source_var->GetType());
    const auto destination = As<TileType>(call->GetType());
    const auto* spec = backend_->GetExtension<backend::AscendLayoutSpec>();
    const auto boundary = backend::ResolveVecToMatBoundary(*spec, source, destination, offsets);
    if (!boundary) {
      // A failed ordinary boundary lookup cannot explain why the MX Right
      // transpose view was rejected. Keep the diagnostic from its matcher.
      if (auto* diag = HandoffDiagnostic(call); diag && !diag->mx_right) {
        diag->reason = VecToMatRejection::UnsupportedPayloadOrLayout;
      }
      return false;
    }
    auto& value = instance_.values.at(op.inputs[source_slot]);
    const auto source_view = tile_view_semantics::GetEffectiveTileView(*source);
    const auto cap = register_producers_ ? register_producers_->CapabilitiesFor(call) : std::nullopt;
    const bool canonical_stride = detail::HasCanonicalRowStride(source_view, value);
    const auto existing = boundary->Classify(*source);
    const auto incumbent =
        value.is_strided_subview || value.is_vec_slice ? backend::VecToMatHandoff::Unsupported : existing;
    // Keep explicitly dense row strides out of generic Vec conversions while
    // permitting the same handoff span as implicit row strides.
    if (((canonical_stride || source_view.stride.empty()) && source_view.pad == PadValue::null) || cap ||
        (!offsets && (packed_fifo_repack_sources_.Contains(source_var) ||
                      vec_fifo_source_facts_.HasFullDenseSource(call)))) {
      value.has_full_fifo_repack_span = true;
    }
    VecToMatHandoffSpec handoff{call, source_slot, source_var, op.inputs[source_slot], &output, offsets};
    return BuildVecToMatConfigs(op, handoff, cap ? &*cap : nullptr, &*boundary, incumbent);
  }

  // Preserve the physical FIFO protocol. The consumer can use the transpose
  // bit of its existing operand load only if every reader accepts a ZN view.
  struct MatFifoReaders {
    size_t producer;
    std::vector<size_t> operands;
  };

  void FinalizeMatFifoViews() {
    const auto dn = LayoutSpec::ColMajorFlat();
    const auto zn = LayoutSpec::FractalZN();
    for (const auto& [var, fifo] : mat_fifo_readers_) {
      if (fifo.operands.empty() || fifo.operands.size() != tile_reads_.at(var)) continue;
      auto& op = instance_.operations[fifo.producer];
      const auto& input = instance_.values.at(op.inputs.front());
      const auto& mat = instance_.values.at(op.output);
      if (!input.has_dense_vec_span || input.has_mutable_vec_backing || input.has_mutated_vec_validity ||
          input.has_native_fifo_writer || input.shape != mat.shape || input.shape.size() != 2 ||
          input.current_layout != LayoutSpec::RowMajorFlat() ||
          std::find(input.admissible_layouts.begin(), input.admissible_layouts.end(), dn) ==
              input.admissible_layouts.end()) {
        continue;
      }
      auto physical = input;
      std::swap(physical.shape[0], physical.shape[1]);
      if (!IsNzCompatibleShape(physical.shape, physical.dtype)) continue;
      const auto transfer = detail::EstimateVecToMatTransfer(model_, input, mat, false).TotalCycles();
      const auto before = op.configs.size();
      for (const auto& pitch : {LayoutSpec::FractalNZ(), LayoutSpec::FractalNZRowPlusOne()}) {
        // The original FIFO boundary proved payload and pitch support.
        const auto storage = model_.GetVecConversionStorage(physical, LayoutSpec::RowMajorFlat(), pitch);
        if (!storage) continue;
        OperatorConfig cfg{op.op_id,
                           op.op_name,
                           {dn},
                           zn,
                           transfer + model_.EstimateVecToMatPackCost(physical, pitch),
                           "Vec-to-Mat transpose view " + pitch.ShortName()};
        cfg.vec_to_mat_source = 0;
        cfg.required_source_input = 0;
        cfg.mat_view_pack = pitch;
        cfg.private_vec_bytes = storage->destination_bytes + storage->scratch_bytes;
        cfg.ValidateVecToMatHandoff();
        op.configs.push_back(std::move(cfg));
      }
      if (op.configs.size() == before) continue;
      for (size_t index : fifo.operands) {
        auto& load = instance_.operations[index];
        const auto& dst = instance_.values.at(load.output);
        load.configs.push_back({load.op_id,
                                load.op_name,
                                {zn},
                                dst.current_layout,
                                model_.EstimateMoveCost(mat, dst, zn, dst.current_layout),
                                "MTE1 from ZN Mat view"});
      }
    }
  }

  void ExtractMove(const AssignStmtPtr& op, const CallPtr& rhs) {
    if (rhs->args_.empty()) return;
    auto src_arg = AsVarLike(rhs->args_[0]);
    if (!src_arg || var_to_name_.count(src_arg.get()) == 0) return;
    const std::string src_name = var_to_name_.at(src_arg.get());
    const std::string op_id = MakeOpId(op->var_->name_hint_, "move");
    BindHandoffOperation(rhs, op_id);
    const ValueNode* dst_node = RegisterTileVar(op->var_, op_id, {src_name});
    const ValueNode* src_node = instance_.FindValue(src_name);
    if (!src_node || !dst_node) return;
    OperationNode op_node;
    op_node.op_id = op_id;
    op_node.op_name = rhs->op_->name_;
    op_node.inputs = {src_name};
    op_node.output = dst_node->name;
    op_node.invocations = InvocationCount(model_.expected_uses, loop_multiplier_);
    const bool ordinary_move = IsOp(rhs, "tile.move") && rhs->kwargs_.size() == 1 && rhs->attrs_.empty() &&
                               !GetDeclaredAlloc(op->var_->GetType()) && dst_node->has_dense_matrix_span;
    if (IsOp(rhs, "tile.move") && AddVecToMatConfigs(op_node, rhs, 0, src_arg, *dst_node)) {
      if (ordinary_move && !policy_.forced_vec_to_mat && !has_manual_flags_ && !has_explicit_pipe_or_split_ &&
          !pending_pipeline_lowering_ && dst_node->memory_space == MemorySpace::Mat &&
          dst_node->current_layout == LayoutSpec::FractalNZ() &&
          IsNzCompatibleShape(dst_node->shape, dst_node->dtype)) {
        mat_fifo_readers_.emplace(op->var_.get(), MatFifoReaders{instance_.operations.size(), {}});
      }
      AddOperation(std::move(op_node));
      return;
    }
    if (IsOp(rhs, "tile.move") && src_node->memory_space == MemorySpace::Acc &&
        dst_node->memory_space == MemorySpace::Vec) {
      const auto& input = src_node->current_layout;
      const auto c0 = TryC0Elements(dst_node->dtype);
      // NZ2DN writes with a physical row pitch aligned to a 32-byte block.
      // A Vec transpose may still be available even when direct DN is not.
      const bool dn =
          c0 && dst_node->shape.size() == 2 && dst_node->shape[0] > 0 && dst_node->shape[0] % *c0 == 0;
      for (const auto& output : dst_node->admissible_layouts) {
        if (output != dst_node->current_layout &&
            (op->var_.get() != configurable_c2v_ ||
             !(output == LayoutSpec::FractalNZ() || (dn && output == LayoutSpec::ColMajorFlat())))) {
          continue;
        }
        const double cycles = model_.EstimateMoveCost(*src_node, *dst_node, input, output);
        op_node.configs.push_back(OperatorConfig{
            op_id, op_node.op_name, {input}, output, cycles, "Acc->Vec " + output.ShortName()});
      }
      AddOperation(std::move(op_node));
      return;
    }
    if (ordinary_move && src_node->memory_space == MemorySpace::Mat && src_node->dtype == dst_node->dtype &&
        src_node->shape == dst_node->shape &&
        ((dst_node->memory_space == MemorySpace::Left &&
          dst_node->current_layout == LayoutSpec::FractalNZ()) ||
         (dst_node->memory_space == MemorySpace::Right &&
          dst_node->current_layout == LayoutSpec::FractalZN()))) {
      if (auto it = mat_fifo_readers_.find(src_arg.get()); it != mat_fifo_readers_.end()) {
        it->second.operands.push_back(instance_.operations.size());
      }
    }
    // Other cross-space moves and extracts do not lower private Vec operands.
    if (dst_node->memory_space != MemorySpace::Vec) vec_storage_inputs_[op_id].insert(0);
    const bool packed = src_node->dtype.IsPackedFp4() || dst_node->dtype.IsPackedFp4();
    for (const auto& s_lay : src_node->admissible_layouts) {
      if ((s_lay == LayoutSpec::RowBcastFlat() || (!packed && s_lay == LayoutSpec::FractalNZ())) &&
          dst_node->memory_space == MemorySpace::Vec) {
        continue;
      }
      for (const auto& d_lay : dst_node->admissible_layouts) {
        if ((d_lay == LayoutSpec::RowBcastFlat() || (!packed && d_lay == LayoutSpec::FractalNZ())) &&
            dst_node->memory_space == MemorySpace::Vec) {
          continue;
        }
        if (!model_.IsValidMoveConfig(*src_node, *dst_node, s_lay, d_lay)) {
          continue;
        }
        // Private input adapters may change the backing demand while
        // preserving the layout on which the move executes.
        const double cycles = model_.EstimateMoveCost(*src_node, *dst_node, s_lay, d_lay);
        op_node.configs.push_back(OperatorConfig{op_id,
                                                 rhs->op_->name_,
                                                 {s_lay},
                                                 d_lay,
                                                 cycles,
                                                 "MTE1 " + MemorySpaceToString(src_node->memory_space) +
                                                     "->" + MemorySpaceToString(dst_node->memory_space)});
      }
    }
    const auto declared_cost =
        model_.EstimateMoveCost(*src_node, *dst_node, src_node->current_layout, dst_node->current_layout);
    AddOperation(std::move(op_node), {declared_cost});
  }

  void ExtractMatmul(const AssignStmtPtr& op, const CallPtr& rhs) {
    if (rhs->args_.size() < 2) return;
    const size_t lhs_idx = IsOp(rhs, "tile.matmul_acc") ? 1 : 0;
    const size_t rhs_idx = lhs_idx + 1;
    if (rhs->args_.size() <= rhs_idx) return;
    auto lhs_arg = AsVarLike(rhs->args_[lhs_idx]);
    auto rhs_arg = AsVarLike(rhs->args_[rhs_idx]);
    if (!lhs_arg || !rhs_arg || var_to_name_.count(lhs_arg.get()) == 0 ||
        var_to_name_.count(rhs_arg.get()) == 0) {
      return;
    }
    const std::string lhs_name = var_to_name_.at(lhs_arg.get());
    const std::string rhs_name = var_to_name_.at(rhs_arg.get());
    const std::string op_id = MakeOpId(op->var_->name_hint_, "matmul");
    const ValueNode* dst_node = RegisterTileVar(op->var_, op_id, {lhs_name, rhs_name});
    const ValueNode* lhs_node = instance_.FindValue(lhs_name);
    const ValueNode* rhs_node = instance_.FindValue(rhs_name);
    if (!lhs_node || !rhs_node || !dst_node) return;

    const bool lhs_is_fractal = lhs_node->current_layout == LayoutSpec::FractalNZ() ||
                                lhs_node->current_layout == LayoutSpec::FractalZN();
    const bool rhs_is_fractal = rhs_node->current_layout == LayoutSpec::FractalNZ() ||
                                rhs_node->current_layout == LayoutSpec::FractalZN();
    const LayoutSpec req_lhs = lhs_is_fractal ? LayoutSpec::FractalNZ() : lhs_node->current_layout;
    const LayoutSpec req_rhs = rhs_is_fractal ? LayoutSpec::FractalZN() : rhs_node->current_layout;
    const LayoutSpec req_dst = dst_node->current_layout;
    OperationNode op_node;
    op_node.op_id = op_id;
    op_node.op_name = rhs->op_->name_;
    op_node.inputs = {lhs_name, rhs_name};
    op_node.output = dst_node->name;
    op_node.invocations = InvocationCount(model_.expected_uses, loop_multiplier_);
    const auto core = model_.EstimateMatmulCost(*lhs_node, *rhs_node, *dst_node);
    op_node.configs = {OperatorConfig{op_id,
                                      rhs->op_->name_,
                                      {req_lhs, req_rhs},
                                      req_dst,
                                      core,
                                      "L0 Cube MAD (Left[" + req_lhs.ShortName() + "] x Right[" +
                                          req_rhs.ShortName() + "] -> Acc[" + req_dst.ShortName() + "])"}};
    AddOperation(std::move(op_node), {core});
  }

  bool ExtractMxMatmul(const AssignStmtPtr& op, const CallPtr& call) {
    std::vector<std::string> inputs;
    std::vector<LayoutSpec> layouts;
    const ValueNode* lhs = nullptr;
    const ValueNode* rhs = nullptr;
    for (const auto& [_, arg] : TileOperands(call)) {
      const auto* tile = LookupTileValue(arg.get());
      if (!tile) tile = RegisterTileVar(arg, std::nullopt);
      if (!tile) return false;
      inputs.push_back(tile->name);
      layouts.push_back(tile->current_layout);
      if (tile->memory_space == MemorySpace::Left) lhs = tile;
      if (tile->memory_space == MemorySpace::Right) rhs = tile;
    }
    if (!lhs || !rhs || inputs.size() != call->args_.size()) return false;

    const auto id = MakeOpId(op->var_->name_hint_, "matmul_mx");
    const auto* output = RegisterTileVar(op->var_, id, inputs);
    if (!output) return false;
    // The MX instruction reads the inferred FP8 Left descriptor. Mixed
    // lowering stages this operand through Mat and has no ZN-to-NZ copy in Left.
    if (lhs->dtype == DataType::FP8E4M3FN && lhs->current_layout == LayoutSpec::FractalNZ()) {
      instance_.values.at(lhs->name).admissible_layouts = {lhs->current_layout};
    }
    // All roles, including the two scale operands, are part of the Cube
    // consumer. Their boxing and the quantizer are fixed by authored IR.
    const auto core = model_.EstimateMatmulCost(*lhs, *rhs, *output);
    auto cfg = OperatorConfig{id,
                              call->op_->name_,
                              std::move(layouts),
                              output->current_layout,
                              core,
                              "L0 Cube MX MAD with left and right block scales"};
    AddOperation(OperationNode{id,
                               call->op_->name_,
                               std::move(inputs),
                               output->name,
                               InvocationCount(model_.expected_uses, loop_multiplier_),
                               {std::move(cfg)}},
                 {core});
    return true;
  }

  void ExtractStore(const CallPtr& rhs) {
    if (rhs->args_.size() < 3) return;
    auto tile_arg = AsVarLike(rhs->args_[0]);
    auto dst_arg = AsVarLike(rhs->args_[2]);
    if (!tile_arg || !dst_arg || var_to_name_.count(tile_arg.get()) == 0 ||
        var_to_name_.count(dst_arg.get()) == 0) {
      return;
    }
    const std::string tile_name = var_to_name_.at(tile_arg.get());
    const std::string dst_name = var_to_name_.at(dst_arg.get());
    const ValueNode* src_node_ptr = instance_.FindValue(tile_name);
    const ValueNode* dst_node_ptr = instance_.FindValue(dst_name);
    if (!src_node_ptr || !dst_node_ptr) return;
    const ValueNode src_node = *src_node_ptr;
    const ValueNode dst_node = *dst_node_ptr;

    state_.consumed_values.insert(tile_name);
    const std::string op_id = MakeOpId(dst_name, "store");
    const bool is_additional_store =
        dst_node.producer_op_id.has_value() || state_.consumed_values.count(dst_name) != 0;
    const bool is_vec = src_node.memory_space == MemorySpace::Vec;
    const auto facts = nz_fact_ctx_.Facts();
    const auto declared_cost =
        model_.EstimateStoreCost(src_node, dst_node, dst_node.current_layout, src_node.current_layout);

    std::vector<OperatorConfig> configs;
    for (const auto& s_lay : src_node.admissible_layouts) {
      for (const auto& d_lay : dst_node.admissible_layouts) {
        if (is_vec) {
          if (!model_.IsValidVecStoreConfig(src_node, dst_node, s_lay, d_lay)) {
            continue;
          }
          if (!src_node.dtype.IsPackedFp4() && d_lay == LayoutSpec::NZ() &&
              !IsNzCompatibleVecTileStoreCall(rhs, dst_arg->GetType(), facts)) {
            continue;
          }
        } else {
          if (d_lay == LayoutSpec::NZ() &&
              (!model_.SupportsAccNzStore(src_node, dst_node) ||
               (dst_node.current_layout != LayoutSpec::NZ() &&
                !IsNzCompatibleTileStoreCall(rhs, dst_arg->GetType(), facts, model_)))) {
            continue;
          }
          if (d_lay == LayoutSpec::DN()) {
            continue;
          }
        }
        const std::string pipe = is_vec ? "MTE3" : "FIXPIPE";
        configs.push_back(OperatorConfig{
            op_id, rhs->op_->name_,
            is_additional_store ? std::vector<LayoutSpec>{s_lay, d_lay} : std::vector<LayoutSpec>{s_lay},
            is_additional_store ? s_lay : d_lay, model_.EstimateStoreCost(src_node, dst_node, d_lay, s_lay),
            pipe + " " + MemorySpaceToString(src_node.memory_space) + "->GM(" + d_lay.ShortName() + ")"});
      }
    }

    std::vector<LayoutSpec> supported_out_layouts;
    for (const auto& d_lay : dst_node.admissible_layouts) {
      const bool supported = std::any_of(configs.begin(), configs.end(), [&](const OperatorConfig& c) {
        return (is_additional_store ? c.input_layouts[1] : c.output_layout) == d_lay;
      });
      if (supported) {
        supported_out_layouts.push_back(d_lay);
      }
    }

    if (is_additional_store) {
      state_.consumed_values.insert(dst_name);
      const std::string sink_name =
          FreshValueName(tile_name + "_stored_" + std::to_string(state_.op_counter));
      ValueNode sink;
      sink.name = sink_name;
      sink.shape = src_node.shape;
      sink.dtype = src_node.dtype;
      sink.memory_space = src_node.memory_space;
      sink.current_layout = src_node.current_layout;
      sink.admissible_layouts = src_node.admissible_layouts;
      sink.producer_op_id = op_id;
      instance_.AddValue(std::move(sink));
      if (!supported_out_layouts.empty() && !model_.allow_external_output_relayout) {
        ValueNode updated_dst = dst_node;
        updated_dst.admissible_layouts = supported_out_layouts;
        instance_.AddValue(std::move(updated_dst));
      }
      AddOperation(OperationNode{op_id,
                                 rhs->op_->name_,
                                 {tile_name, dst_name},
                                 sink_name,
                                 InvocationCount(model_.expected_uses, loop_multiplier_),
                                 std::move(configs)},
                   {declared_cost});
      return;
    }

    ValueNode updated_dst = dst_node;
    if (!supported_out_layouts.empty() && !model_.allow_external_output_relayout) {
      updated_dst.admissible_layouts = std::move(supported_out_layouts);
    }
    updated_dst.producer_op_id = op_id;
    instance_.AddValue(std::move(updated_dst));
    AddOperation(OperationNode{op_id,
                               rhs->op_->name_,
                               {tile_name},
                               dst_name,
                               InvocationCount(model_.expected_uses, loop_multiplier_),
                               std::move(configs)},
                 {declared_cost});
  }

  void ExtractGmMxScaleView(const AssignStmtPtr& assign, const CallPtr& call) {
    const auto source = AsVarLike(call->args_.front());
    const auto& target = assign->var_;
    const auto from = source ? var_to_name_.find(source.get()) : var_to_name_.end();
    const auto to = var_to_name_.find(target.get());
    if (from == var_to_name_.end() || to == var_to_name_.end() || from->second == to->second) return;
    auto& output = instance_.values.at(to->second);
    if (!IsMxTensorLayout(output.current_layout.tensor_layout)) return;
    auto& input = instance_.values.at(from->second);
    // The flat transport and MX coordinates describe one GM allocation, but
    // the two descriptors have distinct shapes and must keep their own layouts.
    // Keep the alias in the graph so stores and all readers retain the same root.
    input.admissible_layouts = {input.current_layout};
    output.admissible_layouts = {output.current_layout};
    state_.consumed_values.insert(input.name);
    const auto id = MakeOpId(target->name_hint_, "mx_scale_view");
    output.producer_op_id = id;
    AddOperation(OperationNode{id,
                               call->op_->name_,
                               {input.name},
                               output.name,
                               InvocationCount(model_.expected_uses, loop_multiplier_),
                               {OperatorConfig{id,
                                               call->op_->name_,
                                               {input.current_layout},
                                               output.current_layout,
                                               0.0,
                                               "Zero-copy GM MX scale view"}}});
  }

  void ExtractMxQuantizer(const AssignStmtPtr& assign, const CallPtr& call) {
    std::vector<std::string> inputs;
    std::vector<LayoutSpec> layouts;
    for (const auto& [_, arg] : TileOperands(call)) {
      const auto* tile = LookupTileValue(arg.get());
      if (!tile) tile = RegisterTileVar(arg, std::nullopt);
      if (!tile) return;
      state_.consumed_values.insert(tile->name);
      inputs.push_back(tile->name);
      layouts.push_back(tile->current_layout);
    }
    const auto id = MakeOpId(assign->var_->name_hint_, "mx_quantize");
    const auto result = FreshValueName(tile_prefix_ + assign->var_->name_hint_);
    // A tuple event has no allocation. Each projection below binds one
    // actual UB result to this single execution of the authored quantizer.
    ValueNode event;
    event.name = result;
    event.admissible_layouts = {event.current_layout};
    event.producer_op_id = id;
    instance_.AddValue(std::move(event));
    var_to_name_[assign->var_.get()] = result;
    mx_quantizer_results_.emplace(assign->var_.get(), vec_position_ + 1);
    AddOperation(OperationNode{id,
                               call->op_->name_,
                               std::move(inputs),
                               result,
                               InvocationCount(model_.expected_uses, loop_multiplier_),
                               {OperatorConfig{id, call->op_->name_, std::move(layouts), LayoutSpec::ND(),
                                               0.0, "Authored MX quantization (unpriced)"}}});
  }

  bool ExtractMxQuantizerResult(const AssignStmtPtr& assign, const TupleGetItemExprPtr& item) {
    const auto source = AsVarLike(item->tuple_);
    const auto quantizer = mx_quantizer_results_.find(source.get());
    if (quantizer == mx_quantizer_results_.end()) return false;
    const auto& event = var_to_name_.at(source.get());
    const auto id = MakeOpId(assign->var_->name_hint_, "mx_quantize_result");
    const auto* output = RegisterTileVar(assign->var_, id, {event});
    if (!output) return false;
    instance_.values.at(output->name).admissible_layouts = {output->current_layout};
    vec_definitions_.emplace(output->name, quantizer->second);
    AddOperation(OperationNode{id,
                               "tuple.get_item",
                               {event},
                               output->name,
                               InvocationCount(model_.expected_uses, loop_multiplier_),
                               {OperatorConfig{id,
                                               "tuple.get_item",
                                               {LayoutSpec::ND()},
                                               output->current_layout,
                                               0.0,
                                               item->index_ == 0 ? "MX payload" : "MX block scales"}}});
    return true;
  }

  std::vector<OperatorConfig> BuildPointwiseVecConfigs(
      const std::string& op_id, const std::string& op_name, const CallPtr& rhs,
      const std::vector<std::tuple<size_t, std::string, const ValueNode*>>& tile_inputs,
      const ValueNode& dst_node) {
    const bool nz_pointwise_ok = backend::CanFlattenVecNzPointwise(rhs);

    std::vector<std::vector<LayoutSpec>> allowed_per_input;
    allowed_per_input.reserve(tile_inputs.size());
    bool any_row_major_req = false;
    for (const auto& [idx, _, in_node] : tile_inputs) {
      if (IsTileWorkspace(rhs, idx)) {
        allowed_per_input.push_back({in_node->current_layout});
        continue;
      }
      auto req = RequiredInputTileLayout(backend_, op_name, idx);
      std::vector<LayoutSpec> base_adm;
      for (const auto& lay : in_node->admissible_layouts) {
        if (lay != LayoutSpec::RowBcastFlat() && (lay != LayoutSpec::FractalNZ() || nz_pointwise_ok)) {
          base_adm.push_back(lay);
        }
      }
      if (req.has_value()) {
        if (*req == TileLayout::row_major) {
          any_row_major_req = true;
        }
        std::vector<LayoutSpec> filtered;
        for (const auto& lay : base_adm) {
          if (lay.IsTile() && (lay.blayout == *req || (nz_pointwise_ok && lay == LayoutSpec::FractalNZ()))) {
            filtered.push_back(lay);
          }
        }
        if (filtered.empty()) filtered.push_back(in_node->current_layout);
        allowed_per_input.push_back(std::move(filtered));
      } else if (nz_pointwise_ok &&
                 std::find(base_adm.begin(), base_adm.end(), LayoutSpec::FractalNZ()) != base_adm.end()) {
        allowed_per_input.push_back({in_node->current_layout, LayoutSpec::FractalNZ()});
      } else {
        allowed_per_input.push_back({in_node->current_layout});
      }
    }

    std::vector<LayoutSpec> dst_base_adm;
    for (const auto& lay : dst_node.admissible_layouts) {
      if (lay != LayoutSpec::RowBcastFlat() && (lay != LayoutSpec::FractalNZ() || nz_pointwise_ok)) {
        dst_base_adm.push_back(lay);
      }
    }
    std::vector<LayoutSpec> allowed_outputs;
    if (any_row_major_req) {
      for (const auto& lay : dst_base_adm) {
        if (lay.IsTile() &&
            (lay.blayout == TileLayout::row_major || (nz_pointwise_ok && lay == LayoutSpec::FractalNZ()))) {
          allowed_outputs.push_back(lay);
        }
      }
      if (allowed_outputs.empty()) allowed_outputs.push_back(dst_node.current_layout);
    } else if (nz_pointwise_ok && std::find(dst_base_adm.begin(), dst_base_adm.end(),
                                            LayoutSpec::FractalNZ()) != dst_base_adm.end()) {
      allowed_outputs = {dst_node.current_layout, LayoutSpec::FractalNZ()};
    } else {
      allowed_outputs = {dst_node.current_layout};
    }

    std::vector<OperatorConfig> configs;
    if (tile_inputs.empty()) {
      for (const auto& out_lay : allowed_outputs) {
        configs.push_back(OperatorConfig{op_id, op_name, {}, out_lay, 0.0, "Backend-validated " + op_name});
      }
    } else {
      // Uniform layout configurations across inputs and output.
      for (const auto& out_lay : allowed_outputs) {
        std::vector<LayoutSpec> inputs;
        for (size_t i = 0; i < tile_inputs.size(); ++i) {
          const auto& [position, _, node] = tile_inputs[i];
          const auto& required = IsTileWorkspace(rhs, position) ? node->current_layout : out_lay;
          const auto& allowed = allowed_per_input[i];
          if (std::find(allowed.begin(), allowed.end(), required) == allowed.end()) break;
          inputs.push_back(required);
        }
        if (inputs.size() == tile_inputs.size()) {
          configs.push_back(OperatorConfig{op_id, op_name, std::move(inputs), out_lay, 0.0,
                                           "Backend-validated " + op_name});
        }
      }
    }
    if (configs.empty()) {
      std::vector<LayoutSpec> def_ins;
      def_ins.reserve(tile_inputs.size());
      for (const auto& [_, _n, in_node] : tile_inputs) {
        def_ins.push_back(in_node->current_layout);
      }
      configs.push_back(OperatorConfig{op_id, op_name, std::move(def_ins), dst_node.current_layout, 0.0,
                                       "Backend-validated " + op_name});
    }
    return configs;
  }

  static bool IsStridedSubview(const VarPtr& result, const CallPtr& call, const ValueNode& source) {
    const auto tile_type = As<TileType>(result->GetType());
    if (tile_type->GetMemorySpace().value_or(MemorySpace::Vec) != MemorySpace::Vec) {
      return false;
    }
    if (!IsOp(call, "tile.slice")) {
      // These operations reuse the first operand's storage. A new logical
      // descriptor alone cannot make a strided window a compact allocation.
      return source.is_strided_subview && detail::AliasesFirstTileOperand(call);
    }
    if (source.is_strided_subview) {
      return true;
    }
    const auto shape = StaticShape(tile_type->shape_);
    if (!shape || shape->size() != 2 || source.shape.size() != 2) {
      return true;
    }
    // PTOResolveBufferSelect uses the child physical shape only when the
    // child and parent have identical pointer strides. For flat tiles that
    // means retaining the full width (row-major) or height (column-major).
    if (source.current_layout.slayout == TileLayout::none_box) {
      const size_t pitch_dim = source.current_layout.blayout == TileLayout::col_major ? 0 : 1;
      return (*shape)[pitch_dim] != source.shape[pitch_dim];
    }
    return *shape != source.shape;
  }

  bool AddSplitHandoffConfigs(OperationNode& op, const CallPtr& call, const ValueNode& input,
                              const ValueNode& output, const TileTypePtr& joined) {
    const auto source = AsVarLike(call->args_.front());
    const auto source_type = As<TileType>(source->GetType());
    const auto transfer = IsOp(call, "tile.aic_gather") ? backend::VecToMatTransfer::SplitGather
                                                        : backend::VecToMatTransfer::SplitFifo;
    const auto& spec = backend_->RequireExtension<backend::AscendLayoutSpec>();
    if (!backend::SupportsVecToMatEndpoint(spec, transfer, *source_type, *joined)) return false;
    const VecToMatHandoffSpec handoff{call, 0, source, input.name, &output, nullptr, joined};
    const auto cap = register_producers_ ? register_producers_->CapabilitiesFor(call) : std::nullopt;
    return BuildVecToMatConfigs(op, handoff, cap ? &*cap : nullptr);
  }

  void FinalizeSplitGathers() {
    // A tuple projection can inherit a sliced or strided backing discovered
    // after the gather. Keep its ordinary lowering unless the resolved lane
    // can supply the joined Mat slot.
    for (const auto& [index, call] : split_gathers_) {
      auto& op = instance_.operations[index];
      const auto& input = instance_.values.at(op.inputs.front());
      const auto joined = As<TileType>(call->GetType());
      if (can_plan_split_gather_ && call->GetKwarg<int>("split", 0) == kSplitUpDown &&
          !call->HasKwarg("lane_stride") && input.current_layout == LayoutSpec::RowMajorFlat() &&
          input.has_dense_vec_span && !input.is_strided_subview && !input.is_vec_slice) {
        OperationNode gather{op.op_id, op.op_name, op.inputs, op.output, op.invocations, {}};
        if (AddSplitHandoffConfigs(gather, call, input, instance_.values.at(op.output), joined)) {
          // Every replacement already owns a transfer and producer price.
          // The provisional generic gather must no longer price this operation.
          op.configs = std::move(gather.configs);
          continue;
        }
      }
      if (!models_gather_adapter_ || call->HasAttr(backend::kVecToMatSourceSelectedAttr)) continue;
      const auto source = As<TileType>(call->args_.front()->GetType());
      if (tile_view_semantics::IsMxScaleView(*source) && tile_view_semantics::IsMxScaleView(*joined) &&
          source->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec &&
          joined->GetMemorySpace() == MemorySpace::Mat) {
        continue;
      }
      const auto source_view = tile_view_semantics::GetEffectiveTileView(*source);
      const auto transfer_view = backend::MatFifoView(source_view);
      if (source_view.blayout == transfer_view.blayout && source_view.slayout == transfer_view.slayout) {
        continue;
      }
      const auto tile = std::make_shared<TileType>(source->shape_, source->dtype_, std::nullopt,
                                                   transfer_view, MemorySpace::Vec);
      const auto capacity = backend_->GetMemSize(MemorySpace::Vec);
      const auto bytes = utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, backend_);
      // This gather has no eligible replacement. Clamping its mandatory
      // allocation to UB size would make an oversized adapter appear to fit.
      CHECK_SPAN(!bytes || *bytes <= capacity, call->span_)
          << "The gather NZ adapter exceeds Vec capacity: requires " << *bytes << " bytes, available "
          << capacity;
      const auto position = vec_memory_.operation_positions[index - vec_memory_.first_operation];
      implicit_vec_scratch_.emplace_back(position, static_cast<int64_t>(bytes.value_or(capacity)));
    }
  }

  bool ExtractSplitFifo(const CallPtr& push) {
    if (!IsOp(push, "tile.tpush_to_aic") || !model_.SupportsVecToMat(backend::VecToMatTransfer::SplitFifo))
      return false;
    if (has_manual_flags_) {
      SetHandoffReason(push, VecToMatRejection::ManualFlags);
      return false;
    }
    if (!split_slots_) return false;
    const auto site = split_slots_->find(push.get());
    if (site == split_slots_->end()) {
      SetHandoffReason(push, VecToMatRejection::ExplicitPipeOrSplit);
      return false;
    }
    if ((!split_repack_sites_ || !split_repack_sites_->count(push.get())) &&
        !vec_fifo_source_facts_.HasFullDenseSource(push)) {
      SetHandoffReason(push, VecToMatRejection::UnprovedSource);
      return false;
    }
    const auto source = AsVarLike(push->args_.front());
    const auto* input = LookupTileValue(source.get());
    if (!input) return false;
    const auto id = MakeOpId("push", "split_fifo");
    ValueNode output;
    output.name = FreshValueName(id + "_slot");
    output.shape = *StaticShape(site->second->shape_);
    output.memory_space = MemorySpace::Mat;
    output.dtype = input->dtype;
    output.current_layout = LayoutSpec::FractalNZ();
    output.admissible_layouts = {output.current_layout};
    output.producer_op_id = id;
    OperationNode op{id,
                     push->op_->name_,
                     {input->name},
                     output.name,
                     InvocationCount(model_.expected_uses, loop_multiplier_),
                     {}};
    if (!AddSplitHandoffConfigs(op, push, *input, output, site->second)) return false;
    standalone_handoffs_.emplace(push.get(), id);
    instance_.AddValue(std::move(output));
    AddOperation(std::move(op));
    return true;
  }

  bool ExtractVecToMatInsert(const CallPtr& call, const VarPtr& result = nullptr) {
    if (!can_plan_aiv_insert_ || !IsOp(call, "tile.assemble") || call->args_.size() != 3) return false;
    auto target = AsVarLike(call->args_[0]);
    auto source = AsVarLike(call->args_[1]);
    auto offsets = As<MakeTuple>(call->args_[2]);
    auto source_type = source ? As<TileType>(source->GetType()) : nullptr;
    auto target_type = target ? As<TileType>(target->GetType()) : nullptr;
    const auto* spec = backend_->GetExtension<backend::AscendLayoutSpec>();
    if (!source_type || !target_type || !offsets ||
        !backend::IsNativeVecToMatHandoff(*spec, *source_type, *target_type)) {
      SetHandoffReason(call, VecToMatRejection::UnsupportedPayloadOrLayout);
      return false;
    }
    for (const auto& operand : {target, source}) {
      if (!LookupTileValue(operand.get())) RegisterTileVar(operand, std::nullopt);
    }
    const auto* parent = LookupTileValue(target.get());
    const auto* input = LookupTileValue(source.get());
    if (!parent || !input) return false;

    const auto id = MakeOpId(result ? result->name_hint_ : "assemble", "tile_assemble");
    OperationNode op{id,
                     call->op_->name_,
                     {parent->name, input->name},
                     {},
                     InvocationCount(model_.expected_uses, loop_multiplier_),
                     {}};
    if (!AddVecToMatConfigs(op, call, 1, source, *parent, offsets)) return false;
    if (result) {
      const auto* output = RegisterTileVar(result, id, op.inputs);
      if (!output) return false;
      op.output = output->name;
    } else {
      auto synthetic = *parent;
      synthetic.name = FreshValueName(id + "_result");
      synthetic.producer_op_id = id;
      op.output = synthetic.name;
      instance_.AddValue(std::move(synthetic));
      standalone_handoffs_.emplace(call.get(), id);
    }
    AddOperation(std::move(op));
    return true;
  }

  // A physical transpose produces independent storage. Only replace it
  // with an alias after writes through projections and validity edits on
  // either backing are known. Keep the original UB footprint as an upper
  // bound for both choices (the view extends its input by one tile at most).
  void FinalizeTransposeViews() {
    for (size_t index : logical_transposes_) {
      auto& op = instance_.operations[index];
      const auto& src = instance_.values.at(op.inputs.front());
      const auto& dst = instance_.values.at(op.output);
      const auto can_alias = [](const ValueNode& value) {
        return value.has_dense_vec_span && !value.is_vec_slice && !value.is_strided_subview &&
               !value.has_mutable_vec_backing && !value.has_mutated_vec_validity;
      };
      if (!can_alias(src) || !can_alias(dst) || op.configs.empty()) continue;
      for (const auto& input : src.admissible_layouts) {
        for (const auto& output : dst.admissible_layouts) {
          if (!IsFlatVecTransposePair(input, output)) continue;
          auto view = op.configs.front();
          view.input_layouts.front() = input;
          view.output_layout = output;
          view.op_cost_cycles = 0;
          view.notes = "Zero-copy transpose view";
          // A view aliases its actual source. A newly allocated conversion
          // would have a different lifetime and is already a physical option.
          view.required_source_input = 0;
          op.configs.push_back(std::move(view));
        }
      }
    }
  }

  void ExtractGenericTileOp(const AssignStmtPtr& op, const CallPtr& rhs) {
    if (ExtractVecToMatInsert(rhs, op->var_)) return;
    if (!As<TileType>(op->var_->GetType())) return;
    const std::string& op_name = rhs->op_->name_;

    std::vector<std::tuple<size_t, std::string, const ValueNode*>> tile_inputs;
    for (const auto& [idx, arg] : TileOperands(rhs)) {
      if (var_to_name_.count(arg.get()) == 0) {
        RegisterTileVar(arg, std::nullopt);
      }
      auto it = var_to_name_.find(arg.get());
      if (it != var_to_name_.end()) {
        const ValueNode* in_node = instance_.FindValue(it->second);
        if (in_node != nullptr && in_node->memory_space != MemorySpace::DDR) {
          tile_inputs.emplace_back(idx, it->second, in_node);
        }
      }
    }
    if (tile_inputs.empty() && !IsOp(rhs, "tile.full")) {
      return;
    }

    std::string sanitized = op_name;
    std::replace(sanitized.begin(), sanitized.end(), '.', '_');
    const std::string op_id = MakeOpId(op->var_->name_hint_, sanitized);
    std::vector<std::string> inp_names;
    inp_names.reserve(tile_inputs.size());
    for (const auto& [_, name, _node] : tile_inputs) {
      inp_names.push_back(name);
    }
    const auto* first_input = !tile_inputs.empty() && std::get<0>(tile_inputs.front()) == 0
                                  ? std::get<2>(tile_inputs.front())
                                  : nullptr;
    const bool is_strided_subview = first_input && IsStridedSubview(op->var_, rhs, *first_input);
    const bool is_vec_slice = IsOp(rhs, "tile.slice") || (first_input && first_input->is_vec_slice &&
                                                          detail::AliasesFirstTileOperand(rhs));
    const ValueNode* dst_node = RegisterTileVar(op->var_, op_id, inp_names, is_strided_subview, is_vec_slice);
    if (!dst_node) return;
    BindHandoffOperation(rhs, op_id);
    if ((can_plan_split_gather_ || models_gather_adapter_) && IsOp(rhs, "tile.aic_gather") && first_input) {
      split_gathers_.emplace_back(instance_.operations.size(), rhs);
    }
    const auto backing = detail::TileBackingOperand(rhs);
    for (size_t i = 0; i < tile_inputs.size(); ++i) {
      const auto& [index, _, input] = tile_inputs[i];
      if (index == backing) RecordVecBacking(*dst_node, *input);
      if (index == backing || WritesVecOperand(rhs, index) || dst_node->memory_space != MemorySpace::Vec) {
        vec_storage_inputs_[op_id].insert(i);
      }
    }

    auto input_layouts = [&](const std::optional<LayoutSpec>& data_layout = std::nullopt) {
      std::vector<LayoutSpec> layouts;
      layouts.reserve(tile_inputs.size());
      for (const auto& [position, _, node] : tile_inputs) {
        layouts.push_back(data_layout && !IsTileWorkspace(rhs, position) ? *data_layout
                                                                         : node->current_layout);
      }
      return layouts;
    };
    const auto expansion_cycles = [&] {
      return model_.EstimateVecWorkCost(
          std::max(std::get<2>(tile_inputs.front())->NumElements(), dst_node->NumElements()));
    };
    double declared_cost = 0;
    std::vector<OperatorConfig> configs;
    if (IsOp(rhs, "tile.transpose") && first_input && first_input->shape.size() == 2 &&
        first_input->memory_space == MemorySpace::Vec && dst_node->memory_space == MemorySpace::Vec &&
        first_input->current_layout == LayoutSpec::RowMajorFlat() &&
        dst_node->current_layout == LayoutSpec::RowMajorFlat()) {
      declared_cost = model_.EstimateVecAdapterCost(*first_input, LayoutSpec::ColMajorFlat());
      configs.push_back(OperatorConfig{op_id, op_name, input_layouts(), dst_node->current_layout,
                                       declared_cost, "Physical Vec transpose"});
      const auto src_type = As<TileType>(rhs->args_[0]->GetType());
      const auto dst_type = As<TileType>(op->var_->GetType());
      if (!src_type->memref_ && !dst_type->memref_ && !GetDeclaredAlloc(src_type) &&
          !GetDeclaredAlloc(dst_type)) {
        logical_transposes_.push_back(instance_.operations.size());
      }
    } else if (detail::PreservesTileDescriptors(rhs)) {
      // Reshape pairs define how the output addresses the input's bytes.
      // Preserve those descriptors at every rank and memory space. Packed
      // casts likewise rely on their carrier geometry, and fill retains its
      // original logical dimensions.
      const bool metadata = IsOp(rhs, "tile.reshape") || IsOp(rhs, "tile.reinterpret_view");
      declared_cost = metadata ? 0.0 : model_.EstimateVecWorkCost(dst_node->NumElements());
      configs.push_back(OperatorConfig{op_id, op_name, input_layouts(), dst_node->current_layout,
                                       declared_cost, "Original descriptors for " + op_name});
    } else if (RowReductionOps().count(op_name) != 0 || ColReductionOps().count(op_name) != 0) {
      const auto& data = *std::get<2>(tile_inputs.front());
      const auto flat = LayoutSpec::RowMajorFlat();
      declared_cost = detail::CanCopySingletonRowSum(rhs)
                          ? model_.EstimateMoveCost(data, *dst_node, flat, flat)
                          : model_.EstimateVecWorkCost(data.NumElements());
      // A compact [M, 1] already encodes the original reduction axis. Preserve
      // its descriptor instead of requiring an unaligned row-major column.
      const bool singleton = data.shape.size() == 2 && (data.shape[0] == 1 || data.shape[1] == 1);
      auto inputs = singleton ? input_layouts() : input_layouts(flat);
      configs.push_back(OperatorConfig{op_id, op_name, std::move(inputs), dst_node->current_layout,
                                       declared_cost, "Axis reduction " + op_name});
    } else if (IsOp(rhs, "tile.row_expand_add") && tile_inputs.size() >= 2) {
      const ValueNode* row_vec = std::get<2>(tile_inputs[1]);
      declared_cost = expansion_cycles();
      const auto add_candidate = [&](const LayoutSpec& carrier, const char* notes) {
        auto inputs = input_layouts(LayoutSpec::RowMajorFlat());
        inputs[1] = carrier;
        configs.push_back(OperatorConfig{op_id, op_name, std::move(inputs), LayoutSpec::RowMajorFlat(),
                                         declared_cost, notes});
      };
      // TROWEXPANDADD consumes the compact column directly. An explicit expansion
      // is charged once by the conversion cost when consumers demand RowBcastFlat.
      add_candidate(LayoutSpec::ColMajorFlat(), "tile.row_expand_add (compact col_major)");
      if (std::find(row_vec->admissible_layouts.begin(), row_vec->admissible_layouts.end(),
                    LayoutSpec::RowBcastFlat()) != row_vec->admissible_layouts.end()) {
        add_candidate(LayoutSpec::RowBcastFlat(), "tile.row_expand_add (pre-expanded [M, c0] row_major)");
      }
    } else if (OtherRowExpandOps().count(op_name) != 0 && tile_inputs.size() >= 2) {
      auto cm_ins = input_layouts(LayoutSpec::RowMajorFlat());
      cm_ins[1] = LayoutSpec::ColMajorFlat();
      const auto& shape = std::get<2>(tile_inputs.front())->shape;
      const int64_t rows = shape.size() >= 2 ? shape[shape.size() - 2] : 1;
      declared_cost = expansion_cycles() + model_.EstimateVbrcbCost(rows);
      configs.push_back(OperatorConfig{op_id, op_name, std::move(cm_ins), LayoutSpec::RowMajorFlat(),
                                       declared_cost,
                                       "Row expand " + op_name + " (compact col_major + vbrcb)"});
    } else if (ColExpandOps().count(op_name) != 0 && tile_inputs.size() >= 2) {
      // A side reader can preclude fusion without changing the native arithmetic.
      declared_cost = IsOp(rhs, "tile.col_expand_add") || IsOp(rhs, "tile.col_expand_mul")
                          ? model_.EstimateColumnArithmeticCost(*std::get<2>(tile_inputs[0]),
                                                                *std::get<2>(tile_inputs[1]), *dst_node)
                          : expansion_cycles();
      configs.push_back(OperatorConfig{op_id, op_name, input_layouts(LayoutSpec::RowMajorFlat()),
                                       LayoutSpec::RowMajorFlat(), declared_cost, "Col expand " + op_name});
    } else {
      configs = BuildPointwiseVecConfigs(op_id, op_name, rhs, tile_inputs, *dst_node);
      // Use a traversal price only for matching full-tile lowerings. Other
      // implementations retain a common work bound, including workspace.
      int64_t elements = dst_node->NumElements();
      for (const auto& [_, _name, input] : tile_inputs) {
        elements = std::max(elements, input->NumElements());
      }
      declared_cost = model_.EstimateVecWorkCost(elements);
      for (auto& config : configs) config.op_cost_cycles = declared_cost;
      if (const auto traversal = backend::ClassifyVecLoop(rhs);
          traversal && tile_inputs.size() == rhs->args_.size()) {
        vec_loop_operations_.emplace_back(instance_.operations.size(), *traversal);
      }
    }

    AddOperation(OperationNode{op_id, op_name, std::move(inp_names), dst_node->name,
                               InvocationCount(model_.expected_uses, loop_multiplier_), std::move(configs)},
                 {declared_cost});
  }

  void RecordImplicitVecScratch(const CallPtr& call, size_t position) {
    if (!backend_) return;
    const auto query = QueryImplicitVecScratch(call, *backend_);
    if (std::holds_alternative<std::monostate>(query)) return;
    // A later lowering or PTOAS allocates the workspace only for this
    // instruction. A loop does not extend its lifetime into the next iteration.
    const uint64_t capacity = backend_->GetMemSize(MemorySpace::Vec);
    uint64_t bytes = capacity;
    if (const auto* scratch = std::get_if<ImplicitVecScratch>(&query)) {
      const auto tile = std::make_shared<TileType>(scratch->shape, scratch->dtype);
      bytes = utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Vec, backend_).value_or(capacity);
    }
    implicit_vec_scratch_.emplace_back(position, static_cast<int64_t>(std::min(bytes, capacity)));
  }

  void WalkAssignStmt(const AssignStmtPtr& op) {
    if (can_plan_mixed_fifo_) packed_fifo_repack_sources_.Record(op);
    if (As<ScalarType>(op->var_->GetType())) {
      scalar_defs_[op->var_.get()] = op->value_;
    }
    if (auto rhs = As<Call>(op->value_)) {
      RecordHandoffSite(rhs, op->var_);
      if (const auto tt = As<TileType>(op->var_->GetType()); register_producers_ &&
                                                             !register_producers_->empty() && tt &&
                                                             tt->GetMemorySpace() == MemorySpace::Vec)
        register_allocation_positions_.emplace(op->var_.get(), vec_position_ + 1);
      RecordImplicitVecScratch(rhs, vec_position_ + 1);
      RecordVecAccesses(rhs);
      if (const auto helper = ResolveVFCall(rhs, program_)) {
        auto aliases = VFReturnedArguments(helper, rhs);
        if (As<TupleType>(op->var_->GetType())) {
          vec_tuple_sources_[op->var_.get()].push_back(
              std::make_shared<MakeTuple>(std::move(aliases), rhs->span_));
        } else if (aliases.size() == 1) {
          if (auto source = AsVarLike(aliases.front())) {
            BindVecValueAlias(op->var_, source);
          } else {
            AliasVecStorageExpression(op->var_, aliases.front());
          }
        }
      } else if (const auto backing = detail::TileBackingOperand(rhs);
                 backing && *backing < rhs->args_.size()) {
        AliasVecStorageExpression(op->var_, rhs->args_[*backing]);
      }
      const std::string& op_name = rhs->op_->name_;
      if (rhs_view_ && !mx_right_inputs_.empty() && (IsOp(rhs, "tile.create") || IsOp(rhs, "tile.load"))) {
        const auto type = As<TileType>(op->var_->GetType());
        if (type && type->GetMemorySpace() == MemorySpace::Vec && !type->memref_ && !GetDeclaredAlloc(type)) {
          rhs_fresh_allocations_.push_back({vec_position_ + 1, op->var_.get()});
        }
      }
      if (IsOp(rhs, "tile.create")) {
        ++vec_position_;
        if (const auto* created = RegisterTileVar(op->var_, std::nullopt)) {
          nonlocal_vec_handles_.erase(created->name);
        }
        ++vec_position_;
      } else if (IsOp(rhs, "tile.load")) {
        ExtractLoad(op, rhs);
      } else if (IsOp(rhs, "tile.transpose_view")) {
        ExtractTransposeView(op, rhs);
      } else if (IsOp(rhs, "tile.move") ||
                 (IsOp(rhs, "tile.extract") && As<TileType>(op->var_->GetType()) &&
                  (As<TileType>(op->var_->GetType())->GetMemorySpace() == MemorySpace::Left ||
                   As<TileType>(op->var_->GetType())->GetMemorySpace() == MemorySpace::Right))) {
        ExtractMove(op, rhs);
      } else if (IsTileMatmulOp(rhs)) {
        ExtractMatmul(op, rhs);
      } else if (IsTileMxMatmulOp(rhs) && ExtractMxMatmul(op, rhs)) {
        return;
      } else if (IsOp(rhs, "tile.store")) {
        ExtractStore(rhs);
      } else if (IsOp(rhs, "tensor.view")) {
        ExtractGmMxScaleView(op, rhs);
      } else if (IsOp(rhs, "tile.tquant_mx_raw")) {
        ExtractMxQuantizer(op, rhs);
      } else if (op_name.rfind("tile.", 0) == 0) {
        ExtractGenericTileOp(op, rhs);
      }
    } else if (As<TupleType>(op->var_->GetType())) {
      vec_tuple_sources_[op->var_.get()].push_back(op->value_);
    } else if (As<TileType>(op->var_->GetType())) {
      if (auto source = AsVarLike(op->value_)) {
        BindVecValueAlias(op->var_, source);
      } else if (auto item = As<TupleGetItemExpr>(op->value_)) {
        vec_projection_aliases_.emplace_back(op->var_, op->value_);
        if (ExtractMxQuantizerResult(op, item)) return;
        ++vec_position_;
        RegisterTileVar(op->var_, std::nullopt);
        ++vec_position_;
      }
    }
  }

  const ValueNode* LookupTileValue(const Var* var) const {
    auto it = var_to_name_.find(var);
    return it == var_to_name_.end() ? nullptr : instance_.FindValue(it->second);
  }

  void RecordOtherVecUse(const ExprPtr& expression, size_t position) {
    if (const auto var = AsVarLike(expression)) {
      if (const auto* value = LookupTileValue(var.get()); value && value->memory_space == MemorySpace::Vec) {
        auto& last = vec_other_uses_[value->name];
        last = std::max(last, position);
      } else if (auto it = unmodeled_vec_vars_.find(var.get()); it != unmodeled_vec_vars_.end()) {
        auto& tile = unmodeled_vec_tiles_[it->second];
        tile.last = std::max(tile.last, position);
        if (tile.registered_name) {
          auto& last = vec_other_uses_[*tile.registered_name];
          last = std::max(last, position);
        }
      }
    } else if (As<TupleGetItemExpr>(expression) && As<TileType>(expression->GetType())) {
      vec_projected_reads_.emplace_back(expression, position);
    } else if (const auto call = As<Call>(expression)) {
      for (const auto& arg : call->args_) RecordOtherVecUse(arg, position);
    } else if (const auto submit = As<Submit>(expression)) {
      for (const auto& arg : submit->args_) RecordOtherVecUse(arg, position);
    } else if (const auto tuple = As<MakeTuple>(expression)) {
      for (const auto& element : tuple->elements_) RecordOtherVecUse(element, position);
    }
  }

  void WalkEffect(const ExprPtr& expr) {
    const size_t previous = vec_position_;
    if (auto call = As<Call>(expr)) {
      RecordHandoffSite(call);
      RecordVecAccesses(call);
      if (IsOp(call, "tile.store"))
        ExtractStore(call);
      else if (!ExtractSplitFifo(call))
        ExtractVecToMatInsert(call);
    }
    if (vec_position_ == previous) RecordOtherVecUse(expr, ++vec_position_);
  }

  const ValueNode* AddVecLoopTransfer(const VarPtr& dst, const ValueNode* src, const ValueNode* initial,
                                      const char* op_name, const LayoutSpec& carried, int64_t use_invocations,
                                      int64_t result_invocations, bool may_execute_body) {
    const std::string op_id = MakeOpId(dst->name_hint_, op_name);
    std::vector<std::string> inputs;
    std::vector<LayoutSpec> layouts;
    if (src) {
      inputs.push_back(src->name);
      layouts.push_back(carried);
    }
    const auto* node = RegisterTileVar(
        dst, op_id, inputs, (src && src->is_strided_subview) || (initial && initial->is_strided_subview),
        (src && src->is_vec_slice) || (initial && initial->is_vec_slice));
    if (!node) return nullptr;
    instance_.values.at(node->name).conversion_invocations = result_invocations;
    if (src && may_execute_body) RecordVecBacking(*node, *src);
    if (initial) RecordVecBacking(*node, *initial);
    AddOperation(OperationNode{op_id,
                               op_name,
                               std::move(inputs),
                               node->name,
                               use_invocations,
                               {OperatorConfig{op_id, op_name, std::move(layouts), carried, 0.0}}});
    return node;
  }

  void WalkLoop(const std::vector<IterArgPtr>& iter_args, const ControlFlowBodyPtr& body,
                const std::vector<VarPtr>& return_vars, int64_t trip_count, bool may_repeat) {
    const int64_t outer_mult = loop_multiplier_;
    const int64_t body_mult = InvocationCount(outer_mult, trip_count);
    const int64_t entry_count = InvocationCount(model_.expected_uses, outer_mult);
    const int64_t body_count = InvocationCount(model_.expected_uses, body_mult);
    // The same declared representation must serve init, every actual backedge,
    // and the zero-iteration exit. Alternate copies have distinct lifetimes
    // and activation counts on the two sides of the loop boundary.
    std::vector<const ValueNode*> vec_iterations(iter_args.size(), nullptr);
    const auto& backedge = body->yield_values_;
    const auto parent_scope = vec_loop_scope_;
    const size_t loop_index = vec_memory_.loops.size();
    const size_t body_domain = ++next_vec_execution_domain_;
    if (may_repeat) {
      vec_loop_scope_ = loop_index;
      vec_memory_.loops.push_back({++vec_position_, 0, parent_scope});
    }
    for (size_t i = 0; i < iter_args.size(); ++i) {
      const auto& ia = iter_args[i];
      if (As<TupleType>(ia->GetType())) {
        auto& sources = vec_tuple_sources_[ia.get()];
        sources.push_back(ia->initValue_);
        if (may_repeat && i < backedge.size()) sources.push_back(backedge[i]);
        if (i < return_vars.size()) {
          auto& exits = vec_tuple_sources_[return_vars[i].get()];
          exits.push_back(ia->initValue_);
          if (i < backedge.size()) exits.push_back(backedge[i]);
        }
      }
      auto type = As<TileType>(ia->GetType());
      if (!type) continue;
      auto init = AsVarLike(ia->initValue_);
      AliasVecStorageExpression(ia, ia->initValue_);
      if (i < backedge.size()) AliasVecStorageExpression(ia, backedge[i]);
      if (i < return_vars.size()) AliasVecStorage(return_vars[i], ia);
      const auto* init_node = LookupTileValue(init.get());
      const auto result_type = i < return_vars.size() ? As<TileType>(return_vars[i]->GetType()) : nullptr;
      if (type->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec &&
          detail::StaticShape(type->shape_) && result_type &&
          result_type->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec &&
          detail::StaticShape(result_type->shape_) && i < backedge.size()) {
        vec_iterations[i] =
            AddVecLoopTransfer(ia, init_node, nullptr, kVecLoopInitOp, EffectiveTileLayout(type), entry_count,
                               body_count, /*may_execute_body=*/true);
        if (vec_iterations[i] && (can_plan_aiv_insert_ || can_plan_mixed_fifo_)) {
          // Writeback materializes a carried value's copies in the body
          // prologue once per iteration, after the current binding is known.
          vec_definition_domains_.at(vec_iterations[i]->name) = body_domain;
        }
      } else if (init_node) {
        var_to_name_[ia.get()] = init_node->name;
      }
    }
    loop_multiplier_ = body_mult;
    WalkInVecExecutionDomain(body->stmts_, body_domain);
    if (may_repeat) {
      vec_memory_.loops[loop_index].end = vec_position_;
      vec_loop_scope_ = parent_scope;
    }
    loop_multiplier_ = outer_mult;

    for (size_t i = 0; i < return_vars.size(); ++i) {
      const auto& result = return_vars[i];
      if (!As<TileType>(result->GetType())) continue;
      const auto* yielded = i < backedge.size() ? LookupTileValue(AsVarLike(backedge[i]).get()) : nullptr;
      const auto* iter = i < iter_args.size() ? LookupTileValue(iter_args[i].get()) : nullptr;
      if (i < vec_iterations.size() && vec_iterations[i]) {
        const auto* iteration = vec_iterations[i];
        AddVecLoopTransfer(result, yielded, iteration, kVecLoopYieldOp, iteration->current_layout, body_count,
                           entry_count, /*may_execute_body=*/trip_count != 0);
      } else if (const auto* source = iter ? iter : yielded) {
        var_to_name_[result.get()] = source->name;
      }
    }
  }

  void WalkInVecExecutionDomain(const StmtPtr& stmt, size_t domain) {
    const auto previous = vec_execution_domain_;
    vec_execution_domain_ = domain;
    WalkStmt(stmt);
    vec_execution_domain_ = previous;
  }

  enum RhsTransposePrivateRole { Carrier, Scratch, Transpose, RestoredPayload };

  struct RhsTransposeChain {
    VarPtr source;
    VarPtr right;
    CallPtr handoff;
    std::vector<VarPtr> intermediates;
    std::array<size_t, 4> definitions;
    VarPtr mat;
    size_t pack_index;
    size_t begin = 0;
    size_t scratch_begin = 0;
    size_t transpose = 0;
  };

  struct RhsHandoff {
    size_t operation;
    const Var* source;
    CallPtr handoff;
    size_t begin;
    size_t pack;
  };

  // Walk the bounded def-use chain within one block, starting at the Right
  // operand. Private definitions must each have one read. The surviving Right
  // result can be shared when every read is a compatible MX RHS occurrence.
  std::optional<RhsTransposeChain> MatchRhsTranspose(
      const SeqStmtsPtr& seq, size_t move, const std::unordered_map<const Var*, size_t>& definitions) {
    constexpr std::array<size_t, 4> arities = {1, 1, 4, 1};
    std::array<VarPtr, 4> vars;
    std::array<CallPtr, 4> calls;
    std::array<size_t, 4> indices;
    const auto match_def = [&](RhsTransposePrivateRole role, const ExprPtr& operand, size_t user,
                               const char* name) {
      const auto var = AsVarLike(operand);
      const auto it = definitions.find(var.get());
      if (it == definitions.end() || it->second >= user) return false;
      const auto stmt = As<AssignStmt>(seq->stmts_[it->second]);
      if (!stmt) return false;
      const auto call = As<Call>(stmt->value_);
      const auto reads = tile_reads_.find(var.get());
      if (!IsOp(call, name) || call->args_.size() != arities[role] || !call->attrs_.empty() ||
          reads == tile_reads_.end() || reads->second != 1) {
        return false;
      }
      vars[role] = var;
      calls[role] = call;
      indices[role] = it->second;
      return true;
    };
    const auto is_plain_move = [](const CallPtr& call, MemorySpace target) {
      return IsOp(call, "tile.move") && call->args_.size() == 1 && call->attrs_.empty() &&
             call->kwargs_.size() == 1 &&
             call->GetKwarg<MemorySpace>("target_memory", MemorySpace::Vec) == target;
    };
    const auto right = As<AssignStmt>(seq->stmts_[move]);
    const auto right_move = right ? As<Call>(right->value_) : nullptr;
    if (!is_plain_move(right_move, MemorySpace::Right)) return std::nullopt;
    auto handoff = right_move;
    auto pack_index = move;
    auto physical_source = right_move->args_[0];
    VarPtr mat;
    if (const auto type = As<TileType>(physical_source->GetType());
        type && type->GetMemorySpace() == MemorySpace::Mat) {
      mat = AsVarLike(physical_source);
      const auto def = definitions.find(mat.get());
      const auto mat_reads = tile_reads_.find(mat.get());
      // Adjacent moves keep the private transfer and the L0 load in the same
      // block and execution domain, with no intervening effects or Vec work.
      if (def == definitions.end() || def->second + 1 != move || mat_reads == tile_reads_.end() ||
          mat_reads->second != 1) {
        return std::nullopt;
      }
      pack_index = def->second;
      handoff = As<Call>(As<AssignStmt>(seq->stmts_[pack_index])->value_);
      if (!is_plain_move(handoff, MemorySpace::Mat)) return std::nullopt;
      physical_source = handoff->args_[0];
    }
    RecordHandoffSite(handoff, right->var_);
    const auto readers = mx_right_inputs_.find(right->var_.get());
    const auto reads = tile_reads_.find(right->var_.get());
    // The general visitor also counts other argument positions, escapes,
    // and Submit operands. None of those uses prove compatibility.
    if (readers == mx_right_inputs_.end() || readers->second.empty() || reads == tile_reads_.end() ||
        reads->second != readers->second.size() ||
        !match_def(RestoredPayload, physical_source, pack_index, "tile.reinterpret_view") ||
        !match_def(Transpose, calls[RestoredPayload]->args_[0], indices[RestoredPayload], "tile.transpose")) {
      return std::nullopt;
    }
    const auto& axes = calls[Transpose]->args_;
    if (!IsConstValue(axes[1], 0) || !IsConstValue(axes[2], 1) || !calls[Transpose]->kwargs_.empty() ||
        !match_def(Carrier, axes[0], indices[Transpose], "tile.reinterpret_view") ||
        !match_def(Scratch, axes[3], indices[Transpose], "tile.create")) {
      return std::nullopt;
    }
    const auto source = AsVarLike(calls[Carrier]->args_[0]);
    if (!source) return std::nullopt;
    const auto nk = As<TileType>(source->GetType());
    const auto kn = As<TileType>(right->var_->GetType());
    const auto carrier = As<TileType>(vars[Carrier]->GetType());
    if (!nk || !kn || !carrier) return std::nullopt;
    using Support = backend::RhsTransposeSupport;
    for (const auto& reader : readers->second) {
      const auto support = backend::CheckMxRightTransposeView(*rhs_view_, *nk, carrier->dtype_, *kn, *reader);
      if (support == Support::Supported) continue;
      SetHandoffReason(
          handoff, support == Support::UnsupportedGeometry      ? VecToMatRejection::UnsupportedGeometry
                   : support == Support::IncompatibleMxConsumer ? VecToMatRejection::IncompatibleMxConsumer
                   : support == Support::UnsupportedTarget      ? VecToMatRejection::UnsupportedTarget
                                                           : VecToMatRejection::UnsupportedPayloadOrLayout);
      return std::nullopt;
    }
    const auto rows = As<ConstInt>(nk->shape_[0])->value_;
    const auto cols = As<ConstInt>(nk->shape_[1])->value_;
    const auto payload = nk->dtype_;
    const auto matches = [](const VarPtr& var, MemorySpace space, DataType dtype, int64_t m, int64_t n,
                            const LayoutSpec& layout) {
      const auto type = As<TileType>(var->GetType());
      if (!type || type->GetMemorySpace() != space || type->dtype_ != dtype || type->memref_ ||
          GetDeclaredAlloc(type) || StaticShape(type->shape_) != std::vector<int64_t>{m, n})
        return false;
      return backend::HasDenseTileSpan(*type) && EffectiveTileLayout(type) == layout;
    };
    const auto flat = LayoutSpec::RowMajorFlat();
    if (!matches(source, MemorySpace::Vec, payload, rows, cols, flat) ||
        !matches(vars[Carrier], MemorySpace::Vec, carrier->dtype_, rows, cols, flat) ||
        !matches(vars[Scratch], MemorySpace::Vec, carrier->dtype_, rows, cols, flat) ||
        !matches(vars[Transpose], MemorySpace::Vec, carrier->dtype_, cols, rows, flat) ||
        !matches(vars[RestoredPayload], MemorySpace::Vec, payload, cols, rows, flat) ||
        !matches(right->var_, MemorySpace::Right, payload, cols, rows, LayoutSpec::FractalZN())) {
      return std::nullopt;
    }
    if (mat && (!matches(mat, MemorySpace::Mat, payload, cols, rows, LayoutSpec::FractalNZ()) ||
                backend::ResolveVecToMatBoundary(*rhs_view_, As<TileType>(physical_source->GetType()),
                                                 As<TileType>(mat->GetType()), nullptr))) {
      // Mat→Right requires the current NZ Mat descriptor. Preserve ordinary
      // FIFO alternatives if the backend ever admits them for this payload.
      return std::nullopt;
    }
    return RhsTransposeChain{source,  right->var_, handoff,   {vars.begin(), vars.end()},
                             indices, mat,         pack_index};
  }

  void ExtractRhsTranspose(const RhsTransposeChain& chain) {
    const auto* input = LookupTileValue(chain.source.get());
    if (!input) input = RegisterTileVar(chain.source, std::nullopt);
    INTERNAL_CHECK(input) << "Matched MX Right transpose must have a statically shaped source";
    const auto id = MakeOpId(chain.right->name_hint_, "move");
    const auto name = input->name;
    const auto& right = *RegisterTileVar(chain.right, id, {name});
    const auto& src = instance_.values.at(name);
    const auto config = [&](RhsTransposeRoute route, const char* notes) {
      const auto price = detail::PriceRhsTranspose(model_, src, right, route);
      OperatorConfig cfg{id, "tile.move", {src.current_layout}, right.current_layout, price.cycles, notes};
      cfg.required_source_input = 0;
      cfg.rhs_transpose = route;
      cfg.private_vec_bytes = price.private_vec_bytes;
      return cfg;
    };
    auto original = config(RhsTransposeRoute::VecTranspose, "Vec transpose before MX Right handoff");
    auto view = config(RhsTransposeRoute::MatView, "Mat transpose view before MX Right load");
    const auto declared_cost = original.op_cost_cycles;
    vec_storage_inputs_[id].insert(0);
    if (bindings_) {
      bindings_->rhs_transposes.emplace(
          id, LayoutWritebackBindings::RhsTranspose{chain.source, chain.intermediates, chain.mat});
    }
    const size_t index = instance_.operations.size();
    BindHandoffOperation(chain.handoff, id);
    rhs_handoffs_.push_back({index, chain.source.get(), chain.handoff, chain.begin, vec_position_ + 1});
    vec_memory_.rhs_transpose_lifetimes.emplace(
        index - vec_memory_.first_operation,
        VecMemoryRegion::RhsTransposeLifetime{chain.scratch_begin, chain.transpose});
    AddOperation(OperationNode{id,
                               "tile.move",
                               {name},
                               right.name,
                               InvocationCount(model_.expected_uses, loop_multiplier_),
                               {std::move(original), std::move(view)}},
                 {declared_cost});
  }

  void WalkRhsTransposeBlock(const SeqStmtsPtr& seq) {
    // Discover matches before extraction so each absorbed operation has a
    // single cost and allocation owner. Positions are assigned while walking.
    std::unordered_map<const Var*, size_t> definitions;
    std::vector<RhsTransposeChain> chains;
    std::unordered_map<size_t, size_t> members;
    for (size_t i = 0; i < seq->stmts_.size(); ++i) {
      const auto assign = As<AssignStmt>(seq->stmts_[i]);
      if (!assign) continue;
      if (mx_right_inputs_.count(assign->var_.get())) {
        if (auto chain = MatchRhsTranspose(seq, i, definitions);
            chain && !members.count(chain->pack_index) &&
            std::none_of(chain->definitions.begin(), chain->definitions.end(),
                         [&](size_t index) { return members.count(index) != 0; })) {
          for (const auto index : chain->definitions) members.emplace(index, chains.size());
          members.emplace(chain->pack_index, chains.size());
          members.emplace(i, chains.size());
          chains.push_back(std::move(*chain));
        }
      }
      definitions.emplace(assign->var_.get(), i);
    }
    for (size_t i = 0; i < seq->stmts_.size(); ++i) {
      const auto member = members.find(i);
      if (member == members.end()) {
        const auto& stmt = seq->stmts_[i];
        if (!chains.empty() && !As<AssignStmt>(stmt) && !transform_utils::GetCallFromStmt(stmt)) {
          rhs_fences_.push_back(++vec_position_);
        }
        WalkStmt(stmt);
        continue;
      }
      auto& chain = chains[member->second];
      if (i == chain.pack_index) {
        // Price and check Vec pressure at the original pack, even when the
        // operation also owns the adjacent load from Mat into Right.
        ExtractRhsTranspose(chain);
        continue;
      }
      if (chain.mat && i == chain.pack_index + 1) continue;
      // Retain the private Vec events for the physical route.
      const size_t position = ++vec_position_;
      if (chain.begin == 0) chain.begin = position;
      if (i == chain.definitions[Scratch]) chain.scratch_begin = position;
      if (i == chain.definitions[Transpose]) chain.transpose = position;
    }
  }

  void FinalizeRhsTransposes() {
    if (rhs_handoffs_.empty()) return;
    // Resolve aliases after visiting all writes, including writes through
    // projected or loop-carried descriptors. New scratch allocated after a
    // match starts cannot alias the already-live source.
    std::unordered_map<const Var*, size_t> allocations;
    for (const auto& [position, var] : rhs_fresh_allocations_) {
      auto& first = allocations.try_emplace(vec_storage_.Find(var), position).first->second;
      first = std::min(first, position);
    }
    std::unordered_map<const Var*, std::vector<size_t>> writes_by_root;
    std::vector<std::pair<size_t, size_t>> writes_by_birth;
    std::vector<size_t> unknown_writes;
    for (const auto& [position, var] : rhs_writes_) {
      const auto* root = vec_storage_.Find(var);
      writes_by_root[root].push_back(position);
      const auto birth = allocations.find(root);
      const auto projections = projected_vec_storage_.find(root);
      if (birth == allocations.end() ||
          (projections != projected_vec_storage_.end() && projections->second.unknown_source)) {
        unknown_writes.push_back(position);
      } else {
        writes_by_birth.emplace_back(birth->second, position);
      }
    }
    std::sort(rhs_fences_.begin(), rhs_fences_.end());
    std::sort(writes_by_birth.begin(), writes_by_birth.end());
    // Sweep starts in order. A write to storage that already existed at
    // the start, with no proof of disjointness, conservatively blocks motion.
    std::sort(rhs_handoffs_.begin(), rhs_handoffs_.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.begin < rhs.begin; });
    std::set<size_t> earlier_allocations_written;
    size_t next_write = 0;
    const auto has_event = [](const auto& events, size_t begin, size_t end) {
      const auto it = std::upper_bound(events.begin(), events.end(), begin);
      return it != events.end() && *it < end;
    };
    for (const auto& handoff : rhs_handoffs_) {
      while (next_write < writes_by_birth.size() && writes_by_birth[next_write].first <= handoff.begin) {
        earlier_allocations_written.insert(writes_by_birth[next_write++].second);
      }
      auto& op = instance_.operations[handoff.operation];
      const auto& input = instance_.values.at(op.inputs.front());
      const auto* root = vec_storage_.Find(handoff.source);
      const auto writes = writes_by_root.find(root);
      const auto earlier_write = earlier_allocations_written.upper_bound(handoff.begin);
      const auto source_projection = projected_vec_storage_.find(root);
      const bool proven_owned_source =
          allocations.count(root) &&
          (source_projection == projected_vec_storage_.end() || !source_projection->second.unknown_source);
      using Reason = VecToMatRejection;
      auto reason = Reason::None;
      if (input.has_mutated_vec_validity) {
        reason = Reason::SourceValidityChanged;
      } else if (input.is_strided_subview || input.is_vec_slice || !input.has_dense_vec_span) {
        reason = Reason::UnprovedSource;
      } else if (has_event(rhs_fences_, handoff.begin, handoff.pack)) {
        reason = Reason::EffectBoundary;
      } else if (has_event(unknown_writes, handoff.begin, handoff.pack) ||
                 (writes != writes_by_root.end() && has_event(writes->second, handoff.begin, handoff.pack)) ||
                 (!proven_owned_source && earlier_write != earlier_allocations_written.end() &&
                  *earlier_write < handoff.pack)) {
        reason = Reason::SourceMayAlias;
      }
      if (reason != Reason::None) {
        SetHandoffReason(handoff.handoff, reason);
        auto& configs = op.configs;
        configs.erase(
            std::remove_if(configs.begin(), configs.end(),
                           [](const auto& cfg) { return cfg.rhs_transpose == RhsTransposeRoute::MatView; }),
            configs.end());
      }
    }
  }

  void WalkStmt(const StmtPtr& stmt) {
    if (!stmt) return;
    if (auto as = As<AssignStmt>(stmt)) {
      const size_t previous_position = vec_position_;
      WalkAssignStmt(as);
      if (vec_position_ == previous_position && !AsVarLike(as->value_)) {
        RecordOtherVecUse(as->value_, ++vec_position_);
        const auto tile = As<TileType>(as->var_->GetType());
        if (tile && tile->GetMemorySpace().value_or(MemorySpace::Vec) == MemorySpace::Vec &&
            !LookupTileValue(as->var_.get())) {
          // Account for static Vec results even when the operation has no layout factor (e.g. tile.tri).
          if (const auto shape = StaticShape(tile->shape_)) {
            ValueNode node;
            node.shape = *shape;
            node.dtype = tile->dtype_;
            unmodeled_vec_vars_.emplace(as->var_.get(), unmodeled_vec_tiles_.size());
            node.name = as->var_->name_hint_;
            unmodeled_vec_tiles_.push_back({vec_position_, vec_position_,
                                            node.PhysicalVecByteSize(EffectiveTileLayout(tile)),
                                            InvocationCount(model_.expected_uses, loop_multiplier_),
                                            std::nullopt, vec_execution_domain_});
            ++vec_position_;  // A later modeled consumer can request a copy after this definition.
          }
        }
      }
    } else if (auto fs = As<ForStmt>(stmt)) {
      const auto trips = StaticForTripCount(fs, scalar_defs_);
      const bool enclosing_pipeline = pending_pipeline_lowering_;
      if (fs->kind_ == ForKind::Pipeline && fs->GetAttr<int>(kPipelineStagesAttr, 1) > 1) {
        // The slot planner can still change the PTO valid-column type.
        pending_pipeline_lowering_ = true;
      }
      WalkLoop(fs->iter_args_, fs->body_, fs->return_vars_, trips.value_or(1), !trips || *trips > 1);
      pending_pipeline_lowering_ = enclosing_pipeline;
      return;
    } else if (auto ws = As<WhileStmt>(stmt)) {
      const auto condition = As<ConstBool>(ws->condition_);
      const bool may_execute = !condition || condition->value_;
      WalkLoop(ws->iter_args_, ws->body_, ws->return_vars_, may_execute ? 1 : 0, may_execute);
      return;
    } else if (auto es = As<EvalStmt>(stmt)) {
      WalkEffect(es->expr_);
    } else if (auto rs = As<ReturnStmt>(stmt)) {
      for (const auto& val : rs->value_) WalkEffect(val);
    } else if (auto ifs = As<IfStmt>(stmt)) {
      WalkInVecExecutionDomain(ifs->then_body_->stmts_, ++next_vec_execution_domain_);
      if (ifs->HasElse()) WalkInVecExecutionDomain(ifs->else_body_->stmts_, ++next_vec_execution_domain_);
      for (size_t i = 0; i < ifs->return_vars_.size(); ++i) {
        const auto& rv = ifs->return_vars_[i];
        if (AsTensorTypeLike(rv->GetType())) continue;
        auto alias_branch = [&](const ControlFlowBodyPtr& branch) {
          if (i < branch->yield_values_.size()) {
            if (As<TupleType>(rv->GetType())) {
              vec_tuple_sources_[rv.get()].push_back(branch->yield_values_[i]);
            } else {
              AliasVecStorageExpression(rv, branch->yield_values_[i]);
            }
          }
        };
        alias_branch(ifs->then_body_);
        alias_branch(ifs->else_body_);
        const Var* tv = AsVarLike(ifs->then_body_->yield_values_[i]).get();
        const Var* ev = AsVarLike(ifs->else_body_->yield_values_[i]).get();
        auto it_t = (tv != nullptr) ? var_to_name_.find(tv) : var_to_name_.end();
        auto it_e = (ev != nullptr) ? var_to_name_.find(ev) : var_to_name_.end();
        const bool has_t = it_t != var_to_name_.end();
        const bool has_e = it_e != var_to_name_.end();
        if (has_t && has_e && it_t->second == it_e->second) {
          var_to_name_[rv.get()] = it_t->second;
          continue;
        }
        if (has_t && has_e) {
          const std::string then_name = it_t->second;
          const std::string else_name = it_e->second;
          const ValueNode* then_node_ptr = instance_.FindValue(then_name);
          const ValueNode* else_node_ptr = instance_.FindValue(else_name);
          if (then_node_ptr == nullptr || else_node_ptr == nullptr) {
            continue;
          }
          const ValueNode then_node = *then_node_ptr;
          const ValueNode else_node = *else_node_ptr;
          const std::string op_id = MakeOpId(rv->name_hint_, "if_join");
          const auto* r_node_ptr = RegisterTileVar(
              rv, op_id, {then_name, else_name}, then_node.is_strided_subview || else_node.is_strided_subview,
              then_node.is_vec_slice || else_node.is_vec_slice);
          if (r_node_ptr == nullptr) {
            continue;
          }
          RecordVecBacking(*r_node_ptr, then_node);
          RecordVecBacking(*r_node_ptr, else_node);
          ValueNode r_node = *r_node_ptr;
          std::vector<LayoutSpec> common;
          for (const auto& lay : then_node.admissible_layouts) {
            if (lay == LayoutSpec::RowBcastFlat()) continue;
            const bool in_else =
                std::find(else_node.admissible_layouts.begin(), else_node.admissible_layouts.end(), lay) !=
                else_node.admissible_layouts.end();
            const bool in_r = std::find(r_node.admissible_layouts.begin(), r_node.admissible_layouts.end(),
                                        lay) != r_node.admissible_layouts.end();
            if (in_else && in_r) {
              common.push_back(lay);
            }
          }
          std::vector<OperatorConfig> join_configs;
          if (!common.empty()) {
            r_node.admissible_layouts = common;
            instance_.AddValue(r_node);
            for (const auto& lay : common) {
              join_configs.push_back(OperatorConfig{op_id,
                                                    "control.if_join",
                                                    {lay, lay},
                                                    lay,
                                                    0.0,
                                                    "Conditional if_join (" + lay.ShortName() + ")"});
            }
          } else {
            ValueNode pinned_t = then_node;
            pinned_t.admissible_layouts = {then_node.current_layout};
            instance_.AddValue(std::move(pinned_t));
            ValueNode pinned_e = else_node;
            pinned_e.admissible_layouts = {else_node.current_layout};
            instance_.AddValue(std::move(pinned_e));
            r_node.admissible_layouts = {r_node.current_layout};
            instance_.AddValue(r_node);
            join_configs.push_back(OperatorConfig{op_id,
                                                  "control.if_join",
                                                  {then_node.current_layout, else_node.current_layout},
                                                  r_node.current_layout,
                                                  0.0,
                                                  "Conditional if_join (pinned baseline)"});
          }
          AddOperation(OperationNode{op_id,
                                     "control.if_join",
                                     {then_name, else_name},
                                     r_node.name,
                                     InvocationCount(model_.expected_uses, loop_multiplier_),
                                     std::move(join_configs)});
        } else if (has_t != has_e) {
          const std::string& tracked_name = has_t ? it_t->second : it_e->second;
          if (const ValueNode* tracked = instance_.FindValue(tracked_name)) {
            ValueNode pinned = *tracked;
            pinned.admissible_layouts = {tracked->current_layout};
            instance_.AddValue(std::move(pinned));
          }
        }
      }
      return;
    }
    if (const auto seq = As<SeqStmts>(stmt);
        seq && rhs_view_ && !pending_pipeline_lowering_ && !mx_right_inputs_.empty()) {
      WalkRhsTransposeBlock(seq);
      return;
    }
    for (const auto& child : IterChildStmts(stmt)) {
      WalkStmt(child);
    }
  }

  const LayoutCostModel& model_;
  const backend::Backend* backend_;
  const ProgramPtr& program_;
  const InputLayoutRoots& input_roots_;
  const OrchCallAnalysis& orch_;
  const LayoutExtractionPolicy& policy_;
  LayoutExtractionState& state_;
  LayoutProblemInstance& instance_;
  size_t next_value_suffix_ = 0;
  std::string tile_prefix_;
  int64_t loop_multiplier_;
  const GmNames& gm_names_;

  std::unordered_map<const Var*, std::string> var_to_name_;
  VarUnionFind vec_storage_;
  std::unordered_set<const Var*> vec_written_vars_;
  std::vector<ExprPtr> vec_validity_adjustments_;
  std::vector<std::pair<size_t, backend::VecLoopOp>> vec_loop_operations_;
  std::unordered_set<std::string> nonlocal_vec_handles_;
  bool pending_pipeline_lowering_ = false;
  std::unordered_map<const Var*, std::vector<ExprPtr>> vec_tuple_sources_;
  std::vector<std::pair<VarPtr, ExprPtr>> vec_projection_aliases_;
  std::unordered_set<const Var*> unresolved_vec_projections_;
  std::unordered_map<const Var*, ProjectedVecStorage> projected_vec_storage_;
  std::vector<ExprPtr> vec_written_projections_;
  std::vector<std::pair<ExprPtr, size_t>> vec_projected_reads_;
  std::unordered_set<const Var*> inline_vec_sources_;
  std::unordered_map<std::string, std::unordered_set<size_t>> vec_storage_inputs_;
  VecMemoryRegion vec_memory_{};
  std::unordered_map<const Var*, size_t> tile_reads_;
  std::unordered_map<const Var*, size_t> mx_quantizer_results_;
  const SplitFifoSlots* split_repack_sites_ = nullptr;
  const SplitFifoSlots* split_slots_ = nullptr;
  const NzRegisterProducerPlans* register_producers_ = nullptr;
  const scalar_offset_facts::ScalarOffsetFacts* insert_facts_ = nullptr;
  LayoutWritebackBindings* bindings_ = nullptr;
  std::vector<size_t> logical_transposes_;
  std::unordered_map<const Var*, MatFifoReaders> mat_fifo_readers_;
  const Var* configurable_c2v_ = nullptr;
  bool has_manual_flags_ = false;
  bool has_explicit_pipe_or_split_ = false;
  std::unordered_map<const Call*, size_t> handoff_diagnostic_indices_;
  bool can_plan_aiv_insert_ = false;
  bool can_plan_mixed_fifo_ = false;
  const backend::AscendLayoutSpec* rhs_view_ = nullptr;
  std::unordered_map<const Var*, std::vector<CallPtr>> mx_right_inputs_;
  std::vector<RhsHandoff> rhs_handoffs_;
  std::vector<RhsWriteEvent> rhs_writes_;
  std::vector<RhsWriteEvent> rhs_fresh_allocations_;
  std::vector<size_t> rhs_fences_;
  bool can_plan_split_gather_ = false;
  bool models_gather_adapter_ = false;
  std::vector<std::pair<size_t, CallPtr>> split_gathers_;
  VecFifoSourceFacts vec_fifo_source_facts_;
  PackedFifoSources packed_fifo_repack_sources_;
  size_t vec_execution_domain_ = 0;
  size_t next_vec_execution_domain_ = 0;
  std::unordered_map<std::string, size_t> vec_definition_domains_;
  std::unordered_map<const Call*, std::string> standalone_handoffs_;
  std::optional<size_t> vec_loop_scope_;
  std::vector<UnmodeledVecTile> unmodeled_vec_tiles_;
  std::unordered_map<const Var*, size_t> unmodeled_vec_vars_;
  std::unordered_map<std::string, size_t> vec_definitions_;
  std::unordered_map<std::string, size_t> vec_other_uses_;
  std::vector<std::pair<size_t, int64_t>> implicit_vec_scratch_;
  std::unordered_map<const Var*, size_t> register_allocation_positions_;
  size_t vec_position_ = 0;
  std::unordered_map<const Var*, ExprPtr> scalar_defs_;
  std::unordered_set<const Var*> vec_tmp_vars_;
  std::unordered_set<const Var*> vec_non_tmp_vars_;
  std::unordered_set<const Var*> vec_row_expand_add_vars_;
  std::unordered_set<const Var*> vec_non_row_expand_consumer_vars_;
  std::unordered_set<const Var*> vec_row_reduction_vars_;
  std::unordered_set<const Var*> vec_nz_eligible_vars_;
  NzFactContext nz_fact_ctx_;
};

// Bind every caller before its callee so shared helper formals see all incoming
// storage roots and their execution counts before their body is analyzed.
class OrchestrationCallees : public IRVisitor {
 public:
  std::set<std::string> names;

 private:
  void VisitExpr_(const CallPtr& op) override {
    if (auto callee = As<GlobalVar>(op->op_)) names.insert(callee->name_);
    IRVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const SubmitPtr& op) override {
    if (auto callee = As<GlobalVar>(op->op_)) names.insert(callee->name_);
    IRVisitor::VisitExpr_(op);
  }
};

bool HasLayout(const ValueNode& value, const LayoutSpec& layout) {
  return std::find(value.admissible_layouts.begin(), value.admissible_layouts.end(), layout) !=
         value.admissible_layouts.end();
}

bool CanUseHandoffConversion(const LayoutProblemInstance& instance, const OperatorConfig& config, size_t slot,
                             const ValueNode& value) {
  return config.vec_to_mat_source == slot &&
         instance.cost_model.GetVecConversionStorage(value, value.current_layout, config.input_layouts[slot])
             .has_value();
}

bool IsConfigInputRepresentable(const LayoutProblemInstance& instance, const OperatorConfig& config,
                                size_t slot, const ValueNode* value) {
  return value && (HasLayout(*value, config.input_layouts[slot]) ||
                   CanUseHandoffConversion(instance, config, slot, *value));
}

bool IsConfigRepresentable(const LayoutProblemInstance& instance, const OperationNode& op,
                           const OperatorConfig& config, const ValueNode& output) {
  if (config.input_layouts.size() != op.inputs.size() || !HasLayout(output, config.output_layout)) {
    return false;
  }
  for (size_t slot = 0; slot < op.inputs.size(); ++slot) {
    if (!IsConfigInputRepresentable(instance, config, slot, instance.FindValue(op.inputs[slot]))) {
      return false;
    }
  }
  return true;
}

// Maintain per-operand support counts. Removing a layout visits only the
// configs that require it, and retiring a config visits each of its slots once.
// Repeated uses of the same value remain separate incidences. The total work
// is proportional to the candidate/slot incidences and original value domains.
class LayoutSupportPruner {
 public:
  explicit LayoutSupportPruner(LayoutProblemInstance& instance) : instance_(instance) {
    values_.reserve(instance.values.size());
    for (const auto& name : instance.value_order) {
      auto& value = instance.values.at(name);
      ValueState state{value, {}, {}, value.admissible_layouts.size()};
      state.layouts.resize(value.admissible_layouts.size());
      for (size_t i = 0; i < value.admissible_layouts.size(); ++i) {
        state.indices.try_emplace(value.admissible_layouts[i], i);
      }
      values_.emplace(name, std::move(state));
    }
    operations_.resize(instance.operations.size());
    for (size_t i = 0; i < operations_.size(); ++i) IndexOperation(i);
  }

  detail::LayoutPruningWork Run(const std::unordered_set<std::string>& nz_ineligible,
                                const std::unordered_set<std::string>& dn_ineligible,
                                const std::unordered_set<std::string>& reshaped) {
    for (const auto& name : instance_.value_order) {
      auto& state = values_.at(name);
      const auto& value = state.value;
      for (const auto& [layout, index] : state.indices) {
        auto& entry = state.layouts[index];
        if (value.memory_space == MemorySpace::Vec && layout == LayoutSpec::FractalNZ()) {
          entry.check_support = true;
        } else if (value.memory_space == MemorySpace::DDR && state.layouts.size() > 1 &&
                   layout != value.current_layout) {
          entry.check_support =
              layout == LayoutSpec::NZ() || layout == LayoutSpec::ND() || layout == LayoutSpec::DN();
          const bool excluded =
              (layout == LayoutSpec::NZ() && (nz_ineligible.count(name) || reshaped.count(name))) ||
              (layout == LayoutSpec::DN() && (dn_ineligible.count(name) || reshaped.count(name))) ||
              ((layout == LayoutSpec::ND() || layout == LayoutSpec::DN()) && !state.incidences);
          if (excluded) QueueRemoval(state, index);
        }
        if (entry.check_support && entry.unsupported_slots) QueueRemoval(state, index);
      }
    }
    while (!gm_removals_.empty() || !dirty_ops_.empty() || !vec_removals_.empty()) {
      RemoveLayouts(gm_removals_);
      for (const auto index : dirty_ops_) DropInvalidCandidates(index);
      dirty_ops_.clear();
      RemoveLayouts(vec_removals_);
    }
    for (auto& [_, state] : values_) {
      if (state.remaining == state.layouts.size()) continue;
      std::vector<LayoutSpec> retained;
      for (size_t i = 0; i < state.layouts.size(); ++i) {
        if (!state.layouts[i].removed) retained.push_back(std::move(state.value.admissible_layouts[i]));
      }
      if (retained.empty()) retained.push_back(state.value.current_layout);
      state.value.admissible_layouts = std::move(retained);
    }
    for (size_t i = 0; i < operations_.size(); ++i) {
      auto& configs = instance_.operations[i].configs;
      const auto& candidates = operations_[i].candidates;
      auto retained = configs.begin();
      for (size_t k = 0; k < candidates.size(); ++k) {
        if (candidates[k].retained) {
          if (retained != configs.begin() + static_cast<std::ptrdiff_t>(k)) {
            *retained = std::move(configs[k]);
          }
          ++retained;
        }
      }
      configs.erase(retained, configs.end());
    }
    return work_;
  }

 private:
  struct CandidateRef {
    size_t operation;
    size_t config;
  };

  struct LayoutState {
    std::vector<CandidateRef> required_by;
    size_t unsupported_slots = 0;
    bool check_support = false;
    bool queued = false;
    bool removed = false;
  };

  struct ValueState {
    ValueNode& value;
    std::unordered_map<LayoutSpec, size_t, LayoutSpecHash> indices;
    std::vector<LayoutState> layouts;
    size_t remaining;
    size_t incidences = 0;
  };

  struct SlotState {
    ValueState* value;
    std::vector<size_t> supports;
  };

  struct CandidateState {
    bool representable = true;
    bool retained = true;
  };

  struct OperationState {
    std::vector<SlotState> slots;
    std::vector<CandidateState> candidates;
    std::vector<size_t> invalid;
    size_t viable = 0;
    bool queued = false;
  };

  using LayoutRef = std::pair<ValueState*, size_t>;

  void IndexOperation(size_t index) {
    const auto& op = instance_.operations[index];
    auto& state = operations_[index];
    auto add_slot = [&](const std::string& name) {
      auto found = values_.find(name);
      if (found == values_.end()) {
        state.slots.push_back({nullptr, {}});
      } else {
        auto& value = found->second;
        ++value.incidences;
        state.slots.push_back({&value, std::vector<size_t>(value.layouts.size())});
      }
    };
    for (const auto& input : op.inputs) add_slot(input);
    add_slot(op.output);
    state.candidates.resize(op.configs.size());
    state.viable = op.configs.size();
    for (size_t k = 0; k < op.configs.size(); ++k) {
      ++work_.candidate_checks;
      const auto& cfg = op.configs[k];
      const auto* output = instance_.FindValue(op.output);
      if (!output || !IsConfigRepresentable(instance_, op, cfg, *output)) RejectCandidate(index, k);
      if (cfg.input_layouts.size() != op.inputs.size()) continue;
      for (size_t slot = 0; slot < state.slots.size(); ++slot) {
        ++work_.candidate_slots;
        auto& incidence = state.slots[slot];
        if (!incidence.value) continue;
        const bool is_output = slot == op.inputs.size();
        const auto& demanded = is_output ? cfg.output_layout : cfg.input_layouts[slot];
        auto layout = incidence.value->indices.find(demanded);
        if (layout == incidence.value->indices.end()) continue;
        ++incidence.supports[layout->second];
        if (is_output || !CanUseHandoffConversion(instance_, cfg, slot, incidence.value->value)) {
          incidence.value->layouts[layout->second].required_by.push_back({index, k});
        }
      }
    }
    for (auto& incidence : state.slots) {
      for (size_t i = 0; i < incidence.supports.size(); ++i) {
        if (!incidence.supports[i]) ++incidence.value->layouts[i].unsupported_slots;
      }
    }
  }

  void RejectCandidate(size_t operation, size_t config) {
    auto& state = operations_[operation];
    auto& candidate = state.candidates[config];
    if (!candidate.representable) return;
    candidate.representable = false;
    ++work_.invalidations;
    --state.viable;
    state.invalid.push_back(config);
    if (!state.queued) {
      state.queued = true;
      dirty_ops_.push_back(operation);
    }
  }

  void DropInvalidCandidates(size_t index) {
    auto& state = operations_[index];
    state.queued = false;
    if (!state.viable) return;  // Keep the previous catalog for sanitation.
    const auto& op = instance_.operations[index];
    for (const size_t k : state.invalid) {
      state.candidates[k].retained = false;
      const auto& cfg = op.configs[k];
      if (cfg.input_layouts.size() != op.inputs.size()) continue;
      for (size_t slot = 0; slot < state.slots.size(); ++slot) {
        ++work_.retired_candidate_slots;
        auto& incidence = state.slots[slot];
        if (!incidence.value) continue;
        const auto& demanded = slot == op.inputs.size() ? cfg.output_layout : cfg.input_layouts[slot];
        auto layout = incidence.value->indices.find(demanded);
        if (layout == incidence.value->indices.end()) continue;
        if (--incidence.supports[layout->second] != 0) continue;
        auto& entry = incidence.value->layouts[layout->second];
        ++entry.unsupported_slots;
        if (entry.check_support) QueueRemoval(*incidence.value, layout->second);
      }
    }
    state.invalid.clear();
  }

  void QueueRemoval(ValueState& value, size_t layout) {
    auto& entry = value.layouts[layout];
    if (entry.queued) return;
    entry.queued = true;
    auto& work = value.value.memory_space == MemorySpace::DDR ? gm_removals_ : vec_removals_;
    work.emplace_back(&value, layout);
  }

  void RemoveLayouts(std::vector<LayoutRef>& work) {
    for (const auto& [value, index] : work) {
      auto& entry = value->layouts[index];
      if (value->remaining == 1 && value->value.admissible_layouts[index] == value->value.current_layout)
        continue;
      entry.removed = true;
      --value->remaining;
      for (const auto& reference : entry.required_by) {
        ++work_.invalidated_layout_edges;
        RejectCandidate(reference.operation, reference.config);
      }
    }
    work.clear();
  }

  LayoutProblemInstance& instance_;
  std::unordered_map<std::string, ValueState> values_;
  std::vector<OperationState> operations_;
  std::vector<LayoutRef> gm_removals_;
  std::vector<LayoutRef> vec_removals_;
  std::vector<size_t> dirty_ops_;
  detail::LayoutPruningWork work_;
};

void SanitizeInstanceInvariants(LayoutProblemInstance& instance,
                                const std::vector<LayoutCostModel::LoadPrice>& declared_prices) {
  INTERNAL_CHECK(declared_prices.size() == instance.operations.size());
  for (const auto& val_name : instance.value_order) {
    auto& val = instance.values.at(val_name);
    std::vector<LayoutSpec> dedup;
    dedup.reserve(val.admissible_layouts.size() + 1);
    for (const auto& lay : val.admissible_layouts) {
      if (std::find(dedup.begin(), dedup.end(), lay) == dedup.end()) {
        dedup.push_back(lay);
      }
    }
    if (std::find(dedup.begin(), dedup.end(), val.current_layout) == dedup.end()) {
      dedup.insert(dedup.begin(), val.current_layout);
    }
    val.admissible_layouts = std::move(dedup);
  }

  for (size_t i = 0; i < instance.operations.size(); ++i) {
    auto& op = instance.operations[i];
    const ValueNode* out_node = instance.FindValue(op.output);
    if (out_node == nullptr) {
      continue;
    }
    std::vector<OperatorConfig> valid_cfgs;
    valid_cfgs.reserve(op.configs.size());
    for (const auto& cfg : op.configs) {
      if (IsConfigRepresentable(instance, op, cfg, *out_node)) valid_cfgs.push_back(cfg);
    }
    if (valid_cfgs.empty()) {
      // The declared layout is a conservative fallback and does not identify
      // one of the native implementations whose prices were enumerated.
      std::vector<LayoutSpec> baseline_ins;
      baseline_ins.reserve(op.inputs.size());
      for (const auto& inp_name : op.inputs) {
        const ValueNode* in_node = instance.FindValue(inp_name);
        baseline_ins.push_back(in_node != nullptr ? in_node->current_layout : LayoutSpec::RowMajorFlat());
      }
      OperatorConfig fallback{op.op_id,
                              op.op_name,
                              std::move(baseline_ins),
                              out_node->current_layout,
                              0.0,
                              "Sanitized baseline (" + op.op_name + ")"};
      const auto handoff = std::find_if(op.configs.begin(), op.configs.end(),
                                        [](const auto& cfg) { return cfg.vec_to_mat_source.has_value(); });
      if (handoff != op.configs.end()) {
        // The ordinary backend route may still materialize a copy. Charge
        // its actual transport and scratch, independent of the discarded price.
        const auto slot = *handoff->vec_to_mat_source;
        const auto& source = instance.values.at(op.inputs.at(slot));
        const auto price = detail::PriceFallbackHandoff(instance.cost_model, source, *out_node,
                                                        FallbackHandoffKindFor(op, slot));
        fallback.op_cost_cycles = price.cycles;
        fallback.private_vec_bytes = price.packed_bytes;
      } else {
        const auto price = declared_prices.at(i);
        fallback.op_cost_cycles = price.cycles;
        fallback.issue_cycles = price.issue_cycles;
      }
      valid_cfgs.push_back(std::move(fallback));
    }
    op.configs = std::move(valid_cfgs);
  }
}

void FinalizeNativeFifoWriters(LayoutProblemInstance& instance,
                               const std::vector<NativeFifoWriter>& native_fifo_writers) {
  if (native_fifo_writers.empty()) return;
  std::unordered_map<std::string, OperationNode*> ops;
  for (auto& op : instance.operations) ops.emplace(op.op_id, &op);
  std::unordered_map<std::string, std::vector<OperationNode*>> readers;
  for (const auto& writer : native_fifo_writers) {
    auto* reader = ops.at(writer.reader_id);
    const auto slot = std::find_if(reader->configs.begin(), reader->configs.end(),
                                   [](const auto& cfg) { return cfg.vec_to_mat_source.has_value(); });
    if (slot != reader->configs.end()) readers[reader->inputs.at(*slot->vec_to_mat_source)].push_back(reader);
  }
  const auto flat = LayoutSpec::RowMajorFlat();
  for (const auto& writer : native_fifo_writers) {
    auto& reader = *ops.at(writer.reader_id);
    const auto handoff = std::find_if(reader.configs.begin(), reader.configs.end(),
                                      [](const auto& cfg) { return cfg.vec_to_mat_source.has_value(); });
    if (handoff == reader.configs.end()) continue;
    const auto& name = reader.inputs.at(*handoff->vec_to_mat_source);
    auto node = readers.extract(name);
    if (node.empty()) continue;
    const auto& group = node.mapped();
    auto& value = instance.values.at(name);
    auto& producer = *ops.at(*value.producer_op_id);
    const auto native = std::find_if(producer.configs.begin(), producer.configs.end(), [&](const auto& cfg) {
      return cfg.output_layout == flat && std::all_of(cfg.input_layouts.begin(), cfg.input_layouts.end(),
                                                      [&](const auto& input) { return input == flat; });
    });
    const auto& recipe = std::get<NativeTileRecipe>(writer.plan->recipe);
    const bool compatible = native != producer.configs.end() &&
                            group.size() == std::max(size_t{1}, writer.plan->shared_readers) &&
                            !value.has_mutable_vec_backing && !value.has_mutated_vec_validity &&
                            std::all_of(group.begin(), group.end(), [&](const auto* peer) {
                              return producer.invocations == peer->invocations;
                            });
    std::vector<LayoutSpec> supported;
    if (compatible) {
      const auto base = *native;
      for (const auto& tile : {writer.plan->nz_type, writer.plan->padded_type}) {
        if (!tile) continue;
        const auto pitch = EffectiveTileLayout(tile);
        if (!std::all_of(group.begin(), group.end(), [&](const auto* peer) {
              return std::any_of(peer->configs.begin(), peer->configs.end(), [&](const auto& cfg) {
                return cfg.direct_nz_write && cfg.RequiredSourceLayout() == pitch;
              });
            }))
          continue;
        auto direct = base;
        direct.output_layout = pitch;
        direct.op_cost_cycles = EstimateNzTileProducerCost(instance.cost_model, recipe.tile_producer, *tile);
        direct.issue_cycles = 0;
        direct.notes = "Native NZ register producer " + pitch.ShortName();
        producer.configs.push_back(std::move(direct));
        if (std::find(value.admissible_layouts.begin(), value.admissible_layouts.end(), pitch) ==
            value.admissible_layouts.end())
          value.admissible_layouts.push_back(pitch);
        supported.push_back(pitch);
      }
    }
    for (auto* peer : group) {
      auto& configs = peer->configs;
      configs.erase(std::remove_if(configs.begin(), configs.end(),
                                   [&](const auto& cfg) {
                                     return cfg.direct_nz_write &&
                                            std::find(supported.begin(), supported.end(),
                                                      *cfg.RequiredSourceLayout()) == supported.end();
                                   }),
                    configs.end());
      CHECK(!configs.empty()) << "No representable Vec-to-Mat configuration for '" << name << "'";
      for (auto& cfg : configs) {
        if (!cfg.direct_nz_write) continue;
        const auto physical = cfg.PhysicalHandoffLayout();
        INTERNAL_CHECK(cfg.RequiredSourceLayout() == physical)
            << "Native FIFO reader and producer must use the same NZ pitch";
        cfg.input_layouts.at(*cfg.vec_to_mat_source) = physical;
      }
    }
  }
}

void FinalizeOperationPrices(LayoutProblemInstance& instance,
                             const std::vector<LayoutCostModel::LoadPrice>& declared_prices,
                             const std::vector<NativeFifoWriter>& native_fifo_writers) {
  SanitizeInstanceInvariants(instance, declared_prices);
  FinalizeNativeFifoWriters(instance, native_fifo_writers);
  detail::PricePrivateVecAdapters(instance);
  for (const auto& op : instance.operations) {
    for (const auto& cfg : op.configs) {
      CHECK(std::isfinite(cfg.op_cost_cycles) && std::isfinite(cfg.issue_cycles) && cfg.issue_cycles >= 0.0 &&
            cfg.issue_cycles <= cfg.op_cost_cycles)
          << "Invalid modeled price for '" << op.op_id << "': " << cfg.op_cost_cycles << " cycles including "
          << cfg.issue_cycles << " issue cycles";
    }
  }
}

// Bind loader permissions at the public entry. All downstream decisions use the
// canonical storage keys propagated through call sites and proven aliases.

InputLayoutRoots ResolveInputLayoutRoots(const ProgramPtr& program, const OrchCallAnalysis& orch,
                                         bool allow_unrestricted_external_relayout,
                                         const std::unordered_set<std::string>& requested,
                                         const std::unordered_set<std::string>& reusable_names) {
  if (requested.empty()) return {{}, reusable_names, {}, {}, {}, {}};
  if (allow_unrestricted_external_relayout) {
    throw ValueError("Named NZ inputs cannot be combined with unrestricted external relayout");
  }
  FunctionPtr entry;
  for (const auto& [_, fn] : program->functions_) {
    if (fn->level_ != Level::HOST || fn->role_ != Role::Orchestrator || orch.call_counts.count(fn->name_)) {
      continue;
    }
    if (entry) throw ValueError("Named NZ inputs require a unique HOST entry function");
    entry = fn;
  }
  const bool host_entry = entry != nullptr;
  for (const auto& [_, fn] : program->functions_) {
    if (host_entry) break;
    if (program->functions_.size() == 1 ||
        (fn->func_type_ == FunctionType::Orchestration && !orch.call_counts.count(fn->name_))) {
      if (entry) throw ValueError("Named NZ inputs require a unique entry function");
      entry = fn;
    }
  }
  if (!entry) throw ValueError("Named NZ inputs require an entry function");
  InputLayoutRoots roots;
  if (host_entry) roots.host_entry = entry->name_;
  auto missing = requested;
  for (size_t i = 0; i < entry->params_.size(); ++i) {
    const auto& param = entry->params_[i];
    const auto name = CleanName(param->name_hint_);
    const auto root = orch.gm_names.find(param.get());
    if (root != orch.gm_names.end() && reusable_names.count(name)) roots.reusable.insert(root->second);
    if (!requested.count(name)) continue;
    const auto tensor = AsTensorTypeLike(param->GetType());
    if (host_entry && tensor && tensor->dtype_.IsPackedFp4()) {
      throw ValueError("Named NZ input '" + name + "' cannot select a layout for a packed FP4 bank");
    }
    if (!tensor || entry->param_directions_[i] != ParamDirection::In || root == orch.gm_names.end() ||
        orch.external_outputs.count(root->second) || (host_entry && !HasDenseLogicalInputLayout(tensor)) ||
        (tensor->tensor_view_ &&
         (tensor->tensor_view_->layout != TensorLayout::ND || !HasImplicitOrDenseNdStrides(*tensor) ||
          !tensor->tensor_view_->valid_shape.empty() || tensor->tensor_view_->pad != PadValue::null))) {
      throw ValueError("Named NZ input '" + name + "' must be a read-only logical ND entry tensor");
    }
    if (!missing.erase(name)) throw ValueError("Ambiguous NZ entry input '" + name + "'");
    roots.nz.insert(root->second);
    if (host_entry) {
      roots.host_inputs.emplace(root->second, tensor);
      roots.host_slots.emplace(i, root->second);
    } else if (HasDenseLogicalInputLayout(tensor)) {
      const auto shape = StaticShape(tensor->shape_);
      if (shape && IsAlignedSingletonMatrixShape(*shape, tensor->dtype_))
        roots.singleton_matrices.insert(root->second);
    }
  }
  if (!missing.empty()) throw ValueError("Unknown NZ entry input '" + *missing.begin() + "'");
  return roots;
}

}  // namespace

LayoutSpec EffectiveTileLayout(const TileTypePtr& tile_type) {
  const auto space = tile_type->memory_space_;
  if (space == MemorySpace::LeftScale || space == MemorySpace::RightScale) {
    const auto view = tile_view_semantics::GetEffectiveTileView(*tile_type);
    return LayoutSpec::Tile(view.blayout, view.slayout, static_cast<int32_t>(view.fractal));
  }
  if (tile_type->tile_view_.has_value()) {
    const TileView& view = *tile_type->tile_view_;
    if ((space == MemorySpace::Mat || space == MemorySpace::Left) && view.slayout == TileLayout::none_box) {
      return LayoutSpec::FractalNZ();
    }
    if (space == MemorySpace::Right && view.slayout == TileLayout::none_box) {
      return LayoutSpec::FractalZN();
    }
    auto layout = LayoutSpec::Tile(view.blayout, view.slayout, static_cast<int32_t>(view.fractal));
    if (space == MemorySpace::Vec && view.compact == CompactMode::row_plus_one) layout.compact = view.compact;
    return layout;
  }
  if (space == MemorySpace::Mat || space == MemorySpace::Left) {
    return LayoutSpec::FractalNZ();
  }
  if (space == MemorySpace::Right) {
    return LayoutSpec::FractalZN();
  }
  if (space == MemorySpace::Acc) {
    return LayoutSpec::FractalAccNZ();
  }
  const TileLayout implicit = tile_view_semantics::InferImplicitTileLayoutFromShape(tile_type->shape_);
  return (implicit == TileLayout::col_major) ? LayoutSpec::ColMajorFlat() : LayoutSpec::RowMajorFlat();
}

namespace {

OrchCallAnalysis AnalyzeOrchestration(const ProgramPtr& program, bool track_named_inputs,
                                      std::optional<int64_t> host_world_size) {
  return_lineage::ScopedTraceCache trace_cache;
  const auto definitions = MakeGmDefinitionNames(program);
  std::map<std::string, FunctionPtr> orchestration;
  std::vector<FunctionPtr> top_orch;
  std::vector<FunctionPtr> sub_orch;
  std::vector<FunctionPtr> incore;
  for (const auto& [_, func] : program->functions_) {
    if (IsInCoreType(func->func_type_)) {
      incore.push_back(func);
      continue;
    }
    orchestration.emplace(func->name_, func);
    if (!track_named_inputs) {
      auto& functions = func->func_type_ == FunctionType::Orchestration ? top_orch : sub_orch;
      functions.push_back(func);
    }
  }

  std::map<std::string, std::set<std::string>> callees;
  std::unordered_map<std::string, size_t> pending_callers;
  for (const auto& [name, fn] : orchestration) {
    OrchestrationCallees collector;
    if (fn->body_) collector.VisitStmt(fn->body_);
    for (const auto& callee : collector.names) {
      if (!orchestration.count(callee)) continue;
      callees[name].insert(callee);
      ++pending_callers[callee];
    }
  }
  std::unordered_map<std::string, size_t> baseline_order;
  if (!track_named_inputs) {
    // Retain the baseline ordering between ready functions. Every caller must
    // still be walked before its callee so scalar facts cover all bindings.
    OrchAnalyzer top_analyzer(program, definitions);
    for (const auto& fn : top_orch) top_analyzer.Walk(fn);
    const auto top = std::move(top_analyzer).Result();
    auto order = [&](const FunctionPtr& fn) {
      const auto it = top.call_order.find(fn->name_);
      return it != top.call_order.end() ? it->second : std::numeric_limits<size_t>::max();
    };
    std::sort(sub_orch.begin(), sub_orch.end(),
              [&](const auto& a, const auto& b) { return order(a) < order(b); });
    for (const auto& fn : top_orch) baseline_order.emplace(fn->name_, baseline_order.size());
    for (const auto& fn : sub_orch) baseline_order.emplace(fn->name_, baseline_order.size());
  }

  std::set<std::pair<size_t, std::string>> ready;
  std::vector<std::string> caller_first_order;
  caller_first_order.reserve(orchestration.size());
  size_t next_ready = 0;
  const auto enqueue = [&](const std::string& name) {
    ready.emplace(track_named_inputs ? next_ready++ : baseline_order.at(name), name);
  };
  for (const auto& [name, _] : orchestration) {
    if (!pending_callers.count(name)) enqueue(name);
  }
  OrchAnalyzer analyzer(program, definitions, track_named_inputs, host_world_size);
  while (!ready.empty()) {
    auto name = ready.begin()->second;
    ready.erase(ready.begin());
    caller_first_order.push_back(name);
    analyzer.Walk(orchestration.at(name));
    auto children = callees.find(name);
    if (children == callees.end()) continue;
    for (const auto& callee : children->second) {
      if (--pending_callers.at(callee) == 0) enqueue(callee);
    }
  }
  INTERNAL_CHECK(caller_first_order.size() == orchestration.size())
      << "AutoLayout requires acyclic function calls";
  auto analysis = std::move(analyzer).Result();
  analysis.caller_first_order = std::move(caller_first_order);
  const std::vector<std::optional<std::string>> empty;
  auto register_local_buffers = [&](const FunctionPtr& func, const GmNames& names) {
    auto walk = [&](auto& self, const StmtPtr& stmt) -> void {
      if (auto as = As<AssignStmt>(stmt)) {
        if (auto call = As<Call>(as->value_); call && IsOp(call, "tensor.create")) {
          analysis.internal_buffers.insert(names.at(as->var_.get()));
        }
      }
      for (const auto& child : IterChildStmts(stmt)) self(self, child);
    };
    walk(walk, func->body_);
  };
  for (const auto& fn : incore) {
    auto sites = analysis.call_sites.find(fn->name_);
    if (sites != analysis.call_sites.end() && !sites->second.empty()) {
      for (size_t i = 0; i < sites->second.size(); ++i) {
        auto& site = sites->second[i];
        std::string scope = sites->second.size() > 1 ? ".site." + std::to_string(i) : "";
        GmBindings bindings(program, fn, definitions, site.arg_names, scope);
        bindings.PinLayouts(analysis, track_named_inputs);
        site.gm_names = bindings.Names();
        register_local_buffers(fn, site.gm_names);
      }
      const auto& names = sites->second.front().gm_names;
      analysis.gm_names.insert(names.begin(), names.end());
    } else {
      GmBindings bindings(program, fn, definitions, empty);
      bindings.PinLayouts(analysis, track_named_inputs);
      const auto& names = bindings.Names();
      analysis.gm_names.insert(names.begin(), names.end());
      register_local_buffers(fn, names);
      bindings.RecordReturnedStorage(fn->body_, analysis.external_outputs);
      for (size_t i = 0; i < fn->params_.size(); ++i) {
        if (fn->param_directions_[i] != ParamDirection::In) {
          auto key = names.find(fn->params_[i].get());
          if (key != names.end()) analysis.external_outputs.insert(key->second);
        }
      }
    }
  }
  return analysis;
}

}  // namespace

detail::LayoutPruningWork detail::PruneLayoutSupport(LayoutProblemInstance& instance,
                                                     const std::unordered_set<std::string>& nz_ineligible,
                                                     const std::unordered_set<std::string>& dn_ineligible,
                                                     const std::unordered_set<std::string>& reshaped) {
  return LayoutSupportPruner(instance).Run(nz_ineligible, dn_ineligible, reshaped);
}

void detail::PricePrivateVecAdapters(LayoutProblemInstance& instance) {
  for (auto& op : instance.operations) {
    for (auto& cfg : op.configs) {
      if (cfg.local_vec_load_layout) {
        cfg.op_cost_cycles +=
            instance.cost_model.EstimateVecAdapterCost(instance.values.at(op.output), cfg.output_layout);
      }
      for (const auto& [slot, target] : cfg.local_vec_conversions) {
        cfg.op_cost_cycles +=
            instance.cost_model.EstimateVecAdapterCost(instance.values.at(op.inputs.at(slot)), target);
      }
    }
  }
}

bool detail::IsDenseSingletonMatrixView(const CallPtr& call) {
  if (!IsOp(call, "tensor.view") || call->args_.size() != 2 || !AsVarLike(call->args_[0])) return false;
  const auto source = As<TensorType>(call->args_[0]->GetType());
  const auto result = As<TensorType>(call->GetType());
  if (!HasDenseLogicalInputLayout(source) || !HasDenseLogicalInputLayout(result) ||
      TensorTypeLayout(source) != TensorLayout::ND || TensorTypeLayout(result) != TensorLayout::ND ||
      source->dtype_ != result->dtype_ || source->memref_ != result->memref_)
    return false;
  const auto shape = StaticShape(source->shape_);
  const auto projected = StaticShape(result->shape_);
  const auto requested = As<MakeTuple>(call->args_[1]);
  return shape && projected && projected->size() == 2 && requested &&
         IsAlignedSingletonMatrixShape(*shape, source->dtype_) &&
         std::equal(projected->begin(), projected->end(), shape->end() - 2) &&
         StaticShape(requested->elements_) == projected;
}

OrchCallAnalysis AnalyzeOrchestration(const ProgramPtr& program) {
  return AnalyzeOrchestration(program, false, std::nullopt);
}

LayoutProblemInstance ExtractLayoutInstance(const ProgramPtr& program, const LayoutCostModel& cost_model,
                                            const std::unordered_set<std::string>& reusable_tensors,
                                            const std::unordered_set<std::string>& nz_inputs) {
  return ExtractLayoutInstance(program, cost_model, reusable_tensors, nz_inputs, nullptr);
}

LayoutProblemInstance ExtractLayoutInstance(const ProgramPtr& program, const LayoutCostModel& cost_model,
                                            const std::unordered_set<std::string>& reusable_tensors,
                                            const std::unordered_set<std::string>& nz_inputs,
                                            const LayoutExtractionPolicy& policy) {
  return ExtractLayoutInstance(program, cost_model, reusable_tensors, nz_inputs, nullptr, policy);
}

LayoutProblemInstance ExtractLayoutInstance(const ProgramPtr& input, const LayoutCostModel& cost_model,
                                            const std::unordered_set<std::string>& reusable_tensors,
                                            const std::unordered_set<std::string>& nz_inputs,
                                            LayoutWritebackBindings* bindings,
                                            const LayoutExtractionPolicy& policy) {
  return_lineage::ScopedTraceCache trace_cache;
  cost_model.ValidateUseHorizon();
  ValidateExtractionPolicy(policy);
  auto program = tensor_view_semantics::RestoreLegacyBlockedNzViews(input);
  if (bindings) {
    bindings->program = program;
    bindings->sites.clear();
    bindings->host_input_roots.clear();
    bindings->host_input_entry.clear();
    bindings->nz_register_producers.clear();
    bindings->rhs_transposes.clear();
    bindings->vec_to_mat_diagnostics.clear();
  }
  LayoutCostModel resolved_model = cost_model;
  if (resolved_model.GetBackend() == nullptr) {
    if (const auto* target = GetConfiguredBackend()) resolved_model.SetBackend(*target);
  }
  const auto* be = resolved_model.GetBackend();
  if (bindings) bindings->backend = be;
  SplitFifoSlots repack_sites;
  SplitFifoSlots split_slots;
  NzRegisterProducerPlans register_producers;
  if (be && resolved_model.SupportsAnyVecToMat()) {
    if (resolved_model.SupportsVecToMat(backend::VecToMatTransfer::SplitFifo)) {
      split_slots = FindSplitFifoSlots(program);
    }
    register_producers = FindNzRegisterProducers(program, be->RequireExtension<backend::AscendLayoutSpec>(),
                                                 split_slots, &repack_sites);
  }

  LayoutProblemInstance instance;
  instance.cost_model = resolved_model;
  instance.forbid_unmaterializable_gm_conversions = true;
  LayoutExtractionState state{instance, {}, {}, {}};

  std::vector<FunctionPtr> incore_funcs;
  std::vector<FunctionPtr> non_incore_funcs;
  for (const auto& [gv, func] : program->functions_) {
    if (IsInCoreType(func->func_type_)) {
      incore_funcs.push_back(func);
    } else {
      non_incore_funcs.push_back(func);
    }
  }

  const bool has_host = std::any_of(program->functions_.begin(), program->functions_.end(),
                                    [](const auto& fn) { return fn.second->level_ == Level::HOST; });
  const bool track_host_inputs = has_host && !nz_inputs.empty();
  auto orch = AnalyzeOrchestration(program, track_host_inputs,
                                   track_host_inputs ? policy.host_world_size : std::nullopt);
  const auto input_roots = ResolveInputLayoutRoots(
      program, orch, policy.allow_external_input_relayout || resolved_model.allow_external_output_relayout,
      nz_inputs, reusable_tensors);
  if (!non_incore_funcs.empty()) {
    std::stable_sort(
        incore_funcs.begin(), incore_funcs.end(), [&](const FunctionPtr& a, const FunctionPtr& b) {
          auto it_a = orch.call_order.find(a->name_);
          auto it_b = orch.call_order.find(b->name_);
          const size_t oa = it_a != orch.call_order.end() ? it_a->second : std::numeric_limits<size_t>::max();
          const size_t ob = it_b != orch.call_order.end() ? it_b->second : std::numeric_limits<size_t>::max();
          return oa < ob;
        });
  }

  auto merge_eligibility = [&](FuncGmIneligible inelig) {
    orch.nz_ineligible_names.merge(inelig.nz);
    orch.dn_ineligible_names.merge(inelig.dn);
    orch.written_storage.merge(inelig.written);
    orch.nz_restrictions.merge(inelig.nz_restrictions);
  };
  auto check_host_matrix_formals = [&](const FunctionPtr& func, const GmNames& names) {
    if (input_roots.host_inputs.empty()) return;
    for (const auto& param : func->params_) {
      const auto name = names.find(param.get());
      if (name == names.end() || !input_roots.host_inputs.count(name->second)) continue;
      const auto tensor = As<TensorType>(param->GetType());
      if (!tensor || tensor->shape_.size() != 2) {
        orch.nz_restrictions.try_emplace(name->second,
                                         "kernel '" + func->name_ + "' does not receive one complete matrix");
      }
    }
  };
  for (const auto& func : incore_funcs) {
    auto sites_it = orch.call_sites.find(func->name_);
    if (sites_it != orch.call_sites.end() && !sites_it->second.empty()) {
      for (const auto& site : sites_it->second) {
        check_host_matrix_formals(func, site.gm_names);
        merge_eligibility(CollectFuncGmIneligible(func, resolved_model, site.gm_names, orch.param_steps,
                                                  track_host_inputs, input_roots.singleton_matrices));
        auto exp_gm = CollectFuncExpandsGmNames(func, site.gm_names);
        orch.nz_ineligible_names.insert(exp_gm.begin(), exp_gm.end());
        orch.reshaped_names.insert(exp_gm.begin(), exp_gm.end());
      }
    } else {
      check_host_matrix_formals(func, orch.gm_names);
      merge_eligibility(CollectFuncGmIneligible(func, resolved_model, orch.gm_names, orch.param_steps,
                                                track_host_inputs, input_roots.singleton_matrices));
      auto exp_gm = CollectFuncExpandsGmNames(func, orch.gm_names);
      orch.nz_ineligible_names.insert(exp_gm.begin(), exp_gm.end());
      orch.reshaped_names.insert(exp_gm.begin(), exp_gm.end());
    }
  }

  for (const auto& name : input_roots.nz) {
    if (orch.written_storage.count(name)) {
      // An entry can retain its input signature even when a callee writes through a view.
      // HOST reports unsupported offers through its layout proof instead.
      if (input_roots.host_entry.empty()) {
        throw ValueError("Named NZ input '" + name + "' must be a read-only logical ND entry tensor");
      }
      orch.nz_restrictions.try_emplace(name, "storage is written through an alias or mutable parameter");
    }
    if (orch.nz_restrictions.count(name)) {
      orch.nz_ineligible_names.insert(name);
    }
  }

  const bool multi_incore = incore_funcs.size() > 1;
  std::optional<scalar_offset_facts::ScalarOffsetFactStore> insert_fact_store;
  scalar_offset_facts::ScalarOffsetFacts insert_facts;
  if (resolved_model.SupportsVecToMat(backend::VecToMatTransfer::AivInsert) &&
      std::any_of(incore_funcs.begin(), incore_funcs.end(),
                  [](const FunctionPtr& fn) { return fn->func_type_ == FunctionType::AIV; })) {
    insert_fact_store.emplace(program);
    insert_facts = insert_fact_store->Facts();
  }

  for (const auto& func : incore_funcs) {
    auto sites_it = orch.call_sites.find(func->name_);
    if (sites_it != orch.call_sites.end() && sites_it->second.size() > 1) {
      for (size_t site_idx = 0; site_idx < sites_it->second.size(); ++site_idx) {
        const auto& site = sites_it->second[site_idx];
        const std::string prefix = detail::TileLayoutPrefix(program, func->name_, multi_incore, site_idx);
        PostInferInstanceExtractor ext(program, input_roots, orch, policy, state, prefix, site.multiplicity,
                                       site.gm_names);
        ext.Extract(func, bindings, insert_facts);
      }
      continue;
    }

    const std::string prefix = detail::TileLayoutPrefix(program, func->name_, multi_incore);
    auto cnt_it = orch.call_counts.find(func->name_);
    const int64_t call_mult = (cnt_it != orch.call_counts.end()) ? cnt_it->second : 1;
    PostInferInstanceExtractor ext(program, input_roots, orch, policy, state, prefix, call_mult,
                                   orch.gm_names);
    // Specializations cannot share a VF if their caller allocations choose
    // different physical orders. Restrict direct producers to a single site.
    ext.Extract(func, bindings, insert_facts, &register_producers, &repack_sites, &split_slots);
  }

  for (const auto& [name, _] : input_roots.host_inputs) {
    if (!state.consumed_values.count(name)) {
      orch.nz_ineligible_names.insert(name);
      orch.nz_restrictions.try_emplace(name, "no modeled device load uses this storage");
    }
  }
  detail::PruneLayoutSupport(instance, orch.nz_ineligible_names, orch.dn_ineligible_names,
                             orch.reshaped_names);
  FinalizeOperationPrices(instance, state.declared_prices, state.native_fifo_writers);
  if (bindings) {
    bindings->host_input_roots = input_roots.host_slots;
    bindings->host_input_entry = input_roots.host_entry;
    std::vector<Diagnostic> hints;
    for (const auto& [name, input] : input_roots.host_inputs) {
      if (orch.unknown_rank_counts.count(name)) {
        hints.emplace_back(
            DiagnosticSeverity::PerfHint, "AutoLayout", 0, "PH-AL-002",
            "Using one modeled HOST rank for input '" + name + "' because no topology was supplied",
            program->span_);
      }
      const auto* value = instance.FindValue(name);
      if (value && value->admissible_layouts.size() == 2) continue;
      const auto restriction = orch.nz_restrictions.find(name);
      const auto shape = IsNzCompatibleTensorType(input, 4);
      std::string reason;
      if (restriction != orch.nz_restrictions.end()) {
        reason = restriction->second;
      } else if (!shape) {
        reason = "entry parameter is not an aligned, static rank-2 matrix or rank-3 or rank-4 matrix bank";
      } else if (orch.reshaped_names.count(name)) {
        reason = "a reshape or expanded tile view changes the matrix geometry";
      } else if (!value) {
        reason = "no modeled device load uses this storage";
      } else {
        reason = "the device loads have no jointly supported ND and NZ configurations";
      }
      hints.emplace_back(DiagnosticSeverity::PerfHint, "AutoLayout", 0, "PH-AL-001",
                         "Keeping the declared representation for input '" + name + "' because " + reason,
                         program->span_);
    }
    if (!hints.empty()) EmitDiagnostics(hints, "AutoLayout");
    bindings->orch = std::move(orch);
  }
  return instance;
}

}  // namespace auto_layout
}  // namespace ir
}  // namespace pypto
