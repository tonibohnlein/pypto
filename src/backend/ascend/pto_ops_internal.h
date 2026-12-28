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

#ifndef SRC_BACKEND_ASCEND_PTO_OPS_INTERNAL_H_
#define SRC_BACKEND_ASCEND_PTO_OPS_INTERNAL_H_

/**
 * @file pto_ops_internal.h
 * @brief Internal (not installed) declarations shared by the per-category PTO op
 *        registration translation units split out of pto_ops_common.cpp.
 *
 * Declares the per-category ``RegisterXxxOps`` entry points (called by
 * ``RegisterPTOOps``) and the ``pto_ops_detail`` shared codegen helper toolkit
 * (defined in pto_ops_shared.cpp).
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_pto_ops.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/layout_implementation.h"
#include "pypto/codegen/codegen_base.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/type.h"
#include "src/backend/ascend/layout_pricing.h"

namespace pypto {
namespace backend {

/// Whether a registration site should register @p op_name.
///
/// @p exclude_ops is the caller's opt-out set (``RegisterPTOOps`` forwards it to
/// every category). Every site must consult it, and the polarity — *registered*
/// means *not excluded* — is easy to invert in a hand-written
/// ``count(...) == 0``. Naming the question keeps a new site from silently
/// registering an op the caller asked it to skip.
[[nodiscard]] inline bool ShouldRegister(const std::unordered_set<std::string>& exclude_ops,
                                         std::string_view op_name) {
  return exclude_ops.find(std::string(op_name)) == exclude_ops.end();
}

// Per-category registration entry points. Each mirrors the RegisterPTOOps
// signature and registers one op category to the backend (skipping exclude_ops).
void RegisterElementwiseOps(Backend& backend, AscendPtoTarget target,
                            const std::unordered_set<std::string>& exclude_ops);
enum class PointwiseInstruction {
  kNone,
  kAddSub,
  kMul,
  kColumnAddSub,
  kColumnMul,
  kMatrixBinary,
  kAbs,
  kNeg,
  kMulScalar,
  kAddScalar,
  kSubScalar,
  kFloatUnary,
  kColumnExpand,
  kRowExpand,
  kCast,
};

struct PointwiseRegisterBinding {
  size_t arity;
  // Empty when the binding only certifies native pointwise execution.
  std::string instruction;
  PointwiseInstruction native;
  // Native matrix dtypes and, when narrower, the checked register writer subset.
  std::vector<DataType> matrix_dtypes = {};
  std::vector<DataType> configured_dtypes = {};

  [[nodiscard]] bool AllowsColumnBroadcast() const;
  [[nodiscard]] bool SupportsConfiguredDtype(DataType dtype) const;
};

/// The actual backend binding, including the operator's native family.
[[nodiscard]] const PointwiseRegisterBinding* FindPointwiseRegisterBinding(const Backend& backend,
                                                                           const ir::OpPtr& op);

/// Require both the registered matrix signature and explicit target support.
[[nodiscard]] bool ProvesNativeMatrixBinary(const Backend& backend, const ir::CallPtr& call,
                                            const ir::TileTypePtr& result,
                                            const PointwiseRegisterBinding& binding);

// Positive evidence for the retained native row reduction. The sum also has
// an established FP32 path. Other reduction instructions require separate bounds.
enum class RowReductionBinding { Sum, Extrema };

// The native two-tile matmul computes an independent Acc result.
struct FreshMatmulBinding {};

/// Register the native and configured implementations of a simple N-ary op.
void RegisterSimplePtoOp(Backend& backend, AscendPtoTarget target, const char* name, std::string pto_op,
                               const PointwiseRegisterBinding& binding, bool proof_only, bool row_major,
                               std::optional<size_t> i32_operand_idx = std::nullopt,
                               std::optional<RowReductionBinding> row_reduction = std::nullopt);

/// The checked native instruction's ordinary binding and valid-domain proof.
struct NativePointwiseBinding {
  bool defines_valid_result;
  // Presence proves that every projected input read is bounded by its full
  // dense tile, with the counted arithmetic and no extra workspace.
  std::optional<A5VectorCounts> full_register_work = std::nullopt;
};

[[nodiscard]] std::optional<NativePointwiseBinding> CheckNativePointwiseBinding(
    const Backend& backend, AscendPtoTarget target, const ir::CallPtr& call, const ir::TileTypePtr& result,
    const ir::PointwiseSiteAccess& access, const layout::OperationFacts& facts);
void RegisterMemoryOps(Backend& backend, AscendPtoTarget target,
                       const std::unordered_set<std::string>& exclude_ops);
void RegisterDataMoveOps(Backend& backend, AscendPtoTarget target,
                         const std::unordered_set<std::string>& exclude_ops);
void RegisterCrossCoreOps(Backend& backend, AscendPtoTarget target,
                          const std::unordered_set<std::string>& exclude_ops);
void RegisterDistributedOps(Backend& backend, AscendPtoTarget target,
                            const std::unordered_set<std::string>& exclude_ops);
void RegisterPrefetchOps(Backend& backend, AscendPtoTarget target,
                         const std::unordered_set<std::string>& exclude_ops);

// Shared PTO codegen helper toolkit. Defined in pto_ops_shared.cpp; each
// category .cpp pulls in the names it needs via `using pto_ops_detail::X;`
// declarations.
namespace pto_ops_detail {

// Descriptor requirements of A5's flat Vec-to-DN TSTORE.
bool A5DnVecStoreBinding(DataType source, DataType destination, ir::TileLayout block, ir::TileLayout scatter,
                         uint64_t rows, uint64_t columns);

extern const std::vector<std::string> cmp_modes;
extern const std::vector<std::string> round_modes;
extern const std::vector<std::string> mask_patterns;

codegen::PTOCodegen& AsPto(codegen::CodegenBase& codegen_base);
void CheckArity(const ir::CallPtr& op, std::string_view pto_op_name, size_t arity);
/// Produce the i64 FIXPIPE word from a literal multiplier, FP32 SSA multiplier, or packed i64/u64 SSA word.
std::string EmitFixpipeScalarWord(codegen::PTOCodegen& codegen, DataType dst_dtype,
                                  std::optional<double> constant, const ir::ExprPtr& operand = nullptr);

void ValidateFixpipeBuffer(const ir::CallPtr& op, const ir::TileTypePtr& tile, codegen::PTOCodegen& codegen);

ir::TypePtr ValidateVectorFixpipeCodegen(const ir::CallPtr& op, const ir::ExprPtr& scale,
                                         codegen::PTOCodegen& codegen);
void CheckSafeIdentifier(const std::string& value, const std::string& attr_name);
std::string MakePartitionTensorViewType(const std::vector<std::string>& dims, const std::string& dtype_str);
std::vector<std::string> GetIndexOffsetCodes(const std::vector<ir::ExprPtr>& exprs,
                                             codegen::PTOCodegen& codegen);
std::vector<std::string> GetDimStrings(const std::vector<ir::ExprPtr>& exprs);
std::vector<std::string> GetSizeCodes(const std::vector<ir::ExprPtr>& exprs, codegen::PTOCodegen& codegen);
// Open a guard for dimensions not statically known positive. Callers must
// eliminate statically empty regions first and bind shared tensor views outside
// the region. Close it after the memory operation when the return value is true.
// When only live descriptor extents are available, pass them as index_values
// with no IR extents so every dimension participates in the guard.
bool BeginNonEmptyRegion(const std::vector<ir::ExprPtr>& extents, codegen::PTOCodegen& codegen,
                         const std::vector<std::string>& index_values = {});
void EndNonEmptyRegion(bool guarded, codegen::PTOCodegen& codegen);
/// Both tile.load and tile.gather_row lower to TLOAD. Render the L2 hint
/// together with the layout and any A2/A3 bypass offset on this transfer.
std::string GetLoadAttributes(const ir::CallPtr& op, const std::string& layout, codegen::PTOCodegen& codegen);
bool ExprsEquivalentForSubview(const ir::ExprPtr& lhs, const ir::ExprPtr& rhs);
codegen::TileTypeComponents InferSubviewTileTypeComponents(const ir::TileType& source_tile_type,
                                                           const ir::MakeTuple& shape_tuple,
                                                           const ir::MakeTuple& offset_tuple,
                                                           const std::string& dtype_str);
std::string EmitPartitionViewPTO(const std::string& name_hint, const std::string& tensor_view,
                                 const std::string& tensor_view_type, const std::string& partition_type,
                                 const std::vector<std::string>& offset_codes,
                                 const std::vector<std::string>& size_codes, codegen::PTOCodegen& codegen);
std::string EmitFlatOffsetSSAFromValues(const std::vector<std::string>& indices,
                                        const std::vector<ir::ExprPtr>& shape, codegen::PTOCodegen& codegen,
                                        const std::string& name_hint);
/// Format resolved native operands only: no IR lookup, allocation or view repair.
/// Attributes such as TCVT rounding belong inside ins, before the type list.
/// Empty annotations retain the legacy untyped-operand spelling.
std::string FormatInsOutsClause(const std::vector<std::pair<std::string, std::string>>& inputs,
                                const std::vector<std::pair<std::string, std::string>>& outputs,
                                const std::string& input_attributes = "");
/// Precision attributes belong after outs, unlike conversion/compare attributes.
std::string FormatPrecisionAttribute(std::string_view attribute_kind);
std::string GenerateInsOutsClause(const ir::CallPtr& op, codegen::PTOCodegen& codegen,
                                  const std::string& config_attr = "");
bool HasStaticValidShape(const std::shared_ptr<const ir::TileType>& tile_type);
void RequireStaticValidShapeForPtoas(const std::shared_ptr<const ir::TileType>& tile_type,
                                     std::string_view op_name, std::string_view role, const ir::Span& span);
std::string GetTileViewTypeAnnotation(const ir::ExprPtr& expr, codegen::PTOCodegen& codegen);
/// Explicit validity for a mutable reshape alias. Both fields name emitted
/// index SSA operands in physical tile coordinates (including FP4 packing).
struct MutableTileViewShape {
  std::string rows;
  std::string cols;
};
/// Reuse a matching static view or create a typed alias of expr's storage.
/// Supplying mutable_valid_shape requires a mutable local source and always
/// creates a fresh handle, then initializes its independent runtime validity.
std::string EnsureTileViewSsa(const ir::ExprPtr& expr,
                              const std::shared_ptr<const ir::TileType>& view_tile_type,
                              codegen::PTOCodegen& codegen, const std::string& temp_prefix,
                              std::optional<MutableTileViewShape> mutable_valid_shape = std::nullopt);
std::string EnsureStaticViewTileSsa(const ir::ExprPtr& expr, codegen::PTOCodegen& codegen,
                                    const std::string& temp_prefix);
void EmitInsOutsWithViewTypes(codegen::PTOCodegen& codegen, std::string_view pto_op_name,
                              const std::vector<std::pair<std::string, std::string>>& ins,
                              const std::string& result_ssa,
                              const std::shared_ptr<const ir::TileType>& result_tile_type,
                              const std::string& config_attr = "");
void EmitInsOuts(codegen::PTOCodegen& codegen, std::string_view pto_op_name,
                 const std::vector<std::pair<std::string, std::string>>& ins);
std::string MaterializeSubviewOperandIfNeeded(const ir::ExprPtr& expr, codegen::PTOCodegen& codegen,
                                              const std::string& name_hint);
void CheckSubviewTileCompat(const ir::TileType& source, const ir::TileType& result,
                            const std::string& op_name);
std::string EmitIndexOperand(codegen::PTOCodegen& codegen, const ir::ExprPtr& expr, std::string_view context);

void EmitPeerReserve(const ir::CallPtr& op, codegen::PTOCodegen& codegen);
void EmitBufferPeerTransport(const ir::CallPtr& op, codegen::PTOCodegen& codegen,
                             const std::pair<std::string, std::string>& valid = {});

}  // namespace pto_ops_detail

}  // namespace backend
}  // namespace pypto

#endif  // SRC_BACKEND_ASCEND_PTO_OPS_INTERNAL_H_
