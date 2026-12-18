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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_EXTRACTION_INTERNAL_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_EXTRACTION_INTERNAL_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/program.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/auto_layout/extractor.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace backend {
class Backend;
}  // namespace backend
namespace ir {
namespace auto_layout {

namespace detail {

/// Strip compiler SSA suffixes from a variable name hint.
std::string CleanName(const std::string& name_hint);

/// Prefix for a kernel's tile and operator keys, keyed by the original callee and optional call site.
std::string TileLayoutPrefix(const ProgramPtr& program, const std::string& function, bool qualify_function,
                             std::optional<size_t> site = std::nullopt);

/// Extract static integer dimensions from a shape vector, or nullopt if any dim is dynamic.
std::optional<std::vector<int64_t>> StaticShape(const std::vector<ExprPtr>& exprs);

/// Return the physical GM TensorLayout of a TensorType (defaults to ND when unannotated).
TensorLayout TensorTypeLayout(const TensorTypePtr& tensor_type);

/// True for a dense logical ND view that removes only leading unit axes from a whole matrix.
bool IsDenseSingletonMatrixView(const CallPtr& call);

/// Return immediate child statements of sequences, control-flow bodies, and scopes.
std::vector<StmtPtr> IterChildStmts(const StmtPtr& stmt);

/// Op sets shared between instance extraction and fallback config inference in writeback.
const std::unordered_set<std::string>& RowReductionOps();
const std::unordered_set<std::string>& ColReductionOps();
const std::unordered_set<std::string>& OtherRowExpandOps();
const std::unordered_set<std::string>& ColExpandOps();

/// Tile operands in call order, retaining their original registry argument positions.
std::vector<std::pair<size_t, VarPtr>> TileOperands(const CallPtr& call);

/// Whether the registry identifies a tile operand as scratch, independent of its data shape.
bool IsTileWorkspace(const CallPtr& call, size_t index);

/// Whether the operation depends on its original logical/carrier descriptors.
bool PreservesTileDescriptors(const CallPtr& call);

/// Whether a row sum reduces one valid element per row of a dense compact column.
bool CanCopySingletonRowSum(const CallPtr& call);

/// Geometry shared by flat Vec transpose extraction and materialization.
ValueNode VecTransposeGeometry(const TileTypePtr& tile);
bool AliasesFirstTileOperand(const CallPtr& call);

/// Return the input layout requirement from the backend resolved during extraction.
std::optional<TileLayout> RequiredInputTileLayout(const backend::Backend* be, const std::string& op_name,
                                                  size_t input_index);

/// Counts used to check pruning work against candidate and edge growth.
struct LayoutPruningWork {
  size_t candidate_checks = 0;
  size_t candidate_slots = 0;
  size_t invalidations = 0;
  size_t retired_candidate_slots = 0;
  size_t invalidated_layout_edges = 0;
};

/// Whether a candidate fits the current value domains or can convert its handoff input.
bool IsConfigRepresentable(const LayoutProblemInstance& instance, const OperationNode& op,
                           const OperatorConfig& config, const ValueNode& output);

LayoutPruningWork PruneLayoutSupport(LayoutProblemInstance& instance,
                                     const std::unordered_set<std::string>& nz_ineligible = {},
                                     const std::unordered_set<std::string>& dn_ineligible = {},
                                     const std::unordered_set<std::string>& reshaped = {});

/// Charge each private adapter to the configuration that materializes it.
void PricePrivateVecAdapters(LayoutProblemInstance& instance);

}  // namespace detail

struct NzRegisterProducerPlan;

/// First missing proof for a candidate, collected only for the diagnostic probe.
enum class VecToMatRejection {
  None,
  UnsupportedTarget,
  UnsupportedPayloadOrLayout,
  UnsupportedGeometry,
  IncompatibleMxConsumer,
  ManualFlags,
  ExplicitPipeOrSplit,
  OutsideSupportedRegion,
  UntrackedOperand,
  UnprovedSource,
  NoProducerImplementation,
  UnprovenVariantOwnership,
  PitchRejected,
  SourceValidityChanged,
  SourceMayAlias,
  EffectBoundary,
  MissingPrivateChain,
};

struct VecToMatSiteDiagnostic {
  std::string site;
  std::string operation;
  std::string op_name;
  VecToMatRejection reason = VecToMatRejection::None;
  std::map<std::string, VecToMatRejection> route_rejections;
  bool mx_right = false;
};

/// Actual written IR identities. The probe verifies their presence and types.
struct VecToMatWrittenSite {
  CallPtr handoff;
  size_t source_argument = 0;
  CallPtr mat_move;
  CallPtr transpose_view;
};

/// IR identities used to write a solved instance back to the same normalized program.
struct LayoutWritebackBindings {
  struct RhsTranspose {
    VarPtr source;
    std::vector<VarPtr> intermediates;
    VarPtr mat;  // Original private Mat move result when the chain has a staging site.
  };
  std::unordered_map<std::string, RhsTranspose> rhs_transposes;
  struct Occurrence {
    // Definitions include loop transfers, joins and tuple projections.
    const Var* result = nullptr;
    // Effects with no SSA definition use the containing statement and operand index.
    const Stmt* statement = nullptr;
    size_t operand = 0;
  };
  struct Site {
    std::unordered_map<const Var*, std::string> value_names;
    std::vector<Occurrence> occurrences;  // Indexed relative to begin.
    size_t begin = 0;
    size_t end = 0;  // Half-open range in LayoutProblemInstance::operations.
  };
  ProgramPtr program;
  const backend::Backend* backend = nullptr;
  OrchCallAnalysis orch;
  std::string host_input_entry;
  std::map<size_t, std::string> host_input_roots;
  std::unordered_map<std::string, Site> sites;  // Indexed by TileLayoutPrefix.
  std::unordered_map<std::string, std::shared_ptr<const NzRegisterProducerPlan>> nz_register_producers;
  bool collect_vec_to_mat_diagnostics = false;
  std::vector<VecToMatSiteDiagnostic> vec_to_mat_diagnostics;
  std::unordered_map<std::string, VecToMatWrittenSite>* written_vec_to_mat_sites = nullptr;
};

/// Protocol grouping used only by the native layout probe's route filter.
enum class VecToMatProtocol { AivInsert, MixedFifo };

struct VecToMatForce {
  VecToMatProtocol protocol;
  LayoutSpec source;
  bool register_producer = false;
};

/// Permissions and probe restrictions apply when extracting candidates.
struct LayoutExtractionPolicy {
  std::optional<int64_t> host_world_size;
  bool allow_external_input_relayout = false;
  bool reselect_internal_layouts = false;
  std::optional<VecToMatForce> forced_vec_to_mat;
  // Explicit writeback callers may supply a new GM ABI. Automatic selection
  // receives no such permissions from this field.
  const std::unordered_map<std::string, LayoutSpec>* supplied_layouts = nullptr;
};

/// Extract a `LayoutProblemInstance` from a post-`InferTileMemorySpace` `Program`.
LayoutProblemInstance ExtractLayoutInstance(const ProgramPtr& program, const LayoutCostModel& cost_model,
                                            const std::unordered_set<std::string>& reusable_tensors,
                                            const std::unordered_set<std::string>& nz_inputs,
                                            const LayoutExtractionPolicy& policy);

/// Capture the normalized IR and site-specific SSA keys alongside the abstract problem.
LayoutProblemInstance ExtractLayoutInstance(const ProgramPtr& program, const LayoutCostModel& cost_model,
                                            const std::unordered_set<std::string>& reusable_tensors,
                                            const std::unordered_set<std::string>& nz_inputs,
                                            LayoutWritebackBindings* bindings,
                                            const LayoutExtractionPolicy& policy = {});

namespace detail {
/// Write an already validated solver result using identities from the same extraction.
ProgramPtr ApplySolvedLayout(const LayoutProblemInstance& instance, LayoutWritebackBindings bindings,
                             const LayoutAssignment& assignment);
}  // namespace detail

}  // namespace auto_layout
}  // namespace ir
}  // namespace pypto

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_EXTRACTION_INTERNAL_H_
