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

#include "pypto/backend/ascend/ascend_lowering_passes.h"

#include <algorithm>
#include <any>
#include <optional>
#include <utility>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/layout_implementation.h"
#include "pypto/backend/common/lowering_options.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/ir_property.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "src/backend/ascend/ordinary_column_broadcast.h"
#include "src/backend/ascend/ordinary_pointwise.h"
#include "src/ir/transforms/allocation_capacity_error.h"
#include "src/ir/transforms/auto_layout/auto_layout_pass.h"
#include "src/ir/transforms/auto_layout/instance.h"
#include "src/ir/transforms/scoped_silent_pass_context.h"
#include "src/ir/transforms/utils/layout/analysis.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

namespace pypto::backend {

namespace {

namespace la = ir::layout_analysis;

// Rebuild the call and its single SSA definition together so consumers
// receive the typed descriptor rather than the old inferred boxing.
class CubeReceiptRebinder : public ir::IRMutator {
 public:
  CubeReceiptRebinder(ir::AssignStmtPtr original, ir::AssignStmtPtr ordinary)
      : original_(std::move(original)), ordinary_(std::move(ordinary)) {}

  ir::StmtPtr VisitStmt_(const ir::AssignStmtPtr& statement) override {
    if (statement != original_) return IRMutator::VisitStmt_(statement);
    var_remap_.emplace(statement->var_.get(), ordinary_->var_);
    return ordinary_;
  }

 private:
  ir::AssignStmtPtr original_;
  ir::AssignStmtPtr ordinary_;
};

bool HasInferredCubeReceiptLayout(const ir::CallPtr& call) {
  if (!ir::IsOp(call, "tile.move") || call->kwargs_.size() != 1) return false;
  return std::any_of(call->attrs_.begin(), call->attrs_.end(), [](const auto& attr) {
    const auto* inferred = std::any_cast<bool>(&attr.second);
    return attr.first == ir::kCompilerInferredAccToVecLayoutAttr && inferred && *inferred;
  });
}

class CubeReceiptProbe : public ir::IRVisitor {
 public:
  void VisitExpr_(const ir::CallPtr& call) override { found |= HasInferredCubeReceiptLayout(call); }
  bool found = false;
};

ir::AssignStmtPtr TypeOrdinaryReceipt(const la::LayoutAnalysis& graph, const la::LayoutSite& site,
                                      const ir::AssignStmtPtr& assign, const ir::CallPtr& call) {
  using namespace ir;
  if (!HasInferredCubeReceiptLayout(call) || !assign || site.results.size() != 1 || site.opaque_execution ||
      call->args_.size() != 1 || !site.access || !std::holds_alternative<TransferSiteAccess>(*site.access) ||
      !structural_equal(assign->var_->GetType(), call->GetType())) {
    return nullptr;
  }
  const auto& value = graph.tensors[site.results.front()];
  if (!value.storage.fresh || value.storage.root != assign->var_ || value.storage.memref ||
      value.storage.alias_of || value.storage.window || value.users.empty()) {
    return nullptr;
  }
  // GM layout is independent of the receipt's ordinary layout. Restrict
  // this change to direct logical sinks without aliases or raw accesses.
  const bool supported = std::all_of(value.users.begin(), value.users.end(), [&](const auto& reader) {
    const auto& consumer = graph.sites[reader.site];
    const auto& use = consumer.uses[reader.occurrence];
    return consumer.region == site.region && consumer.interval_start == site.interval_start &&
           !graph.IsFixed(reader.site) && !consumer.opaque_execution && consumer.access &&
           std::holds_alternative<StoreSiteAccess>(*consumer.access) && use.kind == la::UseKind::Argument &&
           use.slot == 0 && use.operand == assign->var_;
  });
  if (!supported) return nullptr;

  const auto& registry = OpRegistry::GetInstance();
  const auto inferred = registry.Create("tile.move", call->args_, call->kwargs_, call->span_);
  if (!structural_equal(inferred->GetType(), call->GetType())) return nullptr;
  auto kwargs = call->kwargs_;
  kwargs.emplace_back("blayout", TileLayout::row_major);
  kwargs.emplace_back("slayout", TileLayout::none_box);
  auto typed = MutableCopy(registry.Create("tile.move", call->args_, kwargs, call->span_));
  const auto source = As<TileType>(call->args_[0]->GetType());
  const auto result = As<TileType>(typed->GetType());
  if (!source || !result || source->dtype_ != DataType::FP32 || source->shape_.size() != 2 ||
      !cross_core_pipe::IsFullFlatAccToVec(*source, *result)) {
    return nullptr;
  }
  typed->attrs_ = call->attrs_;
  for (auto& [key, _] : typed->attrs_) {
    if (key == kCompilerInferredAccToVecLayoutAttr) key = kCompilerNormalizedAccToVecLayoutAttr;
  }
  auto replacement = MutableCopy(assign);
  replacement->var_ = std::make_shared<Var>(assign->var_->name_hint_, typed->GetType(), assign->var_->span_);
  replacement->value_ = typed;
  return replacement;
}

// The ordinary choice is ND for either logical store order. Before
// committing it, verify that any DN sink can execute the same checked repair
// that ResolveBackendOpLayouts will emit on this snapshot.
bool CubeReceiptStoresAreExecutable(const Backend& backend, const ir::FunctionPtr& candidate,
                                    const ir::VarPtr& receipt) {
  const auto* target = backend.GetExtension<LayoutImplementation>();
  if (!target) return false;
  const auto graph = la::AnalyzeLayoutFunction(candidate);
  const la::LayoutOperationEvidence evidence(graph);
  const auto inputs = ir::auto_layout::CollectFixedInputs(graph, *target, evidence);
  for (la::SiteId id = 0; id < graph.sites.size(); ++id) {
    const auto& site = graph.sites[id];
    const auto* window = site.access ? std::get_if<ir::StoreSiteAccess>(&*site.access) : nullptr;
    const auto call = ir::As<ir::Call>(site.invocation);
    if (window && window->layout == ir::TensorLayout::DN && call && call->args_[0] == receipt &&
        (id >= inputs.size() || !inputs[id] || !inputs[id]->ordinary_repair)) {
      return false;
    }
  }
  return true;
}

ir::Pass NormalizeCubeToVecReceipts(const Backend& backend) {
  return ir::pass::CreateFunctionPass(
      [&backend](const ir::FunctionPtr& function) -> ir::FunctionPtr {
        using namespace ir;
        const auto* target = backend.GetExtension<AscendCrossCoreSpec>();
        if (!target || !target->supports_c2v_fixpipe_epilogue || target->requires_gm_pipe_buffer ||
            function->func_type_ != FunctionType::InCore || !function->body_) {
          return function;
        }
        CubeReceiptProbe probe;
        probe.VisitStmt(function->body_);
        if (!probe.found) return function;
        const auto graph = la::AnalyzeLayoutFunction(function);
        AssignStmtPtr original;
        AssignStmtPtr ordinary;
        bool has_dn_store = false;
        std::vector<cross_core_pipe::PipeSite> sites;
        sites.reserve(graph.sites.size());
        for (const auto& site : graph.sites) {
          const auto assign = As<AssignStmt>(site.statement);
          const auto call = As<Call>(site.invocation);
          const auto typed = TypeOrdinaryReceipt(graph, site, assign, call);
          if (!typed) {
            sites.push_back({site.statement, site.invocation,
                             site.opaque_execution || site.boundary == la::Boundary::Submit});
            continue;
          }
          if (original) return function;
          ordinary = typed;
          original = assign;
          const auto& value = graph.tensors[site.results.front()];
          has_dn_store = std::any_of(value.users.begin(), value.users.end(), [&](const auto& reader) {
            const auto& consumer = graph.sites[reader.site];
            return std::get<StoreSiteAccess>(*consumer.access).layout == TensorLayout::DN;
          });
          sites.push_back({typed, typed->value_, false});
        }
        if (!original) return function;
        // Check the complete inventory using the proposed ordinary endpoint.
        const auto reserve = cross_core_pipe::DescribeAutomaticPipeReservation(
            *function, sites, backend, MemorySpace::Vec, /*require_single_c2v=*/true);
        if (!reserve.bytes || reserve.receipts.size() != 1) return function;
        auto output = MutableCopy(function);
        output->body_ = CubeReceiptRebinder(original, ordinary).VisitStmt(function->body_);
        return !has_dn_store || CubeReceiptStoresAreExecutable(backend, output, ordinary->var_) ? output
                                                                                                : function;
      },
      "NormalizeCubeToVecReceipts", ir::pass::kLowerConfiguredPointwiseProperties);
}

// Both paths use this prefix and the same terminal allocator.
ir::PassPipeline BuildAllocationPrefix(const Backend& backend, const BackendLoweringOptions& options) {
  ir::PassPipeline pipeline;
  pipeline.AddPass(LowerConfiguredPointwise(backend));
  pipeline.AddPass(LowerOrderedColumnBroadcasts());
  pipeline.AddPass(ir::pass::InsertMxScaleAddr());
  pipeline.AddPass(ir::pass::ResolveBackendOpLayouts());
  // Preserve explicit AIV regions and localize boundary valid extents.
  // This compatibility-named pass rejects mixed function-level AUTO
  // splitting; compute shapes and addresses are authored per lane.
  pipeline.AddPass(ir::pass::LowerAutoVectorSplit());
  pipeline.AddPass(ir::pass::ExpandMixedKernel());
  pipeline.AddPass(ir::pass::InjectGMPipeBuffer());
  pipeline.AddPass(ir::pass::SplitVectorKernel());
  // Copy each cross-core tpop's split/pipe-id onto its matching tfree op so
  // codegen reads them from the op (no codegen-side tpop lookup table). Runs
  // right after SplitVectorKernel finalizes split on tpops and before
  // SkewCrossCorePipeline clones tpop/tfree pairs (so clones carry split).
  pipeline.AddPass(ir::pass::StampTfreeSplit());
  pipeline.AddPass(ir::pass::NormalizeReturnOrder());
  pipeline.AddPass(ir::pass::SkewCrossCorePipeline());
  // LowerPipelineToSlots multi-buffers what it can via MemRef slots (one
  // body, one N-slot allocation) and demotes those loops; every loop it
  // declines stays ForKind.Pipeline for LowerPipelineLoops to replicate.
  // Explicit software pipelining is opt-in under PYPTO; PTOAS retains
  // its same-iteration slot rotation. The default PYPTO path is unchanged.
  pipeline.AddPass(ir::pass::LowerPipelineToSlots());
  pipeline.AddPass(ir::pass::LowerPipelineLoops());
  pipeline.AddPass(ir::pass::CanonicalizeIOOrder());
  // MaterializeTensorStrides fills empty stride slots on every
  // TensorView with packed canonical strides (RFC #1300 §2.4).
  pipeline.AddPass(ir::pass::MaterializeTensorStrides());
  pipeline.AddPass(ir::pass::MaterializeSimtOutputs());
  pipeline.AddPass(ir::pass::SpecializeSimtHelpers());
  pipeline.AddPass(ir::pass::InitMemRef());
  // MaterializeSemanticAliases forces loop-carried / in-place buffers to
  // share one MemRef (semantics-required aliasing). It always runs; only
  // legacy opportunistic coalescing is skipped when DSA_RP or PTOAS owns
  // lifetime reuse.
  if (options.enable_buffer_ir) pipeline.AddPass(ir::pass::SelectBufferIRFunctions());
  pipeline.AddPass(ir::pass::MaterializeSemanticAliases());
  pipeline.AddPass(ir::pass::RunVerifier({ir::IRProperty::AccStorePhaseValid}));
  // MemoryReuse coalesces independent tile buffers by lifetime; on
  // Ascend910 split-AIV it also avoids the load + tpop_from_aic in-place
  // hazard so a separate legalisation pass is no longer needed.
  if (options.memory_planner == ir::MemoryPlanner::PyPTO) pipeline.AddPass(ir::pass::MemoryReuse());
  if (options.enable_buffer_ir) pipeline.AddPass(ir::pass::VerifyTileStorage());
  return pipeline;
}

std::optional<ir::pass::LayoutPreflightFailure> PreflightAllocation(const ir::PassPipeline& prefix,
                                                                    const ir::Pass& allocate,
                                                                    const ir::ProgramPtr& candidate) {
  const ir::ScopedSilentPassContext context(ir::PassContext::Current());
  auto lowered = prefix.Run(candidate);
  try {
    (void)allocate(lowered);
  } catch (const ir::AllocationCapacityError& error) {
    return ir::pass::LayoutPreflightFailure{error.GetFailure(), std::move(lowered)};
  }
  return std::nullopt;
}

}  // namespace

void PopulateAscendLoweringPasses(const Backend& backend, ir::PassPipeline& pipeline,
                                  const BackendLoweringOptions& options) {
  pipeline.AddPass(ir::pass::LowerCompositeOps());
  pipeline.AddPass(ir::pass::FlattenTileNdTo2D());
  // Rewrite `pl.NZ` tensors into pto-isa's blocked rank-5 form and
  // retarget their tile.load coordinates. Runs immediately after
  // FlattenTileNdTo2D so the destination tile is already the logical 2D
  // operand: blocking a still-ND-rank tile would leave a tile.load whose
  // annotation and argument ranks cannot both be printed. Flatten skips
  // its ND2NZ window collapse for NZ sources so the logical window is
  // still intact here.
  pipeline.AddPass(ir::pass::BlockNzTensorViews());
  // PTOAS v0.74 packs logical MX views. Keep alignment/offset proofs
  // in IR, but leave tensor shapes and windows in logical rank-2 form.
  pipeline.AddPass(ir::pass::LegalizeMxScaleTensorViews());
  // Expand non-native tile.cast (src,dst) pairs into shortest native
  // cast chains (e.g. A5 INT32→FP16 → INT32→FP32→FP16) before
  // AutoTileMatmulL0 may FIXPIPE-fold already-native f32→bf16/f16.
  pipeline.AddPass(ir::pass::LegalizeTileCast());
  pipeline.AddPass(ir::pass::AutoTileMatmulL0());
  pipeline.AddPass(NormalizeColumnBroadcasts());
  pipeline.AddPass(ir::pass::CanonicalizeTileSlice());
  pipeline.AddPass(ir::pass::InferTileMemorySpace());
  pipeline.AddPass(NormalizeCubeToVecReceipts(backend));
  const auto allocation_prefix = BuildAllocationPrefix(backend, options);
  const auto allocate = options.memory_planner != ir::MemoryPlanner::PtoAS
                            ? std::optional{ir::pass::AllocateMemoryAddr()}
                            : std::nullopt;
  if (options.enable_auto_layout) {
    if (options.memory_planner == ir::MemoryPlanner::PyPTO) {
      pipeline.AddPass(ir::pass::AutoLayoutWithPreflight(
          &backend, [allocation_prefix, allocate = *allocate](const ir::ProgramPtr& candidate) {
            return PreflightAllocation(allocation_prefix, allocate, candidate);
          }));
    } else {
      pipeline.AddPass(ir::pass::AutoLayout(&backend));
    }
  }
  for (const auto& pass : allocation_prefix.GetPasses()) pipeline.AddPass(pass);
  if (allocate) pipeline.AddPass(*allocate);
  if (options.memory_planner != ir::MemoryPlanner::PtoAS && options.enable_buffer_ir) {
    pipeline.AddPass(ir::pass::VerifyTileStorage(true));
  }
  pipeline.AddPass(ir::pass::FoldNoOpReshape());
  pipeline.AddPass(ir::pass::FuseCreateAssembleToSlice());
  // Rewrite a managed collective written in a CHIP/L2 orchestration
  // body into one local builtin AIV task. It runs here,
  // before DeriveCallDirections, because the emitted call must get its
  // argument directions and TensorMap task edges derived like any
  // other kernel call — that is what orders compute -> collective ->
  // consume inside a single per-rank pipeline. HOST orchestrators are
  // untouched; they keep the per-device fan-out rail below.
  pipeline.AddPass(ir::pass::LowerL2TensorCollectives());
  // Guard dynamic launches before deriving directions and dependencies
  // so both branches participate in storage/task lineage analysis.
  pipeline.AddPass(ir::pass::LegalizeSpmdLaunches());
  pipeline.AddPass(ir::pass::DeriveCallDirections());
  pipeline.AddPass(ir::pass::AutoDeriveTaskDependencies(options.analyze_auto_scopes_for_deps));
  pipeline.AddPass(ir::pass::ExpandManualPhaseFence());
  // First normalize host allreduce calls that omit signal into the
  // explicit internal allreduce(data, signal, op=...) form. Then
  // trace pld.tensor.alloc_window_buffer -> pld.tensor.window ->
  // dispatch(device=r) / allreduce in each host_orch, materialize
  // WindowBuffer back-references on every DistributedTensorType view,
  // and wrap the host_orch body in nested CommDomainScopeStmts.
  // This sequence runs late, immediately before
  // LowerHostTensorCollectives, because host_orch is never
  // tile-lowered and the alloc/window/dispatch/allreduce chain is
  // still discoverable.
  pipeline.AddPass(ir::pass::SynthesizeAllReduceSignals());
  pipeline.AddPass(ir::pass::MaterializeCommDomainScopes());
  // Collapse redundant pld.system.make_session calls now that comm
  // domains are materialized, while the host dispatch chain built
  // above is still the layer about to be lowered away.
  pipeline.AddPass(ir::pass::MaterializeAsyncSessions());
  pipeline.AddPass(ir::pass::LowerHostTensorCollectives());
  pipeline.AddPass(ir::pass::MaterializeDistTensorCtx());
  pipeline.AddPass(ir::pass::Simplify());
  // Hoist each boundary scalar a Graph body derives out to its call
  // sites, and reject the graphs the host_build_graph runtime could not
  // record. Runs here because argument directions and cross-task edges
  // are already known, while scopes are not yet materialised around the
  // statements it moves.
  pipeline.AddPass(ir::pass::LegalizeGraphBoundary());
  // Insert explicit AUTO RuntimeScopeStmt nodes (function body + for/if
  // bodies) into Orchestration functions so codegen emits SIMPLER_SCOPE
  // 1:1 from the IR. Runs after the final Simplify and after every
  // rewriting transform, so none of them has to reason about the
  // inserted scope wrappers.
  pipeline.AddPass(ir::pass::MaterializeRuntimeScopes());
  // Classify each Orchestration ForStmt iter_arg as a trivial alias or a
  // materialised rebind carry (and size manual-scope TaskId array
  // carries), stamping the plan onto ForStmt.attrs. Runs after
  // MaterializeRuntimeScopes so the classified IR is exactly the IR
  // orchestration codegen lowers.
  pipeline.AddPass(ir::pass::ClassifyIterArgCarry());
  // Insert a whole-tensor system.cacheinvalid + GM system.fence between
  // each publishing write and the pld.system.notify that releases it
  // (data-before-signal, required by the latest PTOAS). Runs dead last,
  // after every statement-reordering pass, so the inserted ops stay
  // adjacent to their notify through codegen; additive InCore-only
  // insertion that touches no property.
  pipeline.AddPass(ir::pass::InsertCommFence());
  // Give every device-kernel valid_shape symbol that the kernel cannot
  // bind (not a physical tensor dim, not a scalar param) a leading
  // Scalar[INDEX] parameter, fed from the caller's actual valid extent.
  // Runs dead last: it only extends signatures and call arg lists, and
  // by here both are final, so no later pass has to account for the
  // appended parameter.
  pipeline.AddPass(ir::pass::MaterializeValidShapeSymbols());
  // Storage rewrites can retarget MemRef windows even when PTOAS assigns addresses.
  pipeline.AddPass(ir::pass::RunVerifier({ir::IRProperty::AccStorePhaseValid}));
  if (options.enable_buffer_ir) pipeline.AddPass(ir::pass::LowerTileToBuffer());
}

}  // namespace pypto::backend
