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
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend_handler.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/simplify.h"
#include "pypto/ir/verifier/sync.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/peer_fifo_pair.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/placed_native_workspace.h"
#include "src/ir/transforms/utils/rotating_prefix_sync.h"
#include "src/ir/transforms/utils/scoped_logical_sync.h"
#include "src/ir/transforms/utils/sync_gm_invocation.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/token_sync_lowering.h"

namespace pypto::ir::pass {
namespace {

// Fold only a singleton cardinality proved across every caller. This is
// scoped specialization of an immutable function, not inference from an index
// hull. On optional realization failure the caller retains the original body.
FunctionPtr BindLaunchCount(const FunctionPtr& function, std::optional<int64_t> count) {
  if (!count) return function;
  class Binder : public IRMutator {
    int64_t count_;

   public:
    bool changed = false;
    explicit Binder(int64_t count) : count_(count) {}
    ExprPtr VisitExpr_(const CallPtr& call) override {
      if (IsOp(call, "buffer.get_block_num") && call->args_.empty()) {
        changed = true;
        return std::make_shared<ConstInt>(count_, DataType::INDEX, call->span_);
      }
      return IRMutator::VisitExpr_(call);
    }
  } binder(*count);
  auto bound = binder.VisitFunction(function);
  return binder.changed ? transform_utils::SimplifyFunction(bound, true) : function;
}
std::optional<int64_t> FixedLaunchCount(const sync::SyncInvocationEvidence& evidence,
                                        const std::string& name) {
  const auto count = evidence.block_counts.find(name);
  if (count == evidence.block_counts.end() || count->second.first != count->second.second)
    return std::nullopt;
  return count->second.first;
}
// Staged logical IR may be serialized or moved into another program. Record the
// required caller facts and re-establish them before the independent LowerSync.
constexpr const char* kRequiredGmIsolation = "autosync_required_isolated_gm_formals";

constexpr const char* kRequiredDmaOffsets = "autosync_required_dma_offset_facts";

using Bounds = std::pair<int64_t, int64_t>;

// Numeric pairs identify leaf formals and their required element alignment.
// Triples retain inclusive caller bounds (-1 is the launch index). A proof for
// a body-local expression can depend on formals; only the latter live at entry.
ExprPtr OffsetRequirements(const FunctionPtr& function, const std::map<VarPtr, int64_t>& multiples,
                           const sync::SyncParameterBounds& parameters, const std::optional<Bounds>& blocks) {
  const auto& span = function->span_;
  std::vector<ExprPtr> rows;
  for (size_t i = 0; i < function->params_.size(); ++i) {
    auto it = multiples.find(function->params_[i]);
    if (it != multiples.end()) {
      rows.push_back(std::make_shared<MakeTuple>(
          std::vector<ExprPtr>{MakeIndexConst(i), MakeIndexConst(it->second)}, span));
    }
  }
  auto add_hull = [&](int64_t key, Bounds hull) {
    rows.push_back(std::make_shared<MakeTuple>(
        std::vector<ExprPtr>{MakeIndexConst(key), MakeIndexConst(hull.first), MakeIndexConst(hull.second)},
        span));
  };
  for (const auto& [index, hull] : parameters) add_hull(index, hull);
  if (blocks) add_hull(-1, *blocks);
  return rows.empty() ? nullptr : std::make_shared<MakeTuple>(std::move(rows), span);
}

bool ProvesOffsetRequirements(const FunctionPtr& function, const sync::SyncParameterBounds& parameters,
                              const std::optional<Bounds>& blocks, sync::InvocationGmEvidence& gm) {
  const auto required = As<MakeTuple>(function->GetAttr<ExprPtr>(kRequiredDmaOffsets));
  if (!required || required->elements_.empty()) return false;
  for (const auto& entry : required->elements_) {
    const auto row = As<MakeTuple>(entry);
    if (!row || (row->elements_.size() != 2 && row->elements_.size() != 3)) return false;
    const auto value = As<ConstInt>(row->elements_[1]);
    const auto index = As<ConstInt>(row->elements_[0]);
    if (!index || !value) return false;
    if (row->elements_.size() == 2) {
      const int64_t divisor = value->value_;
      if (divisor <= 0 || (divisor & (divisor - 1)) || index->value_ < 0 ||
          static_cast<size_t>(index->value_) >= function->params_.size() ||
          !gm.ProveDmaOffsetAlignment(function->params_[index->value_], divisor).aligned)
        return false;
    } else {
      const auto hi = As<ConstInt>(row->elements_[2]);
      if (!hi || index->value_ < -1 || value->value_ > hi->value_) return false;
      const auto it = parameters.find(static_cast<size_t>(index->value_));
      const auto hull = index->value_ == -1      ? blocks
                        : it == parameters.end() ? std::nullopt
                                                 : std::optional(it->second);
      if (!hull || hull->first < value->value_ || hull->second > hi->value_) return false;
    }
  }
  return true;
}

bool IsOwnedLeaf(const FunctionPtr& function) {
  return (function->func_type_ == FunctionType::AIC || function->func_type_ == FunctionType::AIV) &&
         !function->requires_runtime_binding_ && !function->HasAttr(kAttrExternalSource) &&
         !function->HasAttr(kAttrBuiltinTemplateDir);
}
// Explicit whole-module requests are atomic and deliberately narrower than
// per-leaf delegation. Orchestration/group wrappers are not local PTO bodies;
// unknown, external and per-thread helper domains require their own owner.
void CheckWholeModuleScope(const ProgramPtr& program) {
  const auto* context = PassContext::Current();
  CHECK(context && context->GetMemoryPlanner() != MemoryPlanner::PtoAS)
      << "Whole-module synchronization ownership requires PyPTO-placed storage";
  size_t leaves = 0;
  for (const auto& [global, function] : program->functions_) {
    const auto type = function->func_type_;
    if (type == FunctionType::Orchestration || type == FunctionType::Graph || type == FunctionType::Group ||
        type == FunctionType::Spmd)
      continue;
    CHECK_SPAN(IsOwnedLeaf(function) && function->ir_stage_ == FunctionIRStage::Buffer, function->span_)
        << "Whole-module synchronization ownership requires qualified local Buffer AIC/AIV leaves; "
           "mixed, external or helper ownership is unavailable";
    CHECK_SPAN(GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS, function->span_)
        << "Whole-module synchronization ownership requires PyPTO-placed storage";
    CHECK_SPAN(!function->GetAttr<bool>(kAttrPyptoAutosync), function->span_)
        << "Whole-module synchronization ownership cannot reprocess an owned physical plan";
    ++leaves;
  }
  CHECK(leaves) << "Whole-module synchronization ownership requires a local compilation domain";
}
// The driver validates this claim against every body and helper in the
// generated PTO unit before suppressing downstream insertion.
FunctionPtr MarkCompleteSyncUnit(const FunctionPtr& function) {
  auto marked = std::make_shared<Function>(*function);
  marked->attrs_.emplace_back(kAttrAutosyncWholeModule, true);
  return marked;
}
ProgramPtr PublishWholeModuleOutcome(const ProgramPtr& program) {
  for (const auto& [global, function] : program->functions_)
    if (IsOwnedLeaf(function))
      CHECK_SPAN(function->GetAttr<bool>(kAttrPyptoAutosync), function->span_)
          << "Whole-module synchronization ownership refused for " << function->name_ << ": "
          << function->GetAttr<std::string>(kAttrAutosyncFallbackReason);
  auto functions = program->functions_;
  for (auto& [global, function] : functions) {
    if (!IsOwnedLeaf(function)) continue;
    function = MarkCompleteSyncUnit(function);
  }
  return std::make_shared<Program>(functions, program->name_, program->span_);
}
bool HasPhysicalCommands(const sync::LoweredLogicalSync& result) {
  if (result.set_sites || result.wait_sites) return true;
  return std::any_of(result.physical_cases.begin(), result.physical_cases.end(), [](const auto& candidate) {
    return candidate.set_sites || candidate.wait_sites || candidate.barrier_sites;
  });
}
// Consuming every flag does not complete the last asynchronous payload.
// Whole-kernel ownership suppresses PTOAS's terminal drain, so explicitly
// discharge that obligation using the existing A2/A3 ALL-pipe primitive.
// Internal child lowering never calls this wrapper: a child may return pending
// payloads. This changes the invocation boundary, not the internal demand set.
FunctionPtr CompleteOwnedInvocation(const sync::LoweredLogicalSync& physical, const std::string& target) {
  const auto& function = physical.function;
  CHECK_SPAN(GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS, function->span_)
      << "Synchronization ownership requires PyPTO-placed storage";
  sync::CheckPhysicalSyncResult(function);
  const auto& execution = backend::RequireLocalSyncExecutionContract(target);
  for (const auto& plan : physical.physical_cases) {
    if (plan.region_resources) {
      CHECK(plan.region_resources->target == target && plan.region_resources->core == function->func_type_ &&
            plan.region_resources->terminal_completion_op == plan.terminal_completion_op)
          << "Physical synchronization resource summary differs from the invocation owner";
    }
    CHECK(plan.terminal_completion_op.empty() ||
          plan.terminal_completion_op == execution.terminal_completion_op)
        << "Physical synchronization plan names an incompatible terminal drain";
  }
  // Current leaf import admits a canonical terminal return. Reject fallthrough
  // rather than publish an ownership marker with an uncovered exit.
  auto body = As<SeqStmts>(function->body_);
  CHECK(body && !body->stmts_.empty() && As<ReturnStmt>(body->stmts_.back()))
      << "Invocation completion requires a canonical terminal return";
  class CompleteReturns : public sync::SyncStatementMutator {
    std::string core_;
    const char* completion_;

   public:
    explicit CompleteReturns(FunctionType type, const char* completion)
        : core_(type == FunctionType::AIC ? "aic" : "aiv"), completion_(completion) {}
    StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
      // Return operands are already computed Buffer/Tensor handles or scalars.
      // Do not move an effectful return expression past the completion cut.
      for (const auto& value : op->value_)
        CHECK(As<Var>(value) || As<ConstInt>(value) || As<ConstFloat>(value) || As<ConstBool>(value))
            << "Invocation completion requires evaluated return operands";
      auto completion = OpRegistry::GetInstance().Create(completion_, {}, {{"core_type", core_}}, op->span_);
      return std::make_shared<SeqStmts>(
          std::vector<StmtPtr>{std::make_shared<EvalStmt>(completion, op->span_), op}, op->span_);
    }
  } complete(function->func_type_, execution.terminal_completion_op);
  auto completed = MutableCopy(function);
  completed->body_ = complete.VisitStmt(function->body_);
  return sync::SyncOutcome(completed, true, "");
}
// Validate the requested original cuts in one statement occurrence walk before
// constructing mathematics. Pointer membership alone cannot detect a shared
// subtree appearing twice, and an accepted ancestor would hide a nested import.
class NativeChildScopeRequests : public IRVisitor {
 public:
  explicit NativeChildScopeRequests(const std::vector<ForStmtPtr>& scopes) {
    for (const auto& scope : scopes) {
      CHECK(scope) << "Native child preparation received a missing loop scope";
      CHECK_SPAN(occurrences_.emplace(scope.get(), 0).second, scope->span_)
          << "Native child preparation received duplicate loop scopes";
    }
  }
  void Validate(const FunctionPtr& function) {
    VisitFunction(function);
    for (const auto& [scope, count] : occurrences_) {
      CHECK_SPAN(count == 1, scope->span_)
          << "Native child scope must occur exactly once in the original function";
    }
  }
  void VisitStmt(const StmtPtr& statement) override {
    const auto loop = As<ForStmt>(statement);
    const auto selected = loop ? occurrences_.find(loop.get()) : occurrences_.end();
    if (selected != occurrences_.end()) {
      CHECK_SPAN(!inside_selected_, statement->span_)
          << "Native child preparation refuses overlapping requested scopes";
      ++selected->second;
      inside_selected_ = true;
    }
    IRVisitor::VisitStmt(statement);
    if (selected != occurrences_.end()) {
      inside_selected_ = false;
    }
  }
  void VisitExpr(const ExprPtr&) override {}

 private:
  std::unordered_map<const ForStmt*, size_t> occurrences_;
  bool inside_selected_ = false;
};

FunctionPtr InsertLogicalSync(const FunctionPtr& function, const std::string& target,
                              const sync::SyncParameterBounds& parameters,
                              std::optional<std::pair<int64_t, int64_t>> blocks,
                              std::optional<int64_t> launch_count,
                              sync::SyncExternalPolicy external_policy = sync::SyncExternalPolicy::Geometry) {
  if (blocks) {
    const auto invocation = sync::AnalyzeSyncInvocation(function, true, target, parameters, *blocks,
                                                        launch_count, external_policy);
    return invocation.cases.size() == 1
               ? sync::RealizeCompactSync(*invocation.cases.front().mathematics).function
               : sync::RealizeLogicalInvocation(invocation).function;
  }
  auto input = sync::ImportPlacedSync(function, true, target, parameters, blocks, nullptr, external_policy);
  return sync::RealizeCompactSync(sync::AnalyzeCompactSync(std::move(input))).function;
}

// Keep the selected conservative plan as the fallback for a refused rotating
// capture. In particular, an event palette refusal must retain previously
// proved first-overwrite services.
FunctionPtr RefineRegionalCaptures(const FunctionPtr& logical, const sync::ConservativeSyncAnalysis& analysis,
                                   const std::string& target, const sync::SyncParameterBounds& parameters,
                                   const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                   std::optional<int64_t> launch_count) {
  if (!analysis.RotatingCaptures()) {
    return logical;
  }
  const auto& capture = *analysis.RotatingCaptures();
  for (const bool reader_releases : {true, false}) {
    if (!reader_releases && capture.reader_releases.empty()) {
      break;
    }
    try {
      const auto revised = sync::CaptureRotatingPrefixes(logical, capture, reader_releases);
      if (revised != logical) {
        sync::CheckGeneratedLogicalSync(revised);
        const auto optimized = sync::OptimizeLogicalSync(revised);
        sync::LowerLogicalSync(optimized, target, std::nullopt, parameters, blocks, {},
                               sync::SyncExternalPolicy::Geometry, launch_count, {}, /*dry_run_only=*/true);
        return revised;
      }
    } catch (const pypto::ValueError&) {
      // Retain the earlier plan when the advanced releases or readiness
      // transport cannot be allocated with the rest of the function.
    }
  }
  return logical;
}

// A separate completion may need another directional event while the first
// is still live. Keep the full-prefix candidate if the palette or reuse
// certificate cannot realize the independently certified consumer choices.
FunctionPtr RefineConsumerPrefixes(const FunctionPtr& baseline,
                                   const sync::ConservativeSyncAnalysis& analysis, const std::string& target,
                                   const sync::SyncParameterBounds& parameters,
                                   const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                   std::optional<int64_t> launch_count) {
  if (!analysis.ConsumerPrefixes()) {
    return baseline;
  }
  try {
    const auto logical = sync::InsertConservativePrefixes(analysis, {}, /*use_consumer_prefixes=*/true);
    sync::CheckGeneratedLogicalSync(logical);
    sync::LowerLogicalSync(sync::OptimizeLogicalSync(logical), target, std::nullopt, parameters, blocks, {},
                           sync::SyncExternalPolicy::Geometry, launch_count, {}, /*dry_run_only=*/true);
    return logical;
  } catch (const pypto::ValueError&) {
    return baseline;
  }
}

FunctionPtr RefineConservativePrefixes(const FunctionPtr& baseline,
                                       const sync::ConservativeSyncAnalysis& analysis,
                                       const std::string& target, const sync::SyncParameterBounds& parameters,
                                       const std::optional<std::pair<int64_t, int64_t>>& blocks,
                                       std::optional<int64_t> launch_count) {
  const auto rotating = RefineRegionalCaptures(baseline, analysis, target, parameters, blocks, launch_count);
  if (rotating != baseline) {
    return rotating;
  }
  return RefineConsumerPrefixes(baseline, analysis, target, parameters, blocks, launch_count);
}

// Unified region-tree dispatcher (`AnalyzeRegion(U)` from Draft Section 8):
// - Explicit supplied children route straight to MixedCompose with those children.
// - When disjoint GM is proven, Exact runs first (supporting guarded static
//   IfStmts); if allow_regional_fallback is enabled and whole-function Exact
//   rejects any construct, MixedCompose promotes maximal Exact subregions cleanly.
// - Without disjoint GM under regional fallback, MixedCompose runs directly with
//   ReadOnlyProjection child discovery.
FunctionPtr AnalyzeRegionSync(
    const FunctionPtr& function, const std::string& target, bool disjoint_gm, bool allow_regional_fallback,
    const sync::SyncParameterBounds& parameters, std::optional<std::pair<int64_t, int64_t>> blocks,
    std::optional<int64_t> launch_count,
    const std::vector<std::shared_ptr<const sync::NativeSyncChild>>& accepted_children,
    const std::vector<std::shared_ptr<const sync::EventfulSyncChild>>& eventful_children,
    const sync::GmAliasPartition& gm_partition, sync::InvocationGmEvidence& gm) {
  if (!accepted_children.empty() || !eventful_children.empty()) {
    return sync::InsertConservativePrefixes(
        sync::AnalyzeConservativeSync(function, target, accepted_children, eventful_children, false, false));
  }
  if (disjoint_gm) {
    if (!allow_regional_fallback) {
      return InsertLogicalSync(BindLaunchCount(function, launch_count), target, parameters, blocks,
                               launch_count);
    }
    const auto owner = BindLaunchCount(function, launch_count);
    for (const auto policy :
         {sync::SyncExternalPolicy::Geometry, sync::SyncExternalPolicy::DisjointReadOnlyProjection}) {
      try {
        const auto logical = InsertLogicalSync(owner, target, parameters, blocks, launch_count, policy);
        // Prove physical realizability before selecting the precise owner.
        sync::LowerLogicalSync(sync::OptimizeLogicalSync(logical), target, std::nullopt, parameters, blocks,
                               {}, policy, launch_count, {}, /*dry_run_only=*/true);
        return logical;
      } catch (const pypto::ValueError&) {
        // Try the next qualified route before regional fallback.
      }
    }
  }
  CHECK(allow_regional_fallback) << "Regional synchronization fallback is unavailable under exact policy";
  std::map<VarPtr, int64_t> multiples;
  const auto aligned = [&](const ExprPtr& offset, int64_t divisor) {
    const auto& proof = gm.ProveDmaOffsetAlignment(offset, divisor);
    for (const auto& [formal, multiple] : proof.caller_multiples) {
      auto& required = multiples[formal];
      required = std::max(required, multiple);
    }
    return proof.aligned;
  };
  const auto regional_analysis =
      sync::AnalyzeConservativeSync(function, target, {}, {}, false, true, true, parameters, blocks,
                                    /*enable_loop_prefixes=*/true, nullptr, /*enable_precise_captures=*/false,
                                    /*choose_consumer_prefixes=*/true, gm_partition, aligned);
  const auto regional = sync::InsertConservativePrefixes(regional_analysis);
  FunctionPtr logical;
  std::set<size_t> isolated_gm;
  try {
    sync::LowerLogicalSync(sync::OptimizeLogicalSync(regional), target, std::nullopt, parameters, blocks, {},
                           sync::SyncExternalPolicy::Geometry, launch_count, {}, /*dry_run_only=*/true);
    logical =
        RefineConservativePrefixes(regional, regional_analysis, target, parameters, blocks, launch_count);
    isolated_gm = gm_partition.IsolatedFormals();
  } catch (const pypto::ValueError&) {
    multiples.clear();
    logical = sync::InsertConservativePrefixes(sync::AnalyzeConservativeSync(function, target, {}, {}, false,
                                                                             false, true, parameters, blocks,
                                                                             /*enable_loop_prefixes=*/false));
  }
  const auto required = OffsetRequirements(function, multiples, parameters, blocks);
  if (!required && isolated_gm.empty()) return logical;
  auto specialized = std::make_shared<Function>(*logical);
  if (required) specialized->attrs_.emplace_back(kRequiredDmaOffsets, required);
  if (!isolated_gm.empty())
    specialized->attrs_.emplace_back(kRequiredGmIsolation,
                                     std::vector<int32_t>(isolated_gm.begin(), isolated_gm.end()));
  return specialized;
}
}  // namespace

std::vector<std::shared_ptr<const sync::NativeSyncChild>> PrepareNativeSyncChildren(
    const FunctionPtr& function, const std::vector<ForStmtPtr>& scopes) {
  auto* context = PassContext::Current();
  CHECK(context && context->GetAutoSyncDisjointGM())
      << "Native child preparation requires the explicit disjoint GM argument contract";
  CHECK(function) << "Native child preparation requires an original function";
  CHECK_SPAN(IsOwnedLeaf(function), function->span_)
      << "Native child preparation requires an owned local leaf";
  CHECK_SPAN(function->ir_stage_ == FunctionIRStage::Buffer &&
                 GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS,
             function->span_)
      << "Native child preparation requires physically placed Buffer IR";
  CheckLogicalSync(function);
  CHECK_SPAN(!sync::HasLogicalSync(function), function->span_)
      << "Native child preparation refuses preexisting logical synchronization";
  if (scopes.empty()) {
    return {};  // No evidence is exported; in particular this proves no empty plan.
  }
  NativeChildScopeRequests(scopes).Validate(function);
  const auto target = context->GetBackendHandler()->GetPtoTargetArch();
  // One explicit whole-root request, not detached scope analysis or automatic
  // backend search. Every returned capability shares this immutable result.
  auto input = sync::ImportPlacedSync(function, context->GetAutoSyncDisjointGM(), target);
  const auto mathematics = sync::AnalyzeCompactSync(std::move(input));
  std::vector<std::shared_ptr<const sync::NativeSyncChild>> children;
  children.reserve(scopes.size());
  for (const auto& scope : scopes) {
    auto exported = sync::ExportNativeSyncChild(mathematics, scope, target);
    CHECK_SPAN(exported.child, scope->span_)
        << "Native child export unavailable (" << sync::NativeSyncChildStatusName(exported.status)
        << "): " << exported.reason;
    children.push_back(std::move(exported.child));
  }
  return children;
}

std::vector<std::shared_ptr<const sync::EventfulSyncChild>> PrepareEventfulSyncChildren(
    const FunctionPtr& function, const std::vector<ForStmtPtr>& scopes) {
  auto* context = PassContext::Current();
  CHECK(context && function) << "Eventful child preparation requires an original function and active context";
  CHECK_SPAN(IsOwnedLeaf(function) && function->ir_stage_ == FunctionIRStage::Buffer &&
                 GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS,
             function->span_)
      << "Eventful child preparation requires a physically placed local Buffer owner";
  CheckLogicalSync(function);
  CHECK(!sync::HasLogicalSync(function)) << "Eventful child preparation requires original payload IR";
  if (scopes.empty()) return {};
  NativeChildScopeRequests(scopes).Validate(function);
  const auto target = context->GetBackendHandler()->GetPtoTargetArch();
  std::vector<std::shared_ptr<const sync::EventfulSyncChild>> children;
  children.reserve(scopes.size());
  const sync::SyncRegionBindings bindings(function, target);
  for (const auto& scope : scopes)
    children.push_back(sync::PrepareEventfulSyncChild(function, scope, target, bindings));
  return children;
}

Pass InsertSync(std::vector<std::shared_ptr<const sync::NativeSyncChild>> accepted_children,
                std::vector<std::shared_ptr<const sync::EventfulSyncChild>> eventful_children) {
  // Invocation evidence belongs to this program, never to a process-global
  // sidecar. Standalone failure leaves the immutable input program untouched.
  return CreateProgramPass(
      [accepted_children = std::move(accepted_children),
       eventful_children = std::move(eventful_children)](const ProgramPtr& program) {
        auto* context = PassContext::Current();
        CHECK(context &&
              (context->GetAutoSyncPolicy() == "conservative_prefix" || context->GetAutoSyncDisjointGM()))
            << "InsertSync requires the explicit disjoint GM argument contract";
        const auto target = context->GetBackendHandler()->GetPtoTargetArch();
        const bool prefix = context->GetAutoSyncPolicy() == "conservative_prefix";
        CHECK(prefix || (accepted_children.empty() && eventful_children.empty()))
            << "Accepted synchronization children require the explicit conservative_prefix policy";
        // Validate the complete request before constructing any transformed
        // function. Names or a structurally equivalent clone cannot authorize
        // reuse of retained coordinates, placement, or caller evidence.
        std::unordered_map<const Function*, size_t> owner_counts;
        if (!accepted_children.empty() || !eventful_children.empty())
          for (const auto& [global, function] : program->functions_) ++owner_counts[function.get()];
        std::unordered_map<const Function*, std::vector<std::shared_ptr<const sync::NativeSyncChild>>>
            children_by_owner;
        std::unordered_map<const Function*, std::unordered_set<const ForStmt*>> requested_scopes;
        for (const auto& child : accepted_children) {
          CHECK(child) << "InsertSync received an unavailable child capability";
          const auto& owner = child->Owner();
          const auto found = owner_counts.find(owner.get());
          CHECK(found != owner_counts.end() && found->second == 1)
              << "InsertSync accepted child has no unique original owner in this program";
          CHECK(IsOwnedLeaf(owner)) << "InsertSync accepted child requires an owned local leaf";
          child->ValidateFor(owner, target);
          CHECK(requested_scopes[owner.get()].insert(child->Scope().get()).second)
              << "InsertSync received duplicate accepted child scopes";
          children_by_owner[owner.get()].push_back(child);
        }
        std::unordered_map<const Function*, std::vector<std::shared_ptr<const sync::EventfulSyncChild>>>
            eventful_by_owner;
        for (const auto& child : eventful_children) {
          CHECK(child) << "InsertSync received an unavailable eventful child capability";
          const auto& owner = child->Owner();
          const auto found = owner_counts.find(owner.get());
          CHECK(found != owner_counts.end() && found->second == 1)
              << "InsertSync eventful child has no unique original owner";
          child->ValidateFor(owner, target);
          CHECK(requested_scopes[owner.get()].insert(child->Scope().get()).second)
              << "InsertSync received duplicate accepted child scopes";
          eventful_by_owner[owner.get()].push_back(child);
        }
        const std::vector<std::shared_ptr<const sync::NativeSyncChild>> no_children;
        const std::vector<std::shared_ptr<const sync::EventfulSyncChild>> no_eventful;
        const auto evidence = sync::CollectSyncInvocationEvidence(program);
        sync::InvocationGmEvidence gm(program, evidence);
        auto functions = program->functions_;
        for (auto& [global, function] : functions) {
          CheckLogicalSync(function);
          CHECK(!sync::HasLogicalSync(function)) << "InsertSync refuses preexisting logical synchronization";
          if (!IsOwnedLeaf(function)) continue;
          CHECK(function->ir_stage_ == FunctionIRStage::Buffer &&
                GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS)
              << "InsertSync requires physically placed Buffer IR";
          const auto found = children_by_owner.find(function.get());
          const auto& children = found == children_by_owner.end() ? no_children : found->second;
          const auto events = eventful_by_owner.find(function.get());
          const auto& eventful = events == eventful_by_owner.end() ? no_eventful : events->second;
          auto bounds = evidence.parameters.find(global->name_);
          const auto parameters =
              bounds == evidence.parameters.end() ? sync::SyncParameterBounds{} : bounds->second;
          auto block = evidence.block_indices.find(global->name_);
          const auto blocks =
              block == evidence.block_indices.end() ? std::nullopt : std::make_optional(block->second);
          const auto owner =
              children.empty() && eventful.empty() ? ElideDominatedValidityGuards(function) : function;
          const auto gm_partition =
              prefix && !context->GetAutoSyncDisjointGM() && children.empty() && eventful.empty()
                  ? gm.OrdinaryGmPartition(function)
                  : sync::GmAliasPartition{};
          function = AnalyzeRegionSync(owner, target, context->GetAutoSyncDisjointGM(), prefix, parameters,
                                       blocks, FixedLaunchCount(evidence, global->name_), children, eventful,
                                       gm_partition, gm);
          sync::CheckGeneratedLogicalSync(function);
        }
        return std::make_shared<Program>(functions, program->name_, program->span_);
      },
      "InsertSync", PassProperties{.produced = {IRProperty::LogicalSyncValid}});
}

Pass OptimizeSync() {
  return CreateProgramPass(
      [](const ProgramPtr& program) {
        auto functions = program->functions_;
        for (auto& [global, function] : functions) function = sync::OptimizeLogicalSync(function);
        return std::make_shared<Program>(functions, program->name_, program->span_);
      },
      "OptimizeSync", PassProperties{.produced = {IRProperty::LogicalSyncValid}});
}

Pass LowerSync(bool require_whole_module) {
  return CreateProgramPass(
      [require_whole_module](const ProgramPtr& program) {
        if (require_whole_module) CheckWholeModuleScope(program);
        // Re-establish caller facts from this token program. Neither insertion's
        // old analysis nor a process-global sidecar authorizes physical lowering.
        for (const auto& [global, function] : program->functions_) CheckLogicalSync(function);
        auto* context = PassContext::Current();
        CHECK(context) << "LowerSync requires a target PassContext";
        const bool disjoint_gm = context->GetAutoSyncDisjointGM();
        bool needs_occurrences = false;
        for (const auto& [global, function] : program->functions_)
          needs_occurrences |= function->HasAttr(kRequiredDmaOffsets) ||
                               function->HasAttr(kRequiredGmIsolation) ||
                               (IsOwnedLeaf(function) && sync::HasLogicalSync(function) &&
                                (disjoint_gm || !sync::HasOnlyClosedPrefixSyntax(function) ||
                                 sync::HasClosedSyncChild(function)));
        const auto evidence =
            needs_occurrences ? sync::CollectSyncInvocationEvidence(program) : sync::SyncInvocationEvidence{};
        sync::InvocationGmEvidence gm(program, evidence);
        auto functions = program->functions_;
        for (auto& [global, function] : functions) {
          if (!IsOwnedLeaf(function)) continue;
          if (function->HasAttr(kRequiredGmIsolation)) {
            const auto required = function->GetAttr<std::vector<int32_t>>(kRequiredGmIsolation);
            const auto partition = gm.OrdinaryGmPartition(function);
            const auto& proved = partition.IsolatedFormals();
            CHECK(!required.empty() &&
                  std::includes(proved.begin(), proved.end(), required.begin(), required.end()))
                << "LowerSync requires original caller-proved GM separation";
          }
          auto bound = evidence.parameters.find(global->name_);
          const auto parameters =
              bound == evidence.parameters.end() ? sync::SyncParameterBounds{} : bound->second;
          auto block = evidence.block_indices.find(global->name_);
          const auto blocks =
              block == evidence.block_indices.end() ? std::nullopt : std::make_optional(block->second);
          if (function->HasAttr(kRequiredDmaOffsets)) {
            CHECK(ProvesOffsetRequirements(function, parameters, blocks, gm))
                << "LowerSync requires original caller-proved DMA offset alignment and bounds";
          }
          if (function->HasAttr(kRequiredDmaOffsets) || function->HasAttr(kRequiredGmIsolation)) {
            auto checked = std::make_shared<Function>(*function);
            auto& attrs = checked->attrs_;
            attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                                       [](const auto& a) {
                                         return a.first == kRequiredDmaOffsets ||
                                                a.first == kRequiredGmIsolation;
                                       }),
                        attrs.end());
            function = std::move(checked);
          }
          if (!require_whole_module && function->GetAttr<bool>(kAttrPyptoAutosync) &&
              !sync::HasLogicalSync(function)) {
            continue;
          }
          const bool payloads =
              require_whole_module &&
              sync::QualifyLocalSyncInvocation(function, context->GetBackendHandler()->GetPtoTargetArch());
          const auto target = context->GetBackendHandler()->GetPtoTargetArch();
          const auto launch_count = FixedLaunchCount(evidence, global->name_);
          const auto lower = [&](sync::SyncExternalPolicy policy) {
            return sync::LowerLogicalSync(function, target, std::nullopt, parameters, blocks,
                                          sync::physical::LocalSyncSchedulePolicy(), policy, launch_count, {},
                                          /*dry_run_only=*/false, /*complete_invocation=*/true);
          };
          const auto result = [&] {
            try {
              return lower(sync::SyncExternalPolicy::Geometry);
            } catch (const pypto::ValueError&) {
              if (!disjoint_gm || context->GetAutoSyncPolicy() != "conservative_prefix" ||
                  sync::HasClosedSyncChild(function)) {
                throw;
              }
              return lower(sync::SyncExternalPolicy::DisjointReadOnlyProjection);
            }
          }();
          if (require_whole_module && !payloads && !HasPhysicalCommands(result)) {
            function = sync::SyncOutcome(result.function, true, "");
          } else if (!require_whole_module && (!result.set_sites || !result.wait_sites)) {
            if (!HasPhysicalCommands(result)) {
              function = result.function;
            } else {
              // PTOAS can add storage synchronization, but a supplied token may
              // order independent payloads. Preserve the barrier at its lowered cut.
              function = sync::SyncOutcome(result.function, false,
                                           "Candidate has no SET/WAIT marker; preserve lowered barriers");
            }
          } else {
            function = CompleteOwnedInvocation(result, target);
          }
        }
        auto result = std::make_shared<Program>(functions, program->name_, program->span_);
        return require_whole_module ? PublishWholeModuleOutcome(result) : result;
      },
      "LowerSync", PassProperties{.produced = {IRProperty::LogicalSyncValid}});
}

namespace {
std::string PlacedBufferFallback(const FunctionPtr& function, const PassContext* ctx) {
  std::string reason = "PyPTO synchronization requires physically placed Buffer IR";
  if (function->HasAttr(kAttrBufferAdmissionProperty)) {
    reason += "; first obligation: " + function->GetAttr<std::string>(kAttrBufferAdmissionStage) + "/" +
              function->GetAttr<std::string>(kAttrBufferAdmissionProperty) + " at " +
              function->GetAttr<std::string>(kAttrBufferAdmissionOperation);
    const auto location = function->GetAttr<std::string>(kAttrBufferAdmissionLocation);
    if (!location.empty()) {
      reason += " (" + location + ")";
    }
  }
  if (ctx->GetBackendHandler()->GetPtoTargetArch() == "a2a3") {
    const auto peer = cross_core_pipe::AnalyzeConsumerFifo(function);
    if (peer.has_transport) {
      if (!peer.unavailable.empty()) {
        reason += "; native peer FIFO proof unavailable: " + peer.unavailable;
      } else {
        for (const auto& [id, capacity] : peer.capacities) {
          const auto& storage = capacity.storage;
          reason += "; native peer FIFO pipe id " + std::to_string(id) + " has peak marker depth " +
                    std::to_string(capacity.required) + ", declared local capacity " +
                    std::to_string(storage.local_slots) + ", " + std::to_string(storage.slot_bytes) +
                    "-byte slot stride in " + MemorySpaceToString(storage.space) + " via " +
                    PipeTypeToString(storage.issue_pipe);
          if (storage.placed_base) {
            reason += ", reserve bytes [" + std::to_string(*storage.placed_base) + ", " +
                      std::to_string(*storage.placed_base + storage.reserve_bytes) + ")";
          }
        }
      }
      reason += "; native peer borrows require local DMA readiness and release ordering";
    }
  }
  return reason;
}
}  // namespace

Pass RealizeSync(bool require_whole_module) {
  auto transform = [require_whole_module](
                       const FunctionPtr& function, const sync::SyncParameterBounds& bounds,
                       const std::optional<std::pair<int64_t, int64_t>>& block_bounds,
                       std::optional<int64_t> block_count, sync::InvocationGmEvidence& gm) -> FunctionPtr {
    if (!IsInCoreType(function->func_type_)) return function;
    // These functions do not enter PTO code generation; their external owner
    // remains responsible for synchronization. Do not claim PTOAS delegation.
    if (function->requires_runtime_binding_ || function->HasAttr(kAttrExternalSource) ||
        function->HasAttr(kAttrBuiltinTemplateDir))
      return function;
    auto* ctx = PassContext::Current();
    CHECK(ctx && ctx->GetEnablePyptoAutoSync()) << "RealizeSync requires enable_pypto_autosync=True";
    if (function->func_type_ != FunctionType::AIC && function->func_type_ != FunctionType::AIV)
      return sync::SyncOutcome(function, false, "PyPTO synchronization supports only AIC/AIV leaves");
    if (function->ir_stage_ != FunctionIRStage::Buffer ||
        GetFunctionMemoryPlanner(function) == MemoryPlanner::PtoAS) {
      return sync::SyncOutcome(function, false, PlacedBufferFallback(function, ctx));
    }
    const bool prefix = ctx->GetAutoSyncPolicy() == "conservative_prefix";
    const bool disjoint_gm = ctx->GetAutoSyncDisjointGM();
    if (!prefix && !disjoint_gm)
      return sync::SyncOutcome(function, false, "Disjoint GM argument contract was not supplied");
    auto target = ctx->GetBackendHandler()->GetPtoTargetArch();
    if (target != "a2a3")
      return sync::SyncOutcome(function, false,
                               "PyPTO physical synchronization supports only manual a2a3 macros");
    // Only publish after complete analysis AND realization. A qualification or
    // resource refusal returns the original body, never partially emitted IR.
    // Internal errors are deliberately not caught. The strict retained-result
    // APIs still throw on these user-facing input/proof refusals.
    auto realize_logical = [&](const FunctionPtr& logical,
                               sync::SyncExternalPolicy policy =
                                   sync::SyncExternalPolicy::Geometry) -> FunctionPtr {
      sync::CheckGeneratedLogicalSync(logical);
      const auto optimized = sync::OptimizeLogicalSync(logical);
      sync::CheckGeneratedLogicalSync(optimized);
      const auto physical =
          sync::LowerLogicalSync(optimized, target, std::nullopt, bounds, block_bounds,
                                 sync::physical::LocalSyncSchedulePolicy(), policy, block_count, {},
                                 /*dry_run_only=*/false, /*complete_invocation=*/true);
      // PTOAS recognizes literal flags, not empty plans or barriers, as manual
      // ownership. Do not fabricate a dummy flag or mix partial ownership.
      if (!require_whole_module && (!physical.set_sites || !physical.wait_sites))
        return sync::SyncOutcome(function, false,
                                 "Candidate has no SET/WAIT marker; delegate the original kernel");
      if (require_whole_module && !sync::QualifyLocalSyncInvocation(optimized, target) &&
          !HasPhysicalCommands(physical))
        return sync::SyncOutcome(physical.function, true, "");
      return CompleteOwnedInvocation(physical, target);
    };
    auto realize = [&](const FunctionPtr& candidate) -> FunctionPtr {
      if (disjoint_gm) {
        const auto owner = BindLaunchCount(candidate, block_count);
        try {
          return realize_logical(InsertLogicalSync(owner, target, bounds, block_bounds, block_count));
        } catch (const pypto::ValueError&) {
          if (!prefix) throw;
        }
        constexpr auto projection = sync::SyncExternalPolicy::DisjointReadOnlyProjection;
        try {
          return realize_logical(
              InsertLogicalSync(owner, target, bounds, block_bounds, block_count, projection), projection);
        } catch (const pypto::ValueError&) {
          // Fall through to the conservative regional policy.
        }
      }
      try {
        const auto gm_partition = disjoint_gm ? sync::GmAliasPartition{} : gm.OrdinaryGmPartition(function);
        const auto regional_analysis = sync::AnalyzeConservativeSync(
            candidate, target, {}, {}, false, true, true, bounds, block_bounds,
            /*enable_loop_prefixes=*/true, nullptr,
            /*enable_precise_captures=*/false, /*choose_consumer_prefixes=*/true, gm_partition,
            [&](const ExprPtr& offset, int64_t divisor) {
              return gm.ProveDmaOffsetAlignment(offset, divisor).aligned;
            });
        const auto regional_logical = sync::InsertConservativePrefixes(regional_analysis);
        const auto refined = RefineConservativePrefixes(regional_logical, regional_analysis, target, bounds,
                                                        block_bounds, block_count);
        if (refined != regional_logical) {
          try {
            return realize_logical(refined);
          } catch (const pypto::ValueError&) {
            // Keep independently certified regional services if realization refuses the refinement.
          }
        }
        return realize_logical(regional_logical);
      } catch (const pypto::ValueError&) {
        const auto fallback_logical = sync::InsertConservativePrefixes(
            sync::AnalyzeConservativeSync(candidate, target, {}, {}, false, false, true, bounds, block_bounds,
                                          /*enable_loop_prefixes=*/false));
        return realize_logical(fallback_logical);
      }
    };
    try {
      const auto candidate = ElideDominatedValidityGuards(function);
      try {
        if (auto selected = sync::SelectRowBroadcastWorkspace(candidate, *ctx->GetBackend())) {
          auto physical = realize(selected);
          if (physical->GetAttr<bool>(kAttrPyptoAutosync)) return physical;
        }
      } catch (const pypto::ValueError&) {
        // Retry the original native calls if selection or realization refuses.
      }
      return realize(candidate);
    } catch (const pypto::ValueError& error) {
      return sync::SyncOutcome(function, false, error.what());
    }
  };
  // Range evidence belongs to this closed program's call sites, not mutable
  // function metadata. Do not infer bounds when the standalone API has none.
  return CreateProgramPass(
      [transform, require_whole_module](const ProgramPtr& program) {
        if (require_whole_module) CheckWholeModuleScope(program);
        // Never delegate unresolved logical IR or reprocess an owned physical
        // plan, even when an earlier eligibility test would skip that function.
        for (const auto& [global, function] : program->functions_) {
          CHECK(!sync::HasLogicalSync(function))
              << "RealizeSync refuses preexisting logical synchronization; use LowerSync";
          CHECK(!function->GetAttr<bool>(kAttrPyptoAutosync))
              << "RealizeSync cannot reprocess an owned physical plan";
        }
        auto evidence = sync::CollectSyncInvocationEvidence(program);
        sync::InvocationGmEvidence gm(program, evidence);
        auto functions = program->functions_;
        std::set<std::string> paired;
        const auto* context = PassContext::Current();
        if (context && context->GetBackendHandler()->GetPtoTargetArch() == "a2a3" &&
            context->GetEnablePyptoAutoSync() && context->GetEnableBufferIR() &&
            context->GetMemoryPlanner() != MemoryPlanner::PtoAS &&
            context->GetAutoSyncPolicy() == "conservative_prefix") {
          for (const auto& decision : sync::PlanPeerLocalUnits(program, evidence, gm)) {
            const auto& fn = decision.function;
            if (!IsOwnedLeaf(fn)) continue;
            paired.insert(fn->name_);
            auto& candidate = functions.at(program->GetGlobalVar(fn->name_));
            candidate = decision.fallback_reason.empty()
                            ? MarkCompleteSyncUnit(sync::SyncOutcome(fn, true, ""))
                            : sync::SyncOutcome(fn, false, decision.fallback_reason);
          }
        }
        for (auto& [global, function] : functions) {
          if (paired.count(function->name_)) continue;
          auto block = evidence.block_indices.find(global->name_);
          function = transform(
              function, evidence.parameters[global->name_],
              block == evidence.block_indices.end() ? std::nullopt : std::make_optional(block->second),
              FixedLaunchCount(evidence, global->name_), gm);
        }
        auto result = std::make_shared<Program>(functions, program->name_, program->span_);
        return require_whole_module ? PublishWholeModuleOutcome(result) : result;
      },
      "RealizeSync", PassProperties{});
}
}  // namespace pypto::ir::pass
