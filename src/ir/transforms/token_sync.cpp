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
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/core/logging.h"
#include "pypto/ir/function.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/simplify.h"
#include "pypto/ir/verifier/sync.h"
#include "pypto/sync/resource_catalog.h"
#include "src/ir/transforms/a5_dma_pilot.h"
#include "src/ir/transforms/utils/a5_resident_sync.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/ordinary_sync.h"
#include "src/ir/transforms/utils/peer_fifo_pair.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_schedule.h"
#include "src/ir/transforms/utils/placed_native_workspace.h"
#include "src/ir/transforms/utils/region_sequence.h"
#include "src/ir/transforms/utils/rotating_prefix_sync.h"
#include "src/ir/transforms/utils/scoped_logical_sync.h"
#include "src/ir/transforms/utils/staged_sync_plan.h"
#include "src/ir/transforms/utils/sync_gm_invocation.h"
#include "src/ir/transforms/utils/sync_invocation_domains.h"
#include "src/ir/transforms/utils/sync_region_boundary.h"
#include "src/ir/transforms/utils/sync_region_import.h"
#include "src/ir/transforms/utils/sync_resource_contract.h"
#include "src/ir/transforms/utils/sync_statement_rewrite.h"
#include "src/ir/transforms/utils/token_sync_lowering.h"

namespace pypto::ir::pass {

const char* OrdinarySyncStageName(OrdinarySyncStage stage) {
  switch (stage) {
    case OrdinarySyncStage::Analysis:
      return "analysis";
    case OrdinarySyncStage::LogicalExport:
      return "logical export";
    case OrdinarySyncStage::PhysicalBinding:
      return "physical binding";
    case OrdinarySyncStage::Ownership:
      return "ownership";
    case OrdinarySyncStage::Ready:
      return "ready";
  }
  INTERNAL_UNREACHABLE << "Unknown ordinary synchronization stage";
}

const OrdinarySyncAttempt* OrdinarySyncReport::FirstRefusal() const {
  const auto found = std::find_if(attempts.begin(), attempts.end(),
                                  [](const auto& attempt) { return !attempt.reason.empty(); });
  return found == attempts.end() ? nullptr : &*found;
}

namespace {

// Logical recipes and portable plans carry the catalog identifier. Resolve it
// against the selected backend before passing it to a plan importer.
const std::string& LocalSyncTarget(const backend::Backend& selected) {
  backend::RequireLocalSyncExecutionContract(selected);
  const auto& target = selected.RequireExtension<::pypto::sync::ResourceCatalog>().GetTarget();
  CHECK(backend::FindBackendForPtoTarget(target) == &selected)
      << "Local synchronization target does not identify the selected backend: " << target;
  return target;
}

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

using Bounds = std::pair<int64_t, int64_t>;

// Numeric pairs identify leaf formals and their required element alignment.
// Triples retain inclusive caller bounds (-1 is the launch index and -2 the exact launch count). A proof for
// a body-local expression can depend on formals; only the latter live at entry.
ExprPtr InvocationRequirements(const FunctionPtr& function, const std::map<VarPtr, int64_t>& multiples,
                               const sync::SyncParameterBounds& parameters,
                               const std::optional<Bounds>& blocks,
                               std::optional<int64_t> launch_count = std::nullopt,
                               const sync::SyncGmRowCoverage* row_coverage = nullptr) {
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
  if (launch_count) add_hull(-2, {*launch_count, *launch_count});
  if (row_coverage) {
    for (const auto& [key, upper] : *row_coverage) {
      const auto [tensor, origin, active] = key;
      rows.push_back(
          std::make_shared<MakeTuple>(std::vector<ExprPtr>{MakeIndexConst(tensor), MakeIndexConst(origin),
                                                           MakeIndexConst(active), MakeIndexConst(upper)},
                                      span));
    }
  }
  return rows.empty() ? nullptr : std::make_shared<MakeTuple>(std::move(rows), span);
}

bool ProvesInvocationRequirements(const FunctionPtr& function, const sync::SyncParameterBounds& parameters,
                                  const std::optional<Bounds>& blocks, std::optional<int64_t> launch_count,
                                  sync::InvocationGmEvidence& gm, const sync::SyncGmRowCoverage* coverage) {
  const auto required = As<MakeTuple>(function->GetAttr<ExprPtr>(kAttrAutosyncRequiredInvocationFacts));
  if (!required || required->elements_.empty()) return false;
  const auto formal = [&](int64_t index) -> VarPtr {
    if (index < 0 || static_cast<size_t>(index) >= function->params_.size()) return nullptr;
    return function->params_[index];
  };
  std::set<int64_t> alignments, ranges;
  std::set<sync::SyncGmRowCoverage::key_type> row_keys;
  for (const auto& entry : required->elements_) {
    const auto row = As<MakeTuple>(entry);
    if (!row || row->elements_.size() < 2 || row->elements_.size() > 4) return false;
    std::array<int64_t, 4> values{};
    const auto count = row->elements_.size();
    for (size_t i = 0; i < count; ++i) {
      const auto literal = As<ConstInt>(row->elements_[i]);
      if (!literal || GetScalarDtype(literal) != DataType::INDEX) return false;
      values[i] = literal->value_;
    }
    const auto [index, value, high, extent] = values;
    const auto param = formal(index);
    if (count == 2) {
      if (value <= 0 || (value & (value - 1)) || !param || !As<ScalarType>(param->GetType()) ||
          !alignments.insert(index).second || !gm.ProveDmaOffsetAlignment(param, value).aligned)
        return false;
    } else if (count == 4) {
      const auto origin = formal(value), active = formal(high);
      if (!coverage || !param || !As<TensorType>(param->GetType()) || !origin ||
          !As<ScalarType>(origin->GetType()) || !active || !As<ScalarType>(active->GetType()) || extent < 0) {
        return false;
      }
      const sync::SyncGmRowCoverage::key_type key{index, value, high};
      const auto found = coverage->find(key);
      if (!row_keys.insert(key).second || found == coverage->end() || found->second > extent) {
        return false;
      }
    } else {
      if (index < -2 || value < 0 || value > high || !ranges.insert(index).second) return false;
      if (index == -2) {
        if (!launch_count || value == 0 || *launch_count != value || *launch_count != high) return false;
        continue;
      }
      auto hull = blocks;
      if (index >= 0) {
        const auto it = parameters.find(static_cast<size_t>(index));
        if (!param || !As<ScalarType>(param->GetType()) || it == parameters.end()) return false;
        hull = it->second;
      }
      if (!hull || hull->first < value || hull->second > high) return false;
    }
  }
  return true;
}

void BindGmRequirement(Function& staged, const char* attr, const std::set<size_t>& required) {
  if (!required.empty()) {
    staged.attrs_.emplace_back(attr, std::vector<int32_t>(required.begin(), required.end()));
  }
}

bool ProvesGmRequirement(const FunctionPtr& function, const char* attr, const std::set<size_t>& proved) {
  if (!function->HasAttr(attr)) return true;
  const auto required = function->GetAttr<std::vector<int32_t>>(attr);
  return !required.empty() && std::is_sorted(required.begin(), required.end()) &&
         std::adjacent_find(required.begin(), required.end()) == required.end() && required.front() >= 0 &&
         std::includes(proved.begin(), proved.end(), required.begin(), required.end());
}

bool IsStagedInvocationAttr(const std::string& key) {
  return key == kAttrAutosyncRequiredInvocationFacts || key == kAttrAutosyncRequiredGmIsolation ||
         key == kAttrAutosyncRequiredCachedReads || key == kAttrAutosyncLogicalExternalProjection ||
         key == kAttrAutosyncStagedSchemaVersion || key == kAttrAutosyncStagedTarget ||
         key == kAttrAutosyncStagedResources;
}

void CheckUniqueStagedInvocationAttrs(const FunctionPtr& function) {
  std::set<std::string> seen;
  for (const auto& [key, value] : function->attrs_) {
    CHECK(!IsStagedInvocationAttr(key) || seen.insert(key).second)
        << "Duplicate staged synchronization attribute: " << key;
  }
}

bool IsOwnedLeaf(const FunctionPtr& function) {
  return (function->func_type_ == FunctionType::AIC || function->func_type_ == FunctionType::AIV) &&
         !function->requires_runtime_binding_ && !function->HasAttr(kAttrExternalSource) &&
         !function->HasAttr(kAttrBuiltinTemplateDir);
}
// Device calls and group members are emitted with another local domain.
class A5NonStandaloneMembers : public IRVisitor {
 public:
  std::set<std::string> names;
 protected:
  void VisitExpr_(const CallPtr& call) override {
    if (const auto global = As<GlobalVar>(call->op_)) {
      names.insert(global->name_);
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr& submit) override {
    if (const auto global = As<GlobalVar>(submit->op_)) {
      names.insert(global->name_);
    }
    IRVisitor::VisitExpr_(submit);
  }
};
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
        type == FunctionType::Spmd || sync::IsHostOrchestrator(function))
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
  if (function->GetAttr<bool>(kAttrAutosyncWholeModule, false)) return function;
  auto marked = std::make_shared<Function>(*function);
  auto& attrs = marked->attrs_;
  attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                             [](const auto& attr) { return attr.first == kAttrAutosyncWholeModule; }),
              attrs.end());
  attrs.emplace_back(kAttrAutosyncWholeModule, true);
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
FunctionPtr CompleteOwnedInvocation(const sync::LoweredLogicalSync& physical,
                                    const backend::Backend& selected, const std::string& planner) {
  const auto& function = physical.function;
  CHECK_SPAN(GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS, function->span_)
      << "Synchronization ownership requires PyPTO-placed storage";
  sync::CheckPhysicalSyncResult(function);
  const auto& execution = backend::RequireLocalSyncExecutionContract(selected);
  const auto& target = selected.RequireExtension<::pypto::sync::ResourceCatalog>().GetTarget();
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
  return sync::SyncOutcome(completed, true, "", planner);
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

// The staged and fused entry points and the authored endpoint projection use
// the same local driver. A projected endpoint supplies its unit's stronger
// ownership and resource constraints. Separate stages retain completed proofs.
struct OrdinarySyncEvidence {
  const sync::SyncParameterBounds& parameters;
  const std::optional<Bounds>& blocks;
  std::optional<int64_t> launch_count;
  sync::InvocationGmEvidence& gm;
  const sync::SyncGmRowCoverage* row_coverage = nullptr;
};

const sync::SyncGmRowCoverage* GmRowCoverage(const sync::SyncInvocationEvidence& evidence,
                                             const std::string& name) {
  const auto row = evidence.gm_row_coverage.find(name);
  return row == evidence.gm_row_coverage.end() ? nullptr : &row->second;
}

std::string DescribeRefusal(const OrdinarySyncAttempt& attempt) {
  return attempt.candidate + " " + OrdinarySyncStageName(attempt.stage) + ": " + attempt.reason;
}

class OrdinarySyncDriver {
 public:
  OrdinarySyncDriver(const PassContext& context, OrdinarySyncEvidence evidence, bool bind_physical,
                     bool require_whole_module, std::optional<std::vector<int>> eligible_ids,
                     const sync::SyncNativeReservations& native_reservations = {}, bool exact_region = false,
                     std::optional<bool> audit_regional_workspace = std::nullopt,
                     const sync::SyncSchedulePolicy* audit_schedule = nullptr)
      : context_(context),
        evidence_(evidence),
        target_(LocalSyncTarget(*context.GetBackend())),
        prefix_(!exact_region &&
                sync::ParseAutoSyncPolicy(context.GetAutoSyncPolicy()) == sync::AutoSyncPolicy::ConservativePrefix),
        bind_physical_(bind_physical),
        require_whole_module_(require_whole_module),
        eligible_ids_(std::move(eligible_ids)),
        native_reservations_(native_reservations),
        exact_region_(exact_region),
        audit_regional_workspace_(audit_regional_workspace),
        audit_schedule_(audit_schedule) {}

  OrdinarySyncReport Run(const FunctionPtr& original, const sync::GmAliasPartition* local_gm = nullptr) {
    const auto owner = ElideDominatedValidityGuards(original);
    generated_sync_source_ = owner;
    try {
      gm_partition_ = local_gm ? *local_gm
                               : evidence_.gm.OrdinaryGmPartition(original, context_.GetAutoSyncDisjointGM());
      CHECK(gm_partition_.CachedReadRefusal().empty()) << gm_partition_.CachedReadRefusal();
    } catch (const pypto::ValueError& error) {
      auto& attempt = Begin("caller GM separation");
      Refuse(attempt, error);
      if (bind_physical_) {
        report_.function = sync::SyncOutcome(original, false, DescribeRefusal(attempt));
      }
      return std::move(report_);
    }

    FunctionPtr workspace;
    try {
      if (!exact_region_ && audit_regional_workspace_.value_or(true)) {
        workspace = sync::SelectRowBroadcastWorkspace(owner, *context_.GetBackend());
      }
    } catch (const pypto::ValueError& error) {
      Refuse(Begin("row broadcast workspace"), error);
    }
    if (workspace) {
      workspace_ = true;
      TryOwner(workspace);
    }
    if (!report_.function && !audit_regional_workspace_.value_or(false)) {
      workspace_ = false;
      TryOwner(owner);
    }
    if (audit_regional_workspace_.value_or(false) && !workspace && report_.attempts.empty()) {
      Begin("row broadcast workspace").reason = "No qualified row broadcast workspace for this owner";
    }

    const auto* refusal = report_.FirstRefusal();
    if (bind_physical_ && refusal) {
      if (report_.function) {
        const auto physical_refusal =
            std::find_if(report_.attempts.begin(), report_.attempts.end(),
                         [](const auto& attempt) { return attempt.logical && !attempt.reason.empty(); });
        if (physical_refusal != report_.attempts.end()) {
          auto recovered = MutableCopy(report_.function);
          recovered->attrs_.emplace_back(
              kAttrAutosyncRecovery,
              DescribeRefusal(*physical_refusal) + "\nRecovered with " + report_.attempts.back().candidate);
          report_.function = std::move(recovered);
        }
      } else {
        auto reason = DescribeRefusal(*refusal);
        const auto& last = report_.attempts.back();
        if (&last != refusal && !last.reason.empty()) {
          reason += "\n" + DescribeRefusal(last);
        }
        report_.function = sync::SyncOutcome(original, false, reason, unpublished_planner_);
      }
    }
    return std::move(report_);
  }

 private:
  enum class SequenceAttempt { Unavailable, Refused, Ready };

  OrdinarySyncAttempt& Begin(std::string candidate) {
    if (workspace_) {
      candidate += " with row broadcast workspace";
    }
    report_.attempts.emplace_back();
    auto& attempt = report_.attempts.back();
    attempt.candidate = std::move(candidate);
    return attempt;
  }

  static void Refuse(OrdinarySyncAttempt& attempt, const pypto::ValueError& error) {
    attempt.reason = error.what();
  }

  // The next candidate is always selected outside the exception boundary of
  // the previous stage. CheckGeneratedLogicalSync classifies malformed output
  // as a compiler error before it can reach the physical refusal boundary.
  template <typename Export>
  bool TryExport(OrdinarySyncAttempt& attempt, Export exporter) {
    attempt.stage = OrdinarySyncStage::LogicalExport;
    try {
      attempt.logical = exporter();
    } catch (const pypto::ValueError& error) {
      Refuse(attempt, error);
      return false;
    }
    if (!attempt.logical) {
      report_.attempts.pop_back();
      return false;
    }
    sync::CheckGeneratedLogicalSync(attempt.logical);
    return true;
  }

  void TryOwner(const FunctionPtr& owner) {
    stop_owner_ = false;
    const sync::SyncRegionImport owner_import(owner, target_, evidence_.parameters, evidence_.blocks);
    if (audit_regional_workspace_) {
      TryRegional(owner, &owner_import);
      return;
    }
    const auto exact_owner = BindLaunchCount(owner, evidence_.launch_count);
    std::optional<sync::SyncRegionImport> exact_owner_import;
    if (exact_owner != owner) {
      exact_owner_import.emplace(exact_owner, target_, evidence_.parameters, evidence_.blocks);
    }
    const sync::SyncRegionImport* exact_import =
        exact_owner_import ? &*exact_owner_import : &owner_import;
    if (TryExact(exact_owner, sync::SyncExternalPolicy::Geometry, exact_owner != owner, false,
                 exact_import) ||
        stop_owner_) {
      return;
    }
    if (exact_owner->func_type_ == FunctionType::AIC && evidence_.blocks &&
        (TryExact(exact_owner, sync::SyncExternalPolicy::DisjointReadOnlyProjection, exact_owner != owner,
                  /*terminal=*/true, exact_import) ||
         stop_owner_)) {
      return;
    }
    if (TryExact(exact_owner, sync::SyncExternalPolicy::DisjointReadOnlyProjection, exact_owner != owner,
                 false, exact_import) ||
        stop_owner_) {
      return;
    }
    if (!exact_region_) {
      // These standalone proofs can use effect enclosures when a mandatory
      // chain orders them. The peer region needs a qualified local footprint.
      if (TryExactChain(owner, "exact local chain", sync::AnalyzeExactSyncChain, sync::RealizeExactSyncChain,
                        &owner_import) ||
          stop_owner_) {
        return;
      }
      if (owner->func_type_ == FunctionType::AIV &&
          (TryExactChain(owner, "exact structured chain", sync::AnalyzeExactStructuredSyncChain,
                         sync::RealizeExactStructuredSyncChain, &owner_import, /*report_refusal=*/true) ||
           stop_owner_)) {
        return;
      }
    }
    if (owner->func_type_ == FunctionType::AIV) {
      const auto count = exact_owner != owner ? evidence_.launch_count : std::nullopt;
      const auto sequence = TrySequence(exact_owner, count, exact_import);
      if (sequence == SequenceAttempt::Ready || stop_owner_ ||
          (sequence == SequenceAttempt::Refused && exact_region_)) {
        return;
      }
      // Once the composer has proved the region, an unavailable binding can
      // select the configured conservative closure. Re-analyzing the whole
      // leaf as finite would bypass the composed region's selected demands.
      if (sequence == SequenceAttempt::Unavailable) {
        if (TryExactFiniteVec(exact_owner, {}, count, exact_import) || stop_owner_) {
          return;
        }
        const auto& isolated = gm_partition_.IsolatedFormals();
        if (!isolated.empty() && (TryExactFiniteVec(exact_owner, isolated, count, exact_import) || stop_owner_)) {
          return;
        }
      }
    }
    if (!prefix_) {
      return;
    }
    if (!TryRegional(owner, &owner_import) && !stop_owner_) {
      TryPlain(owner, &owner_import);
    }
  }

  template <typename Analyze, typename Realize>
  bool TryExactChain(const FunctionPtr& owner, const char* candidate, Analyze analyze, Realize realize,
                     const sync::SyncRegionImport* shared_import = nullptr, bool report_refusal = false) {
    using Mathematics = decltype(analyze(owner, target_, shared_import));
    std::optional<Mathematics> mathematics;
    try {
      mathematics = analyze(owner, target_, shared_import);
    } catch (const pypto::ValueError& error) {
      if (report_refusal) {
        Refuse(Begin(candidate), error);
      }
      return false;
    }
    auto& attempt = Begin(candidate);
    attempt.mathematics = std::move(*mathematics);
    return TryExport(attempt, [&] { return realize(std::get<Mathematics>(attempt.mathematics)); }) &&
           UseExport(attempt, sync::SyncExternalPolicy::Geometry, {});
  }

  SequenceAttempt TrySequence(const FunctionPtr& owner, std::optional<int64_t> count,
                              const sync::SyncRegionImport* shared_import = nullptr) {
    const auto& isolated = gm_partition_.IsolatedFormals();
    std::shared_ptr<const sync::RegionSequenceProof> proof;
    try {
      proof = sync::AnalyzeRegionSequence(owner, target_, evidence_.parameters, evidence_.blocks, isolated,
                                          shared_import);
    } catch (const pypto::ValueError& error) {
      Refuse(Begin("regional sequence"), error);
      return SequenceAttempt::Unavailable;
    }
    if (!proof) {
      return SequenceAttempt::Unavailable;
    }
    auto& attempt = Begin("regional sequence");
    attempt.mathematics = proof;
    if (TryExport(attempt, [&] { return sync::RealizeRegionSequence(*proof); }) &&
        UseExport(attempt, sync::SyncExternalPolicy::Geometry, isolated,
                  InvocationRequirements(owner, {}, evidence_.parameters, evidence_.blocks, count))) {
      return SequenceAttempt::Ready;
    }
    return SequenceAttempt::Refused;
  }

  bool TryExactFiniteVec(const FunctionPtr& owner, const std::set<size_t>& isolated,
                         std::optional<int64_t> folded_launch_count,
                         const sync::SyncRegionImport* shared_import = nullptr) {
    auto& attempt = Begin(isolated.empty() ? "exact finite Vec" : "exact caller Vec");
    try {
      const bool worker_relative =
          audit_schedule_ && audit_schedule_->mode == sync::physical::kExperimentalWorkerVisitMode;
      attempt.mathematics = sync::AnalyzeExactFiniteVecSync(
          owner, target_, evidence_.blocks, evidence_.parameters, isolated,
          /*retain_crossing_effects=*/false, worker_relative, shared_import);
    } catch (const pypto::ValueError& error) {
      Refuse(attempt, error);
      return false;
    }
    const auto& analysis = std::get<sync::ExactFiniteVecSync>(attempt.mathematics);
    return TryExport(attempt, [&] { return sync::RealizeExactFiniteVecSync(analysis); }) &&
           UseExport(attempt, sync::SyncExternalPolicy::Geometry, isolated,
                     InvocationRequirements(owner, {}, evidence_.parameters, analysis.block_bounds,
                                            folded_launch_count));
  }

  static bool HasExactLocalCompactDemands(const OrdinarySyncAttempt& attempt) {
    const auto exact = [](const sync::CompactSyncView& view) {
      return sync::CompactLocalRegionPrecision(view) == sync::RegionBoundaryQuality::Exact;
    };
    if (const auto* compact = std::get_if<sync::CompactSyncResult>(&attempt.mathematics)) {
      return exact(*compact);
    }
    const auto* invocation = std::get_if<sync::SyncInvocationAnalysis>(&attempt.mathematics);
    return invocation && !invocation->cases.empty() &&
           std::all_of(invocation->cases.begin(), invocation->cases.end(),
                       [&](const auto& item) { return exact(*item.mathematics); });
  }

  bool TryExact(const FunctionPtr& owner, sync::SyncExternalPolicy policy, bool folded_launch,
                bool terminal = false, const sync::SyncRegionImport* shared_import = nullptr) {
    const bool geometry = policy == sync::SyncExternalPolicy::Geometry;
    auto& attempt = Begin(terminal   ? "exact terminal GM projection"
                          : geometry ? "exact geometry"
                                     : "exact read-only projection");
    const sync::SyncGmSeparation gm{false, gm_partition_.IsolatedFormals()};
    try {
      if (terminal) {
        attempt.mathematics = sync::AnalyzeTerminalGmSyncInvocation(
            owner, target_, evidence_.parameters, *evidence_.blocks, evidence_.launch_count, shared_import);
      } else if (evidence_.blocks) {
        attempt.mathematics =
            sync::AnalyzeSyncInvocation(owner, gm, target_, evidence_.parameters, *evidence_.blocks,
                                        evidence_.launch_count, policy, evidence_.row_coverage, shared_import);
      } else {
        auto input = sync::ImportPlacedSync(owner, gm, target_, evidence_.parameters, evidence_.blocks,
                                            nullptr, policy, evidence_.row_coverage, shared_import);
        attempt.mathematics = sync::AnalyzeCompactSync(std::move(input));
      }
      if (exact_region_) {
        CHECK(HasExactLocalCompactDemands(attempt)) << "Compact region lacks exact local access geometry";
      }
    } catch (const pypto::ValueError& error) {
      Refuse(attempt, error);
      return false;
    }
    const auto* invocation = std::get_if<sync::SyncInvocationAnalysis>(&attempt.mathematics);
    const auto count =
        folded_launch || (invocation && invocation->coordinate) ? evidence_.launch_count : std::nullopt;
    return TryExport(attempt,
                     [&] {
                       if (invocation) {
                         if (invocation->cases.size() == 1) {
                           return sync::RealizeCompactSync(*invocation->cases.front().mathematics).function;
                         }
                         return sync::RealizeLogicalInvocation(*invocation).function;
                       }
                       return sync::RealizeCompactSync(std::get<sync::CompactSyncResult>(attempt.mathematics))
                           .function;
                     }) &&
           UseExport(attempt, policy, terminal ? std::set<size_t>{} : gm.isolated,
                     InvocationRequirements(owner, {}, evidence_.parameters, evidence_.blocks, count,
                                            terminal ? nullptr : evidence_.row_coverage));
  }

  bool TryRegional(const FunctionPtr& owner, const sync::SyncRegionImport* shared_import = nullptr) {
    std::map<VarPtr, int64_t> multiples;
    std::optional<sync::ConservativeSyncAnalysis> analysis;
    try {
      analysis = sync::AnalyzeLocalRegionPrefixes(
          owner, target_, evidence_.parameters, evidence_.blocks, gm_partition_,
          [&](const ExprPtr& offset, int64_t divisor) {
            const auto& proof = evidence_.gm.ProveDmaOffsetAlignment(offset, divisor);
            for (const auto& [formal, multiple] : proof.caller_multiples) {
              auto& required = multiples[formal];
              required = std::max(required, multiple);
            }
            return proof.aligned;
          },
          nullptr, false, shared_import);
    } catch (const pypto::ValueError& error) {
      Refuse(Begin("regional prefixes"), error);
      return false;
    }
    const auto& boundary = analysis->ReaderBoundary();
    if (report_.regional_reader_limitation.empty()) {
      report_.regional_reader_limitation = boundary.limitation;
    }
    const auto required = InvocationRequirements(owner, multiples, evidence_.parameters, evidence_.blocks);
    const auto& isolated = gm_partition_.IsolatedFormals();
    const auto geometry = sync::SyncExternalPolicy::Geometry;
    if (!audit_regional_workspace_) {
      auto& attempt = Begin("regional last reader");
      if (TryExport(attempt, [&] { return sync::TryExportLocalReaderBoundary(*analysis); }) &&
          UseExport(attempt, geometry, isolated, required)) {
        return true;
      }
      if (stop_owner_) {
        return false;
      }
    }
    // All remaining refinements derive from this same analyzed baseline.
    auto& baseline = Begin("regional prefixes");
    if (!TryExport(baseline, [&] { return sync::InsertConservativePrefixes(*analysis); })) {
      return false;
    }
    if (audit_regional_workspace_) {
      return UseExport(baseline, geometry, isolated, required);
    }
    const auto logical = baseline.logical;
    report_.attempts.pop_back();
    if (std::any_of(analysis->Sites().begin(), analysis->Sites().end(),
                    [](const auto& site) { return site.retained_reader_exit.has_value(); })) {
      auto& attempt = Begin("retained child reader exits");
      if (TryExport(attempt,
                    [&] { return sync::InsertConservativePrefixes(*analysis, {}, false, false, true); }) &&
          UseExport(attempt, geometry, isolated, required)) {
        return true;
      }
      if (stop_owner_) {
        return false;
      }
    }
    if (analysis->RotatingCaptures()) {
      const auto& captures = *analysis->RotatingCaptures();
      for (const bool readers : {true, false}) {
        if (!readers && captures.reader_releases.empty()) {
          break;
        }
        auto& attempt = Begin(readers ? "rotating prefixes with reader releases" : "rotating prefixes");
        if (TryExport(attempt,
                      [&] {
                        auto revised = sync::CaptureRotatingPrefixes(logical, captures, readers);
                        return revised != logical ? revised : nullptr;
                      }) &&
            UseExport(attempt, geometry, isolated, required, true)) {
          return true;
        }
        if (stop_owner_) {
          return false;
        }
      }
    }
    if (analysis->ConsumerPrefixes()) {
      auto& attempt = Begin("consumer prefixes");
      if (TryExport(attempt, [&] { return sync::InsertConservativePrefixes(*analysis, {}, true); }) &&
          UseExport(attempt, geometry, isolated, required)) {
        return true;
      }
      if (stop_owner_) {
        return false;
      }
    }
    auto& attempt = Begin("regional prefixes");
    attempt.logical = logical;
    return UseExport(attempt, geometry, isolated, required);
  }

  void TryPlain(const FunctionPtr& owner, const sync::SyncRegionImport* shared_import = nullptr) {
    auto& attempt = Begin("plain conservative prefixes");
    std::optional<sync::ConservativeSyncAnalysis> analysis;
    try {
      analysis = sync::AnalyzeConservativeSync(
          owner, target_, {}, {}, false, false, true, evidence_.parameters, evidence_.blocks,
          /*enable_loop_prefixes=*/false, nullptr, false, false, gm_partition_, {}, shared_import);
    } catch (const pypto::ValueError& error) {
      Refuse(attempt, error);
      return;
    }
    if (TryExport(attempt, [&] { return sync::InsertConservativePrefixes(*analysis); })) {
      UseExport(attempt, sync::SyncExternalPolicy::Geometry, gm_partition_.IsolatedFormals(),
                InvocationRequirements(owner, {}, evidence_.parameters, evidence_.blocks));
    }
  }

  bool UseExport(OrdinarySyncAttempt& attempt, sync::SyncExternalPolicy policy,
                 const std::set<size_t>& isolated, const ExprPtr& required = nullptr, bool rotating = false) {
    const auto logical = attempt.logical;
    auto staged = MutableCopy(logical);
    staged->attrs_.emplace_back(kAttrAutosyncStagedSchemaVersion, kAutosyncStagedSchemaVersionCurrent);
    staged->attrs_.emplace_back(kAttrAutosyncStagedTarget, target_);
    staged->attrs_.emplace_back(kAttrAutosyncLogicalExternalProjection,
                                policy == sync::SyncExternalPolicy::DisjointReadOnlyProjection);
    if (required) {
      staged->attrs_.emplace_back(kAttrAutosyncRequiredInvocationFacts, required);
    }
    BindGmRequirement(*staged, kAttrAutosyncRequiredGmIsolation, isolated);
    BindGmRequirement(*staged, kAttrAutosyncRequiredCachedReads, gm_partition_.CachedReadFormals());
    if (rotating && !bind_physical_) {
      try {
        auto plan = sync::PrepareRotatingResourcePlan(sync::OptimizeLogicalSync(logical), target_,
                                                      evidence_.parameters, evidence_.blocks, gm_partition_,
                                                      evidence_.launch_count);
        CHECK(plan) << "Rotating export lost its placement protocol";
        staged->attrs_.emplace_back(kAttrAutosyncStagedResources, sync::SerializeSyncResourcePlan(*plan));
      } catch (const pypto::ValueError& error) {
        Refuse(attempt, error);
        return false;
      }
    }
    auto& attrs = staged->attrs_;
    attrs.erase(std::remove_if(attrs.begin(), attrs.end(),
                               [](const auto& attr) { return attr.first == kAttrAutosyncLocalPlanner; }),
                attrs.end());
    attrs.emplace_back(kAttrAutosyncLocalPlanner, attempt.candidate);
    attempt.logical = std::move(staged);
    if (!bind_physical_) {
      attempt.stage = OrdinarySyncStage::Ready;
      report_.function = attempt.logical;
      return true;
    }

    attempt.stage = OrdinarySyncStage::PhysicalBinding;
    const auto optimized = sync::OptimizeLogicalSync(logical);
    sync::CheckGeneratedLogicalSync(optimized);
    std::optional<sync::LoweredLogicalSync> physical;
    try {
      physical = sync::LowerLogicalSync(
          optimized, target_, eligible_ids_, evidence_.parameters, evidence_.blocks,
          audit_schedule_ ? *audit_schedule_ : sync::physical::LocalSyncSchedulePolicy(), policy,
          evidence_.launch_count, native_reservations_,
          /*dry_run_only=*/false, /*complete_invocation=*/true, false, &gm_partition_,
          workspace_ ? nullptr : generated_sync_source_);
    } catch (const pypto::ValueError& error) {
      Refuse(attempt, error);
      return false;
    }
    const bool owned = ClaimOwnership(attempt, optimized, *physical);
    if (owned && audit_schedule_ && !physical->physical_cases.empty()) {
      report_.schedule_receipt =
          std::make_unique<sync::PhysicalSyncRealization>(std::move(physical->physical_cases.front()));
    }
    return owned;
  }

  bool ClaimOwnership(OrdinarySyncAttempt& attempt, const FunctionPtr& optimized,
                      const sync::LoweredLogicalSync& physical) {
    attempt.stage = OrdinarySyncStage::Ownership;
    // Per-kernel PTOAS ownership requires literal SET/WAIT because PTOAS
    // InsertSyncPass only skips functions with explicit set/wait ops unless
    // whole-module ownership publishes --enable-insert-sync=false.
    if (!require_whole_module_ && (!physical.set_sites || !physical.wait_sites)) {
      // Binding succeeded. The marker is a downstream ownership requirement.
      unpublished_planner_ = attempt.candidate;
      attempt.reason = "Candidate has no SET/WAIT marker; delegate the original kernel";
      stop_owner_ = true;
      return false;
    }
    try {
      report_.function = require_whole_module_ &&
                                 !sync::QualifyLocalSyncInvocation(optimized, target_, &gm_partition_) &&
                                 !HasPhysicalCommands(physical)
                             ? sync::SyncOutcome(physical.function, true, "", attempt.candidate)
                             : CompleteOwnedInvocation(physical, *context_.GetBackend(), attempt.candidate);
    } catch (const pypto::ValueError& error) {
      Refuse(attempt, error);
      return false;
    }
    if (backend::RequireLocalSyncExecutionContract(*context_.GetBackend()).native_recipes ==
        backend::LocalSyncNativeRecipes::A5Dma) {
      auto reported = std::make_shared<Function>(*report_.function);
      if (!reported->HasAttr(kAttrAutosyncAnalysisPolicy)) {
        reported->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, attempt.candidate);
      }
      if (!reported->HasAttr(kAttrAutosyncAccessPrecision)) {
        reported->attrs_.emplace_back(
            kAttrAutosyncAccessPrecision,
            std::string(HasExactLocalCompactDemands(attempt) ? "exact_local_demands"
                                                             : "qualified_storage_enclosures"));
      }
      report_.function = reported;
    }
    attempt.stage = OrdinarySyncStage::Ready;
    return true;
  }

  const PassContext& context_;
  OrdinarySyncEvidence evidence_;
  std::string target_;
  bool prefix_;
  bool bind_physical_;
  bool require_whole_module_;
  std::optional<std::vector<int>> eligible_ids_;
  sync::SyncNativeReservations native_reservations_;
  bool exact_region_;
  const std::optional<bool> audit_regional_workspace_;
  const sync::SyncSchedulePolicy* audit_schedule_;
  sync::GmAliasPartition gm_partition_;
  FunctionPtr generated_sync_source_;
  std::string unpublished_planner_;
  OrdinarySyncReport report_;
  bool workspace_ = false;
  bool stop_owner_ = false;
};
}  // namespace

OrdinarySyncReport AuditOrdinarySync(const ProgramPtr& program, const std::string& function_name,
                                     bool bind_physical, const std::optional<std::vector<int>>& eligible_ids,
                                     std::optional<bool> regional_prefixes_with_workspace,
                                     const sync::SyncSchedulePolicy* schedule_policy) {
  const auto* context = PassContext::Current();
  CHECK(context) << "Ordinary synchronization audit requires an active pass context";
  CHECK(program) << "Ordinary synchronization audit requires a program";
  CHECK(!schedule_policy || bind_physical) << "Schedule comparison requires full physical binding";
  CHECK(!regional_prefixes_with_workspace || bind_physical)
      << "Regional-prefix comparison requires full physical binding";
  const auto function = program->GetFunction(function_name);
  CHECK(function) << "No function named " << function_name;
  CHECK_SPAN(IsOwnedLeaf(function) && function->ir_stage_ == FunctionIRStage::Buffer &&
                 GetFunctionMemoryPlanner(function) != MemoryPlanner::PtoAS,
             function->span_)
      << "Ordinary synchronization audit requires an owned, physically placed Buffer leaf";
  CheckLogicalSync(function);
  CHECK_SPAN(!sync::HasLogicalSync(function) && !function->GetAttr<bool>(kAttrPyptoAutosync), function->span_)
      << "Ordinary synchronization audit requires an unsynchronized input";
  auto invocation = sync::CollectSyncInvocationEvidence(program);
  sync::InvocationGmEvidence gm(program, invocation, context->GetBackend());
  const auto block = invocation.block_indices.find(function_name);
  const std::optional<Bounds> blocks =
      block == invocation.block_indices.end() ? std::nullopt : std::make_optional(block->second);
  const OrdinarySyncEvidence facts{invocation.parameters[function_name], blocks,
                                   FixedLaunchCount(invocation, function_name), gm,
                                   GmRowCoverage(invocation, function_name)};
  return OrdinarySyncDriver(*context, facts, bind_physical, false, eligible_ids, {}, false,
                            regional_prefixes_with_workspace, schedule_policy)
      .Run(function);
}

std::vector<std::shared_ptr<const sync::NativeSyncChild>> PrepareNativeSyncChildren(
    const FunctionPtr& function, const std::vector<ForStmtPtr>& scopes) {
  auto* context = PassContext::Current();
  CHECK(context) << "Native child preparation requires an active pass context";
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
  const auto target = LocalSyncTarget(*context->GetBackend());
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
  const auto target = LocalSyncTarget(*context->GetBackend());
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
        CHECK(context) << "InsertSync requires an active pass context";
        const auto& target = LocalSyncTarget(*context->GetBackend());
        CHECK(backend::RequireLocalSyncExecutionContract(*context->GetBackend()).native_recipes !=
              backend::LocalSyncNativeRecipes::A5Dma)
            << "A5 DMA pilot does not support staged synchronization";
        const bool prefix =
            sync::ParseAutoSyncPolicy(context->GetAutoSyncPolicy()) == sync::AutoSyncPolicy::ConservativePrefix;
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
        sync::InvocationGmEvidence gm(program, evidence, context->GetBackend());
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
          if (!children.empty() || !eventful.empty()) {
            const auto partition = gm.OrdinaryGmPartition(function, context->GetAutoSyncDisjointGM());
            CHECK(std::none_of(eventful.begin(), eventful.end(),
                               [](const auto& child) { return child->RequiresDisjointGM(); }) ||
                  partition.ValidatedDisjointGM().value_or(false))
                << "Eventful child requires its original disjoint GM contract at every launch";
            const auto analysis =
                sync::AnalyzeConservativeSync(function, target, children, eventful, false, false, true,
                                              parameters, blocks, true, nullptr, false, false, partition);
            function = sync::InsertConservativePrefixes(analysis);
            std::optional<sync::SyncResourcePlan> rotating;
            if (analysis.RotatingCaptures()) {
              auto candidate = sync::CaptureRotatingPrefixes(function, *analysis.RotatingCaptures());
              if (candidate != function) {
                rotating = sync::PrepareRotatingResourcePlan(sync::OptimizeLogicalSync(candidate), target,
                                                             parameters, blocks, partition,
                                                             FixedLaunchCount(evidence, global->name_));
                if (rotating) function = std::move(candidate);
              }
            }
            auto staged = MutableCopy(function);
            if (rotating)
              staged->attrs_.emplace_back(kAttrAutosyncStagedResources,
                                          sync::SerializeSyncResourcePlan(*rotating));
            staged->attrs_.emplace_back(kAttrAutosyncStagedSchemaVersion,
                                        kAutosyncStagedSchemaVersionCurrent);
            staged->attrs_.emplace_back(kAttrAutosyncStagedTarget, target);
            BindGmRequirement(*staged, kAttrAutosyncRequiredGmIsolation, partition.IsolatedFormals());
            BindGmRequirement(*staged, kAttrAutosyncRequiredCachedReads, partition.CachedReadFormals());
            if (const auto required = InvocationRequirements(function, {}, parameters, blocks)) {
              staged->attrs_.emplace_back(kAttrAutosyncRequiredInvocationFacts, required);
            }
            function = std::move(staged);
            sync::CheckGeneratedLogicalSync(function);
            continue;
          }
          const OrdinarySyncEvidence facts{parameters, blocks, FixedLaunchCount(evidence, global->name_), gm,
                                           GmRowCoverage(evidence, global->name_)};
          auto plan = OrdinarySyncDriver(*context, facts, false, false, std::nullopt).Run(function);
          if (!plan.function) {
            const auto* refusal = plan.FirstRefusal();
            INTERNAL_CHECK(refusal);
            throw pypto::ValueError(DescribeRefusal(*refusal));
          }
          function = std::move(plan.function);
        }
        return std::make_shared<Program>(functions, program->name_, program->span_);
      },
      "InsertSync", PassProperties{.produced = {IRProperty::LogicalSyncValid}});
}

Pass OptimizeSync() {
  return CreateProgramPass(
      [](const ProgramPtr& program) {
        auto functions = program->functions_;
        for (auto& [global, function] : functions) {
          if (function->HasAttr(kAttrAutosyncStagedResources)) {
            CHECK(sync::ParseClosedRotatingPrefixes(function)) << "Invalid staged rotating protocol";
          }
          function = sync::OptimizeLogicalSync(function);
        }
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
        const auto* staged_backend = context->TryGetBackend();
        const auto* staged_execution = staged_backend
            ? staged_backend->GetExtension<backend::LocalSyncExecutionContract>() : nullptr;
        CHECK(!staged_execution || staged_execution->native_recipes !=
              backend::LocalSyncNativeRecipes::A5Dma)
            << "A5 DMA pilot does not support staged synchronization";
        const auto policy = sync::ParseAutoSyncPolicy(context->GetAutoSyncPolicy());
        bool needs_occurrences = require_whole_module || context->GetAutoSyncDisjointGM();
        for (const auto& [global, function] : program->functions_) {
          const bool needs_invocation_evidence =
              function->HasAttr(kAttrAutosyncRequiredInvocationFacts) ||
              function->HasAttr(kAttrAutosyncRequiredGmIsolation) ||
              function->HasAttr(kAttrAutosyncRequiredCachedReads) ||
              function->HasAttr(kAttrGmDisjointPairs) ||
              function->HasAttr(kAttrAutosyncLogicalExternalProjection);
          needs_occurrences |= needs_invocation_evidence;
          if (!needs_invocation_evidence && IsOwnedLeaf(function) && sync::HasLogicalSync(function)) {
            const auto plan = sync::DecodeStagedSyncPlan(function);
            needs_occurrences |= !plan.HasAnalysisTag() || !sync::HasOnlyClosedPrefixSyntax(function, plan) ||
                                 sync::HasClosedSyncChild(function);
          }
        }
        const auto evidence =
            needs_occurrences ? sync::CollectSyncInvocationEvidence(program) : sync::SyncInvocationEvidence{};
        sync::InvocationGmEvidence gm(program, evidence, context->GetBackend());
        auto functions = program->functions_;
        for (auto& [global, function] : functions) {
          if (!IsOwnedLeaf(function)) continue;
          CheckUniqueStagedInvocationAttrs(function);
          const auto& selected = *context->GetBackend();
          const auto& target = LocalSyncTarget(selected);
          const bool has_staged_schema = function->HasAttr(kAttrAutosyncStagedSchemaVersion);
          const auto planner =
              has_staged_schema ? function->GetAttr<std::string>(kAttrAutosyncLocalPlanner) : "";
          const bool has_staged_target = function->HasAttr(kAttrAutosyncStagedTarget);
          CHECK(has_staged_schema == has_staged_target) << "Incomplete staged sync schema/target metadata";
          std::optional<sync::SyncResourcePlan> resource_plan;
          if (function->HasAttr(kAttrAutosyncStagedResources)) {
            CHECK(has_staged_schema) << "Missing staged schema for sync resources";
            resource_plan = sync::DeserializeSyncResourcePlan(
                function->GetAttr<std::string>(kAttrAutosyncStagedResources));
            CHECK(resource_plan && resource_plan->schema_version == sync::kSyncResourcePlanSchemaVersion)
                << "Invalid staged sync resource plan";
          }
          if (has_staged_schema) {
            const int schema = function->GetAttr<int>(kAttrAutosyncStagedSchemaVersion);
            CHECK(schema == kAutosyncStagedSchemaVersionCurrent)
                << "LowerSync received unsupported staged sync schema version: " << schema;
          }
          if (has_staged_target) {
            const auto staged_target = function->GetAttr<std::string>(kAttrAutosyncStagedTarget);
            CHECK(staged_target == target) << "LowerSync target mismatch: staged for '" << staged_target
                                           << "', lowering for '" << target << "'";
          }
          const auto gm_partition = gm.OrdinaryGmPartition(function, context->GetAutoSyncDisjointGM());
          const bool requires_gm_isolation = function->HasAttr(kAttrAutosyncRequiredGmIsolation);
          const bool requires_cached_reads = function->HasAttr(kAttrAutosyncRequiredCachedReads);
          const bool requires_dma_offsets = function->HasAttr(kAttrAutosyncRequiredInvocationFacts);
          CHECK(
              ProvesGmRequirement(function, kAttrAutosyncRequiredGmIsolation, gm_partition.IsolatedFormals()))
              << "LowerSync requires original caller-proved GM separation";
          CHECK(ProvesGmRequirement(function, kAttrAutosyncRequiredCachedReads,
                                    gm_partition.CachedReadFormals()))
              << "LowerSync requires original invocation-wide read-only alias evidence: "
              << gm_partition.CachedReadRefusal();
          auto bound = evidence.parameters.find(global->name_);
          const auto parameters =
              bound == evidence.parameters.end() ? sync::SyncParameterBounds{} : bound->second;
          auto block = evidence.block_indices.find(global->name_);
          const auto blocks =
              block == evidence.block_indices.end() ? std::nullopt : std::make_optional(block->second);
          const auto launch_count = FixedLaunchCount(evidence, global->name_);
          if (requires_dma_offsets) {
            CHECK(ProvesInvocationRequirements(function, parameters, blocks, launch_count, gm,
                                               GmRowCoverage(evidence, global->name_)))
                << "LowerSync requires the established caller range, launch count, DMA alignment and GM row "
                   "coverage used by InsertSync";
          }
          std::optional<sync::SyncExternalPolicy> staged_external_policy;
          if (function->HasAttr(kAttrAutosyncLogicalExternalProjection)) {
            staged_external_policy = function->GetAttr<bool>(kAttrAutosyncLogicalExternalProjection)
                                         ? sync::SyncExternalPolicy::DisjointReadOnlyProjection
                                         : sync::SyncExternalPolicy::Geometry;
          }
          if (requires_dma_offsets || requires_gm_isolation || requires_cached_reads ||
              staged_external_policy || has_staged_schema || has_staged_target) {
            auto checked = std::make_shared<Function>(*function);
            auto& attrs = checked->attrs_;
            attrs.erase(
                std::remove_if(attrs.begin(), attrs.end(),
                               [&](const auto& attr) {
                                 return IsStagedInvocationAttr(attr.first) ||
                                        (has_staged_schema && attr.first == kAttrAutosyncLocalPlanner);
                               }),
                attrs.end());
            function = std::move(checked);
          }
          if (!require_whole_module && function->GetAttr<bool>(kAttrPyptoAutosync) &&
              !sync::HasLogicalSync(function)) {
            continue;
          }
          if (has_staged_schema) {
            // Check consuming arity on the received IR before the token optimizer
            // can fold a duplicated wait back into a valid-looking protocol.
            const bool rotating = sync::ParseClosedRotatingPrefixes(function).has_value();
            CHECK(!rotating || resource_plan) << "Missing staged rotating resource plan";
            CHECK(!resource_plan || rotating) << "Staged resources require the original rotating protocol";
            if (resource_plan) function = sync::OptimizeLogicalSync(function);
          }
          const bool payloads =
              require_whole_module && sync::QualifyLocalSyncInvocation(function, target, &gm_partition);
          const auto lower = [&](sync::SyncExternalPolicy external_policy) {
            return sync::LowerLogicalSync(function, target, std::nullopt, parameters, blocks,
                                          sync::physical::LocalSyncSchedulePolicy(), external_policy,
                                          launch_count, {},
                                          /*dry_run_only=*/false, /*complete_invocation=*/true, false,
                                          &gm_partition, {}, resource_plan ? &*resource_plan : nullptr);
          };
          const auto result = [&] {
            if (staged_external_policy) {
              return lower(*staged_external_policy);
            }
            try {
              return lower(sync::SyncExternalPolicy::Geometry);
            } catch (const pypto::ValueError&) {
              if (policy != sync::AutoSyncPolicy::ConservativePrefix || sync::HasClosedSyncChild(function)) {
                throw;
              }
              return lower(sync::SyncExternalPolicy::DisjointReadOnlyProjection);
            }
          }();
          if (require_whole_module && !payloads && !HasPhysicalCommands(result)) {
            function = sync::SyncOutcome(result.function, true, "", planner);
          } else if (!require_whole_module && (!result.set_sites || !result.wait_sites)) {
            if (!HasPhysicalCommands(result)) {
              function = result.function;
            } else {
              // PTOAS can add storage synchronization, but a supplied token may
              // order independent payloads. Preserve the barrier at its lowered cut.
              function =
                  sync::SyncOutcome(result.function, false,
                                    "Candidate has no SET/WAIT marker; preserve lowered barriers", planner);
            }
          } else {
            function = CompleteOwnedInvocation(result, selected, planner);
          }
        }
        auto result = std::make_shared<Program>(functions, program->name_, program->span_);
        return require_whole_module ? PublishWholeModuleOutcome(result) : result;
      },
      "LowerSync", PassProperties{.produced = {IRProperty::LogicalSyncValid}});
}

namespace {
// Every A5 ownership route consumes the same native payload and descriptor
// qualification before planning; compact imports must not bypass it.
class A5NativeQualification : public IRVisitor {
 public:
  explicit A5NativeQualification(const backend::Backend& selected) : selected_(selected) {}

 protected:
  void VisitStmt_(const AssignStmtPtr& assign) override {
    const auto call = As<Call>(assign->value_);
    if (call && IsOp(call, "buffer.alloc")) {
      CHECK(structural_equal(assign->var_->GetType(), call->GetType()))
          << "A5 DMA allocation result and assigned buffer types must match";
    }
    IRVisitor::VisitStmt_(assign);
  }
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "buffer.alloc")) {
      CHECK(backend::QualifyBufferSyncNonPayload(call, selected_))
          << "A5 DMA allocation has no qualified native descriptor";
    } else if (IsOp(call, "buffer.load") || IsOp(call, "buffer.store")) {
      backend::DescribeBufferSyncOperation(call, FunctionType::AIV, selected_);
    }
    IRVisitor::VisitExpr_(call);
  }

 private:
  const backend::Backend& selected_;
};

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
  if (backend::HasA2A3LocalSyncRecipes(ctx->GetBackend())) {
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
                       std::optional<int64_t> block_count, sync::InvocationGmEvidence& gm,
                       const sync::SyncGmRowCoverage* row_coverage, bool a5_standalone) -> FunctionPtr {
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
    const auto* selected = ctx->GetBackend();
    const auto* resources = selected->GetExtension<::pypto::sync::ResourceCatalog>();
    if (!selected->GetExtension<backend::LocalSyncExecutionContract>() || !resources) {
      const auto name = resources ? resources->GetTarget() : selected->GetTypeName();
      return sync::SyncOutcome(
          function, false,
          "Unsupported physical target '" + name + "': local native effects and completion are unavailable");
    }
    const auto& execution = backend::RequireLocalSyncExecutionContract(*selected);
    const bool a5 = execution.native_recipes == backend::LocalSyncNativeRecipes::A5Dma;
    if (a5) {
      A5DmaPilot body(/*buffer=*/true);
      body.VisitStmt(function->body_);
      if (body.bypass_reads != 0) {
        // The separately compiled VPTO helper changes scalar control state.
        // Its load result alone cannot certify GM publication or task retirement.
        return sync::SyncOutcome(function, false,
                                 "A5 scalar DCache bypass ownership requires native publication and "
                                 "reader-completion qualification");
      }
      if (!a5_standalone || function->func_type_ != FunctionType::AIV ||
          ctx->GetSyncStrategy() != AutoSyncStrategy::Event || !body.supported || !body.control_supported ||
          body.sources.size() != 1 || body.destinations.size() != 1) {
        return sync::SyncOutcome(function, false,
            "A5 DMA ownership requires standalone AIV EVENT with straight-line load-before-store GM access");
      }
      try {
        A5NativeQualification qualification(*selected);
        qualification.VisitStmt(function->body_);
      } catch (const pypto::ValueError& error) {
        return sync::SyncOutcome(function, false, error.what());
      }
    }
    const OrdinarySyncEvidence facts{bounds, block_bounds, block_count, gm, row_coverage};
    auto plan = OrdinarySyncDriver(*ctx, facts, true, require_whole_module, std::nullopt).Run(function);
    INTERNAL_CHECK(plan.function);
    if (a5 && plan.function && plan.function->GetAttr<bool>(kAttrPyptoAutosync)) {
      return MarkCompleteSyncUnit(plan.function);
    }
    return plan.function;
  };
  // Range evidence belongs to this closed program's call sites, not mutable
  // function metadata. Do not infer bounds when the standalone API has none.
  return CreateProgramPass(
      [transform, require_whole_module](const ProgramPtr& original) {
        const auto* context = PassContext::Current();
        const auto* backend = context ? context->TryGetBackend() : nullptr;
        const bool manage_tasks = context && context->GetEnablePyptoAutoSync() &&
                                  context->GetEnableBufferIR() &&
                                  context->GetMemoryPlanner() != MemoryPlanner::PtoAS &&
                                  context->GetRuntime() == RuntimeKind::TensorMapAndRingBuffer &&
                                  backend::HasA2A3LocalSyncRecipes(backend);
        if (require_whole_module) CheckWholeModuleScope(original);
        // Never delegate unresolved logical IR or reprocess an owned physical
        // plan, even when an earlier eligibility test would skip that function.
        for (const auto& [global, function] : original->functions_) {
          CHECK(!sync::HasLogicalSync(function))
              << "RealizeSync refuses preexisting logical synchronization; use LowerSync";
          CHECK(!function->GetAttr<bool>(kAttrPyptoAutosync))
              << "RealizeSync cannot reprocess an owned physical plan";
        }
        auto evidence = sync::CollectSyncInvocationEvidence(original);
        std::optional<sync::InvocationGmEvidence> invocation_gm;
        invocation_gm.emplace(original, evidence, backend);
        const auto program = manage_tasks ? invocation_gm->PrepareManagedCachedTableDependencies() : original;
        if (program != original) {
          // Task sites and scalar carry identities belong to the prepared
          // orchestration. Rebuild their evidence before using it for ownership.
          invocation_gm.reset();
          evidence = sync::CollectSyncInvocationEvidence(program);
          invocation_gm.emplace(program, evidence, backend);
        }
        auto& gm = *invocation_gm;
        A5NonStandaloneMembers nonstandalone;
        const auto* execution = backend ? backend->GetExtension<backend::LocalSyncExecutionContract>() : nullptr;
        if (execution && execution->native_recipes == backend::LocalSyncNativeRecipes::A5Dma) {
          for (const auto& [global, function] : program->functions_) {
            if (IsInCoreType(function->func_type_) || function->func_type_ == FunctionType::Group) {
              nonstandalone.VisitStmt(function->body_);
            }
          }
        }
        auto functions = program->functions_;
        std::set<std::string> paired;
        const auto* resources = backend ? backend->GetExtension<::pypto::sync::ResourceCatalog>() : nullptr;
        if (context && execution &&
            execution->native_recipes == backend::LocalSyncNativeRecipes::A5Dma &&
            context->GetEnablePyptoAutoSync() && context->GetEnableBufferIR() &&
            context->GetSyncStrategy() == AutoSyncStrategy::Event &&
            sync::ParseAutoSyncPolicy(context->GetAutoSyncPolicy()) ==
                sync::AutoSyncPolicy::ConservativePrefix) {
          for (const auto& [name, plan] : sync::PlanA5ResidentUnits(program, *backend)) {
            auto result = MutableCopy(plan);
            result->attrs_.emplace_back(kAttrAutosyncAnalysisPolicy, std::string("conservative_prefix"));
            result->attrs_.emplace_back(kAttrAutosyncAccessPrecision, std::string("enclosure"));
            functions.at(program->GetGlobalVar(name)) =
                MarkCompleteSyncUnit(sync::SyncOutcome(result, true, "", "a5_resident"));
            paired.insert(name);
          }
        }
        if (context && context->GetEnablePyptoAutoSync() && context->GetEnableBufferIR() &&
            context->GetMemoryPlanner() != MemoryPlanner::PtoAS && resources &&
            backend->GetExtension<backend::LocalSyncExecutionContract>() &&
            backend::RequireLocalSyncExecutionContract(*backend).native_recipes !=
                backend::LocalSyncNativeRecipes::A5Dma) {
          const auto plan_exact = [&](const FunctionPtr& local, const sync::AuthoredGroupLaunch& launch,
                                      const sync::GmAliasPartition& local_gm,
                                      const sync::SyncNativeReservations& reserved) -> sync::ExactPeerRegionPlan {
            const OrdinarySyncEvidence facts{evidence.parameters[local->name_], launch.blocks,
                                             launch.count, gm, GmRowCoverage(evidence, local->name_)};
            const auto plan = OrdinarySyncDriver(*context, facts, true, true, std::nullopt, reserved,
                                                 /*exact_region=*/true).Run(local, &local_gm);
            if (plan.function && plan.function->GetAttr<bool>(kAttrPyptoAutosync)) {
              return {plan.function, {}};
            }
            return {nullptr,
                    plan.function ? plan.function->GetAttr<std::string>(kAttrAutosyncFallbackReason)
                                  : "No exact local endpoint plan"};
          };
          const bool allow_conservative =
              sync::ParseAutoSyncPolicy(context->GetAutoSyncPolicy()) == sync::AutoSyncPolicy::ConservativePrefix;
          for (const auto& decision : sync::PlanPeerLocalUnits(program, evidence, gm, plan_exact,
                                                               allow_conservative)) {
            const auto& fn = decision.function;
            if (!IsOwnedLeaf(fn)) continue;
            paired.insert(fn->name_);
            auto& candidate = functions.at(program->GetGlobalVar(fn->name_));
            candidate =
                decision.fallback_reason.empty()
                    ? MarkCompleteSyncUnit(sync::SyncOutcome(fn, true, "", decision.verified_local_planner))
                    : sync::SyncOutcome(fn, false, decision.fallback_reason, decision.verified_local_planner);
          }
        }
        for (auto& [global, function] : functions) {
          if (paired.count(function->name_)) continue;
          auto block = evidence.block_indices.find(global->name_);
          function = transform(
              function, evidence.parameters[global->name_],
              block == evidence.block_indices.end() ? std::nullopt : std::make_optional(block->second),
              FixedLaunchCount(evidence, global->name_), gm, GmRowCoverage(evidence, global->name_),
              nonstandalone.names.count(global->name_) == 0);
        }
        auto result = std::make_shared<Program>(functions, program->name_, program->span_);
        return require_whole_module ? PublishWholeModuleOutcome(result) : result;
      },
      "RealizeSync", PassProperties{});
}
}  // namespace pypto::ir::pass
