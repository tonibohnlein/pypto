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
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/printer.h"
#include "pypto/ir/transforms/utils/buffer_ir_selection.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/caller_gm_disjointness.h"
#include "src/ir/transforms/dsa/loop_placement_ranges.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"
#include "src/ir/transforms/dsa/reuse_access_contracts.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_directional.h"
#include "src/ir/transforms/dsa/reuse_execution_paths.h"
#include "src/ir/transforms/dsa/reuse_recognition.h"

namespace pypto::ir::dsa_adapter {

namespace reuse_access {
namespace {
using loop_placement::ClassifyOverlap;
using loop_placement::IntersectLoopRanges;
using loop_placement::IsEmpty;
using loop_placement::LoopPlacementBudget;
using loop_placement::SubtractLoopRanges;
using loop_placement::TranslateRows;

constexpr size_t kLoopPlacementWitnessLimit = 256;

// The full allocation plan can materialize pairwise constraints. Check the
// number of physical roots with a linear walk before asking for that plan.
class LoopPlacementPreflight : public IRVisitor {
 public:
  explicit LoopPlacementPreflight(const MemoryAllocatorPolicy& policy) : policy_(policy) {}

  const ForStmt* loop = nullptr;
  size_t loop_count = 0;
  const char* reason = nullptr;

 protected:
  void VisitVarLike_(const VarPtr& var) override {
    const auto tile = As<TileType>(var->GetType());
    if (reason || !tile || !tile->memory_space_ || *tile->memory_space_ == MemorySpace::DDR ||
        !policy_.ShouldAllocate(*tile->memory_space_)) {
      return;
    }
    if (*tile->memory_space_ != MemorySpace::Vec) {
      reason = "unsupported_allocated_pool";
    } else if (!tile->memref_) {
      reason = "missing_preallocation_memref";
    } else {
      roots_.insert(GetDefinedMemRef(tile)->base_.get());
      if (roots_.size() > kLoopPlacementRootLimit) reason = "vec_root_limit";
    }
  }

  void VisitStmt_(const ForStmtPtr& op) override {
    ++loop_count;
    loop = op.get();
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const WhileStmtPtr& op) override {
    ++loop_count;
    IRVisitor::VisitStmt_(op);
  }

 private:
  const MemoryAllocatorPolicy& policy_;
  std::unordered_set<const Var*> roots_;
};

bool IsTopLevelLoop(const StmtPtr& statement, const ForStmt* loop) {
  if (statement.get() == loop) return true;
  const auto seq = As<SeqStmts>(statement);
  return seq && std::any_of(seq->stmts_.begin(), seq->stmts_.end(),
                            [&](const StmtPtr& child) { return IsTopLevelLoop(child, loop); });
}

// Expressions inside a qualifying statement can name or calculate operands,
// but they cannot launch an operation hidden from the statement inventory.
class NestedLoopEffect : public IRVisitor {
 public:
  bool found = false;

 protected:
  void VisitExpr_(const CallPtr&) override { found = true; }
  void VisitExpr_(const SubmitPtr&) override { found = true; }
};

bool ContainsOnlyBarriers(const ControlFlowBodyPtr& body) {
  return body->yield_values_.empty() &&
         std::all_of(body->stmts_->stmts_.begin(), body->stmts_->stmts_.end(),
                     [](const auto& stmt) { return IsAllPipeBarrier(GetStatementCall(stmt.get()).first); });
}

const char* CheckLoopBody(const ForStmt& loop) {
  NestedLoopEffect nested;
  for (const auto& yielded : loop.body_->yield_values_) nested.VisitExpr(yielded);
  for (const auto& stmt : loop.body_->stmts_->stmts_) {
    if (const auto branch = As<IfStmt>(stmt)) {
      // Conditional fences may occur between straight-line accesses, but
      // require their own completion proof. Branch-local local-memory effects
      // would require separate paths for every byte, so leave those unresolved.
      if (!ContainsOnlyBarriers(branch->then_body_) ||
          (branch->HasElse() && !ContainsOnlyBarriers(branch->else_body_))) {
        return "non_straight_line_loop";
      }
      nested.VisitExpr(branch->condition_);
      continue;
    }
    const auto assign = As<AssignStmt>(stmt);
    const auto eval = As<EvalStmt>(stmt);
    if (!assign && !eval) return "non_straight_line_loop";
    const auto value = assign ? assign->value_ : eval->expr_;
    const auto call = As<Call>(value);
    if (!call) {
      nested.VisitExpr(value);
      continue;
    }
    // Limit positive claims to the operations for which we have a local
    // footprint or metadata contract. An opaque operation may touch memory
    // even when it has no explicit Vec operand in the IR.
    if (!IsOp(call, "tile.full") && !IsOp(call, "tile.store") && !IsOp(call, "tile.set_validshape") &&
        !IsOp(call, "tile.slice") && !IsOp(call, "tile.reshape") && !IsOp(call, "tile.reinterpret_view") &&
        !IsOp(call, "tile.write") && !IsManualSync(call)) {
      return "unmodelled_loop_effect";
    }
    if (IsOp(call, "tile.write") && assign &&
        (call->args_.empty() || !SameAllocation(assign->var_, AsVarLike(call->args_[0])))) {
      return "unproved_scalar_write_alias";
    }
    for (const auto& arg : call->args_) nested.VisitExpr(arg);
  }
  return nested.found ? "unmodelled_loop_effect" : nullptr;
}

bool ExceedsLoopAccessLimit(const ForStmt& loop) {
  size_t count = 0;
  const auto uses_vec = [](const VarPtr& var) {
    const auto tile = var ? As<TileType>(var->GetType()) : nullptr;
    return tile && tile->memory_space_ == MemorySpace::Vec;
  };
  for (const auto& stmt : loop.body_->stmts_->stmts_) {
    const auto [call, result] = GetStatementCall(stmt.get());
    if (!call) continue;
    bool result_is_write_argument = false;
    for (size_t arg = 0; arg < call->args_.size(); ++arg) {
      const auto var = AsVarLike(call->args_[arg]);
      if (!uses_vec(var)) continue;
      const auto effect = GetArgumentEffect(call, arg);
      count += ArgEffectReads(effect);
      count += ArgEffectWrites(effect);
      if (ArgEffectWrites(effect) && SameAllocation(result, var)) result_is_write_argument = true;
      if (count > kLoopPlacementAccessLimit) return true;
    }
    if (uses_vec(result) && !result_is_write_argument && ++count > kLoopPlacementAccessLimit) return true;
  }
  return false;
}

// Loop bounds may use scalar index arithmetic defined before the loop.
bool IsInvariantBound(const ExprPtr& expr, const CountedLoop& loop, const AccessAnalysis& analysis,
                      size_t& budget) {
  if (!expr || budget == 0 || As<IterArg>(expr)) return false;
  --budget;
  if (As<ConstInt>(expr)) return true;
  if (const auto var = AsVarLike(expr)) {
    return As<ScalarType>(var->GetType()) && analysis.IsLoopInvariantValue(var.get(), loop);
  }
  const auto binary = std::dynamic_pointer_cast<const BinaryExpr>(expr);
  return binary && IsInvariantBound(binary->left_, loop, analysis, budget) &&
         IsInvariantBound(binary->right_, loop, analysis, budget);
}

LoopPlacementLoop DescribeLoop(size_t id, const CountedLoop& facts, const AccessAnalysis& analysis) {
  const ForStmt& loop = *facts.statement;
  LoopPlacementLoop result{id,
                           loop.span_.to_string(),
                           loop.loop_var_->name_hint_,
                           PythonPrint(loop.start_),
                           PythonPrint(loop.stop_),
                           PythonPrint(loop.step_),
                           facts.trip_count,
                           {},
                           {},
                           {}};
  size_t budget = kGuardExpressionLimit;
  if (!IsInvariantBound(loop.start_, facts, analysis, budget) ||
      !IsInvariantBound(loop.stop_, facts, analysis, budget) ||
      !IsInvariantBound(loop.step_, facts, analysis, budget) ||
      transform_utils::EvalConstInt(loop.step_).value_or(1) <= 0) {
    result.carried_status = "unresolved_successor";
    return result;
  }
  if (facts.trip_count == 0) {
    result.carried_status = "zero_trip";
    return result;
  }
  result.forward_condition = "i is a reachable iteration of this worker";
  if (facts.trip_count == 1) {
    result.carried_status = "single_trip";
    return result;
  }
  // Under i < stop, unsigned subtraction gives the mathematical distance
  // even across INT64_MIN..INT64_MAX. Checking the step against that distance
  // avoids evaluating i + step until a representable successor is known.
  result.carried_condition =
      result.forward_condition + " and i < stop and step > 0 and uint64(step) < uint64(stop) - uint64(i)";
  result.carried_status =
      facts.trip_count ? "proved_same_worker_successor" : "conditional_same_worker_successor";
  return result;
}

void MarkIncomplete(LoopPlacementExplanation& report, const char* reason) {
  report.complete = false;
  if (report.reason.empty()) report.reason = reason;
}

bool ValidateLoopPlacement(const AllocationPlan& plan, const PreparedProblem& prepared,
                           const std::map<size_t, uint64_t>& offsets, LoopPlacementExplanation& report) {
  const auto& problem = prepared.strict_problem;
  if (problem.pools.size() != 1 || problem.pools.front().id != static_cast<dsa::PoolId>(MemorySpace::Vec)) {
    report.reason = "unsupported_allocated_pool";
    return false;
  }
  dsa::DsaSolution solution;
  for (const auto& [interval, base] : offsets) {
    if (interval >= plan.intervals.size()) {
      report.validation_errors.push_back("unknown interval " + std::to_string(interval));
      continue;
    }
    const auto ref = GetTypeMemRef(plan.intervals[interval].variable->GetType());
    if (!ref || !*ref) {
      report.validation_errors.push_back("interval has no allocated base " + std::to_string(interval));
      continue;
    }
    const auto id = prepared.buffer_id_by_base.find((*ref)->base_.get());
    if (id == prepared.buffer_id_by_base.end()) {
      report.validation_errors.push_back("interval has no allocated base " + std::to_string(interval));
      continue;
    }
    if (!solution.offsets.emplace(id->second, base).second) {
      report.validation_errors.push_back("multiple placements name allocated buffer " +
                                         std::to_string(id->second));
    }
  }
  // The validator owns alignment, capacity, reserve, lifetime, hard
  // separations, operation alias constraints and complete solution coverage.
  const auto errors = dsa::ValidateSolution(problem, solution);
  report.validation_errors.insert(report.validation_errors.end(), errors.begin(), errors.end());
  if (!report.validation_errors.empty()) {
    report.validation = "invalid";
    report.reason = "invalid_strict_placement";
    return false;
  }
  report.validation = "valid";
  report.peak_vec_bytes = dsa::EvaluateObjective(problem, solution).peak_by_pool.at(problem.pools.front().id);
  return true;
}

bool CollectPlacementSpans(const AllocationPlan& plan, const std::map<size_t, uint64_t>& offsets,
                           std::vector<ReuseOperandAccess>& records, LoopPlacementBudget& budget,
                           LoopPlacementExplanation& report) {
  for (auto& access : records) {
    const auto found = offsets.find(access.interval);
    if (found == offsets.end()) {
      MarkIncomplete(report, "unplaced_access_root");
      return false;
    }
    const auto base = found->second;
    const auto size = plan.intervals[access.interval].size;
    LoopByteSpans must;
    LoopByteSpans may;
    if (access.physical_footprint) {
      const auto& footprint = *access.physical_footprint;
      const char* reason = footprint.reason.c_str();
      must = TranslateRows(footprint.must, base, size, budget, &reason);
      may = TranslateRows(footprint.may, base, size, budget, &reason);
      if (!must || !may) MarkIncomplete(report, reason);
    } else if (access.effect != "metadata") {
      // An operation with an unproved contract might touch padding or an
      // aliased view. Its allocation size alone cannot provide an upper bound.
      MarkIncomplete(report, "unproved_loop_access_effect");
    }
    if (budget.exhausted) return false;
    report.accesses.push_back({std::move(access), base, std::move(must), std::move(may)});
  }
  return true;
}

void RecordLoopDataFlow(size_t store, const std::vector<size_t>& writes, const AccessRecorder& recorder,
                        const AccessAnalysis& analysis, LoopPlacementBudget& budget,
                        LoopPlacementExplanation& report) {
  const auto& old = recorder.operations[store];
  for (const auto write : writes) {
    if (!budget.Charge()) return;
    const auto& definition = recorder.operations[write];
    if (definition.endpoint.node >= old.endpoint.node ||
        report.accesses[write].operand.interval != report.accesses[store].operand.interval ||
        !IsOp(definition.call, "tile.full") || !report.accesses[write].translated_must ||
        !report.accesses[store].translated_must) {
      continue;
    }
    const DirectionalAccess fill{definition.endpoint, PipeType::V, std::nullopt};
    const DirectionalAccess read{old.endpoint, PipeType::MTE3, std::nullopt};
    if (ConsumesLocalWrite(fill, read, analysis)) report.local_data_flow.emplace_back(write, store);
  }
}

bool RecordOverwrites(size_t store, const std::vector<size_t>& writes, const AccessRecorder& recorder,
                      const AccessAnalysis& analysis, LoopPlacementBudget& budget,
                      LoopPlacementExplanation& report) {
  if (!report.loop) return false;
  const auto& loop = *report.loop;
  const auto& read = report.accesses[store];
  const auto& source = recorder.operations[store];
  auto remaining_must = read.translated_must;
  auto remaining_may = read.translated_may;
  for (bool carried : {false, true}) {
    const auto& guard = carried ? loop.carried_condition : loop.forward_condition;
    if (guard.empty()) continue;
    for (const size_t write : writes) {
      const auto& destination = recorder.operations[write];
      if (!carried && destination.endpoint.node <= source.endpoint.node) continue;
      const auto& written = report.accesses[write];
      // Unknown geometry still participates as an intervening may-write.
      // A carried witness itself needs stable geometry at both endpoints.
      if (!carried || (read.translated_must && read.translated_may && written.translated_must &&
                       written.translated_may)) {
        if (report.witnesses.size() == kLoopPlacementWitnessLimit) {
          report.reason = "witness_limit";
          return false;
        }
        if (!budget.Charge()) return false;
        auto raw_must = IntersectLoopRanges(read.translated_must, written.translated_must, budget);
        auto raw_may = IntersectLoopRanges(read.translated_may, written.translated_may, budget);
        auto first_must = IntersectLoopRanges(remaining_must, written.translated_must, budget);
        auto first_may = IntersectLoopRanges(remaining_may, written.translated_may, budget);
        if (budget.exhausted) return false;
        const std::string_view overlap = ClassifyOverlap(raw_must, raw_may);
        const std::string_view first = ClassifyOverlap(first_must, first_may);
        const bool interposed = first == "disjoint" && overlap != "disjoint";
        const DirectionalAccess old{source.endpoint, PipeType::MTE3, std::nullopt};
        const DirectionalAccess next{destination.endpoint, std::nullopt, std::nullopt};
        const auto release = overlap == "disjoint"
                                 ? ReadCompletion{"not_applicable", CompletionState::NotApplicable}
                             : read.operand.issue_pipe != "MTE3"
                                 ? ReadCompletion{"unknown_issuing_pipe", CompletionState::Unknown}
                                 : StoreReadCompletion(old, next, analysis, carried);
        const auto* completion = release.reason;
        const bool uncertain = release.state == CompletionState::Unknown;
        const char* reason = interposed ? "earlier_definite_overwrite" : "";
        if (uncertain) MarkIncomplete(report, completion);
        if (overlap == "unresolved" || first == "unresolved") {
          reason = "unknown_byte_bound";
        } else if (uncertain) {
          reason = completion;
        }
        report.witnesses.push_back({store, write, carried ? "carried" : "forward", guard,
                                    std::string(overlap), std::move(raw_must), std::move(raw_may),
                                    std::move(first_must), std::move(first_may),
                                    interposed ? "excluded" : std::string(first), completion, reason});
      }
      // A possible earlier write defeats a guarantee of being first. A
      // definite earlier write removes its own bytes from the possible first
      // set. Neither operation is evidence that the MTE3 read completed.
      remaining_must = SubtractLoopRanges(remaining_must, written.translated_may, true, budget);
      remaining_may = SubtractLoopRanges(remaining_may, written.translated_must, false, budget);
      if (budget.exhausted) return false;
    }
  }
  return true;
}

}  // namespace
}  // namespace reuse_access

LoopPlacementExplanation ExplainLoopPlacement(const FunctionPtr& func,
                                              const std::map<size_t, uint64_t>& offsets,
                                              const backend::Backend& backend) {
  LoopPlacementExplanation report;
  if (!func || !IsInCoreType(func->func_type_)) {
    report.reason = "unsupported_function";
    return report;
  }
  if (offsets.size() > kLoopPlacementRootLimit) {
    report.reason = "vec_root_limit";
    return report;
  }
  BufferIRFunctionScope buffer_scope(func);
  const auto policy = backend.CreateMemoryAllocatorPolicy();
  INTERNAL_CHECK(policy) << "Backend::CreateMemoryAllocatorPolicy() returned null";
  reuse_access::LoopPlacementPreflight preflight(*policy);
  preflight.VisitFunction(func);
  if (preflight.loop_count == 0) {
    report.reason = "no_loop";
  } else if (preflight.loop_count > 1) {
    report.reason = "multiple_loops";
  } else if (preflight.reason) {
    report.reason = preflight.reason;
  } else if (!preflight.loop || preflight.loop->kind_ != ForKind::Sequential ||
             !reuse_access::IsTopLevelLoop(func->body_, preflight.loop)) {
    report.reason = "unknown_loop_scope";
  }
  if (!report.reason.empty()) return report;
  const auto* target = backend.GetExtension<backend::AscendTargetSpec>();
  if (func->GetAttr<bool>(kAttrBufferIrSelected, false) || !target ||
      target->toolchain.pto_target_arch != "a2a3") {
    report.reason = "unsupported_lowering";
    return report;
  }
  const char* body_reason = reuse_access::CheckLoopBody(*preflight.loop);
  if (reuse_access::ExceedsLoopAccessLimit(*preflight.loop)) {
    report.reason = "loop_access_limit";
    return report;
  }

  const auto plan = BuildDsaAllocationPlan(func);
  if (plan.intervals.size() > kLoopPlacementRootLimit) {
    report.reason = "allocation_interval_limit";
    return report;
  }
  std::vector<ReuseOperandAccess> records;
  reuse_access::AccessRecorder recorder(records);
  recorder.loop = preflight.loop;
  const reuse_access::AccessAnalysis analysis(func, plan, backend, &recorder);
  if (recorder.overflow) {
    report.reason = "loop_access_limit";
  } else if (analysis.ExceedsDirectionalControlDepth()) {
    report.reason = "control_depth_limit";
  } else if (analysis.HasEarlyExit()) {
    report.reason = "unknown_early_exit";
  }
  if (!report.reason.empty()) return report;
  const auto loop_id = recorder.loop_id;
  if (!loop_id) {
    report.reason = "unknown_loop_scope";
    return report;
  }
  if (analysis.BooleanParameters().size() > reuse_access::kBooleanParameterLimit) {
    report.reason = "guard_analysis_limit";
    return report;
  }
  const auto& loop =
      report.loop.emplace(reuse_access::DescribeLoop(*loop_id, analysis.Loops().at(*loop_id), analysis));

  const auto reserve = ResolveReserveBufferBases(func, *policy);
  CallerGmDisjointness caller(nullptr);
  const auto recognition = reuse_access::RecognizeFromAccesses(
      func, backend, plan, analysis, ReuseEnumeration::IndexedSweep, caller, nullptr, nullptr);
  const auto prepared =
      BuildProblem(func, plan, *policy, reserve.reserved_end_by_space, &backend, recognition);
  if (!reuse_access::ValidateLoopPlacement(plan, prepared, offsets, report)) return report;
  if (body_reason) {
    report.reason = body_reason;
    return report;
  }
  if (loop.carried_status == "unresolved_successor") {
    report.reason = "unresolved_loop_bounds";
    return report;
  }
  report.complete = true;
  if (loop.trip_count == 0) return report;
  reuse_access::LoopPlacementBudget budget;
  if (!reuse_access::CollectPlacementSpans(plan, offsets, records, budget, report)) {
    if (budget.exhausted) report.reason = "segment_comparison_limit";
    report.complete = false;
    return report;
  }
  if (analysis.HasUnmodelledSync()) reuse_access::MarkIncomplete(report, "unmodelled_sync");
  if (analysis.AllPipeFences().size() > reuse_access::kDirectionalAccessLimit) {
    reuse_access::MarkIncomplete(report, "fence_analysis_limit");
    return report;
  }
  std::vector<size_t> writes;
  for (size_t index = 0; index < report.accesses.size(); ++index) {
    if (recorder.operations[index].endpoint.access_kind == reuse_access::AccessKind::Write &&
        report.accesses[index].operand.effect != "metadata") {
      writes.push_back(index);
    }
  }
  for (size_t index = 0; index < report.accesses.size(); ++index) {
    const auto& operation = recorder.operations[index];
    const auto& access = report.accesses[index];
    if (!IsOp(operation.call, "tile.store") || access.operand.index != 0 ||
        access.operand.position != "argument" || reuse_access::IsEmpty(access.translated_may)) {
      continue;
    }
    reuse_access::RecordLoopDataFlow(index, writes, recorder, analysis, budget, report);
    if (budget.exhausted ||
        !reuse_access::RecordOverwrites(index, writes, recorder, analysis, budget, report)) {
      report.complete = false;
      if (budget.exhausted) report.reason = "segment_comparison_limit";
      break;
    }
  }
  return report;
}

}  // namespace pypto::ir::dsa_adapter
