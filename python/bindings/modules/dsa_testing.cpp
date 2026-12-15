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

#include "modules/dsa_testing.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>  // IWYU pragma: keep (nanobind type caster)
#include <nanobind/stl/string.h>      // IWYU pragma: keep (nanobind type caster)
#include <nanobind/stl/vector.h>      // IWYU pragma: keep (nanobind type caster)

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/core/logging.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/dsa_allocation_decision.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

namespace pypto::python {
namespace nb = nanobind;
namespace dsa = ir::dsa;
namespace adapter = ir::dsa_adapter;

namespace {

nb::list SerializeWindows(const std::vector<dsa::PairedReuseWindow>& windows) {
  nb::list result;
  for (const auto& window : windows) {
    result.append(
        nb::make_tuple(window.first.begin, window.first.end, window.second.begin, window.second.end));
  }
  return result;
}

}  // namespace

nb::dict SerializeDsaReusePenaltyEdge(const adapter::RecognizedReusePenalty& penalty,
                                      const std::string& first_name, const std::string& second_name) {
  nb::dict edge;
  edge["first_interval"] = penalty.first_interval;
  edge["second_interval"] = penalty.second_interval;
  edge["first_name"] = first_name;
  edge["second_name"] = second_name;
  edge["cost"] = penalty.cost;
  if (!penalty.windows.empty()) edge["windows"] = SerializeWindows(penalty.windows);
  return edge;
}

nb::list AllocationSeparationReasons(const std::vector<ir::dsa_adapter::AllocationSeparationReason>& values) {
  nb::list reasons;
  for (const auto reason : values) {
    switch (reason) {
      case ir::dsa_adapter::AllocationSeparationReason::PipelineStage:
        reasons.append("pipeline_stage");
        break;
      case ir::dsa_adapter::AllocationSeparationReason::TargetHazard:
        reasons.append("target_hazard");
        break;
      case ir::dsa_adapter::AllocationSeparationReason::SemanticNoAlias:
        reasons.append("semantic_no_alias");
        break;
      case ir::dsa_adapter::AllocationSeparationReason::DeclaredAllocation:
        reasons.append("declared_allocation");
        break;
    }
  }
  return reasons;
}

namespace {

const char* SolveStatusName(dsa::SolveStatus status) {
  switch (status) {
    case dsa::SolveStatus::kFeasible:
      return "feasible";
    case dsa::SolveStatus::kNoFit:
      return "no_fit";
    case dsa::SolveStatus::kSearchExhausted:
      return "search_exhausted";
    case dsa::SolveStatus::kInvalidProblem:
      return "invalid_problem";
  }
  INTERNAL_UNREACHABLE << "Unknown DSA solve status";
  return "";
}

const char* SkipReasonName(adapter::AllocationDecisionSkipReason reason) {
  switch (reason) {
    case adapter::AllocationDecisionSkipReason::NotInCore:
      return "not_incore";
    case adapter::AllocationDecisionSkipReason::PtoAsDelegation:
      return "ptoas_delegation";
    case adapter::AllocationDecisionSkipReason::OtherPlanner:
      return "other_planner";
  }
  INTERNAL_UNREACHABLE << "Unknown DSA inspection skip reason";
  return "";
}

nb::object SerializeAttempt(const std::optional<dsa::DsaResult>& result) {
  if (!result) return nb::none();
  nb::dict attempt;
  attempt["status"] = SolveStatusName(result->status);
  attempt["diagnostics"] = result->diagnostics;
  return attempt;
}

std::string PoolName(dsa::PoolId pool) { return ir::MemorySpaceToString(static_cast<ir::MemorySpace>(pool)); }

size_t IntervalId(const adapter::DsaAllocationDecision& decision, dsa::BufferId buffer) {
  return decision.buffer_origins.at(buffer).interval_id;
}

nb::dict SerializePools(const dsa::DsaProblem& problem) {
  nb::dict pools;
  for (const auto& pool : problem.pools) {
    nb::list reserved;
    for (const auto& range : pool.reserved_ranges) reserved.append(nb::make_tuple(range.begin, range.end));
    nb::dict item;
    item["capacity"] = pool.capacity;
    item["reserved_ranges"] = std::move(reserved);
    pools[nb::cast(PoolName(pool.id))] = std::move(item);
  }
  return pools;
}

void SerializeConstraints(const adapter::DsaAllocationDecision& decision, nb::dict& placement) {
  const auto& strict = decision.strict_problem;
  const auto intervals = [&](dsa::BufferId first, dsa::BufferId second) {
    return nb::make_tuple(IntervalId(decision, first), IntervalId(decision, second));
  };
  nb::dict buffers;
  for (const auto& buffer : strict.buffers) {
    const auto& origin = decision.buffer_origins.at(buffer.id);
    nb::dict item;
    item["name"] = origin.name;
    item["size"] = buffer.size;
    item["alignment"] = buffer.alignment;
    item["pool"] = PoolName(buffer.pool);
    item["lifetime"] = nb::make_tuple(buffer.lifetime.begin, buffer.lifetime.end);
    buffers[nb::int_(origin.interval_id)] = std::move(item);
  }
  nb::list separations;
  for (size_t i = 0; i < strict.separations.size(); ++i) {
    const auto& edge = strict.separations[i];
    nb::dict item;
    item["intervals"] = intervals(edge.first, edge.second);
    item["reasons"] = AllocationSeparationReasons(decision.strict_separation_reasons.at(i));
    item["effective"] = decision.pipeline_relaxations.count({edge.first, edge.second}) == 0;
    separations.append(std::move(item));
  }
  nb::list same_base_or_disjoint;
  for (const auto& edge : strict.same_base_or_disjoint) {
    same_base_or_disjoint.append(intervals(edge.first, edge.second));
  }
  nb::list eligible;
  for (const auto& edge : decision.eligible_pipeline_pairs) {
    eligible.append(intervals(edge.first, edge.second));
  }
  nb::list turnovers;
  for (const auto& witness : decision.pipeline_turnovers) {
    nb::dict item;
    item["terminal_interval"] = witness.terminal_interval;
    item["initial_interval"] = witness.initial_interval;
    item["crossed_loop"] = witness.crossed_loop;
    item["group"] = witness.group;
    item["stages"] = nb::make_tuple(witness.terminal_stage, witness.initial_stage);
    item["guard_value"] = witness.guard_value;
    item["terminal_site"] =
        nb::make_tuple(witness.terminal.statement, witness.terminal.expression, witness.terminal.operand);
    item["initial_site"] =
        nb::make_tuple(witness.initial.statement, witness.initial.expression, witness.initial.operand);
    turnovers.append(std::move(item));
  }
  nb::list relaxations;
  for (const auto& [pair, relaxation] : decision.pipeline_relaxations) {
    nb::dict item;
    item["intervals"] = intervals(pair.first, pair.second);
    item["weight"] = relaxation.weight;
    item["reason"] = relaxation.reason == adapter::PipelineRelaxationReason::GuardedScratchHandoff
                         ? "guarded_scratch_handoff"
                         : "pipeline_stage";
    relaxations.append(std::move(item));
  }
  placement["address_preference"] = nb::none();
  if (const auto& preference = strict.address_preference) {
    const auto pairs = [&](const auto& edges) {
      nb::list result;
      for (const auto& pair : edges) result.append(intervals(pair.first, pair.second));
      return result;
    };
    nb::dict item;
    item["boundary"] = preference->boundary;
    item["opposite_sides"] = pairs(preference->opposite_sides);
    item["avoid_overlap"] = pairs(preference->avoid_overlap);
    item["required_disjoint"] = pairs(preference->required_disjoint);
    nb::list slots;
    for (const auto& slot : preference->slots) {
      slots.append(nb::make_tuple(IntervalId(decision, slot.buffer), slot.label));
    }
    item["slots"] = std::move(slots);
    placement["address_preference"] = std::move(item);
  }
  placement["buffers"] = std::move(buffers);
  placement["pools"] = SerializePools(strict);
  placement["separations"] = std::move(separations);
  placement["same_base_or_disjoint"] = std::move(same_base_or_disjoint);
  placement["eligible_pipeline_pairs"] = std::move(eligible);
  placement["relaxations"] = std::move(relaxations);
  placement["pipeline_turnovers"] = std::move(turnovers);
}

nb::list SerializeEffectivePenalties(const adapter::DsaAllocationDecision& decision, bool placed) {
  // The current policy recognizes at most one strict record per pair. A
  // demotion can add a whole-buffer record without replacing a windowed one.
  using EdgeKey = std::tuple<size_t, size_t, bool>;
  std::map<EdgeKey, adapter::ReusePenaltyOrigin> origins;
  for (const auto& penalty : decision.recognized_penalties) {
    origins.emplace(EdgeKey{penalty.first_interval, penalty.second_interval, penalty.windows.empty()},
                    penalty.origin);
  }
  const auto key = [&](const dsa::ReusePenalty& penalty) {
    return EdgeKey{IntervalId(decision, penalty.first), IntervalId(decision, penalty.second),
                   penalty.windows.empty()};
  };
  std::map<EdgeKey, uint64_t> strict_weights;
  for (const auto& penalty : decision.strict_problem.reuse_penalties) {
    strict_weights.emplace(key(penalty), penalty.weight);
  }

  nb::list records;
  const auto& effective = decision.EffectiveProblem().reuse_penalties;
  for (size_t i = 0; i < effective.size(); ++i) {
    const auto& edge = effective[i];
    const auto edge_key = key(edge);
    nb::dict item;
    item["first_interval"] = std::get<0>(edge_key);
    item["second_interval"] = std::get<1>(edge_key);
    item["weight"] = edge.weight;
    item["windows"] = SerializeWindows(edge.windows);
    item["contribution"] = placed ? nb::cast(decision.penalty_contributions.at(i)) : nb::none();
    const auto strict = strict_weights.find(edge_key);
    item["strict_weight"] = strict == strict_weights.end() ? nb::none() : nb::cast(strict->second);
    item["strict_origin"] = strict == strict_weights.end()
                                ? nb::none()
                                : nb::cast(adapter::ReusePenaltyOriginName(origins.at(edge_key)));
    records.append(std::move(item));
  }
  return records;
}

nb::dict SerializeRecognitionWork(const adapter::ReuseRecognitionWork& work) {
  nb::dict result;
  result["access_occurrences"] = work.access_occurrences;
  result["frontier_dominance_comparisons"] = work.frontier_dominance_comparisons;
  result["candidate_pairs"] = work.candidate_pairs;
  result["endpoint_tests"] = work.endpoint_tests;
  result["guard_nodes"] = work.guard_nodes;
  result["execution_scenarios"] = work.execution_scenarios;
  result["fence_probes"] = work.fence_probes;
  result["directional_terminal_states"] = work.directional_terminal_states;
  result["directional_byte_probes"] = work.directional_byte_probes;
  result["directional_visit_pairs"] = work.directional_visit_pairs;
  result["directional_fence_queries"] = work.directional_fence_queries;
  result["directional_intervening_probes"] = work.directional_intervening_probes;
  result["directional_budget_fallbacks"] = work.directional_budget_fallbacks;
  result["bounded_analysis_fallbacks"] = work.bounded_analysis_fallbacks;
  return result;
}

nb::dict GetDsaAllocationDecision(const ir::FunctionPtr& function, const ir::ProgramPtr& program) {
  const auto decision = adapter::GetDsaAllocationDecisionForTesting(function, program);
  const auto& result = decision.EffectiveResult();
  const auto* solution = result && result->solution ? &*result->solution : nullptr;

  nb::dict placement;
  placement["status"] = result                             ? SolveStatusName(result->status)
                        : decision.skip_reason             ? "skipped"
                        : !decision.capacity_error.empty() ? "capacity_precheck_failed"
                                                           : "empty";
  placement["skip_reason"] =
      decision.skip_reason ? nb::cast(SkipReasonName(*decision.skip_reason)) : nb::none();
  placement["capacity_error"] =
      decision.capacity_error.empty() ? nb::none() : nb::cast(decision.capacity_error);
  placement["strict_attempt"] = SerializeAttempt(decision.strict_result);
  placement["relaxed_attempt"] = SerializeAttempt(decision.relaxed_result);
  placement["active_pipeline_pairs"] = solution ? nb::cast(decision.active_pipeline_pairs) : nb::none();
  placement["recognition_work"] = SerializeRecognitionWork(decision.recognition_work);
  SerializeConstraints(decision, placement);
  placement["penalties"] = SerializeEffectivePenalties(decision, solution != nullptr);
  placement["selected_offsets"] = nb::none();
  placement["objective"] = nb::none();
  if (result && solution) {
    nb::dict offsets;
    for (const auto& [buffer, offset] : solution->offsets) {
      offsets[nb::int_(IntervalId(decision, buffer))] = offset;
    }
    nb::dict peaks;
    for (const auto& [pool, peak] : result->objective.peak_by_pool) peaks[nb::cast(PoolName(pool))] = peak;
    nb::dict objective;
    objective["reuse_cost"] = result->objective.reuse_cost;
    objective["separated_bytes"] = result->objective.separated_bytes;
    objective["address_overlaps"] = result->objective.address_overlaps;
    objective["address_guard_satisfied"] = result->objective.address_guard_satisfied;
    objective["total_peak"] = result->objective.total_peak;
    objective["max_peak"] = result->objective.max_peak;
    objective["peak_by_pool"] = std::move(peaks);
    placement["selected_offsets"] = std::move(offsets);
    placement["objective"] = std::move(objective);
  }

  nb::list edges;
  for (const auto& penalty : decision.recognized_penalties) {
    edges.append(SerializeDsaReusePenaltyEdge(penalty, decision.interval_names.at(penalty.first_interval),
                                              decision.interval_names.at(penalty.second_interval)));
  }
  nb::dict report;
  report["placement"] = std::move(placement);
  report["production_edges"] = decision.skip_reason ? nb::none() : nb::object(std::move(edges));
  return report;
}

}  // namespace

void BindDsaAllocationTesting(nb::module_& testing) {
  testing.def("get_dsa_allocation_decision", &GetDsaAllocationDecision, nb::arg("function"),
              nb::arg("program") = nb::none(),
              "Observe the active DSA-RP allocator on a pre-allocation function without changing the IR.");
}

}  // namespace pypto::python
