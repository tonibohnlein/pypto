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

#include <any>
#include <cassert>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/core/error.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/dsa/dsa_reuse_penalty_solver.h"
#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "src/ir/transforms/dsa/execution_analysis.h"

namespace {

namespace adapter = pypto::ir::dsa_adapter;
namespace dsa = pypto::ir::dsa;

namespace ir = pypto::ir;

void TestWindowMerge(bool reverse, bool covering_first, bool covering) {
  // A native DMA history holds only eight stores. Exercise the sweep's
  // actual pair merge with independent single-window exposures instead.
  adapter::ReuseWindows merged;
  const auto add = [&](uint64_t begin, uint64_t end) {
    merged.Add(reverse, !reverse, {{{begin, end}, {0, 1}}});
  };
  if (covering && covering_first) add(0, 3);
  for (uint64_t i = 0; i < 17; ++i) add(2 * i, 2 * i + 1);
  if (covering && !covering_first) add(0, 3);
  std::vector<dsa::PairedReuseWindow> windows{{{0, 1}, {0, 1}}};
  if (!covering) {
    assert(!merged.Finish(windows) && windows.empty());
    merged.Add(!reverse, reverse, {});
    assert(merged.Whole() && merged.Finish(windows) && windows.empty());
    return;
  }
  assert(merged.Finish(windows) && windows.size() == 16);
  for (size_t i = 0; i < windows.size(); ++i) {
    const auto& pair = windows[i];
    const auto& rows = reverse ? pair.second : pair.first;
    const auto& single = reverse ? pair.first : pair.second;
    assert(rows.begin == (i == 0 ? 0 : 2 * i + 2) && rows.end == 2 * i + 3);
    assert(single.begin == 0 && single.end == 1);
  }
}

void TestPairedWindows(bool reverse, bool pipeline) {
  const auto span = ir::Span::unknown();
  const auto space = ir::MemorySpace::Vec;
  const auto dtype = pypto::DataType::FP16;
  const auto tuple = [&](int64_t row, int64_t col) {
    return std::make_shared<ir::MakeTuple>(
        std::vector<ir::ExprPtr>{std::make_shared<ir::ConstInt>(row, pypto::DataType::INDEX, span),
                                 std::make_shared<ir::ConstInt>(col, pypto::DataType::INDEX, span)},
        span);
  };
  const auto tile = [&](const char* name, int64_t rows, const ir::MemRefPtr& ref) {
    const auto type =
        std::make_shared<ir::TileType>(std::vector<int64_t>{rows, 16}, dtype, ref, std::nullopt, space);
    return std::make_shared<ir::Var>(name, type, span);
  };
  const auto base = std::make_shared<ir::Var>("base", ir::GetPtrType(), span);
  const auto other = std::make_shared<ir::Var>("other", ir::GetPtrType(), span);
  const auto ref = std::make_shared<ir::MemRef>(base, 0, 128, span);
  const auto next = std::make_shared<ir::MemRef>(other, 0, 32, span);
  const auto prior = tile("prior", 4, ref);
  const auto fill = tile("fill", 1, next);
  const auto tensor = std::make_shared<ir::TensorType>(tuple(2, 16)->elements_, dtype);
  const auto out = std::make_shared<ir::Var>("out", tensor, span);
  const auto& ops = ir::OpRegistry::GetInstance();
  const auto assign_fill = [&](const ir::VarPtr& var, int64_t rows) {
    const auto value = std::make_shared<ir::ConstFloat>(1.0, dtype, span);
    const auto call = std::make_shared<ir::Call>(
        ops.GetOp("tile.full"), std::vector<ir::ExprPtr>{tuple(rows, 16), value},
        std::vector<std::pair<std::string, std::any>>{{"dtype", dtype}}, var->GetType(), span);
    return std::make_shared<ir::AssignStmt>(var, call, span);
  };
  std::vector<ir::StmtPtr> body{ir::CreateAllocStatement(ref, space), ir::CreateAllocStatement(next, space),
                                assign_fill(prior, 4)};
  for (int row : {0, 2}) {
    const auto view = tile("view", 1, std::make_shared<ir::MemRef>(base, row * 32, 32, span));
    const auto slice = std::make_shared<ir::Call>(
        ops.GetOp("tile.slice"), std::vector<ir::ExprPtr>{prior, tuple(1, 16), tuple(row, 0)},
        view->GetType(), span);
    const auto store = std::make_shared<ir::Call>(
        ops.GetOp("tile.store"), std::vector<ir::ExprPtr>{view, tuple(row / 2, 0), out}, tensor, span);
    body.push_back(std::make_shared<ir::AssignStmt>(view, slice, span));
    body.push_back(
        std::make_shared<ir::AssignStmt>(std::make_shared<ir::Var>("stored", tensor, span), store, span));
  }
  body.push_back(assign_fill(fill, 1));
  const auto function = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{out}, std::vector<ir::ParamDirection>{ir::ParamDirection::Out},
      std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(body, span), span, ir::FunctionType::AIV);
  adapter::AllocationPlan plan{{{prior, 0, 4, space, 128}, {fill, 5, 6, space, 32}}, {}};
  if (reverse) std::swap(plan.intervals[0], plan.intervals[1]);
  if (pipeline) plan.separations.push_back({0, 1, {adapter::AllocationSeparationReason::PipelineStage}, {0}});
  const auto& backend = pypto::backend::Backend910::Instance();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::None, {},
                          ir::MemoryPlanner::DsaRP, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  const auto problems =
      adapter::BuildProblems(function, plan, ir::DefaultMemoryAllocatorPolicy{}, {}, &backend);
  context.ExitContext();
  const auto& prepared = problems.at(space);
  const auto& problem = prepared.strict_problem;
  const auto& penalties = pipeline ? prepared.pipeline_hazard_pairs : problem.ReusePenalties();
  assert(penalties.size() == 1);
  const auto& penalty = penalties.front();
  assert(penalty.first == 0 && penalty.second == 1 && penalty.weight == 1);
  assert(penalty.windows.size() == 2);
  for (size_t i = 0; i < 2; ++i) {
    const auto& pair = penalty.windows[i];
    const auto old = reverse ? pair.second : pair.first;
    const auto incoming = reverse ? pair.first : pair.second;
    assert(old.begin == 64 * i && old.end == 64 * i + 32);
    assert(incoming.begin == 0 && incoming.end == 32);
  }
  const auto relaxed = problem.RelaxSeparationsToPenalties(prepared.pipeline_pairs, 10);
  assert(relaxed);
  for (uint64_t offset : {0, 32, 64}) {
    dsa::DsaSolution solution;
    solution.offsets = {{0, reverse ? offset : 0}, {1, reverse ? 0 : offset}};
    assert(dsa::ValidateSolution(*relaxed, solution).empty());
    assert(dsa::EvaluateReuseCost(*relaxed, solution) == (pipeline ? 10 : offset == 32 ? 0 : 1));
    assert(prepared.CountPipelineHazards(solution) == (pipeline && offset != 32 ? 1 : 0));
  }
  dsa::DsaSolution overflow;
  overflow.offsets = {{0, 0}, {1, std::numeric_limits<uint64_t>::max() - 1}};
  assert(prepared.CountPipelineHazards(overflow) == 0);
}

adapter::PreparedProblem MakeProblem() {
  adapter::PreparedProblem prepared{dsa::DsaProblem::Create(4).value(), {}, {{0, 1}, {0, 2}}, {}, {0, 1}};
  auto& strict = prepared.strict_problem;
  for (dsa::BufferId id = 0; id < 4; ++id) {
    assert(strict.AddBuffer({id, 2, 2, {id, id + 1}}));
  }
  for (const auto& pair : prepared.pipeline_pairs) assert(strict.AddSeparation(pair));
  // Only two slots fit. The mandatory separations force 0 and 1 into one
  // slot and 2 and 3 into the other, so just one released pair overlaps.
  assert(strict.AddSeparation({0, 3}));
  assert(strict.AddSeparation({1, 3}));
  assert(strict.AddSeparation({1, 2}));
  assert(strict.AddReusePenalty({0, 1, 1}));
  assert(strict.AddReusePenalty({2, 3, 1, {{{0, 1}, {0, 1}}}}));
  return prepared;
}

void TestStrictFitKeepsPipelineSeparation() {
  adapter::PreparedProblem prepared{dsa::DsaProblem::Create(4).value(), {}, {{0, 1}}, {}, {0}};
  auto& strict = prepared.strict_problem;
  assert(strict.AddBuffer({0, 2, 2, {0, 1}}));
  assert(strict.AddBuffer({1, 2, 2, {1, 2}}));
  assert(strict.AddSeparation({0, 1}));
  const auto result = adapter::SolveWithPipelineIntent(prepared);
  assert(result.strict_status == dsa::SolveStatus::kFeasible);
  assert(!result.relaxed_problem);
  assert(result.result.solution && dsa::ValidateSolution(strict, *result.result.solution).empty());
}

void TestPipelineWeight() {
  const auto prepared = MakeProblem();
  const auto result = adapter::SolveWithPipelineIntent(prepared);
  assert(result.strict_status == dsa::SolveStatus::kNoFit);
  assert(result.result.status == dsa::SolveStatus::kFeasible);
  assert(result.relaxed_problem.has_value());
  assert(prepared.pipeline_pairs.size() == 2);
  const auto& relaxed = result.relaxed_problem.value();
  const auto& solution = result.result.solution.value();
  assert(relaxed.Separations().size() == 3);
  std::set<std::pair<dsa::BufferId, dsa::BufferId>> hard;
  for (const auto& pair : relaxed.Separations()) hard.emplace(pair.first, pair.second);
  assert(hard.size() == 3 && hard.count({0, 3}) && hard.count({1, 3}) && hard.count({1, 2}));
  assert(dsa::CountOverlappingPairs(relaxed, solution, prepared.pipeline_pairs) == 1);
  // The shared pair adds 10 to its ordinary unit penalty once. The window
  // on 2/3 still costs one and the disjoint pair 0/2 costs zero.
  assert(relaxed.ReusePenalties().at(1).windows.size() == 1);
  assert(relaxed.ReusePenalties().size() == 3);
  assert(relaxed.ReusePenalties().front().weight == 11);
  assert(dsa::EvaluateReuseCost(relaxed, solution) == 12);
  assert(result.result.reuse_cost == 12);
  assert(adapter::SolveWithPipelineIntent(prepared, 7).result.reuse_cost == 9);
}

adapter::PreparedProblem MakeFiveCycle() {
  adapter::PreparedProblem prepared{dsa::DsaProblem::Create(2).value(), {}, {}, {}, {0}};
  auto& strict = prepared.strict_problem;
  for (dsa::BufferId id = 0; id < 5; ++id) {
    assert(strict.AddBuffer({id, 1, 1, {id, id + 1}}));
  }
  // Every clique of the five-cycle fits in two bytes, but alternating the
  // two addresses must leave one edge overlapping.
  for (dsa::BufferId id = 0; id < 5; ++id) {
    const dsa::Separation edge{id, (id + 1) % 5};
    assert(strict.AddSeparation(edge));
  }
  return prepared;
}

void TestStrictHeuristicMiss() {
  auto prepared = MakeFiveCycle();
  prepared.pipeline_pairs = prepared.strict_problem.Separations();
  const auto result = adapter::SolveWithPipelineIntent(prepared);
  assert(result.strict_status == dsa::SolveStatus::kHeuristicMiss);
  assert(result.result.status == dsa::SolveStatus::kFeasible);
  assert(result.relaxed_problem.has_value());
  assert(prepared.pipeline_pairs.size() == 5);
  const auto& relaxed = result.relaxed_problem.value();
  assert(relaxed.Separations().empty());
  assert(dsa::CountOverlappingPairs(relaxed, result.result.solution.value(), prepared.pipeline_pairs) == 1);
  assert(result.result.reuse_cost == 10);
}

void RequireTerminalMiss(const adapter::PipelineSolveResult& result) {
  assert(result.strict_status == dsa::SolveStatus::kHeuristicMiss);
  assert(result.result.status == dsa::SolveStatus::kHeuristicMiss);
  assert(!result.result.solution && !result.result.capacity_conflict);
}

void TestTerminalMiss() {
  auto prepared = MakeFiveCycle();
  const auto hard_only = adapter::SolveWithPipelineIntent(prepared);
  RequireTerminalMiss(hard_only);
  assert(!hard_only.relaxed_problem);

  // Releasing a separate pair cannot make the mandatory cycle fit.
  auto& strict = prepared.strict_problem;
  assert(strict.AddBuffer({5, 1, 1, {5, 6}}));
  assert(strict.AddBuffer({6, 1, 1, {6, 7}}));
  assert(strict.AddSeparation({5, 6}));
  prepared.pipeline_pairs.push_back({5, 6});
  const auto result = adapter::SolveWithPipelineIntent(prepared);
  RequireTerminalMiss(result);
  assert(result.relaxed_problem);
  const auto& relaxed = *result.relaxed_problem;
  assert(strict.Separations().size() == 6 && strict.ReusePenalties().empty());
  assert(relaxed.Separations().size() == 5 && relaxed.ReusePenalties().size() == 1);
  const auto& penalty = relaxed.ReusePenalties().front();
  assert(penalty.first == 5 && penalty.second == 6 && penalty.weight == 10);
  const auto& eligible = strict.Separations().back();
  assert(eligible.first == 5 && eligible.second == 6);
  for (dsa::BufferId id = 0; id < 5; ++id) {
    const auto& original = strict.Separations().at(id);
    const auto& retained = relaxed.Separations().at(id);
    assert(original.first == id && original.second == (id + 1) % 5);
    assert(retained.first == original.first && retained.second == original.second);
  }
}

void TestStrictWitnessDoesNotSurviveRelaxation() {
  auto prepared = MakeFiveCycle();
  // The pipeline edge creates a triangle requiring three bytes. Releasing
  // it leaves the original cycle, for which the capacity check proves nothing.
  assert(prepared.strict_problem.AddSeparation({0, 2}));
  prepared.pipeline_pairs.push_back({0, 2});
  const auto result = adapter::SolveWithPipelineIntent(prepared);
  assert(result.strict_status == dsa::SolveStatus::kNoFit);
  assert(result.relaxed_problem);
  assert(result.result.status == dsa::SolveStatus::kHeuristicMiss);
  assert(!result.result.capacity_conflict);
}

void TestWeightOverflow() {
  const auto prepared = MakeProblem();
  // The first conversion fits exactly. The second would overflow the total
  // even though that pair would be disjoint in the final placement.
  try {
    (void)adapter::SolveWithPipelineIntent(prepared, std::numeric_limits<uint64_t>::max() - 2);
    assert(false && "expected pipeline penalty weight overflow");
  } catch (const pypto::InternalError& error) {
    assert(std::string(error.what()).find("weight overflow") != std::string::npos);
  }
  const auto& strict = prepared.strict_problem;
  assert(strict.Separations().size() == 5);
  assert(strict.ReusePenalties().size() == 2);
  assert(strict.ReusePenalties().front().weight == 1);
  assert(adapter::SolveWithPipelineIntent(prepared).result.reuse_cost == 12);
}

}  // namespace

int main() {
  for (bool reverse : {false, true}) {
    TestWindowMerge(reverse, false, false);
    TestWindowMerge(reverse, true, true);
    TestWindowMerge(reverse, false, true);
  }
  TestPairedWindows(false, false);
  TestPairedWindows(true, false);
  TestPairedWindows(true, true);
  TestStrictFitKeepsPipelineSeparation();
  TestPipelineWeight();
  TestStrictHeuristicMiss();
  TestTerminalMiss();
  TestStrictWitnessDoesNotSurviveRelaxation();
  TestWeightOverflow();
}
