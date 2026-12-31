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
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ir/transforms/dsa/execution_control.h"
#include "ir/transforms/dsa/operation_effects.h"
#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace {
namespace ir = pypto::ir;
namespace adapter = pypto::ir::dsa_adapter;
using Kind = adapter::ControlEdge::Kind;
using pypto::DataType;

const auto span = ir::Span::unknown();

ir::ExprPtr Index(int64_t value) { return std::make_shared<ir::ConstInt>(value, DataType::INDEX, span); }

ir::VarPtr Scalar(const std::string& name, DataType dtype = DataType::INDEX) {
  return std::make_shared<ir::Var>(name, std::make_shared<ir::ScalarType>(dtype), span);
}

ir::ControlFlowBodyPtr Body(std::vector<ir::StmtPtr> stmts = {}, std::vector<ir::ExprPtr> values = {}) {
  return std::make_shared<ir::ControlFlowBody>(stmts, values, span);
}

ir::StmtPtr Barrier(const std::string& name = "system.bar_all", const std::string& core = "") {
  const auto op = ir::OpRegistry::GetInstance().GetOp(name);
  std::vector<std::pair<std::string, std::any>> kwargs;
  if (!core.empty()) kwargs.emplace_back("core_type", core);
  const auto call =
      std::make_shared<ir::Call>(op, std::vector<ir::ExprPtr>{}, kwargs, ir::GetVoidType(), span);
  return std::make_shared<ir::EvalStmt>(call, span);
}

ir::StmtPtr Branch(const ir::ExprPtr& condition, const ir::StmtPtr& body) {
  return std::make_shared<ir::IfStmt>(condition, Body({body}), Body(), std::vector<ir::VarPtr>{}, span);
}

ir::FunctionPtr Kernel(std::vector<ir::StmtPtr> stmts) {
  return std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(stmts, span), span, ir::FunctionType::AIV);
}

const adapter::ControlEdge& Edge(const adapter::ControlPoint& point, Kind kind) {
  for (const auto& edge : point.successors) {
    if (edge.kind == kind) return edge;
  }
  assert(false);
  return point.successors.front();
}

// Observing lexical occurrences must not change point IDs, edges or bindings.
void CheckGraphOnly(const ir::FunctionPtr& function, const adapter::ExecutionControl& combined) {
  const auto graph = adapter::BuildExecutionControl(function);
  assert(graph.regions.size() == combined.regions.size());
  for (size_t i = 0; i < graph.regions.size(); ++i) {
    assert(graph.regions[i].parent == combined.regions[i].parent);
    assert(graph.regions[i].owner == combined.regions[i].owner);
  }
  assert(graph.points.size() == combined.points.size());
  for (size_t i = 0; i < graph.points.size(); ++i) {
    const auto& a = graph.points[i];
    const auto& b = combined.points[i];
    assert(a.region == b.region && a.statement == b.statement && a.site == b.site);
    assert(a.successors.size() == b.successors.size());
    for (size_t j = 0; j < a.successors.size(); ++j) {
      const auto& lhs = a.successors[j];
      const auto& rhs = b.successors[j];
      assert(lhs.target == rhs.target && lhs.kind == rhs.kind && lhs.bindings == rhs.bindings);
    }
  }
}

void CheckControl() {
  const auto guard = Scalar("p", DataType::BOOL);
  const auto initial = Index(7);
  const auto carry = std::make_shared<ir::IterArg>("carry", initial->GetType(), initial, span);
  const auto result = Scalar("result");
  const auto join = Scalar("join");
  const auto index = Scalar("i");
  const auto start = Index(2);
  const auto scalar =
      std::make_shared<ir::AssignStmt>(guard, std::make_shared<ir::ConstBool>(true, span), span);
  const auto skip = Branch(guard, std::make_shared<ir::ContinueStmt>(span));
  const auto stop = Branch(guard, std::make_shared<ir::BreakStmt>(span));
  const auto ret = std::make_shared<ir::ReturnStmt>(span);
  const auto early = Branch(guard, ret);
  const auto choose = std::make_shared<ir::IfStmt>(
      guard, Body({Barrier()}, {index}), Body({Barrier()}, {carry}), std::vector<ir::VarPtr>{join}, span);
  const auto loop = std::make_shared<ir::ForStmt>(
      index, start, Index(10), Index(2), std::vector<ir::IterArgPtr>{carry},
      Body({skip, stop, early, choose}, {join}), std::vector<ir::VarPtr>{result}, span);
  const auto function = Kernel({scalar, loop, Barrier()});
  adapter::ExecutionControl graph;
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend, &graph);
  CheckGraphOnly(function, graph);
  const auto plain = adapter::CollectOperationSites(function, backend);
  assert(sites.size() == 3 && plain.size() == sites.size());
  for (size_t i = 0; i < sites.size(); ++i) {
    assert(sites[i].operation == plain[i].operation && sites[i].global_order == i + 2);
    assert(sites[i].path == plain[i].path && sites[i].path.in_loop == (i < 2));
    assert(sites[i].effects.slots.empty() && sites[i].effects.ordering == adapter::Ordering::Explicit);
  }
  assert(sites[0].path.id == 5 && sites[1].path.id == 6 && sites[2].path.id == 0);
  assert(graph.regions.size() == 7 && graph.regions[1].owner == loop);
  assert(graph.regions[5].parent == 1 && graph.regions[6].owner == choose);
  const auto& points = graph.points;
  assert(points[0].statement == scalar && !points[0].site && points[1].successors.empty());
  const auto& enter = Edge(points[Edge(points[0], Kind::Next).target], Kind::Enter);
  assert(enter.bindings.size() == 2 && enter.bindings[0].first == index && enter.bindings[0].second == start);
  assert(enter.bindings[1].first == carry && enter.bindings[1].second == initial);
  const auto& test = points[enter.target];
  assert(test.statement == loop);
  const auto& first = points[Edge(test, Kind::Body).target];
  assert(first.statement == skip);
  const auto& latch = points[Edge(points[Edge(first, Kind::Then).target], Kind::Continue).target];
  assert(Edge(latch, Kind::Backedge).target == enter.target);
  const auto& second = points[Edge(first, Kind::Else).target];
  assert(second.statement == stop);
  const auto exit = Edge(test, Kind::Exit).target;
  assert(Edge(points[Edge(second, Kind::Then).target], Kind::Break).target == exit);
  const auto& leave = Edge(points[exit], Kind::Next);
  assert(leave.bindings.size() == 1 && leave.bindings[0].first == result &&
         leave.bindings[0].second == carry);
  assert(points[leave.target].site == 2);
  const auto& third = points[Edge(second, Kind::Else).target];
  assert(Edge(points[Edge(third, Kind::Then).target], Kind::Return).target == 1);
  const auto& branch = points[Edge(third, Kind::Else).target];
  assert(branch.statement == choose);
  for (const auto kind : {Kind::Then, Kind::Else}) {
    const auto& arm = points[Edge(branch, kind).target];
    assert(arm.site == (kind == Kind::Then ? 0 : 1));
    const auto& yield = Edge(points[Edge(arm, Kind::Next).target], Kind::Yield);
    assert(yield.bindings.size() == 1 && yield.bindings[0].first == join);
    assert(yield.bindings[0].second == (kind == Kind::Then ? ir::ExprPtr(index) : ir::ExprPtr(carry)));
    const auto& next = Edge(points[yield.target], Kind::Yield);
    assert(next.bindings.size() == 1 && next.bindings[0].first == carry && next.bindings[0].second == join);
    assert(&points[next.target] == &latch);
  }
}

void CheckSitesAndScheduling() {
  const auto dep = Scalar("dep", DataType::TASK_ID);
  const auto tuple = std::make_shared<ir::TupleType>(std::vector<ir::TypePtr>{dep->GetType()});
  const auto callee = std::make_shared<ir::GlobalVar>("external");
  const auto submit = std::make_shared<ir::Submit>(callee, std::vector<ir::ExprPtr>{},
                                                   std::vector<ir::ExprPtr>{dep}, tuple, span);
  const auto call = std::make_shared<ir::Call>(callee, std::vector<ir::ExprPtr>{}, dep->GetType(), span);
  const auto ret = std::make_shared<ir::ReturnStmt>(std::vector<ir::ExprPtr>{call, call}, span);
  const auto parallel = std::make_shared<ir::ForStmt>(Scalar("j"), Index(0), Index(4), Index(1),
                                                      std::vector<ir::IterArgPtr>{}, Body({Barrier()}),
                                                      std::vector<ir::VarPtr>{}, span, ir::ForKind::Parallel);
  const auto function = Kernel({parallel, std::make_shared<ir::EvalStmt>(submit, span), ret, Barrier()});
  adapter::ExecutionControl graph;
  const auto sites = adapter::CollectOperationSites(function, pypto::backend::Backend910::Instance(), &graph);
  CheckGraphOnly(function, graph);
  const auto plain = adapter::CollectOperationSites(function, pypto::backend::Backend910::Instance());
  assert(plain.size() == sites.size());
  for (size_t i = 0; i < sites.size(); ++i) {
    assert(plain[i].operation == sites[i].operation && plain[i].result == sites[i].result);
    assert(plain[i].global_order == sites[i].global_order && plain[i].path == sites[i].path);
    assert(plain[i].path.in_loop == sites[i].path.in_loop);
  }
  assert(sites.size() == 5 && sites[1].operation == submit && submit->deps_.front() == dep);
  assert(sites[1].effects.may_have_unlisted_effects);
  assert(sites[2].global_order == sites[3].global_order && sites[2].operation == sites[3].operation);
  assert(Edge(graph.points[0], Kind::Opaque).target != 1);
  // The repeated return value has two distinct occurrences. The lexical
  // suffix is still indexed but no edge may enter its barrier.
  std::vector<size_t> point_for_site(sites.size(), graph.points.size());
  for (size_t id = 0; id < graph.points.size(); ++id) {
    if (const auto site = graph.points[id].site) {
      assert(*site < sites.size() && point_for_site[*site] == graph.points.size());
      point_for_site[*site] = id;
    }
  }
  for (auto id : point_for_site) assert(id < graph.points.size());
  assert(Edge(graph.points[point_for_site[2]], Kind::Next).target == point_for_site[3]);
  assert(Edge(graph.points[point_for_site[3]], Kind::Return).target == 1);
  for (const auto& point : graph.points) {
    for (const auto& edge : point.successors) {
      assert(edge.kind != Kind::Backedge && edge.target != point_for_site[4]);
    }
  }

  // The Submit's output slot is bound by a later tuple projection, even
  // when the caller only requests the lexical sites.
  const auto tile = std::make_shared<ir::TileType>(std::vector<ir::ExprPtr>{Index(8)}, DataType::FP32);
  const auto outputs = std::make_shared<ir::TupleType>(std::vector<ir::TypePtr>{tile, dep->GetType()});
  const auto task = std::make_shared<ir::Submit>(callee, std::vector<ir::ExprPtr>{},
                                                 std::vector<ir::ExprPtr>{dep}, outputs, span);
  const auto result = std::make_shared<ir::Var>("result", outputs, span);
  const auto field = std::make_shared<ir::Var>("field", tile, span);
  const auto projected = Kernel({
      std::make_shared<ir::AssignStmt>(result, task, span),
      std::make_shared<ir::AssignStmt>(field, std::make_shared<ir::TupleGetItemExpr>(result, 0, span), span),
  });
  for (auto* control : {&graph, static_cast<adapter::ExecutionControl*>(nullptr)}) {
    const auto bound =
        adapter::CollectOperationSites(projected, pypto::backend::Backend910::Instance(), control);
    assert(bound.size() == 1 && bound[0].effects.slots.size() == 1);
    const auto& slot = bound[0].effects.slots.front();
    assert(slot.is_result && slot.index == 0 && slot.binding == field);
  }
}

void CheckDeepNesting() {
  const auto condition = Scalar("p", DataType::BOOL);
  constexpr size_t depth = 4096;
  std::vector<ir::StmtPtr> layers{Barrier()};
  for (size_t i = 0; i < depth; ++i) layers.push_back(Branch(condition, layers.back()));
  adapter::ExecutionControl graph;
  const auto sites =
      adapter::CollectOperationSites(Kernel({layers.back()}), pypto::backend::Backend910::Instance(), &graph);
  assert(sites.size() == 1 && sites[0].path.id == depth);
  assert(graph.regions.size() == depth + 1 && graph.points.size() == 2 * depth + 2);
  // Release outer nodes first so destruction also stays bounded.
  graph = {};
  while (!layers.empty()) layers.pop_back();
}

}  // namespace

int main() {
  CheckControl();
  CheckSitesAndScheduling();
  CheckDeepNesting();
}
