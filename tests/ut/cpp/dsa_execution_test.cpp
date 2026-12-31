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
#include <any>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "ir/transforms/dsa/execution_analysis.h"
#include "ir/transforms/dsa/execution_control.h"
#include "ir/transforms/dsa/execution_native.h"
#include "ir/transforms/dsa/loop_partition.h"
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
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir::dsa_adapter {
struct ExecutionAnalysisTest {
  using Status = ExecutionAnalysis::SummaryStatus;
  static auto Decide(const ExecutionAnalysis& analysis, AccessId old, AccessId incoming,
                     std::vector<dsa::PairedReuseWindow>* windows = nullptr) {
    const auto decision = analysis.Decide(old, incoming, windows);
    assert(!decision.absent || decision.summary == Status::Finite);
    assert(!decision.absent || decision.correlated == Order::Unknown ||
           decision.correlated == Order::Excluded);
    assert(decision.result == (decision.absent ? Order::Excluded : decision.correlated));
    assert(!windows || decision.result == Order::Exposed || windows->empty());
    return decision;
  }
};
}  // namespace pypto::ir::dsa_adapter

namespace {
namespace ir = pypto::ir;
namespace adapter = pypto::ir::dsa_adapter;
using Kind = adapter::ControlEdge::Kind;
using adapter::Direction;
using adapter::ExecutionAnalysis;
using adapter::ExecutionIssue;
using adapter::Order;
using Proof = adapter::ExecutionAnalysisTest;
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

void CheckScalarBounds() {
  using adapter::execution_detail::Bound;
  using adapter::execution_detail::RestrictBounds;
  const auto n = Scalar("n");
  constexpr auto low = std::numeric_limits<int64_t>::min();
  constexpr auto high = std::numeric_limits<int64_t>::max();

  // Enumerate a small signed domain independently of the clipping
  // arithmetic. Include wrapped bands and a singleton between gaps.
  for (int64_t period = 1; period <= 6; ++period) {
    for (int64_t width = 1; width <= std::max<int64_t>(1, period - 1); ++width) {
      for (int64_t origin = -period; origin <= period; ++origin) {
        for (int64_t lo = -8; lo <= 8; ++lo) {
          for (int64_t hi = lo; hi <= 8; ++hi) {
            const Bound prior{n.get(), -7, 7, period, origin, width};
            auto clipped = prior;
            std::vector<int64_t> expected;
            for (auto v = std::max<int64_t>(-7, lo); v <= std::min<int64_t>(7, hi); ++v) {
              if ((v - origin + 12 * period) % period < width) expected.push_back(v);
            }
            assert(clipped.Clip(lo, hi) == !expected.empty());
            if (expected.empty()) {
              assert(clipped == prior);
            } else {
              assert(clipped.lo == expected.front() && clipped.hi == expected.back());
              assert(clipped.SubsetOf(prior));
            }
          }
        }
      }
    }
  }

  // At either extreme the next admissible residue can lie outside
  // int64_t. A singleton there is empty, with no partial endpoint edit.
  for (const auto edge : {low, high}) {
    const auto inward = edge == low ? 1 : -1;
    const Bound prior{n.get(), low, high, 3, edge + inward, 1};
    auto clipped = prior;
    assert(clipped.Clip(edge, edge) == false && clipped == prior);
    assert(clipped.Clip(low, high) == true);
    assert((edge == low ? clipped.lo : clipped.hi) == edge + inward);
    std::vector<Bound> bounds{{n.get(), low, high}};
    size_t cost = 0;
    assert(RestrictBounds(bounds, {n.get(), edge, edge}, true, nullptr, cost) == true);
    assert((edge == low ? bounds.front().lo : bounds.front().hi) == edge + inward);
    bounds.front() = clipped;
    assert(RestrictBounds(bounds, {n.get(), edge + inward, edge + inward}, true, nullptr, cost) == true);
    assert((edge == low ? bounds.front().lo : bounds.front().hi) == edge + 4 * inward);
  }

  const Bound wrapped{n.get(), -7, 8, 6, -1, 4};
  assert((Bound{n.get(), -6, 6, 6, 6, 2}.SubsetOf(wrapped)));
  assert(!(Bound{n.get(), -6, 6, 6, 2, 2}.SubsetOf(wrapped)));
  assert(!(Bound{n.get(), -6, 6, 3, 0, 1}.SubsetOf(wrapped)));
  assert(!(Bound{n.get(), -6, 6}.SubsetOf(wrapped)));
  for (auto invalid :
       {Bound{n.get(), 0, 1, 0}, Bound{n.get(), 0, 1, 2, 0, 0}, Bound{n.get(), 0, 1, 2, 0, 3}}) {
    const auto original = invalid;
    assert(!invalid.Clip(0, 0) && invalid == original);
  }

  // A failed insertion or edit must leave the entire collection and
  // the last binding slot intact, even though the attempt costs work.
  std::vector<ir::VarPtr> inputs;
  std::vector<Bound> bounds;
  size_t cost = 0;
  for (size_t i = 1; i < adapter::execution_detail::kMaxBindings; ++i) {
    inputs.push_back(Scalar("input"));
    assert(RestrictBounds(bounds, {inputs.back().get(), -3, 3}, false, nullptr, cost) == true);
  }
  const auto saved = bounds;
  const auto previous_cost = cost;
  assert(!RestrictBounds(bounds, {n.get(), 0, 0}, true, nullptr, cost));
  assert(bounds == saved && cost > previous_cost);
  assert(!RestrictBounds(bounds, {inputs.front().get(), 0, 0}, true, nullptr, cost));
  assert(RestrictBounds(bounds, {inputs.back().get(), 4, 5}, false, nullptr, cost) == false);
  assert(bounds == saved);
  const auto other = Scalar("other");
  assert(RestrictBounds(bounds, {other.get(), 0, 0}, false, nullptr, cost) == true);
  assert(bounds.back().var == other.get() && bounds.size() == adapter::execution_detail::kMaxBindings);
  const auto full = bounds;
  assert(!RestrictBounds(bounds, {n.get(), 0, 0}, false, nullptr, cost) && bounds == full);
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

adapter::ExecutionControl Flow(const std::vector<ir::StmtPtr>& statements) {
  return adapter::BuildExecutionControl(Kernel(statements));
}

ExecutionIssue Access(ir::PipeType pipe, const ir::VarPtr& root, Direction direction) {
  return {pipe, {{0, direction, root.get()}}, {}, {}};
}

// Compare all pairs, including unknown and excluded answers. Window
// insertion order is immaterial, but each pair must stay correlated.
void CheckSchedule(const ExecutionAnalysis& first, const ExecutionAnalysis& second,
                   const std::vector<ExecutionIssue>& issues) {
  assert(first.Complete() && second.Complete());
  const auto left = first.Endpoints();
  const auto right = second.Endpoints();
  assert(left.size() == right.size());
  std::vector<adapter::AccessId> ids;
  for (size_t i = 0; i < left.size(); ++i) {
    const auto& a = left[i];
    const auto& b = right[i];
    const auto& slot = issues[a.id.site].accesses[a.id.access];
    assert(!a.incoming || slot.direction == Direction::Write);
    assert(a.root == slot.root && a.pipe == issues[a.id.site].pipe);
    assert(a.id.site == b.id.site && a.id.access == b.id.access && a.root == b.root && a.pipe == b.pipe &&
           a.space == b.space && a.incoming == b.incoming);
  }
  for (size_t site = 0; site < issues.size(); ++site) {
    for (size_t access = 0; access < issues[site].accesses.size(); ++access) {
      const auto& slot = issues[site].accesses[access];
      for (const auto* analysis : {&first, &second}) {
        const auto id = analysis->AccessFor(site, slot.slot, slot.direction);
        assert(id.site == site && id.access == access);
      }
      ids.push_back({site, access});
    }
  }
  const auto compare = [](const ExecutionAnalysis& analysis, adapter::AccessId old, adapter::AccessId next) {
    std::vector<ir::dsa::PairedReuseWindow> windows;
    const auto decision = Proof::Decide(analysis, old, next, &windows);
    std::vector<ir::dsa::PairedReuseWindow> filtered;
    assert(analysis.Compare(old, next, &filtered) == decision.result);
    assert(windows.size() == filtered.size());
    for (size_t i = 0; i < windows.size(); ++i) {
      assert(windows[i].first.begin == filtered[i].first.begin &&
             windows[i].first.end == filtered[i].first.end &&
             windows[i].second.begin == filtered[i].second.begin &&
             windows[i].second.end == filtered[i].second.end);
    }
    std::vector<std::array<uint64_t, 4>> normalized;
    for (const auto& pair : windows) {
      normalized.push_back({pair.first.begin, pair.first.end, pair.second.begin, pair.second.end});
    }
    std::sort(normalized.begin(), normalized.end());
    return std::make_tuple(decision.correlated, decision.summary, decision.absent, decision.result,
                           normalized);
  };
  for (const auto old : ids) {
    for (const auto next : ids) assert(compare(first, old, next) == compare(second, old, next));
  }
}

void ReverseSchedule(adapter::ExecutionControl& graph) {
  for (auto& point : graph.points) std::reverse(point.successors.begin(), point.successors.end());
}

void CheckWaitsAndFirstUse() {
  const auto a = Scalar("a");
  const auto b = Scalar("b");
  const auto c = Scalar("c");
  const auto read = Access(ir::V, a, Direction::Read);
  const auto store = Access(ir::MTE3, a, Direction::Read);
  const auto refill = Access(ir::MTE2, b, Direction::Write);
  const auto graph = Flow({Barrier(), Barrier(), Barrier(), Barrier()});
  ExecutionIssue wait;
  wait.waits = {{ir::V, ir::MTE3}};
  const ExecutionAnalysis unrelated(graph, {read, store, wait, refill});
  assert(unrelated.Compare({0, 0}, {3, 0}) == Order::Candidate);
  assert(unrelated.Compare({1, 0}, {3, 0}) == Order::Candidate);
  wait.waits = {{ir::V, ir::MTE2}};
  const ExecutionAnalysis vector(graph, {read, store, wait, refill});
  assert(vector.Compare({0, 0}, {3, 0}) == Order::Excluded);
  assert(vector.Compare({1, 0}, {3, 0}) == Order::Candidate);
  wait.waits = {{ir::ALL, ir::ALL}};
  const ExecutionAnalysis fenced(graph, {read, store, wait, refill});
  assert(fenced.Compare({0, 0}, {3, 0}) == Order::Excluded);
  assert(fenced.Compare({1, 0}, {3, 0}) == Order::Excluded);

  // Neither slot order nor a fence turns an incoming read into a fresh write.
  auto update = refill;
  update.accesses.push_back({1, Direction::Read, b.get()});
  const ExecutionAnalysis tied(graph, {read, store, {}, update});
  assert(tied.Compare({0, 0}, {3, 0}) == Order::Excluded);
  auto simultaneous = refill;
  simultaneous.accesses.push_back({1, Direction::Read, c.get()});
  const ExecutionAnalysis grouped(graph, {read, store, {}, simultaneous});
  assert(grouped.Compare({3, 1}, {3, 0}) == Order::Excluded);
  assert(grouped.Compare({0, 0}, {3, 0}) == Order::Candidate);
  const ExecutionAnalysis consumed(graph, {Access(ir::V, b, Direction::Read), wait, read, refill});
  assert(consumed.Compare({2, 0}, {3, 0}) == Order::Excluded);
  const ExecutionAnalysis waw(graph, {Access(ir::V, a, Direction::Write), {}, {}, refill});
  assert(waw.Compare({0, 0}, {3, 0}) == Order::Candidate);

  // Synthetic issues specify all handoffs. A dependency on the first
  // refill has no scope over the second without an explicit wait.
  auto dependent = refill;
  dependent.waits = {{ir::V, ir::MTE2, 0}};
  const auto independent = Access(ir::MTE2, c, Direction::Write);
  const ExecutionAnalysis local(graph, {read, dependent, {}, independent});
  assert(local.Compare({0, 0}, {1, 0}) == Order::Excluded);
  assert(local.Compare({0, 0}, {3, 0}) == Order::Candidate);
}

void CheckPartialFirstUse() {
  const auto a = Scalar("a");
  const auto b = Scalar("b");
  const auto read = Access(ir::V, a, Direction::Read);
  auto refill = Access(ir::MTE2, b, Direction::Write);
  const auto graph = Flow({Barrier(), Barrier(), Barrier()});
  const auto partial = [&](uint64_t begin, uint64_t end) {
    auto access = Access(ir::V, b, Direction::Read).accesses.front();
    access.whole = false;
    access.extent = 96;
    access.partial = std::make_shared<const adapter::ByteRanges>(adapter::ByteRanges{{begin, end}});
    return access;
  };
  refill.accesses.front().extent = 96;
  refill.accesses.push_back(partial(0, 32));
  auto previous = Access(ir::V, b, Direction::Read);
  previous.accesses.front() = partial(64, 96);
  // The unconsumed middle row is still a first write, even though the
  // simultaneous read and the earlier read rule out both outer rows.
  const ExecutionAnalysis middle(graph, {read, previous, refill});
  assert(middle.Compare({0, 0}, {2, 0}) == Order::Candidate);
  refill.accesses.front().whole = false;
  refill.accesses.front().partial = partial(64, 96).partial;
  const ExecutionAnalysis consumed(graph, {read, previous, refill});
  assert(consumed.Compare({0, 0}, {2, 0}) == Order::Excluded);
  previous.accesses.front().partial.reset();
  const ExecutionAnalysis unknown(graph, {read, previous, refill});
  assert(unknown.Compare({0, 0}, {2, 0}) == Order::Unknown);
}

void CheckJoinsAndOpacity() {
  const auto a = Scalar("a");
  const auto b = Scalar("b");
  const auto p = Scalar("p", DataType::BOOL);
  const auto read = Access(ir::V, a, Direction::Read);
  const auto refill = Access(ir::MTE2, b, Direction::Write);
  ExecutionIssue wait;
  wait.waits = {{ir::ALL, ir::ALL}};
  auto bypass = Flow({Barrier(), Branch(p, Barrier()), Barrier()});
  const ExecutionAnalysis conditional(bypass, {read, wait, refill});
  assert(conditional.Compare({0, 0}, {2, 0}) == Order::Candidate);
  auto& arms = bypass.points[Edge(bypass.points[0], Kind::Next).target].successors;
  std::reverse(arms.begin(), arms.end());
  const ExecutionAnalysis reversed(bypass, {read, wait, refill});
  assert(reversed.Compare({0, 0}, {2, 0}) == Order::Candidate);
  const auto both =
      std::make_shared<ir::IfStmt>(p, Body({Barrier()}), Body({Barrier()}), std::vector<ir::VarPtr>{}, span);
  const ExecutionAnalysis covered(Flow({Barrier(), both, Barrier()}), {read, wait, wait, refill});
  assert(covered.Compare({0, 0}, {3, 0}) == Order::Excluded);
  const ExecutionAnalysis opposite(Flow({both}), {read, refill});
  assert(opposite.Compare({0, 0}, {1, 0}) == Order::Excluded);

  ExecutionIssue opaque;
  opaque.opaque = true;
  // Losing the facts on one arm does not saturate a two-way join.
  const ExecutionAnalysis one_opaque(bypass, {read, opaque, refill});
  assert(one_opaque.Compare({0, 0}, {2, 0}) == Order::Candidate);
  for (auto& arm : arms) {
    if (arm.kind == Kind::Then) arm.kind = Kind::Opaque;
  }
  const ExecutionAnalysis one_ambiguous(bypass, {read, {}, refill});
  assert(one_ambiguous.Compare({0, 0}, {2, 0}) == Order::Candidate);
  const auto graph = Flow({Barrier(), Barrier(), Barrier(), Barrier()});
  const ExecutionAnalysis gap(graph, {read, opaque, {}, refill});
  assert(gap.Compare({0, 0}, {3, 0}) == Order::Unknown);
  const ExecutionAnalysis finished(graph, {read, opaque, wait, refill});
  assert(finished.Compare({0, 0}, {3, 0}) == Order::Excluded);
  const ExecutionAnalysis unknown_first(graph, {opaque, wait, read, refill});
  assert(unknown_first.Compare({2, 0}, {3, 0}) == Order::Unknown);
  auto fresh = refill;
  fresh.fresh.push_back(b.get());
  const ExecutionAnalysis reset(graph, {opaque, wait, read, fresh});
  assert(reset.Compare({2, 0}, {3, 0}) == Order::Candidate);
}

void CheckJoinSaturation() {
  const auto a = Scalar("a");
  const auto b = Scalar("b");
  const auto c = Scalar("c");
  const auto read = Access(ir::V, a, Direction::Read);
  const auto other = Access(ir::MTE3, a, Direction::Read);
  auto refill = Access(ir::MTE2, b, Direction::Write);
  // Only two states reach the downstream write absent saturation. It
  // must learn about overflow from its predecessor, not its own cap.
  refill.waits = {{ir::MTE3, ir::ALL}};
  const auto later = Access(ir::MTE2, c, Direction::Write);
  for (size_t count : {16, 17}) {
    // Each arm issues one distinct ordinal. Only arm zero issues the
    // queried read. A sibling write on that arm never passes the join.
    adapter::ExecutionControl graph;
    graph.regions.resize(1);
    graph.points.resize(2);
    std::vector<ExecutionIssue> issues;
    const auto issue = [&](const ExecutionIssue& access) {
      graph.points.push_back({0, nullptr, issues.size(), {}});
      issues.push_back(access);
      return graph.points.size() - 1;
    };
    const auto connect = [&](size_t from, size_t to) {
      graph.points[from].successors.push_back({to, Kind::Next, {}});
    };
    for (size_t i = 0; i < count; ++i) connect(0, issue(i == 0 ? read : other));
    const auto join = issue(refill);
    const auto downstream = issue(later);
    const auto sibling = issue(refill);
    for (size_t i = 0; i < count; ++i) connect(2 + i, join);
    connect(2, sibling);
    connect(join, downstream);
    connect(downstream, 1);
    connect(sibling, 1);
    const ExecutionAnalysis reference(graph, issues);
    const auto check = [&]() {
      const ExecutionAnalysis analysis(graph, issues);
      CheckSchedule(reference, analysis, issues);
      const auto expected = count == 16 ? Order::Candidate : Order::Unknown;
      assert(analysis.Complete());
      assert(analysis.Compare({0, 0}, {count, 0}) == expected);
      assert(analysis.Compare({0, 0}, {count + 1, 0}) == expected);
      assert(analysis.Compare({0, 0}, {count + 2, 0}) == Order::Candidate);
    };
    check();
    auto& arms = graph.points[0].successors;
    std::reverse(arms.begin(), arms.end());
    check();
    // Delay the last distinct predecessor until both writes have run.
    // At the limit, replay an existing state instead of adding a new one.
    auto tail = arms.front().target;
    if (count == 17) graph.points[tail].successors.clear();
    for (int i = 0; i < 3; ++i) {
      graph.points.emplace_back();
      connect(tail, graph.points.size() - 1);
      tail = graph.points.size() - 1;
    }
    connect(tail, join);
    check();
  }
}

void CheckVisits() {
  const auto a = Scalar("a");
  const auto b = Scalar("b");
  const auto read = Access(ir::V, a, Direction::Read);
  const auto refill = Access(ir::MTE2, b, Direction::Write);
  auto fresh = refill;
  fresh.fresh.push_back(b.get());
  for (int trips : {0, 1, 2}) {
    const auto loop = std::make_shared<ir::ForStmt>(
        Scalar("i"), Index(2), Index(2 + 3 * trips), Index(3), std::vector<ir::IterArgPtr>{},
        Body({Barrier(), Barrier()}), std::vector<ir::VarPtr>{}, span);
    const auto graph = Flow({loop, Barrier()});
    const ExecutionAnalysis carried(graph, {refill, read, refill});
    // The first entry reaches the write before any old access. A later
    // iteration cannot initialize the carried generation a second time.
    assert(carried.Compare({1, 0}, {0, 0}) == Order::Excluded);
    assert(carried.Compare({1, 0}, {2, 0}) == Order::Excluded);
    const ExecutionAnalysis reset(graph, {fresh, read, fresh});
    assert(reset.Compare({1, 0}, {0, 0}) == (trips == 2 ? Order::Candidate : Order::Excluded));
    assert(reset.Compare({1, 0}, {2, 0}) == (trips > 0 ? Order::Candidate : Order::Excluded));
    if (trips == 2) {
      ExecutionIssue wait;
      wait.waits = {{ir::ALL, ir::ALL}};
      const auto fenced_loop = loop->WithBody(Body({Barrier(), Barrier(), Barrier()}));
      const ExecutionAnalysis fenced(Flow({fenced_loop, Barrier()}), {wait, fresh, read, fresh});
      assert(fenced.Compare({2, 0}, {1, 0}) == Order::Excluded);
      assert(fenced.Compare({2, 0}, {3, 0}) == Order::Candidate);
    }
  }
}

void CheckLoopFixedPoint() {
  const auto a = Scalar("a");
  const auto b = Scalar("b");
  const auto c = Scalar("c");
  const auto read = Access(ir::V, a, Direction::Read);
  auto fresh = Access(ir::MTE2, b, Direction::Write);
  fresh.fresh.push_back(b.get());
  const auto refill = Access(ir::MTE2, c, Direction::Write);
  ExecutionIssue scoped;
  scoped.waits = {{ir::V, ir::MTE2}};
  ExecutionIssue fence;
  fence.waits = {{ir::ALL, ir::ALL}};
  for (const auto& bound : {Index(1000), ir::ExprPtr(Scalar("n"))}) {
    const auto loop =
        std::make_shared<ir::ForStmt>(Scalar("i"), Index(0), bound, Index(1), std::vector<ir::IterArgPtr>{},
                                      Body({Barrier(), Barrier()}), std::vector<ir::VarPtr>{}, span);
    const auto graph = Flow({loop, Barrier(), Barrier()});
    const ExecutionAnalysis masked(graph, {scoped, read, fence, refill});
    assert(masked.Complete() && masked.Compare({1, 0}, {3, 0}) == Order::Excluded);
    const ExecutionAnalysis reissued(graph, {scoped, read, {}, refill});
    assert(reissued.Compare({1, 0}, {3, 0}) == Order::Candidate);
    const ExecutionAnalysis reset(graph, {fresh, read, fence, refill});
    assert(reset.Complete() && reset.Compare({1, 0}, {3, 0}) == Order::Excluded);
    assert(reset.Compare({1, 0}, {0, 0}) == Order::Candidate);
  }
}

void CheckNativeLoopFixedPoint() {
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::None, {},
                          ir::MemoryPlanner::DsaRP, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto& ops = ir::OpRegistry::GetInstance();
  const auto shape = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Index(8), Index(32)}, span);
  const auto origin = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Index(0), Index(0)}, span);
  const auto input = std::make_shared<ir::Var>(
      "input", std::make_shared<ir::TensorType>(shape->elements_, DataType::FP32), span);
  const auto out = std::make_shared<ir::Var>("out", input->GetType(), span);
  const auto n = Scalar("n");
  const auto p = Scalar("p", DataType::BOOL);
  const auto make_tile = [&](const std::string& name) {
    const auto base = std::make_shared<ir::Var>(name, ir::GetPtrType(), span);
    const auto ref = std::make_shared<ir::MemRef>(base, 0, 1024, span);
    const auto type = std::make_shared<ir::TileType>(shape->elements_, DataType::FP32, ref, std::nullopt,
                                                     ir::MemorySpace::Vec);
    return std::make_shared<ir::Var>(name, type, span);
  };
  const auto a = make_tile("a");
  const auto b = make_tile("b");
  const auto a_ref = ir::GetTypeMemRef(a->GetType()).value();
  const auto b_ref = ir::GetTypeMemRef(b->GetType()).value();
  const auto load = std::make_shared<ir::Call>(
      ops.GetOp("tile.load"), std::vector<ir::ExprPtr>{input, origin, shape}, a->GetType(), span);
  const auto fill = std::make_shared<ir::Call>(
      ops.GetOp("tile.full"),
      std::vector<ir::ExprPtr>{shape, std::make_shared<ir::ConstFloat>(1.0, DataType::FP32, span)},
      std::vector<std::pair<std::string, std::any>>{{"dtype", DataType::FP32}}, b->GetType(), span);
  const auto body = Body(
      {std::make_shared<ir::AssignStmt>(a, load, span), std::make_shared<ir::AssignStmt>(b, fill, span)});
  const auto independent = make_tile("independent");
  const auto independent_ref = ir::GetTypeMemRef(independent->GetType()).value();
  const auto analyze =
      [&](const std::vector<ir::StmtPtr>& program, std::optional<size_t> limit = std::nullopt,
          ir::FunctionType type = ir::FunctionType::AIV, std::vector<ExecutionIssue>* layout = nullptr) {
        std::vector<ir::StmtPtr> statements{ir::CreateAllocStatement(a_ref, ir::MemorySpace::Vec),
                                            ir::CreateAllocStatement(b_ref, ir::MemorySpace::Vec)};
        statements.insert(statements.end(), program.begin(), program.end());
        const auto function = std::make_shared<ir::Function>(
            "kernel", std::vector<ir::VarPtr>{input, n, p, out},
            std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In,
                                            ir::ParamDirection::In, ir::ParamDirection::InOut},
            std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(statements, span), span, type);
        adapter::ExecutionControl graph;
        const auto sites = adapter::CollectOperationSites(function, backend, &graph);
        const adapter::FootprintAnalysis footprints(
            backend, function, sites,
            {{a_ref->base_.get(), 1024}, {b_ref->base_.get(), 1024}, {independent_ref->base_.get(), 1024}});
        const ExecutionAnalysis analysis(backend, function, graph, sites, footprints, limit);
        if (!analysis.Complete()) return analysis;
        ReverseSchedule(graph);
        const ExecutionAnalysis reversed(backend, function, graph, sites, footprints);
        const auto issues = adapter::NativeExecution(backend, function, graph, sites, footprints).Layout();
        CheckSchedule(analysis, reversed, issues);
        if (layout) *layout = issues;
        return analysis;
      };
  const auto work = [&](const ir::ExprPtr& stop) {
    const auto loop =
        std::make_shared<ir::ForStmt>(Scalar("i"), Index(0), stop, Index(1), std::vector<ir::IterArgPtr>{},
                                      body, std::vector<ir::VarPtr>{}, span);
    const auto analysis = analyze({loop});
    const auto endpoints = analysis.Endpoints();
    assert(endpoints.size() == 2);
    const auto dma = endpoints[0].id;
    const auto vector = endpoints[1].id;
    // Both native writes must issue. The reverse order needs a backedge.
    assert(analysis.Compare(dma, vector) == Order::Exposed);
    assert(analysis.Compare(vector, dma) == Order::Exposed);
    return analysis.Work();
  };
  const auto baseline = work(Index(64));
  assert(baseline > 0 && work(Index(1000000)) == baseline && work(Index(1000000000)) == baseline);
  const auto runtime = work(n);
  assert(runtime > 0 && runtime <= 2 * baseline);

  // The nonlinear test disables acceleration. A delayed preheader must
  // still reach the suffix after the other arm saturates the loop.
  const auto iv = Scalar("i");
  const auto nonlinear = ir::MakeEq(ir::MakeMul(iv, iv), Index(484));
  const auto long_loop =
      std::make_shared<ir::ForStmt>(iv, Index(0), Index(1000000), Index(1), std::vector<ir::IterArgPtr>{},
                                    Body({Branch(nonlinear, Barrier())}), std::vector<ir::VarPtr>{}, span);
  const auto suffix = std::make_shared<ir::IfStmt>(p, body, Body(), std::vector<ir::VarPtr>{}, span);
  const auto early = analyze({long_loop, suffix});
  std::vector<ir::StmtPtr> delay;
  for (size_t i = 0; i < 160; ++i) delay.push_back(Barrier());
  const auto late =
      analyze({std::make_shared<ir::IfStmt>(p, Body(delay), Body(), std::vector<ir::VarPtr>{}, span),
               long_loop, suffix});
  for (const auto* analysis : {&early, &late}) {
    const auto endpoints = analysis->Endpoints();
    assert(endpoints.size() == 2);
    assert(analysis->Compare(endpoints[0].id, endpoints[1].id) == Order::Exposed);
    // Recovery forgets pending accesses. The structural proof knows
    // that the vector issue never precedes the DMA, even on a late arm.
    const auto proof = Proof::Decide(*analysis, endpoints[1].id, endpoints[0].id);
    assert(proof.correlated == Order::Unknown && proof.summary == Proof::Status::Finite && proof.absent);
    assert(analysis->Compare(endpoints[1].id, endpoints[0].id) == Order::Excluded);
  }

  const auto dma = std::make_shared<ir::AssignStmt>(a, load, span);
  const auto vector = std::make_shared<ir::AssignStmt>(b, fill, span);
  // Observe the actual loop results through a conditional wait. Both
  // outcomes matter: forgetting a carry must not pass as a valid bypass.
  const auto check_result = [&](const ir::StmtPtr& loop, const ir::ExprPtr& matches) {
    for (const bool expected : {true, false}) {
      const auto guard = expected ? matches : ir::MakeNot(matches);
      const auto analysis = analyze({vector, loop, Branch(guard, Barrier()), dma});
      const auto endpoints = analysis.Endpoints();
      assert(endpoints.size() == 2);
      assert(analysis.Compare(endpoints[0].id, endpoints[1].id) ==
             (expected ? Order::Excluded : Order::Exposed));
    }
  };
  // Yield reads both old carries and the old index. Continue skips the
  // yield at i=3 but still advances to i=1.
  for (auto [stop_value, x, y] : {std::tuple{5, 1, 2}, std::tuple{2, 2, 6}, std::tuple{0, 6, 3}}) {
    const auto left = std::make_shared<ir::IterArg>("left", iv->GetType(), Index(1), span);
    const auto right = std::make_shared<ir::IterArg>("right", iv->GetType(), Index(2), span);
    const auto first = Scalar("first");
    const auto second = Scalar("second");
    const auto skip = Branch(ir::MakeEq(iv, Index(3)), std::make_shared<ir::ContinueStmt>(span));
    const auto loop = std::make_shared<ir::ForStmt>(
        iv, Index(5), Index(stop_value), Index(-2), std::vector<ir::IterArgPtr>{left, right},
        Body({skip}, {right, ir::MakeAdd(left, iv)}), std::vector<ir::VarPtr>{first, second}, span);
    check_result(loop, ir::MakeAnd(ir::MakeEq(first, Index(x)), ir::MakeEq(second, Index(y))));
  }
  {
    // The first inner loop is empty. On the second visit it continues
    // then breaks. Both jumps must return control to the inner loop.
    const auto count = std::make_shared<ir::IterArg>("count", iv->GetType(), Index(0), span);
    const auto result = Scalar("result");
    const auto skip = Branch(ir::MakeEq(iv, Index(0)), std::make_shared<ir::ContinueStmt>(span));
    const auto stop = Branch(ir::MakeEq(iv, Index(1)), std::make_shared<ir::BreakStmt>(span));
    const auto nested_loop = [&](const std::vector<ir::StmtPtr>& body) {
      const auto nested = std::make_shared<ir::ForStmt>(
          iv, Index(0), ir::MakeMul(count, Index(3)), Index(1), std::vector<ir::IterArgPtr>{}, Body(body),
          std::vector<ir::VarPtr>{}, span);
      return std::make_shared<ir::WhileStmt>(
          ir::MakeLt(count, Index(2)), std::vector<ir::IterArgPtr>{count},
          Body({nested}, {ir::MakeAdd(count, Index(1))}), std::vector<ir::VarPtr>{result}, span);
    };
    check_result(nested_loop({skip, stop, Barrier()}), ir::MakeEq(result, Index(2)));

    // Observe both inner entries independently of the final outer carry.
    // No instruction may execute at count=0. At count=1 we must reach i=1.
    for (bool first_visit : {true, false}) {
      const auto guard = first_visit ? ir::MakeEq(count, Index(0)) : ir::MakeEq(iv, Index(1));
      const auto analysis = analyze({vector, nested_loop({Branch(guard, Barrier()), skip, stop}), dma});
      const auto endpoints = analysis.Endpoints();
      assert(endpoints.size() == 2);
      assert(analysis.Compare(endpoints[0].id, endpoints[1].id) ==
             (first_visit ? Order::Exposed : Order::Excluded));
    }
  }

  const auto check_wait = [&](const ir::StmtPtr& loop, const ir::StmtPtr& wait, Order expected) {
    const auto analysis = analyze({vector, loop, wait, dma});
    assert(analysis.Complete());
    const auto old = analysis.AccessFor(2, 0, Direction::Write);
    const auto incoming = analysis.AccessFor(5, 1, Direction::Write);
    const auto proof = Proof::Decide(analysis, old, incoming);
    assert(proof.correlated == Order::Unknown && proof.absent == (expected == Order::Excluded));
    assert(analysis.Compare(old, incoming) == expected);
  };
  // Widened paths skip native transfer. Only a supported ALL wait can
  // discharge them, and a nonserial schedule lacks a same-worker backedge.
  check_wait(long_loop, Barrier("system.bar_all", "aic"), Order::Unknown);
  check_wait(long_loop, Barrier("system.bar_v"), Order::Unknown);
  check_wait(long_loop, Barrier(), Order::Excluded);
  check_wait(long_loop, Branch(p, Barrier()), Order::Unknown);
  const auto optional_loop =
      std::make_shared<ir::ForStmt>(Scalar("j"), Index(0), n, Index(1), std::vector<ir::IterArgPtr>{},
                                    Body({Barrier()}), std::vector<ir::VarPtr>{}, span);
  // The zero-trip path skips the only wait in this loop.
  check_wait(long_loop, optional_loop, Order::Unknown);
  const auto parallel = std::make_shared<ir::ForStmt>(iv, Index(0), Index(4), Index(1),
                                                      std::vector<ir::IterArgPtr>{}, Body({Barrier()}),
                                                      std::vector<ir::VarPtr>{}, span, ir::ForKind::Parallel);
  check_wait(parallel, Barrier(), Order::Unknown);

  // Even an exclusion based purely on lexical absence needs a supported
  // worker. The two static layout IDs exist in the unsupported function.
  const auto unsupported = analyze({dma, vector}, std::nullopt, ir::FunctionType::SIMT);
  assert(unsupported.Complete());
  const auto old = unsupported.AccessFor(3, 0, Direction::Write);
  const auto incoming = unsupported.AccessFor(2, 1, Direction::Write);
  assert(Proof::Decide(unsupported, old, incoming).summary == Proof::Status::Disabled);
  assert(unsupported.Compare(old, incoming) == Order::Unknown);

  const auto stop = Branch(ir::MakeEq(iv, Index(4)), std::make_shared<ir::BreakStmt>(span));
  const auto inner =
      std::make_shared<ir::ForStmt>(iv, Index(0), Index(20), Index(2), std::vector<ir::IterArgPtr>{},
                                    Body({stop, Barrier()}), std::vector<ir::VarPtr>{}, span);
  const auto outer =
      std::make_shared<ir::ForStmt>(Scalar("j"), Index(0), n, Index(1), std::vector<ir::IterArgPtr>{},
                                    Body({inner}), std::vector<ir::VarPtr>{}, span);
  const auto nested = analyze({outer, suffix});
  assert(nested.Endpoints().size() == 2);

  // The store reads only the third row of a. A reversed schedule must
  // preserve the exact byte pair even when the arm is delayed.
  const auto row = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Index(1), Index(32)}, span);
  const auto offset = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Index(2), Index(0)}, span);
  const auto ref = std::make_shared<ir::MemRef>(a_ref->base_, 256, 128, span);
  const auto type =
      std::make_shared<ir::TileType>(row->elements_, DataType::FP32, ref, std::nullopt, ir::MemorySpace::Vec);
  const auto view = std::make_shared<ir::Var>("view", type, span);
  const auto slice = std::make_shared<ir::Call>(ops.GetOp("tile.slice"),
                                                std::vector<ir::ExprPtr>{a, row, offset}, type, span);
  const auto store = std::make_shared<ir::Call>(
      ops.GetOp("tile.store"), std::vector<ir::ExprPtr>{view, origin, out}, out->GetType(), span);
  const auto stored = std::make_shared<ir::Var>("stored", out->GetType(), span);
  // Static coverage must include operations absent from the endpoint
  // layout. A read of the view consumes a's base even with unknown bytes.
  const auto result_type = std::make_shared<ir::TileType>(row->elements_, DataType::FP32, b_ref, std::nullopt,
                                                          ir::MemorySpace::Vec);
  const auto result = std::make_shared<ir::Var>("result", result_type, span);
  const auto neg =
      std::make_shared<ir::Call>(ops.GetOp("tile.neg"), std::vector<ir::ExprPtr>{view}, result_type, span);
  const auto omitted = std::make_shared<ir::AssignStmt>(result, neg, span);
  const auto loop = [&](const ir::VarPtr& index, std::vector<ir::StmtPtr> statements) {
    return std::make_shared<ir::ForStmt>(index, Index(0), Index(2), Index(1), std::vector<ir::IterArgPtr>{},
                                         Body(statements), std::vector<ir::VarPtr>{}, span);
  };
  const auto inspect = [&](std::vector<ir::StmtPtr> statements, auto check) {
    statements.insert(statements.begin(), {ir::CreateAllocStatement(a_ref, ir::MemorySpace::Vec),
                                           ir::CreateAllocStatement(b_ref, ir::MemorySpace::Vec)});
    const auto function = Kernel(statements);
    adapter::ExecutionControl graph;
    const auto sites = adapter::CollectOperationSites(function, backend, &graph);
    const adapter::FootprintAnalysis footprints(
        backend, function, sites,
        {{a_ref->base_.get(), 1024}, {b_ref->base_.get(), 1024}, {independent_ref->base_.get(), 1024}});
    const adapter::NativeExecution native(backend, function, graph, sites, footprints);
    const adapter::LoopPartitions partitions(graph, native);
    check(native, partitions);
  };
  const auto j = Scalar("j");
  const auto k = Scalar("k");
  const auto slice_stmt = std::make_shared<ir::AssignStmt>(view, slice, span);
  const auto wait = std::make_shared<ir::Call>(
      ops.GetOp("system.wait_flag"), std::vector<ir::ExprPtr>{},
      std::vector<std::pair<std::string, std::any>>{
          {"src_pipe", static_cast<int>(ir::V)}, {"dst_pipe", static_cast<int>(ir::MTE2)}, {"event_id", 0}},
      ir::GetVoidType(), span);
  inspect(
      {dma, slice_stmt, loop(j, {loop(iv, {omitted})}), loop(k, {}), Barrier("system.syncall"),
       std::make_shared<ir::EvalStmt>(wait, span)},
      [&](const auto& native, const auto& partitions) {
        const auto& coverage = native.coverage[4];
        assert(native.Layout()[4].accesses.empty());
        assert(coverage.failure == adapter::IssueFailure::OmittedLocalData);
        assert(coverage.touches.size() == 2);
        assert(coverage.touches[0].first == a_ref->base_.get() &&
               coverage.touches[0].second == Direction::Read);
        assert(coverage.touches[1].first == b_ref->base_.get() &&
               coverage.touches[1].second == Direction::Write);
        const auto data = partitions.Effects(j.get());
        assert(data.local && !data.unsupported && !data.unbounded_local && !data.gm && !data.ordering);
        const auto empty = partitions.Effects(k.get());
        assert(!empty.local && !empty.unsupported && !empty.unbounded_local && !empty.gm && !empty.ordering);
        const auto& sync = native.coverage[5].flags;
        assert(sync.ordering && !sync.local && !sync.unbounded_local && !sync.gm);
        std::shared_ptr<const adapter::NativeHistory> history;
        const auto gap = native.Visit(4, {}, history);
        assert(gap.opaque && gap.failure == adapter::IssueFailure::OmittedLocalData);
        const auto ordering = native.Visit(5, {}, history);
        assert(ordering.opaque && ordering.failure == adapter::IssueFailure::OmittedOrdering);
        const auto unmatched = native.Visit(6, {}, history);
        assert(unmatched.opaque && unmatched.failure == adapter::IssueFailure::Event);
      });
  // An inconsistent tied result must invalidate even an otherwise
  // bounded consumer. GM effects propagate independently of the tie.
  const auto conflict = std::make_shared<ir::AssignStmt>(result, slice, span);
  const auto write_store = std::make_shared<ir::AssignStmt>(stored, store, span);
  inspect({dma, loop(j, {loop(iv, {conflict})}), loop(k, {loop(Scalar("l"), {write_store})})},
          [&](const auto& native, const auto& partitions) {
            assert(native.sites[3].effects.slots.back().aliased_argument == 0);
            const auto tied = partitions.Effects(j.get());
            assert(tied.unbounded_local && tied.unsupported);
            assert(partitions.Effects(k.get()).gm);
          });
  // The wide reduction's scratch direction needs live validity. Its
  // known root is a possible touch even though the issue is modeled.
  const auto wide = [&](const std::string& name, const ir::MemRefPtr& mem) {
    const auto wide_type =
        std::make_shared<ir::TileType>(std::vector<ir::ExprPtr>{Index(2), Index(80)}, DataType::FP32, mem,
                                       std::nullopt, ir::MemorySpace::Vec);
    return std::make_shared<ir::Var>(name, wide_type, span);
  };
  const auto source = wide("source", a_ref);
  const auto scratch = wide("scratch", b_ref);
  const auto sum_type =
      std::make_shared<ir::TileType>(std::vector<ir::ExprPtr>{Index(2), Index(1)}, DataType::FP32,
                                     independent_ref, std::nullopt, ir::MemorySpace::Vec);
  const auto reduced = std::make_shared<ir::Var>("reduced", sum_type, span);
  const auto sum = std::make_shared<ir::Call>(ops.GetOp("tile.row_sum"),
                                              std::vector<ir::ExprPtr>{source, scratch}, sum_type, span);
  inspect({loop(j, {loop(iv, {std::make_shared<ir::AssignStmt>(reduced, sum, span)})}),
           ir::CreateAllocStatement(independent_ref, ir::MemorySpace::Vec)},
          [&](const auto& native, const auto& partitions) {
            const auto& coverage = native.coverage[2];
            assert(native.sites[2].effects.slots[1].role == adapter::Role::Workspace);
            assert(native.sites[2].effects.slots[1].write.kind == adapter::Effect::Unknown);
            assert(coverage.failure == adapter::IssueFailure::None);
            assert(partitions.Effects(j.get()).unsupported);
            assert(partitions.Effects(j.get()).local && !partitions.Effects(j.get()).unbounded_local);
            std::shared_ptr<const adapter::NativeHistory> history;
            const auto failed = native.Visit(2, {}, history);
            assert(failed.opaque && failed.failure == adapter::IssueFailure::Footprint);
          });

  // Recovery can lose the dynamic touch history. A later write to
  // a's base must still see the omitted read, while an independent
  // allocation remains eligible for the existing lexical proof.
  const auto create =
      std::make_shared<ir::Call>(ops.GetOp("tile.create"), std::vector<ir::ExprPtr>{shape},
                                 std::vector<std::pair<std::string, std::any>>{
                                     {"dtype", DataType::FP32}, {"target_memory", ir::MemorySpace::Vec}},
                                 a->GetType(), span);
  const auto hidden = std::make_shared<ir::ForStmt>(
      iv, Index(0), Index(1000000), Index(1), std::vector<ir::IterArgPtr>{},
      Body({omitted, Branch(nonlinear, Barrier())}), std::vector<ir::VarPtr>{}, span);
  const auto refill = std::make_shared<ir::Var>("refill", a->GetType(), span);
  const auto write = [&](const ir::VarPtr& dest) {
    const auto value =
        std::make_shared<ir::Call>(fill->op_, fill->args_, fill->kwargs_, dest->GetType(), span);
    return std::make_shared<ir::AssignStmt>(dest, value, span);
  };
  const auto lexical = analyze({ir::CreateAllocStatement(independent_ref, ir::MemorySpace::Vec),
                                std::make_shared<ir::AssignStmt>(a, create, span), slice_stmt, hidden,
                                Barrier(), write(refill), write(independent)});
  const auto writes = lexical.Endpoints();
  assert(writes.size() == 2 && writes[0].root == a_ref->base_.get() &&
         writes[1].root == independent_ref->base_.get());
  assert(!writes[0].incoming && writes[1].incoming);

  const std::vector<ir::StmtPtr> partial_program{dma, slice_stmt, Branch(p, write_store), vector};
  const auto partial = analyze(partial_program);
  const auto endpoints = partial.Endpoints();
  assert(endpoints.size() == 3);
  assert(!endpoints[1].incoming && endpoints[2].incoming);
  assert(endpoints[1].root == a_ref->base_.get() && endpoints[2].root == b_ref->base_.get());
  const auto proof = Proof::Decide(partial, endpoints[1].id, endpoints[2].id);
  assert(proof.correlated == Order::Exposed && proof.summary == Proof::Status::Finite && !proof.absent);
  std::vector<ir::dsa::PairedReuseWindow> windows;
  assert(partial.Compare(endpoints[1].id, endpoints[2].id, &windows) == Order::Exposed);
  assert(windows.size() == 1 && windows[0].first.begin == 256 && windows[0].first.end == 384 &&
         windows[0].second.begin == 0 && windows[0].second.end == 1024);
  const auto exact = analyze(partial_program, partial.Work());
  assert(exact.Complete() && exact.Work() == partial.Work());
  const auto exact_endpoints = exact.Endpoints();
  assert(exact_endpoints.size() == endpoints.size());
  for (size_t i = 0; i < endpoints.size(); ++i) {
    const auto& x = endpoints[i];
    const auto& y = exact_endpoints[i];
    assert(x.id.site == y.id.site && x.id.access == y.id.access && x.root == y.root && x.pipe == y.pipe &&
           x.space == y.space && x.incoming == y.incoming);
  }
  assert(exact.Compare(endpoints[1].id, endpoints[2].id, &windows) == Order::Exposed);
  assert(windows.size() == 1 && windows[0].first.begin == 256 && windows[0].first.end == 384 &&
         windows[0].second.begin == 0 && windows[0].second.end == 1024);
  const auto exhausted = analyze(partial_program, partial.Work() - 1);
  assert(!exhausted.Complete() && exhausted.Endpoints().empty());
  assert(exhausted.Compare(endpoints[1].id, endpoints[2].id, &windows) == Order::Unknown);
  assert(windows.empty());

  // Both p bindings reach the same unresolved diamond with no pending
  // work. Swapping the delay moves each joined guard between replay and
  // late arrival while preserving the static IDs of the partial suffix.
  const auto diamond = Branch(ir::MakeEq(ir::MakeFloorMod(n, Index(2)), Index(0)), Barrier());
  const auto delayed = Body(delay);
  const auto bypass = Body();
  for (const auto trips : {18, 19, 1000000}) {
    for (const bool early_exit : {false, true}) {
      std::vector<ir::StmtPtr> loop_body{Branch(nonlinear, Barrier())};
      if (early_exit) {
        loop_body.push_back(Branch(ir::MakeEq(iv, Index(18)), std::make_shared<ir::BreakStmt>(span)));
      }
      const auto loop =
          std::make_shared<ir::ForStmt>(iv, Index(0), Index(trips), Index(1), std::vector<ir::IterArgPtr>{},
                                        Body(loop_body), std::vector<ir::VarPtr>{}, span);
      std::vector<ExecutionIssue> layout;
      const auto run = [&](bool delay_true) {
        std::vector<ir::StmtPtr> program{
            std::make_shared<ir::IfStmt>(p, delay_true ? delayed : bypass, delay_true ? bypass : delayed,
                                         std::vector<ir::VarPtr>{}, span),
            diamond, loop};
        program.insert(program.end(), partial_program.begin(), partial_program.end());
        return analyze(program, std::nullopt, ir::FunctionType::AIV, &layout);
      };
      const auto first = run(true);
      const auto second = run(false);
      CheckSchedule(first, second, layout);
      const auto access = first.Endpoints();
      assert(access.size() == 3);
      assert(first.Compare(access[1].id, access[2].id, &windows) == Order::Exposed);
      assert(windows.size() == 1 && windows[0].first.begin == 256 && windows[0].first.end == 384 &&
             windows[0].second.begin == 0 && windows[0].second.end == 1024);
    }
  }

  // Repeated projection on the straight-line suffix must preserve the
  // same witness. The reversed schedule inside analyze checks both arms.
  const auto choices = analyze({Branch(p, Barrier()), Barrier(), Barrier(), vector, dma});
  const auto access = choices.Endpoints();
  assert(access.size() == 2);
  assert(choices.Compare(access[0].id, access[1].id) == Order::Exposed);

  // The initializer reads p on the Enter edge. Even after the loop
  // copies its carry to the result, the two guards must remain opposite.
  const auto carry = std::make_shared<ir::IterArg>("carry", p->GetType(), p, span);
  const auto carried = Scalar("carried", DataType::BOOL);
  const auto copy =
      std::make_shared<ir::ForStmt>(iv, Index(0), Index(2), Index(1), std::vector<ir::IterArgPtr>{carry},
                                    Body({}, {carry}), std::vector<ir::VarPtr>{carried}, span);
  const auto opposite = analyze({Branch(p, vector), copy, Branch(ir::MakeNot(carried), dma)});
  const auto opposite_access = opposite.Endpoints();
  assert(opposite_access.size() == 2);
  assert(opposite.Compare(opposite_access[0].id, opposite_access[1].id) == Order::Excluded);

  // A shared return statement has one control point per call. Index its
  // operands once, even when they share a deep expression dependency.
  const auto wide_return = [&](size_t count) {
    ir::ExprPtr expr = p;
    for (size_t i = 0; i < count; ++i) expr = ir::MakeAnd(expr, p);
    std::vector<ir::ExprPtr> values;
    for (size_t i = 0; i < count; ++i) {
      values.push_back(fill);
      values.push_back(expr);
    }
    const auto ret = std::make_shared<ir::ReturnStmt>(values, span);
    const auto analysis = analyze({Branch(p, Barrier()), ret});
    assert(analysis.Complete());
    return analysis.Work();
  };
  const auto small = wide_return(64);
  assert(wide_return(128) <= 2 * small);

  // Every root is independent and each write is fenced. Count the
  // cross-pipe queries separately from the work charged by the index.
  for (size_t pairs : {8, 16, 32}) {
    std::vector<ir::StmtPtr> statements;
    adapter::AllocationExtents extents;
    for (size_t i = 0; i < pairs; ++i) {
      for (const auto& source : {load, fill}) {
        const auto tile = make_tile("tile_" + std::to_string(extents.size()));
        const auto mem = ir::GetTypeMemRef(tile->GetType()).value();
        extents.emplace(mem->base_.get(), mem->size_);
        statements.push_back(ir::CreateAllocStatement(mem, ir::MemorySpace::Vec));
        const auto call =
            std::make_shared<ir::Call>(source->op_, source->args_, source->kwargs_, tile->GetType(), span);
        statements.push_back(std::make_shared<ir::AssignStmt>(tile, call, span));
        statements.push_back(Barrier());
      }
    }
    const auto function = std::make_shared<ir::Function>(
        "kernel", std::vector<ir::VarPtr>{input}, std::vector<ir::ParamDirection>{ir::ParamDirection::In},
        std::vector<ir::TypePtr>{}, std::make_shared<ir::SeqStmts>(statements, span), span,
        ir::FunctionType::AIV);
    adapter::ExecutionControl graph;
    const auto sites = adapter::CollectOperationSites(function, backend, &graph);
    const adapter::FootprintAnalysis footprints(backend, function, sites, extents);
    const ExecutionAnalysis analysis(backend, function, graph, sites, footprints);
    assert(analysis.Complete() && analysis.Work() > 0);
    const auto writes = analysis.Endpoints();
    assert(writes.size() == 2 * pairs);
    size_t rejected = 0;
    for (const auto& old : writes) {
      for (const auto& incoming : writes) {
        if (old.pipe == incoming.pipe) continue;
        assert(old.root != incoming.root && incoming.incoming);
        assert(analysis.Compare(old.id, incoming.id) == Order::Excluded);
        ++rejected;
      }
    }
    assert(rejected == 2 * pairs * pairs);
    if (std::getenv("PYPTO_DSA_WORK_REPORT")) {
      std::fprintf(stderr, "pairs=%zu work=%zu rejected=%zu\n", pairs, analysis.Work(), rejected);
    }
  }
  context.ExitContext();
}

void CheckPendingSites() {
  const auto a = Scalar("a");
  const auto b = Scalar("b");
  const auto read = Access(ir::V, a, Direction::Read);
  const auto refill = Access(ir::MTE2, b, Direction::Write);
  ExecutionIssue fence;
  fence.waits = {{ir::ALL, ir::ALL}};
  for (size_t count : {32, 33}) {
    // Distinct producers saturate the correlated join at 17. Site zero
    // starts on a disjoint path, so its absence remains provable up to 32.
    adapter::ExecutionControl graph;
    graph.regions.resize(1);
    graph.points.resize(2);
    std::vector<ExecutionIssue> issues{read};
    const auto point = [&](std::optional<size_t> site = std::nullopt) {
      graph.points.push_back({0, nullptr, site, {}});
      return graph.points.size() - 1;
    };
    const auto connect = [&](size_t from, size_t to) {
      graph.points[from].successors.push_back({to, Kind::Next, {}});
    };
    const auto join = point();
    const auto isolated = point(0);
    connect(0, isolated);
    connect(isolated, 1);
    for (size_t i = 1; i <= count; ++i) {
      issues.push_back(read);
      const auto arm = point(i);
      connect(0, arm);
      connect(arm, join);
      connect(arm, join);
    }
    connect(join, join);
    const auto wait = point(issues.size());
    issues.emplace_back();
    const auto write = point(issues.size());
    issues.push_back(refill);
    connect(join, wait);
    connect(wait, write);
    connect(write, 1);
    const adapter::AccessId incoming{issues.size() - 1, 0};
    const auto check = [&](Proof::Status status, Order expected) {
      const ExecutionAnalysis analysis(graph, issues);
      assert(analysis.Complete());
      const auto proof = Proof::Decide(analysis, {0, 0}, incoming);
      assert(proof.correlated == Order::Unknown && proof.summary == status);
      assert(proof.absent == (expected == Order::Excluded));
      assert(analysis.Compare({0, 0}, incoming) == expected);
      auto reversed = graph;
      ReverseSchedule(reversed);
      CheckSchedule(analysis, ExecutionAnalysis(reversed, issues), issues);
    };
    check(count == 32 ? Proof::Status::Finite : Proof::Status::Overflow,
          count == 32 ? Order::Excluded : Order::Unknown);
    issues[count + 1] = fence;
    check(Proof::Status::Finite, Order::Excluded);
    // Another occurrence of the same static site arrives after the
    // saturated correlated input has already propagated. A summary-only
    // update must reach the write even though the correlated join rejects it.
    auto delay = isolated;
    for (int i = 0; i < 6; ++i) {
      const auto next = point();
      connect(delay, next);
      delay = next;
    }
    connect(delay, join);
    check(Proof::Status::Finite, Order::Excluded);
    issues[count + 1] = {};
    check(Proof::Status::Overflow, Order::Unknown);
    issues[count + 1] = fence;
    const auto reissued = point(0);
    graph.points[wait].successors.clear();
    connect(wait, reissued);
    connect(reissued, write);
    check(Proof::Status::Finite, Order::Unknown);
  }
}

void CheckWindowOrder(bool reverse, bool covering_first, bool covering) {
  adapter::PartialWindows partial;
  const auto add = [&](uint64_t begin, uint64_t end) {
    const adapter::ByteRanges rows{{begin, end}};
    const adapter::ByteRanges single{{0, 1}};
    partial.Add(reverse ? single : rows, reverse ? rows : single);
  };
  // The final covering pair absorbs the first two witnesses, leaving
  // sixteen maxima even though the prefix alone would overflow.
  if (covering && covering_first) add(0, 3);
  for (uint64_t i = 0; i < 17; ++i) add(2 * i, 2 * i + 1);
  if (covering && !covering_first) add(0, 3);
  std::vector<ir::dsa::PairedReuseWindow> windows{{{0, 1}, {0, 1}}};
  const auto result = partial.Finish(Order::Excluded, &windows);
  if (!covering) {
    assert(result == Order::Unknown && windows.empty());
    partial.CoverWhole();
    assert(partial.Finish(Order::Excluded, &windows) == Order::Exposed && windows.empty());
    return;
  }
  assert(result == Order::Exposed && windows.size() == 16);
  for (size_t i = 0; i < windows.size(); ++i) {
    const auto& pair = windows[i];
    const auto& rows = reverse ? pair.second : pair.first;
    const auto& single = reverse ? pair.first : pair.second;
    assert(rows.begin == (i == 0 ? 0 : 2 * i + 2) && rows.end == 2 * i + 3);
    assert(single.begin == 0 && single.end == 1);
  }
}

void CheckPairedVisits() {
  // Each visit covers a different side. Combining their projections
  // would invent a whole pair and incorrectly hide the overflow.
  adapter::PartialWindows partial;
  for (uint64_t i = 0; i < 17; ++i) partial.Add({{i, i + 1}}, {{i, i + 1}});
  partial.Add({{0, 17}}, {{0, 1}});
  partial.Add({{0, 1}}, {{0, 17}});
  std::vector<ir::dsa::PairedReuseWindow> windows;
  assert(partial.Finish(Order::Excluded, &windows) == Order::Unknown && windows.empty());
}

void CheckBoundedWork() {
  CheckPendingSites();
  const auto b = Scalar("b");
  std::vector<ir::VarPtr> roots;
  std::vector<ir::StmtPtr> stmts;
  std::vector<ExecutionIssue> issues;
  for (size_t i = 0; i < 128; ++i) {
    roots.push_back(Scalar("a"));
    stmts.push_back(Barrier());
    issues.push_back(Access(i % 2 ? ir::MTE3 : ir::V, roots.back(), Direction::Read));
  }
  stmts.push_back(Barrier());
  issues.push_back(Access(ir::MTE2, b, Direction::Write));
  const auto graph = Flow(stmts);
  const ExecutionAnalysis full(graph, issues);
  assert(full.Complete());
  for (size_t i = 0; i < 128; ++i) assert(full.Compare({i, 0}, {128, 0}) == Order::Candidate);
  const ExecutionAnalysis exhausted(graph, issues, full.Work() - 1);
  assert(!exhausted.Complete() && exhausted.Work() < full.Work());
  std::vector<ir::dsa::PairedReuseWindow> windows{{{0, 32}, {0, 32}}};
  const auto proof = Proof::Decide(exhausted, {0, 0}, {128, 0}, &windows);
  assert(proof.summary == Proof::Status::Incomplete && proof.result == Order::Unknown);
  assert(windows.empty());
  windows.push_back({{0, 32}, {0, 32}});
  assert(exhausted.Compare({0, 0}, {128, 0}, &windows) == Order::Unknown);
  assert(windows.empty() && exhausted.Endpoints().empty());
  const ExecutionAnalysis exact(graph, issues, full.Work());
  assert(exact.Complete() && exact.Work() == full.Work());
  windows.push_back({{0, 32}, {0, 32}});
  const auto missing = Proof::Decide(exact, {0, 1}, {128, 0}, &windows);
  assert(missing.summary == Proof::Status::Unmapped && missing.result == Order::Unknown && windows.empty());
  auto disconnected = graph;
  disconnected.points[0].successors.clear();
  const ExecutionAnalysis disabled(disconnected, issues);
  assert(Proof::Decide(disabled, {0, 0}, {128, 0}).summary == Proof::Status::Disabled);
  disconnected.points[0].successors.push_back({1, Kind::Next, {}});
  const ExecutionAnalysis unreachable(disconnected, issues);
  assert(unreachable.Complete());
  assert(Proof::Decide(unreachable, {0, 0}, {128, 0}).summary == Proof::Status::Unreachable);
  issues.back().accesses.front().root = nullptr;
  assert(!ExecutionAnalysis(graph, issues).Complete());
}

void CheckRepeatedJoins() {
  const auto a = Scalar("a");
  const auto b = Scalar("b");
  const auto p = Scalar("p", DataType::BOOL);
  std::vector<ir::StmtPtr> stmts{Barrier()};
  std::vector<ExecutionIssue> issues{Access(ir::V, a, Direction::Read)};
  std::vector<ir::VarPtr> roots;
  // Both arms publish the same root change. A receiver-wide wait retires
  // their producer before the next join, leaving the V reader outstanding.
  for (size_t i = 0; i < 12; ++i) {
    roots.push_back(Scalar("tmp"));
    stmts.push_back(std::make_shared<ir::IfStmt>(p, Body({Barrier()}), Body({Barrier()}),
                                                 std::vector<ir::VarPtr>{}, span));
    auto write = Access(ir::MTE3, roots.back(), Direction::Write);
    issues.push_back(write);
    issues.push_back(write);
    stmts.push_back(Barrier());
    ExecutionIssue wait;
    wait.waits = {{ir::MTE3, ir::ALL}};
    issues.push_back(wait);
  }
  stmts.push_back(Barrier());
  issues.push_back(Access(ir::MTE2, b, Direction::Write));
  const auto graph = Flow(stmts);
  const ExecutionAnalysis analysis(graph, issues);
  assert(analysis.Complete());
  assert(analysis.Compare({0, 0}, {issues.size() - 1, 0}) == Order::Candidate);
  assert(analysis.Compare({1, 0}, {issues.size() - 1, 0}) == Order::Excluded);
  issues[3].waits.front().receiver = static_cast<ir::PipeType>(-1);
  assert(!ExecutionAnalysis(graph, issues).Complete());
}

}  // namespace

int main() {
  for (bool reverse : {false, true}) {
    CheckWindowOrder(reverse, false, false);
    CheckWindowOrder(reverse, true, true);
    CheckWindowOrder(reverse, false, true);
  }
  CheckPairedVisits();
  CheckScalarBounds();
  CheckControl();
  CheckSitesAndScheduling();
  CheckDeepNesting();
  CheckWaitsAndFirstUse();
  CheckPartialFirstUse();
  CheckJoinsAndOpacity();
  CheckJoinSaturation();
  CheckVisits();
  CheckLoopFixedPoint();
  CheckNativeLoopFixedPoint();
  CheckBoundedWork();
  CheckRepeatedJoins();
}
