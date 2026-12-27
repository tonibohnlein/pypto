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
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/comm.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/ir/transforms/utils/layout/analysis.h"
#include "src/ir/transforms/utils/layout/operation_evidence.h"

namespace {

namespace ir = pypto::ir;
namespace la = ir::layout_analysis;
using pypto::DataType;

const ir::Span kSpan = ir::Span::unknown();

ir::TileTypePtr Tile(ir::MemorySpace memory = ir::MemorySpace::Vec) {
  return std::make_shared<ir::TileType>(std::vector<int64_t>{4, 8}, DataType::FP16, std::nullopt,
                                        ir::TileView{}, memory);
}

ir::VarPtr Variable(const std::string& name, const ir::TypePtr& type) {
  return std::make_shared<ir::Var>(name, type, kSpan);
}

ir::CallPtr Builtin(const std::string& name, const ir::TypePtr& type, std::vector<ir::ExprPtr> args) {
  return std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(name), std::move(args), type, kSpan);
}

ir::StmtPtr Assign(const ir::VarPtr& result, const ir::ExprPtr& value) {
  return std::make_shared<ir::AssignStmt>(result, value, kSpan);
}

ir::SeqStmtsPtr Seq(std::vector<ir::StmtPtr> statements) {
  return std::make_shared<ir::SeqStmts>(std::move(statements), kSpan);
}

ir::StmtPtr Return(std::vector<ir::ExprPtr> values) {
  return std::make_shared<ir::ReturnStmt>(std::move(values), kSpan);
}

ir::FunctionPtr Function(std::string name, const std::vector<ir::VarPtr>& params,
                         std::vector<ir::TypePtr> returns, std::vector<ir::StmtPtr> statements) {
  return std::make_shared<ir::Function>(
      std::move(name), params, std::vector<ir::ParamDirection>(params.size(), ir::ParamDirection::In),
      std::move(returns), Seq(std::move(statements)), kSpan);
}

ir::ProgramPtr Program(std::vector<ir::FunctionPtr> functions) {
  return std::make_shared<ir::Program>(functions, "layout", kSpan);
}

la::TensorId TensorFor(const la::LayoutAnalysis& graph, const ir::VarPtr& var,
                       std::vector<size_t> field = {}) {
  const auto it = std::find_if(
      graph.tensors.begin(), graph.tensors.end(),
      [&](const la::LayoutTensor& tensor) { return tensor.definition == var && tensor.field == field; });
  assert(it != graph.tensors.end());
  return static_cast<la::TensorId>(it - graph.tensors.begin());
}

la::SiteId SiteFor(const la::LayoutAnalysis& graph, const ir::StmtPtr& stmt) {
  const auto it = std::find_if(graph.sites.begin(), graph.sites.end(),
                               [&](const la::LayoutSite& site) { return site.statement == stmt; });
  assert(it != graph.sites.end());
  return static_cast<la::SiteId>(it - graph.sites.begin());
}

struct StraightLine {
  ir::ProgramPtr program;
  // This order identifies matching definitions across the two fixture versions.
  std::array<ir::VarPtr, 5> values;
};

StraightLine MakeStraightLine(const std::string& prefix, bool reverse_independent) {
  const auto tile = Tile();
  std::array<ir::VarPtr, 5> vars;
  for (size_t i = 0; i < vars.size(); ++i) vars[i] = Variable(prefix + std::to_string(i), tile);
  const auto& [a, b, left, right, out] = vars;
  std::vector stmts{Assign(left, Builtin("tile.mul", tile, {a, a})),
                    Assign(right, Builtin("tile.add", tile, {b, a}))};
  if (reverse_independent) std::swap(stmts[0], stmts[1]);
  stmts.push_back(Assign(out, Builtin("tile.mul", tile, {left, right})));
  stmts.push_back(Return({out, left}));
  return {Program({Function("compute", {a, b}, {tile, tile}, std::move(stmts))}), vars};
}

using Edge = std::tuple<size_t, la::UseKind, size_t, size_t, bool>;

std::vector<Edge> EdgesByDefinition(const la::LayoutAnalysis& graph, const StraightLine& fixture) {
  const auto remap = [&](const ir::VarPtr& var) {
    const auto it = std::find(fixture.values.begin(), fixture.values.end(), var);
    assert(it != fixture.values.end());
    return static_cast<size_t>(it - fixture.values.begin());
  };
  std::vector<Edge> edges;
  for (const auto& site : graph.sites) {
    const auto result =
        site.results.empty() ? fixture.values.size() : remap(graph.tensors[site.results[0]].definition);
    for (size_t i = 0; i < site.uses.size(); ++i) {
      const auto& use = site.uses[i];
      assert(use.tensor.has_value());
      const auto& tensor = graph.tensors[*use.tensor];
      assert(std::count_if(tensor.users.begin(), tensor.users.end(), [&](const la::UseId& id) {
               return &graph.sites[id.site] == &site && id.occurrence == i;
             }) == 1);
      edges.emplace_back(result, use.kind, use.slot, remap(tensor.definition), use.fixed);
    }
  }
  std::sort(edges.begin(), edges.end());
  return edges;
}

void TestOrderedUses() {
  const auto original = MakeStraightLine("x", false);
  const auto snapshot = MakeStraightLine("x", false);
  const auto reordered = MakeStraightLine("different", true);
  const auto before = la::AnalyzeLayout(original.program);
  const auto after = la::AnalyzeLayout(reordered.program);
  assert(before.program == original.program);
  ir::assert_structural_equal(snapshot.program, original.program);

  const std::vector<Edge> expected{
      {2, la::UseKind::Argument, 0, 0, false}, {2, la::UseKind::Argument, 1, 0, false},
      {3, la::UseKind::Argument, 0, 1, false}, {3, la::UseKind::Argument, 1, 0, false},
      {4, la::UseKind::Argument, 0, 2, false}, {4, la::UseKind::Argument, 1, 3, false},
      {5, la::UseKind::Value, 0, 4, true},     {5, la::UseKind::Value, 1, 2, true}};
  assert(EdgesByDefinition(before, original) == expected);
  assert(EdgesByDefinition(after, reordered) == expected);
  assert(TensorFor(before, original.values[2]) < TensorFor(before, original.values[3]));
  assert(TensorFor(after, reordered.values[2]) > TensorFor(after, reordered.values[3]));
}

void TestCallAndTupleBoundaries() {
  const auto vec = Tile();
  const auto mat = Tile(ir::MemorySpace::Mat);
  const auto tagged = std::make_shared<ir::TupleType>(std::vector<ir::TypePtr>{mat, vec});
  const auto pair = std::make_shared<ir::TupleType>(std::vector<ir::TypePtr>{vec, tagged});
  const auto parameter = Variable("x", vec);
  const auto first = Variable("pair", pair);
  const auto second = Variable("pair", pair);
  // This program function shares a name with a registered builtin. Reusing
  // even the same Call expression produces distinct statement occurrences.
  const auto callee = std::make_shared<ir::GlobalVar>("tile.mul");
  const auto invoke = std::make_shared<ir::Call>(callee, std::vector<ir::ExprPtr>{parameter}, pair, kSpan);
  const auto call_first = Assign(first, invoke);
  const auto call_second = Assign(second, invoke);
  const auto project = [&](const ir::ExprPtr& input, int inner) {
    return std::make_shared<ir::TupleGetItemExpr>(std::make_shared<ir::TupleGetItemExpr>(input, 1, kSpan),
                                                  inner, kSpan);
  };
  const auto first_field = Variable("field", mat);
  const auto second_field = Variable("field", vec);
  const auto first_projection = Assign(first_field, project(first, 0));
  const auto second_projection = Assign(second_field, project(second, 1));
  const auto opaque = std::make_shared<ir::Call>(std::make_shared<ir::Op>("fixture.opaque"),
                                                 std::vector<ir::ExprPtr>{parameter}, mat, kSpan);
  const auto unknown_result = Variable("unknown", mat);
  const auto unknown = Assign(unknown_result, opaque);

  const auto nested_result = Variable("nested", vec);
  const auto nested = Assign(nested_result, Builtin("tile.mul", vec, {parameter, project(invoke, 1)}));
  const auto discarded = std::make_shared<ir::EvalStmt>(Builtin("tile.move", mat, {parameter}), kSpan);
  const auto safe_result = Variable("safe", vec);
  const auto safe = Assign(safe_result, Builtin("tile.mul", vec, {second_field, parameter}));

  const auto callee_param = Variable("x", vec);
  const auto nested_tuple = std::make_shared<ir::MakeTuple>(
      std::vector<ir::ExprPtr>{Builtin("tile.move", mat, {callee_param}), callee_param}, kSpan);
  const auto tuple =
      std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{callee_param, nested_tuple}, kSpan);
  const auto callee_body = Function("tile.mul", {callee_param}, {pair}, {Return({tuple})});
  const auto caller = Function("caller", {parameter}, {vec},
                               {call_first, call_second, first_projection, second_projection, unknown, nested,
                                discarded, safe, Return({safe_result})});
  const auto graph = la::AnalyzeLayout(Program({caller, callee_body}));
  assert(graph.regions.size() == 2 && graph.tensors.size() == 13);
  const auto first_site = SiteFor(graph, call_first);
  const auto second_site = SiteFor(graph, call_second);
  assert(first_site != second_site && first_site < second_site);
  assert(graph.sites[first_site].boundary == la::Boundary::Call);
  assert(graph.sites[second_site].boundary == la::Boundary::Call);
  assert(!graph.sites[first_site].access && !graph.sites[second_site].access);
  assert(graph.sites[first_site].invocation == graph.sites[second_site].invocation);
  assert(graph.regions[graph.sites[first_site].region].function == caller);
  assert(graph.sites[first_site].results.size() == 3);
  assert(graph.sites[second_site].results.size() == 3);

  const auto first_field_id = TensorFor(graph, first, {1, 0});
  const auto second_field_id = TensorFor(graph, second, {1, 1});
  const auto& p0 = graph.sites[SiteFor(graph, first_projection)];
  const auto& p1 = graph.sites[SiteFor(graph, second_projection)];
  assert(p0.boundary == la::Boundary::Tuple && p0.uses.size() == 1 && p0.uses[0].tensor == first_field_id);
  assert(p1.boundary == la::Boundary::Tuple && p1.uses.size() == 1 && p1.uses[0].tensor == second_field_id);
  assert(first_field_id != second_field_id && graph.tensors[first_field_id].descriptor == mat);
  assert(graph.tensors[second_field_id].descriptor == vec);

  assert(graph.IsFixed(SiteFor(graph, unknown)) &&
         graph.tensors[TensorFor(graph, unknown_result)].descriptor == mat);
  const auto nested_id = SiteFor(graph, nested);
  const auto& nested_site = graph.sites[nested_id];
  assert(graph.IsFixed(nested_id) && nested_site.uses.size() == 3);
  assert(nested_site.uses[0].fixed && nested_site.uses[1].fixed && nested_site.uses[2].fixed);
  assert(nested_site.uses[1].slot == 1 && nested_site.uses[1].tensor == TensorFor(graph, parameter));
  assert(graph.IsFixed(SiteFor(graph, discarded)));
  assert(!graph.IsFixed(SiteFor(graph, safe)));
}

void TestControlFlowAndSubmitBoundaries() {
  const auto tile = Tile();
  const auto index = std::make_shared<ir::ScalarType>(DataType::INDEX);
  const auto task = std::make_shared<ir::ScalarType>(DataType::TASK_ID);
  const auto packed = std::make_shared<ir::TupleType>(std::vector<ir::TypePtr>{tile, task});
  const auto zero = std::make_shared<ir::ConstInt>(0, DataType::INDEX, kSpan);
  const auto one = std::make_shared<ir::ConstInt>(1, DataType::INDEX, kSpan);
  const auto input = Variable("x", tile);
  const auto join = Variable("x", tile);
  const auto inner = Variable("x", tile);
  const auto loop_out = Variable("x", tile);
  const ir::IterArgPtr carry = std::make_shared<ir::IterArg>("x", tile, join, kSpan);
  const auto branch_assign = Assign(inner, Builtin("tile.add", tile, {input, input}));
  const auto branch_body = std::make_shared<ir::ControlFlowBody>(std::vector{branch_assign},
                                                                 std::vector<ir::ExprPtr>{inner}, kSpan);
  const auto else_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{},
                                                               std::vector<ir::ExprPtr>{input}, kSpan);
  const auto branch = std::make_shared<ir::IfStmt>(std::make_shared<ir::ConstBool>(true, kSpan), branch_body,
                                                   else_body, std::vector{join}, kSpan);
  const auto carry_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{},
                                                                std::vector<ir::ExprPtr>{carry}, kSpan);
  const auto loop = std::make_shared<ir::ForStmt>(Variable("i", index), zero, zero, one, std::vector{carry},
                                                  carry_body, std::vector{loop_out}, kSpan);

  const ir::IterArgPtr while_carry = std::make_shared<ir::IterArg>("x", tile, loop_out, kSpan);
  const auto while_out = Variable("x", tile);
  const auto while_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{},
                                                                std::vector<ir::ExprPtr>{while_carry}, kSpan);
  const auto condition = std::make_shared<ir::Call>(std::make_shared<ir::Op>("fixture.condition"),
                                                    std::vector<ir::ExprPtr>{while_carry},
                                                    std::make_shared<ir::ScalarType>(DataType::BOOL), kSpan);
  const auto while_loop = std::make_shared<ir::WhileStmt>(condition, std::vector{while_carry}, while_body,
                                                          std::vector{while_out}, kSpan);

  const auto callee = std::make_shared<ir::GlobalVar>("worker");
  const auto submission = Variable("submitted", packed);
  const auto next = Variable("next", packed);
  const auto dep = Variable("dep", task);
  const auto first =
      Assign(submission, std::make_shared<ir::Submit>(callee, std::vector<ir::ExprPtr>{while_out},
                                                      std::vector<ir::ExprPtr>{}, packed, kSpan));
  const auto dependency = Assign(dep, std::make_shared<ir::TupleGetItemExpr>(submission, 1, kSpan));
  const auto second =
      Assign(next, std::make_shared<ir::Submit>(callee, std::vector<ir::ExprPtr>{while_out},
                                                std::vector<ir::ExprPtr>{dep}, packed, kSpan));
  const auto manual =
      std::make_shared<ir::RuntimeScopeStmt>(true, "tasks", Seq({first, dependency, second}), kSpan);

  const auto split_assign = Assign(Variable("split", tile), Builtin("tile.mul", tile, {input, input}));
  const auto split = std::make_shared<ir::SplitAivScopeStmt>(ir::SplitMode::LeftRight, 2, "split",
                                                             Seq({split_assign}), kSpan);
  const auto out = Variable("out", tile);
  const auto safe = Assign(out, Builtin("tile.mul", tile, {while_out, input}));
  const auto worker_input = Variable("parameter", tile);
  const auto graph = la::AnalyzeLayout(Program({
      Function("worker", {worker_input}, {tile}, {Return({worker_input})}),
      Function("graph", {input}, {tile}, {branch, loop, while_loop, manual, split, safe, Return({out})}),
  }));
  const auto branch_site = SiteFor(graph, branch);
  const auto branch_inner = SiteFor(graph, branch_assign);
  assert(graph.IsFixed(branch_site) && !graph.IsFixed(branch_inner));
  assert(graph.sites[branch_site].boundary == la::Boundary::ControlFlow);
  assert(graph.regions[graph.sites[branch_inner].region].enclosing_site == branch_site);
  assert(graph.sites[branch_inner].parent_statement == branch_body->stmts_);
  assert(graph.sites[branch_inner].uses[0].fixed &&
         graph.sites[branch_inner].uses[0].tensor == TensorFor(graph, input));
  assert(TensorFor(graph, input) != TensorFor(graph, inner));
  assert(TensorFor(graph, inner) != TensorFor(graph, join));
  const auto& loop_site = graph.sites[SiteFor(graph, loop)];
  assert(loop_site.boundary == la::Boundary::ControlFlow &&
         loop_site.uses[3].tensor == TensorFor(graph, join));
  const auto& carried_value = graph.tensors[TensorFor(graph, carry)];
  assert(carried_value.users.size() == 1);
  assert(graph.regions[graph.sites[carried_value.defined_at].region].executions == 0);
  const auto input_tensor = TensorFor(graph, input);
  assert(graph.CheckPlacement(input_tensor, graph.tensors[input_tensor].defined_at, {branch_inner, 0}) ==
         la::PlacementFailure::Boundary);
  assert(graph.sites[carried_value.users[0].site].uses[0].kind == la::UseKind::Yield);
  assert(graph.sites[carried_value.defined_at].boundary == la::Boundary::LoopEntry);
  assert(carried_value.carry_init == TensorFor(graph, join));
  const auto& result = graph.tensors[TensorFor(graph, loop_out)];
  const auto& carried_region = graph.regions[graph.sites[carried_value.defined_at].region];
  assert(result.descriptor == tile && result.carry_init == TensorFor(graph, join));
  assert(result.defined_at == carried_region.exit_site && result.defined_at > carried_value.users[0].site);
  assert(graph.sites[result.defined_at].boundary == la::Boundary::ControlExit);
  assert(graph.sites[result.defined_at].region == loop_site.region);
  const auto& while_carried = graph.tensors[TensorFor(graph, while_carry)];
  assert(while_carried.users.size() == 2);
  const auto& while_condition =
      graph.sites[while_carried.users[0].site].uses[while_carried.users[0].occurrence];
  assert(while_condition.kind == la::UseKind::Metadata && while_condition.fixed);

  const auto second_id = SiteFor(graph, second);
  const auto& submit = graph.sites[second_id];
  assert(submit.boundary == la::Boundary::Submit && graph.IsFixed(second_id));
  assert(graph.regions[submit.region].enclosing_site == SiteFor(graph, manual));
  assert(submit.uses.size() == 2 && submit.uses[0].kind == la::UseKind::Argument && submit.uses[0].fixed);
  assert(submit.uses[1].kind == la::UseKind::Dependency && submit.uses[1].slot == 0 && submit.uses[1].fixed &&
         submit.uses[1].operand == dep);
  assert(graph.tensors[TensorFor(graph, next, {0})].descriptor == tile);
  const auto split_id = SiteFor(graph, split_assign);
  assert(graph.IsFixed(split_id) && graph.regions[graph.sites[split_id].region].split_axis == 1);
  assert(graph.IsFixed(SiteFor(graph, safe)) && graph.sites[SiteFor(graph, safe)].blocked_suffix);
}

ir::ExprPtr Extent(int64_t value) { return std::make_shared<ir::ConstInt>(value, DataType::INDEX, kSpan); }

ir::TileTypePtr TileGeometry(std::vector<ir::ExprPtr> shape, std::vector<ir::ExprPtr> valid = {},
                             ir::MemorySpace space = ir::MemorySpace::Vec, bool boxed = false,
                             DataType dtype = DataType::FP16) {
  auto view = ir::tile_view_semantics::GetImplicitTileView(shape, space);
  if (!valid.empty()) view.valid_shape = std::move(valid);
  if (boxed) {
    view.blayout = ir::TileLayout::col_major;
    view.slayout = ir::TileLayout::row_major;
  }
  return std::make_shared<ir::TileType>(std::move(shape), dtype, std::nullopt, std::move(view), space);
}

ir::CallPtr DeduceCall(const std::string& name, const std::vector<ir::ExprPtr>& args,
                       const std::vector<std::pair<std::string, std::any>>& kwargs = {}) {
  const auto& entry = ir::OpRegistry::GetInstance().GetEntry(name);
  return std::make_shared<ir::Call>(entry.GetOp(), args, kwargs, entry.GetDeduceType()(args, kwargs), kSpan);
}

void TestPointwiseAccesses() {
  constexpr ir::Projection dense{ir::Index::Row, ir::Index::Column};
  constexpr ir::Projection row{ir::Index::Zero, ir::Index::Column};
  const auto one = Extent(1);
  const auto height = Extent(4);
  const auto width = Extent(8);
  const auto scalar = std::make_shared<ir::ScalarType>(DataType::INDEX);
  const auto unknown_width = Variable("width", scalar);
  const auto unknown_rows = Variable("rows", scalar);
  const auto unknown_valid = Variable("valid", scalar);

  for (bool tail : {false, true}) {
    const auto valid_rows = tail ? Extent(3) : height;
    const auto valid_columns = tail ? Extent(7) : width;
    const auto a = Variable("a", TileGeometry({height, width}, {valid_rows, valid_columns}));
    const auto s = Variable("s", TileGeometry({one, width}, {one, valid_columns}));
    const auto subbyte = Variable("subbyte", TileGeometry({height, width}, {valid_rows, valid_columns},
                                                          ir::MemorySpace::Vec, false, DataType::INT4));
    const auto bad_width = Variable("wide", TileGeometry({one, unknown_width}));
    const auto bad_rows =
        Variable("high", TileGeometry({unknown_rows, width}, {unknown_rows, valid_columns}));
    const auto bad_valid = Variable("short", TileGeometry({one, width}, {one, unknown_valid}));

    struct Case {
      const char* name;
      ir::VarPtr lhs;
      ir::VarPtr rhs;
      std::optional<ir::ObjectKind> action;
      std::vector<std::optional<ir::Projection>> projections;
      bool requires_disjoint_rhs = false;
    };
    const std::vector<Case> cases{
        {"tile.mul", a, s, ir::ObjectKind::Mul, {dense, row}},
        {"tile.col_expand_mul", a, s, ir::ObjectKind::Mul, {dense, row}, true},
        {"tile.add", a, s, ir::ObjectKind::Add, {dense, row}},
        {"tile.col_expand_add", a, s, ir::ObjectKind::Add, {dense, row}, true},
        {"tile.mul", s, a, ir::ObjectKind::Mul, {row, dense}},
        {"tile.mul", a, a, ir::ObjectKind::Mul, {dense, dense}},
        {"tile.add", subbyte, subbyte, ir::ObjectKind::Add, {dense, dense}},
        {"tile.col_expand_mul", a, bad_width, std::nullopt, {}, true},
        {"tile.col_expand_mul", a, bad_rows, std::nullopt, {}, true},
        {"tile.col_expand_mul", a, bad_valid, std::nullopt, {}, true},
        {"tile.mul", a, bad_valid, std::nullopt, {}},
        {"tile.sub", a, s, ir::ObjectKind::Sub, {dense, row}},
        {"tile.sub", s, a, ir::ObjectKind::Sub, {row, dense}},
        {"tile.col_expand_sub", a, s, ir::ObjectKind::Sub, {dense, row}, true},
        {"tile.div", a, a, std::nullopt, {dense, dense}},
        {"tile.part_add", a, a, std::nullopt, {}},
    };
    std::vector<ir::StmtPtr> statements;
    for (const auto& item : cases) {
      const auto call = DeduceCall(item.name, {item.lhs, item.rhs});
      statements.push_back(Assign(Variable("output", call->GetType()), call));
    }
    const auto graph = la::AnalyzeLayout(Program(
        {Function("broadcasts",
                  {a, s, subbyte, unknown_width, unknown_rows, unknown_valid, bad_width, bad_rows, bad_valid},
                  {}, statements)}));
    for (size_t i = 0; i < cases.size(); ++i) {
      const auto& item = cases[i];
      const auto id = SiteFor(graph, statements[i]);
      const auto& site = graph.sites[id];
      assert(site.uses.size() == 2);
      assert(site.uses[0].slot == 0 && site.uses[0].tensor == TensorFor(graph, item.lhs));
      assert(site.uses[1].slot == 1 && site.uses[1].tensor == TensorFor(graph, item.rhs));
      assert(!site.uses[0].forbids_output_alias);
      assert(site.uses[1].forbids_output_alias == item.requires_disjoint_rhs);
      if (item.projections.empty()) {
        // Type deduction accepts the explicit expansion's unknown relations.
        // Such a call cannot supply a proved logical projection.
        assert(graph.IsFixed(id) && !site.access && site.uses[0].fixed && site.uses[1].fixed);
        const auto declared = ir::OpRegistry::GetInstance().GetEntry(item.name).GetLogicalAccess();
        assert(site.access_failure ==
               (declared ? ir::AccessFailure::IncompatibleCall : ir::AccessFailure::Undeclared));
        continue;
      }
      assert(!graph.IsFixed(id) && site.access && site.access_failure == ir::AccessFailure::None);
      const auto& pointwise = std::get<ir::PointwiseSiteAccess>(*site.access);
      assert(pointwise.scalar_op == item.action && pointwise.inputs == item.projections);
      const auto& output = graph.tensors[site.results.at(0)].descriptor;
      assert(ir::ValidExtentsEqual(ir::GetValidShape(output), {valid_rows, valid_columns}));
    }
  }
}

void TestMaximumUsesDefaultBroadcastValidity() {
  const auto rows = Extent(16);
  const auto width = Extent(128);
  const auto valid_rows = Extent(12);
  const auto valid_width = Extent(112);
  const auto one = Extent(1);
  const auto matrix = Variable("matrix", TileGeometry({rows, width}, {valid_rows, valid_width}));
  const auto row = Variable("row", TileGeometry({one, width}, {one, valid_width}));
  constexpr ir::Projection dense{ir::Index::Row, ir::Index::Column};
  constexpr ir::Projection broadcast{ir::Index::Zero, ir::Index::Column};
  const auto& entry = ir::OpRegistry::GetInstance().GetEntry("tile.maximum");
  for (const bool row_first : {false, true}) {
    const auto call = DeduceCall("tile.maximum", row_first ? std::vector<ir::ExprPtr>{row, matrix}
                                                           : std::vector<ir::ExprPtr>{matrix, row});
    const auto result = ir::As<ir::TileType>(call->GetType());
    assert(ir::ValidExtentsEqual(result->shape_, {rows, width}));
    assert(ir::ValidExtentsEqual(ir::GetValidShape(result), {row_first ? one : valid_rows, valid_width}));
    ir::AccessFailure failure;
    const auto access = ir::ResolveSiteAccess(entry, *call, result, failure);
    assert(access && failure == ir::AccessFailure::None);
    const auto& pointwise = std::get<ir::PointwiseSiteAccess>(*access);
    assert(pointwise.scalar_op == ir::ObjectKind::Max);
    assert(pointwise.inputs[0] == (row_first ? broadcast : dense));
    assert(pointwise.inputs[1] == (row_first ? dense : broadcast));
  }
}

std::map<std::string, std::string> CheckPointwiseRoles() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto shape = std::vector<ir::ExprPtr>{Extent(16), Extent(64)};
  const auto vec = ir::MemorySpace::Vec;
  const auto f16 = Variable("f16", TileGeometry(shape));
  const auto f32 = Variable("f32", TileGeometry(shape, {}, vec, false, DataType::FP32));
  const auto i16 = Variable("i16", TileGeometry(shape, {}, vec, false, DataType::INT16));
  const auto i8 = Variable("i8", TileGeometry(shape, {}, vec, false, DataType::INT8));
  const auto f32_tmp = Variable("tmp", f32->GetType());
  const auto int_tmp = Variable("int_tmp", i16->GetType());
  const auto f32_scalar = std::make_shared<ir::ConstFloat>(1.0, DataType::FP32, kSpan);
  const auto i16_scalar = std::make_shared<ir::ConstInt>(1, DataType::INT16, kSpan);
  const auto i32_scalar = std::make_shared<ir::ConstInt>(1, DataType::INT32, kSpan);
  const auto column_type = TileGeometry({Extent(16), Extent(1)});
  const auto column = Variable("column", column_type);
  const auto row_major_column = ir::MutableCopy(column_type);
  row_major_column->tile_view_->blayout = ir::TileLayout::row_major;
  const auto flat_column = Variable("flat_column", row_major_column);
  const auto row = Variable("row", TileGeometry({Extent(1), Extent(64)}));
  const auto row_param_type = TileGeometry({Extent(16), Extent(1)}, {}, vec, false, DataType::FP32);
  const auto scale = Variable("scale", row_param_type);
  const auto offset = Variable("offset", row_param_type);
  const auto dequant_carrier =
      Variable("dequant_carrier", TileGeometry({Extent(16), Extent(16)}, {}, vec, false, DataType::FP32));
  constexpr ir::Projection matrix{ir::Index::Row, ir::Index::Column};
  constexpr ir::Projection one_row{ir::Index::Zero, ir::Index::Column};
  using Role = std::optional<ir::Projection>;
  using Roles = std::vector<Role>;
  const auto resolve = [&](const ir::CallPtr& call) {
    const auto& entry = registry.GetEntry(call->op_->name_);
    ir::AccessFailure failure;
    return ir::ResolveSiteAccess(entry, *call, ir::As<ir::TileType>(call->GetType()), failure);
  };
  const auto analyze = [&](const ir::CallPtr& call) {
    std::vector<ir::VarPtr> params;
    for (const auto& operand : call->args_) {
      const auto var = ir::AsVarLike(operand);
      if (var && std::find(params.begin(), params.end(), var) == params.end()) params.push_back(var);
    }
    const auto invoke = Assign(Variable("result", call->GetType()), call);
    auto graph = la::AnalyzeLayoutFunction(Function("pointwise_roles", params, {}, {invoke}));
    const auto id = SiteFor(graph, invoke);
    return std::pair{std::move(graph), id};
  };
  const auto check = [&](const ir::CallPtr& call, const Roles& roles, const std::vector<size_t>& scratch) {
    const auto access = resolve(call);
    if (!access) std::cerr << "Missing pointwise role proof for " << call->op_->name_ << '\n';
    assert(access);
    const auto& pointwise = std::get<ir::PointwiseSiteAccess>(*access);
    assert(pointwise.inputs == roles && pointwise.workspace == scratch);
    const auto [graph, id] = analyze(call);
    const auto& site = graph.sites[id];
    assert(site.uses.size() == call->args_.size());
    for (size_t slot = 0; slot < roles.size(); ++slot) {
      const auto& use = site.uses[slot];
      const bool temporary = std::find(scratch.begin(), scratch.end(), slot) != scratch.end();
      assert(use.slot == slot && use.operand == call->args_[slot] && use.workspace == temporary);
      if (temporary) {
        assert(use.effect == la::OperandEffect::Write && use.fixed);
      } else if (roles[slot]) {
        assert(use.effect == la::OperandEffect::Read && use.tensor);
      } else {
        assert(use.effect == la::OperandEffect::None);
        assert(!use.tensor || (use.kind == la::UseKind::Metadata && use.fixed));
      }
    }
  };
  const auto group = [&](std::initializer_list<const char*> names, const std::vector<ir::ExprPtr>& args,
                         const Roles& roles, const std::vector<size_t>& scratch = {}) {
    for (const auto* name : names) check(registry.Create(name, args, kSpan), roles, scratch);
  };
  group({"tile.abs", "tile.neg", "tile.exp", "tile.sqrt", "tile.relu", "tile.recip", "tile.log",
         "tile.rsqrt", "tile.cos", "tile.sin"},
        {f32}, {matrix});
  group({"tile.not"}, {i16}, {matrix});
  group({"tile.add", "tile.sub", "tile.mul", "tile.div", "tile.fmod", "tile.maximum", "tile.minimum"},
        {f32, f32}, {matrix, matrix});
  group({"tile.add", "tile.sub", "tile.mul", "tile.div", "tile.fmod", "tile.maximum", "tile.minimum"},
        {f16, f16}, {matrix, matrix});
  group({"tile.and", "tile.or", "tile.shl", "tile.shr"}, {i16, i16}, {matrix, matrix});
  group({"tile.adds", "tile.subs", "tile.muls", "tile.divs", "tile.fmods", "tile.maximums",
         "tile.minimums", "tile.lrelu"}, {f32, f32_scalar}, {matrix, std::nullopt});
  group({"tile.shls", "tile.shrs"}, {i16, i32_scalar}, {matrix, std::nullopt});
  const auto runtime_shift = Variable("shift", std::make_shared<ir::ScalarType>(DataType::INT32));
  group({"tile.shls", "tile.shrs"}, {i16, runtime_shift}, {matrix, std::nullopt});
  group({"tile.ands", "tile.ors", "tile.shls", "tile.shrs"}, {i16, i16_scalar}, {matrix, std::nullopt});
  group({"tile.addc", "tile.subc"}, {f32, f32, f32}, {matrix, matrix, matrix});
  group({"tile.addsc", "tile.subsc"}, {f32, f32_scalar, f32}, {matrix, std::nullopt, matrix});
  group({"tile.rem", "tile.prelu"}, {f32, f32, f32_tmp}, {matrix, matrix, std::nullopt}, {2});
  group({"tile.rems"}, {f32, f32_scalar, f32_tmp}, {matrix, std::nullopt, std::nullopt}, {2});
  group({"tile.xor"}, {i16, i16, int_tmp}, {matrix, matrix, std::nullopt}, {2});
  group({"tile.xors"}, {i16, i16_scalar, int_tmp}, {matrix, std::nullopt, std::nullopt}, {2});
  check(registry.Create("tile.rsqrt", {f32, f32_tmp}, {{"high_precision", true}}, kSpan),
        {matrix, std::nullopt}, {1});
  check(registry.Create("tile.div", {f32, f32}, {{"high_precision", true}}, kSpan), {matrix, matrix}, {});
  group({"tile.row_expand"}, {f16, column}, {std::nullopt, ir::kRowCoefficient});
  group({"tile.row_expand_add", "tile.row_expand_div", "tile.row_expand_expdif", "tile.row_expand_max",
         "tile.row_expand_min", "tile.row_expand_mul", "tile.row_expand_sub"},
        {f16, column}, {matrix, ir::kRowCoefficient});
  group({"tile.row_expand_div"}, {f16, flat_column}, {matrix, ir::kRowCoefficient});
  group({"tile.col_expand"}, {f16, row}, {std::nullopt, one_row});
  group({"tile.col_expand_add", "tile.col_expand_div", "tile.col_expand_expdif", "tile.col_expand_max",
         "tile.col_expand_min", "tile.col_expand_mul", "tile.col_expand_sub"},
        {f16, row}, {matrix, one_row});
  group({"tile.maximum", "tile.minimum"}, {f16, row}, {matrix, one_row});
  group({"tile.maximum", "tile.minimum"}, {row, f16}, {one_row, matrix});
  group({"tile.quant"}, {f32, scale}, {matrix, ir::kRowCoefficient});
  group({"tile.quant"}, {f32, scale, offset}, {matrix, ir::kRowCoefficient, ir::kRowCoefficient});
  group({"tile.dequant"}, {i8, dequant_carrier, dequant_carrier},
        {matrix, ir::kRowCoefficient, ir::kRowCoefficient});

  const auto partial = Variable("partial", TileGeometry(shape, {Extent(8), Extent(64)}));
  const auto mask = registry.Create("tile.cmp", {f16, f16}, {{"cmp_type", 0}}, kSpan);
  const auto mask_var = Variable("mask", mask->GetType());
  const auto mask_tmp = Variable("mask_tmp", TileGeometry({Extent(1), Extent(16)}, {}, vec, false, DataType::UINT32));
  const auto f16_scalar = std::make_shared<ir::ConstFloat>(1.0, DataType::FP16, kSpan);
  std::map<std::string, std::string> fixed;
  const auto pin = [&](const ir::CallPtr& call, const char* why, std::optional<size_t> scratch = std::nullopt) {
    assert(!resolve(call));
    const auto [graph, id] = analyze(call);
    const auto& site = graph.sites[id];
    assert(graph.IsFixed(id) && !site.access && site.uses.size() == call->args_.size());
    for (size_t slot = 0; slot < call->args_.size(); ++slot) {
      const auto& use = site.uses[slot];
      const auto effect = scratch == slot ? la::OperandEffect::Write
                                        : (ir::As<ir::TileType>(call->args_[slot]->GetType())
                                               ? la::OperandEffect::Read
                                               : la::OperandEffect::None);
      assert(use.slot == slot && use.operand == call->args_[slot]);
      assert(use.effect == effect && use.fixed && use.workspace == (scratch == slot));
    }
    assert(fixed.emplace(call->op_->name_, why).second);
  };
  for (const auto* name : {"tile.part_add", "tile.part_max", "tile.part_min", "tile.part_mul"}) {
    pin(registry.Create(name, {f16, partial}, kSpan), "partially overlapping validity domains");
  }
  pin(mask, "writes packed predicate bits");
  pin(registry.Create("tile.cmps", {f16, f16_scalar}, {{"cmp_type", 0}}, kSpan),
      "writes packed predicate bits");
  pin(registry.Create("tile.sel", {mask_var, f16, f16, mask_tmp}, kSpan), "reads packed predicates and scratch", 3);
  pin(registry.Create("tile.sels", {mask_var, f16, mask_tmp, f16_scalar}, kSpan),
      "reads packed predicates with a scalar alternative and scratch", 2);
  pin(registry.Create("tile.select", {mask_var, f16, f16}, kSpan), "packed condition preserved by legalization");
  bool rejected_value_condition = false;
  try {
    (void)registry.Create("tile.select", {f16, f16, f16}, kSpan);
  } catch (const pypto::ValueError&) {
    rejected_value_condition = true;
  }
  assert(rejected_value_condition);
  const std::vector<std::pair<std::string, std::any>> cast_mode{
      {"target_type", DataType::FP16}, {"mode", 1}};
  check(registry.Create("tile.cast", {f32}, cast_mode, kSpan), {matrix}, {});
  const auto extent = std::make_shared<ir::MakeTuple>(shape, kSpan);
  const auto allocation = registry.Create("tile.create", {extent},
                                           {{"dtype", DataType::FP32}, {"target_memory", vec}}, kSpan);
  const auto cast_tmp = Variable("cast_tmp", allocation->GetType());
  const auto cast = registry.Create("tile.cast", {f32, cast_tmp}, cast_mode, kSpan);
  assert(!resolve(cast));
  const auto cast_stmt = Assign(Variable("converted", cast->GetType()), cast);
  const auto cast_graph = la::AnalyzeLayoutFunction(
      Function("cast_workspace", {f32}, {}, {Assign(cast_tmp, allocation), cast_stmt}));
  const auto cast_site = SiteFor(cast_graph, cast_stmt);
  const auto& cast_workspace = cast_graph.sites[cast_site].uses[1];
  assert(cast_graph.IsFixed(cast_site) && cast_workspace.workspace && cast_workspace.fixed &&
         cast_workspace.effect == la::OperandEffect::Write && cast_workspace.observed.data == cast_site);

  // An optional workspace is resolved for the actual call. The configured
  // binding still rejects it and an aliased workspace cannot be a data port.
  const auto tmp = Variable("tmp_f16", f16->GetType());
  check(registry.Create("tile.row_expand_add", {f16, column, tmp}, kSpan),
        {matrix, ir::kRowCoefficient, std::nullopt}, {2});
  assert(!resolve(registry.Create("tile.row_expand_add", {f16, column, f16}, kSpan)));
  return fixed;
}

void TestExplicitRowCoefficients() {
  const auto height = Extent(16);
  const auto padded = Extent(32);
  const auto columns = Extent(64);
  const auto one = Extent(1);
  const auto matrix = Variable("matrix", TileGeometry({height, columns}));
  auto model = ir::MutableCopy(TileGeometry({padded, one}, {height, one}));
  model->tile_view_->blayout = ir::TileLayout::col_major;
  const auto coefficient = Variable("coefficient", model);

  for (const auto* operation : {"tile.row_expand_mul", "tile.row_expand_sub", "tile.row_expand_add"}) {
    const auto call = DeduceCall(operation, {matrix, coefficient});
    const auto result = ir::As<ir::TileType>(call->GetType());
    const auto& entry = ir::OpRegistry::GetInstance().GetEntry(operation);
    ir::AccessFailure failure;
    const auto access = ir::ResolveSiteAccess(entry, *call, result, failure);
    assert(access && failure == ir::AccessFailure::None);
    assert(std::get<ir::PointwiseSiteAccess>(*access).inputs[1] == ir::kRowCoefficient);
    assert(entry.ForbidOutputAliasArgs().count(1));

    auto short_type = ir::MutableCopy<ir::TileType>(model);
    short_type->tile_view_->valid_shape[0] = Extent(15);
    const auto short_call = Builtin(operation, result, {matrix, Variable("short", short_type)});
    assert(!ir::ResolveSiteAccess(entry, *short_call, result, failure));

    if (ir::IsOp(call, "tile.row_expand_add")) {
      const auto packed = Variable("packed", TileGeometry({height, Extent(16)}));
      const auto packed_add = DeduceCall(operation, {matrix, packed});
      assert(!ir::ResolveSiteAccess(entry, *packed_add, result, failure));
      const auto tmp_alias = DeduceCall(operation, {matrix, coefficient, matrix});
      assert(!ir::ResolveSiteAccess(entry, *tmp_alias, result, failure));
      assert(entry.ForbidOutputAliasArgs().count(2));
    }
  }
}

void TestAccessOnlyPointwise() {
  const auto matrix = Variable("matrix", TileGeometry({Extent(4), Extent(8)}, {Extent(3), Extent(6)}));
  const auto row = Variable("row", TileGeometry({Extent(1), Extent(8)}, {Extent(1), Extent(8)}));
  const auto binary = DeduceCall("tile.add", {row, matrix});
  const auto result = ir::As<ir::TileType>(binary->GetType());
  constexpr ir::Projection projected_row{ir::Index::Zero, ir::Index::Column};
  const ir::PointwiseAccess default_domain{std::nullopt, ir::PointwiseIndexing::Broadcast};
  const ir::PointwiseAccess matrix_domain{
      std::nullopt, ir::PointwiseIndexing::Broadcast, {}, ir::BroadcastDomain::MatrixForSingleRow};
  // A wide valid row has a legal projection under the existing matrix
  // policy. A new access-only declaration does not opt into that policy.
  assert(!ir::ResolvePointwiseAccess(default_domain, *binary, result));
  const auto broadcast = ir::ResolvePointwiseAccess(matrix_domain, *binary, result);
  assert(broadcast && !broadcast->scalar_op && broadcast->inputs[0] == projected_row);
  assert(ir::ValidExtentsEqual(ir::GetValidShape(result),
                               ir::GetValidShape(ir::As<ir::TileType>(matrix->GetType()))));

  for (const auto* operation : {"tile.exp", "tile.sqrt", "tile.relu"}) {
    const auto unary = DeduceCall(operation, {matrix});
    const auto unary_result = ir::As<ir::TileType>(unary->GetType());
    const auto& entry = ir::OpRegistry::GetInstance().GetEntry(operation);
    ir::AccessFailure failure;
    const auto resolved = ir::ResolveSiteAccess(entry, *unary, unary_result, failure);
    assert(resolved);
    const auto& identity = std::get<ir::PointwiseSiteAccess>(*resolved);
    const ir::Projection matrix_projection{ir::Index::Row, ir::Index::Column};
    assert(!identity.scalar_op && identity.inputs.at(0) == matrix_projection &&
           ir::ReadsDataArgument(identity, 0) && !ir::ReadsDataArgument(identity, 1));
  }
}

void TestTransferAccesses() {
  const auto size = Extent(16);
  const auto vec = Variable("x", TileGeometry({size, size}, {}, ir::MemorySpace::Vec, true));
  const auto move = DeduceCall("tile.move", {vec}, {{"target_memory", ir::MemorySpace::Mat}});
  const auto first = Variable("m0", move->GetType());
  const auto second = Variable("m1", move->GetType());
  const auto move_first = Assign(first, move);
  const auto move_second = Assign(second, move);
  const auto same_space = DeduceCall("tile.move", {vec}, {{"target_memory", ir::MemorySpace::Vec}});
  const auto pinned = Assign(Variable("pinned", same_space->GetType()), same_space);
  const auto move_back = DeduceCall("tile.move", {first}, {{"target_memory", ir::MemorySpace::Vec}});
  const auto back = Assign(Variable("back", move_back->GetType()), move_back);
  const auto acc =
      Variable("acc", TileGeometry({size, size}, {}, ir::MemorySpace::Acc, false, DataType::FP32));
  const auto relu =
      DeduceCall("tile.move", {acc}, {{"target_memory", ir::MemorySpace::Mat}, {"pre_relu", true}});
  const auto arithmetic = Assign(Variable("relu", relu->GetType()), relu);

  // A result descriptor cannot substitute for a missing or contradictory
  // endpoint in the operation's own metadata.
  const auto missing =
      Assign(Variable("missing", move->GetType()), Builtin("tile.move", move->GetType(), {vec}));
  const auto mismatch =
      std::make_shared<ir::Call>(move->op_, move->args_, same_space->kwargs_, move->GetType(), kSpan);
  const auto wrong_call = Assign(Variable("wrong_call", move->GetType()), mismatch);
  const auto wrong_assignment = Assign(Variable("wrong_assignment", vec->GetType()), move);
  const auto returned = Return({first, second});
  const auto graph =
      la::AnalyzeLayout(Program({Function("transfers", {vec, acc}, {move->GetType(), move->GetType()},
                                          {move_first, move_second, pinned, back, arithmetic, missing,
                                           wrong_call, wrong_assignment, returned})}));

  for (const auto& stmt : {move_first, move_second, pinned, back}) {
    const auto id = SiteFor(graph, stmt);
    const auto& site = graph.sites[id];
    assert(!graph.IsFixed(id) && site.access && std::holds_alternative<ir::TransferSiteAccess>(*site.access));
    assert(site.uses.size() == 1 && site.uses[0].forbids_output_alias);
  }
  for (const auto& stmt : {arithmetic, missing, wrong_call, wrong_assignment}) {
    const auto id = SiteFor(graph, stmt);
    assert(graph.IsFixed(id) && !graph.sites[id].access);
  }
  const auto& result = graph.sites[SiteFor(graph, returned)];
  assert(result.uses.size() == 2 && result.uses[0].tensor == TensorFor(graph, first) &&
         result.uses[1].tensor == TensorFor(graph, second));
  assert(result.uses[0].tensor != result.uses[1].tensor && result.uses[0].fixed && result.uses[1].fixed);
  const auto& first_type = graph.tensors[*result.uses[0].tensor].descriptor;
  const auto& second_type = graph.tensors[*result.uses[1].tensor].descriptor;
  assert(first_type == move->GetType() && second_type == move->GetType());
  assert(first_type->memory_space_ == ir::MemorySpace::Mat);
  const auto source_view =
      ir::tile_view_semantics::GetEffectiveTileView(*ir::As<ir::TileType>(vec->GetType()));
  const auto target_view = ir::tile_view_semantics::GetEffectiveTileView(*first_type);
  assert(source_view.blayout == target_view.blayout && source_view.slayout == target_view.slayout &&
         source_view.fractal == target_view.fractal);
}

ir::StmtPtr Transfer(const ir::VarPtr& input) {
  const auto call = DeduceCall("tile.move", {input}, {{"target_memory", ir::MemorySpace::Mat}});
  return Assign(Variable("mat", call->GetType()), call);
}

ir::VarPtr Multiply(const ir::VarPtr& input, std::vector<ir::StmtPtr>& body,
                    const ir::MemRefPtr& ref = nullptr) {
  const auto original = ir::As<ir::TileType>(input->GetType());
  auto type = original;
  if (ref) {
    type = std::make_shared<ir::TileType>(original->shape_, original->dtype_, ref, original->tile_view_,
                                          original->memory_space_);
  }
  const auto result = Variable("product", type);
  body.push_back(Assign(result, Builtin("tile.mul", type, {input, input})));
  return result;
}

la::PlacementFailure Placement(const la::LayoutAnalysis& graph, const ir::VarPtr& source,
                               const ir::StmtPtr& reader) {
  const auto id = TensorFor(graph, source);
  return graph.CheckPlacement(id, graph.tensors[id].defined_at, {SiteFor(graph, reader), 0});
}

void TestStorageWindows() {
  enum class WindowCase {
    Independent,
    ByteOverlap,
    ByteDisjoint,
    SameSlot,
    OtherSlot,
    DynamicSlot,
    UnknownSize
  };
  using Failure = la::PlacementFailure;
  const auto tile = Tile();
  const auto param = Variable("input", tile);
  const auto base = Variable("declared", ir::GetPtrType());
  const auto slot = Variable("slot", std::make_shared<ir::ScalarType>(DataType::INDEX));
  for (const auto [window_case, expected] :
       {std::pair{WindowCase::Independent, Failure::None}, std::pair{WindowCase::ByteOverlap, Failure::Data},
        std::pair{WindowCase::ByteDisjoint, Failure::None}, std::pair{WindowCase::SameSlot, Failure::Data},
        std::pair{WindowCase::OtherSlot, Failure::None}, std::pair{WindowCase::DynamicSlot, Failure::Data},
        std::pair{WindowCase::UnknownSize, Failure::Data}}) {
    ir::MemRefPtr source_ref;
    ir::MemRefPtr overwrite_ref;
    switch (window_case) {
      case WindowCase::Independent:
        break;
      case WindowCase::ByteOverlap:
      case WindowCase::ByteDisjoint:
      case WindowCase::UnknownSize:
        source_ref = std::make_shared<ir::MemRef>(base, 0, 64, kSpan);
        overwrite_ref = std::make_shared<ir::MemRef>(base, window_case == WindowCase::ByteOverlap ? 32 : 64,
                                                     window_case == WindowCase::UnknownSize ? 0 : 64, kSpan);
        break;
      default:
        // All unresolved slots have byte_offset=0 and size=0. Their
        // declaration proves disjointness only for distinct constant slots.
        source_ref = std::make_shared<ir::MemRef>(base, 0, 0, kSpan, true, 2, Extent(0));
        ir::ExprPtr other = window_case == WindowCase::DynamicSlot
                                ? ir::ExprPtr(slot)
                                : Extent(window_case == WindowCase::OtherSlot ? 1 : 0);
        overwrite_ref = std::make_shared<ir::MemRef>(base, 0, 0, kSpan, true, 2, other);
        break;
    }
    std::vector<ir::StmtPtr> body;
    const auto source = Multiply(param, body, source_ref);
    const auto first = Transfer(source);
    body.push_back(first);
    if (overwrite_ref) {
      Multiply(param, body, overwrite_ref);
    } else {
      body.push_back(Transfer(param));
    }
    const auto second = Transfer(source);
    body.push_back(second);
    const auto graph = la::AnalyzeLayout(Program({Function("windows", {param, slot}, {}, body)}));
    const auto source_id = TensorFor(graph, source);
    const auto& storage = graph.tensors[source_id].storage;
    const auto& input_storage = graph.tensors[TensorFor(graph, param)].storage;
    assert(!input_storage.root && !input_storage.fresh && input_storage.initialized.size() == 2);
    assert(storage.memref == source_ref && storage.root == (source_ref ? base : source));
    assert(storage.fresh == !source_ref && storage.initialized.size() == 2 && storage.row_bytes == 16);
    assert(Placement(graph, source, first) == Failure::None);
    assert(Placement(graph, source, second) == expected);
    assert(Placement(graph, param, body[0]) == Failure::UnknownStorage);
    assert(graph.CheckPlacement(source_id, SiteFor(graph, first), {SiteFor(graph, second), 0}) == expected);
    assert(graph.CheckPlacement(source_id, SiteFor(graph, second), {SiteFor(graph, second), 0}) ==
           Failure::Order);
  }
}

void TestInitializedRegionsAndVersions() {
  using Failure = la::PlacementFailure;
  const auto a = Variable("input", TileGeometry({Extent(4), Extent(8)}, {Extent(2), Extent(8)}));
  std::vector<ir::StmtPtr> body;
  const auto source = Multiply(a, body);
  const auto before = Transfer(source);
  body.push_back(before);

  const auto pair = [](int rows, int columns) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(rows), Extent(columns)}, kSpan);
  };
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto slice_call = registry.Create("tile.slice", {source, pair(1, 4), pair(1, 2)}, kSpan);
  const auto window = Variable("window", slice_call->GetType());
  body.push_back(Assign(window, slice_call));
  const auto window_read = Transfer(window);
  body.push_back(window_read);

  const auto expand = registry.Create("tile.set_validshape", {source, Extent(4), Extent(8)}, kSpan);
  const auto expanded = Variable("expanded", expand->GetType());
  const auto refine = Assign(expanded, expand);
  body.push_back(refine);
  const auto after = Transfer(source);
  const auto expanded_read = Transfer(expanded);
  body.push_back(after);
  body.push_back(expanded_read);

  const auto create =
      registry.Create("tile.create", {pair(4, 8)},
                      {{"target_memory", ir::MemorySpace::Vec}, {"dtype", DataType::FP16}}, kSpan);
  const auto create_type = ir::As<ir::TileType>(create->GetType());
  const auto scratch = std::make_shared<ir::MemRef>(Variable("scratch", ir::GetPtrType()), 0, 64, kSpan);
  const auto uninitialized = Variable(
      "uninitialized", std::make_shared<ir::TileType>(create_type->shape_, create_type->dtype_, scratch,
                                                      create_type->tile_view_, create_type->memory_space_));
  body.push_back(Assign(uninitialized, create));
  const auto too_early = Transfer(uninitialized);
  body.push_back(too_early);

  const auto target = Multiply(a, body);
  const auto assemble = registry.Create("tile.assemble", {target, uninitialized, pair(0, 0)}, kSpan);
  const auto assembled = Variable("assembled", assemble->GetType());
  body.push_back(Assign(assembled, assemble));
  const auto after_partial_write = Transfer(assembled);
  body.push_back(after_partial_write);

  const auto stale = Multiply(target, body);
  const auto stale_producer = body.back();
  const auto stale_read = Transfer(stale);
  body.push_back(stale_read);
  const auto good = Multiply(a, body);
  const auto overwrite = registry.Create("tile.assemble", {target, good, pair(0, 0)}, kSpan);
  const auto refreshed = Variable("refreshed", overwrite->GetType());
  body.push_back(Assign(refreshed, overwrite));
  const auto refreshed_read = Transfer(refreshed);
  body.push_back(refreshed_read);

  const auto graph = la::AnalyzeLayout(Program({Function("versions", {a}, {}, body)}));
  const auto& source_facts = graph.tensors[TensorFor(graph, source)].storage;
  const auto& view = graph.tensors[TensorFor(graph, window)].storage;
  const auto& updated = graph.tensors[TensorFor(graph, expanded)].storage;
  assert(view.root == source_facts.root && view.window && view.row_bytes == 16);
  assert((view.offsets == std::array<int64_t, 2>{1, 2}));
  assert(Placement(graph, source, before) == Failure::None);
  assert(Placement(graph, window, window_read) == Failure::None);
  assert(Placement(graph, source, after) == Failure::Descriptor);
  assert(Placement(graph, expanded, expanded_read) == Failure::Uninitialized);
  assert(Placement(graph, uninitialized, too_early) == Failure::Uninitialized);
  assert(Placement(graph, assembled, after_partial_write) == Failure::Uninitialized);
  assert(Placement(graph, target, stale_producer) == Failure::Data);
  assert(Placement(graph, stale, stale_read) == Failure::Uninitialized);
  assert(Placement(graph, refreshed, refreshed_read) == Failure::Uninitialized);
  const auto current = [&](const ir::VarPtr& value, const ir::StmtPtr& reader) {
    const auto& use = graph.sites[SiteFor(graph, reader)].uses.front();
    return use.HasCurrentInitialization(graph.tensors[TensorFor(graph, value)].storage.versions);
  };
  assert(current(source, before) && current(window, window_read));
  assert(!current(source, after) && !current(expanded, expanded_read));
  assert(!current(assembled, after_partial_write) && !current(refreshed, refreshed_read));
  assert(updated.versions.data == source_facts.versions.data);
  assert(updated.versions.descriptor == SiteFor(graph, refine));
  assert(graph.sites[SiteFor(graph, after)].uses[0].observed.descriptor == SiteFor(graph, refine));
  assert(ir::ValidExtentsEqual(updated.initialized, {Extent(2), Extent(8)}));
}

void TestPaddingAliasPublication() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto input = Variable("input", TileGeometry({Extent(16), Extent(16)}, {Extent(8), Extent(16)}));
  const auto pad = registry.Create("tile.fillpad", {input}, {{"pad_value", ir::PadValue::zero}}, kSpan);
  const auto fresh = Variable("fresh", pad->GetType());
  const auto write = Assign(fresh, pad);
  const auto expose = registry.Create("tile.set_validshape", {fresh, Extent(16), Extent(16)}, {}, kSpan);
  const auto alias = Variable("alias", expose->GetType());
  const auto expose_full = Assign(alias, expose);
  const auto observe = Transfer(alias);
  enum class Control { Defined, MissingProducerEvidence, DescriptorMutation, PartialWrite };
  for (const auto control : {Control::Defined, Control::MissingProducerEvidence, Control::DescriptorMutation,
                             Control::PartialWrite}) {
    std::vector<ir::StmtPtr> body{write};
    if (control == Control::DescriptorMutation) {
      const auto mutate = registry.Create("tile.set_validshape", {fresh, Extent(8), Extent(16)}, {}, kSpan);
      body.push_back(std::make_shared<ir::EvalStmt>(mutate, kSpan));
    } else if (control == Control::PartialWrite) {
      const auto offset =
          std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(0), Extent(0)}, kSpan);
      const auto mutate = registry.Create("tile.assemble", {fresh, input, offset}, {}, kSpan);
      body.push_back(Assign(Variable("partial", mutate->GetType()), mutate));
    }
    body.push_back(expose_full);
    body.push_back(observe);
    const auto graph = la::AnalyzeLayout(Program({Function("padding", {input}, {}, body)}));
    const auto fresh_id = TensorFor(graph, fresh);
    const auto alias_id = TensorFor(graph, alias);
    const auto pad_site = SiteFor(graph, write);
    la::LayoutOperationEvidence evidence(graph);
    evidence.Begin(0);
    assert(graph.tensors[fresh_id].storage.full_padding);
    assert(!evidence.PublishPadding(fresh_id) && !evidence.Readable(fresh_id));
    if (control != Control::MissingProducerEvidence) {
      std::optional<la::TensorId> output;
      const auto facts = evidence.ForCall(pad_site, pad, output);
      const pypto::backend::layout::OrdinaryEvidence defining{
          {16 * 16 * 2}, pypto::backend::layout::kNoExtraWorkspace, true};
      assert(output == fresh_id && evidence.Publish(pad_site, fresh_id, facts, defining, true));
      assert(!evidence.PublishPadding(fresh_id));
    }
    assert(evidence.PublishPadding(alias_id) == (control == Control::Defined));
    std::optional<la::TensorId> output;
    const auto consumer = SiteFor(graph, observe);
    const auto facts = evidence.ForCall(consumer, ir::As<ir::Call>(graph.sites[consumer].invocation), output);
    assert((facts.inputs.front().initialization == pypto::backend::layout::OperandInitialization::Defined) ==
           (control == Control::Defined));
  }
}

void TestWritesAndConflictingPins() {
  using Failure = la::PlacementFailure;
  const auto tile = Tile();
  const auto a = Variable("a", tile);
  const auto base = Variable("slot_base", ir::GetPtrType());
  const auto at_slot = [&](int64_t slot) {
    return std::make_shared<ir::MemRef>(base, 0, 0, kSpan, true, 2, Extent(slot));
  };
  const auto first_slot = at_slot(0);
  const auto other_slot = at_slot(1);
  std::vector<ir::StmtPtr> body;
  const auto x = Multiply(a, body, first_slot);
  const auto y = Multiply(a, body, other_slot);
  const auto conflicting = Variable("bad_alias", y->GetType());
  body.push_back(Assign(conflicting, x));
  const auto conflicting_read = Transfer(conflicting);
  body.push_back(conflicting_read);

  const auto indices = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(0), Extent(0)}, kSpan);
  const auto scalar = std::make_shared<ir::ConstFloat>(1.0, DataType::FP16, kSpan);
  // The registered operand effect writes slot 1. Its separately declared
  // result may also write slot 0, even without full-result access evidence.
  const auto result = Variable("written", x->GetType());
  body.push_back(Assign(result, Builtin("tile.write", result->GetType(), {y, indices, scalar})));
  const auto old_read = Transfer(x);
  body.push_back(old_read);

  const auto fresh = Multiply(a, body);
  const auto refine =
      ir::OpRegistry::GetInstance().Create("tile.set_validshape", {fresh, Extent(2), Extent(8)}, kSpan);
  body.push_back(std::make_shared<ir::EvalStmt>(refine, kSpan));
  const auto after_refine = Transfer(fresh);
  body.push_back(after_refine);

  const auto graph = la::AnalyzeLayout(Program({Function("writeback", {a}, {}, body)}));
  assert(Placement(graph, conflicting, conflicting_read) == Failure::UnknownStorage);
  assert(graph.tensors[TensorFor(graph, conflicting)].storage.initialized.empty());
  assert(Placement(graph, x, old_read) == Failure::Data);
  assert(Placement(graph, fresh, after_refine) == Failure::Descriptor);
}

void TestOpaqueEffectsAreLocal() {
  using Failure = la::PlacementFailure;
  const auto tile = Tile();
  const auto a = Variable("a", tile);
  const auto callee = std::make_shared<ir::GlobalVar>("tile.slice");
  const auto observer_param = Variable("p", tile);
  const auto worker = Function("tile.slice", {observer_param}, {tile}, {Return({observer_param})});
  const auto declaration = std::make_shared<ir::Function>("declaration", std::vector{observer_param},
                                                          std::vector{ir::ParamDirection::In},
                                                          std::vector<ir::TypePtr>{tile}, nullptr, kSpan);
  for (bool asynchronous : {false, true}) {
    std::vector<ir::StmtPtr> body;
    const auto x = Multiply(a, body);
    const auto first = Transfer(x);
    body.push_back(first);
    ir::StmtPtr effect;
    if (asynchronous) {
      const auto task = std::make_shared<ir::ScalarType>(DataType::TASK_ID);
      const auto result = std::make_shared<ir::TupleType>(std::vector<ir::TypePtr>{tile, task});
      const auto submit = std::make_shared<ir::Submit>(callee, std::vector<ir::ExprPtr>{x},
                                                       std::vector<ir::ExprPtr>{}, result, kSpan);
      effect = std::make_shared<ir::RuntimeScopeStmt>(true, "tasks",
                                                      Seq({Assign(Variable("task", result), submit)}), kSpan);
    } else {
      const auto shadowed = std::make_shared<ir::Call>(callee, std::vector<ir::ExprPtr>{x}, tile, kSpan);
      effect = Assign(Variable("user_slice", tile), shadowed);
    }
    body.push_back(effect);
    const auto affected = Transfer(x);
    body.push_back(affected);
    const auto y = Multiply(a, body);
    const auto unrelated = Transfer(y);
    body.push_back(unrelated);

    // The first opaque operation only sees a fresh local root. Passing the
    // unbound input itself to the opaque callee can invalidate that premise.
    const auto expose = std::make_shared<ir::Call>(callee, std::vector<ir::ExprPtr>{a}, tile, kSpan);
    body.push_back(Assign(Variable("exposed", tile), expose));
    const auto z = Multiply(a, body);
    const auto after_exposure = Transfer(z);
    body.push_back(after_exposure);

    const auto graph = la::AnalyzeLayout(Program({Function("caller", {a}, {}, body), worker, declaration}));
    assert(Placement(graph, x, first) == Failure::None);
    assert(Placement(graph, x, affected) == Failure::Opaque);
    assert(Placement(graph, y, unrelated) == Failure::None);
    assert(Placement(graph, z, after_exposure) == Failure::Uninitialized);
  }
}

void TestUnboundInOutWrite() {
  const auto tile = Tile();
  const auto input = Variable("inout", tile);
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto shape = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(4), Extent(8)}, kSpan);
  const auto create = registry.Create(
      "tile.create", {shape}, {{"target_memory", ir::MemorySpace::Vec}, {"dtype", DataType::FP16}}, kSpan);
  const auto scratch = Variable("scratch", create->GetType());
  const auto offsets = std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(0), Extent(0)}, kSpan);
  const auto assemble = registry.Create("tile.assemble", {input, scratch, offsets}, kSpan);
  std::vector<ir::StmtPtr> body{Assign(scratch, create),
                                Assign(Variable("written", assemble->GetType()), assemble)};
  const auto stale = Multiply(input, body);
  const auto read = Transfer(stale);
  body.push_back(read);
  const auto function =
      std::make_shared<ir::Function>("external", std::vector{input}, std::vector{ir::ParamDirection::InOut},
                                     std::vector<ir::TypePtr>{}, Seq(body), kSpan);
  const auto graph = la::AnalyzeLayout(Program({function}));
  assert(Placement(graph, stale, read) == la::PlacementFailure::Uninitialized);
}

void TestDynamicStoreEffectsAndContextOffsets() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto gm_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 32}, DataType::FP16, std::nullopt);
  const auto input = Variable("input", gm_type);
  const auto output = Variable("output", gm_type);
  const auto shape =
      std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(16), Extent(32)}, kSpan);
  for (const auto* name : {"tile.get_block_idx", "tile.get_block_num", "tile.get_subblock_idx"}) {
    const auto query = registry.Create(name, {}, kSpan);
    const auto row = Variable("row", query->GetType());
    const auto offset =
        std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{row, Extent(0)}, kSpan);
    const auto get_row = Assign(row, query);
    const auto load = registry.Create("tile.load", {input, offset, shape, shape},
                                      {{"target_memory", ir::MemorySpace::Vec}}, kSpan);
    const auto tile = Variable("tile", load->GetType());
    const auto read = Assign(tile, load);
    for (const auto atomic : {ir::AtomicType::kNone, ir::AtomicType::kAdd}) {
      const auto call = registry.Create("tile.store", {tile, offset, output},
                                        {{"atomic", static_cast<int>(atomic)}}, kSpan);
      const auto write = std::make_shared<ir::EvalStmt>(call, kSpan);
      auto fn = std::make_shared<ir::Function>(
          "windows", std::vector{input, output}, std::vector{ir::ParamDirection::In, ir::ParamDirection::Out},
          std::vector<ir::TypePtr>{}, Seq({get_row, read, write}), kSpan);
      const auto graph = la::AnalyzeLayoutFunction(fn);
      const auto& context = graph.sites[SiteFor(graph, get_row)];
      const auto& loaded = graph.sites[SiteFor(graph, read)];
      const auto& stored = graph.sites[SiteFor(graph, write)];
      const bool overwrite = atomic == ir::AtomicType::kNone;
      assert(context.results.empty() && !context.access && registry.GetEntry(name).GetCoreAffinity());
      assert(loaded.load && !loaded.load->independently_bounded && loaded.retained_load == overwrite);
      assert(std::any_of(loaded.uses.begin(), loaded.uses.end(), [&](const auto& use) {
        return use.operand == row && use.slot == 1 && use.kind == la::UseKind::Metadata &&
               use.effect == la::OperandEffect::None;
      }));
      assert(!stored.access && stored.store_operands.has_value() == overwrite);
      assert(std::any_of(stored.uses.begin(), stored.uses.end(), [&](const auto& use) {
        return use.operand == output && use.slot == 2 &&
               use.effect == (overwrite ? la::OperandEffect::Write : la::OperandEffect::ReadWrite);
      }));
      assert(graph.tensors[TensorFor(graph, tile)].storage.initialized.empty() != overwrite);
    }
  }
}

void TestIndexingDoesNotGrantStorage() {
  constexpr auto name = "test.indexing_without_effects";
  auto& registry = ir::OpRegistry::GetInstance();
  registry.Register(name)
      .set_op_category("Test")
      .set_description("Recognizable transpose indexing with unclassified effects")
      .add_argument("data", "Tile")
      .add_argument("axis1", "First axis")
      .add_argument("axis2", "Second axis")
      .f_deduce_type([](const auto& args, const auto&) { return args[0]->GetType(); })
      .set_logical_access(ir::AxisSwapAccess{});
  const auto input = Variable("input", Tile());
  std::vector<ir::StmtPtr> body;
  const auto source = Multiply(input, body);
  const auto result = Variable("result", TileGeometry({Extent(8), Extent(4)}));
  const auto swap = Assign(result, Builtin(name, result->GetType(), {source, Extent(0), Extent(1)}));
  const auto read = Transfer(source);
  body.push_back(swap);
  body.push_back(read);
  const auto graph = la::AnalyzeLayoutFunction(Function("indexing_only", {input}, {}, body));
  const auto site = SiteFor(graph, swap);
  const auto& storage = graph.tensors[TensorFor(graph, result)].storage;
  assert(graph.sites[site].access && !graph.sites[site].result_defines_valid);
  assert(graph.sites[site].uses.front().effect == la::OperandEffect::Unknown);
  assert(!storage.root && !storage.fresh && storage.initialized.empty());
  assert(Placement(graph, source, read) == la::PlacementFailure::Opaque);
}

void TestOriginWritesAndEmptyAllocations() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto pair = [](int rows, int columns) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(rows), Extent(columns)}, kSpan);
  };
  const auto patch = Variable("patch", TileGeometry({Extent(2), Extent(4)}));
  for (const auto offset : {0, 1}) {
    const auto create = registry.Create("tile.create", {pair(4, 8)},
                                       {{"target_memory", ir::MemorySpace::Vec}, {"dtype", DataType::FP16}}, kSpan);
    const auto empty = Variable("empty", create->GetType());
    const auto assemble = registry.Create("tile.assemble", {empty, patch, pair(offset, 0)}, kSpan);
    const auto result = Variable("assembled", assemble->GetType());
    const auto assemble_stmt = Assign(result, assemble);
    const auto inside = registry.Create("tile.slice", {result, pair(1, 2), pair(0, 0)}, kSpan);
    const auto outside = registry.Create("tile.slice", {result, pair(3, 2), pair(0, 0)}, kSpan);
    const auto valid = Variable("inside", inside->GetType());
    const auto invalid = Variable("outside", outside->GetType());
    const auto graph = la::AnalyzeLayoutFunction(Function(
        "origin", {patch}, {}, {Assign(empty, create), assemble_stmt, Assign(valid, inside), Assign(invalid, outside)}));
    const auto& before = graph.tensors[TensorFor(graph, empty)].storage;
    const auto& updated = graph.tensors[TensorFor(graph, result)].storage;
    const auto& bounded = graph.tensors[TensorFor(graph, valid)].storage;
    const auto& wider = graph.tensors[TensorFor(graph, invalid)].storage;
    assert(before.fresh && before.initialized.empty() && !before.versions.data);
    assert(updated.root == before.root && updated.versions.data == SiteFor(graph, assemble_stmt));
    if (offset == 0) {
      assert(ir::ValidExtentsEqual(updated.initialized, {Extent(2), Extent(4)}));
      assert(ir::ValidExtentsEqual(bounded.initialized, {Extent(1), Extent(2)}));
    } else {
      assert(updated.initialized.empty() && bounded.initialized.empty());
    }
    assert(wider.initialized.empty());
  }
}

std::map<std::string, std::string> CheckFixedTupleEffects() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto shape = std::make_shared<ir::MakeTuple>(
      std::vector<ir::ExprPtr>{Extent(16), Extent(64)}, kSpan);
  const auto input = Variable("src", TileGeometry({Extent(16), Extent(64)}));
  const auto create = registry.Create("tile.create", {shape},
                                     {{"target_memory", ir::MemorySpace::Vec}, {"dtype", DataType::FP16}}, kSpan);
  const auto first_tmp = Variable("first_tmp", create->GetType());
  const auto second_tmp = Variable("second_tmp", create->GetType());
  const auto scalar = std::make_shared<ir::ConstFloat>(0.0, DataType::FP16, kSpan);
  const auto gather = registry.Create("tile.gather_compare", {input, scalar, first_tmp},
                                      {{"cmp_mode", 0}, {"out_cols", 64}}, kSpan);
  const auto raw = registry.Create("tile.tquant_mx_raw", {input, first_tmp, second_tmp},
                                   {{"group_axis", 1}, {"dtype", DataType::FP4E2M1X2}}, kSpan);
  const auto public_input = Variable("public_src", TileGeometry({Extent(64), Extent(128)}));
  const auto raw_axis0 = registry.Create("tile.tquant_mx_raw", {public_input, first_tmp, second_tmp},
                                         {{"group_axis", 0}, {"dtype", DataType::FP4E2M1X2}}, kSpan);
  const auto public_axis0 = registry.Create("tile.tquant_mx", {public_input},
                                            {{"group_axis", 0}, {"dtype", DataType::FP4E2M1X2}}, kSpan);
  const auto public_axis1 = registry.Create("tile.tquant_mx", {public_input},
                                            {{"group_axis", 1}, {"dtype", DataType::FP4E2M1X2}}, kSpan);
  for (const auto& call : {gather, raw, raw_axis0, public_axis0, public_axis1}) {
    const auto results = Variable("results", call->GetType());
    const auto types = ir::As<ir::TupleType>(results->GetType());
    const auto invoke = Assign(results, call);
    const auto left = std::make_shared<ir::TupleGetItemExpr>(results, 0, kSpan);
    const auto right = std::make_shared<ir::TupleGetItemExpr>(results, 1, kSpan);
    const auto ret = Return({left, right});
    std::vector<ir::StmtPtr> body{Assign(first_tmp, create), Assign(second_tmp, create)};
    const auto independent = Multiply(input, body);
    body.push_back(invoke);
    const auto neighbor = Transfer(independent);
    body.push_back(neighbor);
    body.push_back(ret);
    const auto graph = la::AnalyzeLayoutFunction(Function("tuple_effects", {input, public_input}, types->types_, body));
    const auto site_id = SiteFor(graph, invoke);
    const auto& site = graph.sites[site_id];
    assert(graph.IsFixed(site_id) && site.results.size() == 2);
    assert(!site.access && !site.result_defines_valid);
    assert(site.uses[0].effect == la::OperandEffect::Read);
    if (call == public_axis0 || call == public_axis1) {
      const auto data = ir::As<ir::TileType>(types->types_[0]);
      const auto scale = ir::As<ir::TileType>(types->types_[1]);
      const bool transposed = call == public_axis0;
      assert(ir::ValidExtentsEqual(data->shape_, {Extent(transposed ? 128 : 64), Extent(transposed ? 32 : 64)}));
      assert(ir::ValidExtentsEqual(scale->shape_, {Extent(transposed ? 4 : 64),
                                                   Extent(transposed ? 64 : 4)}));
    }
    if (call == raw_axis0) {
      const auto data = ir::As<ir::TileType>(types->types_[0]);
      const auto exp = ir::As<ir::TileType>(types->types_[1]);
      assert(ir::ValidExtentsEqual(data->shape_, {Extent(64), Extent(64)}) &&
             ir::ValidExtentsEqual(exp->shape_, {Extent(2), Extent(128)}));
    }
    for (size_t field = 0; field < site.results.size(); ++field) {
      const auto id = TensorFor(graph, results, {field});
      assert(site.results[field] == id && !graph.tensors[id].storage.root);
      assert(graph.tensors[id].users.size() == 1);
    }
    assert(std::count_if(site.uses.begin(), site.uses.end(), [](const auto& use) {
             return use.workspace && use.effect == la::OperandEffect::Write && !use.initialized;
           }) == (call == gather ? 1 : (call == raw || call == raw_axis0 ? 2 : 0)));
    assert(Placement(graph, independent, neighbor) == la::PlacementFailure::None);

    // A live field cannot establish storage or contents for its unobserved
    // sibling. The independently defined neighbor still has its own proof.
    body.back() = Return({right});
    const auto one_field =
        la::AnalyzeLayoutFunction(Function("one_field", {input, public_input}, {right->GetType()}, body));
    assert(one_field.tensors[TensorFor(one_field, results, {0})].users.empty());
    assert(one_field.tensors[TensorFor(one_field, results, {1})].users.size() == 1);
    assert(!one_field.tensors[TensorFor(one_field, results, {1})].storage.root);
    assert(Placement(one_field, independent, neighbor) == la::PlacementFailure::None);
  }
  return {{"tile.gather_compare", "fixed compaction outputs with one workspace"},
          {"tile.tquant_mx_raw", "fixed quantization outputs with two workspaces"},
          {"tile.tquant_mx", "coupled public results with axis-dependent orientation"}};
}

std::map<std::string, std::string> CheckFixedInvocations() {
  using Effect = la::OperandEffect;
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto dims = [](int rows, int cols) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(rows), Extent(cols)}, kSpan);
  };
  const auto tile = [](const char* name, int rows, int cols, DataType dtype = DataType::FP16,
                       ir::MemorySpace memory = ir::MemorySpace::Vec) {
    return Variable(name, TileGeometry({Extent(rows), Extent(cols)}, {}, memory, false, dtype));
  };
  const auto matrix = tile("matrix", 16, 32);
  const auto small = tile("small", 4, 32);
  const auto left = tile("left", 16, 32, DataType::FP16, ir::MemorySpace::Left);
  const auto mat = tile("mat", 32, 32, DataType::FP16, ir::MemorySpace::Mat);
  const auto indices = tile("indices", 4, 32, DataType::INT32);
  const auto rows = tile("rows", 1, 4, DataType::INT32);
  const auto scatter_indices = tile("scatter_indices", 4, 32, DataType::INT16);
  const auto bytes = tile("byte_offsets", 4, 8, DataType::UINT32);
  const auto half = tile("half", 16, 16);
  const auto gm = Variable("gm", std::make_shared<ir::TensorType>(std::vector<int64_t>{32, 32},
                                                                  DataType::FP16, std::nullopt));
  const auto gm_index = Variable(
      "gm_index", std::make_shared<ir::TensorType>(std::vector<int64_t>{16, 32}, DataType::INT32, std::nullopt));
  const auto gm_scratch = Variable("gm_scratch", gm->GetType());
  const auto i32 = std::make_shared<ir::ConstInt>(0, DataType::INT32, kSpan);
  const auto scalar = std::make_shared<ir::ConstFloat>(0.0, DataType::FP16, kSpan);
  const auto offset = dims(0, 0);
  const auto mask = std::vector<std::pair<std::string, std::any>>{{"mask_pattern", 1}};

  enum class Result { NonTile, Pinned, FreshUnproved, FreshValid, Alias, AliasValid };
  struct Contract {
    ir::CallPtr call;
    std::vector<std::pair<size_t, Effect>> effects;
    Result result;
    const char* disposition;
  };
  const std::vector<Contract> contracts{
      {registry.Create("tile.get_block_idx", {}, kSpan), {}, Result::NonTile, "context query"},
      {registry.Create("tile.get_block_num", {}, kSpan), {}, Result::NonTile, "context query"},
      {registry.Create("tile.get_subblock_idx", {}, kSpan), {}, Result::NonTile, "context query"},
      {registry.Create("tile.alloc", {Extent(static_cast<int>(ir::MemorySpace::Vec)), Extent(1024)}, kSpan),
       {}, Result::NonTile, "pointer allocation"},
      {registry.Create("tile.create", {dims(16, 32)},
                       {{"target_memory", ir::MemorySpace::Vec}, {"dtype", DataType::FP16}}, kSpan),
       {}, Result::FreshUnproved, "allocation without initialization"},
      {registry.Create("tile.ci", {i32, dims(1, 32)}, {{"dtype", DataType::INT32}}, kSpan),
       {}, Result::FreshValid, "position-dependent writer without an explicit workspace"},
      {registry.Create("tile.full", {dims(16, 32), scalar}, {{"dtype", DataType::FP16}}, kSpan),
       {}, Result::FreshValid, "constant writer"},
      {registry.Create("tile.expands", {matrix, scalar}, kSpan),
       {{0, Effect::None}}, Result::FreshUnproved, "shape-only target; no native emitter"},
      {registry.Create("tile.random", {i32, i32, i32, i32, i32, i32, dims(16, 32), dims(8, 32)},
                       {{"dtype", DataType::INT32}}, kSpan),
       {}, Result::FreshValid, "position-dependent writer restricted to valid shape"},
      {registry.Create("tile.tri", {i32, dims(16, 32), dims(8, 32)}, {{"dtype", DataType::FP16}}, kSpan),
       {}, Result::FreshValid, "position-dependent writer restricted to valid shape"},
      {registry.Create("tile.slice", {matrix, dims(8, 16), dims(1, 2)}, kSpan),
       {{0, Effect::None}}, Result::AliasValid, "bounded subview"},
      {registry.Create("tile.reshape", {matrix, dims(8, 64)}, kSpan),
       {{0, Effect::None}}, Result::AliasValid, "equal flat byte range"},
      {registry.Create("tile.reinterpret_view", {matrix}, {{"dtype", DataType::INT32}}, kSpan),
       {{0, Effect::None}}, Result::AliasValid, "equal flat byte range"},
      {registry.Create("tile.set_validshape", {matrix, Extent(8), Extent(32)}, kSpan),
       {{0, Effect::DescriptorWrite}}, Result::AliasValid, "descriptor update"},
      {registry.Create("tile.transpose_view", {matrix}, kSpan),
       {{0, Effect::None}}, Result::AliasValid, "transposed address mapping"},
      {registry.Create("tile.assemble", {matrix, small, offset}, kSpan),
       {{0, Effect::ReadWrite}, {1, Effect::Read}}, Result::Alias, "partial destination update"},
      {registry.Create("tile.concat", {matrix, matrix}, kSpan),
       {{0, Effect::Read}, {1, Effect::Read}}, Result::FreshValid, "ordered contiguous result"},
      {registry.Create("tile.extract", {mat, Extent(0), Extent(0), dims(16, 32)},
                       {{"target_memory", ir::MemorySpace::Left}}, kSpan),
       {{0, Effect::Read}}, Result::FreshValid, "independent extraction"},
      {registry.Create("tile.extract_into", {left, mat, Extent(0), Extent(0)}, kSpan),
       {{0, Effect::Write}, {1, Effect::Read}}, Result::Alias, "write-only destination"},
      {registry.Create("tile.gather_row", {matrix, gm, offset, offset, dims(4, 32)}, kSpan),
       {{0, Effect::ReadWrite}, {1, Effect::Read}}, Result::Alias, "GM window into destination rectangle"},
      {registry.Create("tile.fillpad", {matrix}, {{"pad_value", ir::PadValue::zero}}, kSpan),
       {{0, Effect::Read}}, Result::FreshValid, "copy and pad into fresh allocation"},
      {registry.Create("tile.fillpad_expand", {matrix, dims(16, 64)}, {{"pad_value", ir::PadValue::zero}},
                       kSpan),
       {{0, Effect::Read}}, Result::FreshValid, "copy and pad with a larger pitch"},
      {registry.Create("tile.fillpad_inplace", {matrix}, {{"pad_value", ir::PadValue::zero}}, kSpan),
       {{0, Effect::ReadWrite}}, Result::Alias, "write padding into existing allocation"},
      {registry.Create("tile.gather", {matrix, indices, indices}, kSpan),
       {{0, Effect::Read}, {1, Effect::Read}, {2, Effect::Write}}, Result::FreshUnproved,
       "element-indexed read with explicit workspace"},
      {registry.Create("tile.gatherb", {matrix, bytes}, kSpan),
       {{0, Effect::Read}, {1, Effect::Read}}, Result::FreshUnproved, "byte-indexed block read"},
      {registry.Create("tile.gather_mask", {matrix}, mask, kSpan),
       {{0, Effect::Read}}, Result::FreshUnproved, "ordered lane selection"},
      {registry.Create("tile.mgather", {gm, rows}, kSpan),
       {{0, Effect::Read}, {1, Effect::Read}}, Result::FreshUnproved, "indirect GM read"},
      {registry.Create("tile.mgather", {gm, gm_index, gm_scratch},
                       {{"target_memory", ir::MemorySpace::Mat},
                        {"coalesce", static_cast<int>(ir::MgatherCoalesceMode::kElem)}}, kSpan),
       {{0, Effect::Read}, {1, Effect::Read}, {2, Effect::Write}}, Result::FreshUnproved, "indirect GM read"},
      {registry.Create("tile.mscatter", {small, indices, gm}, kSpan),
       {{0, Effect::Read}, {1, Effect::Read}, {2, Effect::Write}}, Result::NonTile, "indirect GM write"},
      {registry.Create("tile.read", {matrix, offset}, kSpan),
       {{0, Effect::Read}}, Result::NonTile, "coordinate read"},
      {registry.Create("tile.scatter", {matrix, small, scatter_indices}, kSpan),
       {{0, Effect::ReadWrite}, {1, Effect::Read}, {2, Effect::Read}}, Result::Alias,
       "flattened-index update"},
      {registry.Create("tile.scatter_mask", {matrix, half}, mask, kSpan),
       {{0, Effect::ReadWrite}, {1, Effect::Read}}, Result::Alias, "lane-selected update"},
      {registry.Create("tile.scatter_update", {matrix, rows, small}, kSpan),
       {{0, Effect::ReadWrite}, {1, Effect::Read}, {2, Effect::Read}}, Result::Alias,
       "row update before indexed-write legalization"},
      {registry.Create("tile.write", {matrix, offset, scalar}, kSpan),
       {{0, Effect::ReadWrite}}, Result::Pinned, "coordinate update of the original operand"},
  };

  std::map<std::string, std::string> checked;
  for (const auto& test : contracts) {
    const auto result = Variable("result", test.call->GetType());
    const auto invoke = Assign(result, test.call);
    const auto graph = la::AnalyzeLayoutFunction(
        Function("fixed", {matrix, small, left, mat, indices, rows, scatter_indices, bytes, half, gm, gm_index, gm_scratch},
                 {}, {invoke}));
    const auto id = SiteFor(graph, invoke);
    const auto& site = graph.sites[id];
    assert(graph.IsFixed(id) && !site.access);
    const auto [disposition, inserted] = checked.emplace(test.call->op_->name_, test.disposition);
    assert(inserted || disposition->second == test.disposition);
    for (const auto [slot, effect] : test.effects) {
      const auto use = std::find_if(site.uses.begin(), site.uses.end(), [&](const auto& occurrence) {
        return occurrence.slot == slot && occurrence.operand == test.call->args_[slot];
      });
      assert(use != site.uses.end() && use->fixed && use->effect == effect);
    }
    if (test.result == Result::NonTile) {
      assert(site.results.empty());
    } else {
      assert(site.results.size() == 1);
      const auto& result_storage = graph.tensors[site.results.front()].storage;
      const bool aliases = test.result == Result::Alias || test.result == Result::AliasValid;
      assert(result_storage.alias_of.has_value() == aliases);
      const bool valid = test.result == Result::FreshValid || test.result == Result::AliasValid;
      assert(!result_storage.initialized.empty() == valid);
      const bool fresh = test.result == Result::FreshValid || test.result == Result::FreshUnproved;
      assert(result_storage.fresh == fresh);
      if (fresh) assert(result_storage.root == result);
    }
  }
  return checked;
}

// Reviewed dispositions for public Tile names lacking an access contract.
// This inventory belongs to the audit. Compiler behavior uses registry and call facts.
void TestFixedProducerAccesses() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto pair = [](int64_t rows, int64_t columns) {
    return std::make_shared<ir::MakeTuple>(std::vector{Extent(rows), Extent(columns)}, kSpan);
  };
  for (const int64_t rows : {16, 32}) {
    constexpr auto vec = ir::MemorySpace::Vec;
    ir::TensorView dn;
    dn.layout = ir::TensorLayout::DN;
    dn.stride = {Extent(1), Extent(rows * 2)};
    const auto gm =
        Variable("gm", std::make_shared<ir::TensorType>(std::vector{Extent(rows * 2), Extent(128)},
                                                        DataType::FP16, std::nullopt, dn));
    const auto load = registry.Create("tile.load", {gm, pair(rows, 0), pair(rows, 128), pair(rows, 128)},
                                      {{"target_memory", vec}, {"cache", 0}}, kSpan);
    const auto input = Variable("input", load->GetType());
    const auto read = Assign(input, load);
    const auto tmp = registry.Create("tile.create", {pair(rows, 128)},
                                     {{"target_memory", vec}, {"dtype", DataType::FP16}}, kSpan);
    const auto scratch = Variable("scratch", tmp->GetType());
    const auto reduce = registry.Create("tile.row_sum", {input, scratch}, kSpan);
    const auto sum = Variable("sum", reduce->GetType());
    const auto reduction = Assign(sum, reduce);
    const auto left = Variable("left", TileGeometry({Extent(rows), Extent(128)}, {}, ir::MemorySpace::Left));
    const auto right = Variable("right", TileGeometry({Extent(128), Extent(64)}, {}, ir::MemorySpace::Right));
    const auto mm = registry.Create("tile.matmul", {left, right}, kSpan);
    const auto acc = Variable("acc", mm->GetType());
    const auto matmul = Assign(acc, mm);
    const auto program =
        Program({Function("fixed", {gm, left, right}, {}, {read, Assign(scratch, tmp), reduction, matmul})});
    const auto graph = la::AnalyzeLayout(program);
    const auto& load_site = graph.sites[SiteFor(graph, read)];
    const auto* window = std::get_if<ir::LoadSiteAccess>(&*load_site.access);
    assert(window && window->source_slot == 0 && window->source == gm &&
           window->layout == ir::TensorLayout::DN);
    assert(window->cache == 0 && !window->clamp && window->independently_bounded);
    assert(ir::IsConstValue(window->offsets[0], rows) && ir::IsConstValue(window->strides[1], rows * 2));
    assert(window->destination_space == vec &&
           window->destination_layout.blayout == ir::TileLayout::row_major);
    assert(ir::ValidExtentsEqual(window->shape, window->valid) &&
           !ir::ReadsDataArgument(*load_site.access, 0));
    assert(ir::ValidExtentsEqual(graph.tensors[TensorFor(graph, input)].storage.initialized, window->valid));

    const auto& reduction_site = graph.sites[SiteFor(graph, reduction)];
    const auto* row_sum = std::get_if<ir::ReductionSiteAccess>(&*reduction_site.access);
    assert(row_sum && row_sum->axis == 1 && row_sum->input == 0 && row_sum->scratch == 1);
    assert(ir::ReadsDataArgument(*reduction_site.access, 0) &&
           !ir::ReadsDataArgument(*reduction_site.access, 1));
    assert(reduction_site.uses.size() == 2 && !reduction_site.uses[0].workspace &&
           reduction_site.uses[0].initialized && reduction_site.uses[1].workspace &&
           reduction_site.uses[1].fixed && !reduction_site.uses[1].initialized);
    assert(reduction_site.uses[1].observed.data == SiteFor(graph, reduction));
    assert(reduction_site.uses[0].forbids_output_alias && reduction_site.uses[1].forbids_output_alias);
    const auto& reduced = graph.tensors[TensorFor(graph, sum)].storage;
    assert(reduced.fresh && !reduced.alias_of &&
           ir::ValidExtentsEqual(reduced.initialized, {Extent(rows), Extent(1)}));

    const auto& contraction_site = graph.sites[SiteFor(graph, matmul)];
    const auto* product = std::get_if<ir::ContractionSiteAccess>(&*contraction_site.access);
    assert(product && product->left == 0 && product->right == 1 &&
           (product->axes == std::array<size_t, 2>{1, 0}) && ir::IsConstValue(product->extent, 128));
    assert(ir::ReadsDataArgument(*contraction_site.access, 0) &&
           ir::ReadsDataArgument(*contraction_site.access, 1));
    assert(contraction_site.uses[0].operand == left && contraction_site.uses[1].operand == right);
    assert(ir::ValidExtentsEqual(graph.tensors[TensorFor(graph, acc)].storage.initialized,
                                 {Extent(rows), Extent(64)}));

    // The same bounds are valid for the Out argument, but do not establish
    // initialized GM bytes. Access recognition must never bypass version/entry proofs.
    auto out_function = ir::MutableCopy(program->GetFunction("fixed"));
    out_function->param_directions_[0] = ir::ParamDirection::Out;
    const auto out_graph = la::AnalyzeLayoutFunction(out_function);
    assert(out_graph.sites[SiteFor(out_graph, read)].access);
    assert(out_graph.tensors[TensorFor(out_graph, input)].storage.initialized.empty());
    assert(out_graph.tensors[TensorFor(out_graph, sum)].storage.initialized.empty());

    const auto too_small = Variable("undersized", TileGeometry({Extent(rows), Extent(64)}));
    const auto& sum_entry = registry.GetEntry("tile.row_sum");
    ir::AccessFailure failure;
    const auto invalid_sum = Builtin("tile.row_sum", sum->GetType(), {input, too_small});
    assert(!ir::ResolveSiteAccess(sum_entry, *invalid_sum, ir::As<ir::TileType>(sum->GetType()), failure));
    assert(failure == ir::AccessFailure::IncompatibleCall);
    const auto wrong_k =
        Variable("wrong_k", TileGeometry({Extent(64), Extent(64)}, {}, ir::MemorySpace::Right));
    const auto invalid_mm = Builtin("tile.matmul", acc->GetType(), {left, wrong_k});
    const auto& matmul_entry = registry.GetEntry("tile.matmul");
    assert(!ir::ResolveSiteAccess(matmul_entry, *invalid_mm, ir::As<ir::TileType>(acc->GetType()), failure));
    assert(failure == ir::AccessFailure::IncompatibleCall);
  }
}

std::map<std::string, std::string> CheckFixedTransports() {
  using Effect = la::OperandEffect;
  using Space = ir::MemorySpace;
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto pair = [](int rows, int cols) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Extent(rows), Extent(cols)}, kSpan);
  };
  const auto tile = [](const char* name, DataType dtype, Space space) {
    return Variable(name, TileGeometry({Extent(32), Extent(64)}, {}, space, false, dtype));
  };
  const auto vec = tile("vec", DataType::FP32, Space::Vec);
  const auto acc = tile("acc", DataType::FP32, Space::Acc);
  const auto mat = tile("mat", DataType::FP32, Space::Mat);
  const auto mx = tile("mx_data", DataType::FP8E4M3FN, Space::Left);
  const auto address = Variable("reservation", std::make_shared<ir::ScalarType>(DataType::INT32));
  const auto lane = std::make_shared<ir::ConstInt>(1, DataType::INT64, kSpan);
  const auto scale_bind =
      registry.Create("tile.bind_scale_addr", {mx, pair(32, 2), pair(32, 2)},
                      {{"target_memory", Space::LeftScale}}, kSpan);
  const auto scale = Variable("scale", scale_bind->GetType());
  const auto typed_pop = [&](const char* name, const ir::TypePtr& type, std::vector<ir::ExprPtr> args,
                             int split) {
    const auto prototype = registry.Create(name, args, {{"split", split}, {"id", 2}}, kSpan);
    return std::make_shared<ir::Call>(prototype->op_, prototype->args_, prototype->kwargs_, prototype->attrs_,
                                     type, prototype->span_);
  };
  enum class Result { None, External, Alias };
  struct Contract {
    ir::CallPtr call;
    std::vector<Effect> effects;
    Result result;
    const char* reason;
  };
  const std::vector<Contract> checks{
      {registry.Create("tile.bind_reserved_mat", {address, pair(32, 64)}, {{"dtype", DataType::FP32}}, kSpan),
       {Effect::None}, Result::External, "descriptor over an existing reservation"},
      {scale_bind, {Effect::None}, Result::External, "descriptor at the paired payload address"},
      {registry.Create("tile.tget_scale_addr", {scale, mx}, kSpan),
       {Effect::Write, Effect::None}, Result::Alias, "rebind existing scale handle"},
      {registry.Create("tile.tpush_to_aiv_direct", {acc, vec, pair(0, 0)},
                       {{"split", 0}, {"aiv_subblockid", 1}}, kSpan),
       {Effect::Read, Effect::Write}, Result::None, "write the declared peer mailbox"},
      {registry.Create("tile.mark_remote_written", {vec}, kSpan),
       {Effect::Write}, Result::None, "external write synchronization marker"},
      {registry.Create("tile.tpush_to_aiv", {acc}, {{"split", 0}, {"id", 2}}, kSpan),
       {Effect::Read}, Result::None, "publish the original Cube payload"},
      {registry.Create("tile.tpush_to_aic", {vec, lane}, {{"split", 1}, {"id", 2}}, kSpan),
       {Effect::Read, Effect::None}, Result::None, "publish the original Vec payload and lane"},
      {typed_pop("tile.tpop_from_aic", vec->GetType(), {lane}, 1),
       {Effect::None}, Result::External, "borrow the received Vec slot"},
      {typed_pop("tile.tpop_from_aiv", mat->GetType(), {}, 0),
       {}, Result::External, "borrow the received Mat slot"},
  };
  std::map<std::string, std::string> fixed;
  for (const auto& test : checks) {
    const auto result = Variable("result", test.call->GetType());
    const ir::StmtPtr invoke = test.result == Result::None
                                   ? ir::StmtPtr(std::make_shared<ir::EvalStmt>(test.call, kSpan))
                                   : Assign(result, test.call);
    const auto graph = la::AnalyzeLayoutFunction(Function("protocol", {vec, acc, mx, scale, address}, {}, {invoke}));
    const auto id = SiteFor(graph, invoke);
    const auto& site = graph.sites[id];
    assert(graph.IsFixed(id) && !site.access && site.invocation == test.call);
    for (size_t slot = 0; slot < test.effects.size(); ++slot) {
      const auto use = std::find_if(site.uses.begin(), site.uses.end(), [&](const auto& occurrence) {
        return occurrence.slot == slot && occurrence.operand == test.call->args_[slot];
      });
      assert(use != site.uses.end() && use->effect == test.effects[slot] && use->fixed);
    }
    if (test.result == Result::None) {
      assert(site.results.empty());
    } else {
      assert(site.results.size() == 1);
      const auto& storage = graph.tensors[site.results.front()].storage;
      assert(!storage.root && !storage.fresh && storage.initialized.empty());
      if (test.result == Result::Alias) assert(storage.alias_of == TensorFor(graph, scale));
      else assert(!storage.alias_of);
    }
    assert(fixed.emplace(test.call->op_->name_, test.reason).second);
  }

  for (const auto split : {0, 1, 2}) {
    const auto shard = registry.Create("tile.aiv_shard", {acc}, {{"split", split}}, kSpan);
    const auto half = Variable("half", shard->GetType());
    const auto gather = registry.Create("tile.aic_gather", {half}, {{"split", split}}, kSpan);
    const auto whole = Variable("whole", gather->GetType());
    const auto shard_site = Assign(half, shard);
    const auto gather_site = Assign(whole, gather);
    const auto graph = la::AnalyzeLayoutFunction(Function("partition", {acc}, {}, {shard_site, gather_site}));
    const auto first = SiteFor(graph, shard_site);
    const auto second = SiteFor(graph, gather_site);
    const auto& source = graph.tensors[TensorFor(graph, half)];
    const auto& target = graph.tensors[TensorFor(graph, whole)];
    assert(source.descriptor->memory_space_ == Space::Vec && target.descriptor->memory_space_ == Space::Mat);
    assert(ir::ValidExtentsEqual(source.descriptor->shape_, {Extent(split == 1 ? 16 : 32),
                                                           Extent(split == 2 ? 32 : 64)}));
    assert(ir::ValidExtentsEqual(source.descriptor->shape_, ir::GetValidShape(source.descriptor)));
    assert(ir::ValidExtentsEqual(target.descriptor->shape_, {Extent(32), Extent(64)}));
    assert(graph.IsFixed(first) && graph.IsFixed(second) && !source.storage.fresh && !target.storage.fresh);
    assert(graph.sites[second].uses.front().tensor == TensorFor(graph, half));
  }
  fixed.emplace("tile.aiv_shard", "partition boundary lowered in mixed-kernel expansion");
  fixed.emplace("tile.aic_gather", "reassembly boundary lowered in mixed-kernel expansion");
  return fixed;
}

void CheckReductionRoles() {
  using Space = ir::MemorySpace;
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto source = Variable("data", TileGeometry({Extent(32), Extent(128)}));
  const auto workspace = Variable("scratch", source->GetType());
  struct Form {
    const char* name;
    size_t axis;
    bool scratch;
    DataType dtype;
  };
  const std::vector<Form> forms{
      {"tile.row_sum", 1, true, DataType::FP16},    {"tile.row_max", 1, true, DataType::FP16},
      {"tile.row_min", 1, true, DataType::FP16},    {"tile.row_prod", 1, true, DataType::FP16},
      {"tile.row_argmax", 1, true, DataType::INT32}, {"tile.row_argmin", 1, true, DataType::INT32},
      {"tile.col_sum", 0, false, DataType::FP16},   {"tile.col_sum", 0, true, DataType::FP16},
      {"tile.col_max", 0, false, DataType::FP16},    {"tile.col_min", 0, false, DataType::FP16},
      {"tile.col_prod", 0, false, DataType::FP16},   {"tile.col_argmax", 0, true, DataType::INT32},
      {"tile.col_argmin", 0, true, DataType::INT32},
  };
  for (const auto& form : forms) {
    std::vector<ir::ExprPtr> args{source};
    if (form.scratch) args.push_back(workspace);
    const auto call = registry.Create(form.name, args, kSpan);
    const auto result = Variable("reduced", call->GetType());
    const auto type = ir::As<ir::TileType>(call->GetType());
    const auto stmt = Assign(result, call);
    const auto graph = la::AnalyzeLayoutFunction(Function("reduce", {source, workspace}, {}, {stmt}));
    const auto& site = graph.sites[SiteFor(graph, stmt)];
    assert(site.access);
    const auto& reduction = std::get<ir::ReductionSiteAccess>(*site.access);
    const std::optional<size_t> scratch = form.scratch ? std::optional<size_t>{1} : std::nullopt;
    assert(reduction.input == 0 && reduction.axis == form.axis && reduction.scratch == scratch);
    assert(ir::AccessTemporary(*site.access) == scratch && ir::ReadsDataArgument(*site.access, 0) &&
           !ir::ReadsDataArgument(*site.access, 1));
    assert(site.uses[0].effect == la::OperandEffect::Read && !site.uses[0].workspace);
    assert(type->dtype_ == form.dtype && type->memory_space_ == Space::Vec &&
           ir::IsConstValue(type->shape_[form.axis], 1));
    if (form.scratch) {
      assert(site.uses[1].workspace && site.uses[1].fixed &&
             site.uses[1].effect == la::OperandEffect::Write);
      const auto aliased = Builtin(form.name, type, {source, source});
      ir::AccessFailure failure;
      assert(!ir::ResolveSiteAccess(registry.GetEntry(form.name), *aliased, type, failure));
    }
    if (form.dtype == DataType::INT32) {
      const auto wrong = Variable("wide", TileGeometry({Extent(32), Extent(256)}));
      const auto invalid = Builtin(form.name, type, {source, wrong});
      ir::AccessFailure failure;
      assert(!ir::ResolveSiteAccess(registry.GetEntry(form.name), *invalid, type, failure));
    }
  }
}

void CheckContractionRoles() {
  using Space = ir::MemorySpace;
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto make_tile = [](const char* name, Space space, DataType dtype, std::vector<ir::ExprPtr> shape) {
    return Variable(name, TileGeometry(std::move(shape), {}, space, false, dtype));
  };
  const auto dims = [](int rows, int cols) {
    return std::vector<ir::ExprPtr>{Extent(rows), Extent(cols)};
  };
  const auto pair = [&](int rows, int cols) { return std::make_shared<ir::MakeTuple>(dims(rows, cols), kSpan); };
  const auto init = std::make_shared<ir::ConstInt>(1, DataType::BOOL, kSpan);
  for (const auto& family : {std::string("matmul"), std::string("gemv"), std::string("matmul_mx"),
                             std::string("gemv_mx"), std::string("batch_matmul")}) {
    const bool gemv = family.find("gemv") == 0;
    const bool mx = family.find("_mx") != std::string::npos;
    const bool batched = family == "batch_matmul";
    const int rows = gemv ? 1 : 16;
    const auto dtype = mx ? DataType::FP8E4M3FN : DataType::FP16;
    auto left_shape = dims(rows, 64);
    auto right_shape = dims(64, 64);
    if (batched) left_shape.insert(left_shape.begin(), Extent(2));
    const auto left = make_tile("left", Space::Left, dtype, left_shape);
    const auto right = make_tile("right", Space::Right, dtype, right_shape);
    const auto bias = make_tile("bias", Space::Bias, DataType::FP32, dims(1, 64));
    std::vector<ir::ExprPtr> pair_args{left, right};
    std::vector<ir::VarPtr> parameters{left, right, bias};
    if (mx) {
      const auto scale = [&](const char* name, const ir::VarPtr& source, int m, int n, Space space) {
        const auto binding = registry.Create("tile.bind_scale_addr", {source, pair(m, n), pair(m, n)},
                                             {{"target_memory", space}}, kSpan);
        auto variable = Variable(name, binding->GetType());
        parameters.push_back(variable);
        return variable;
      };
      pair_args = {left, scale("a_scale", left, rows, 2, Space::LeftScale),
                   right, scale("b_scale", right, 2, 64, Space::RightScale)};
    }
    const auto fresh = registry.Create("tile." + family, pair_args, kSpan);
    const auto accumulator = Variable("acc", fresh->GetType());
    parameters.push_back(accumulator);
    for (const auto& flavor : {std::string(), std::string("_acc"), std::string("_bias")}) {
      if (batched && flavor == "_bias") continue;
      const bool accumulates = flavor == "_acc";
      const bool has_bias = flavor == "_bias";
      auto operands = pair_args;
      if (accumulates) operands.insert(operands.begin(), accumulator);
      if (accumulates && !mx) operands.push_back(init);
      if (has_bias) operands.push_back(bias);
      const auto call = registry.Create("tile." + family + flavor, operands, kSpan);
      const auto result = Variable("product", call->GetType());
      const auto stmt = Assign(result, call);
      const auto graph = la::AnalyzeLayoutFunction(Function("contract", parameters, {}, {stmt}));
      const auto& site = graph.sites[SiteFor(graph, stmt)];
      assert(site.access);
      const auto& roles = std::get<ir::ContractionSiteAccess>(*site.access);
      const size_t first = accumulates ? 1 : 0;
      assert(roles.left == first && roles.right == first + (mx ? 2 : 1) && roles.batched == batched);
      assert(ir::IsConstValue(roles.extent, 64));
      assert(roles.accumulator.has_value() == accumulates && roles.bias.has_value() == has_bias &&
             roles.scales.has_value() == mx && roles.init_condition.has_value() == (accumulates && !mx));
      if (mx) assert((*roles.scales == std::array<size_t, 2>{first + 1, first + 3}));
      if (has_bias) assert(*roles.bias == pair_args.size());
      for (size_t slot = 0; slot < operands.size(); ++slot) {
        assert(ir::ReadsDataArgument(*site.access, slot) == (slot != roles.init_condition));
      }
      if (accumulates) {
        assert(roles.accumulator == 0 && site.uses[0].fixed &&
               site.uses[0].effect == la::OperandEffect::ReadWrite);
        const auto& result_storage = graph.tensors[TensorFor(graph, result)].storage;
        assert(result_storage.alias_of == TensorFor(graph, accumulator) && !result_storage.fresh);
      }
      if (mx) {
        const auto swapped = Builtin(call->op_->name_, call->GetType(), operands);
        auto invalid = ir::MutableCopy(swapped);
        std::swap(invalid->args_[(*roles.scales)[0]], invalid->args_[(*roles.scales)[1]]);
        ir::AccessFailure failure;
        assert(!ir::ResolveSiteAccess(registry.GetEntry(call->op_->name_), *invalid,
                                      ir::As<ir::TileType>(call->GetType()), failure));
      }
    }
  }
}

std::map<std::string, std::string> CheckOrderedRecords() {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto data = Variable("keys", TileGeometry({Extent(2), Extent(64)}));
  const auto index = Variable("indices", TileGeometry({Extent(2), Extent(64)}, {},
                                                     ir::MemorySpace::Vec, false, DataType::UINT32));
  const auto tmp = Variable("sort_tmp", data->GetType());
  const auto source = Variable("exp", TileGeometry({Extent(2), Extent(32)}, {},
                                                  ir::MemorySpace::Vec, false, DataType::UINT8));
  const auto grouped = Variable("grouped_exp", TileGeometry({Extent(16), Extent(2)}, {},
                                                           ir::MemorySpace::Vec, false, DataType::UINT8));
  const auto exp_tmp = Variable("exp_tmp", TileGeometry({Extent(1), Extent(96)}, {},
                                                       ir::MemorySpace::Vec, false, DataType::UINT8));
  const auto check = [&](const ir::CallPtr& call, const std::vector<size_t>& reads, std::optional<size_t> scratch) {
    const auto value = Variable("result", call->GetType());
    const auto stmt = Assign(value, call);
    const auto graph =
        la::AnalyzeLayoutFunction(Function("records", {data, index, tmp, source, grouped, exp_tmp}, {}, {stmt}));
    const auto id = SiteFor(graph, stmt);
    const auto& site = graph.sites[id];
    assert(graph.IsFixed(id) && !site.access && !site.result_defines_valid);
    for (const size_t slot : reads) {
      const auto& use = site.uses.at(slot);
      assert(use.slot == slot && use.operand == call->args_[slot] && use.effect == la::OperandEffect::Read);
    }
    if (scratch) {
      const auto& use = site.uses.at(*scratch);
      assert(use.slot == *scratch && use.workspace && use.fixed && use.effect == la::OperandEffect::Write);
    }
  };
  const auto sorted = registry.Create("tile.sort32", {data, index}, kSpan);
  assert(ir::ValidExtentsEqual(ir::As<ir::TileType>(sorted->GetType())->shape_, {Extent(2), Extent(256)}));
  check(sorted, {0, 1}, {});
  check(registry.Create("tile.sort32", {data, index, tmp}, kSpan), {0, 1}, 2);
  check(registry.Create("tile.mrgsort_format1", {data, Extent(64)}, kSpan), {0}, {});
  const auto& merge = registry.GetEntry("tile.mrgsort_format2");
  assert(!merge.HasDeclaredArgEffects());
  for (const size_t runs : {2, 3, 4}) {
    std::vector<ir::ExprPtr> args(runs, data);
    args.push_back(tmp);
    std::vector<size_t> reads;
    for (size_t slot = 0; slot < runs; ++slot) reads.push_back(slot);
    const auto call = registry.Create("tile.mrgsort_format2", args, kSpan);
    for (size_t slot = 0; slot <= runs; ++slot) {
      assert(!merge.HasDeclaredArgEffect(slot));
      assert(merge.ResolveCallOperandRole(*call, slot) ==
             (slot == runs ? ir::CallOperandRole::Scratch : ir::CallOperandRole::Read));
    }
    assert(!merge.ResolveCallOperandRole(*call, args.size()));
    check(call, reads, runs);
  }
  for (const size_t arity : {2, 6}) {
    std::vector<ir::ExprPtr> args(arity, data);
    const auto malformed = Builtin("tile.mrgsort_format2", data->GetType(), args);
    assert(!merge.HasCompleteCallOperandRoles(*malformed) && !merge.ResolveCallOperandRole(*malformed, 0));
  }
  const auto axis0 = registry.Create("tile.tmov_x2zz", {source, exp_tmp}, {{"group_axis", 0}}, kSpan);
  assert(ir::ValidExtentsEqual(ir::As<ir::TileType>(axis0->GetType())->shape_, {Extent(32), Extent(2)}));
  check(axis0, {0}, 1);
  const auto axis1 = registry.Create("tile.tmov_x2zz", {grouped, exp_tmp},
                                     {{"group_axis", 1}, {"dst_rows", 16}, {"dst_cols", 2}}, kSpan);
  assert(ir::ValidExtentsEqual(ir::As<ir::TileType>(axis1->GetType())->shape_, {Extent(16), Extent(2)}));
  check(axis1, {0}, 1);
  return {{"tile.sort32", "fixed key/index records with optional workspace"},
          {"tile.mrgsort_format1", "fixed single-list block merge"},
          {"tile.mrgsort_format2", "fixed ordered runs with arity-dependent workspace"},
          {"tile.tmov_x2zz", "fixed exponent movement with explicit workspace"}};
}

void AuditPublicTileAccess(bool report) {
  CheckReductionRoles();
  CheckContractionRoles();
  std::map<std::string, std::string> dispositions;
  const auto add = [&](auto checked) {
    for (const auto& [name, reason] : checked) {
      if (!dispositions.emplace(name, reason).second) {
        std::cerr << "Duplicate Tile disposition: " << name << '\n';
        assert(false);
      }
    }
  };
  add(CheckFixedInvocations());
  add(CheckFixedTupleEffects());
  add(CheckPointwiseRoles());
  add(CheckFixedTransports());
  add(CheckOrderedRecords());
  const auto& registry = ir::OpRegistry::GetInstance();
  if (report) std::cout << "op,category,access,disposition\n";
  for (const auto& name : registry.GetPublicOpNames()) {
    if (name.rfind("tile.", 0) != 0) continue;
    const auto& entry = registry.GetEntry(name);
    const auto& access = entry.GetLogicalAccess();
    const auto disposition = dispositions.find(name);
    if (access.has_value() == (disposition != dispositions.end())) {
      std::cerr << "Missing or stale Tile access disposition: " << name << '\n';
      assert(false);
    }
    const char* kind = "absent";
    if (access) {
      if (std::holds_alternative<ir::PointwiseAccess>(*access)) {
        kind = "PointwiseAccess";
      } else if (std::holds_alternative<ir::TransferAccess>(*access)) {
        kind = "TransferAccess";
      } else if (std::holds_alternative<ir::AxisSwapAccess>(*access)) {
        kind = "AxisSwapAccess";
      } else if (std::holds_alternative<ir::StoreAccess>(*access)) {
        kind = "StoreAccess";
      } else if (std::holds_alternative<ir::LoadAccess>(*access)) {
        kind = "LoadAccess";
      } else if (std::holds_alternative<ir::ReductionAccess>(*access)) {
        kind = "ReductionAccess";
      } else if (std::holds_alternative<ir::ContractionAccess>(*access)) {
        kind = "ContractionAccess";
      } else {
        std::cerr << "Unreviewed logical access variant: " << name << '\n';
        assert(false);
      }
    }
    if (report) {
      std::cout << name << ',' << entry.GetOpCategory() << ',' << kind << ',';
      if (disposition != dispositions.end()) {
        std::cout << '"';
        for (char ch : disposition->second) {
          if (ch == '"') std::cout << '"';
          std::cout << ch;
        }
        std::cout << '"';
      }
      std::cout << '\n';
    }
    if (disposition != dispositions.end()) dispositions.erase(disposition);
  }
  for (const auto& [name, reason] : dispositions) {
    std::cerr << "Stale Tile disposition: " << name << " (" << reason << ")\n";
  }
  assert(dispositions.empty());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--coverage") {
    AuditPublicTileAccess(true);
    return 0;
  }
  AuditPublicTileAccess(false);
  TestOrderedUses();
  TestCallAndTupleBoundaries();
  TestControlFlowAndSubmitBoundaries();
  TestPointwiseAccesses();
  TestMaximumUsesDefaultBroadcastValidity();
  TestExplicitRowCoefficients();
  TestAccessOnlyPointwise();
  TestTransferAccesses();
  TestFixedProducerAccesses();
  TestStorageWindows();
  TestInitializedRegionsAndVersions();
  TestPaddingAliasPublication();
  TestWritesAndConflictingPins();
  TestOpaqueEffectsAreLocal();
  TestUnboundInOutWrite();
  TestDynamicStoreEffectsAndContextOffsets();
  TestIndexingDoesNotGrantStorage();
  TestOriginWritesAndEmptyAllocations();
}
