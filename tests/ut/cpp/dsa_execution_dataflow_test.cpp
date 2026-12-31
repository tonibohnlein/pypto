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
#include <cassert>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ir/transforms/dsa/execution_dataflow.h"
#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace {
namespace ir = pypto::ir;
namespace dsa = pypto::ir::dsa_adapter;
using dsa::Direction;
using pypto::DataType;
const auto span = ir::Span::unknown();

ir::ExprPtr Index(int value) { return std::make_shared<ir::ConstInt>(value, DataType::INDEX, span); }

ir::StmtPtr Eval(ir::ExprPtr value) { return std::make_shared<ir::EvalStmt>(value, span); }

ir::CallPtr Call(const char* name, ir::TypePtr type, std::vector<ir::ExprPtr> args = {}) {
  return std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(name), args, type, span);
}

ir::VarPtr Tile(ir::MemorySpace space = ir::MemorySpace::Vec) {
  const auto type = std::make_shared<ir::TileType>(std::vector<int64_t>{16, 16}, DataType::FP32, std::nullopt,
                                                   std::nullopt, space);
  return std::make_shared<ir::Var>("tile", type, span);
}

dsa::ExecutionInput Input(std::vector<ir::StmtPtr> stmts) {
  const auto function = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(stmts, span), span, ir::FunctionType::AIV);
  return dsa::IndexExecution(function, pypto::backend::Backend910::Instance(), {});
}

void CheckIndex() {
  const auto x = Tile();
  const auto mul = Eval(Call("tile.mul", x->GetType(), {x, x}));
  const auto barrier = Eval(Call("system.bar_all", ir::GetVoidType()));
  const auto input = Input({mul, barrier, mul});
  assert((input.first == std::vector<size_t>{0, 3, 3, 6}));
  assert(input.sites[1].effects.ordering == dsa::Ordering::Explicit);
  assert(input.sites[0].effects.pipe == ir::PipeType::V);
  for (size_t i = 0; i < 6; ++i) {
    const auto& a = input.accesses[i];
    assert(a.slot == i % 3 && a.site == (i < 3 ? 0 : 2));
    assert(a.direction == (a.slot == 2 ? Direction::Write : Direction::Read));
    assert(!a.physical.bytes);
  }

  const auto acc = Tile(ir::MemorySpace::Acc);
  auto update = [&](const ir::ExprPtr& init) {
    return Eval(Call("tile.matmul_acc", acc->GetType(),
                     {acc, Tile(ir::MemorySpace::Left), Tile(ir::MemorySpace::Right), init}));
  };
  auto cond = std::make_shared<ir::Var>("init", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
  // An unknown init can read the accumulator. Initialization skips that read.
  // Both updates write the argument once and have a tied result.
  const auto mad = Input({update(cond), update(std::make_shared<ir::ConstBool>(true, span))});
  assert((mad.first == std::vector<size_t>{0, 4, 7}));
  assert(mad.accesses[0].direction == Direction::Read && mad.accesses[0].slot == 0);
  assert(mad.accesses[4].direction == Direction::Write && mad.accesses[4].slot == 0);
}

void CheckCoverage() {
  const auto x = Tile();
  const auto task = std::make_shared<ir::ScalarType>(DataType::TASK_ID);
  const auto submit = std::make_shared<ir::Submit>(
      std::make_shared<ir::GlobalVar>("external"), std::vector<ir::ExprPtr>{x}, std::vector<ir::ExprPtr>{},
      std::make_shared<ir::TupleType>(std::vector<ir::TypePtr>{task}), span);
  const auto body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{Eval(submit)},
                                                          std::vector<ir::ExprPtr>{}, span);
  auto i = std::make_shared<ir::Var>("i", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto loop =
      std::make_shared<ir::ForStmt>(i, Index(0), Index(4), Index(1), std::vector<ir::IterArgPtr>{}, body,
                                    std::vector<ir::VarPtr>{}, span, ir::ForKind::Parallel);
  const auto input = Input({loop});
  assert(input.submits == 1 && input.opaque_edges && input.unlisted_sites == 1);
  assert(input.accesses.size() == 2 && !input.accesses[0].physical.bytes);
}

ir::StmtPtr Mul() {
  const auto x = Tile();
  return Eval(Call("tile.mul", x->GetType(), {x, x}));
}

ir::ControlFlowBodyPtr Body(std::vector<ir::StmtPtr> stmts) {
  return std::make_shared<ir::ControlFlowBody>(stmts, std::vector<ir::ExprPtr>{}, span);
}

ir::StmtPtr If(std::vector<ir::StmtPtr> yes, std::vector<ir::StmtPtr> no = {}) {
  const auto cond = std::make_shared<ir::Var>("cond", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
  return std::make_shared<ir::IfStmt>(cond, Body(yes), Body(no), std::vector<ir::VarPtr>{}, span);
}

ir::StmtPtr Loop(std::vector<ir::StmtPtr> body) {
  const auto i = std::make_shared<ir::Var>("i", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  return std::make_shared<ir::ForStmt>(i, Index(0), Index(8), Index(1), std::vector<ir::IterArgPtr>{},
                                       Body(body), std::vector<ir::VarPtr>{}, span);
}

using Seen = std::vector<std::vector<size_t>>;
Seen Observe(const dsa::ExecutionInput& input) {
  Seen seen(input.sites.size());
  std::vector<bool> visited(input.sites.size());
  auto stats = dsa::AnalyzeExecution(input, [&](size_t site, const dsa::PendingView& view) {
    assert(!visited[site]);
    visited[site] = true;
    for (size_t id = 0; id < input.accesses.size(); ++id) {
      if (view.Contains(std::nullopt, id)) seen[site].push_back(id);
    }
  });
  assert(!stats.over_budget &&
         stats.reachable_sites == static_cast<size_t>(std::count(visited.begin(), visited.end(), true)));
  return seen;
}

void CheckJoin() {
  auto input = Input({Eval(Call("system.bar_all", ir::GetVoidType())), If({Mul()}, {Mul()}), Mul(), Mul(),
                      std::make_shared<ir::ReturnStmt>(span), Mul()});
  const auto seen = Observe(input);
  assert(seen[1].empty() && seen[2].empty());
  assert((seen[3] == std::vector<size_t>{0, 1, 2, 3, 4, 5}));
  assert((seen[4] == std::vector<size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));
  const auto stats = dsa::AnalyzeExecution(input, [](size_t site, const auto&) { assert(site != 5); });
  assert(stats.reachable_sites == 5);
  for (auto& point : input.control.points) std::reverse(point.successors.begin(), point.successors.end());
  assert(Observe(input) == seen);
}

void CheckBackedges() {
  // A continue carries the read to the next iteration. The break leaves
  // its lexical suffix dead. Both the inner and outer backedges matter.
  const auto input = Input({Loop({Mul(), Loop({Mul(), If({Mul(), std::make_shared<ir::ContinueStmt>(span)}),
                                               Mul(), std::make_shared<ir::BreakStmt>(span), Mul()})}),
                            Mul()});
  const auto seen = Observe(input);
  for (size_t site : {0, 1, 2, 3, 5}) {
    assert(seen[site].size() == 12 && seen[site].back() == 11);
  }
  assert(seen[4].empty());
}

void CheckBudget() {
  const auto input = Input(std::vector<ir::StmtPtr>(24, Mul()));
  const auto stats = dsa::AnalyzeExecution(input, [](size_t site, const dsa::PendingView& view) {
    if (site == 23) {
      assert(view.Contains(ir::PipeType::MTE2, 64) && view.Contains(ir::PipeType::ALL, 68));
      assert(!view.Contains(ir::PipeType::V, 69));
    }
  });
  assert(stats.reachable_sites == 24);
  assert(dsa::AnalyzeExecution(
             input, [](size_t, const auto&) { assert(false); }, dsa::Baseline::Synchronized,
             stats.state_bytes - 1)
             .over_budget);
  assert(!dsa::AnalyzeExecution(
              Input({}), [](size_t, const auto&) { assert(false); }, dsa::Baseline::Synchronized, 0)
              .over_budget);
}

using Pipe = ir::PipeType;
ir::StmtPtr Flag(bool set, Pipe src = Pipe::V, Pipe dst = Pipe::MTE2, int id = 0) {
  const auto op = ir::OpRegistry::GetInstance().GetOp(set ? "system.set_flag" : "system.wait_flag");
  std::vector<std::pair<std::string, std::any>> attrs{{"src_pipe", int(src)}, {"dst_pipe", int(dst)}};
  std::vector<ir::ExprPtr> args;
  if (id < 0)
    args.push_back(
        std::make_shared<ir::Var>("event", std::make_shared<ir::ScalarType>(DataType::INDEX), span));
  else
    attrs.emplace_back("event_id", id);
  return Eval(std::make_shared<ir::Call>(op, args, attrs, ir::GetVoidType(), span));
}

bool Pending(const dsa::ExecutionInput& input, Pipe receiver, size_t access = 0,
             dsa::Baseline mode = dsa::Baseline::Synchronized) {
  std::optional<bool> result;
  dsa::AnalyzeExecution(
      input,
      [&](size_t site, const dsa::PendingView& view) {
        if (site + 1 == input.sites.size()) result = view.Contains(receiver, access);
      },
      mode);
  return result.value();
}

void CheckBarriers() {
  const auto all = Eval(Call("system.bar_all", ir::GetVoidType()));
  const auto local = Eval(Call("system.bar_v", ir::GetVoidType()));
  assert(Pending(Input({Mul(), If({all}), Mul()}), Pipe::MTE2));
  assert(!Pending(Input({Mul(), If({all}, {all}), Mul()}), Pipe::MTE2));
  assert(Pending(Input({Mul(), Loop({all}), Mul()}), Pipe::MTE2));
  auto input = Input({Mul(), local, Mul()});
  assert(!Pending(input, Pipe::V) && Pending(input, Pipe::MTE2));
  assert(Pending(input, Pipe::V, 0, dsa::Baseline::Direct));
  input.a2a3 = false;
  assert(Pending(input, Pipe::V));
  input = Input({Mul(), all, Mul()});
  input.sites[0].effects.pipe.reset();
  assert(Pending(input, Pipe::V));
}

void CheckSignals() {
  auto set = Flag(true);
  auto wait = Flag(false);
  auto input = Input({Mul(), set, Mul(), wait, Mul()});
  assert(!Pending(input, Pipe::MTE2) && Pending(input, Pipe::MTE2, 3));
  assert(Pending(input, Pipe::MTE3));
  input = Input(
      {Mul(), set, wait, Flag(true, Pipe::MTE2, Pipe::MTE3), Flag(false, Pipe::MTE2, Pipe::MTE3), Mul()});
  assert(!Pending(input, Pipe::MTE3));
  // The missing signal only changes an event row. Delay that arm so
  // the wait has already been processed when the join changes.
  const auto delay = Eval(Call("system.bar_mte3", ir::GetVoidType()));
  input = Input({Mul(), If({set}, {delay, delay, delay, delay}), wait, Mul()});
  assert(Pending(input, Pipe::MTE2));
  for (auto& point : input.control.points) std::reverse(point.successors.begin(), point.successors.end());
  assert(Pending(input, Pipe::MTE2));
  assert(Pending(Input({Mul(), set, set, wait, Mul()}), Pipe::MTE2));
  assert(Pending(Input({Mul(), set, wait, wait, Mul()}), Pipe::MTE2));
  assert(Pending(Input({Mul(), set, Flag(false, Pipe::V, Pipe::MTE2, 1), Mul()}), Pipe::MTE2));
  assert(Pending(Input({Mul(), set, Flag(true, Pipe::V, Pipe::MTE2, -1), wait, Mul()}), Pipe::MTE2));
  const auto legacy = std::make_shared<ir::Call>(
      ir::OpRegistry::GetInstance().GetOp("system.sync_dst"), std::vector<ir::ExprPtr>{},
      std::vector<std::pair<std::string, std::any>>{
          {"set_pipe", int(Pipe::V)}, {"wait_pipe", int(Pipe::MTE2)}, {"event_id", 0}},
      ir::GetVoidType(), span);
  const auto unknown = std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("external"),
                                                  std::vector<ir::ExprPtr>{}, ir::GetVoidType(), span);
  for (const auto& alias : {legacy, unknown}) {
    assert(Pending(Input({Mul(), set, Eval(alias), wait, Mul()}), Pipe::MTE2));
  }
  // Repeated signals cannot establish which visit was consumed.
  assert(Pending(Input({Loop({Mul(), If({set})}), wait, Mul()}), Pipe::MTE2));
  // Model repeated issue of the same access between a unique signal
  // and wait by revisiting the first site in the test graph.
  input = Input({Mul(), set, Mul(), wait, Mul()});
  for (auto& point : input.control.points) {
    if (point.site == 2) point.site = 0;
  }
  assert(Pending(input, Pipe::MTE2));
}

void CheckDirect() {
  const auto a = Tile();
  const auto b = Tile();
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<ir::ExprPtr>{Index(16), Index(16)}, DataType::FP32);
  const auto x = std::make_shared<ir::Var>("x", tensor, span);
  const auto pair = [](int v) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Index(v), Index(v)}, span);
  };
  auto load = [&](ir::VarPtr dst) {
    return std::make_shared<ir::AssignStmt>(dst, Call("tile.load", dst->GetType(), {x, pair(0), pair(16)}),
                                            span);
  };
  auto input = Input({load(a), load(b), Eval(Call("tile.mul", a->GetType(), {a, a}))});
  // Supply exact fixture geometry independently of target inference.
  for (size_t id : {1, 3, 4, 5}) {
    auto& physical = input.accesses[id].physical;
    physical.storage = {ir::MemorySpace::Vec, id == 3 ? b : a};
    physical.bytes = dsa::ExactRuns(1024, {{0, 1, 0, 1024}});
  }
  assert(Pending(input, Pipe::V, 1, dsa::Baseline::Issues));
  assert(!Pending(input, Pipe::V, 1, dsa::Baseline::Direct));
  assert(Pending(input, Pipe::V, 0) && Pending(input, Pipe::V, 3));
  assert(Pending(input, Pipe::MTE3, 1));
  input.accesses[3].physical.storage.base = a;
  assert(Pending(input, Pipe::V, 1));
  input.accesses[3].physical.storage.base = b;
  for (size_t id : {4, 5}) input.accesses[id].physical.bytes = dsa::ExactRuns(1024, {{0, 1, 0, 512}});
  assert(Pending(input, Pipe::V, 1));
}
}  // namespace

int main() {
  CheckIndex();
  CheckCoverage();
  CheckJoin();
  CheckBackedges();
  CheckBudget();
  CheckBarriers();
  CheckSignals();
  CheckDirect();
}
