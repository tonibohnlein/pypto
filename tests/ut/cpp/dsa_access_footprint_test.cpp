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
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "ir/transforms/dsa/access_footprint.h"
#include "ir/transforms/dsa/operation_effects.h"
#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/type.h"

namespace {
namespace ir = pypto::ir;
namespace adapter = pypto::ir::dsa_adapter;
using adapter::Direction;
using adapter::ExactRuns;
using pypto::DataType;

void CheckRuns() {
  constexpr auto limit = std::numeric_limits<uint64_t>::max();
  assert(ExactRuns(0, {}).value().empty());
  assert(!ExactRuns(32, {{0, 0, 0, 1}}));
  assert(!ExactRuns(32, {{0, 1, 0, 0}}));
  const auto last = ExactRuns(limit, {{limit - 1, 1, 32, 1}});
  assert(last && last->front().offset == limit - 1 && last->front().pitch == 0);
  assert(!ExactRuns(limit, {{limit, 1, 0, 1}}));
  assert(!ExactRuns(limit, {{0, 3, limit / 2 + 1, 1}}));
  assert(!ExactRuns(limit, {{0, 2, limit - 1, 2}}));
  const auto adjacent = ExactRuns(64, {{0, 2, 32, 32}});
  assert(adjacent && adjacent->front().count == 1 && adjacent->front().width == 64);
  const auto stripes = ExactRuns(96, {{0, 2, 64, 32}, {32, 1, 0, 8}});
  assert(stripes && stripes->size() == 2 && stripes->front().count == 2 && stripes->front().pitch == 64 &&
         stripes->front().width == 32);
  assert(!ExactRuns(95, {{32, 1, 0, 8}, {0, 2, 64, 32}}));
  assert(!ExactRuns(96, {{0, 1, 0, 8}, {32, 1, 0, 8}, {64, 1, 0, 8}}));
}

void CheckScalarAccess(bool explicit_valid_shape) {
  const auto span = ir::Span::unknown();
  const auto index = [&](int64_t value) {
    return std::make_shared<ir::ConstInt>(value, DataType::INDEX, span);
  };
  const auto tuple = [&](const ir::ExprPtr& row, const ir::ExprPtr& col) {
    return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{row, col}, span);
  };
  const auto& ops = ir::OpRegistry::GetInstance();
  const std::vector<int64_t> shape{8, 32};
  const auto dims = tuple(index(8), index(32));
  const auto tensor = std::make_shared<ir::TensorType>(dims->elements_, DataType::FP32);
  const auto src = std::make_shared<ir::Var>("src", tensor, span);
  const auto row = std::make_shared<ir::Var>("row", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto base = std::make_shared<ir::Var>("base", ir::GetPtrType(), span);
  const auto ref = std::make_shared<ir::MemRef>(base, 0, 1024, span);
  const auto tile =
      std::make_shared<ir::TileType>(shape, DataType::FP32, ref, std::nullopt, ir::MemorySpace::Vec);
  const auto x = std::make_shared<ir::Var>("x", tile, span);
  const auto y = std::make_shared<ir::Var>("y", tile, span);
  const auto scalar = std::make_shared<ir::ScalarType>(DataType::FP32);
  const auto value = std::make_shared<ir::Var>("value", scalar, span);
  const auto lane = tuple(index(3), index(16));
  std::vector<ir::ExprPtr> load_args{src, tuple(index(0), index(0)), dims};
  if (explicit_valid_shape) load_args.push_back(dims);
  const auto load = std::make_shared<ir::Call>(ops.GetOp("tile.load"), load_args, tile, span);
  const auto read =
      std::make_shared<ir::Call>(ops.GetOp("tile.read"), std::vector<ir::ExprPtr>{x, lane}, scalar, span);
  const auto write = std::make_shared<ir::Call>(ops.GetOp("tile.write"),
                                                std::vector<ir::ExprPtr>{x, lane, value}, tile, span);
  const auto dynamic = std::make_shared<ir::Call>(
      ops.GetOp("tile.read"), std::vector<ir::ExprPtr>{x, tuple(row, index(16))}, scalar, span);
  const auto body = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{std::make_shared<ir::AssignStmt>(x, load, span),
                               std::make_shared<ir::AssignStmt>(value, read, span),
                               std::make_shared<ir::AssignStmt>(y, write, span),
                               std::make_shared<ir::EvalStmt>(dynamic, span)},
      span);
  const auto function = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{src, row},
      std::vector<ir::ParamDirection>{ir::ParamDirection::In, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::AIV);
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  assert(sites.size() == 4 && sites[2].effects.slots.size() == 2);
  const adapter::AllocationExtents extents{{base.get(), 1024}};
  const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
  const auto describe = [&](size_t site, size_t slot, Direction direction) {
    return analysis.Describe(sites.at(site), sites.at(site).effects.slots.at(slot), direction, {});
  };
  for (const auto& access : {describe(1, 0, Direction::Read), describe(2, 0, Direction::Write)}) {
    assert(access.storage.base == base && access.storage.space == ir::MemorySpace::Vec);
    assert(access.bytes && access.bytes->size() == 1);
    const auto& run = access.bytes->front();
    assert(run.offset == 448 && run.count == 1 && run.pitch == 0 && run.width == 4);
  }
  assert(!describe(2, 0, Direction::Read).bytes);
  assert(describe(2, 1, Direction::Write).bytes.value().empty());
  assert(!describe(3, 0, Direction::Read).bytes);
}

const auto span = ir::Span::unknown();

ir::ExprPtr Index(int64_t value) { return std::make_shared<ir::ConstInt>(value, DataType::INDEX, span); }

ir::ExprPtr Tuple(const ir::ExprPtr& row, const ir::ExprPtr& col) {
  return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{row, col}, span);
}

ir::ExprPtr Scale(const ir::ExprPtr& expr, int64_t factor) {
  return std::make_shared<ir::Mul>(expr, Index(factor), DataType::INDEX, span);
}

ir::CallPtr Call(const char* name, const ir::TypePtr& type, std::vector<ir::ExprPtr> args) {
  return std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(name), args, type, span);
}

ir::StmtPtr Assign(const ir::VarPtr& var, const ir::ExprPtr& value) {
  return std::make_shared<ir::AssignStmt>(var, value, span);
}

ir::FunctionPtr Kernel(std::vector<ir::StmtPtr> stmts) {
  return std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{}, std::vector<ir::ParamDirection>{}, std::vector<ir::TypePtr>{},
      std::make_shared<ir::SeqStmts>(stmts, span), span, ir::FunctionType::InCore);
}

void CheckAlternatingRows() {
  const auto scalar = std::make_shared<ir::ScalarType>(DataType::INDEX);
  const auto i = std::make_shared<ir::Var>("i", scalar, span);
  const auto row = std::make_shared<ir::Var>("row", scalar, span);
  const auto mod = std::make_shared<ir::FloorMod>(i, Index(2), DataType::INDEX, span);
  const auto base = std::make_shared<ir::Var>("base", ir::GetPtrType(), span);
  const auto src_type =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{4, 16}, DataType::FP16, std::nullopt);
  const auto src = std::make_shared<ir::Var>("src", src_type, span);
  const auto out = std::make_shared<ir::Var>("out", src_type, span);
  const auto root_mem = std::make_shared<ir::MemRef>(base, 0, 128, span);
  const auto leaf_mem = std::make_shared<ir::MemRef>(base, Scale(Scale(row, 16), 2), 32, span);
  const auto root =
      std::make_shared<ir::Var>("root",
                                std::make_shared<ir::TileType>(src_type->shape_, DataType::FP16, root_mem,
                                                               std::nullopt, ir::MemorySpace::Vec),
                                span);
  const auto view =
      std::make_shared<ir::Var>("view",
                                std::make_shared<ir::TileType>(std::vector<int64_t>{1, 16}, DataType::FP16,
                                                               leaf_mem, std::nullopt, ir::MemorySpace::Vec),
                                span);
  const auto load =
      Call("tile.load", root->GetType(), {src, Tuple(Index(0), Index(0)), Tuple(Index(4), Index(16))});
  const auto slice =
      Call("tile.slice", view->GetType(), {root, Tuple(Index(1), Index(16)), Tuple(row, Index(0))});
  const auto store = Call("tile.store", src_type, {view, Tuple(i, Index(0)), out});
  const auto function = Kernel({Assign(root, load), Assign(row, Scale(mod, 2)), Assign(view, slice),
                                std::make_shared<ir::EvalStmt>(store, span)});
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  const adapter::AllocationExtents extents{{base.get(), 128}};
  const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
  const auto& site = sites.back();
  const auto describe = [&](const adapter::VisitFacts& facts) {
    return analysis.Describe(site, site.effects.slots.front(), Direction::Read, facts).bytes;
  };
  for (int64_t visit : {0, 1, 2, 3}) {
    const auto runs = describe({{{i.get(), visit}}});
    assert(runs && runs->size() == 1);
    const auto& run = runs->front();
    assert(run.offset == static_cast<uint64_t>(visit % 2) * 64 && run.count == 1 && run.width == 32);
  }
  assert(!describe({}));
  assert(!describe({{{i.get(), 4}}}));
  const auto other = std::make_shared<ir::Var>("i", scalar, span);
  assert(!describe({{{other.get(), 1}}}));
  assert(!describe({{{i.get(), 0}, {row.get(), std::numeric_limits<int64_t>::max()}}}));
}

void CheckDynamicDmaOrigin() {
  const auto row = std::make_shared<ir::Var>("row", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{8, 16}, DataType::FP32, std::nullopt);
  const auto src = std::make_shared<ir::Var>("src", tensor, span);
  const auto base = std::make_shared<ir::Var>("base", ir::GetPtrType(), span);
  const auto ref = std::make_shared<ir::MemRef>(base, 0, 256, span);
  const auto type = std::make_shared<ir::TileType>(std::vector<int64_t>{4, 16}, DataType::FP32, ref,
                                                   std::nullopt, ir::MemorySpace::Vec);
  const auto tile = std::make_shared<ir::Var>("tile", type, span);
  const auto origin = Tuple(row, Index(0));
  const auto load = Call("tile.load", type, {src, origin, Tuple(Index(4), Index(16))});
  const auto store = Call("tile.store", tensor, {tile, origin, src});
  const auto body = std::make_shared<ir::SeqStmts>(
      std::vector<ir::StmtPtr>{ir::CreateAllocStatement(ref, ir::MemorySpace::Vec), Assign(tile, load),
                               std::make_shared<ir::EvalStmt>(store, span)},
      span);
  const auto function = std::make_shared<ir::Function>(
      "kernel", std::vector<ir::VarPtr>{src, row},
      std::vector<ir::ParamDirection>{ir::ParamDirection::InOut, ir::ParamDirection::In},
      std::vector<ir::TypePtr>{}, body, span, ir::FunctionType::AIV);
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  const adapter::FootprintAnalysis analysis(backend, function, sites, {{base.get(), 256}});
  const auto query = [&](const adapter::VisitFacts& facts, bool valid) {
    const auto& refill = sites.at(1);
    const auto& drain = sites.back();
    for (const auto& access :
         {analysis.Describe(refill, refill.effects.slots.back(), Direction::Write, facts),
          analysis.Describe(drain, drain.effects.slots.front(), Direction::Read, facts)}) {
      assert(access.bytes.has_value() == valid);
      if (valid) assert(access.bytes->size() == 1 && access.bytes->front().width == 256);
    }
  };
  // An unbound parameter only changes the GM address. A known invalid
  // value must never fall back to that unbound case.
  query({}, true);
  query({{{row.get(), 4}}}, true);
  query({{{row.get(), 5}}}, false);
  query({{{row.get(), -1}}}, false);
  query({{{row.get(), std::numeric_limits<int64_t>::max()}}}, false);
}

void CheckVecDeclarations() {
  const auto base = std::make_shared<ir::Var>("base", ir::GetPtrType(), span);
  const std::vector<int64_t> shape{4, 16};
  const auto tensor = std::make_shared<ir::TensorType>(shape, DataType::FP32, std::nullopt);
  const auto src = std::make_shared<ir::Var>("src", tensor, span);
  const auto zero = Tuple(Index(0), Index(0));
  const auto query = [&](const ir::MemRefPtr& ref, bool pinned, uint64_t extent) {
    const auto type =
        std::make_shared<ir::TileType>(shape, DataType::FP32, ref, std::nullopt, ir::MemorySpace::Vec);
    auto root = std::make_shared<ir::Var>("root", type, span);
    const auto load = Call("tile.load", type, {src, zero, Tuple(Index(4), Index(16))});
    std::vector<ir::StmtPtr> stmts{ir::CreateAllocStatement(ref, ir::MemorySpace::Vec, pinned, extent),
                                   Assign(root, load)};
    // Static copies are certified in definition order. The dynamic walk
    // limit must not truncate an arbitrarily long chain of fixed windows.
    for (int i = 0; i < 64; ++i) {
      const auto copy = std::make_shared<ir::Var>("copy" + std::to_string(i), type, span);
      stmts.push_back(Assign(copy, root));
      root = copy;
    }
    const auto store = Call("tile.store", tensor, {root, zero, src});
    stmts.push_back(std::make_shared<ir::EvalStmt>(store, span));
    const auto function = Kernel(stmts);
    const auto& backend = pypto::backend::Backend910::Instance();
    const auto sites = adapter::CollectOperationSites(function, backend);
    const adapter::FootprintAnalysis analysis(backend, function, sites, {{base.get(), extent}});
    const auto& site = sites.back();
    return analysis.Describe(site, site.effects.slots.front(), Direction::Read, {}).bytes;
  };
  const auto ref = std::make_shared<ir::MemRef>(base, 0, 256, span);
  const auto runs = query(ref, false, 256);
  assert(runs && runs->size() == 1 && runs->front().offset == 0 && runs->front().width == 256);
  // Pinning survives on the alloc statement even after InitMemRef clears the flag.
  assert(!query(ref, true, 256));
  assert(!query(ref, false, 512));
  assert(!query(std::make_shared<ir::MemRef>(base, 32, 256, span), false, 256));
  assert(!query(std::make_shared<ir::MemRef>(base, 0, 224, span), false, 224));
  assert(!query(std::make_shared<ir::MemRef>(base, 0, 256, span, false, 1, Index(0)), false, 256));
  assert(!query(std::make_shared<ir::MemRef>(base, 256, 256, span, false, 2, Index(1)), false, 512));
}

void CheckConflictingJoin() {
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{4, 16}, DataType::FP32, std::nullopt);
  const auto src = std::make_shared<ir::Var>("src", tensor, span);
  adapter::AllocationExtents extents;
  const auto tile = [&](const char* name) {
    const auto base = std::make_shared<ir::Var>(name, ir::GetPtrType(), span);
    extents.emplace(base.get(), 256);
    const auto ref = std::make_shared<ir::MemRef>(base, 0, 256, span);
    const auto type = std::make_shared<ir::TileType>(tensor->shape_, DataType::FP32, ref, std::nullopt,
                                                     ir::MemorySpace::Vec);
    return std::make_shared<ir::Var>(name, type, span);
  };
  const auto root = tile("root");
  const auto conflict = tile("conflict");
  const auto joined = std::make_shared<ir::Var>("joined", root->GetType(), span);
  const auto copy = std::make_shared<ir::Var>("copy", root->GetType(), span);
  const auto zero = Tuple(Index(0), Index(0));
  const auto shape = Tuple(Index(4), Index(16));
  const auto load = Call("tile.load", root->GetType(), {src, zero, shape});
  const auto reshape = Call("tile.reshape", conflict->GetType(), {root, shape});
  const auto arm = [&](const ir::VarPtr& value) {
    return std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{}, std::vector<ir::ExprPtr>{value},
                                                 span);
  };
  const auto branch = std::make_shared<ir::IfStmt>(std::make_shared<ir::ConstBool>(true, span), arm(root),
                                                   arm(conflict), std::vector<ir::VarPtr>{joined}, span);
  const auto store = Call("tile.store", tensor, {copy, zero, src});
  const auto function = Kernel({Assign(root, load), Assign(conflict, reshape), branch, Assign(copy, joined),
                                std::make_shared<ir::EvalStmt>(store, span)});
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
  // The reshape tie disagrees with its declared base. Neither the join
  // nor a copy of the join can restore a unique allocation identity.
  const auto& tied = sites.at(1);
  assert(tied.effects.slots.back().aliased_argument == 0);
  assert(!analysis.Describe(tied, tied.effects.slots.back(), Direction::Write, {}).storage.base);
  const auto& use = sites.back();
  const auto read = analysis.Describe(use, use.effects.slots.front(), Direction::Read, {});
  assert(!read.storage.base && !read.bytes);
}

void CheckDynamicSliceDepth() {
  const auto row = std::make_shared<ir::Var>("row", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto base = std::make_shared<ir::Var>("base", ir::GetPtrType(), span);
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{4, 16}, DataType::FP32, std::nullopt);
  const auto src = std::make_shared<ir::Var>("src", tensor, span);
  const auto ref = std::make_shared<ir::MemRef>(base, 0, 256, span);
  const auto type =
      std::make_shared<ir::TileType>(tensor->shape_, DataType::FP32, ref, std::nullopt, ir::MemorySpace::Vec);
  const auto root = std::make_shared<ir::Var>("root", type, span);
  const auto zero = Tuple(Index(0), Index(0));
  std::vector<ir::StmtPtr> stmts{
      Assign(root, Call("tile.load", type, {src, zero, Tuple(Index(4), Index(16))}))};
  const auto leaf_ref = std::make_shared<ir::MemRef>(base, Scale(row, 64), 64, span);
  const auto leaf_type = std::make_shared<ir::TileType>(std::vector<int64_t>{1, 16}, DataType::FP32, leaf_ref,
                                                        std::nullopt, ir::MemorySpace::Vec);
  auto parent = root;
  for (int i = 0; i < 17; ++i) {
    const auto leaf = std::make_shared<ir::Var>("slice" + std::to_string(i), leaf_type, span);
    const auto slice = Call("tile.slice", leaf_type,
                            {parent, Tuple(Index(1), Index(16)), i == 0 ? Tuple(row, Index(0)) : zero});
    stmts.push_back(Assign(leaf, slice));
    parent = leaf;
    if (i >= 15) {
      const auto store = Call("tile.store", tensor, {leaf, zero, src});
      stmts.push_back(std::make_shared<ir::EvalStmt>(store, span));
    }
  }
  const auto function = Kernel(stmts);
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  const adapter::FootprintAnalysis analysis(backend, function, sites, {{base.get(), 256}});
  const auto query = [&](const adapter::OperationSite& site, int64_t value) {
    return analysis.Describe(site, site.effects.slots.front(), Direction::Read, {{{row.get(), value}}}).bytes;
  };
  // Sixteen dynamic links reach the cached load. A seventeenth would
  // exceed the visit budget. Never cache a row observed on a prior visit.
  for (int64_t value : {1, 3, 0, 1}) {
    const auto runs = query(sites.at(sites.size() - 3), value);
    assert(runs && runs->size() == 1 && runs->front().offset == static_cast<uint64_t>(value) * 64 &&
           runs->front().width == 64);
    assert(!query(sites.back(), value));
  }
}

void CheckSlots() {
  const auto i = std::make_shared<ir::Var>("i", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto slot = std::make_shared<ir::FloorMod>(i, Index(2), DataType::INDEX, span);
  const auto base = std::make_shared<ir::Var>("base", ir::GetPtrType(), span);
  const auto shape = std::vector<int64_t>{8, 8};
  const auto tensor = std::make_shared<ir::TensorType>(shape, DataType::FP32, std::nullopt);
  const auto src = std::make_shared<ir::Var>("src", tensor, span);
  const auto scalar = std::make_shared<ir::ScalarType>(DataType::FP32);
  const auto query = [&](const ir::ExprPtr& offset, const ir::ExprPtr& selected, int64_t visit,
                         const ir::ExprPtr& slice_offset = nullptr) {
    const auto ref = std::make_shared<ir::MemRef>(base, offset, 256, span, false, 2, selected);
    const auto tile =
        std::make_shared<ir::TileType>(shape, DataType::FP32, ref, std::nullopt, ir::MemorySpace::Vec);
    const auto root = std::make_shared<ir::Var>("root", tile, span);
    const auto load = Call("tile.load", tile, {src, Tuple(Index(0), Index(0)), Tuple(Index(8), Index(8))});
    std::vector<ir::StmtPtr> stmts{Assign(root, load)};
    if (slice_offset) {
      const auto leaf_ref = std::make_shared<ir::MemRef>(base, slice_offset, 32, span, false, 2, selected);
      const auto leaf_type = std::make_shared<ir::TileType>(std::vector<int64_t>{1, 8}, DataType::FP32,
                                                            leaf_ref, std::nullopt, ir::MemorySpace::Vec);
      const auto leaf = std::make_shared<ir::Var>("leaf", leaf_type, span);
      const auto slice =
          Call("tile.slice", leaf_type, {root, Tuple(Index(1), Index(8)), Tuple(Index(1), Index(0))});
      const auto store = Call("tile.store", tensor, {leaf, Tuple(Index(0), Index(0)), src});
      stmts.push_back(Assign(leaf, slice));
      stmts.push_back(std::make_shared<ir::EvalStmt>(store, span));
    } else {
      const auto read = Call("tile.read", scalar, {root, Tuple(Index(1), Index(0))});
      stmts.push_back(std::make_shared<ir::EvalStmt>(read, span));
    }
    const auto function = Kernel(stmts);
    const auto& backend = pypto::backend::Backend910::Instance();
    const auto sites = adapter::CollectOperationSites(function, backend);
    const adapter::AllocationExtents extents{{base.get(), 512}};
    const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
    const auto& site = sites.back();
    return analysis.Describe(site, site.effects.slots.front(), Direction::Read, {{{i.get(), visit}}}).bytes;
  };
  const auto runs = query(Scale(slot, 256), slot, 1);
  assert(runs && runs->size() == 1 && runs->front().offset == 288 && runs->front().width == 4);
  assert(!query(Index(0), slot, 1));
  assert(!query(Index(256), slot, 0));
  assert(!query(Index(0), i, 2));
  assert(!query(Scale(i, 256), slot, std::numeric_limits<int64_t>::max()));
  const auto row = query(Scale(slot, 256), slot, 1, Index(288));
  assert(row && row->size() == 1 && row->front().offset == 288 && row->front().width == 32);
  assert(!query(Index(256), slot, 1, Index(32)));
  // The annotated [240, 272) range fits the allocation but crosses slot zero.
  assert(!query(Index(0), slot, 0, Index(240)));
}

void CheckRowSumWidth(bool extended) {
  const auto width =
      std::make_shared<ir::Var>("width", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const int64_t rows = extended ? 8 : 2;
  const int64_t cols = extended ? 320 : 80;
  const int64_t pitch = extended ? 384 : 80;
  const auto shape = std::vector<int64_t>{rows, cols};
  const auto tensor = std::make_shared<ir::TensorType>(shape, DataType::FP32, std::nullopt);
  const auto src = std::make_shared<ir::Var>("src", tensor, span);
  adapter::AllocationExtents extents;
  const auto tile = [&](const char* name, const std::vector<int64_t>& dims, const ir::TileView& view) {
    const auto base = std::make_shared<ir::Var>(name, ir::GetPtrType(), span);
    const auto bytes = static_cast<uint64_t>(dims[0] * dims[1]) * 4;
    extents.emplace(base.get(), bytes);
    const auto ref = std::make_shared<ir::MemRef>(base, 0, bytes, span);
    const auto type = std::make_shared<ir::TileType>(dims, DataType::FP32, ref, view, ir::MemorySpace::Vec);
    return std::make_shared<ir::Var>(name, type, span);
  };
  ir::TileView mask;
  mask.valid_shape = {Index(rows), width};
  const auto input = tile("input", shape, mask);
  const auto tmp = tile("tmp", {rows, pitch}, {});
  const auto column =
      ir::tile_view_semantics::GetImplicitTileView({Index(rows), Index(1)}, ir::MemorySpace::Vec);
  const auto result = tile("result", {rows, 1}, column);
  const auto sizes = Tuple(Index(rows), Index(cols));
  const auto load =
      Call("tile.load", input->GetType(), {src, Tuple(Index(0), Index(0)), sizes, Tuple(Index(rows), width)});
  const auto create = std::make_shared<ir::Call>(
      ir::OpRegistry::GetInstance().GetOp("tile.create"),
      std::vector<ir::ExprPtr>{Tuple(Index(rows), Index(pitch))},
      std::vector<std::pair<std::string, std::any>>{{"dtype", DataType::FP32}}, tmp->GetType(), span);
  const auto sum = Call("tile.row_sum", result->GetType(), {input, tmp});
  const auto alloc = [](const ir::VarPtr& value) {
    return ir::CreateAllocStatement(ir::GetTypeMemRef(value->GetType()).value(), ir::MemorySpace::Vec);
  };
  const auto function = Kernel({alloc(input), alloc(tmp), alloc(result), Assign(input, load),
                                Assign(tmp, create), Assign(result, sum)});
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
  const auto& site = sites.back();
  const auto& scratch = site.effects.slots.at(1);
  const auto query = [&](Direction direction, const adapter::VisitFacts& facts) {
    return analysis.Describe(site, scratch, direction, facts).bytes;
  };
  const adapter::VisitFacts narrow{{{width.get(), 64}}};
  const adapter::VisitFacts wide{{{width.get(), 80}}};
  assert(query(Direction::Read, narrow).value().empty());
  assert(query(Direction::Write, narrow).value().empty());
  assert(query(Direction::Read, wide).value().empty());
  const auto writes = query(Direction::Write, wide);
  assert(writes && writes->size() == 1);
  const auto& run = writes->front();
  assert(run.offset == 0 && run.count == static_cast<uint64_t>(rows) &&
         run.pitch == static_cast<uint64_t>(pitch) * 4 && run.width == 256);
  assert(!query(Direction::Read, {}) && !query(Direction::Write, {}));
  assert(!query(Direction::Write, {{{width.get(), cols + 1}}}));
  if (!extended) return;
  // The same declared workspace has its own pitch. Five complete
  // repeats initialize two segments, not the entire row.
  const adapter::VisitFacts full{{{width.get(), cols}}};
  const auto tree = query(Direction::Write, full);
  assert(tree && tree->size() == 1 && tree->front().count == 8 && tree->front().pitch == 1536 &&
         tree->front().width == 512);
  assert(query(Direction::Read, full).value().empty());
  const auto read = analysis.Describe(site, site.effects.slots.front(), Direction::Read, narrow).bytes;
  assert(read && read->size() == 1 && read->front().count == 8 && read->front().pitch == 1280 &&
         read->front().width == 256);
  const auto output = analysis.Describe(site, site.effects.slots.back(), Direction::Write, full).bytes;
  assert(output && output->size() == 1 && output->front().width == 32);
  assert(!analysis.Describe(site, site.effects.slots.back(), Direction::Write, {}).bytes);
}

ir::VarPtr Box(const char* name, ir::MemorySpace space, DataType dtype, int64_t rows, int64_t cols,
               adapter::AllocationExtents& extents, int64_t valid_cols = 0) {
  const auto base = std::make_shared<ir::Var>(name, ir::GetPtrType(), span);
  const uint64_t bytes = rows * cols * dtype.GetByte();
  extents.emplace(base.get(), bytes);
  const auto ref = std::make_shared<ir::MemRef>(base, 0, bytes, span);
  auto view = ir::tile_view_semantics::GetImplicitTileView({Index(rows), Index(cols)}, space);
  if (valid_cols) view.valid_shape[1] = Index(valid_cols);
  const auto type = std::make_shared<ir::TileType>(std::vector<int64_t>{rows, cols}, dtype, ref, view, space);
  return std::make_shared<ir::Var>(name, type, span);
}

void CheckBlockedNzLoad() {
  adapter::AllocationExtents extents;
  const auto mat = Box("mat", ir::MemorySpace::Mat, DataType::INT8, 96, 64, extents);
  const auto ref = ir::GetTypeMemRef(mat->GetType()).value();
  const auto tuple = [](const std::vector<int64_t>& values) {
    std::vector<ir::ExprPtr> dims;
    for (const auto value : values) dims.push_back(Index(value));
    return std::make_shared<ir::MakeTuple>(dims, span);
  };
  const auto shape = std::vector<int64_t>{2, 6, 8, 16, 32};
  const auto stride = std::vector<int64_t>{24576, 4096, 512, 32, 1};
  const auto offset = std::vector<int64_t>{1, 2, 2, 0, 0};
  const auto partition = std::vector<int64_t>{1, 2, 6, 16, 32};
  const auto query = [&](const std::vector<int64_t>& strides, const std::vector<int64_t>& offsets,
                         const std::vector<int64_t>& valid, bool pinned = false) {
    const ir::TensorView view(strides, ir::TensorLayout::NZ);
    const auto tensor = std::make_shared<ir::TensorType>(shape, DataType::INT8, std::nullopt, view);
    const auto src = std::make_shared<ir::Var>("src", tensor, span);
    const auto load =
        Call("tile.load", mat->GetType(), {src, tuple(offsets), tuple(partition), tuple(valid)});
    const auto function =
        Kernel({ir::CreateAllocStatement(ref, ir::MemorySpace::Mat, pinned), Assign(mat, load)});
    const auto& backend = pypto::backend::Backend910::Instance();
    const auto sites = adapter::CollectOperationSites(function, backend);
    const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
    const auto& site = sites.back();
    return analysis.Describe(site, site.effects.slots.back(), Direction::Write, {}).bytes;
  };
  const auto runs = query(stride, offset, partition);
  assert(runs && runs->size() == 1 && runs->front().offset == 0 && runs->front().width == 6144);
  assert(!query(stride, offset, partition, true));
  assert(!query({24576, 4096, 512, 32, 2}, offset, partition));
  assert(!query({24576, 3072, 512, 32, 1}, offset, partition));
  assert(!query(stride, {1, 2, 3, 0, 0}, partition));
  assert(!query(stride, {1, 2, 2, 0, 1}, partition));
  assert(!query(stride, offset, {1, 2, 5, 16, 32}));
  assert(!query(stride, offset, {1, 2, 6, 16, 16}));
}

void CheckNzTransfer(bool tail) {
  const auto k = std::make_shared<ir::Var>("k", std::make_shared<ir::ScalarType>(DataType::INDEX), span);
  const auto tensor =
      std::make_shared<ir::TensorType>(std::vector<int64_t>{96, 192}, DataType::INT8, std::nullopt);
  const auto src = std::make_shared<ir::Var>("src", tensor, span);
  adapter::AllocationExtents extents;
  const auto valid_cols = tail ? 48 : 64;
  const auto mat = Box("mat", ir::MemorySpace::Mat, DataType::INT8, 96, 64, extents, valid_cols);
  const auto right = Box("right", ir::MemorySpace::Right, DataType::INT8, 32, 64, extents);
  const auto load = Call(
      "tile.load", mat->GetType(),
      {src, Tuple(Index(0), Index(0)), Tuple(Index(96), Index(64)), Tuple(Index(96), Index(valid_cols))});
  const auto extract =
      Call("tile.extract", right->GetType(), {mat, Scale(k, 32), Index(0), Tuple(Index(32), Index(64))});
  const auto function = Kernel({Assign(mat, load), Assign(right, extract)});
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
  const auto& site = sites.back();
  const auto query = [&](Direction direction, const adapter::VisitFacts& facts) {
    return analysis
        .Describe(site, site.effects.slots.at(direction == Direction::Read ? 0 : 1), direction, facts)
        .bytes;
  };
  const auto load_bytes =
      analysis.Describe(sites.front(), sites.front().effects.slots.back(), Direction::Write, {}).bytes;
  if (tail) {
    assert(!load_bytes && !query(Direction::Read, {{{k.get(), 2}}}) &&
           !query(Direction::Write, {{{k.get(), 2}}}));
    return;
  }
  assert(load_bytes && load_bytes->size() == 1 && load_bytes->front().width == 6144);
  for (uint64_t block : {0, 1, 2}) {
    const adapter::VisitFacts facts{{{k.get(), static_cast<int64_t>(block)}}};
    const auto runs = query(Direction::Read, facts);
    assert(runs && runs->size() == 1);
    std::set<uint64_t> actual;
    for (const auto& run : *runs) {
      for (uint64_t stripe = 0; stripe < run.count; ++stripe) {
        for (uint64_t byte = 0; byte < run.width; ++byte)
          actual.insert(run.offset + stripe * run.pitch + byte);
      }
    }
    // Enumerate the NZ address of each INT8 element independently of the
    // stripe representation. In particular, the row gap must be absent.
    std::set<uint64_t> expected;
    for (uint64_t row = block * 32; row < (block + 1) * 32; ++row) {
      for (uint64_t col = 0; col < 64; ++col) expected.insert(((col / 32) * 96 + row) * 32 + col % 32);
    }
    assert(actual == expected);
    const auto write = query(Direction::Write, facts);
    assert(write && write->size() == 1 && write->front().offset == 0 && write->front().width == 2048);
  }
  assert(!query(Direction::Read, {}));
  assert(!query(Direction::Read, {{{k.get(), 3}}}));
}

void CheckMadGeometry(DataType dtype, int64_t k, int64_t valid_rows, int64_t valid_cols,
                      std::optional<uint64_t> expected_bytes) {
  adapter::AllocationExtents extents;
  const auto left = Box("left", ir::MemorySpace::Left, dtype, 16, k, extents);
  const auto right = Box("right", ir::MemorySpace::Right, dtype, k, 32, extents);
  const auto acc = Box("acc", ir::MemorySpace::Acc, DataType::FP32, 16, 32, extents);
  const auto result = std::make_shared<ir::Var>("result", acc->GetType(), span);
  const auto pred = std::make_shared<ir::Var>("p", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
  const auto create = [&](const ir::VarPtr& value, int64_t rows, int64_t cols) {
    return Assign(value, Call("tile.create", value->GetType(), {Tuple(Index(rows), Index(cols))}));
  };
  const auto narrow = [&](const ir::VarPtr& value, int64_t rows, int64_t cols) {
    const auto type = ir::As<ir::TileType>(value->GetType());
    auto view = ir::tile_view_semantics::GetEffectiveTileView(*type);
    view.valid_shape = {Index(rows), Index(cols)};
    const auto narrowed =
        std::make_shared<ir::TileType>(type->shape_, dtype, type->memref_, view, type->memory_space_);
    return std::make_shared<ir::Var>("narrow", narrowed, span);
  };
  const auto lhs = narrow(left, valid_rows, k);
  const auto rhs = narrow(right, k, valid_cols);
  const auto alloc = [](const ir::VarPtr& value) {
    const auto tile = ir::As<ir::TileType>(value->GetType());
    return ir::CreateAllocStatement(ir::GetDefinedMemRef(tile), *tile->memory_space_);
  };
  const auto function =
      Kernel({alloc(left), alloc(right), alloc(acc), create(left, 16, k), create(right, k, 32),
              Assign(acc, Call("tile.matmul", acc->GetType(), {left, right})),
              Assign(lhs, Call("tile.set_validshape", lhs->GetType(), {left, Index(valid_rows), Index(k)})),
              Assign(rhs, Call("tile.set_validshape", rhs->GetType(), {right, Index(k), Index(valid_cols)})),
              Assign(result, Call("tile.matmul_acc", acc->GetType(), {acc, lhs, rhs, pred}))});
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
  const auto& site = sites.back();
  const auto& slot = site.effects.slots.front();
  const auto query = [&](Direction direction, const adapter::VisitFacts& facts) {
    return analysis.Describe(site, slot, direction, facts).bytes;
  };
  const adapter::VisitFacts init{{{pred.get(), 1}}};
  const adapter::VisitFacts accumulate{{{pred.get(), 0}}};
  assert(query(Direction::Read, init).value().empty());
  assert(!query(Direction::Read, {}));
  // The condition only selects the old Acc read. A partial input
  // cannot establish a full operand footprint even for an exact Acc prefix.
  for (const auto& facts : {init, accumulate, adapter::VisitFacts{}}) {
    for (size_t index : {1, 2}) {
      const auto input = analysis.Describe(site, site.effects.slots.at(index), Direction::Read, facts).bytes;
      if (expected_bytes && valid_rows == 16 && valid_cols == 32) {
        assert(input && input->size() == 1 && input->front().width == (index == 1 ? 512 : 1024));
      } else {
        assert(!input);
      }
    }
  }
  for (const auto& runs : {query(Direction::Read, accumulate), query(Direction::Write, init),
                           query(Direction::Write, accumulate), query(Direction::Write, {})}) {
    if (!expected_bytes) {
      assert(!runs);
      continue;
    }
    assert(runs && runs->size() == 1 && runs->front().offset == 0 && runs->front().count == 1 &&
           runs->front().width == *expected_bytes);
  }
}

void CheckMadPredicate() {
  const auto tile = [](ir::MemorySpace space, DataType dtype) {
    return std::make_shared<ir::TileType>(std::vector<int64_t>{16, 16}, dtype, std::nullopt, std::nullopt,
                                          space);
  };
  const auto acc = std::make_shared<ir::Var>("acc", tile(ir::MemorySpace::Acc, DataType::FP32), span);
  const auto lhs = std::make_shared<ir::Var>("lhs", tile(ir::MemorySpace::Left, DataType::FP16), span);
  const auto rhs = std::make_shared<ir::Var>("rhs", tile(ir::MemorySpace::Right, DataType::FP16), span);
  const auto pred = std::make_shared<ir::Var>("p", std::make_shared<ir::ScalarType>(DataType::BOOL), span);
  const auto result = std::make_shared<ir::Var>("result", acc->GetType(), span);
  const auto function =
      Kernel({Assign(result, Call("tile.matmul_acc", acc->GetType(), {acc, lhs, rhs, pred}))});
  const auto& backend = pypto::backend::Backend910::Instance();
  const auto sites = adapter::CollectOperationSites(function, backend);
  const adapter::AllocationExtents extents;
  const adapter::FootprintAnalysis analysis(backend, function, sites, extents);
  const auto& site = sites.front();
  const auto& slot = site.effects.slots.front();
  assert(slot.read.kind == adapter::Effect::If && slot.read.condition == pred && !slot.read.sense);
  const adapter::VisitFacts init{{{pred.get(), 1}}};
  const adapter::VisitFacts accumulate{{{pred.get(), 0}}};
  assert(analysis.Describe(site, slot, Direction::Read, init).bytes.value().empty());
  assert(!analysis.Describe(site, slot, Direction::Read, accumulate).bytes);
  assert(!analysis.Describe(site, slot, Direction::Read, {}).bytes);
  assert(!analysis.Describe(site, slot, Direction::Write, init).bytes);
  assert(!analysis.Describe(site, slot, Direction::Write, accumulate).bytes);
  assert(!analysis.Describe(site, slot, Direction::Write, {}).bytes);
}

}  // namespace

int main() {
  CheckRuns();
  CheckScalarAccess(false);
  CheckScalarAccess(true);
  CheckAlternatingRows();
  ir::PassContext context({}, ir::VerificationLevel::Basic, ir::DiagnosticPhase::None, {},
                          ir::MemoryPlanner::DsaRP, false, ir::kDefaultRuntimeKind, false);
  context.EnterContext();
  CheckDynamicDmaOrigin();
  CheckVecDeclarations();
  CheckConflictingJoin();
  CheckDynamicSliceDepth();
  CheckBlockedNzLoad();
  CheckRowSumWidth(true);
  CheckMadGeometry(DataType::BF16, 16, 16, 16, 1024);
  CheckMadGeometry(DataType::FP16, 16, 16, 32, 2048);
  CheckMadGeometry(DataType::BF16, 16, 1, 16, std::nullopt);
  CheckMadGeometry(DataType::FP16, 16, 16, 24, std::nullopt);
  CheckMadGeometry(DataType::INT8, 32, 16, 16, std::nullopt);
  CheckMadGeometry(DataType::FP16, 4096, 16, 16, std::nullopt);
  context.ExitContext();
  CheckSlots();
  CheckRowSumWidth(false);
  CheckNzTransfer(false);
  CheckNzTransfer(true);
  CheckMadPredicate();
}
