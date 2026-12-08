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

#include <cassert>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/exact_sync_chain.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_region_import.h"

namespace {

using pypto::DataType;
using pypto::ValueError;
using pypto::ir::Add;
using pypto::ir::AssignStmt;
using pypto::ir::BufferType;
using pypto::ir::BufferTypePtr;
using pypto::ir::CallPtr;
using pypto::ir::CompactMode;
using pypto::ir::ConstFloat;
using pypto::ir::ConstInt;
using pypto::ir::ControlFlowBody;
using pypto::ir::EvalStmt;
using pypto::ir::ExprPtr;
using pypto::ir::FloorMod;
using pypto::ir::ForKind;
using pypto::ir::ForStmt;
using pypto::ir::Function;
using pypto::ir::FunctionIRStage;
using pypto::ir::FunctionPtr;
using pypto::ir::FunctionType;
using pypto::ir::MakeTuple;
using pypto::ir::MemorySpace;
using pypto::ir::MemRef;
using pypto::ir::MultiBufferType;
using pypto::ir::OpRegistry;
using pypto::ir::PadValue;
using pypto::ir::ParamDirection;
using pypto::ir::PipeType;
using pypto::ir::ReturnStmt;
using pypto::ir::ScalarType;
using pypto::ir::SeqStmts;
using pypto::ir::Span;
using pypto::ir::StmtPtr;
using pypto::ir::TensorType;
using pypto::ir::TileLayout;
using pypto::ir::Var;
using pypto::ir::VarPtr;
using pypto::ir::VoidType;
using pypto::ir::sync::AnalyzeCompactSync;
using pypto::ir::sync::AnalyzeConservativeSync;
using pypto::ir::sync::AnalyzeExactFiniteVecSync;
using pypto::ir::sync::AnalyzeExactStructuredSyncChain;
using pypto::ir::sync::AnalyzeLocalRegionPrefixes;
using pypto::ir::sync::CompactSyncInput;
using pypto::ir::sync::ConservativeSyncAnalysis;
using pypto::ir::sync::ExactFiniteVecSync;
using pypto::ir::sync::GmAliasPartition;
using pypto::ir::sync::ImportPlacedSync;
using pypto::ir::sync::SyncExternalPolicy;
using pypto::ir::sync::SyncGmSeparation;
using pypto::ir::sync::SyncRegionImport;

const Span kSpan = Span::unknown();

ExprPtr Idx(int64_t v) { return std::make_shared<ConstInt>(v, DataType::INDEX, kSpan); }

ExprPtr Tuple(std::vector<ExprPtr> elems) { return std::make_shared<MakeTuple>(std::move(elems), kSpan); }

BufferTypePtr VecType(int64_t rows, int64_t cols, DataType dtype = DataType::FP32,
                      std::vector<int64_t> valid = {}, PadValue pad = PadValue::null) {
  if (valid.empty()) valid = {rows, cols};
  return std::make_shared<BufferType>(std::vector<int64_t>{rows, cols}, dtype, MemorySpace::Vec,
                                      std::move(valid), TileLayout::row_major, TileLayout::none_box, 512,
                                      pad, CompactMode::null);
}

VarPtr GmParam(const std::string& name, int64_t rows, int64_t cols, DataType dtype = DataType::FP32,
               pypto::ir::MemRefPtr memref = nullptr) {
  auto t = memref ? std::make_shared<TensorType>(std::vector<ExprPtr>{Idx(rows), Idx(cols)}, dtype,
                                                 std::move(memref))
                  : std::make_shared<TensorType>(std::vector<ExprPtr>{Idx(rows), Idx(cols)}, dtype);
  return std::make_shared<Var>(name, t, kSpan);
}

std::pair<VarPtr, StmtPtr> AllocVec(const std::string& name, const BufferTypePtr& type, ExprPtr addr,
                                    std::vector<ExprPtr> dyn_valid = {}) {
  auto var = std::make_shared<Var>(name, type, kSpan);
  auto call = OpRegistry::GetInstance().CreateInternal(
      "buffer.alloc", {Tuple(std::move(dyn_valid)), std::move(addr)}, {}, type, kSpan);
  return {var, std::make_shared<AssignStmt>(var, call, kSpan)};
}

std::pair<VarPtr, StmtPtr> AllocVec(const std::string& name, const BufferTypePtr& type, int64_t addr,
                                    std::vector<ExprPtr> dyn_valid = {}) {
  return AllocVec(name, type, Idx(addr), std::move(dyn_valid));
}

StmtPtr LoadVec(const VarPtr& gm, const VarPtr& dst, int64_t rows, int64_t cols, ExprPtr row_off = nullptr,
                ExprPtr col_off = nullptr) {
  auto call = OpRegistry::GetInstance().Create(
      "buffer.load",
      {gm, Tuple({row_off ? row_off : Idx(0), col_off ? col_off : Idx(0)}), Tuple({Idx(rows), Idx(cols)}),
       dst},
      {}, kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

StmtPtr StoreVec(const VarPtr& src, const VarPtr& gm, int64_t rows, int64_t cols, ExprPtr row_off = nullptr,
                 ExprPtr col_off = nullptr) {
  auto call = OpRegistry::GetInstance().Create(
      "buffer.store",
      {src, Tuple({row_off ? row_off : Idx(0), col_off ? col_off : Idx(0)}), Tuple({Idx(rows), Idx(cols)}),
       gm},
      {}, kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

StmtPtr VecAdd(const VarPtr& a, const VarPtr& b, const VarPtr& dst) {
  auto call = OpRegistry::GetInstance().Create("buffer.add", {a, b, dst}, {}, kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

FunctionPtr MakeAivFunc(const std::string& name, std::vector<VarPtr> params, std::vector<StmtPtr> stmts,
                        std::vector<ParamDirection> dirs = {}) {
  if (dirs.empty()) dirs.assign(params.size(), ParamDirection::In);
  stmts.push_back(std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan));
  auto body = std::make_shared<SeqStmts>(std::move(stmts), kSpan);
  auto fn = std::make_shared<Function>(name, std::move(params), std::move(dirs),
                                       std::vector<pypto::ir::TypePtr>{}, body, kSpan, FunctionType::AIV,
                                       std::nullopt, std::nullopt, std::vector<std::pair<std::string, std::any>>{},
                                       false, FunctionIRStage::Buffer);
  return fn;
}

void AssertSameConservative(const ConservativeSyncAnalysis& a, const ConservativeSyncAnalysis& b) {
  assert(a.Sites().size() == b.Sites().size());
  assert(a.StorageDomains().size() == b.StorageDomains().size());
  for (size_t i = 0; i < a.StorageDomains().size(); ++i) {
    assert(a.StorageDomains()[i].id == b.StorageDomains()[i].id);
    assert(a.StorageDomains()[i].space == b.StorageDomains()[i].space);
    assert(a.StorageDomains()[i].enclosure.has_value() == b.StorageDomains()[i].enclosure.has_value());
    if (a.StorageDomains()[i].enclosure) {
      assert(a.StorageDomains()[i].enclosure->begin == b.StorageDomains()[i].enclosure->begin);
      assert(a.StorageDomains()[i].enclosure->end == b.StorageDomains()[i].enclosure->end);
    }
  }
  for (size_t i = 0; i < a.Sites().size(); ++i) {
    assert(a.Sites()[i].cut == b.Sites()[i].cut);
    assert(a.Sites()[i].pipe == b.Sites()[i].pipe);
    assert(a.Sites()[i].effects == b.Sites()[i].effects);
    assert(a.Sites()[i].source_pipes == b.Sites()[i].source_pipes);
    assert(a.Sites()[i].required_source_pipes == b.Sites()[i].required_source_pipes);
    assert(a.Sites()[i].refreshed_domains == b.Sites()[i].refreshed_domains);
  }
  assert(a.ExitEffects() == b.ExitEffects());
}

void AssertSameCompactInput(const CompactSyncInput& a, const CompactSyncInput& b) {
  assert(a.storage.size() == b.storage.size());
  assert(a.segments.size() == b.segments.size());
  for (size_t i = 0; i < a.storage.size(); ++i) {
    assert(a.storage[i].space == b.storage[i].space);
    assert(a.storage[i].address == b.storage[i].address);
    assert(a.storage[i].bytes == b.storage[i].bytes);
    assert(a.storage[i].slot_count == b.storage[i].slot_count);
    assert(a.storage[i].slot_bytes == b.storage[i].slot_bytes);
  }
  for (size_t i = 0; i < a.segments.size(); ++i) {
    assert(a.segments[i].count == b.segments[i].count);
    assert(a.segments[i].sites.size() == b.segments[i].sites.size());
    for (size_t s = 0; s < a.segments[i].sites.size(); ++s) {
      const auto& sa = a.segments[i].sites[s];
      const auto& sb = b.segments[i].sites[s];
      assert(sa.pipe == sb.pipe);
      assert(sa.accesses.size() == sb.accesses.size());
      for (size_t k = 0; k < sa.accesses.size(); ++k) {
        const auto& aa = sa.accesses[k];
        const auto& ab = sb.accesses[k];
        assert(aa.storage == ab.storage);
        assert(aa.write == ab.write);
        assert(aa.row == ab.row && aa.column == ab.column);
        assert(aa.row_step == ab.row_step && aa.column_step == ab.column_step);
        assert(aa.rows == ab.rows && aa.columns == ab.columns);
        assert(aa.after_first == ab.after_first);
        assert(aa.exact_footprint == ab.exact_footprint);
        assert(aa.slot_first == ab.slot_first && aa.slot_step == ab.slot_step);
        assert(aa.physical_interval == ab.physical_interval);
      }
    }
  }
}

void AssertSameFiniteVec(const ExactFiniteVecSync& a, const ExactFiniteVecSync& b) {
  assert(a.cases.size() == b.cases.size());
  assert(a.has_imprecise_operands == b.has_imprecise_operands);
  for (size_t i = 0; i < a.cases.size(); ++i) {
    assert(a.cases[i].occurrences.size() == b.cases[i].occurrences.size());
    assert(a.cases[i].possible_conflicts == b.cases[i].possible_conflicts);
    assert(a.cases[i].order.demands == b.cases[i].order.demands);
    assert(a.cases[i].order.generators == b.cases[i].order.generators);
    for (size_t o = 0; o < a.cases[i].occurrences.size(); ++o) {
      const auto& oa = a.cases[i].occurrences[o];
      const auto& ob = b.cases[i].occurrences[o];
      assert(oa.cut == ob.cut);
      assert(oa.pipe == ob.pipe);
      assert(oa.local_effects.size() == ob.local_effects.size());
      for (size_t e = 0; e < oa.local_effects.size(); ++e) {
        assert(oa.local_effects[e].space == ob.local_effects[e].space);
        assert(oa.local_effects[e].write == ob.local_effects[e].write);
        assert(oa.local_effects[e].definite.has_value() == ob.local_effects[e].definite.has_value());
        if (oa.local_effects[e].definite) {
          assert(oa.local_effects[e].definite->begin == ob.local_effects[e].definite->begin);
          assert(oa.local_effects[e].definite->end == ob.local_effects[e].definite->end);
        }
        assert(oa.local_effects[e].possible.has_value() == ob.local_effects[e].possible.has_value());
        if (oa.local_effects[e].possible) {
          assert(oa.local_effects[e].possible->begin == ob.local_effects[e].possible->begin);
          assert(oa.local_effects[e].possible->end == ob.local_effects[e].possible->end);
        }
      }
    }
  }
}

template <typename Fn>
bool ThrowsValueError(Fn&& fn) {
  try {
    fn();
    return false;
  } catch (const ValueError&) {
    return true;
  }
}

// 1. Partial rows (valid_shape + buffer.set_validshape).
void TestPartialRowsAndDynamicValid() {
  auto dyn_t = VecType(8, 8, DataType::FP32, {-1, 8});
  auto gm0 = GmParam("in0", 8, 8);
  auto gm1 = GmParam("out0", 8, 8);
  auto [a, alloc_a] = AllocVec("a", dyn_t, 0, {Idx(4)});
  auto set_valid = std::make_shared<EvalStmt>(
      OpRegistry::GetInstance().Create("buffer.set_validshape", {a, Tuple({Idx(2), Idx(8)})}, {}, kSpan),
      kSpan);
  auto fn = MakeAivFunc("partial_rows", {gm0, gm1},
                        {alloc_a, LoadVec(gm0, a, 4, 8), set_valid, StoreVec(a, gm1, 2, 8)});

  SyncRegionImport shared(fn, "a2a3");
  const auto& resolver = shared.Resolver();
  const auto* view = resolver.ViewOf(a);
  assert(view && view->byte_hull);
  assert(!view->static_full_valid);
  assert(resolver.OverlapsDynamicValid(MemorySpace::Vec, *view->byte_hull));
  assert(!resolver.ExactFullWindow(a).has_value());

  const auto standalone = AnalyzeConservativeSync(fn, "a2a3");
  const auto via_shared = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, false, true, {}, std::nullopt,
                                                  true, nullptr, false, false, {}, {}, &shared);
  AssertSameConservative(standalone, via_shared);
  // Independent expected facts: Vec enclosure [0, 256), MTE2 load -> MTE3 store dependency.
  bool found_vec_0_256 = false;
  for (const auto& dom : via_shared.StorageDomains()) {
    if (dom.space == MemorySpace::Vec && dom.enclosure && dom.enclosure->begin == 0 &&
        dom.enclosure->end == 256) {
      found_vec_0_256 = true;
    }
  }
  assert(found_vec_0_256);
  assert(via_shared.Sites().size() == 2);
  assert(via_shared.Sites()[0].pipe == PipeType::MTE2);
  assert(via_shared.Sites()[1].pipe == PipeType::MTE3);
  assert((via_shared.Sites()[1].required_source_pipes == std::vector<PipeType>{PipeType::MTE2}));
}

// 2. Aliases (buffer.subview, buffer.reshape, GM formal aliases with shared MemRef).
void TestAliasesAndGmFormals() {
  auto base_var = std::make_shared<Var>("gm_base", std::make_shared<ScalarType>(DataType::INDEX), kSpan);
  auto mr = std::make_shared<MemRef>(base_var, int64_t{0}, uint64_t{256}, kSpan);
  auto gm0 = GmParam("in0", 8, 8, DataType::FP32, mr);
  auto gm1 = GmParam("in1", 8, 8, DataType::FP32, mr);
  auto gm2 = GmParam("out0", 8, 16);

  auto full_t = VecType(8, 8, DataType::FP32);
  auto sub_t = VecType(4, 8, DataType::FP32);
  auto reshaped_t = VecType(2, 16, DataType::FP32);
  auto [a, alloc_a] = AllocVec("a", full_t, 0);
  auto sub = std::make_shared<Var>("sub", sub_t, kSpan);
  auto sub_stmt = std::make_shared<AssignStmt>(
      sub,
      OpRegistry::GetInstance().CreateInternal("buffer.subview",
                                               {a, Tuple({Idx(0), Idx(0)}), Tuple({Idx(4), Idx(8)})}, {},
                                               sub_t, kSpan),
      kSpan);
  auto rsh = std::make_shared<Var>("rsh", reshaped_t, kSpan);
  auto rsh_stmt = std::make_shared<AssignStmt>(
      rsh, OpRegistry::GetInstance().CreateInternal("buffer.reshape", {sub}, {}, reshaped_t, kSpan), kSpan);
  auto [b, alloc_b] = AllocVec("b", reshaped_t, 1024);

  auto fn = MakeAivFunc("aliases", {gm0, gm1, gm2},
                        {alloc_a, sub_stmt, rsh_stmt, alloc_b, LoadVec(gm0, a, 8, 8),
                         VecAdd(rsh, rsh, b), StoreVec(b, gm2, 2, 16)},
                        {ParamDirection::In, ParamDirection::In, ParamDirection::Out});

  SyncRegionImport shared(fn, "a2a3");
  const auto& formals = shared.GmFormals();
  assert(formals.size() == 3);
  assert(formals[0].param_index == 0 && !formals[0].unique_base);
  assert(formals[1].param_index == 1 && !formals[1].unique_base);
  assert(formals[2].param_index == 2 && formals[2].unique_base);

  const auto standalone_cons = AnalyzeConservativeSync(fn, "a2a3");
  const auto shared_cons = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, false, true, {}, std::nullopt,
                                                   true, nullptr, false, false, {}, {}, &shared);
  AssertSameConservative(standalone_cons, shared_cons);

  const auto standalone_compact = ImportPlacedSync(fn, true, "a2a3");
  const auto shared_compact =
      ImportPlacedSync(fn, true, "a2a3", {}, std::nullopt, nullptr, SyncExternalPolicy::Geometry, &shared);
  AssertSameCompactInput(standalone_compact, shared_compact);
  // Independent expected byte intervals and access modes:
  // load writes Vec [0, 256), add reads Vec [0, 128) and writes Vec [1024, 1152), store reads Vec [1024, 1152).
  assert(shared_compact.segments.size() == 1 && shared_compact.segments[0].sites.size() == 3);
  const auto& s_load = shared_compact.segments[0].sites[0];
  const auto& s_add = shared_compact.segments[0].sites[1];
  const auto& s_store = shared_compact.segments[0].sites[2];
  assert(s_load.pipe == PipeType::MTE2 && s_add.pipe == PipeType::V && s_store.pipe == PipeType::MTE3);
  bool load_wrote_0_256 = false;
  for (const auto& acc : s_load.accesses) {
    if (shared_compact.storage[acc.storage].space == MemorySpace::Vec) {
      assert(acc.write && acc.physical_interval == std::make_pair(int64_t{0}, int64_t{256}));
      load_wrote_0_256 = true;
    }
  }
  assert(load_wrote_0_256);
  bool add_read_0_128 = false, add_wrote_1024_1152 = false;
  for (const auto& acc : s_add.accesses) {
    if (shared_compact.storage[acc.storage].space == MemorySpace::Vec) {
      if (!acc.write && acc.physical_interval == std::make_pair(int64_t{0}, int64_t{128})) add_read_0_128 = true;
      if (acc.write && acc.physical_interval == std::make_pair(int64_t{1024}, int64_t{1152}))
        add_wrote_1024_1152 = true;
    }
  }
  assert(add_read_0_128 && add_wrote_1024_1152);
  bool store_read_1024_1152 = false;
  for (const auto& acc : s_store.accesses) {
    if (shared_compact.storage[acc.storage].space == MemorySpace::Vec) {
      assert(!acc.write && acc.physical_interval == std::make_pair(int64_t{1024}, int64_t{1152}));
      store_read_1024_1152 = true;
    }
  }
  assert(store_read_1024_1152);
  assert(shared_cons.Sites().size() == 3);
  assert((shared_cons.Sites()[1].required_source_pipes == std::vector<PipeType>{PipeType::MTE2}));
  assert((shared_cons.Sites()[2].required_source_pipes ==
          std::vector<PipeType>{PipeType::V, PipeType::MTE2}) ||
         (shared_cons.Sites()[2].required_source_pipes ==
          std::vector<PipeType>{PipeType::MTE2, PipeType::V}));
}

// 3. Rotating slots (buffer.alloc_multi + buffer.slot).
void TestRotatingSlots() {
  auto elem_t = VecType(8, 8, DataType::FP32);
  auto multi_t = std::make_shared<MultiBufferType>(elem_t, 2);
  auto gm0 = GmParam("in0", 32, 8);
  auto gm1 = GmParam("out0", 32, 8);

  auto mbuf = std::make_shared<Var>("mbuf", multi_t, kSpan);
  auto alloc_multi = std::make_shared<AssignStmt>(
      mbuf, OpRegistry::GetInstance().CreateInternal("buffer.alloc_multi", {Tuple({}), Idx(0)}, {}, multi_t,
                                                     kSpan),
      kSpan);

  auto iv = std::make_shared<Var>("i", std::make_shared<ScalarType>(DataType::INDEX), kSpan);
  auto slot_idx = std::make_shared<FloorMod>(iv, Idx(2), DataType::INDEX, kSpan);
  auto slot_var = std::make_shared<Var>("s", elem_t, kSpan);
  auto slot_stmt = std::make_shared<AssignStmt>(
      slot_var, OpRegistry::GetInstance().CreateInternal("buffer.slot", {mbuf, slot_idx}, {}, elem_t, kSpan),
      kSpan);
  auto [dst, alloc_dst] = AllocVec("dst", elem_t, 2048);
  auto loop_body = std::make_shared<ControlFlowBody>(
      std::make_shared<SeqStmts>(
          std::vector<StmtPtr>{slot_stmt, LoadVec(gm0, slot_var, 8, 8), VecAdd(slot_var, slot_var, dst),
                               StoreVec(dst, gm1, 8, 8)},
          kSpan),
      std::vector<ExprPtr>{}, kSpan);
  auto loop = std::make_shared<ForStmt>(iv, Idx(0), Idx(4), Idx(1), std::vector<pypto::ir::IterArgPtr>{},
                                        loop_body, std::vector<VarPtr>{}, kSpan, ForKind::Sequential);

  auto fn = MakeAivFunc("rotating_slots", {gm0, gm1}, {alloc_multi, alloc_dst, loop},
                        {ParamDirection::In, ParamDirection::Out});

  SyncRegionImport shared(fn, "a2a3");
  const auto standalone_compact = ImportPlacedSync(fn, true, "a2a3");
  const auto shared_compact =
      ImportPlacedSync(fn, true, "a2a3", {}, std::nullopt, nullptr, SyncExternalPolicy::Geometry, &shared);
  AssertSameCompactInput(standalone_compact, shared_compact);
  // Independent expected rotating multi-buffer storage roots & site access modes.
  bool found_multi = false, found_dst = false;
  for (const auto& root : shared.Resolver().Roots()) {
    if (root.space == MemorySpace::Vec && root.address == 0 && root.slot_count == 2 && root.slot_bytes == 256)
      found_multi = true;
    if (root.space == MemorySpace::Vec && root.address == 2048 && root.slot_count == 1 && root.bytes == 256)
      found_dst = true;
  }
  assert(found_multi && found_dst);
  assert(shared_compact.segments.size() == 1 && shared_compact.segments[0].count == 4);
  bool saw_rotating_write = false, saw_rotating_read = false, saw_dst_write = false;
  for (const auto& acc : shared_compact.segments[0].sites[0].accesses) {
    if (shared_compact.storage[acc.storage].space == MemorySpace::Vec && acc.write && acc.slot_step == 1)
      saw_rotating_write = true;
  }
  for (const auto& acc : shared_compact.segments[0].sites[1].accesses) {
    if (shared_compact.storage[acc.storage].space == MemorySpace::Vec) {
      if (!acc.write && acc.slot_step == 1) saw_rotating_read = true;
      if (acc.write && acc.physical_interval == std::make_pair(int64_t{2048}, int64_t{2304}))
        saw_dst_write = true;
    }
  }
  assert(saw_rotating_write && saw_rotating_read && saw_dst_write);
  const auto standalone_res = AnalyzeCompactSync(standalone_compact);
  const auto shared_res = AnalyzeCompactSync(shared_compact);
  assert(standalone_res.ExportCrossingDemands() == shared_res.ExportCrossingDemands());

  const auto standalone_cons = AnalyzeLocalRegionPrefixes(fn, "a2a3", {}, std::nullopt);
  const auto shared_cons =
      AnalyzeLocalRegionPrefixes(fn, "a2a3", {}, std::nullopt, {}, {}, nullptr, false, &shared);
  AssertSameConservative(standalone_cons, shared_cons);
}

// 4. Scalar-point accesses (buffer.read/buffer.write) + padded-DMA inner-bound witness (ChainWitness).
void TestScalarPointAndChainWitness() {
  auto carrier_t = VecType(1, 8, DataType::FP32);
  auto gm0 = GmParam("in0", 1, 8);
  auto gm1 = GmParam("out0", 1, 8);
  auto [buf, alloc_buf] = AllocVec("buf", carrier_t, 64);

  auto load_stmt = LoadVec(gm0, buf, 1, 8);
  auto scalar_var = std::make_shared<Var>("val", std::make_shared<ScalarType>(DataType::FP32), kSpan);
  auto read_call =
      OpRegistry::GetInstance().Create("buffer.read", {buf, Tuple({Idx(0), Idx(3)})}, {}, kSpan);
  auto read_stmt = std::make_shared<AssignStmt>(scalar_var, read_call, kSpan);
  auto write_call = OpRegistry::GetInstance().Create(
      "buffer.write", {buf, Tuple({Idx(0), Idx(0)}), scalar_var}, {}, kSpan);
  auto write_stmt = std::make_shared<EvalStmt>(write_call, kSpan);
  auto store_stmt = StoreVec(buf, gm1, 1, 8);

  auto fn = MakeAivFunc("scalar_chain", {gm0, gm1}, {alloc_buf, load_stmt, read_stmt, write_stmt, store_stmt},
                        {ParamDirection::In, ParamDirection::Out});

  SyncRegionImport shared(fn, "a2a3");
  const auto w_load = shared.ChainWitness(load_stmt, pypto::ir::As<pypto::ir::Call>(
                                                         pypto::ir::As<EvalStmt>(load_stmt)->expr_));
  assert(w_load && w_load->pipe == PipeType::MTE2 && w_load->begin == 64 && w_load->end == 68 &&
         w_load->write);
  const auto w_read = shared.ChainWitness(read_stmt, read_call);
  assert(w_read && w_read->pipe == PipeType::S && w_read->begin == 64 + 3 * 4 &&
         w_read->end == 64 + 4 * 4 && !w_read->write);
  const auto w_write = shared.ChainWitness(write_stmt, write_call);
  assert(w_write && w_write->pipe == PipeType::S && w_write->begin == 64 && w_write->end == 68 &&
         w_write->write);

  // Validate chain contract on unbounded shared import.
  shared.ValidateChainContract();
  const SyncRegionImport standalone_import(fn, "a2a3");
  standalone_import.ValidateChainContract();
  const auto l1 = standalone_import.ChainWitness(read_stmt, read_call);
  const auto l2 = shared.ChainWitness(read_stmt, read_call);
  assert(l1 && l2 && l1->pipe == l2->pipe && l1->begin == l2->begin && l1->end == l2->end &&
         l1->write == l2->write);

  // Compare AnalyzeExactStructuredSyncChain standalone vs shared.
  auto write0 = std::make_shared<EvalStmt>(
      OpRegistry::GetInstance().Create(
          "buffer.write",
          {buf, Tuple({Idx(0), Idx(0)}), std::make_shared<ConstFloat>(1.0, DataType::FP32, kSpan)}, {},
          kSpan),
      kSpan);
  auto fn_chain =
      MakeAivFunc("structured_chain", {gm0, gm1}, {alloc_buf, load_stmt, write0, store_stmt},
                  {ParamDirection::In, ParamDirection::Out});
  SyncRegionImport shared_chain(fn_chain, "a2a3");
  const auto c_standalone = AnalyzeExactStructuredSyncChain(fn_chain, "a2a3");
  const auto c_shared = AnalyzeExactStructuredSyncChain(fn_chain, "a2a3", &shared_chain);
  assert(c_standalone.Adjacencies().size() == 2 && c_shared.Adjacencies().size() == 2);
  for (size_t i = 0; i < c_standalone.Adjacencies().size(); ++i) {
    assert(c_standalone.Adjacencies()[i].target == c_shared.Adjacencies()[i].target);
    assert(c_standalone.Adjacencies()[i].source_pipe == c_shared.Adjacencies()[i].source_pipe);
    assert(c_standalone.Adjacencies()[i].target_pipe == c_shared.Adjacencies()[i].target_pipe);
    assert(c_standalone.Adjacencies()[i].conflicting_bytes == c_shared.Adjacencies()[i].conflicting_bytes);
  }
  // Independent expected adjacencies: MTE2->S on [64, 68), S->MTE3 on [64, 68).
  assert(c_shared.Adjacencies()[0].source_pipe == PipeType::MTE2 &&
         c_shared.Adjacencies()[0].target_pipe == PipeType::S &&
         c_shared.Adjacencies()[0].conflicting_bytes == std::make_pair(int64_t{64}, int64_t{68}));
  assert(c_shared.Adjacencies()[1].source_pipe == PipeType::S &&
         c_shared.Adjacencies()[1].target_pipe == PipeType::MTE3 &&
         c_shared.Adjacencies()[1].conflicting_bytes == std::make_pair(int64_t{64}, int64_t{68}));

  // ValidateChainContract must reject a SyncRegionImport carrying unexported caller bounds.
  SyncRegionImport bounded_import(fn_chain, "a2a3", {{0, {0, 0}}});
  assert(ThrowsValueError([&] { bounded_import.ValidateChainContract(); }));
}

// 5. Implicit scratch (buffer.row_expand_mul uses implicit Vec scratch on a2a3).
void TestImplicitScratch() {
  auto src_t = VecType(8, 8, DataType::FP32);
  auto col_t = std::make_shared<BufferType>(std::vector<int64_t>{8, 1}, DataType::FP32, MemorySpace::Vec,
                                            std::vector<int64_t>{8, 1}, TileLayout::col_major,
                                            TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  auto gm0 = GmParam("in0", 8, 8);
  auto [a, alloc_a] = AllocVec("a", src_t, 0);
  auto [col, alloc_col] = AllocVec("col", col_t, 1024);
  auto [dst, alloc_dst] = AllocVec("dst", src_t, 2048);
  auto row_mul_call = OpRegistry::GetInstance().Create("buffer.row_expand_mul", {a, col, dst}, {}, kSpan);
  auto row_mul_stmt = std::make_shared<EvalStmt>(row_mul_call, kSpan);
  auto fn = MakeAivFunc("implicit_scratch", {gm0},
                        {alloc_a, alloc_col, alloc_dst, LoadVec(gm0, a, 8, 8), row_mul_stmt},
                        {ParamDirection::In});

  SyncRegionImport shared(fn, "a2a3");
  const auto& op = shared.QualifyCall(row_mul_call);
  assert(!op.Implementation().ImplicitEffects().empty());
  assert(ThrowsValueError([&] { (void)shared.ChainWitness(row_mul_stmt, row_mul_call); }));

  const auto cons_standalone = AnalyzeConservativeSync(fn, "a2a3");
  const auto cons_shared = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, false, true, {}, std::nullopt,
                                                   true, nullptr, false, false, {}, {}, &shared);
  AssertSameConservative(cons_standalone, cons_shared);

  const auto fv_standalone = AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt);
  const auto fv_shared = AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, {}, false, false, &shared);
  AssertSameFiniteVec(fv_standalone, fv_shared);
  // Independent expected demand endpoint: occurrence 0 (load, MTE2) -> occurrence 1 (row_expand_mul, V).
  assert(fv_shared.cases.size() == 1);
  assert((fv_shared.cases[0].order.demands == std::vector<pypto::ir::sync::Demand>{{0, 1}}));
}

// 6. Caller-dependent GM separation overlay on the SAME SyncRegionImport instance.
void TestCallerDependentGmSeparationOverlay() {
  auto t = VecType(8, 8, DataType::FP32);
  auto gm0 = GmParam("in0", 8, 8);
  auto gm1 = GmParam("out0", 8, 8);
  auto [a, alloc_a] = AllocVec("a", t, 0);
  auto [b, alloc_b] = AllocVec("b", t, 1024);
  auto fn = MakeAivFunc("gm_overlay", {gm0, gm1},
                        {alloc_a, alloc_b, LoadVec(gm0, a, 8, 8), VecAdd(a, a, b), StoreVec(b, gm1, 8, 8),
                         LoadVec(gm0, a, 8, 8)},
                        {ParamDirection::In, ParamDirection::Out});

  SyncRegionImport shared(fn, "a2a3");

  // ExactFiniteVecSync: non-isolated refuses due to possible GM alias conflict,
  // whereas isolated={0, 1} on the SAME SyncRegionImport succeeds identically to standalone.
  assert(ThrowsValueError([&] { (void)AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, {}); }));
  assert(ThrowsValueError([&] {
    (void)AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, {}, false, false, &shared);
  }));

  const std::set<size_t> iso{0, 1};
  const auto fv_iso_standalone = AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, iso);
  const auto fv_iso_shared =
      AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, iso, false, false, &shared);
  AssertSameFiniteVec(fv_iso_standalone, fv_iso_shared);
  assert(fv_iso_shared.cases.front().possible_conflicts == 0);
  // Independent expected demand endpoints with isolated GM:
  // 0: load0(a) -> 1: add(a->b) -> 2: store(b), and 1: add(a) -> 3: load1(a) (WAR on UB a),
  // with NO 2 -> 3 GM demand because gm0 and gm1 are isolated.
  assert((fv_iso_shared.cases.front().order.demands ==
          std::vector<pypto::ir::sync::Demand>{{0, 1}, {1, 2}, {1, 3}}));

  // ImportPlacedSync: disjoint_gm=false vs disjoint_gm=true on the SAME SyncRegionImport.
  const auto c_alias_standalone = ImportPlacedSync(fn, false, "a2a3");
  const auto c_alias_shared =
      ImportPlacedSync(fn, false, "a2a3", {}, std::nullopt, nullptr, SyncExternalPolicy::Geometry, &shared);
  AssertSameCompactInput(c_alias_standalone, c_alias_shared);

  const auto c_disjoint_standalone = ImportPlacedSync(fn, true, "a2a3");
  const auto c_disjoint_shared =
      ImportPlacedSync(fn, true, "a2a3", {}, std::nullopt, nullptr, SyncExternalPolicy::Geometry, &shared);
  AssertSameCompactInput(c_disjoint_standalone, c_disjoint_shared);
}

// 7, 8, 9. SSA constant address (188128 + 32), buffer.cmps 256B FP32 read granularity,
// and [8, 8] FP32 allocation with 1 valid row at 188,160.
void TestSsaAddressCmpsAndSingleValidRow() {
  auto eight_row_t = VecType(8, 8, DataType::FP32);
  auto one_valid_t = VecType(8, 8, DataType::FP32, {1, 8});
  auto mask_full_t = VecType(8, 32, DataType::UINT8, {8, 1});
  auto mask_one_t = VecType(8, 32, DataType::UINT8, {1, 1});
  auto gm0 = GmParam("in0", 8, 8);
  auto gm1 = GmParam("in1", 8, 8);

  // 7a. SSA address 188128 + 32 (= 188160) with safe buffer.add: resolved by SyncRegionImport::Resolver(),
  // accepted by conservative & finite_vec, while placed_sync_import::Allocate still requires ConstInt.
  {
    auto addr_var = std::make_shared<Var>("addr_expr", std::make_shared<ScalarType>(DataType::INDEX), kSpan);
    auto addr_stmt =
        std::make_shared<AssignStmt>(addr_var, std::make_shared<Add>(Idx(188128), Idx(32), DataType::INDEX, kSpan),
                                     kSpan);
    auto [a, alloc_a] = AllocVec("a", eight_row_t, addr_var);
    auto [b, alloc_b] = AllocVec("b", eight_row_t, 0);
    auto fn = MakeAivFunc("ssa_addr_add", {gm0}, {addr_stmt, alloc_a, alloc_b, LoadVec(gm0, a, 8, 8),
                                                  VecAdd(a, a, b)},
                          {ParamDirection::In});

    SyncRegionImport shared(fn, "a2a3");
    const auto hull = shared.Resolver().ByteHull(a);
    assert(hull && hull->begin == 188160 && hull->end == 188160 + 8 * 8 * 4);

    // Compact import must NOT weaken its ConstInt address gate.
    assert(ThrowsValueError([&] {
      (void)ImportPlacedSync(fn, true, "a2a3", {}, std::nullopt, nullptr, SyncExternalPolicy::Geometry,
                             &shared);
    }));

    const auto cons_standalone = AnalyzeConservativeSync(fn, "a2a3");
    const auto cons_shared = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, false, true, {}, std::nullopt,
                                                     true, nullptr, false, false, {}, {}, &shared);
    AssertSameConservative(cons_standalone, cons_shared);

    const auto fv_standalone = AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt);
    const auto fv_shared =
        AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, {}, false, false, &shared);
    AssertSameFiniteVec(fv_standalone, fv_shared);
    // Independent expected demand endpoint: occurrence 0 (load at 188160) -> occurrence 1 (add).
    assert(fv_shared.cases.size() == 1);
    assert((fv_shared.cases[0].order.demands == std::vector<pypto::ir::sync::Demand>{{0, 1}}));
  }

  // 7b + 8. SSA address 188128 + 32 (= 188160) with buffer.cmps (256B FP32 read granularity -> 188640 > 188416).
  {
    auto addr_var = std::make_shared<Var>("addr_expr", std::make_shared<ScalarType>(DataType::INDEX), kSpan);
    auto addr_stmt =
        std::make_shared<AssignStmt>(addr_var, std::make_shared<Add>(Idx(188128), Idx(32), DataType::INDEX, kSpan),
                                     kSpan);
    auto [a, alloc_a] = AllocVec("a", eight_row_t, addr_var);
    auto [m, alloc_m] = AllocVec("m", mask_full_t, 1024);
    auto cmps = std::make_shared<EvalStmt>(
        OpRegistry::GetInstance().Create(
            "buffer.cmps", {a, std::make_shared<ConstFloat>(0.0, DataType::FP32, kSpan), m},
            {{"cmp_type", 0}}, kSpan),
        kSpan);
    auto fn = MakeAivFunc("cmps_ssa_overflow", {gm0}, {addr_stmt, alloc_a, alloc_m, LoadVec(gm0, a, 8, 8), cmps},
                          {ParamDirection::In});

    SyncRegionImport shared(fn, "a2a3");
    assert(ThrowsValueError([&] { (void)AnalyzeConservativeSync(fn, "a2a3"); }));
    assert(ThrowsValueError([&] {
      (void)AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, false, true, {}, std::nullopt, true, nullptr,
                                    false, false, {}, {}, &shared);
    }));
    assert(ThrowsValueError([&] { (void)AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt); }));
    assert(ThrowsValueError([&] {
      (void)AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, {}, false, false, &shared);
    }));
  }

  // 9. [8, 8] FP32 allocation with 1 valid row (valid_shape = [1, 8]) at 188,160 -> [188160, 188416) fits!
  {
    auto [a, alloc_a] = AllocVec("a", one_valid_t, 188160);
    auto [b, alloc_b] = AllocVec("b", one_valid_t, 0);
    auto [m, alloc_m] = AllocVec("m", mask_one_t, 1024);
    auto cmp = std::make_shared<EvalStmt>(
        OpRegistry::GetInstance().Create("buffer.cmp", {a, b, m}, {{"cmp_type", 0}}, kSpan),
        kSpan);
    auto fn = MakeAivFunc("cmp_one_valid_row", {gm0, gm1},
                          {alloc_a, alloc_b, alloc_m, LoadVec(gm0, a, 1, 8), LoadVec(gm1, b, 1, 8), cmp},
                          {ParamDirection::In, ParamDirection::In});

    SyncRegionImport shared(fn, "a2a3");
    const auto cons_standalone = AnalyzeConservativeSync(fn, "a2a3");
    const auto cons_shared = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, false, true, {}, std::nullopt,
                                                     true, nullptr, false, false, {}, {}, &shared);
    AssertSameConservative(cons_standalone, cons_shared);
    bool found_widened = false;
    for (const auto& dom : cons_shared.StorageDomains()) {
      if (dom.space == MemorySpace::Vec && dom.enclosure && dom.enclosure->begin == 188160 &&
          dom.enclosure->end == 188416) {
        found_widened = true;
      }
    }
    assert(found_widened);
  }
}

}  // namespace

int main() {
  try {
    // Ensure Ascend 910 backend is initialized.
    (void)pypto::backend::Backend910::Instance();
    TestPartialRowsAndDynamicValid();
    TestAliasesAndGmFormals();
    TestRotatingSlots();
    TestScalarPointAndChainWitness();
    TestImplicitScratch();
    TestCallerDependentGmSeparationOverlay();
    TestSsaAddressCmpsAndSingleValidRow();
  } catch (const std::exception& error) {
    std::cerr << "SyncRegionImport test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
