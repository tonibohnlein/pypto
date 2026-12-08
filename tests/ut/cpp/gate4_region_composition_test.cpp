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
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/composed_sync_region.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/exact_finite_vec_sync.h"
#include "src/ir/transforms/utils/region_sequence.h"
#include "src/ir/transforms/utils/retained_sync_child.h"

namespace {

using pypto::DataType;
using pypto::ir::AssignStmt;
using pypto::ir::BufferType;
using pypto::ir::BufferTypePtr;
using pypto::ir::CompactMode;
using pypto::ir::ConstInt;
using pypto::ir::ControlFlowBody;
using pypto::ir::EvalStmt;
using pypto::ir::ExprPtr;
using pypto::ir::ForKind;
using pypto::ir::ForStmt;
using pypto::ir::ForStmtPtr;
using pypto::ir::Function;
using pypto::ir::FunctionIRStage;
using pypto::ir::FunctionPtr;
using pypto::ir::FunctionType;
using pypto::ir::IfStmt;
using pypto::ir::MakeTuple;
using pypto::ir::MemorySpace;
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
using pypto::ir::sync::AnalyzeConservativeSync;
using pypto::ir::sync::AnalyzeExactFiniteVecSync;
using pypto::ir::sync::BuildRegionBytePartition;
using pypto::ir::sync::CollectCompactRegionAccesses;
using pypto::ir::sync::CollectConservativeRegionAccesses;
using pypto::ir::sync::CollectFiniteRegionAccesses;
using pypto::ir::sync::ComposedSyncRegion;
using pypto::ir::sync::ComposeSyncRegions;
using pypto::ir::sync::ExactFiniteVecSync;
using pypto::ir::sync::MakeCompactSyncRegion;
using pypto::ir::sync::MakeConservativeSyncRegion;
using pypto::ir::sync::MakeFiniteSyncRegion;
using pypto::ir::sync::RegionBoundaryQuality;
using pypto::ir::sync::RegionByteAccess;
using pypto::ir::sync::RegionByteBoundary;
using pypto::ir::sync::RegionByteFact;
using pypto::ir::sync::RegionPayloadEvent;
using pypto::ir::sync::RegionReachability;
using pypto::ir::sync::RegionVisitPath;
using pypto::ir::sync::SyncRegionBindings;
using pypto::ir::sync::TryPrepareEventfulSyncChild;

const Span kSpan = Span::unknown();

ExprPtr Idx(int64_t v) { return std::make_shared<ConstInt>(v, DataType::INDEX, kSpan); }

ExprPtr Tuple(std::vector<ExprPtr> elems) { return std::make_shared<MakeTuple>(std::move(elems), kSpan); }

BufferTypePtr VecType(int64_t rows, int64_t cols, DataType dtype = DataType::FP32) {
  return std::make_shared<BufferType>(std::vector<int64_t>{rows, cols}, dtype, MemorySpace::Vec,
                                      std::vector<int64_t>{rows, cols}, TileLayout::row_major,
                                      TileLayout::none_box, 512, PadValue::null, CompactMode::null);
}

VarPtr GmParam(const std::string& name, int64_t rows, int64_t cols, DataType dtype = DataType::FP32) {
  auto t = std::make_shared<TensorType>(std::vector<ExprPtr>{Idx(rows), Idx(cols)}, dtype);
  return std::make_shared<Var>(name, t, kSpan);
}

VarPtr ScalarParam(const std::string& name, DataType dtype) {
  return std::make_shared<Var>(name, std::make_shared<ScalarType>(dtype), kSpan);
}

std::pair<VarPtr, StmtPtr> AllocVec(const std::string& name, const BufferTypePtr& type, int64_t addr) {
  auto var = std::make_shared<Var>(name, type, kSpan);
  auto call = OpRegistry::GetInstance().CreateInternal("buffer.alloc", {Tuple({}), Idx(addr)}, {}, type, kSpan);
  return {var, std::make_shared<AssignStmt>(var, call, kSpan)};
}

StmtPtr LoadVec(const VarPtr& gm, const VarPtr& dst, int64_t rows, int64_t cols) {
  auto call = OpRegistry::GetInstance().Create(
      "buffer.load", {gm, Tuple({Idx(0), Idx(0)}), Tuple({Idx(rows), Idx(cols)}), dst}, {}, kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

StmtPtr StoreVec(const VarPtr& src, const VarPtr& gm, int64_t rows, int64_t cols) {
  auto call = OpRegistry::GetInstance().Create(
      "buffer.store", {src, Tuple({Idx(0), Idx(0)}), Tuple({Idx(rows), Idx(cols)}), gm}, {}, kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

StmtPtr VecAdd(const VarPtr& a, const VarPtr& b, const VarPtr& dst) {
  auto call = OpRegistry::GetInstance().Create("buffer.add", {a, b, dst}, {}, kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

ForStmtPtr MakeFor(const std::string& iv_name, ExprPtr start, ExprPtr stop, ExprPtr step,
                   std::vector<StmtPtr> body_stmts) {
  auto iv = std::make_shared<Var>(iv_name, std::make_shared<ScalarType>(DataType::INDEX), kSpan);
  auto body = std::make_shared<ControlFlowBody>(std::move(body_stmts), std::vector<ExprPtr>{}, kSpan);
  return std::make_shared<ForStmt>(iv, std::move(start), std::move(stop), std::move(step),
                                   std::vector<pypto::ir::IterArgPtr>{}, body, std::vector<VarPtr>{}, kSpan,
                                   ForKind::Sequential);
}

FunctionPtr MakeAivFunc(const std::string& name, std::vector<VarPtr> params, std::vector<StmtPtr> stmts,
                        std::vector<ParamDirection> dirs) {
  stmts.push_back(std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan));
  auto body = std::make_shared<SeqStmts>(std::move(stmts), kSpan);
  return std::make_shared<Function>(name, std::move(params), std::move(dirs),
                                    std::vector<pypto::ir::TypePtr>{}, body, kSpan, FunctionType::AIV,
                                    std::nullopt, std::nullopt, std::vector<std::pair<std::string, std::any>>{},
                                    false, FunctionIRStage::Buffer);
}

void AssertFactsEqual(const std::vector<RegionByteFact>& a, const std::vector<RegionByteFact>& b) {
  assert(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    assert(a[i].cut == b[i].cut);
    assert(a[i].pipe == b[i].pipe);
    assert(a[i].access.write == b[i].access.write);
    assert(a[i].access.space == b[i].access.space);
    assert(a[i].visits.size() == b[i].visits.size());
    for (size_t k = 0; k < a[i].visits.size(); ++k) {
      assert(a[i].visits[k].frame == b[i].visits[k].frame);
      assert(a[i].visits[k].ordinal == b[i].visits[k].ordinal);
    }
  }
}

void AssertBoundariesEqual(const RegionByteBoundary& a, const RegionByteBoundary& b) {
  assert(a.quality == b.quality);
  AssertFactsEqual(a.first_conflicts, b.first_conflicts);
  AssertFactsEqual(a.outstanding, b.outstanding);
}

struct TraceOp {
  StmtPtr cut;
  RegionVisitPath visits;
  PipeType pipe;
  bool is_exact;  // true for A and B, false for C
  bool reads_x, writes_x;
  bool reads_y, writes_y;
};

// Compute ground-truth transitive event reachability on a concrete trace:
// node 2*i = issue of op i, node 2*i + 1 = completion of op i.
std::vector<std::vector<bool>> ComputeGroundTruthOrder(const std::vector<TraceOp>& trace) {
  const size_t n = trace.size();
  const size_t m = 2 * n;
  std::vector<std::vector<bool>> reach(m, std::vector<bool>(m, false));
  for (size_t i = 0; i < m; ++i) reach[i][i] = true;
  for (size_t i = 0; i < n; ++i) {
    // Issue precedes completion of same op.
    reach[2 * i][2 * i + 1] = true;
  }
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      // Native same-pipe FIFO order.
      if (trace[i].pipe == trace[j].pipe) {
        reach[2 * i][2 * j] = true;
        reach[2 * i + 1][2 * j + 1] = true;
      }
      // Memory conflicts on X or Y (RAW, WAR, WAW).
      const bool conflict_x =
          (trace[i].writes_x && (trace[j].reads_x || trace[j].writes_x)) ||
          (trace[i].reads_x && trace[j].writes_x);
      const bool conflict_y =
          (trace[i].writes_y && (trace[j].reads_y || trace[j].writes_y)) ||
          (trace[i].reads_y && trace[j].writes_y);
      if (conflict_x || conflict_y) {
        reach[2 * i + 1][2 * j] = true;
      }
    }
  }
  // Floyd-Warshall transitive closure.
  for (size_t k = 0; k < m; ++k) {
    for (size_t i = 0; i < m; ++i) {
      if (!reach[i][k]) continue;
      for (size_t j = 0; j < m; ++j) {
        if (reach[k][j]) reach[i][j] = true;
      }
    }
  }
  return reach;
}

// Test 1: Mixed-Provider Associativity (A;B);C vs A;(B;C) + Independent Scan.
void TestMixedProviderAssociativityAndScan() {
  const auto vec_t = VecType(8, 8);  // 256 bytes
  auto in0 = GmParam("in0", 8, 8);
  auto in1 = GmParam("in1", 8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto out1 = GmParam("out1", 8, 8);
  auto flag = ScalarParam("flag", DataType::INDEX);
  auto cond = pypto::ir::MakeGt(flag, Idx(0), kSpan);
  auto N = ScalarParam("N", DataType::INDEX);

  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", vec_t, 256);

  // Region A: compact loop writing X [0,256) and Y [256,512).
  auto a_load_x = LoadVec(in0, X, 8, 8);
  auto a_load_y = LoadVec(in1, Y, 8, 8);
  auto a_add_x = VecAdd(X, Y, X);
  auto loop_a = MakeFor("i", Idx(0), Idx(2), Idx(1), {a_load_x, a_load_y, a_add_x});

  // Region B: guarded finite-Vec child touching ONLY disjoint Y [256,512).
  auto b_add_y = VecAdd(Y, Y, Y);
  auto b_store_y = StoreVec(Y, out1, 8, 8);
  auto then_b = std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{b_add_y, b_store_y},
                                                  std::vector<ExprPtr>{}, kSpan);
  auto else_b = std::make_shared<ControlFlowBody>(kSpan);
  auto if_b = std::make_shared<IfStmt>(cond, then_b, else_b, std::vector<VarPtr>{}, kSpan);

  // Region C: conservative sibling with a runtime loop for k in range(0, N) reading X and Y.
  auto c_store_x = StoreVec(X, out0, 8, 8);
  auto c_store_y = StoreVec(Y, out1, 8, 8);
  auto loop_c = MakeFor("k", Idx(0), N, Idx(1), {c_store_x, c_store_y});

  auto owner = MakeAivFunc(
      "gate4_mixed_provider", {in0, in1, out0, out1, flag, N}, {alloc_x, alloc_y, loop_a, if_b, loop_c},
      {ParamDirection::In, ParamDirection::In, ParamDirection::Out, ParamDirection::Out, ParamDirection::In,
       ParamDirection::In});

  // Provider A: EventfulSyncChild (compact)
  SyncRegionBindings bindings(owner, "a2a3");
  const auto compact_attempt = TryPrepareEventfulSyncChild(owner, loop_a, "a2a3", bindings, /*disjoint_gm=*/true);
  assert(compact_attempt.child && "Compact child A must succeed");

  // Provider B: ExactFiniteVecSync on sub-function containing only B
  auto fn_b = pypto::ir::MutableCopy(owner);
  fn_b->body_ = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{alloc_x, alloc_y, if_b, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      kSpan);
  const auto finite_b = std::make_shared<ExactFiniteVecSync>(
      AnalyzeExactFiniteVecSync(fn_b, "a2a3", std::nullopt, {}, {}, /*retain_crossing_effects=*/true));
  assert(finite_b->cases.size() == 2);
  size_t skipped_act = 2, taken_act = 2;
  for (size_t idx = 0; idx < finite_b->cases.size(); ++idx) {
    if (finite_b->cases[idx].occurrences.empty()) {
      skipped_act = idx;
    } else {
      taken_act = idx;
    }
  }
  assert(skipped_act < 2 && taken_act < 2);

  // Provider C: ConservativeSyncAnalysis on owner, scoped to loop_c
  const auto conservative = AnalyzeConservativeSync(owner, "a2a3");

  // Shared local-byte partition (default includes DDR cell for GM accesses)
  std::vector<RegionByteAccess> accesses;
  CollectCompactRegionAccesses(*compact_attempt.child, accesses);
  CollectFiniteRegionAccesses(*finite_b, accesses);
  CollectConservativeRegionAccesses(conservative, loop_c, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);
  assert(partition->cells.size() == 3);  // [0, 256), [256, 512), and DDR

  const auto reg_A = MakeCompactSyncRegion(owner, compact_attempt.child, partition);
  const auto reg_C = MakeConservativeSyncRegion(owner, conservative, loop_c, partition, "a2a3");

  size_t total_missing = 0;
  size_t total_unavailable_on_gt = 0;
  size_t total_excess_exact_ab = 0;
  size_t total_excess_conservative_c = 0;

  for (const bool b_taken : {false, true}) {
    const size_t act = b_taken ? taken_act : skipped_act;
    const auto reg_B = MakeFiniteSyncRegion(owner, finite_b, act, partition);

    const auto left_assoc = ComposeSyncRegions(ComposeSyncRegions(reg_A, reg_B), reg_C);
    const auto right_assoc = ComposeSyncRegions(reg_A, ComposeSyncRegions(reg_B, reg_C));

    // Build exhaustive event list across A, B, C (concrete & symbolic visits)
    std::vector<RegionPayloadEvent> events;
    for (int64_t v = 0; v < 2; ++v) {
      for (const auto& cut : {a_load_x, a_load_y, a_add_x}) {
        events.push_back({cut, {{loop_a, v}}, false});
        events.push_back({cut, {{loop_a, v}}, true});
      }
    }
    for (const auto& cut : {b_add_y, b_store_y}) {
      events.push_back({cut, {}, false});
      events.push_back({cut, {}, true});
    }
    for (const auto& cut : {c_store_x, c_store_y}) {
      events.push_back({cut, {{loop_c, std::nullopt}}, false});
      events.push_back({cut, {{loop_c, std::nullopt}}, true});
      for (int64_t k = 0; k < 3; ++k) {
        events.push_back({cut, {{loop_c, k}}, false});
        events.push_back({cut, {{loop_c, k}}, true});
      }
    }

    // 1. Exact associativity: (A;B);C == A;(B;C) on ALL pairs (u, v).
    for (const auto& u : events) {
      for (const auto& v : events) {
        const auto rl = left_assoc->Ordered(u, v);
        const auto rr = right_assoc->Ordered(u, v);
        assert(rl == rr);
      }
    }

    // 2. QueryBytes associativity on X and Y (read and write incoming).
    for (const bool incoming_write : {false, true}) {
      const RegionByteAccess acc_x{owner.get(), MemorySpace::Vec, pypto::backend::BufferSyncByteWindow{0, 256},
                                   incoming_write};
      const RegionByteAccess acc_y{owner.get(), MemorySpace::Vec, pypto::backend::BufferSyncByteWindow{256, 512},
                                   incoming_write};
      AssertBoundariesEqual(left_assoc->QueryBytes(acc_x), right_assoc->QueryBytes(acc_x));
      AssertBoundariesEqual(left_assoc->QueryBytes(acc_y), right_assoc->QueryBytes(acc_y));
    }

    // 3. Required A -> C edge on X across both taken disjoint B and skipped B.
    const RegionPayloadEvent a_last_x{a_add_x, {{loop_a, 1}}, true};
    const RegionPayloadEvent c_sym_x{c_store_x, {{loop_c, std::nullopt}}, false};
    const RegionPayloadEvent c_k0_x{c_store_x, {{loop_c, 0}}, false};
    assert(left_assoc->Ordered(a_last_x, c_sym_x) == RegionReachability::Ordered);
    assert(right_assoc->Ordered(a_last_x, c_sym_x) == RegionReachability::Ordered);
    assert(left_assoc->Ordered(a_last_x, c_k0_x) == RegionReachability::Ordered);
    assert(right_assoc->Ordered(a_last_x, c_k0_x) == RegionReachability::Ordered);

    // 4. When B is skipped: incoming A -> C on Y is preserved, and B queries return Absent.
    const RegionPayloadEvent a_last_y{a_load_y, {{loop_a, 1}}, true};
    const RegionPayloadEvent c_k0_y{c_store_y, {{loop_c, 0}}, false};
    assert(left_assoc->Ordered(a_last_y, c_k0_y) == RegionReachability::Ordered);
    assert(right_assoc->Ordered(a_last_y, c_k0_y) == RegionReachability::Ordered);
    if (!b_taken) {
      const RegionPayloadEvent b_ev{b_add_y, {}, false};
      assert(left_assoc->Ordered(a_last_y, b_ev) == RegionReachability::Absent);
      assert(right_assoc->Ordered(a_last_y, b_ev) == RegionReachability::Absent);
      assert(left_assoc->Ordered(b_ev, c_k0_y) == RegionReachability::Absent);
      assert(right_assoc->Ordered(b_ev, c_k0_y) == RegionReachability::Absent);
    }

    // 5. Independent concrete trace scan for N in {0, 1, 2, 3}.
    for (int64_t n_val = 0; n_val <= 3; ++n_val) {
      std::vector<TraceOp> trace;
      for (int64_t i = 0; i < 2; ++i) {
        trace.push_back({a_load_x, {{loop_a, i}}, PipeType::MTE2, true, false, true, false, false});
        trace.push_back({a_load_y, {{loop_a, i}}, PipeType::MTE2, true, false, false, false, true});
        trace.push_back({a_add_x, {{loop_a, i}}, PipeType::V, true, true, true, true, false});
      }
      if (b_taken) {
        trace.push_back({b_add_y, {}, PipeType::V, true, false, false, true, true});
        trace.push_back({b_store_y, {}, PipeType::MTE3, true, false, false, true, false});
      }
      for (int64_t k = 0; k < n_val; ++k) {
        trace.push_back({c_store_x, {{loop_c, k}}, PipeType::MTE3, false, true, false, false, false});
        trace.push_back({c_store_y, {{loop_c, k}}, PipeType::MTE3, false, false, false, true, false});
      }

      const auto truth = ComputeGroundTruthOrder(trace);
      for (size_t i = 0; i < trace.size(); ++i) {
        for (size_t j = 0; j < trace.size(); ++j) {
          for (const bool ic : {false, true}) {
            for (const bool jc : {false, true}) {
              const RegionPayloadEvent u{trace[i].cut, trace[i].visits, ic};
              const RegionPayloadEvent v{trace[j].cut, trace[j].visits, jc};
              const auto rl = left_assoc->Ordered(u, v);
              const auto rr = right_assoc->Ordered(u, v);
              assert(rl == rr);
              assert(rl == RegionReachability::Ordered || rl == RegionReachability::Unordered ||
                     rl == RegionReachability::Unavailable);
              if (trace[i].is_exact && trace[j].is_exact) {
                assert(rl != RegionReachability::Unavailable);
              }
              const bool gt = truth[2 * i + (ic ? 1 : 0)][2 * j + (jc ? 1 : 0)];
              if (gt && rl != RegionReachability::Ordered) {
                if (rl == RegionReachability::Unavailable && !(trace[i].is_exact && trace[j].is_exact)) {
                  ++total_unavailable_on_gt;
                } else {
                  ++total_missing;
                }
              }
              if (!gt && rl == RegionReachability::Ordered) {
                if (trace[i].is_exact && trace[j].is_exact) {
                  ++total_excess_exact_ab;
                } else {
                  ++total_excess_conservative_c;
                }
              }
            }
          }
        }
      }
    }

    // Direct cross-region RAW endpoints must still be proved Ordered (not Unavailable).
    assert(left_assoc->Ordered({a_add_x, {{loop_a, 1}}, true}, {c_store_x, {{loop_c, 0}}, false}) ==
           RegionReachability::Ordered);
    if (b_taken) {
      assert(left_assoc->Ordered({b_add_y, {}, true}, {c_store_y, {{loop_c, 0}}, false}) ==
             RegionReachability::Ordered);
    }

    // 6. Foreign cut and malformed visit paths return Unavailable (never Ordered or Absent).
    auto foreign_cut = VecAdd(X, X, X);
    const RegionPayloadEvent valid_a{a_load_x, {{loop_a, 0}}, true};
    assert(left_assoc->Ordered(valid_a, {foreign_cut, {}, false}) == RegionReachability::Unavailable);
    assert(right_assoc->Ordered({foreign_cut, {}, true}, valid_a) == RegionReachability::Unavailable);
    // Malformed visit path: wrong frame
    assert(left_assoc->Ordered(valid_a, {a_add_x, {{loop_c, 0}}, false}) == RegionReachability::Unavailable);
    // Malformed visit path: symbolic ordinal on exact compact leaf
    assert(left_assoc->Ordered(valid_a, {a_add_x, {{loop_a, std::nullopt}}, false}) ==
           RegionReachability::Unavailable);
    // Malformed visit path: negative ordinal on conservative leaf
    assert(left_assoc->Ordered(valid_a, {c_store_x, {{loop_c, -1}}, false}) == RegionReachability::Unavailable);
    // Out-of-range visit on exact compact leaf returns Absent (not Unavailable)
    assert(left_assoc->Ordered(valid_a, {a_add_x, {{loop_a, 99}}, false}) == RegionReachability::Absent);
  }

  assert(total_missing == 0);
  assert(total_excess_exact_ab == 0);
  std::cout << "[Gate4 Test 1] PASS: missing=" << total_missing
            << " unavailable_on_gt=" << total_unavailable_on_gt
            << " excess_exact_AB=" << total_excess_exact_ab
            << " excess_conservative_C=" << total_excess_conservative_c << "\n";
}

// Test 2: Conservative Non-Killing May-Write Middle Sibling (A; B_cons; C).
void TestConservativeNonKillingMayWriteMiddle() {
  const auto vec_t = VecType(8, 8);
  auto in0 = GmParam("in0", 8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto N = ScalarParam("N", DataType::INDEX);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);

  // A: compact loop writing X on MTE2.
  auto a_load_x = LoadVec(in0, X, 8, 8);
  auto loop_a = MakeFor("i", Idx(0), Idx(2), Idx(1), {a_load_x});

  // B_cons: conservative 0-trip-capable runtime loop may-writing X on V.
  auto b_add_x = VecAdd(X, X, X);
  auto loop_b = MakeFor("k", Idx(0), N, Idx(1), {b_add_x});

  // C: exact finite-Vec tail reading X on MTE3.
  auto c_store_x = StoreVec(X, out0, 8, 8);

  auto owner = MakeAivFunc("gate4_nonkilling_maywrite", {in0, out0, N},
                           {alloc_x, loop_a, loop_b, c_store_x},
                           {ParamDirection::In, ParamDirection::Out, ParamDirection::In});

  SyncRegionBindings bindings(owner, "a2a3");
  const auto compact_a = TryPrepareEventfulSyncChild(owner, loop_a, "a2a3", bindings, /*disjoint_gm=*/true);
  assert(compact_a.child);

  const auto conservative = AnalyzeConservativeSync(owner, "a2a3");

  auto fn_c = pypto::ir::MutableCopy(owner);
  fn_c->body_ = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{alloc_x, c_store_x, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      kSpan);
  const auto finite_c = std::make_shared<ExactFiniteVecSync>(
      AnalyzeExactFiniteVecSync(fn_c, "a2a3", std::nullopt, {}, {}, /*retain_crossing_effects=*/true));
  assert(finite_c->cases.size() == 1);

  std::vector<RegionByteAccess> accesses;
  CollectCompactRegionAccesses(*compact_a.child, accesses);
  CollectConservativeRegionAccesses(conservative, loop_b, accesses);
  CollectFiniteRegionAccesses(*finite_c, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);
  assert(partition->cells.size() == 2);  // [0, 256) and DDR

  const auto reg_A = MakeCompactSyncRegion(owner, compact_a.child, partition);
  const auto reg_B = MakeConservativeSyncRegion(owner, conservative, loop_b, partition, "a2a3");
  const auto reg_C = MakeFiniteSyncRegion(owner, finite_c, 0, partition);

  // Critical soundness invariant: B_cons may-write MUST NOT populate first_writer / last_writer.
  assert(reg_B->Boundary(0) != nullptr);
  assert(!reg_B->Boundary(0)->first_writer.has_value());
  assert(!reg_B->Boundary(0)->last_writer.has_value());

  const auto ab = ComposeSyncRegions(reg_A, reg_B);
  // A's write MUST still survive in (A; B_cons)'s exit boundary!
  assert(ab->Boundary(0)->last_writer.has_value());
  const RegionByteAccess acc_x{owner.get(), MemorySpace::Vec, pypto::backend::BufferSyncByteWindow{0, 256}, true};
  const auto ab_bytes = ab->QueryBytes(acc_x);
  bool has_a_exit = false, has_b_exit = false;
  for (const auto& f : ab_bytes.outstanding) {
    if (f.cut == a_load_x) has_a_exit = true;
    if (f.cut == b_add_x) has_b_exit = true;
  }
  assert(has_a_exit && has_b_exit);

  const auto left_assoc = ComposeSyncRegions(ab, reg_C);
  const auto right_assoc = ComposeSyncRegions(reg_A, ComposeSyncRegions(reg_B, reg_C));

  // Verify associativity on all events and QueryBytes.
  const std::vector<RegionPayloadEvent> events{
      {a_load_x, {{loop_a, 0}}, false},
      {a_load_x, {{loop_a, 0}}, true},
      {a_load_x, {{loop_a, 1}}, false},
      {a_load_x, {{loop_a, 1}}, true},
      {b_add_x, {{loop_b, std::nullopt}}, false},
      {b_add_x, {{loop_b, std::nullopt}}, true},
      {b_add_x, {{loop_b, 0}}, false},
      {b_add_x, {{loop_b, 0}}, true},
      {c_store_x, {}, false},
      {c_store_x, {}, true},
  };
  for (const auto& u : events) {
    for (const auto& v : events) {
      assert(left_assoc->Ordered(u, v) == right_assoc->Ordered(u, v));
    }
  }
  AssertBoundariesEqual(left_assoc->QueryBytes(acc_x), right_assoc->QueryBytes(acc_x));

  // Direct A -> C obligation MUST be preserved even when B_cons executes 0 trips!
  const RegionPayloadEvent a_exit{a_load_x, {{loop_a, 1}}, true};
  const RegionPayloadEvent b_entry{b_add_x, {{loop_b, 0}}, false};
  const RegionPayloadEvent b_exit{b_add_x, {{loop_b, 0}}, true};
  const RegionPayloadEvent c_entry{c_store_x, {}, false};
  assert(left_assoc->Ordered(a_exit, c_entry) == RegionReachability::Ordered);
  assert(right_assoc->Ordered(a_exit, c_entry) == RegionReachability::Ordered);
  assert(left_assoc->Ordered(a_exit, b_entry) == RegionReachability::Ordered);
  assert(left_assoc->Ordered(b_exit, c_entry) == RegionReachability::Ordered);

  std::cout << "[Gate4 Test 2] PASS: non-killing conservative may-write preserves A->C and associativity\n";
}

// Test 3: Non-conflicting later same-pipe producer is not falsely ordered before a consumer waiting on an earlier producer.
void TestConservativeNonConflictingSamePipeNotFalselyOrdered() {
  const auto vec_t = VecType(8, 8);
  auto in0 = GmParam("in0", 8, 8);
  auto in1 = GmParam("in1", 8, 8);
  auto N = ScalarParam("N", DataType::INDEX);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Z, alloc_z] = AllocVec("Z", vec_t, 256);

  // load X (MTE2); load Z (MTE2); add X -> X (V, waits on MTE2 for X, NOT for Z).
  auto load_x = LoadVec(in0, X, 8, 8);
  auto load_z = LoadVec(in1, Z, 8, 8);
  auto add_x = VecAdd(X, X, X);
  auto loop = MakeFor("k", Idx(0), N, Idx(1), {load_x, load_z, add_x});
  auto outer = MakeFor("batch", Idx(0), N, Idx(1), {loop});
  auto owner = MakeAivFunc("gate4_nonconflict_pipe", {in0, in1, N}, {alloc_x, alloc_z, outer},
                           {ParamDirection::In, ParamDirection::In, ParamDirection::In});

  const auto conservative = AnalyzeConservativeSync(owner, "a2a3");
  std::vector<RegionByteAccess> accesses;
  CollectConservativeRegionAccesses(conservative, loop, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);
  const auto reg = MakeConservativeSyncRegion(owner, conservative, loop, partition, "a2a3");

  // load_x.completion -> add_x.issue MUST be Ordered (they conflict on X).
  assert(reg->Ordered({load_x, {{loop, 0}}, true}, {add_x, {{loop, 0}}, false}) ==
         RegionReachability::Ordered);
  const RegionPayloadEvent symbolic_load{load_x, {{loop, std::nullopt}}, true};
  const RegionPayloadEvent symbolic_add{add_x, {{loop, std::nullopt}}, false};
  assert(reg->Ordered(symbolic_load, symbolic_add) == RegionReachability::Unavailable);
  assert(reg->Ordered(symbolic_load, {add_x, {{loop, 0}}, false}) == RegionReachability::Unavailable);
  assert(reg->Ordered({load_x, {{loop, 0}}, true}, symbolic_add) == RegionReachability::Unavailable);
  assert(reg->Ordered({load_x, {{loop, 1}}, true}, {add_x, {{loop, 0}}, false}) ==
         RegionReachability::Unordered);
  // load_z.completion -> add_x.issue MUST be Unordered (load_z writes disjoint Z; add_x only waits on load_x).
  assert(reg->Ordered({load_z, {{loop, 0}}, true}, {add_x, {{loop, 0}}, false}) ==
         RegionReachability::Unordered);
  // OrderedNumerical loses loop-visit identity on conservative leaves and must decline.
  assert(reg->OrderedNumerical({0, true}, {2, false}) == RegionReachability::Unavailable);
  const auto nested = MakeConservativeSyncRegion(owner, conservative, outer, partition, "a2a3");
  assert(nested->Ordered({load_x, {{outer, 0}, {loop, 1}}, true},
                         {add_x, {{outer, 1}, {loop, std::nullopt}}, false}) ==
         RegionReachability::Unavailable);
  assert(nested->OrderedNumerical({0, true}, {2, false}) == RegionReachability::Unavailable);
  std::cout << "[Gate4 Test 3] PASS: non-conflicting same-pipe producer is not falsely ordered\n";
}

// Test 4 (Finding 1): Conditional reader before unconditional reader on same pipe cannot erase
// the unconditional crossing when the branch is skipped.
void TestSkippedConditionalReaderPreservesUnconditionalCrossing() {
  const auto vec_t = VecType(8, 8);
  auto in0 = GmParam("in0", 8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto out1 = GmParam("out1", 8, 8);
  auto flag = ScalarParam("flag", DataType::INDEX);
  auto cond = pypto::ir::MakeGt(flag, Idx(0), kSpan);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", vec_t, 256);

  // A: compact loop writing X on MTE2.
  auto a_load_x = LoadVec(in0, X, 8, 8);
  auto loop_a = MakeFor("i", Idx(0), Idx(2), Idx(1), {a_load_x});

  // B: conservative block with `if flag: store(X, out0)` followed by unconditional `store(X, out1)` on MTE3.
  auto b_cond_store = StoreVec(X, out0, 8, 8);
  auto b_uncond_store = StoreVec(X, out1, 8, 8);
  auto if_stmt = std::make_shared<IfStmt>(
      cond, std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{b_cond_store}, std::vector<ExprPtr>{}, kSpan),
      std::make_shared<ControlFlowBody>(kSpan), std::vector<VarPtr>{}, kSpan);
  auto scope_b = std::make_shared<SeqStmts>(std::vector<StmtPtr>{if_stmt, b_uncond_store}, kSpan);

  // C: finite-Vec tail touching disjoint Y on V.
  auto c_add_y = VecAdd(Y, Y, Y);

  auto owner = MakeAivFunc("gate4_skipped_reader", {in0, out0, out1, flag},
                           {alloc_x, alloc_y, loop_a, scope_b, c_add_y},
                           {ParamDirection::In, ParamDirection::Out, ParamDirection::Out, ParamDirection::In});

  SyncRegionBindings bindings(owner, "a2a3");
  const auto compact_a = TryPrepareEventfulSyncChild(owner, loop_a, "a2a3", bindings, /*disjoint_gm=*/true);
  assert(compact_a.child);
  const auto conservative = AnalyzeConservativeSync(owner, "a2a3");

  auto fn_c = pypto::ir::MutableCopy(owner);
  fn_c->body_ = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{alloc_x, alloc_y, c_add_y, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      kSpan);
  const auto finite_c = std::make_shared<ExactFiniteVecSync>(
      AnalyzeExactFiniteVecSync(fn_c, "a2a3", std::nullopt, {}, {}, /*retain_crossing_effects=*/true));

  std::vector<RegionByteAccess> accesses;
  CollectCompactRegionAccesses(*compact_a.child, accesses);
  CollectConservativeRegionAccesses(conservative, scope_b, accesses);
  CollectFiniteRegionAccesses(*finite_c, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);

  const auto reg_A = MakeCompactSyncRegion(owner, compact_a.child, partition);
  const auto reg_B = MakeConservativeSyncRegion(owner, conservative, scope_b, partition, "a2a3");
  const auto reg_C = MakeFiniteSyncRegion(owner, finite_c, 0, partition);

  // B's entry conflicts for a write to X must preserve BOTH the conditional and unconditional readers.
  const RegionByteAccess write_x{owner.get(), MemorySpace::Vec, pypto::backend::BufferSyncByteWindow{0, 256},
                                 true};
  const auto b_entry = reg_B->QueryBytes(write_x);
  bool saw_cond_entry = false, saw_uncond_entry = false;
  for (const auto& f : b_entry.first_conflicts) {
    if (f.cut == b_cond_store) saw_cond_entry = true;
    if (f.cut == b_uncond_store) saw_uncond_entry = true;
  }
  assert(saw_cond_entry && saw_uncond_entry);

  const auto left_assoc = ComposeSyncRegions(ComposeSyncRegions(reg_A, reg_B), reg_C);
  const auto right_assoc = ComposeSyncRegions(reg_A, ComposeSyncRegions(reg_B, reg_C));

  const RegionPayloadEvent a_last{a_load_x, {{loop_a, 1}}, true};
  const RegionPayloadEvent b_cond{b_cond_store, {}, false};
  const RegionPayloadEvent b_uncond{b_uncond_store, {}, false};

  for (const auto& comp : {left_assoc, right_assoc}) {
    assert(comp->Ordered(a_last, b_cond) == RegionReachability::Ordered);
    assert(comp->Ordered(a_last, b_uncond) == RegionReachability::Ordered);
    const auto a_ord = comp->ResolveOrdinal(a_last);
    const auto cond_ord = comp->ResolveOrdinal(b_cond);
    const auto uncond_ord = comp->ResolveOrdinal(b_uncond);
    assert(a_ord && cond_ord && uncond_ord);
    bool has_cond_crossing = false, has_uncond_crossing = false;
    for (const auto& edge : comp->AllCrossings()) {
      if (edge.source.first == *a_ord && edge.target.first == *cond_ord && edge.conditional) {
        has_cond_crossing = true;
      }
      if (edge.source.first == *a_ord && edge.target.first == *uncond_ord && !edge.conditional) {
        has_uncond_crossing = true;
      }
    }
    // Both surviving crossings must exist: conditional for flag=true, unconditional for flag=false.
    assert(has_cond_crossing && has_uncond_crossing);
  }
  std::cout << "[Gate4 Test 4] PASS: skipped conditional reader preserves unconditional crossing\n";
}

// Test 5 (Finding 2): Default composition includes shared GM/DDR dependencies.
void TestDefaultCompositionPreservesSharedGmDependency() {
  const auto vec_t = VecType(8, 8);
  auto shared_gm = GmParam("shared_gm", 8, 8);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", vec_t, 256);

  // A: finite region storing X to shared_gm (MTE3).
  auto a_store_gm = StoreVec(X, shared_gm, 8, 8);
  // B: finite region loading shared_gm into disjoint local Y (MTE2).
  auto b_load_gm = LoadVec(shared_gm, Y, 8, 8);
  // C: conservative region reading Y (V).
  auto c_add_y = VecAdd(Y, Y, Y);

  auto owner = MakeAivFunc("gate4_shared_gm", {shared_gm}, {alloc_x, alloc_y, a_store_gm, b_load_gm, c_add_y},
                           {ParamDirection::InOut});

  auto make_finite_sub = [&](StmtPtr stmt) {
    auto fn = pypto::ir::MutableCopy(owner);
    fn->body_ = std::make_shared<SeqStmts>(
        std::vector<StmtPtr>{alloc_x, alloc_y, stmt, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
        kSpan);
    return std::make_shared<ExactFiniteVecSync>(
        AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, {}, /*retain_crossing_effects=*/true));
  };
  const auto finite_a = make_finite_sub(a_store_gm);
  const auto finite_b = make_finite_sub(b_load_gm);
  const auto conservative = AnalyzeConservativeSync(owner, "a2a3");

  // Default collection settings (no include_ddr override) must include DDR and catch the GM dependency.
  std::vector<RegionByteAccess> accesses;
  CollectFiniteRegionAccesses(*finite_a, accesses);
  CollectFiniteRegionAccesses(*finite_b, accesses);
  CollectConservativeRegionAccesses(conservative, c_add_y, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);

  const auto reg_A = MakeFiniteSyncRegion(owner, finite_a, 0, partition);
  const auto reg_B = MakeFiniteSyncRegion(owner, finite_b, 0, partition);
  const auto reg_C = MakeConservativeSyncRegion(owner, conservative, c_add_y, partition, "a2a3");

  const auto left_assoc = ComposeSyncRegions(ComposeSyncRegions(reg_A, reg_B), reg_C);
  const auto right_assoc = ComposeSyncRegions(reg_A, ComposeSyncRegions(reg_B, reg_C));

  const RegionPayloadEvent a_done{a_store_gm, {}, true};
  const RegionPayloadEvent b_start{b_load_gm, {}, false};
  for (const auto& comp : {left_assoc, right_assoc}) {
    assert(comp->Ordered(a_done, b_start) == RegionReachability::Ordered);
  }
  std::cout << "[Gate4 Test 5] PASS: default composition preserves shared-GM dependency\n";
}

// Test 6 (Finding 3): QueryBytes preserves full byte coverage when a write is split across partition cells.
void TestQueryBytesCoalescesSplitWriteCoverage() {
  const auto full_t = VecType(8, 8);  // 256 bytes: [0, 256)
  const auto half_t = VecType(4, 8);  // 128 bytes
  auto in0 = GmParam("in0", 8, 8);
  auto out0 = GmParam("out0", 4, 8);
  auto out1 = GmParam("out1", 4, 8);
  auto [X, alloc_x] = AllocVec("X", full_t, 0);
  auto [X_lo, alloc_lo] = AllocVec("X_lo", half_t, 0);
  auto [X_hi, alloc_hi] = AllocVec("X_hi", half_t, 128);

  // A: compact loop writing full [0, 256).
  auto a_load = LoadVec(in0, X, 8, 8);
  auto loop_a = MakeFor("i", Idx(0), Idx(2), Idx(1), {a_load});
  // B: finite region reading [0, 128) (forces partition split at byte 128).
  auto b_store_lo = StoreVec(X_lo, out0, 4, 8);
  // C: conservative region reading [128, 256).
  auto c_store_hi = StoreVec(X_hi, out1, 4, 8);

  auto owner = MakeAivFunc("gate4_split_query", {in0, out0, out1},
                           {alloc_x, alloc_lo, alloc_hi, loop_a, b_store_lo, c_store_hi},
                           {ParamDirection::In, ParamDirection::Out, ParamDirection::Out});

  SyncRegionBindings bindings(owner, "a2a3");
  const auto compact_a = TryPrepareEventfulSyncChild(owner, loop_a, "a2a3", bindings, /*disjoint_gm=*/true);
  assert(compact_a.child);

  auto fn_b = pypto::ir::MutableCopy(owner);
  fn_b->body_ = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{alloc_x, alloc_lo, alloc_hi, b_store_lo,
                           std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      kSpan);
  const auto finite_b = std::make_shared<ExactFiniteVecSync>(
      AnalyzeExactFiniteVecSync(fn_b, "a2a3", std::nullopt, {}, {}, /*retain_crossing_effects=*/true));
  const auto conservative = AnalyzeConservativeSync(owner, "a2a3");

  std::vector<RegionByteAccess> accesses;
  CollectCompactRegionAccesses(*compact_a.child, accesses);
  CollectFiniteRegionAccesses(*finite_b, accesses);
  CollectConservativeRegionAccesses(conservative, c_store_hi, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);
  // Must have split [0, 256) into [0, 128) and [128, 256).
  bool saw_lo = false, saw_hi = false;
  for (const auto& cell : partition->cells) {
    if (cell.space == MemorySpace::Vec && cell.bytes) {
      if (cell.bytes->begin == 0 && cell.bytes->end == 128) saw_lo = true;
      if (cell.bytes->begin == 128 && cell.bytes->end == 256) saw_hi = true;
    }
  }
  assert(saw_lo && saw_hi);

  const auto reg_A = MakeCompactSyncRegion(owner, compact_a.child, partition);
  const auto reg_B = MakeFiniteSyncRegion(owner, finite_b, 0, partition);
  const auto reg_C = MakeConservativeSyncRegion(owner, conservative, c_store_hi, partition, "a2a3");

  const RegionByteAccess full_query{owner.get(), MemorySpace::Vec, pypto::backend::BufferSyncByteWindow{0, 256},
                                    true};
  auto assert_full_write_coverage = [&](const std::shared_ptr<const ComposedSyncRegion>& reg) {
    const auto q = reg->QueryBytes(full_query);
    bool covered_0_256 = false;
    for (const auto& f : q.outstanding) {
      if (f.cut == a_load && f.access.write && f.access.bytes && f.access.bytes->begin == 0 &&
          f.access.bytes->end == 256) {
        covered_0_256 = true;
      }
    }
    assert(covered_0_256);
  };

  assert_full_write_coverage(reg_A);
  const auto left_assoc = ComposeSyncRegions(ComposeSyncRegions(reg_A, reg_B), reg_C);
  const auto right_assoc = ComposeSyncRegions(reg_A, ComposeSyncRegions(reg_B, reg_C));
  assert_full_write_coverage(left_assoc);
  assert_full_write_coverage(right_assoc);
  AssertBoundariesEqual(left_assoc->QueryBytes(full_query), right_assoc->QueryBytes(full_query));
  std::cout << "[Gate4 Test 6] PASS: QueryBytes preserves full [0,256) coverage across split cells\n";
}

// ---------------------------------------------------------------------------
// Test 7 (Re-review Finding 1): Compact child with projected read-only GM
// reads followed by a finite sibling overwriting the same GM tensor.
// ---------------------------------------------------------------------------
void TestProjectedGmReadsInCompactChildPreservesDependency() {
  const auto tile_t = VecType(8, 8);
  auto g = GmParam("g", 8, 8);

  auto [X, alloc_x] = AllocVec("X", tile_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", tile_t, 256);

  // Two-visit compact loop loads g into X. Inside the loop g is read-only, so
  // TryPrepareEventfulSyncChild projects g's DDR reads out of explicit site
  // accesses into projected_readonly_external_roots.
  auto a_load = LoadVec(g, X, 8, 8);
  auto local_add = VecAdd(X, X, X);
  auto later_load = LoadVec(g, X, 8, 8);
  auto loop_a = MakeFor("i", Idx(0), Idx(2), Idx(1), {a_load, local_add, later_load});
  // Finite sibling stores disjoint local buffer Y back to the same g.
  auto b_store = StoreVec(Y, g, 8, 8);

  auto owner = MakeAivFunc("gate4_projected_gm_compact", {g}, {alloc_x, alloc_y, loop_a, b_store},
                           {ParamDirection::InOut});

  SyncRegionBindings bindings(owner, "a2a3");
  const auto compact_a = TryPrepareEventfulSyncChild(owner, loop_a, "a2a3", bindings, /*disjoint_gm=*/false);
  assert(compact_a.child);
  const auto& input = compact_a.child->ExactAnalysis().State().input;
  assert(input.unavailable_storage_spaces.count(MemorySpace::DDR));
  const auto segment = std::find_if(input.segments.begin(), input.segments.end(),
                                    [&](const auto& seg) { return seg.original_loop == loop_a; });
  assert(segment != input.segments.end() && segment->sites.size() == 3);
  // Projection must identify each read even when they share one external root.
  assert(segment->sites[0].projected_gm_read == true);
  assert(segment->sites[1].projected_gm_read == false);
  assert(segment->sites[2].projected_gm_read == true);

  auto fn_b = pypto::ir::MutableCopy(owner);
  fn_b->body_ = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{alloc_x, alloc_y, b_store, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      kSpan);
  const auto finite_b = std::make_shared<ExactFiniteVecSync>(
      AnalyzeExactFiniteVecSync(fn_b, "a2a3", std::nullopt, {}, {}, /*retain_crossing_effects=*/true));

  std::vector<RegionByteAccess> accesses;
  CollectCompactRegionAccesses(*compact_a.child, accesses);
  CollectFiniteRegionAccesses(*finite_b, accesses);
  // A sibling contributes a qualified GM alias class alongside the wildcard.
  accesses.push_back({owner.get(), MemorySpace::DDR, std::nullopt, true,
                      RegionBoundaryQuality::Enclosure, 1, &bindings});
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);

  const auto reg_A = MakeCompactSyncRegion(owner, compact_a.child, partition);
  const auto reg_B = MakeFiniteSyncRegion(owner, finite_b, 0, partition);
  const auto gm_query = reg_A->QueryBytes({owner.get(), MemorySpace::DDR, std::nullopt, true});
  for (const auto* facts : {&gm_query.first_conflicts, &gm_query.outstanding}) {
    assert(facts->size() == 1);
    assert(!facts->front().access.write);
    assert(facts->front().access.gm_domain == 0 && !facts->front().access.gm_partition);
  }
  assert(gm_query.first_conflicts.front().cut == a_load);
  assert(gm_query.outstanding.front().cut == later_load);
  const auto reg_AB = ComposeSyncRegions(reg_A, reg_B);

  // Final MTE2 load from g in loop_a (i=1) must complete before MTE3 store to g issues.
  const RegionPayloadEvent last_load_done{later_load, {{loop_a, 1}}, true};
  const RegionPayloadEvent store_issue{b_store, {}, false};
  assert(reg_AB->Ordered(last_load_done, store_issue) == RegionReachability::Ordered);

  assert(reg_AB->AllCrossings().size() == 1);
  const auto& cc = reg_AB->AllCrossings()[0];
  const auto load_ord = reg_AB->ResolveOrdinal(last_load_done);
  const auto store_ord = reg_AB->ResolveOrdinal(store_issue);
  assert(load_ord && store_ord);
  assert(cc.source.first == *load_ord && cc.source.second == true);
  assert(cc.target.first == *store_ord && cc.target.second == false);
  std::cout << "[Gate4 Test 7] PASS: projected GM reads in compact child preserve MTE2->MTE3 dependency\n";
}

// ---------------------------------------------------------------------------
// Test 8 (Re-review Finding 2): A conditional crossing must not prove ordering
// to a downstream unconditional op on a path that skips the conditional op.
// ---------------------------------------------------------------------------
void TestConditionalCrossingDoesNotProveSkippedPath() {
  const auto tile_t = VecType(8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto out1 = GmParam("out1", 8, 8);
  auto flag = ScalarParam("flag", DataType::INDEX);

  auto [X, alloc_x] = AllocVec("X", tile_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", tile_t, 256);

  // A (compact): V writes X.
  auto a_add_x = VecAdd(X, X, X);
  auto loop_a = MakeFor("i", Idx(0), Idx(1), Idx(1), {a_add_x});

  // B (conservative): if flag > 0: MTE3 stores X (s0); MTE3 stores Y (s1).
  // X and Y are disjoint. On flag == 0, s0 is skipped, so V(X).done -> s1.issue
  // has no ordering guarantee.
  auto s0 = StoreVec(X, out0, 8, 8);
  auto s1 = StoreVec(Y, out1, 8, 8);
  auto cond = pypto::ir::MakeGt(flag, Idx(0), kSpan);
  auto if_s0 = std::make_shared<IfStmt>(
      cond, std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{s0}, std::vector<ExprPtr>{}, kSpan),
      std::make_shared<ControlFlowBody>(kSpan), std::vector<VarPtr>{}, kSpan);
  auto cons_b = std::make_shared<SeqStmts>(std::vector<StmtPtr>{if_s0, s1}, kSpan);

  auto whole = std::make_shared<SeqStmts>(std::vector<StmtPtr>{loop_a, cons_b}, kSpan);
  auto tail = VecAdd(Y, Y, Y);
  auto owner = MakeAivFunc("gate4_cond_crossing_skipped", {out0, out1, flag},
                           {alloc_x, alloc_y, whole, tail},
                           {ParamDirection::Out, ParamDirection::Out, ParamDirection::In});

  SyncRegionBindings bindings(owner, "a2a3");
  const auto compact_a = TryPrepareEventfulSyncChild(owner, loop_a, "a2a3", bindings, /*disjoint_gm=*/true);
  assert(compact_a.child);
  const auto conservative = AnalyzeConservativeSync(owner, "a2a3");

  std::vector<RegionByteAccess> accesses;
  CollectCompactRegionAccesses(*compact_a.child, accesses);
  CollectConservativeRegionAccesses(conservative, cons_b, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);

  const auto reg_A = MakeCompactSyncRegion(owner, compact_a.child, partition);
  const auto reg_B = MakeConservativeSyncRegion(owner, conservative, cons_b, partition, "a2a3");
  const auto reg_AB = ComposeSyncRegions(reg_A, reg_B);

  const RegionPayloadEvent v_done{a_add_x, {{loop_a, 0}}, true};
  const RegionPayloadEvent s0_issue{s0, {}, false};
  const RegionPayloadEvent s1_issue{s1, {}, false};

  // Crossing to s0 is retained and conditional.
  assert(reg_AB->AllCrossings().size() == 1);
  assert(!reg_AB->AllCrossings()[0].target_unconditional);

  // When both a_add_x and s0 execute, the crossing executes -> Ordered.
  assert(reg_AB->Ordered(v_done, s0_issue) == RegionReachability::Ordered);
  // When both a_add_x and s1 execute, s0 may be skipped -> must be Unavailable (NOT Ordered).
  assert(reg_AB->Ordered(v_done, s1_issue) == RegionReachability::Unavailable);
  // Move the seam past both stores. The same bypass is now internal to a
  // conservative child, and its parent must receive the same proof answers.
  const auto child = MakeConservativeSyncRegion(owner, conservative, whole, partition, "a2a3");
  const auto suffix = MakeConservativeSyncRegion(owner, conservative, tail, partition, "a2a3");
  const auto parent = ComposeSyncRegions(child, suffix);
  for (const auto& region : {child, parent}) {
    assert(region->Ordered(v_done, s0_issue) == RegionReachability::Ordered);
    assert(region->Ordered(v_done, s1_issue) == RegionReachability::Unavailable);
  }
  std::cout << "[Gate4 Test 8] PASS: conditional crossing returns Unavailable for downstream skipped path\n";
}

// ---------------------------------------------------------------------------
// Test 9 (Re-review Finding 3): MakeFiniteSyncRegion rejects standalone
// ExactFiniteVecSync analyzed with retain_crossing_effects=false cleanly.
// ---------------------------------------------------------------------------
void TestFiniteAdapterRejectsUnretainedCrossingEffects() {
  const auto tile_t = VecType(8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto [X, alloc_x] = AllocVec("X", tile_t, 0);
  auto st = StoreVec(X, out0, 8, 8);

  auto owner = MakeAivFunc("gate4_unretained_finite", {out0}, {alloc_x, st}, {ParamDirection::Out});
  const auto finite_default =
      std::make_shared<ExactFiniteVecSync>(AnalyzeExactFiniteVecSync(owner, "a2a3", std::nullopt));
  assert(!finite_default->has_crossing_effects);

  std::vector<RegionByteAccess> accesses;
  CollectFiniteRegionAccesses(*finite_default, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);

  bool threw_value_error = false;
  try {
    (void)MakeFiniteSyncRegion(owner, finite_default, 0, partition);
  } catch (const pypto::ValueError& err) {
    const std::string msg = err.what();
    assert(msg.find("retain_crossing_effects") != std::string::npos);
    threw_value_error = true;
  }
  assert(threw_value_error);
  std::cout << "[Gate4 Test 9] PASS: MakeFiniteSyncRegion rejects retain_crossing_effects=false with ValueError\n";
}

void TestTwoConditionalServicesCannotProveOrDisproveOrder() {
  auto gm = GmParam("gm", 8, 8);
  auto flag = ScalarParam("flag", DataType::INDEX);
  auto [x, alloc_x] = AllocVec("x", VecType(8, 8), 0);
  auto [y, alloc_y] = AllocVec("y", VecType(8, 8), 256);
  auto produce = VecAdd(x, x, x);
  auto publish = StoreVec(x, gm, 8, 8);
  auto consume = LoadVec(gm, y, 8, 8);
  auto branch = std::make_shared<IfStmt>(
      pypto::ir::MakeGt(flag, Idx(0), kSpan),
      std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{publish}, std::vector<ExprPtr>{}, kSpan),
      std::make_shared<ControlFlowBody>(kSpan), std::vector<VarPtr>{}, kSpan);
  auto owner = MakeAivFunc("optional_publication", {gm, flag}, {alloc_x, alloc_y, produce, branch, consume},
                           {ParamDirection::InOut, ParamDirection::In});
  const auto analysis = AnalyzeConservativeSync(owner, "a2a3");
  std::vector<RegionByteAccess> accesses;
  CollectConservativeRegionAccesses(analysis, owner->body_, accesses);
  const auto region = MakeConservativeSyncRegion(owner, analysis, owner->body_,
                                                 BuildRegionBytePartition(owner.get(), accesses), "a2a3");
  assert(region->Ordered({produce, {}, true}, {publish, {}, false}) == RegionReachability::Ordered);
  assert(region->Ordered({publish, {}, true}, {consume, {}, false}) == RegionReachability::Ordered);
  assert(region->Ordered({produce, {}, true}, {consume, {}, false}) == RegionReachability::Unavailable);
}

void TestRetainedChildExportsOriginalWriter() {
  auto input = GmParam("input", 8, 8);
  auto output = GmParam("output", 8, 8);
  auto [x, alloc] = AllocVec("x", VecType(8, 8), 0);
  auto load = LoadVec(input, x, 8, 8);
  auto loop = MakeFor("i", Idx(0), Idx(2), Idx(1), {load});
  auto store = StoreVec(x, output, 8, 8);
  auto owner = MakeAivFunc("retained_writer", {input, output}, {alloc, loop, store},
                           {ParamDirection::In, ParamDirection::Out});
  SyncRegionBindings bindings(owner, "a2a3");
  const auto child = TryPrepareEventfulSyncChild(owner, loop, "a2a3", bindings, false).child;
  assert(child);
  const auto analysis = AnalyzeConservativeSync(owner, "a2a3", {}, {child});
  assert(analysis.ChildEntries().size() == 1);

  std::vector<RegionByteAccess> accesses;
  CollectConservativeRegionAccesses(analysis, loop, accesses);
  CollectConservativeRegionAccesses(analysis, store, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);
  const auto writer = MakeConservativeSyncRegion(owner, analysis, loop, partition, "a2a3");
  const auto reader = MakeConservativeSyncRegion(owner, analysis, store, partition, "a2a3");
  const auto parent = ComposeSyncRegions(writer, reader);
  const RegionByteAccess x_read{owner.get(), MemorySpace::Vec, pypto::backend::BufferSyncByteWindow{0, 256},
                                false};
  const auto boundary = writer->QueryBytes(x_read);
  assert(boundary.outstanding.size() == 1);
  const auto& exit = boundary.outstanding.front();
  assert(exit.cut == load && exit.access.write && exit.visits.size() == 1 && exit.visits[0].ordinal == 1);
  assert(parent->Ordered({load, {{loop, 1}}, true}, {store, {}, false}) == RegionReachability::Ordered);
  assert(!parent->AllCrossings().empty());

  // Neither half of the API may silently use the ordinary site list for a
  // partial child or for a larger scope whose summary needs the child.
  auto require_refusal = [](auto query) {
    try {
      query();
    } catch (const pypto::ValueError& e) {
      assert(std::string(e.what()).find("retained child") != std::string::npos);
      return;
    }
    assert(false && "unrepresented retained child was accepted");
  };
  for (const auto& scope : {load, owner->body_}) {
    require_refusal([&] { CollectConservativeRegionAccesses(analysis, scope, accesses); });
    require_refusal([&] { MakeConservativeSyncRegion(owner, analysis, scope, partition, "a2a3"); });
  }
}

// ---------------------------------------------------------------------------
// Test 12 (Gate 6 Review Finding 1): A local-only regional sequence whose
// taken branch executes a GM store must decline DDR QueryBytes (Unknown)
// instead of falsely reporting Exact with zero outstanding writes.
// ---------------------------------------------------------------------------
void TestOmittedDdrDeclinesDdrQueryOnTakenBranch() {
  const auto vec_t = VecType(1, 8);
  auto out0 = GmParam("out0", 1, 8);
  auto flag = ScalarParam("flag", DataType::INDEX);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);

  // Compact loop: pure Vec work on X (no GM access).
  auto a_add = VecAdd(X, X, X);
  auto loop_a = MakeFor("i", Idx(0), Idx(2), Idx(1), {a_add});

  // Guarded finite epilogue: if flag > 0: store(X, out0) (GM write on taken branch).
  auto store_x = StoreVec(X, out0, 1, 8);
  auto branch = std::make_shared<IfStmt>(
      pypto::ir::MakeGt(flag, Idx(0), kSpan),
      std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{store_x}, std::vector<ExprPtr>{}, kSpan),
      std::make_shared<ControlFlowBody>(kSpan), std::vector<VarPtr>{}, kSpan);

  auto owner = MakeAivFunc("gate6_omitted_ddr_query", {out0, flag}, {alloc_x, loop_a, branch},
                           {ParamDirection::Out, ParamDirection::In});

  const auto proof = pypto::ir::sync::AnalyzeRegionSequence(owner, "a2a3", {}, std::nullopt, {});
  assert(proof && proof->composed_cases.size() == 2);

  const RegionByteAccess ddr_read{owner.get(), MemorySpace::DDR, std::nullopt, false};
  size_t saw_skipped = 0;
  size_t saw_taken = 0;
  for (size_t i = 0; i < proof->composed_cases.size(); ++i) {
    const auto& composed = proof->composed_cases[i];
    const auto& trace = proof->epilogue->cases[i];
    const auto q = composed->QueryBytes(ddr_read);
    if (trace.occurrences.empty()) {
      // Skipped branch has no GM store -> Exact and empty.
      assert(q.quality == RegionBoundaryQuality::Exact && q.outstanding.empty());
      ++saw_skipped;
    } else {
      // Taken branch has a GM store omitted from the local-only partition -> must decline (Unknown).
      assert(q.quality == RegionBoundaryQuality::Unknown);
      // Concrete occurrence clock still supports OrderedNumerical on compact+finite trees.
      assert(composed->OrderedNumerical({1, true}, {2, false}) == RegionReachability::Ordered);
      ++saw_taken;
    }
  }
  assert(saw_skipped == 1 && saw_taken == 1);
  std::cout << "[Gate4 Test 12] PASS: local-only sequence declines DDR QueryBytes on taken GM store branch\n";
}

// ---------------------------------------------------------------------------
// Test 13 (Gate 6 Re-review Finding): Outer ComposeSyncRegions must reject
// composing regions whose omitted GM/DDR accesses can conflict (RAW/WAR/WAW)
// while still allowing omitted GM read/read composition.
// ---------------------------------------------------------------------------
void TestComposeRejectsConflictingOmittedDdr() {
  const auto vec_t = VecType(8, 8);
  auto shared_gm = GmParam("shared_gm", 8, 8);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", vec_t, 256);

  // A stores X to GM; B loads same GM into disjoint Y; C uses Y.
  auto a_store = StoreVec(X, shared_gm, 8, 8);
  auto b_load = LoadVec(shared_gm, Y, 8, 8);
  auto c_add = VecAdd(Y, Y, Y);
  auto owner = MakeAivFunc("gate6_omitted_ddr_compose", {shared_gm}, {alloc_x, alloc_y, a_store, b_load, c_add},
                           {ParamDirection::InOut});

  auto make_finite = [&](StmtPtr stmt) {
    auto fn = pypto::ir::MutableCopy(owner);
    fn->body_ = std::make_shared<SeqStmts>(
        std::vector<StmtPtr>{alloc_x, alloc_y, stmt, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
        kSpan);
    return std::make_shared<ExactFiniteVecSync>(
        AnalyzeExactFiniteVecSync(fn, "a2a3", std::nullopt, {}, {}, /*retain_crossing_effects=*/true));
  };
  const auto finite_a = make_finite(a_store);
  const auto finite_b = make_finite(b_load);
  const auto finite_c = make_finite(c_add);

  // 1. With DDR included, A ; (B ; C) proves A.done -> B.issue is Ordered.
  {
    std::vector<RegionByteAccess> accesses;
    CollectFiniteRegionAccesses(*finite_a, accesses, /*include_ddr=*/true);
    CollectFiniteRegionAccesses(*finite_b, accesses, /*include_ddr=*/true);
    CollectFiniteRegionAccesses(*finite_c, accesses, /*include_ddr=*/true);
    const auto part = BuildRegionBytePartition(owner.get(), accesses);
    const auto reg_A = MakeFiniteSyncRegion(owner, finite_a, 0, part);
    const auto reg_B = MakeFiniteSyncRegion(owner, finite_b, 0, part);
    const auto reg_C = MakeFiniteSyncRegion(owner, finite_c, 0, part);
    const auto comp = ComposeSyncRegions(reg_A, ComposeSyncRegions(reg_B, reg_C));
    assert(comp->Ordered({a_store, {}, true}, {b_load, {}, false}) == RegionReachability::Ordered);
  }

  // 2. With DDR omitted from local partition, A and (B ; C) each decline DDR QueryBytes,
  //    and ComposeSyncRegions(A, BC) MUST throw rather than returning Unordered.
  {
    std::vector<RegionByteAccess> accesses;
    CollectFiniteRegionAccesses(*finite_a, accesses, /*include_ddr=*/false);
    CollectFiniteRegionAccesses(*finite_b, accesses, /*include_ddr=*/false);
    CollectFiniteRegionAccesses(*finite_c, accesses, /*include_ddr=*/false);
    const auto local_part = BuildRegionBytePartition(owner.get(), accesses);
    const auto reg_A = MakeFiniteSyncRegion(owner, finite_a, 0, local_part, /*ddr_conflict_free=*/true);
    const auto reg_B = MakeFiniteSyncRegion(owner, finite_b, 0, local_part, /*ddr_conflict_free=*/true);
    const auto reg_C = MakeFiniteSyncRegion(owner, finite_c, 0, local_part, /*ddr_conflict_free=*/true);
    const auto reg_BC = ComposeSyncRegions(reg_B, reg_C);

    const RegionByteAccess ddr_query{owner.get(), MemorySpace::DDR, std::nullopt, false};
    assert(reg_A->QueryBytes(ddr_query).quality == RegionBoundaryQuality::Unknown);
    assert(reg_BC->QueryBytes(ddr_query).quality == RegionBoundaryQuality::Unknown);

    bool rejected_raw = false;
    try {
      (void)ComposeSyncRegions(reg_A, reg_BC);
    } catch (const pypto::ValueError& err) {
      assert(std::string(err.what()).find("omitted GM/DDR") != std::string::npos);
      rejected_raw = true;
    }
    assert(rejected_raw);

    // Read/read omitted GM composition must still be allowed.
    const auto reg_B2 = MakeFiniteSyncRegion(owner, finite_b, 0, local_part, /*ddr_conflict_free=*/true);
    const auto reg_BB = ComposeSyncRegions(reg_B, reg_B2);
    assert(reg_BB->omitted_ddr_reads && !reg_BB->omitted_ddr_writes);
  }
  std::cout << "[Gate4 Test 13] PASS: outer ComposeSyncRegions rejects conflicting omitted GM/DDR\n";
}

}  // namespace

int main() {
  (void)pypto::backend::Backend910::Instance();
  TestMixedProviderAssociativityAndScan();
  TestConservativeNonKillingMayWriteMiddle();
  TestConservativeNonConflictingSamePipeNotFalselyOrdered();
  TestSkippedConditionalReaderPreservesUnconditionalCrossing();
  TestDefaultCompositionPreservesSharedGmDependency();
  TestQueryBytesCoalescesSplitWriteCoverage();
  TestProjectedGmReadsInCompactChildPreservesDependency();
  TestConditionalCrossingDoesNotProveSkippedPath();
  TestFiniteAdapterRejectsUnretainedCrossingEffects();
  TestRetainedChildExportsOriginalWriter();
  TestTwoConditionalServicesCannotProveOrDisproveOrder();
  TestOmittedDdrDeclinesDdrQueryOnTakenBranch();
  TestComposeRejectsConflictingOmittedDdr();
  return 0;
}
