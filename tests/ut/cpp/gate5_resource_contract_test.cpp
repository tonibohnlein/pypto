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
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/backend/common/buffer_sync_contract.h"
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
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_resource_contract.h"

namespace {

using pypto::DataType;
using namespace pypto::ir;
using namespace pypto::ir::sync;

const Span kSpan = Span::unknown();

ExprPtr Idx(int64_t v) { return std::make_shared<ConstInt>(v, DataType::INDEX, kSpan); }

ExprPtr Tuple(std::vector<ExprPtr> elems) { return std::make_shared<MakeTuple>(std::move(elems), kSpan); }

BufferTypePtr VecType(int64_t r, int64_t c) {
  return std::make_shared<BufferType>(std::vector<int64_t>{r, c}, DataType::FP32, MemorySpace::Vec,
                                      std::vector<int64_t>{r, c}, TileLayout::row_major, TileLayout::none_box,
                                      512, PadValue::null, CompactMode::null);
}

VarPtr GmParam(const std::string& name, int64_t r, int64_t c) {
  auto t = std::make_shared<TensorType>(std::vector<ExprPtr>{Idx(r), Idx(c)}, DataType::FP32);
  return std::make_shared<Var>(name, t, kSpan);
}

std::pair<VarPtr, StmtPtr> AllocVec(const std::string& name, const BufferTypePtr& type, int64_t addr) {
  auto var = std::make_shared<Var>(name, type, kSpan);
  auto call =
      OpRegistry::GetInstance().CreateInternal("buffer.alloc", {Tuple({}), Idx(addr)}, {}, type, kSpan);
  return {var, std::make_shared<AssignStmt>(var, call, kSpan)};
}

StmtPtr StoreVec(const VarPtr& src, const VarPtr& gm, int64_t r, int64_t c) {
  auto call = OpRegistry::GetInstance().Create(
      "buffer.store", {src, Tuple({Idx(0), Idx(0)}), Tuple({Idx(r), Idx(c)}), gm}, {}, kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

StmtPtr VecAdd(const VarPtr& a, const VarPtr& b, const VarPtr& dst) {
  auto call = OpRegistry::GetInstance().Create("buffer.add", {a, b, dst}, {}, kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

ForStmtPtr MakeFor(const std::string& name, ExprPtr lo, ExprPtr hi, ExprPtr step,
                   std::vector<StmtPtr> body_stmts) {
  auto iv = std::make_shared<Var>(name, std::make_shared<ScalarType>(DataType::INDEX), kSpan);
  auto body = std::make_shared<ControlFlowBody>(std::move(body_stmts), std::vector<ExprPtr>{}, kSpan);
  return std::make_shared<ForStmt>(iv, std::move(lo), std::move(hi), std::move(step),
                                   std::vector<pypto::ir::IterArgPtr>{}, body, std::vector<VarPtr>{}, kSpan,
                                   ForKind::Sequential);
}

FunctionPtr MakeAivFunc(const std::string& name, std::vector<VarPtr> params, std::vector<StmtPtr> stmts,
                        std::vector<ParamDirection> dirs) {
  stmts.push_back(std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan));
  auto body = std::make_shared<SeqStmts>(std::move(stmts), kSpan);
  return std::make_shared<Function>(
      name, std::move(params), std::move(dirs), std::vector<pypto::ir::TypePtr>{}, body, kSpan,
      FunctionType::AIV, std::nullopt, std::nullopt, std::vector<std::pair<std::string, std::any>>{}, false,
      FunctionIRStage::Buffer);
}

// ---------------------------------------------------------------------------
// Test 1: Combined parent-child command graph reuse vs rejecting a child
// reusing a still-live parent event.
// ---------------------------------------------------------------------------
void TestCombinedParentChildReuseAndRejectLiveParentEvent() {
  const auto vec_t = VecType(8, 8);
  auto in0 = GmParam("in0", 8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto out1 = GmParam("out1", 8, 8);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", vec_t, 256);

  // Region A (parent compact): V writes X, MTE3 stores X (parent event completes inside A).
  auto a_add_x = VecAdd(X, X, X);
  auto a_store_x = StoreVec(X, out0, 8, 8);
  auto loop_a = MakeFor("i", Idx(0), Idx(1), Idx(1), {a_add_x, a_store_x});

  // Region B rewrites X after A stores it, then publishes to its own GM output.
  auto b_add_y = VecAdd(Y, Y, X);
  auto b_store_y = StoreVec(X, out1, 8, 8);

  // Region C (parent conservative): MTE3 stores X again (consumes a_add_x across child B!).
  auto c_store_x = StoreVec(X, out0, 8, 8);

  auto owner = MakeAivFunc("gate5_parent_child_reuse", {in0, out0, out1},
                           {alloc_x, alloc_y, loop_a, b_add_y, b_store_y, c_store_x},
                           {ParamDirection::In, ParamDirection::Out, ParamDirection::Out});

  SyncRegionBindings bindings(owner, "a2a3");
  const auto compact_a = TryPrepareEventfulSyncChild(owner, loop_a, "a2a3", bindings, /*disjoint_gm=*/true);
  assert(compact_a.child);

  auto fn_b = MutableCopy(owner);
  fn_b->body_ = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{alloc_x, alloc_y, b_add_y, b_store_y,
                           std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      kSpan);
  const auto finite_b = std::make_shared<ExactFiniteVecSync>(
      AnalyzeExactFiniteVecSync(fn_b, "a2a3", std::nullopt, {}, {}, /*retain_crossing_effects=*/true));
  const auto conservative = AnalyzeConservativeSync(owner, "a2a3");

  std::vector<RegionByteAccess> accesses;
  CollectCompactRegionAccesses(*compact_a.child, accesses);
  CollectFiniteRegionAccesses(*finite_b, accesses);
  CollectConservativeRegionAccesses(conservative, c_store_x, accesses);
  const auto partition = BuildRegionBytePartition(owner.get(), accesses);

  const auto reg_A = MakeCompactSyncRegion(owner, compact_a.child, partition);
  const auto reg_B = MakeFiniteSyncRegion(owner, finite_b, 0, partition);
  const auto reg_C = MakeConservativeSyncRegion(owner, conservative, c_store_x, partition, "a2a3");
  const auto combined = ComposeSyncRegions(ComposeSyncRegions(reg_A, reg_B), reg_C);
  const auto oracle = MakeComposedOrderOracle(combined);

  SyncEventPalette palette(owner, "a2a3", std::vector<int>{0, 1});
  const SyncDirection v_to_mte3{PipeType::V, PipeType::MTE3};

  // Case 1a: Parent event spans A -> C (a_add_x.done -> c_store_x.issue), so it is STILL LIVE
  // while child B executes (b_add_y.done -> b_store_y.issue).
  // Attempting to reuse ID 0 in child B MUST be rejected as UnsafeReuse!
  const SyncEventBinding parent_live{
      v_to_mte3, 0,    {a_add_x, {{loop_a, 0}}, true}, {c_store_x, {}, false}, "parent_live", false,
      false,     false};
  const SyncEventBinding child_reusing_live{
      v_to_mte3, 0, {b_add_y, {}, true}, {b_store_y, {}, false}, "child_b", true, false, false};
  const auto bad_check = SyncResourceContract::VerifyPlan(palette, {parent_live, child_reusing_live}, oracle);
  assert(bad_check.status == SyncBindingStatus::UnsafeReuse);

  // Allocate MUST assign a distinct ID (ID 1) to child B when parent_live holds ID 0.
  std::vector<SyncEventBinding> allocs = {parent_live};
  SyncEventBinding child_req = child_reusing_live;
  child_req.event_id = -1;
  const auto alloc_res = SyncResourceContract::Allocate(palette, child_req, oracle, allocs);
  assert(alloc_res.Ok() && alloc_res.event_id == 1);
  assert(SyncResourceContract::VerifyPlan(palette, allocs, oracle).Ok());

  auto finished = parent_live;
  finished.wait_event = {a_store_x, {{loop_a, 0}}, false};
  assert(combined->Ordered(finished.wait_event, child_reusing_live.set_event) == RegionReachability::Ordered);
  assert(SyncResourceContract::VerifyPlan(palette, {finished, child_reusing_live}, oracle).Ok());

  auto wrong_visit = finished;
  wrong_visit.set_event.visits.front().second = 1;
  assert(SyncResourceContract::VerifyPlan(palette, {wrong_visit}, oracle).status ==
         SyncBindingStatus::StaleOwnerOrCut);
  wrong_visit = finished;
  wrong_visit.wait_event.visits.clear();
  assert(SyncResourceContract::VerifyPlan(palette, {wrong_visit}, oracle).status ==
         SyncBindingStatus::StaleOwnerOrCut);
  auto invalid = child_reusing_live;
  invalid.direction.first = PipeType::MTE2;
  assert(SyncResourceContract::VerifyPlan(palette, {invalid}, oracle).status ==
         SyncBindingStatus::StaleOwnerOrCut);
  std::cout
      << "[Gate5 Test 1] PASS: combined parent-child reuse proved & live parent event collision rejected\n";
}

// ---------------------------------------------------------------------------
// Test 2: Exhausted palette returns PaletteExhausted transactionally.
// ---------------------------------------------------------------------------
void TestExhaustedPaletteIsTransactional() {
  const auto vec_t = VecType(8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", vec_t, 256);
  auto s0 = VecAdd(X, X, X);
  auto s1 = VecAdd(Y, Y, Y);
  auto s2 = StoreVec(X, out0, 8, 8);
  auto s3 = StoreVec(Y, out0, 8, 8);
  auto owner =
      MakeAivFunc("gate5_exhausted", {out0}, {alloc_x, alloc_y, s0, s1, s2, s3}, {ParamDirection::Out});

  // Restrict eligible_ids to a single ID {0}.
  SyncEventPalette palette(owner, "a2a3", std::vector<int>{0});
  const SyncDirection v_to_mte3{PipeType::V, PipeType::MTE3};

  // Oracle where two overlapping bindings have Unordered wait->set.
  SyncCommandOrderOracle oracle;
  oracle.forward_order = [](const RegionPayloadEvent&, const RegionPayloadEvent&) {
    return RegionReachability::Unordered;
  };

  std::vector<SyncEventBinding> existing;
  const SyncEventBinding b0{v_to_mte3, -1, {s0, {}, true}, {s2, {}, false}, "b0", false, false, false};
  const SyncEventBinding b1{v_to_mte3, -1, {s1, {}, true}, {s3, {}, false}, "b1", true, false, false};
  assert(SyncResourceContract::Allocate(palette, b0, oracle, existing).Ok());
  assert(existing.size() == 1 && existing[0].event_id == 0);

  // Second overlapping binding exhausts the 1-ID palette; `existing` must remain untouched.
  const auto res = SyncResourceContract::Allocate(palette, b1, oracle, existing);
  assert(res.status == SyncBindingStatus::PaletteExhausted);
  assert(existing.size() == 1 && existing[0].event_id == 0);

  // Phase-group reservation also fails transactionally when fewer IDs remain than phases.
  std::vector<int> phase_ids;
  std::string reason;
  assert(palette.ReservePhaseGroup(v_to_mte3, 2, phase_ids, &reason) == SyncBindingStatus::PaletteExhausted);
  assert(phase_ids.empty() && !reason.empty());
  assert(palette.AvailableIds(v_to_mte3).size() == 1);
  assert(palette.ReservePhaseGroup(v_to_mte3, 1, phase_ids) == SyncBindingStatus::Ok);
  assert(SyncResourceContract::VerifyPlan(palette, existing, oracle).status == SyncBindingStatus::InvalidId);
  std::vector<SyncEventBinding> empty;
  assert(SyncResourceContract::Allocate(palette, b0, oracle, empty).status ==
         SyncBindingStatus::PaletteExhausted);
  assert(empty.empty());
  std::cout
      << "[Gate5 Test 2] PASS: exhausted palette fails transactionally without mutating prior bindings\n";
}

// ---------------------------------------------------------------------------
// Test 3: Rotating-prefix + child on a backedge.
// ---------------------------------------------------------------------------
void TestRotatingPrefixAndChildOnBackedge() {
  const auto vec_t = VecType(8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", vec_t, 256);
  auto rot_set = VecAdd(X, X, X);
  auto rot_wait = StoreVec(X, out0, 8, 8);
  auto child_set = VecAdd(Y, Y, Y);
  auto child_wait = StoreVec(Y, out0, 8, 8);
  auto loop = MakeFor("k", Idx(0), Idx(4), Idx(1), {rot_set, rot_wait, child_set, child_wait});
  auto owner =
      MakeAivFunc("gate5_rotating_child_backedge", {out0}, {alloc_x, alloc_y, loop}, {ParamDirection::Out});

  const SyncDirection v_to_mte3{PipeType::V, PipeType::MTE3};
  const SyncEventBinding rotating_phase0{
      v_to_mte3, 0,   {rot_set, {{loop, 0}}, true}, {rot_wait, {{loop, 0}}, false}, "rotating_phase0", false,
      true,      true};
  const SyncEventBinding child_on_backedge{v_to_mte3,
                                           0,
                                           {child_set, {{loop, 0}}, true},
                                           {child_wait, {{loop, 0}}, false},
                                           "child_on_backedge",
                                           true,
                                           false,
                                           true};

  // Forward order proves rotating_phase0.wait -> child_on_backedge.set within one iteration,
  // but backedge order does NOT prove child_on_backedge.wait -> rotating_phase0.set across iterations!
  SyncCommandOrderOracle unproved_backedge;
  unproved_backedge.forward_order = [&](const RegionPayloadEvent& a, const RegionPayloadEvent& b) {
    if (a.cut == rot_wait && b.cut == child_set) return RegionReachability::Ordered;
    return RegionReachability::Unordered;
  };
  unproved_backedge.backedge_order = [&](const RegionPayloadEvent& a, const RegionPayloadEvent& b) {
    // Child self-reuse across backedge is proved, but child_wait -> rot_set is NOT proved.
    if (a.cut == rot_wait && b.cut == rot_set) return RegionReachability::Ordered;
    if (a.cut == child_wait && b.cut == child_set) return RegionReachability::Ordered;
    return RegionReachability::Unavailable;
  };

  SyncEventPalette palette(owner, "a2a3", std::vector<int>{0, 1});
  auto no_wrap = unproved_backedge;
  no_wrap.backedge_order = {};
  assert(SyncResourceContract::VerifyPlan(palette, {rotating_phase0}, no_wrap).status ==
         SyncBindingStatus::UnsafeBackedgeReuse);
  const auto unsafe =
      SyncResourceContract::VerifyPlan(palette, {rotating_phase0, child_on_backedge}, unproved_backedge);
  assert(unsafe.status == SyncBindingStatus::UnsafeBackedgeReuse);

  // Allocate must assign a disjoint ID (ID 1) to the child when backedge reuse is unproved.
  std::vector<SyncEventBinding> existing = {rotating_phase0};
  SyncEventBinding child_req = child_on_backedge;
  child_req.event_id = -1;
  const auto allocated = SyncResourceContract::Allocate(palette, child_req, unproved_backedge, existing);
  assert(allocated.Ok() && allocated.event_id == 1);
  assert(SyncResourceContract::VerifyPlan(palette, existing, unproved_backedge).Ok());

  // When backedge order DOES prove child_wait -> rot_set AND child_wait -> child_set, sharing ID 0 is valid!
  SyncCommandOrderOracle proved_backedge = unproved_backedge;
  proved_backedge.backedge_order = [&](const RegionPayloadEvent& a, const RegionPayloadEvent& b) {
    if (a.cut == rot_wait && b.cut == rot_set) return RegionReachability::Ordered;
    if (a.cut == child_wait && (b.cut == rot_set || b.cut == child_set)) return RegionReachability::Ordered;
    return RegionReachability::Unordered;
  };
  assert(
      SyncResourceContract::VerifyPlan(palette, {rotating_phase0, child_on_backedge}, proved_backedge).Ok());

  // With only 1 ID and unproved backedge, Allocate must report PaletteExhausted.
  SyncEventPalette tight_palette(owner, "a2a3", std::vector<int>{0});
  std::vector<SyncEventBinding> tight_existing = {rotating_phase0};
  const auto exhausted =
      SyncResourceContract::Allocate(tight_palette, child_req, unproved_backedge, tight_existing);
  assert(exhausted.status == SyncBindingStatus::PaletteExhausted);
  std::cout
      << "[Gate5 Test 3] PASS: rotating-prefix + child backedge safety, disjoint allocation & exhaustion\n";
}

void TestMaterializedBackedgeNeedsCausalConsumption() {
  const SyncDirection fwd{PipeType::V, PipeType::MTE3};
  const SyncDirection ack{PipeType::MTE3, PipeType::V};
  const auto accepts = [&](const std::vector<replay::Step>& commands,
                           const SyncNativeReservations& reservations = {}) {
    const auto body = MaterializeSyncPlacementScript(
        commands, FunctionType::AIV, kSpan, pypto::backend::RequireLocalSyncExecutionContract("a2a3"));
    const auto loop = MakeFor("outer", Idx(0), Idx(3), Idx(1), {body});
    const auto owner = MakeAivFunc("backedge", {}, {loop}, {});
    return SyncResourceContract::VerifyPlacement(owner, owner, {"a2a3", FunctionType::AIV, reservations},
                                                 std::nullopt, SyncControlRangeProver(owner, {}, {}));
  };
  const replay::Step post{replay::StepKind::Set, fwd, 0};
  const replay::Step take{replay::StepKind::Wait, fwd, 0};
  // Every iteration pairs SET with WAIT, but the next SET can overtake
  // that consuming WAIT until the reverse pipe acknowledges it.
  assert(!accepts({post, take}));
  assert(!accepts({post, post, take, take}));
  const std::vector<replay::Step> closed{
      post, take, {replay::StepKind::Set, ack, 1}, {replay::StepKind::Wait, ack, 1}};
  assert(accepts(closed));
  assert(!accepts(closed, {{ack, {1}}}));
}

// ---------------------------------------------------------------------------
// Test 4: Fused vs Reloaded SyncResourcePlan agreement & rejection controls
// (wrong schema, wrong target, wrong ID, stale cuts, changed assumptions,
// child reusing still-live parent event).
// ---------------------------------------------------------------------------
void TestFusedVsReloadedPlanAgreementAndRejections() {
  const auto vec_t = VecType(8, 8);
  auto out0 = GmParam("out0", 8, 8);
  auto [X, alloc_x] = AllocVec("X", vec_t, 0);
  auto [Y, alloc_y] = AllocVec("Y", vec_t, 256);
  auto s0 = VecAdd(X, X, X);
  auto s1 = StoreVec(X, out0, 8, 8);
  auto s2 = VecAdd(Y, Y, Y);
  auto s3 = StoreVec(Y, out0, 8, 8);
  auto owner =
      MakeAivFunc("gate5_plan_transport", {out0}, {alloc_x, alloc_y, s0, s1, s2, s3}, {ParamDirection::Out});

  const SyncDirection v_to_mte3{PipeType::V, PipeType::MTE3};
  SyncEventPalette palette(owner, "a2a3", std::vector<int>{0, 1});
  SyncCommandOrderOracle oracle;
  oracle.forward_order = [&](const RegionPayloadEvent& a, const RegionPayloadEvent& b) {
    if (a.cut == s1 && b.cut == s2) return RegionReachability::Ordered;
    return RegionReachability::Unordered;
  };

  SyncPlanAssumptions assumptions;
  assumptions.target = "a2a3";
  assumptions.disjoint_gm = true;
  assumptions.launch_count = 1;
  assumptions.param_bounds[0] = {1, 8};

  std::vector<SyncEventBinding> fused_bindings;
  assert(SyncResourceContract::Allocate(
             palette, {v_to_mte3, -1, {s0, {}, true}, {s1, {}, false}, "parent", false, false, false}, oracle,
             fused_bindings)
             .Ok());
  assert(SyncResourceContract::Allocate(
             palette, {v_to_mte3, -1, {s2, {}, true}, {s3, {}, false}, "child", true, false, false}, oracle,
             fused_bindings)
             .Ok());
  // Because s1 -> s2 is Ordered, child legally reuses ID 0.
  assert(fused_bindings[0].event_id == 0 && fused_bindings[1].event_id == 0);

  // Build typed plan (fused), serialize & reload (staged), validate both, verify exact agreement.
  const SyncResourcePlan fused_plan = BuildSyncResourcePlan(owner, assumptions, fused_bindings);
  const std::string wire = SerializeSyncResourcePlan(fused_plan);
  const auto reloaded_opt = DeserializeSyncResourcePlan(wire);
  assert(reloaded_opt.has_value());

  std::vector<SyncEventBinding> fused_out, reloaded_out;
  assert(ValidateAndMaterializeSyncResourcePlan(fused_plan, owner, assumptions, palette, oracle,
                                                fused_bindings, fused_out)
             .Ok());
  assert(ValidateAndMaterializeSyncResourcePlan(*reloaded_opt, owner, assumptions, palette, oracle,
                                                fused_bindings, reloaded_out)
             .Ok());
  assert(fused_out.size() == reloaded_out.size() && fused_out.size() == 2);
  for (size_t i = 0; i < fused_out.size(); ++i) {
    assert(fused_out[i].event_id == reloaded_out[i].event_id);
    assert(fused_out[i].direction == reloaded_out[i].direction);
    assert(fused_out[i].set_event.cut == reloaded_out[i].set_event.cut);
    assert(fused_out[i].wait_event.cut == reloaded_out[i].wait_event.cut);
    assert(fused_out[i].role == reloaded_out[i].role);
  }

  // Numeric lengths must never allocate more than the actual input, and every byte is consumed.
  assert(!DeserializeSyncResourcePlan(wire + "garbage\n"));
  auto malformed = wire;
  malformed.replace(malformed.find("count=2"), 7, "count=18446744073709551615");
  assert(!DeserializeSyncResourcePlan(malformed));
  malformed = wire;
  malformed.replace(malformed.find("schema=1"), 8, "schema=1junk");
  assert(!DeserializeSyncResourcePlan(malformed));
  malformed = wire;
  malformed.replace(malformed.find("6 parent"), 1, "18446744073709551615");
  assert(!DeserializeSyncResourcePlan(malformed));
  malformed = wire;
  malformed.replace(malformed.find("parent 0 0"), 10, "parent 18446744073709551615 0");
  assert(!DeserializeSyncResourcePlan(malformed));
  assert(!DeserializeSyncResourcePlan(wire.substr(0, wire.size() - 4)));
  auto changed_cut = fused_plan;
  changed_cut.entries[0].set_cut_index = 0;  // Owner SeqStmts is not a V payload.
  assert(ValidateAndMaterializeSyncResourcePlan(changed_cut, owner, assumptions, palette, oracle,
                                                fused_bindings, fused_out)
             .status == SyncBindingStatus::StaleOwnerOrCut);
  changed_cut = fused_plan;
  changed_cut.entries[0].wait_completion = true;
  assert(ValidateAndMaterializeSyncResourcePlan(changed_cut, owner, assumptions, palette, oracle,
                                                fused_bindings, fused_out)
             .status == SyncBindingStatus::StaleOwnerOrCut);

  changed_cut = fused_plan;
  changed_cut.entries[1].set_cut_index = changed_cut.entries[0].set_cut_index;  // Valid V cut, wrong demand.
  assert(!ValidateAndMaterializeSyncResourcePlan(changed_cut, owner, assumptions, palette, oracle,
                                                 fused_bindings, fused_out)
              .Ok());
  changed_cut.entries.clear();
  assert(!ValidateAndMaterializeSyncResourcePlan(changed_cut, owner, assumptions, palette, oracle,
                                                 fused_bindings, fused_out)
              .Ok());

  // Rejection 1: Unsupported schema version.
  {
    auto bad = *reloaded_opt;
    bad.schema_version = 99;
    std::vector<SyncEventBinding> out;
    assert(
        ValidateAndMaterializeSyncResourcePlan(bad, owner, assumptions, palette, oracle, fused_bindings, out)
            .status == SyncBindingStatus::InvalidSchema);
  }

  // Rejection 2: Target mismatch.
  {
    auto bad_assumptions = assumptions;
    bad_assumptions.target = "a5";
    std::vector<SyncEventBinding> out;
    assert(ValidateAndMaterializeSyncResourcePlan(*reloaded_opt, owner, bad_assumptions, palette, oracle,
                                                  fused_bindings, out)
               .status == SyncBindingStatus::TargetMismatch);
  }

  // Rejection 3: Wrong / ineligible event ID.
  {
    auto bad = *reloaded_opt;
    bad.entries[0].event_id = 7;  // Outside {0, 1} palette.
    std::vector<SyncEventBinding> out;
    assert(
        ValidateAndMaterializeSyncResourcePlan(bad, owner, assumptions, palette, oracle, fused_bindings, out)
            .status == SyncBindingStatus::InvalidId);
  }

  // Rejection 4: Stale cuts / mutated owner IR.
  {
    auto mutated =
        MakeAivFunc("gate5_plan_transport", {out0}, {alloc_x, alloc_y, s0, s2, s3}, {ParamDirection::Out});
    std::vector<SyncEventBinding> out;
    assert(ValidateAndMaterializeSyncResourcePlan(*reloaded_opt, mutated, assumptions, palette, oracle,
                                                  fused_bindings, out)
               .status == SyncBindingStatus::StaleOwnerOrCut);
  }

  // Rejection 5: Changed assumptions (parameter bounds / GM policy / launch count).
  {
    auto changed = assumptions;
    changed.param_bounds[0] = {1, 16};
    std::vector<SyncEventBinding> out;
    assert(ValidateAndMaterializeSyncResourcePlan(*reloaded_opt, owner, changed, palette, oracle,
                                                  fused_bindings, out)
               .status == SyncBindingStatus::AssumptionsMismatch);

    auto changed_gm = assumptions;
    changed_gm.disjoint_gm = false;
    assert(ValidateAndMaterializeSyncResourcePlan(*reloaded_opt, owner, changed_gm, palette, oracle,
                                                  fused_bindings, out)
               .status == SyncBindingStatus::AssumptionsMismatch);
  }

  // Rejection 6: Child reusing a still-live parent event (oracle no longer proves s1 -> s2).
  {
    SyncCommandOrderOracle unproved_oracle;
    unproved_oracle.forward_order = [](const RegionPayloadEvent&, const RegionPayloadEvent&) {
      return RegionReachability::Unordered;
    };
    std::vector<SyncEventBinding> out;
    assert(ValidateAndMaterializeSyncResourcePlan(*reloaded_opt, owner, assumptions, palette, unproved_oracle,
                                                  fused_bindings, out)
               .status == SyncBindingStatus::UnsafeReuse);
  }

  std::cout << "[Gate5 Test 4] PASS: fused vs reloaded plan agreement & all 6 rejection controls verified\n";
}

}  // namespace

int main() {
  (void)pypto::backend::Backend910::Instance();
  TestCombinedParentChildReuseAndRejectLiveParentEvent();
  TestExhaustedPaletteIsTransactional();
  TestRotatingPrefixAndChildOnBackedge();
  TestMaterializedBackedgeNeedsCausalConsumption();
  TestFusedVsReloadedPlanAgreementAndRejections();
  return 0;
}
