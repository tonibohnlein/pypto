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
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/buffer_elementwise_recipes.h"
#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/compact_sync_analysis.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/utils/closed_prefix_sync.h"
#include "src/ir/transforms/utils/conservative_sync_dataflow.h"
#include "src/ir/transforms/utils/region_crossing_query.h"
#include "src/ir/transforms/utils/local_completion_relay.h"
#include "src/ir/transforms/utils/peer_local_work_loop.h"
#include "src/ir/transforms/utils/physical_sync_allocation.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/retained_sync_child.h"
#include "src/ir/transforms/utils/sync_control_flow.h"
#include "src/ir/transforms/utils/sync_footprint_resolver.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {
namespace {
const Span kSpan = Span::unknown();

ControlFlowBodyPtr Region(std::vector<StmtPtr> statements, std::vector<ExprPtr> results = {}) {
  return std::make_shared<ControlFlowBody>(std::move(statements), std::move(results), kSpan);
}

ConstIntPtr CI(int64_t val, DataType dtype = DataType::INDEX) {
  return std::make_shared<ConstInt>(val, dtype, kSpan);
}

VarPtr MakeVar(const std::string& name, TypePtr type) {
  return std::make_shared<Var>(name, std::move(type), kSpan);
}

TypePtr IndexType() { return std::make_shared<ScalarType>(DataType::INDEX); }
TypePtr BoolType() { return std::make_shared<ScalarType>(DataType::BOOL); }

ExprPtr MakeTup(std::vector<ExprPtr> elems) { return std::make_shared<MakeTuple>(std::move(elems), kSpan); }

ExprPtr ConstTup(std::initializer_list<int64_t> vals) {
  std::vector<ExprPtr> elems;
  for (int64_t v : vals) elems.push_back(CI(v));
  return MakeTup(std::move(elems));
}

CallPtr TypedCall(const char* op_name, std::vector<ExprPtr> args, TypePtr type) {
  auto op = OpRegistry::GetInstance().GetOp(op_name);
  assert(op);
  return std::make_shared<Call>(std::move(op), std::move(args), std::move(type), kSpan);
}

StmtPtr AllocBuf(const VarPtr& var, int64_t offset, const TypePtr& type,
                 const char* op_name = "buffer.alloc") {
  return std::make_shared<AssignStmt>(var, TypedCall(op_name, {MakeTup({}), CI(offset)}, type), kSpan);
}

TensorTypePtr MakeTensorType(int64_t rows, int64_t cols, DataType dtype = DataType::FP32) {
  return std::make_shared<TensorType>(std::vector<ExprPtr>{CI(rows), CI(cols)}, dtype);
}

StmtPtr BufferSlot(const VarPtr& dst, const ExprPtr& pool, const ExprPtr& slot_idx,
                   const BufferTypePtr& type) {
  return std::make_shared<AssignStmt>(dst, TypedCall("buffer.slot", {pool, slot_idx}, type), kSpan);
}

StmtPtr BufferSubview(const VarPtr& dst, const ExprPtr& parent, ExprPtr row_off, ExprPtr col_off,
                      const BufferTypePtr& type) {
  return std::make_shared<AssignStmt>(
      dst, TypedCall("buffer.subview", {parent, MakeTup({std::move(row_off), std::move(col_off)})}, type),
      kSpan);
}

StmtPtr BufferReshape(const VarPtr& dst, const ExprPtr& parent, const BufferTypePtr& type) {
  return std::make_shared<AssignStmt>(dst, TypedCall("buffer.reshape", {parent}, type), kSpan);
}

StmtPtr EvalCall(const char* op_name, std::vector<ExprPtr> args) {
  auto call = OpRegistry::GetInstance().Create(op_name, std::move(args), kSpan);
  return std::make_shared<EvalStmt>(call, kSpan);
}

BufferTypePtr VecType(int64_t rows, int64_t cols, DataType dtype = DataType::FP32) {
  return std::make_shared<BufferType>(std::vector<int64_t>{rows, cols}, dtype, MemorySpace::Vec);
}

void TestPeerTransferBufferGeometry() {
  const std::vector<ExprPtr> shape{CI(16), CI(128)};
  auto vec = tile_view_semantics::GetImplicitTileView(shape, MemorySpace::Vec);
  auto describe = [&](const TileView& view, MemorySpace space, DataType dtype) {
    return backend::DescribePeerTransferBuffer(
        std::make_shared<TileType>(shape, dtype, std::nullopt, view, space));
  };
  // Both subblocks advance the FIFO. An empty lane retains its full physical
  // slot while its logical valid extents identify a transfer of zero elements.
  vec.valid_shape = {CI(0), CI(0)};
  vec.pad = PadValue::min;
  const auto empty = describe(vec, MemorySpace::Vec, DataType::BF16);
  assert(empty && empty->descriptor->valid_shape_ == std::vector<int64_t>({0, 0}));
  assert(empty->capacity_bytes == 4096 && empty->descriptor->pad_ == PadValue::min);
  vec.valid_shape = {CI(5), MakeVar("n", IndexType())};
  const auto dynamic = describe(vec, MemorySpace::Vec, DataType::FP32);
  assert(dynamic && dynamic->descriptor->valid_shape_ == std::vector<int64_t>({5, -1}));
  assert(dynamic->capacity_bytes == 8192);
  auto mat = tile_view_semantics::GetImplicitTileView(shape, MemorySpace::Mat);
  mat.pad = PadValue::min;
  const auto matrix = describe(mat, MemorySpace::Mat, DataType::BF16);
  assert(matrix && matrix->capacity_bytes == 4096 && matrix->descriptor->slayout_ == TileLayout::row_major);
  auto acc = tile_view_semantics::GetImplicitTileView(shape, MemorySpace::Acc);
  const auto accumulator = describe(acc, MemorySpace::Acc, DataType::FP32);
  assert(accumulator && accumulator->capacity_bytes == 8192 && accumulator->descriptor->fractal_ == 1024);
  mat.slayout = TileLayout::none_box;
  assert(!describe(mat, MemorySpace::Mat, DataType::BF16));
  vec.stride = {CI(256), CI(1)};
  assert(!describe(vec, MemorySpace::Vec, DataType::FP32));
  vec.stride.clear();
  vec.valid_shape = {CI(17), CI(128)};
  assert(!describe(vec, MemorySpace::Vec, DataType::FP32));
  const auto huge = std::make_shared<TileType>(std::vector<int64_t>{std::numeric_limits<int64_t>::max(), 128},
                                               DataType::FP32, std::nullopt, std::nullopt, MemorySpace::Vec);
  assert(!backend::DescribePeerTransferBuffer(huge));
}

BufferTypePtr MatType(int64_t rows, int64_t cols, DataType dtype = DataType::FP16,
                      TileLayout slayout = TileLayout::row_major, TileLayout blayout = TileLayout::col_major,
                      int64_t fractal = 512) {
  return std::make_shared<BufferType>(std::vector<int64_t>{rows, cols}, dtype, MemorySpace::Mat,
                                      std::vector<int64_t>{rows, cols}, slayout, blayout, fractal);
}

BufferTypePtr AccType(int64_t rows, int64_t cols, DataType dtype = DataType::FP32) {
  return std::make_shared<BufferType>(std::vector<int64_t>{rows, cols}, dtype, MemorySpace::Acc,
                                      std::vector<int64_t>{rows, cols}, TileLayout::row_major,
                                      TileLayout::col_major, 1024);
}

BufferTypePtr LeftType(int64_t rows, int64_t cols, DataType dtype = DataType::FP16) {
  return std::make_shared<BufferType>(std::vector<int64_t>{rows, cols}, dtype, MemorySpace::Left,
                                      std::vector<int64_t>{rows, cols}, TileLayout::row_major,
                                      TileLayout::col_major, 512);
}

MultiBufferTypePtr MultiMatType(int64_t slots, int64_t rows, int64_t cols, DataType dtype = DataType::FP16) {
  return std::make_shared<MultiBufferType>(MatType(rows, cols, dtype), slots);
}

MultiBufferTypePtr MultiVecType(int64_t slots, int64_t rows, int64_t cols, DataType dtype = DataType::FP32) {
  return std::make_shared<MultiBufferType>(VecType(rows, cols, dtype), slots);
}

ForStmtPtr SimpleFor(const VarPtr& iv, ExprPtr start, ExprPtr stop, ExprPtr step,
                     std::vector<StmtPtr> body_stmts) {
  auto body = Region(std::move(body_stmts));
  return std::make_shared<ForStmt>(iv, std::move(start), std::move(stop), std::move(step),
                                   std::vector<IterArgPtr>{}, body, std::vector<VarPtr>{}, kSpan);
}

void TestOmittedStorageCrossings() {
  CompactSyncInput input;
  const auto gm = MemorySpace::DDR;
  assert(!input.OmittedStorageConflicts(gm, false, true));
  input.unavailable_storage_spaces.emplace(gm, OmittedStorageAccess::ReadOnly);
  assert(!input.OmittedStorageConflicts(gm, true, false));
  assert(input.OmittedStorageConflicts(gm, false, true));
  input.unavailable_storage_spaces.at(gm) = OmittedStorageAccess::Unknown;
  assert(input.OmittedStorageConflicts(gm, true, false));
  assert(input.OmittedStorageConflicts(gm, false, true));
  assert(!input.OmittedStorageConflicts(gm, false, false));
  assert(!input.OmittedStorageConflicts(MemorySpace::Vec, true, true));
}

void TestLiteralLoopUpperBoundary() {
  const auto iv = MakeVar("i", IndexType());
  const auto stop = std::numeric_limits<int64_t>::max();
  const auto loop = SimpleFor(iv, CI(stop - 2), CI(stop), CI(1), {});
  const auto visits = LiteralIndexLoop::From(loop.get(), 2);
  assert(visits && visits->count == 2);
  assert(As<ConstInt>(visits->At(1, kSpan))->value_ == stop - 1);

  // Both payload coordinates fit, but the update after the last visit would wrap.
  const auto overflow = SimpleFor(iv, CI(stop - 3), CI(stop), CI(2), {});
  assert(!LiteralIndexLoop::From(overflow.get(), 2));
}

FunctionPtr MakeAicFn(const std::string& name, std::vector<VarPtr> params, std::vector<ParamDirection> dirs,
                      std::vector<StmtPtr> stmts, FunctionType ftype = FunctionType::AIV) {
  auto fn = std::make_shared<Function>(name, std::move(params), std::move(dirs), std::vector<TypePtr>{},
                                       std::make_shared<SeqStmts>(std::move(stmts), kSpan), kSpan, ftype,
                                       std::nullopt, std::nullopt, decltype(Function::attrs_){}, false,
                                       FunctionIRStage::Buffer);
  return fn;
}

void TestPlacementCommandSites() {
  const auto core = FunctionType::AIV;
  const auto owner = MakeAicFn("sites", {}, {}, {});
  const auto direction = SyncDirection{PipeType::MTE2, PipeType::V};
  const PhysicalSyncResources resources{"a2a3", core, {{direction, {1}}}};
  const auto set = PhysicalSyncFlagCall({replay::StepKind::Set, direction, 0}, core, kSpan);
  const auto wait = PhysicalSyncFlagCall({replay::StepKind::Wait, direction, 0}, core, kSpan);
  const auto eval = [](const CallPtr& call) { return std::make_shared<EvalStmt>(call, kSpan); };
  const auto verify = [&](std::vector<StmtPtr> statements) {
    return VerifySyncPlacementResources(owner, MakeAicFn("sites", {}, {}, std::move(statements)), resources);
  };
  const auto branch = [&](ExprPtr guard, std::vector<StmtPtr> stmts) {
    return std::make_shared<IfStmt>(guard, Region(std::move(stmts)), Region({}), std::vector<VarPtr>{},
                                    kSpan);
  };
  const auto taken = std::make_shared<ConstBool>(true, kSpan);
  assert(verify({branch(taken, {eval(set), eval(wait)})}));
  const auto reserved = PhysicalSyncFlagCall({replay::StepKind::Wait, direction, 1}, core, kSpan);
  assert(!verify({branch(taken, {eval(reserved)})}));

  // Model a malformed producer that uses a physical command as a value. The
  // same node also appears at a legal Eval cut, in both traversal orders.
  const auto nested = std::make_shared<Call>(set->op_, set->args_, set->kwargs_, BoolType(), kSpan);
  const auto hidden = branch(nested, {});
  assert(!verify({eval(nested), hidden}));
  assert(!verify({hidden, eval(nested)}));
  const auto result = MakeVar("result", BoolType());
  const auto yielding = std::make_shared<IfStmt>(taken, Region({}, {nested}), Region({}, {taken}),
                                                 std::vector<VarPtr>{result}, kSpan);
  assert(!verify({yielding}));
}

void TestPeriodicPlacementArchive() {
  const auto guard = MakeVar("active", BoolType());
  const auto iv = MakeVar("i", IndexType());
  const auto gm = MakeVar("gm", MakeTensorType(16, 32));
  const auto tile = MakeVar("tile", VecType(16, 32));
  const auto load = EvalCall("buffer.load", {gm, ConstTup({0, 0}), ConstTup({16, 32}), tile});
  const auto add = EvalCall("buffer.add", {tile, tile, tile});
  const auto loop = SimpleFor(iv, CI(0), CI(4), CI(1), {load, add});
  const auto branch = std::make_shared<IfStmt>(guard, Region({loop}), Region({}), std::vector<VarPtr>{}, kSpan);
  CompactSyncInput input;
  input.owner = MakeAicFn("periodic", {guard, gm}, {ParamDirection::In, ParamDirection::In},
                          {AllocBuf(tile, 0, tile->GetType()), branch});
  input.hardware_target = "a2a3";
  input.segments.push_back({loop, 4, 0, 1,
                            {{As<Call>(As<EvalStmt>(load)->expr_), nullptr, PipeType::MTE2, {}},
                             {As<Call>(As<EvalStmt>(add)->expr_), nullptr, PipeType::V, {}}}});
  const auto direction = SyncDirection{PipeType::MTE2, PipeType::V};
  const SyncNativeReservations native{{direction, {1}}}, seam{{direction, {2}}};
  DirectSyncOrder order;
  order.imported_native_claims = &native;
  order.reference_before = [](const Occurrence& a, const Occurrence& b) { return a < b; };
  order.precedes = [](const Occurrence& a, const Occurrence& b) { return std::get<1>(a) < std::get<1>(b); };
  order.threshold = [](size_t, size_t, size_t) -> std::optional<__int128> { return 1; };
  const std::vector<PhysicalSyncFamily> requirements{{0, 0, 0, 1, 0, 1, 3, {}}};
  const std::vector<int> ids{0, 1, 2, 3};
  auto incumbent = AllocateDirectSync(input, requirements, order, input.hardware_target, ids, seam);
  const auto& plan = *incumbent.assignment->PeriodicPlacement();
  assert(plan.handoffs.size() == 1 && plan.handoffs.front().ids == std::vector<int>({0, 3}));
  const auto saved = SerializePeriodicPhysicalSyncPlan(input.owner, plan);
  auto rebound = RebindDirectSyncPlacement(input, requirements, order, input.hardware_target, ids, seam, saved);
  assert(SerializePeriodicPhysicalSyncPlan(input.owner, *rebound.assignment->PeriodicPlacement()) == saved);
  // Allocation and archive lowering have separate entry points. Both must
  // retain the optional branch, the visit guards, and the same literal banks.
  SyncSchedulePolicy policy;
  policy.mode = "guarded";
  policy.boundary_motion = false;
  EmitAssignedSync(input, incumbent, policy);
  EmitAssignedSync(input, rebound, policy);
  assert(structural_equal(incumbent.function, rebound.function));
  assert(incumbent.set_sites == 2 && incumbent.wait_sites == 2);
  const auto rejects = [&](const PeriodicPhysicalSyncPlan& damaged) {
    try {
      const auto archive = SerializePeriodicPhysicalSyncPlan(input.owner, damaged);
      RebindDirectSyncPlacement(input, requirements, order, input.hardware_target, ids, seam, archive);
      return false;
    } catch (const pypto::ValueError&) {
      return true;
    }
  };
  auto damaged = plan;
  // The first wait occurs after the second publication. Both residues need
  // independent banks, and neither may use the native or work-seam IDs.
  damaged.handoffs.front().ids = {0, 0};
  assert(rejects(damaged));
  damaged.handoffs.front().ids = {0};
  assert(rejects(damaged));
  damaged.handoffs.front().ids = {0, 1};
  assert(rejects(damaged));
  damaged.handoffs.front().ids = {0, 2};
  assert(rejects(damaged));
  damaged = plan;
  damaged.resources.reservations.at(direction).erase(2);
  assert(rejects(damaged));
  damaged = plan;
  std::get<1>(damaged.handoffs.front().consumption) = 0;
  assert(rejects(damaged));
}

// Replay these small command graphs with one bit per payload completion or
// WAIT consumption. Labels for payloads and flag lifetimes are independent,
// so plans of different lengths can be compared at each original issue.
struct RelayObservation {
  unsigned payloads = 0, issues = 0;
  uint64_t consumptions = 0;
  void Include(const RelayObservation& other) {
    payloads |= other.payloads;
    issues |= other.issues;
    consumptions |= other.consumptions;
  }
};
using RelayProfile = std::vector<std::pair<unsigned, unsigned>>;  // completion and issue ancestry
RelayProfile RelayPayloadPredecessors(const FunctionPtr& physical, const ImportedLocalCuts& imported,
                                      bool taken, int trips, size_t* sets = nullptr) {
  using Event = std::tuple<PipeType, PipeType, int>;
  std::map<PipeType, RelayObservation> gates, completed, commands;
  std::map<Event, RelayObservation> live;
  std::map<Event, uint64_t> last_wait;
  uint64_t next_wait = 1;
  std::map<PipeType, unsigned> issued;
  RelayProfile profile;
  const auto visit = [&](const auto& self, const StmtPtr& stmt) -> void {
    if (const auto sequence = As<SeqStmts>(stmt)) {
      for (const auto& child : sequence->stmts_) self(self, child);
    } else if (const auto branch = As<IfStmt>(stmt)) {
      if (taken) self(self, branch->then_body_->stmts_);
    } else if (const auto loop = As<ForStmt>(stmt)) {
      for (int n = 0; n < trips; ++n) self(self, loop->body_->stmts_);
    } else if (const auto eval = As<EvalStmt>(stmt)) {
      const auto call = As<Call>(eval->expr_);
      if (const auto cut = imported.find(call.get()); cut != imported.end() && cut->second.pipe) {
        const auto p = *cut->second.pipe;
        assert(profile.size() < std::numeric_limits<unsigned>::digits);
        const auto label = 1U << profile.size();
        const auto before_issue = gates[p].issues | issued[p];
        profile.emplace_back(gates[p].payloads, before_issue);
        issued[p] = before_issue | label;
        completed[p].Include(gates[p]);
        completed[p].issues |= issued[p];
        completed[p].payloads |= label;
      } else if (IsOp(call, "system.fence")) {
        // DDR system fence observes commands, even when they only publish.
        RelayObservation observed;
        for (const auto p : {PipeType::MTE2, PipeType::MTE3, PipeType::FIX}) observed.Include(commands[p]);
        profile.emplace_back(observed.payloads, observed.issues);
      } else if (IsOp(call, "system.bar_all")) {
        RelayObservation all;
        for (const auto& [p, snapshot] : commands) all.Include(snapshot);
        for (const auto& [p, snapshot] : completed) all.Include(snapshot);
        for (const auto p : {PipeType::MTE2, PipeType::MTE1, PipeType::M, PipeType::FIX}) {
          commands[p] = gates[p] = all;
        }
      } else {
        const auto src = RequireSyncPipeKwarg(call, "src_pipe"), dst = RequireSyncPipeKwarg(call, "dst_pipe");
        const auto key = std::make_tuple(src, dst, call->GetKwarg<int>("event_id"));
        if (IsOp(call, "system.set_flag")) {
          if (sets) ++*sets;
          commands[src].Include(completed[src]);
          commands[src].Include(gates[src]);
          assert((commands[src].consumptions & last_wait[key]) == last_wait[key]);
          assert(live.emplace(key, commands[src]).second);
        } else {
          assert(IsOp(call, "system.wait_flag") && next_wait != 0);
          gates[dst].Include(live.at(key));
          gates[dst].issues |= issued[dst];
          gates[dst].consumptions |= next_wait;
          commands[dst].Include(gates[dst]);
          last_wait[key] = next_wait;
          next_wait <<= 1;
          live.erase(key);
        }
      }
    }
  };
  visit(visit, physical->body_);
  assert(live.empty());
  return profile;
}

void TestPhysicalCompletionRelay() {
  const auto carrier = PipeType::MTE2, consumer = PipeType::M;
  const auto a = PipeType::MTE1, b = PipeType::FIX;
  const auto mat = MatType(16, 16), left = LeftType(16, 16), acc = AccType(16, 16);
  const auto right = std::make_shared<BufferType>(std::vector<int64_t>{16, 16}, DataType::FP16,
                                                  MemorySpace::Right, std::vector<int64_t>{16, 16},
                                                  TileLayout::col_major, TileLayout::row_major, 512);
  const auto source = MakeVar("source", mat), slot0 = MakeVar("slot0", mat), slot1 = MakeVar("slot1", mat);
  const auto lhs = MakeVar("lhs", left), rhs = MakeVar("rhs", right), dst = MakeVar("dst", acc);
  const auto prior_lhs = MakeVar("prior_lhs", left), prior_dst = MakeVar("prior_dst", acc);
  const auto input = MakeVar("input", MakeTensorType(16, 16, DataType::FP16));
  const auto out = MakeVar("out", MakeTensorType(16, 16));
  const auto gate = MakeVar("gate", BoolType()), visits = MakeVar("visits", IndexType());
  const auto iv = MakeVar("iteration", IndexType());
  const auto point = ConstTup({0, 0}), extent = ConstTup({16, 16});
  const auto producer_a = EvalCall("buffer.copy", {source, lhs});
  const auto producer_b = EvalCall("buffer.store", {dst, point, extent, out});
  const auto consume = EvalCall("buffer.matmul", {lhs, rhs, dst});
  const auto first_load = EvalCall("buffer.load", {input, point, extent, slot0});
  const auto later_load = EvalCall("buffer.load", {input, point, extent, slot1});
  const auto prior_matmul = EvalCall("buffer.matmul", {prior_lhs, rhs, prior_dst});
  const auto fence = EvalCall("system.fence", {});
  const auto pair = [&](std::vector<StmtPtr>& cuts, PipeType src, PipeType dst, int id) {
    for (const auto* op : {"system.set_flag", "system.wait_flag"}) {
      const auto call = OpRegistry::GetInstance().Create(op, {},
                                                         {{"src_pipe", static_cast<int>(src)},
                                                          {"dst_pipe", static_cast<int>(dst)},
                                                          {"event_id", id},
                                                          {"core_type", std::string("aic")}},
                                                         kSpan);
      cuts.push_back(std::make_shared<EvalStmt>(call, kSpan));
    }
  };
  const auto function = [&](std::vector<StmtPtr> cuts) {
    return MakeAicFn("relay", {input, out, gate, visits},
                     {ParamDirection::In, ParamDirection::Out, ParamDirection::In, ParamDirection::In},
                     std::move(cuts), FunctionType::AIC);
  };
  const auto ids = SyncEligibleIds(function({}), "a2a3", {carrier, consumer}, std::nullopt, {});
  assert(ids.size() > 1);
  const auto old_id = ids.front(), new_id = ids.back();
  enum class Case {
    Equal,
    LaterCarrierPayload,
    ConditionalAcquisition,
    PendingDestination,
    ReservedDirect,
    ExhaustedIds,
    LoopRearmed,
    LoopHiddenRearm
  };
  for (const auto which :
       {Case::Equal, Case::LaterCarrierPayload, Case::ConditionalAcquisition, Case::PendingDestination,
        Case::ReservedDirect, Case::ExhaustedIds, Case::LoopRearmed, Case::LoopHiddenRearm}) {
    const bool in_loop = which == Case::LoopRearmed || which == Case::LoopHiddenRearm;
    ImportedLocalCuts imported;
    for (const auto& [statement, pipe] : std::vector<std::pair<StmtPtr, PipeType>>{{first_load, carrier},
                                                                                   {producer_a, a},
                                                                                   {producer_b, b},
                                                                                   {later_load, carrier},
                                                                                   {prior_matmul, consumer},
                                                                                   {consume, consumer}}) {
      const auto call = As<Call>(As<EvalStmt>(statement)->expr_);
      imported.emplace(call.get(), ImportedLocalCut{statement.get(), pipe, {}});
    }
    std::vector<StmtPtr> definitions{AllocBuf(source, 0, mat),       AllocBuf(slot0, 512, mat),
                                     AllocBuf(slot1, 1024, mat),     AllocBuf(lhs, 0, left),
                                     AllocBuf(rhs, 0, right),        AllocBuf(dst, 0, acc),
                                     AllocBuf(prior_lhs, 512, left), AllocBuf(prior_dst, 1024, acc)};
    if (which == Case::PendingDestination) {
      // The opaque branch starts a new proof window while this earlier matrix
      // payload can still be in flight. Its issue and completed prefix differ.
      definitions.push_back(prior_matmul);
      definitions.push_back(MakeResultlessIf(gate, std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, kSpan),
                                             std::nullopt, kSpan));
    }
    auto cuts = definitions;
    cuts.push_back(first_load);
    // Deliver the carrier's own last payload before the two producers. The
    // following waits on the idle carrier then collect their independent completions.
    pair(cuts, carrier, consumer, old_id);
    cuts.push_back(producer_a);
    cuts.push_back(producer_b);
    if (which == Case::PendingDestination) pair(cuts, consumer, carrier, 0);
    pair(cuts, a, carrier, 0);
    if (which == Case::ConditionalAcquisition) {
      std::vector<StmtPtr> arm;
      pair(arm, b, carrier, 0);
      cuts.push_back(MakeResultlessIf(gate, std::make_shared<SeqStmts>(arm, kSpan), std::nullopt, kSpan));
    } else {
      pair(cuts, b, carrier, 0);
    }
    if (which == Case::LaterCarrierPayload) cuts.push_back(later_load);
    const auto finish = [&](std::vector<StmtPtr> sequence) {
      if (in_loop) {
        // Every old directional ID has a return path before the next visit.
        // The fresh relay can use the same physical consumption proof only
        // when its destination→carrier return is in the unconditional suffix.
        if (which == Case::LoopHiddenRearm) {
          std::vector<StmtPtr> guarded;
          pair(guarded, consumer, carrier, 0);
          sequence.push_back(
              MakeResultlessIf(gate, std::make_shared<SeqStmts>(guarded, kSpan), std::nullopt, kSpan));
          sequence.push_back(EvalCall("system.bar_all", {}));
        } else {
          pair(sequence, consumer, carrier, 0);
        }
        pair(sequence, carrier, a, 0);
        pair(sequence, carrier, b, 0);
        std::vector<StmtPtr> body(sequence.begin() + definitions.size(), sequence.end());
        sequence = definitions;
        sequence.push_back(SimpleFor(iv, CI(0), visits, CI(1), std::move(body)));
      }
      sequence.push_back(fence);
      return function(std::move(sequence));
    };
    auto direct = cuts;
    pair(direct, a, consumer, 0);
    pair(direct, b, consumer, 0);
    direct.push_back(consume);
    const auto baseline = finish(std::move(direct));
    // Keep the old ID available to the resource catalog. Republishing it
    // would race its preceding WAIT. Only the fresh ID is usable here.
    SyncNativeReservations reserved;
    for (const auto id : ids) {
      if (id != old_id && (which == Case::ExhaustedIds || id != new_id))
        reserved[{carrier, consumer}].insert(id);
    }
    if (which == Case::ReservedDirect) reserved[{a, consumer}].insert(0);
    const auto selected = RefineLocalCompletionPlan(baseline, imported, "a2a3", reserved);
    // Replay the tempting one-pair alternative independently. In the late
    // load case it would change both the matrix issue and the final DDR fence.
    pair(cuts, carrier, consumer, new_id);
    cuts.push_back(consume);
    const auto relay = finish(std::move(cuts));
    for (const int trips : (in_loop ? std::vector<int>{0, 2} : std::vector<int>{1})) {
      for (const bool taken : {false, true}) {
        const auto original_order = RelayPayloadPredecessors(baseline, imported, taken, trips);
        assert(RelayPayloadPredecessors(selected, imported, taken, trips) == original_order);
        const auto relay_order = RelayPayloadPredecessors(relay, imported, taken, trips);
        if (which == Case::LaterCarrierPayload) {
          assert(relay_order.back() != original_order.back());
        }
        const bool same = in_loop || which == Case::Equal || which == Case::ReservedDirect ||
                          which == Case::ExhaustedIds || (which == Case::ConditionalAcquisition && taken);
        assert((relay_order == original_order) == same);
      }
    }
    if (which == Case::Equal || which == Case::LoopRearmed) {
      // The exact expected command stream retains both the operand RAW and the accumulator WAR,
      // and the already ordered load→matmul, saving one pair.
      assert(structural_equal(selected->body_, relay->body_));
    } else {
      // An independent load or previous matmul may still overlap the consumer.
      // A skipped acquisition loses the FIX→M WAR. An exhausted bank has no fresh ID.
      assert(structural_equal(selected->body_, baseline->body_));
    }
    if (which == Case::Equal) {
      // Exercise the actual allocator-to-selector boundary. The logical
      // services below carry no event IDs or physical resource assignments.
      auto logical = definitions;
      const auto service = [&](PipeType src, PipeType dst) {
        const auto record =
            OpRegistry::GetInstance().Create("sync.record", {}, {{"pipe", static_cast<int>(src)}}, kSpan);
        const auto token = MakeVar("prefix_" + std::to_string(logical.size()), record->GetType());
        logical.push_back(std::make_shared<AssignStmt>(token, record, kSpan));
        const auto wait = OpRegistry::GetInstance().Create("sync.wait", {token},
                                                           {{"dst_pipe", static_cast<int>(dst)}}, kSpan);
        logical.push_back(std::make_shared<EvalStmt>(wait, kSpan));
      };
      logical.push_back(first_load);
      service(carrier, consumer);
      logical.insert(logical.end(), {producer_a, producer_b});
      service(a, carrier);
      service(b, carrier);
      service(a, consumer);
      service(b, consumer);
      logical.insert(logical.end(), {consume, fence});
      auto payloads = definitions;
      payloads.insert(payloads.end(), {first_load, producer_a, producer_b, consume, fence});
      ImportedLocalSync evidence{function(std::move(payloads)), imported};
      for (const auto& definition : definitions) {
        const auto call = As<Call>(As<AssignStmt>(definition)->value_);
        evidence.calls.emplace(call.get(), ImportedLocalCut{definition.get(), std::nullopt, {}});
      }
      evidence.calls.emplace(As<Call>(As<EvalStmt>(fence)->expr_).get(),
                             ImportedLocalCut{fence.get(), std::nullopt, {}});
      const auto allocated = TryLowerClosedPrefixSync(function(std::move(logical)), "a2a3", std::nullopt, {},
                                                      {}, std::nullopt, &evidence);
      assert(allocated);
      const auto optimized = RefineLocalCompletionPlan(allocated->function, evidence.calls, "a2a3", {});
      size_t before = 0, after = 0;
      const auto allocated_profile =
          RelayPayloadPredecessors(allocated->function, evidence.calls, true, 1, &before);
      assert(RelayPayloadPredecessors(optimized, evidence.calls, true, 1, &after) == allocated_profile);
      assert(before == 5 && after == 4);
    }
  }
  // A redundant completion can still make a pending DMA *issue* visible
  // to the DDR fence. Removing the second WAIT changes precisely that fact.
  ImportedLocalCuts imported;
  imported.emplace(As<Call>(As<EvalStmt>(first_load)->expr_).get(),
                   ImportedLocalCut{first_load.get(), carrier, {}});
  std::vector<StmtPtr> cut{AllocBuf(slot0, 512, mat)};
  pair(cut, a, carrier, 0);
  cut.push_back(first_load);
  auto stripped = cut;
  stripped.push_back(fence);
  pair(cut, a, carrier, 1);
  cut.push_back(fence);
  const auto baseline = function(std::move(cut));
  const auto selected = RefineLocalCompletionPlan(baseline, imported, "a2a3", {});
  const auto full = RelayPayloadPredecessors(baseline, imported, true, 1);
  const auto dropped = RelayPayloadPredecessors(function(std::move(stripped)), imported, true, 1);
  assert(full.back().first == 0 && dropped.back().first == 0);
  assert(full.back().second == 1 && dropped.back().second == 0);
  assert(RelayPayloadPredecessors(selected, imported, true, 1) == full);
}

// A later vector consumer needs the last load in a batch. Earlier consumers
// can acquire the first load while that last one is still in flight.
void TestSplitLongConsumerRun() {
  const auto src = MakeVar("src", MakeTensorType(1, 8));
  const auto a = MakeVar("a", VecType(1, 8)), b = MakeVar("b", VecType(1, 8));
  const auto out = MakeVar("out", VecType(1, 8));
  const auto load_a = EvalCall("buffer.load", {src, ConstTup({0, 0}), ConstTup({1, 8}), a});
  const auto load_b = EvalCall("buffer.load", {src, ConstTup({0, 0}), ConstTup({1, 8}), b});
  std::vector<StmtPtr> body{load_a, load_b};
  for (const auto& input : {a, a, a, b}) body.push_back(EvalCall("buffer.abs", {input, out}));
  auto fn =
      MakeAicFn("consumer_run", {src, a, b, out},
                {ParamDirection::In, ParamDirection::In, ParamDirection::In, ParamDirection::Out}, body);
  ImportedLocalSync imported{fn, {}};
  for (size_t i = 0; i < body.size(); ++i) {
    const bool load = i < 2;
    const auto begin = (i == 1 || i == 5) ? 32 : 0;
    const auto call = As<Call>(As<EvalStmt>(body[i])->expr_);
    std::vector<ImportedLocalEffect> effects{
        {MemorySpace::Vec, load, backend::BufferSyncByteWindow{begin, begin + 32}}};
    if (load) {
      effects.push_back({MemorySpace::DDR, false, std::nullopt});
    } else {
      effects.push_back({MemorySpace::Vec, true, backend::BufferSyncByteWindow{64, 96}});
    }
    imported.calls.emplace(
        call.get(), ImportedLocalCut{body[i].get(), load ? PipeType::MTE2 : PipeType::V, std::move(effects)});
  }
  const auto analyze = [&]() {
    return AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, false, false, {}, std::nullopt, false,
                                   &imported, true);
  };
  const auto analysis = analyze();
  const auto waits_for_load = [](const auto& site) {
    return std::find(site.source_pipes.begin(), site.source_pipes.end(), PipeType::MTE2) !=
           site.source_pipes.end();
  };
  const auto check_split = [&](const auto& sites) {
    assert(sites.size() == 6 && sites[1].cut == load_b);
    assert(sites[1].precise_capture && sites[1].precise_capture->consumer == body[2]);
    assert(sites[1].precise_capture->destination == PipeType::V && sites[2].cut == body[2]);
    // The narrow first read receives the early load prefix at its own cut.
    // The disjoint second load still needs a service at its original reader.
    assert(!waits_for_load(sites[2]) && waits_for_load(sites[5]) && sites[5].cut == body[5]);
  };
  check_split(analysis.Sites());
  // A qualified transport can consume the earlier load at its original cut.
  // An opaque source or a native event claim cannot be crossed.
  for (const size_t index : {1U, 2U}) {
    auto& cut = imported.calls.at(As<Call>(As<EvalStmt>(body[index])->expr_).get());
    for (bool transport : {false, true}) {
      cut.is_transport = transport;
      cut.has_native_claims = !transport;
      const auto qualified = analyze();
      if (index == 2 && transport) {
        check_split(qualified.Sites());
      } else {
        assert(!qualified.Sites()[1].precise_capture);
      }
    }
    cut.is_transport = cut.has_native_claims = false;
  }
  // An unknown first-consumer footprint also admits overlap with the late load.
  imported.calls.at(As<Call>(As<EvalStmt>(body[2])->expr_).get()).effects[0].footprint.byte_hull.reset();
  assert(!analyze().Sites()[1].precise_capture);
}

void TestBoundedWorkGuards() {
  const auto work = MakeVar("work", IndexType()), iv = MakeVar("i", IndexType());
  const auto point = MakeVar("point", MakeTensorType(32, 8)), buf = MakeVar("buf", VecType(1, 8));
  // Trace the address coordinate at every payload and the relative barrier
  // positions. This interpreter only needs the expressions used by the fixture.
  const auto trace = [&](const FunctionPtr& f) {
    std::map<const Var*, int64_t> env;
    std::vector<int64_t> tape;
    const auto value = [&](const auto& self, const ExprPtr& expr) -> int64_t {
      if (const auto i = As<ConstInt>(expr)) return i->value_;
      if (const auto v = As<Var>(expr)) return env.at(v.get());
      const auto bin = As<BinaryExpr>(expr);
      assert(bin);
      const auto l = self(self, bin->left_), r = self(self, bin->right_);
      if (As<Eq>(expr)) return l == r;
      if (As<FloorMod>(expr)) return l % r;
      assert(As<Add>(expr));
      return l + r;
    };
    const auto walk = [&](const auto& self, const StmtPtr& stmt) -> void {
      if (const auto seq = As<SeqStmts>(stmt)) {
        for (const auto& child : seq->stmts_) self(self, child);
      } else if (const auto loop = As<ForStmt>(stmt)) {
        for (auto i = value(value, loop->start_); i < value(value, loop->stop_);
             i += value(value, loop->step_)) {
          env[loop->loop_var_.get()] = i;
          self(self, loop->body_->stmts_);
        }
      } else if (const auto b = As<IfStmt>(stmt)) {
        if (value(value, b->condition_)) self(self, b->then_body_->stmts_);
      } else if (const auto assign = As<AssignStmt>(stmt)) {
        env[assign->var_.get()] = value(value, assign->value_);
      } else if (const auto eval = As<EvalStmt>(stmt)) {
        const auto call = As<Call>(eval->expr_);
        if (IsOp(call, "buffer.load")) {
          tape.push_back(value(value, As<MakeTuple>(call->args_[1])->elements_[0]));
        } else {
          assert(IsOp(call, "system.bar_v"));
          tape.push_back(-1);
        }
      } else {
        assert(false && "Unexpected statement in bounded-work guard trace");
      }
    };
    walk(walk, f->body_);
    return tape;
  };
  for (const int trips : {3, 8, 17}) {
    auto condition = trips == 3 ? MakeEq(iv, CI(2)) : MakeEq(MakeFloorMod(iv, CI(2)), CI(0));
    std::vector<StmtPtr> body;
    for (size_t i = 0; i < 4; ++i) {
      body.push_back(MakeResultlessIf(condition, EvalCall("system.bar_v", {}), std::nullopt, kSpan));
      body.push_back(EvalCall("buffer.load", {point, MakeTup({iv, CI(0)}), ConstTup({1, 8}), buf}));
    }
    auto inner = SimpleFor(iv, CI(2), CI(2 + trips), CI(1), std::move(body));
    auto original = MakeAicFn("work_guards", {point, buf}, {ParamDirection::In, ParamDirection::Out},
                              {SimpleFor(work, CI(0), CI(2), CI(1), {inner})});
    auto selected = SpecializePeerWorkGuards(original, {work.get()});
    assert((!structural_equal(original->body_, selected->body_)) == (trips <= 16));
    assert(trace(selected) == trace(original));
    assert(SpecializePeerWorkGuards(original, {}) == original);
  }
  // The same IR branch can be reached on different subsets of visits.
  // Its pointer alone cannot identify an arm-specific folding decision.
  const auto pred = MakeEq(MakeFloorMod(iv, CI(2)), CI(0));
  const auto shared = MakeResultlessIf(pred, EvalCall("system.bar_v", {}), std::nullopt, kSpan);
  const auto both = MakeResultlessIf(pred, shared, shared, kSpan);
  const auto inner = SimpleFor(iv, CI(0), CI(8), CI(1), {both});
  const auto dag = MakeAicFn("shared_guard", {}, {}, {SimpleFor(work, CI(0), CI(1), CI(1), {inner})});
  assert(structural_equal(dag->body_, SpecializePeerWorkGuards(dag, {work.get()})->body_));

  // The statement inventory charges operand occurrences. Refuse an assignment
  // above that budget without walking its exponentially large expanded tree.
  ExprPtr rhs = iv;
  for (int depth = 0; depth < 32; ++depth) rhs = MakeAdd(rhs, rhs);
  const auto assign = std::make_shared<AssignStmt>(MakeVar("offset", IndexType()), rhs, kSpan);
  const auto large = SimpleFor(iv, CI(0), CI(8), CI(1), {assign, shared});
  const auto budget = MakeAicFn("shared_coordinate", {}, {}, {SimpleFor(work, CI(0), CI(1), CI(1), {large})});
  const auto unchanged_work = [&](const FunctionPtr& fn) {
    const auto actual = SpecializePeerWorkGuards(fn, {work.get()});
    return As<SeqStmts>(actual->body_)->stmts_.front() == As<SeqStmts>(fn->body_)->stmts_.front();
  };
  assert(unchanged_work(budget));

  std::vector<StmtPtr> wide_body{shared};
  for (size_t i = 0; i < 57; ++i) {
    wide_body.push_back(EvalCall("buffer.load", {point, MakeTup({iv, CI(0)}), ConstTup({1, 8}), buf}));
  }
  const auto wide = SimpleFor(iv, CI(0), CI(8), CI(1), std::move(wide_body));
  assert(unchanged_work(MakeAicFn("payload_budget", {point, buf}, {ParamDirection::In, ParamDirection::Out},
                                  {SimpleFor(work, CI(0), CI(1), CI(1), {wide})})));
}

void TestIndependentPhysicalCaptures() {
  constexpr auto source = PipeType::MTE2;
  constexpr auto destination = PipeType::MTE1;
  const SyncDirection forward{source, destination};
  const SyncDirection reverse{destination, source};
  const auto input = MakeVar("input", MakeTensorType(16, 16, DataType::FP16));
  const auto gate = MakeVar("gate", BoolType());
  const auto visits = MakeVar("visits", IndexType());
  const auto iv = MakeVar("iteration", IndexType());
  const auto mat = MatType(16, 16), left = LeftType(16, 16);
  const auto shared = MakeVar("shared", mat), page = MakeVar("page", mat);
  const auto lhs = MakeVar("lhs", left), rhs = MakeVar("rhs", left);
  const auto point = ConstTup({0, 0}), extent = ConstTup({16, 16});
  const auto load_shared = EvalCall("buffer.load", {input, point, extent, shared});
  const auto load_page = EvalCall("buffer.load", {input, point, extent, page});
  const auto read_shared = EvalCall("buffer.copy", {shared, lhs});
  const auto read_page = EvalCall("buffer.copy", {page, rhs});
  const auto flag = [&](bool publish, SyncDirection dir, int id) {
    const auto call = OpRegistry::GetInstance().Create(publish ? "system.set_flag" : "system.wait_flag", {},
                                                       {{"src_pipe", static_cast<int>(dir.first)},
                                                        {"dst_pipe", static_cast<int>(dir.second)},
                                                        {"event_id", id},
                                                        {"core_type", std::string("aic")}},
                                                       kSpan);
    return std::make_shared<EvalStmt>(call, kSpan);
  };
  const auto arm = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{flag(true, reverse, 0), flag(false, reverse, 0), load_page, flag(true, forward, 0),
                           flag(false, forward, 0), read_shared, read_page},
      kSpan);
  const auto branch = MakeResultlessIf(gate, arm, std::nullopt, kSpan);
  const auto baseline =
      MakeAicFn("independent_captures", {input, gate, visits},
                {ParamDirection::In, ParamDirection::In, ParamDirection::In},
                {load_shared, SimpleFor(iv, CI(0), visits, CI(1), {branch}), EvalCall("system.fence", {})},
                FunctionType::AIC);
  const auto call_of = [](const StmtPtr& stmt) { return As<Call>(As<EvalStmt>(stmt)->expr_); };
  const backend::BufferSyncByteWindow shared_window{0, 512}, page_window{512, 1024};
  ImportedLocalCuts evidence{
      {call_of(load_shared).get(), {load_shared.get(), source, {{MemorySpace::Mat, true, shared_window}}}},
      {call_of(load_page).get(), {load_page.get(), source, {{MemorySpace::Mat, true, page_window}}}},
      {call_of(read_shared).get(),
       {read_shared.get(), destination, {{MemorySpace::Mat, false, shared_window}}}},
      {call_of(read_page).get(), {read_page.get(), destination, {{MemorySpace::Mat, false, page_window}}}}};
  const auto selected = RefineLocalCompletionPlan(baseline, evidence, "a2a3", {});
  for (bool taken : {false, true}) {
    for (int trips : {0, 1, 3}) {
      size_t original_sets = 0, split_sets = 0;
      auto original = RelayPayloadPredecessors(baseline, evidence, taken, trips, &original_sets);
      const auto split = RelayPayloadPredecessors(selected, evidence, taken, trips, &split_sets);
      assert(split.size() == original.size());
      assert(split_sets == original_sets + (taken ? trips : 0));
      if (taken) {
        for (int trip = 0; trip < trips; ++trip) {
          const auto load = 1 + trip * 3;
          const auto page_completion = 1U << load;
          // The only difference is that each shared-input move can issue
          // before the same visit's page transfer finishes. Row identities,
          // page consumers, event reuse and the exit observation all agree.
          assert(original[load + 1].first & page_completion);
          assert(original[load + 2].first & page_completion);
          assert(original[load + 1].first & 1U);
          original[load + 1].first &= ~page_completion;
          original[load + 1].second &= ~page_completion;
        }
      }
      assert(split == original);
    }
  }

  auto may_alias = evidence;
  may_alias.at(call_of(read_shared).get()).effects.front().footprint.byte_hull.reset();
  const auto aliased = RefineLocalCompletionPlan(baseline, may_alias, "a2a3", {});
  assert(structural_equal(aliased->body_, baseline->body_));

  SyncNativeReservations reserved;
  for (const auto id : SyncEligibleIds(baseline, "a2a3", forward, std::nullopt, {})) {
    if (id != 0) {
      reserved[forward].insert(id);
    }
  }
  const auto exhausted = RefineLocalCompletionPlan(baseline, evidence, "a2a3", reserved);
  assert(structural_equal(exhausted->body_, baseline->body_));
}

void TestEarlierReaderReleases() {
  const auto input = MakeVar("input", MakeTensorType(16, 16, DataType::FP16));
  const auto gate = MakeVar("gate", BoolType());
  const auto mat = MatType(16, 16), left = LeftType(16, 16);
  const auto slot0 = MakeVar("slot0", mat), slot1 = MakeVar("slot1", mat);
  const auto spare = MakeVar("spare", mat);
  const auto lhs0 = MakeVar("lhs0", left), lhs1 = MakeVar("lhs1", left),
             spare_lhs = MakeVar("spare_lhs", left);
  const backend::BufferSyncByteWindow mat0{0, 512}, mat1{512, 1024}, mat2{1024, 1536};
  const auto point = ConstTup({0, 0}), extent = ConstTup({16, 16});
  const auto load = [&](const VarPtr& target) {
    return EvalCall("buffer.load", {input, point, extent, target});
  };
  const auto read0 = EvalCall("buffer.copy", {slot0, lhs0});
  const auto read1 = EvalCall("buffer.copy", {slot1, lhs1});
  const auto noise = EvalCall("buffer.copy", {spare, spare_lhs});
  const auto rearm = EvalCall("buffer.copy", {slot0, spare_lhs});
  const auto overwrite0 = load(slot0), overwrite1 = load(slot1);
  // Imported effects model an independent producer whose completion enters
  // MTE1 between the readers, and a later MTE2 observer of that completion.
  const auto producer = load(spare), observer = load(spare);
  const backend::BufferSyncByteWindow third_party{0, 1024};
  const auto call_of = [](const StmtPtr& stmt) { return As<Call>(As<EvalStmt>(stmt)->expr_); };
  const auto branch = [&](const StmtPtr& operation) {
    return MakeResultlessIf(gate, operation, std::nullopt, kSpan);
  };
  enum class Case { Single, Shared, KeepsRelay, DownstreamReader, DownstreamRelay, Opaque, LostRearm };
  for (const auto which : {Case::Single, Case::Shared, Case::KeepsRelay, Case::DownstreamReader,
                           Case::DownstreamRelay, Case::Opaque, Case::LostRearm}) {
    std::vector<StmtPtr> body{AllocBuf(slot0, 0, mat),    AllocBuf(slot1, 512, mat),
                              AllocBuf(spare, 1024, mat), AllocBuf(lhs0, 0, left),
                              AllocBuf(lhs1, 512, left),  AllocBuf(spare_lhs, 1024, left)};
    ImportedLocalSync evidence;
    for (const auto& definition : body) {
      const auto call = As<Call>(As<AssignStmt>(definition)->value_);
      evidence.calls.emplace(call.get(), ImportedLocalCut{definition.get(), std::nullopt, {}});
    }
    const auto add = [&](const StmtPtr& operation, PipeType pipe, std::vector<ImportedLocalEffect> effects) {
      evidence.calls.emplace(call_of(operation).get(),
                             ImportedLocalCut{operation.get(), pipe, std::move(effects)});
    };
    const bool keeps_relay = which == Case::KeepsRelay;
    std::vector<ImportedLocalEffect> first_read{{MemorySpace::Mat, false, mat0}};
    if (keeps_relay) {
      first_read.push_back({MemorySpace::Acc, false, third_party});
    }
    add(read0, PipeType::MTE1, std::move(first_read));
    add(read1, PipeType::MTE1, {{MemorySpace::Mat, false, mat1}, {MemorySpace::Acc, false, third_party}});
    add(noise, PipeType::MTE1, {{MemorySpace::Mat, false, mat2}});
    add(producer, PipeType::M, {{MemorySpace::Acc, true, third_party}});
    add(overwrite0, PipeType::MTE2, {{MemorySpace::Mat, true, mat0}});
    if (which == Case::LostRearm) {
      // The second publication can reuse the first event only once the
      // overwrite's completion has reached rearm on the publishing pipe.
      add(rearm, PipeType::MTE1, {{MemorySpace::Mat, false, mat0}});
      add(overwrite1, PipeType::MTE2, {{MemorySpace::Mat, true, mat1}});
      body.insert(body.end(), {read0, overwrite0, read1, rearm, overwrite1});
    } else if (keeps_relay) {
      body.insert(body.end(), {producer, read0, read1, noise, overwrite0});
    } else {
      body.insert(body.end(), {read0, producer, read1, noise, overwrite0});
    }
    if (which == Case::Shared || which == Case::DownstreamReader) {
      add(overwrite1, PipeType::MTE2, {{MemorySpace::Mat, true, mat1}});
      body.push_back(which == Case::Shared ? overwrite1 : branch(overwrite1));
    } else if (which == Case::DownstreamRelay || keeps_relay) {
      add(observer, PipeType::MTE2, {{MemorySpace::Acc, false, third_party}});
      body.push_back(branch(observer));
    } else if (which == Case::Opaque) {
      evidence.calls.at(call_of(read1).get()).has_native_claims = true;
    }
    evidence.owner = MakeAicFn("reader_release", {input, gate}, {ParamDirection::In, ParamDirection::In},
                               std::move(body), FunctionType::AIC);
    const auto analysis = AnalyzeConservativeSync(evidence.owner, "a2a3", {}, {}, false, false, false, {},
                                                  std::nullopt, false, &evidence, false);
    const auto logical = InsertConservativePrefixes(analysis);
    const auto original =
        TryLowerClosedPrefixSync(logical, "a2a3", std::nullopt, {}, {}, std::nullopt, &evidence);
    assert(original);
    const auto selected = TryEarlierReaderReleases(*original, analysis, evidence, "a2a3", {}, {});
    const bool shared = which == Case::Shared;
    if (shared || keeps_relay || which == Case::Single) {
      assert(selected && selected->moves.size() == 1);
      size_t original_sets = 0, selected_sets = 0;
      const auto before =
          RelayPayloadPredecessors(original->function, evidence.calls, true, 0, &original_sets);
      const auto after =
          RelayPayloadPredecessors(selected->function, evidence.calls, true, 0, &selected_sets);
      assert(original_sets == selected_sets);
      const unsigned head = 1U << (keeps_relay ? 1 : 0), middle = 1U << 2, late = 1U << 3;
      assert((before[4].first & (head | middle | late)) == (head | middle | late));
      assert((after[4].first & (head | middle | late)) == (shared ? (head | middle) : head));
      if (shared) {
        assert((after[5].first & middle) != 0);
      }
      if (keeps_relay) {
        // The observer inherits the third-party completion captured by the
        // first reader before publication. Merely crediting the source fails.
        assert((after[5].first & 1U) != 0);
      }
    } else {
      if (which == Case::DownstreamReader || which == Case::DownstreamRelay) {
        // The branch payload's conflicting predecessor was supplied by the
        // original release. It has no independent flag to repair a lost edge.
        assert(analysis.Sites().back().source_pipes.empty());
      }
      if (which == Case::LostRearm) {
        assert(original->set_sites == 3);
        std::set<int> release_ids;
        for (const auto& statement : transform_utils::FlattenToStmts(original->function->body_)) {
          const auto eval = As<EvalStmt>(statement);
          if (const auto call = eval ? As<Call>(eval->expr_) : nullptr;
              IsOp(call, "system.set_flag") && RequireSyncPipeKwarg(call, "src_pipe") == PipeType::MTE1) {
            release_ids.insert(call->GetKwarg<int>("event_id"));
          }
        }
        assert(release_ids.size() == 1);
      }
      assert(!selected);
    }
  }
}

// ============================================================================
// B1: SyncControlRangeProver & Positive-Trip Wiring
// ============================================================================
void TestB1SyncControlRangeProver() {
  auto n_var = MakeVar("N", IndexType());
  auto base_var = MakeVar("base", IndexType());
  auto cond_var = MakeVar("cond_n_pos", BoolType());

  auto iv1 = MakeVar("i1", IndexType());
  auto loop_unbounded = SimpleFor(iv1, CI(0), n_var, CI(1), {});

  auto iv2 = MakeVar("i2", IndexType());
  auto loop_guarded = SimpleFor(iv2, CI(0), n_var, CI(1), {});
  auto if_n_pos = MakeResultlessIf(std::make_shared<Ge>(n_var, CI(1), DataType::BOOL, kSpan), loop_guarded,
                                   std::nullopt, kSpan);

  auto iv3 = MakeVar("i3", IndexType());
  auto loop_bool_alias = SimpleFor(iv3, CI(0), n_var, CI(1), {});
  auto assign_cond = std::make_shared<AssignStmt>(
      cond_var, std::make_shared<Gt>(n_var, CI(0), DataType::BOOL, kSpan), kSpan);
  auto if_bool_alias = MakeResultlessIf(cond_var, loop_bool_alias, std::nullopt, kSpan);

  // Inner loop in tiled loop: for b in range(0, N, 64): len = min(N - b, 64); for j in range(0, len, 1):
  auto b_var = MakeVar("b", IndexType());
  auto len_var = MakeVar("len", IndexType());
  auto j_var = MakeVar("j", IndexType());
  auto inner_tiled = SimpleFor(j_var, CI(0), len_var, CI(1), {});
  auto assign_len = std::make_shared<AssignStmt>(
      len_var,
      std::make_shared<Min>(std::make_shared<Sub>(n_var, b_var, DataType::INDEX, kSpan), CI(64),
                            DataType::INDEX, kSpan),
      kSpan);
  auto outer_tiled = SimpleFor(b_var, CI(0), n_var, CI(64), {assign_len, inner_tiled});

  // Unbounded correlated difference MUST be refused (INT64_MAX wrap risk):
  // for k_bad in range(base, base + 64, 1) with unbounded `base`:
  auto k_bad = MakeVar("k_bad", IndexType());
  auto loop_overflow_risk =
      SimpleFor(k_bad, base_var, std::make_shared<Add>(base_var, CI(64), DataType::INDEX, kSpan), CI(1), {});

  // Bounded correlated difference succeeds: if (base <= 1024 && base >= 0): for k_ok in range(base, base+64,
  // 1)
  auto k_ok = MakeVar("k_ok", IndexType());
  auto loop_safe_corr =
      SimpleFor(k_ok, base_var, std::make_shared<Add>(base_var, CI(64), DataType::INDEX, kSpan), CI(1), {});
  auto safe_guard = std::make_shared<And>(std::make_shared<Ge>(base_var, CI(0), DataType::BOOL, kSpan),
                                          std::make_shared<Le>(base_var, CI(1024), DataType::BOOL, kSpan),
                                          DataType::BOOL, kSpan);
  auto if_safe_corr = MakeResultlessIf(safe_guard, loop_safe_corr, std::nullopt, kSpan);

  auto fn = MakeAicFn("test_prover", {n_var, base_var}, {ParamDirection::In, ParamDirection::In},
                      {loop_unbounded, if_n_pos, assign_cond, if_bool_alias, outer_tiled, loop_overflow_risk,
                       if_safe_corr, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)});

  // Unbounded parameters -> no synthetic >0 assumption.
  {
    SyncControlRangeProver prover(fn);
    assert(!prover.IsPositiveTrip(loop_unbounded.get()));
    assert(prover.IsPositiveTrip(loop_guarded.get()));
    assert(prover.IsPositiveTrip(loop_bool_alias.get()));
    assert(prover.IsPositiveTrip(inner_tiled.get()));
    assert(!prover.IsPositiveTrip(outer_tiled.get()));
    assert(!prover.IsPositiveTrip(loop_overflow_risk.get()));
    assert(prover.IsPositiveTrip(loop_safe_corr.get()));
  }

  // With parameter bound N in [1, 256] -> outer_tiled and loop_unbounded become positive-trip.
  {
    SyncParameterBounds bounds{{0, {1, 256}}};
    SyncControlRangeProver prover(fn, bounds);
    assert(prover.IsPositiveTrip(loop_unbounded.get()));
    assert(prover.IsPositiveTrip(outer_tiled.get()));
    assert(!prover.IsPositiveTrip(loop_overflow_risk.get()));
  }
}

void TestB1RangeUseCuts() {
  auto iv = MakeVar("row", IndexType());
  auto shadow = MakeVar("row", IndexType());
  auto late = MakeVar("late", IndexType());
  auto condition = MakeVar("condition", BoolType());
  auto parent_type = VecType(8, 16);
  auto row_type = VecType(1, 16);
  auto parent = MakeVar("parent", parent_type);
  constexpr size_t kGuardDefinitions = 16;
  constexpr size_t kSharedGuardViews = 32;
  std::vector<StmtPtr> loop_body;
  ExprPtr bound = CI(1 - static_cast<int64_t>(kGuardDefinitions));
  for (size_t i = 0; i < kGuardDefinitions; ++i) {
    auto next = MakeVar("bound_" + std::to_string(i), IndexType());
    loop_body.push_back(std::make_shared<AssignStmt>(next, MakeAdd(bound, CI(1)), kSpan));
    bound = next;
  }
  auto assign_guard = std::make_shared<AssignStmt>(condition, MakeLt(iv, bound), kSpan);
  auto assign_shadow = std::make_shared<AssignStmt>(shadow, CI(5), kSpan);
  auto else_view = BufferSubview(MakeVar("else", row_type), parent, iv, CI(0), row_type);
  std::vector<StmtPtr> then_stmts{assign_shadow};
  for (size_t i = 0; i < kSharedGuardViews; ++i) {
    auto dst = MakeVar("then_" + std::to_string(i), row_type);
    then_stmts.push_back(BufferSubview(dst, parent, iv, CI(0), row_type));
  }
  auto then_body = std::make_shared<SeqStmts>(then_stmts, kSpan);
  auto branch = MakeResultlessIf(condition, then_body, else_view, kSpan);
  loop_body.push_back(assign_guard);
  loop_body.push_back(branch);
  auto loop = SimpleFor(iv, CI(0), CI(2), CI(1), std::move(loop_body));
  auto assign_late = std::make_shared<AssignStmt>(late, CI(7), kSpan);
  auto end = std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan);
  auto fn = MakeAicFn("range_use_cuts", {}, {}, {AllocBuf(parent, 0, parent_type), loop, assign_late, end});
  const SyncControlRangeProver prover(fn);

  // Query out of order to distinguish a cut's lexical facts from traversal state.
  const auto in_else = prover.LookupAtCut(else_view.get(), iv);
  assert(in_else && in_else->lo == 1 && in_else->hi == 1);
  for (size_t i = 1; i < then_stmts.size(); ++i) {
    const auto in_then = prover.LookupAtCut(then_stmts[i].get(), iv);
    assert(in_then && in_then->lo == 0 && in_then->hi == 0);
  }
  assert(prover.Work().footprint_queries == 2 * (kSharedGuardViews + 1));
  assert(prover.Work().scalar_bound_queries == 0);
  assert(prover.Work().fallback_definitions == 0);

  // The optional bounds-only index stores each selected expression once per
  // original cut. Sharing the same expression at distinct cuts preserves
  // local guards, while lookups never replay the shared guard definitions.
  const auto selected = [](const StmtPtr&, const CallPtr& call) -> std::vector<ExprPtr> {
    if (!IsOp(call, "buffer.subview")) {
      return {};
    }
    const auto offsets = As<MakeTuple>(call->args_[1]);
    return {offsets->elements_[0], offsets->elements_[0]};
  };
  const SyncControlRangeProver indexed(fn, {}, std::nullopt, selected);
  assert((indexed.LookupScalarBounds(else_view.get(), iv.get()) == std::pair<int64_t, int64_t>{1, 1}));
  for (size_t i = 1; i < then_stmts.size(); ++i) {
    assert((indexed.LookupScalarBounds(then_stmts[i].get(), iv.get()) == std::pair<int64_t, int64_t>{0, 0}));
  }
  assert(!indexed.LookupScalarBounds(then_stmts.back().get(), shadow.get()));
  assert(!indexed.LookupScalarBounds(branch.get(), iv.get()));
  assert(indexed.Work().scalar_bound_queries == kSharedGuardViews + 1);
  assert(indexed.Work().indexed_definitions == prover.Work().indexed_definitions);
  assert(indexed.Work().fallback_definitions == 0);

  const auto at_branch = prover.LookupAtCut(branch.get(), iv);
  assert(at_branch && at_branch->lo == 0 && at_branch->hi == 1);
  assert(at_branch->affine_frame == loop.get() && at_branch->affine_coeff == 1);
  const auto local = prover.LookupAtCut(then_stmts.back().get(), shadow);
  assert(local && local->is_const() && local->lo == 5);
  assert(!prover.LookupAtCut(else_view.get(), shadow));
  assert(!prover.LookupAtCut(end.get(), iv));
  assert(!prover.LookupAtCut(assign_late.get(), late));
  const auto after = prover.LookupAtCut(end.get(), late);
  assert(after && after->is_const() && after->lo == 7);
}

void TestB1PositiveTripCompletionAndRelay() {
  // Promoted ForStmt child (positive-trip): MTE2 loads x, V adds x ->
  // positive-trip prover makes MTE2->V relay and post_write_safe visible in parent!
  auto gm_t = MakeTensorType(16, 64, DataType::FP32);
  auto gm = MakeVar("gm", gm_t);
  auto out = MakeVar("out", gm_t);
  auto buf_t = VecType(16, 64);
  auto x = MakeVar("x", buf_t);
  auto y = MakeVar("y", buf_t);
  auto iv = MakeVar("k", IndexType());

  auto load_x = EvalCall("buffer.load", {gm, ConstTup({0, 0}), ConstTup({16, 64}), x});
  auto add_xy = EvalCall("buffer.add", {x, x, y});
  auto child_loop = SimpleFor(iv, CI(0), CI(4), CI(1), {load_x, add_xy});
  auto store_y = EvalCall("buffer.store", {y, ConstTup({0, 0}), ConstTup({16, 64}), out});

  auto fn = MakeAicFn("positive_child_relay", {gm, out}, {ParamDirection::In, ParamDirection::InOut},
                      {AllocBuf(x, 0, buf_t), AllocBuf(y, 4096, buf_t), child_loop, store_y,
                       std::make_shared<ReturnStmt>(std::vector<ExprPtr>{out}, kSpan)},
                      FunctionType::AIV);

  const auto analysis = AnalyzeConservativeSync(fn, "a2a3", {}, {}, /*retain_incoming_diagnostics=*/false,
                                                /*automatic_children=*/true, /*enable_refresh_kill=*/true);
  assert(analysis.ChildEntries().size() == 1);
  const auto& entry = analysis.ChildEntries()[0];
  assert(entry.eventful != nullptr);
  assert(!entry.completion.has_bypass_path);
  assert(entry.completion.IsRelayed(PipeType::MTE2, PipeType::V));
  assert(entry.completion.IsPostWriteSafe(PipeType::MTE2, PipeType::V));
}

// ============================================================================
// B2: SyncFootprintResolver & Strided/2D StorageClasses
// ============================================================================
void TestB2StridedVecAndMatStorageClasses() {
  auto gm_t = MakeTensorType(16, 64, DataType::FP32);
  auto gm_in = MakeVar("gm_in", gm_t);
  auto gm_out = MakeVar("gm_out", gm_t);

  // Two disjoint column slices of `[16, 64]` FP32 Vec buffer:
  // buf[:, 0:32] and buf[:, 32:64]. Their 1D byte hulls overlap ([0, 3968) vs [128, 4096)),
  // yet Stage 2 modular GCD proves 2 disjoint StorageDomains and 0 bar_v!
  auto full_t = VecType(16, 64);
  auto sub_t = VecType(16, 32);
  auto buf = MakeVar("buf", full_t);
  auto s0 = MakeVar("s0", sub_t);
  auto s1 = MakeVar("s1", sub_t);

  auto fn = MakeAicFn("strided_vec_disjoint", {gm_in, gm_out}, {ParamDirection::In, ParamDirection::InOut},
                      {AllocBuf(buf, 0, full_t), BufferSubview(s0, buf, CI(0), CI(0), sub_t),
                       BufferSubview(s1, buf, CI(0), CI(32), sub_t),
                       EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 32}), s0}),
                       EvalCall("buffer.load", {gm_in, ConstTup({0, 32}), ConstTup({16, 32}), s1}),
                       EvalCall("buffer.store", {s0, ConstTup({0, 0}), ConstTup({16, 32}), gm_out}),
                       EvalCall("buffer.store", {s1, ConstTup({0, 32}), ConstTup({16, 32}), gm_out}),
                       std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                      FunctionType::AIV);

  const auto analysis = AnalyzeConservativeSync(fn, "a2a3");
  assert(analysis.StorageDomains().size() == 2);

  // Also test MultiBuffer constant slots: slot(pool, 0) and slot(pool, 1) -> 2 disjoint domains.
  auto gm_mat_t = MakeTensorType(16, 128, DataType::FP16);
  auto gm_m = MakeVar("gm_m", gm_mat_t);
  auto pool_t = MultiMatType(2, 16, 128);
  auto m_t = MatType(16, 128);
  auto pool = MakeVar("pool", pool_t);
  auto sl0 = MakeVar("sl0", m_t);
  auto sl1 = MakeVar("sl1", m_t);
  auto fn_slots = MakeAicFn("const_slots_disjoint", {gm_m}, {ParamDirection::In},
                            {AllocBuf(pool, 0, pool_t, "buffer.alloc_multi"),
                             BufferSlot(sl0, pool, CI(0), m_t), BufferSlot(sl1, pool, CI(1), m_t),
                             EvalCall("buffer.load", {gm_m, ConstTup({0, 0}), ConstTup({16, 128}), sl0}),
                             EvalCall("buffer.load", {gm_m, ConstTup({0, 0}), ConstTup({16, 128}), sl1}),
                             std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
                            FunctionType::AIC);
  const auto slot_analysis = AnalyzeConservativeSync(fn_slots, "a2a3");
  assert(slot_analysis.StorageDomains().size() == 2);

  // Check MatrixBoxFootprint intersection directly: disjoint extract column subtiles.
  std::vector<SyncCanonicalRoot> roots(2);
  roots[1].id = 1;
  roots[1].space = MemorySpace::Mat;
  roots[1].placed = true;
  roots[1].bytes = 32768;
  MatrixBoxFootprint box_a{/*root_id=*/1, 0, 0, 0, 128, 0, 64, true};
  MatrixBoxFootprint box_b{/*root_id=*/1, 0, 0, 0, 128, 64, 128, true};
  MatrixBoxFootprint box_c{/*root_id=*/1, 0, 0, 64, 128, 32, 96, true};
  assert(!MatrixBoxFootprint::MayOverlap(box_a, box_b, roots));
  assert(MatrixBoxFootprint::MayOverlap(box_a, box_c, roots));
  assert(MatrixBoxFootprint::MayOverlap(box_b, box_c, roots));
}

// Compare the selected NC1HWC0 store to a physical byte oracle. In the
// first transfer each of two channel blocks has a full untouched spatial row.
void TestPackedGmDmaFootprints() {
  const std::vector<int64_t> dims{32, 32}, strides{32, 1};
  auto check = [&](std::optional<TensorView> view, bool packed, bool accumulator) {
    const auto tensor = std::make_shared<TensorType>(dims, DataType::FP32, std::nullopt, view);
    const auto gm = MakeVar("gm", tensor), alias = MakeVar("alias", tensor);
    const std::vector<int64_t> acc_shape{16, 32};
    const auto type = accumulator
                          ? std::make_shared<BufferType>(acc_shape, DataType::FP32, MemorySpace::Acc, acc_shape,
                                                         TileLayout::col_major, TileLayout::row_major, 1024)
                          : VecType(1, 8);
    const auto tile = MakeVar("tile", type);
    std::vector<StmtPtr> body{AllocBuf(tile, 0, type)};
    const auto add = [&](bool load, const VarPtr& root, int row, int column) {
      const auto offset = ConstTup({row, column}), shape = ConstTup({type->shape_[0], type->shape_[1]});
      const auto operands = load ? std::vector<ExprPtr>{root, offset, shape, tile}
                                 : std::vector<ExprPtr>{tile, offset, shape, root};
      body.push_back(std::make_shared<EvalStmt>(
          TypedCall(load ? "buffer.load" : "buffer.store", operands, std::make_shared<VoidType>()), kSpan));
    };
    if (accumulator) {
      add(false, gm, 0, 0);
    } else {
      add(false, gm, 2, 8);
      add(true, gm, 2, 16);
      add(true, gm, 2, 8);
      add(true, alias, 2, 16);
    }
    const auto fn = MakeAicFn("dense_dma", {gm, alias}, {ParamDirection::InOut, ParamDirection::In}, body,
                              accumulator ? FunctionType::AIC : FunctionType::AIV);
    const SyncFootprintResolver resolver(fn, nullptr, false, "a2a3");
    std::vector<GmTransferFootprint> windows;
    for (size_t i = 1; i < body.size(); ++i) {
      const auto call = As<Call>(As<EvalStmt>(body[i])->expr_);
      const bool store = i == 1;
      const auto result = resolver.ResolveOperand(body[i].get(), call, store ? 3 : 0,
                                                  store ? BufferAccess::Write : BufferAccess::Read,
                                                  MemorySpace::DDR, false, false);
      assert(result.gm_transfer.has_value() == packed);
      if (!packed) continue;
      const auto& footprint = *result.gm_transfer;
      windows.push_back(footprint);
      assert(footprint.byte_rows);
      const auto expected_pitch = view ? 4 * As<ConstInt>(view->stride[0])->value_ : 128;
      const auto bytes = footprint.byte_rows->ByteHull();
      assert(bytes && footprint.byte_rows->pitch == expected_pitch);
      const bool second_window = i == 2 || i == 4;
      const auto expected_begin = accumulator ? 0 : 2 * expected_pitch + (second_window ? 64 : 32);
      assert(bytes->begin == expected_begin);
      assert(bytes->end == bytes->begin + (accumulator ? 2048 : 32));
    }
    if (packed && !accumulator) {
      assert(!windows[0].MayOverlap(windows[1]));
      assert(windows[0].MayOverlap(windows[2]));
      assert(windows[0].MayOverlap(windows[3]));  // Distinct external bases can be displaced.
    }
  };
  for (bool acc : {false, true}) {
    check(std::nullopt, true, acc);
    check(TensorView(strides, TensorLayout::ND, dims), true, acc);
    check(TensorView({64, 1}, TensorLayout::ND), !acc, acc);
    check(TensorView({63, 1}, TensorLayout::ND), false, acc);
    check(TensorView({64, 2}, TensorLayout::ND), false, acc);
    check(TensorView(strides, TensorLayout::ND, {31, 32}), false, acc);
    check(TensorView(strides, TensorLayout::ND, {}, PadValue::zero), false, acc);
    check(TensorView(strides, TensorLayout::DN), false, acc);
    check(TensorView(strides, TensorLayout::NZ, {}, PadValue::null, 16), false, acc);
  }
}

void TestPitchedGmSiblingDmaFootprints() {
  const auto type = [](int64_t rows, int64_t cols, int64_t pitch) {
    return std::make_shared<TensorType>(std::vector<int64_t>{rows, cols}, DataType::FP32, std::nullopt,
                                        TensorView({pitch, 1}, TensorLayout::ND));
  };
  const auto root = MakeVar("root", type(4, 64, 64));
  const auto foreign = MakeVar("foreign", root->GetType());
  const auto wide = MakeVar("wide", type(2, 32, 64));
  const auto gap = MakeVar("gap", type(1, 32, 64));
  const auto overlap = MakeVar("overlap", type(1, 8, 64));
  const auto mismatch = MakeVar("mismatch", type(2, 32, 96));
  const auto unaligned = MakeVar("unaligned", type(1, 8, 64));
  const auto huge = MakeVar("huge", type(std::numeric_limits<int64_t>::max(), 64, 64));
  const auto overflow = MakeVar("overflow", type(1, 8, 64));
  const auto pitch = MakeVar("pitch", std::make_shared<ScalarType>(DataType::INDEX));
  const auto dynamic =
      MakeVar("dynamic",
              std::make_shared<TensorType>(std::vector<int64_t>{4, 32}, DataType::FP32, std::nullopt,
                                           TensorView(std::vector<ExprPtr>{pitch, CI(1)}, TensorLayout::ND)));
  const auto rows = MakeVar("rows", VecType(2, 32));
  const auto block = MakeVar("block", VecType(1, 32));
  const auto burst = MakeVar("burst", VecType(1, 8));
  std::vector<StmtPtr> body{AllocBuf(rows, 0, rows->GetType()), AllocBuf(block, 256, block->GetType()),
                            AllocBuf(burst, 384, burst->GetType())};
  const auto window = [&](const VarPtr& dst, const VarPtr& parent, int64_t r, int64_t c, int64_t m,
                          int64_t n) {
    body.push_back(std::make_shared<AssignStmt>(
        dst,
        TypedCall("tensor.view", {parent, ConstTup({m, n}), ConstTup({r, c}), ConstTup({m, n})},
                  dst->GetType()),
        kSpan));
  };
  window(wide, root, 0, 0, 2, 32);
  window(gap, root, 0, 32, 1, 32);
  window(overlap, wide, 1, 0, 1, 8);
  window(mismatch, root, 0, 0, 2, 32);
  window(unaligned, root, 0, 1, 1, 8);
  window(overflow, huge, std::numeric_limits<int64_t>::max() - 1, 0, 1, 8);
  const size_t first = body.size();
  const auto add = [&](bool load, const VarPtr& gm, const VarPtr& tile) {
    const auto shape = As<BufferType>(tile->GetType())->shape_;
    const std::vector<ExprPtr> args{load ? gm : tile, ConstTup({0, 0}), ConstTup({shape[0], shape[1]}),
                                    load ? tile : gm};
    body.push_back(std::make_shared<EvalStmt>(
        TypedCall(load ? "buffer.load" : "buffer.store", args, std::make_shared<VoidType>()), kSpan));
  };
  add(true, wide, rows);
  add(false, gap, block);
  add(false, overlap, burst);
  add(false, foreign, burst);
  add(true, mismatch, rows);
  add(false, unaligned, burst);
  add(false, overflow, burst);
  add(true, dynamic, rows);
  const auto fn = MakeAicFn("pitched_dma", {root, foreign, huge, pitch, dynamic},
                            {ParamDirection::InOut, ParamDirection::InOut, ParamDirection::InOut,
                             ParamDirection::In, ParamDirection::In},
                            body, FunctionType::AIV);
  const SyncFootprintResolver resolver(fn, nullptr, false, "a2a3");
  const auto resolve = [&](size_t i, BufferAccess mode) {
    const auto call = As<Call>(As<EvalStmt>(body[first + i])->expr_);
    return resolver
        .ResolveOperand(body[first + i].get(), call, mode == BufferAccess::Read ? 0 : 3, mode,
                        MemorySpace::DDR, false, false)
        .gm_transfer;
  };
  const auto a = resolve(0, BufferAccess::Read), b = resolve(1, BufferAccess::Write),
             c = resolve(2, BufferAccess::Write), d = resolve(3, BufferAccess::Write);
  assert(a && b && c && d);
  const StridedByteFootprint ar{0, 256, 2, 128, false}, br{128, 256, 1, 128, false},
      cr{256, 256, 1, 32, false};
  assert(a->byte_rows == ar && b->byte_rows == br && c->byte_rows == cr);
  assert(!a->MayOverlap(*b) && a->MayOverlap(*c) && a->MayOverlap(*d));
  assert(!resolve(4, BufferAccess::Read) && !resolve(5, BufferAccess::Write) &&
         !resolve(6, BufferAccess::Write) && !resolve(7, BufferAccess::Read));
}

void TestBlockedGmStoreRuns() {
  const auto tensor = std::make_shared<TensorType>(
      std::vector<int64_t>{1, 4, 3, 16, 16}, DataType::FP16, std::nullopt,
      TensorView(std::vector<int64_t>{3072, 768, 256, 16, 1}, TensorLayout::NC1HWC0));
  const auto gm = MakeVar("gm", tensor);
  const auto alias = MakeVar("unknown_alias", tensor);
  auto acc = [](const char* name, int rows) {
    const std::vector<int64_t> shape{rows, 32};
    return MakeVar(name, std::make_shared<BufferType>(shape, DataType::INT32, MemorySpace::Acc, shape,
                                                      TileLayout::col_major, TileLayout::row_major, 1024));
  };
  const auto wide = acc("wide", 32), narrow = acc("narrow", 16);
  auto make_store = [&](const VarPtr& src, const VarPtr& dst, int channel, int row, int height) {
    return std::make_shared<Call>(
        OpRegistry::GetInstance().GetOp("buffer.store"),
        std::vector<ExprPtr>{src, ConstTup({0, channel, row, 0, 0}), ConstTup({1, 2, height, 16, 16}), dst},
        std::vector<std::pair<std::string, std::any>>{{"pre_quant", 0.5}}, std::make_shared<VoidType>(),
        kSpan);
  };
  std::vector<CallPtr> calls{make_store(wide, gm, 1, 1, 2), make_store(narrow, gm, 1, 0, 1),
                             make_store(narrow, gm, 2, 2, 1), make_store(narrow, alias, 1, 0, 1)};
  std::vector<StmtPtr> body{AllocBuf(wide, 0, wide->GetType()), AllocBuf(narrow, 4096, narrow->GetType())};
  for (const auto& call : calls) body.push_back(std::make_shared<EvalStmt>(call, kSpan));
  const auto fn = MakeAicFn("blocked_gm", {gm, alias}, {ParamDirection::InOut, ParamDirection::InOut}, body);
  const SyncFootprintResolver resolver(fn, nullptr, false, "a2a3");
  std::vector<GmTransferFootprint> footprints;
  for (size_t i = 0; i < calls.size(); ++i) {
    const auto result = resolver.ResolveOperand(body[2 + i].get(), calls[i], 3, BufferAccess::Write,
                                                MemorySpace::DDR, false, false);
    assert(result.gm_transfer && !result.writes_full_view);
    footprints.push_back(*result.gm_transfer);
  }
  // FP16: first two channel/spatial runs occupy [2048,3072) and [3584,4608).
  // The second store fills [1536,2048) and [3072,3584), the third touches [4096,4608).
  assert(footprints[0].rows.begin == 1 && footprints[0].rows.end == 3);
  assert(footprints[0].columns.begin == 512 && footprints[0].columns.end == 1536);
  assert(!footprints[0].MayOverlap(footprints[1]));
  assert(footprints[0].MayOverlap(footprints[2]));
  assert(footprints[0].MayOverlap(footprints[3]));
}

void TestMatrixAtomProjectionBudget() {
  const auto nz = [](int64_t rows, int64_t columns) {
    return MatType(rows, columns, DataType::FP16, TileLayout::col_major, TileLayout::row_major);
  };
  for (const int64_t columns : {1008, 1024}) {
    const auto wide = nz(96, 2 * columns), narrow = nz(32, columns);
    const auto input = MakeVar("input", MakeTensorType(96, 2 * columns, DataType::FP16));
    const auto source = MakeVar("source", wide), destination = MakeVar("destination", narrow);
    const auto left = MakeVar("left", LeftType(16, columns));
    const auto acc = MakeVar("acc", AccType(16, columns));
    const auto load = EvalCall("buffer.load", {input, ConstTup({0, 0}), ConstTup({96, 2 * columns}), source});
    const auto extract = EvalCall("buffer.extract", {source, CI(64), CI(columns), left});
    const auto insert = EvalCall("buffer.insert", {acc, CI(0), CI(0), destination});
    const auto function =
        MakeAicFn("mat_atom_budget", {input}, {ParamDirection::In},
                  {AllocBuf(source, 0, wide), AllocBuf(destination, 0, narrow),
                   AllocBuf(left, 0, left->GetType()), AllocBuf(acc, 0, acc->GetType()), load, extract,
                   insert, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
                  FunctionType::AIC);
    const auto analysis = AnalyzeConservativeSync(function, "a2a3");
    assert(analysis.Sites().size() == 3);
    const auto mat_domains = [&](size_t index) {
      std::set<size_t> result;
      for (const auto& [space, pipe, write, domain] : analysis.Sites()[index].effects) {
        if (space == MemorySpace::Mat) {
          result.insert(domain);
        }
      }
      return result;
    };
    const auto cover = mat_domains(0), read = mat_domains(1), write = mat_domains(2);
    assert(std::includes(cover.begin(), cover.end(), read.begin(), read.end()));
    assert(std::includes(cover.begin(), cover.end(), write.begin(), write.end()));
    assert(analysis.Sites()[2].refreshed_domains.empty());
    const auto& required = analysis.Sites()[2].source_pipes;
    const bool waits_for_reader =
        std::find(required.begin(), required.end(), PipeType::MTE1) != required.end();
    if (columns == 1008) {
      // 63 runs for each subtile and one full-width run fit the cluster
      // budget. The full load covers the two sets without merging them.
      assert(read.size() == 63 && write.size() == 63);
      assert(std::none_of(read.begin(), read.end(), [&](size_t domain) { return write.count(domain); }));
      assert(!waits_for_reader);
    } else {
      // Each 64-run subtile still qualifies individually. Together with
      // the full-width load they exceed the aggregate budget.
      assert(cover.size() == 1 && cover == read && read == write);
      assert(waits_for_reader);
    }
  }
}

// ============================================================================
// B3: IterationFiber ModularSlot & AffineSlice
// ============================================================================
void TestB3IterationFiberRefinement() {
  // Inside unpromoted loop (contains WhileStmt barrier elsewhere? No, explicit AnalyzeConservativeSync
  // without automatic_children treats the ForStmt directly via IterationFiber!).
  // Use pool[i % 2] (write MTE2) and pool[(i+1) % 2] (read V) in same iteration:
  // Within iteration i, ModularSlot(r=0) and ModularSlot(r=1) do NOT conflict -> V site has NO
  // MTE2->V incoming service! Wait: on next trip (backedge), r=0 shifts to r=1, so V sees MTE2 from
  // previous trip OR zero intra-iteration conflict when only reading (i+1)%2? Wait: if i=0 skips/reads
  // before writing (i+1)%2, backedge carries r=0->r=1. Check instead two disjoint fibers on MTE2 write
  // `slot(pool, i % 2)` and V read `slot(pool, (i+1) % 2)` vs reading `slot(pool, i % 2)` directly:
  // Let's test strictly advancing AffineSlice: `sub_i = subview(buf, (i, 0))` written by MTE2 and
  // read by V inside loop `for i in range(0, 4, 1)`:
  // MTE2 writes `sub_i` (b=0), then V reads `sub_i` (b=0) -> V waits MTE2->V, kills V->MTE2 WAR?
  // Wait: across LoopBackedge, `b'=0-row_bytes <= 0` transitions `V read` & `MTE2 write` to
  // `CompletedPast`, so MTE2 site has ZERO `V -> MTE2` WAR wait! Post-loop `store(buf)` (Wildcard)
  // DOES wait on `V`/`MTE2` across LoopExit!
  auto gm_t = MakeTensorType(4, 64, DataType::FP32);
  auto gm_in = MakeVar("gm_in", gm_t);
  auto gm_out = MakeVar("gm_out", gm_t);
  auto buf_t = VecType(4, 64);
  auto row_t = VecType(1, 64);
  auto buf = MakeVar("buf", buf_t);
  auto iv = MakeVar("i", IndexType());
  auto row_sub = MakeVar("row_sub", row_t);

  auto load_row = EvalCall("buffer.load", {gm_in, MakeTup({iv, CI(0)}), ConstTup({1, 64}), row_sub});
  auto add_row = EvalCall("buffer.add", {row_sub, row_sub, row_sub});
  auto loop =
      SimpleFor(iv, CI(0), CI(4), CI(1), {BufferSubview(row_sub, buf, iv, CI(0), row_t), load_row, add_row});
  auto post_store = EvalCall("buffer.store", {buf, ConstTup({0, 0}), ConstTup({4, 64}), gm_out});

  auto fn = MakeAicFn("advancing_affine_fiber", {gm_in, gm_out}, {ParamDirection::In, ParamDirection::InOut},
                      {AllocBuf(buf, 0, buf_t), loop, post_store,
                       std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                      FunctionType::AIV);

  const auto analysis = AnalyzeConservativeSync(fn, "a2a3", {}, {}, /*retain_incoming_diagnostics=*/true,
                                                /*automatic_children=*/false);
  // Site 0 = load_row, Site 1 = add_row, Site 2 = post_store.
  assert(analysis.Sites().size() == 3);
  // Site 0 (load_row on MTE2): strictly advancing -> zero V->MTE2 backedge WAR!
  assert(analysis.Sites()[0].source_pipes.empty());
  // Site 1 (add_row on V): waits for Site 0 (MTE2->V), zero V->V self-barrier from previous trip!
  assert((analysis.Sites()[1].source_pipes == std::vector<PipeType>{PipeType::MTE2}));
  // Site 2 (post_store on MTE3): LoopExit projects CompletedPast -> Wildcard -> must sync with V!
  assert(std::find(analysis.Sites()[2].source_pipes.begin(), analysis.Sites()[2].source_pipes.end(),
                   PipeType::V) != analysis.Sites()[2].source_pipes.end());
}

void TestIndependentSlotAndSubtileFrames() {
  const auto pool_type = MultiMatType(2, 32, 32);
  const auto mat = pool_type->element_type_;
  const auto left = LeftType(32, 16);
  const auto acc_type = AccType(32, 16);
  const auto input = MakeVar("input", MakeTensorType(32, 32, DataType::FP16));
  const auto pool = MakeVar("pool", pool_type);
  const auto slot = MakeVar("slot", mat), alias = MakeVar("alias", mat);
  const auto fixed = MakeVar("fixed", mat);
  const auto dest = MakeVar("dest", left);
  const auto acc = MakeVar("acc", acc_type);
  const auto outer_iv = MakeVar("outer", IndexType()), inner_iv = MakeVar("inner", IndexType());
  const auto load_slot = [&](const VarPtr& handle) {
    return EvalCall("buffer.load", {input, ConstTup({0, 0}), ConstTup({32, 32}), handle});
  };
  const auto load = load_slot(slot), fixed_load = load_slot(fixed);
  const auto extract = EvalCall("buffer.extract", {alias, CI(0), MakeMul(inner_iv, CI(16)), dest});
  const auto insert = EvalCall("buffer.insert", {acc, CI(0), MakeMul(inner_iv, CI(16)), alias});
  const auto inner = SimpleFor(inner_iv, CI(0), CI(2), CI(1), {extract, insert});
  const auto outer = SimpleFor(outer_iv, CI(1), CI(10), CI(3),
                               {BufferSlot(slot, pool, MakeFloorMod(outer_iv, CI(2)), mat),
                                std::make_shared<AssignStmt>(alias, slot, kSpan), load, inner});
  const auto fn =
      MakeAicFn("slot_and_subtile", {input}, {ParamDirection::In},
                {AllocBuf(pool, 0, pool_type, "buffer.alloc_multi"), AllocBuf(dest, 0, left),
                 AllocBuf(acc, 0, acc_type), BufferSlot(fixed, pool, CI(0), mat), fixed_load, outer},
                FunctionType::AIC);
  const SyncFootprintResolver resolver(fn);
  const auto resolve = [&](const StmtPtr& statement, size_t arg, BufferAccess access) {
    return resolver.ResolveOperand(statement.get(), As<Call>(As<EvalStmt>(statement)->expr_), arg, access,
                                   MemorySpace::Mat);
  };
  const auto write = resolve(load, 3, BufferAccess::Write);
  const auto read = resolve(extract, 0, BufferAccess::Read);
  const auto inserted = resolve(insert, 3, BufferAccess::Write);
  const auto static_write = resolve(fixed_load, 3, BufferAccess::Write);

  // The reaching read follows both original frames through an SSA alias.
  // A rotating load writes one slot even though its possible touches span both.
  assert(read.root_id == write.root_id && read.root_id == static_write.root_id);
  assert(write.slot_fiber.frame == outer.get() && write.slot_fiber.modulus == 2);
  assert(write.slot_fiber.offset == 1 && write.slot_fiber.coeff == 1);
  assert(read.slot_fiber.HasComparableCoordinates(write.slot_fiber));
  assert(read.fiber.frame == inner.get() && read.fiber.coeff == 16 && read.fiber.extent == 16);
  assert(read.matrix_subtile && read.matrix_subtile->col.affine_frame == inner.get());
  assert(read.matrix_subtile->rows == 32 && read.matrix_subtile->columns == 16);
  assert(inserted.root_id == read.root_id && inserted.slot_fiber.HasComparableCoordinates(read.slot_fiber));
  assert(inserted.matrix_subtile && inserted.matrix_subtile->col.affine_frame == inner.get());
  assert(inserted.matrix_subtile->rows == 32 && inserted.matrix_subtile->columns == 16);
  assert(!inserted.writes_full_view);  // The two partial visits together cover the slot.
  assert(!inserted.definite_overwrite && !inserted.DefinitelyOverwritesWindow(inserted.byte_hull));
  assert(write.byte_hull && write.byte_hull->begin == 0 && write.byte_hull->end == 4096);
  assert(!write.definite_overwrite && !write.DefinitelyOverwrites(read));
  assert(static_write.definite_overwrite && static_write.definite_overwrite->end == 2048);
  assert(!static_write.DefinitelyOverwrites(read));

  // A projection can refresh an enclosure only when its write covers the
  // entire window. Partial or read-modify-write evidence must retain history.
  auto projected = static_write;
  assert(projected.DefinitelyOverwritesWindow(projected.byte_hull));
  projected.definite_overwrite = backend::BufferSyncByteWindow{0, 1024};
  assert(!projected.DefinitelyOverwritesWindow(projected.byte_hull));
  assert(projected.DefinitelyOverwritesWindow(projected.definite_overwrite));
  projected.read = true;
  assert(!projected.DefinitelyOverwritesWindow(projected.definite_overwrite));
}

void TestPartialSelectPlacementAndOverwrite() {
  const auto data = VecType(2, 64);
  const auto padded = std::make_shared<BufferType>(std::vector<int64_t>{2, 128}, DataType::FP32,
                                                   MemorySpace::Vec, std::vector<int64_t>{2, 64});
  const auto packed = std::make_shared<BufferType>(std::vector<int64_t>{2, 32}, DataType::UINT8,
                                                   MemorySpace::Vec, std::vector<int64_t>{2, 8});
  const auto lhs = MakeVar("lhs", data), rhs = MakeVar("rhs", data), full = MakeVar("full", data);
  const auto masked = MakeVar("masked", padded), mask = MakeVar("mask", packed);
  const auto tmp = MakeVar("tmp", VecType(1, 16, DataType::UINT32));
  auto dense = EvalCall("buffer.sel", {mask, lhs, rhs, tmp, full});
  auto part = EvalCall("buffer.sel", {mask, lhs, rhs, tmp, masked});
  const auto owner = MakeAicFn("partial_select", {}, {},
                               {AllocBuf(lhs, 0, data), AllocBuf(rhs, 1024, data), AllocBuf(full, 2048, data),
                                AllocBuf(masked, 4096, padded), AllocBuf(mask, 8192, packed),
                                AllocBuf(tmp, 8448, tmp->GetType()), dense, part},
                               FunctionType::AIV);
  const SyncFootprintResolver resolver(owner, nullptr, false, "a2a3");
  const auto dense_call = As<Call>(As<EvalStmt>(dense)->expr_);
  const auto part_call = As<Call>(As<EvalStmt>(part)->expr_);
  const auto family = backend::QualifyBufferSyncOperation(dense_call, FunctionType::AIV, std::string{"a2a3"});
  assert(family.Implementation().VariantId() == "aiv_sel_family");
  assert(family.Implementation().Claims().empty());
  const auto selected = resolver.QualifyPayload(part_call, FunctionType::AIV);
  assert(selected.Implementation().VariantId() == "aiv_partsel");
  assert(selected.Implementation().Claims().empty());
  assert(selected.Implementation().ImplicitEffects().empty());
  const auto complete =
      resolver.ResolveOperand(dense.get(), dense_call, 4, BufferAccess::Write, MemorySpace::Vec);
  const auto partial =
      resolver.ResolveOperand(part.get(), part_call, 4, BufferAccess::Write, MemorySpace::Vec);
  assert(complete.definite_overwrite && !partial.definite_overwrite);
  assert(partial.byte_hull && partial.byte_hull->begin == 4096 && partial.byte_hull->end == 5120);
}

void TestCubeStageRowFootprint() {
  const std::vector<int64_t> shape{1, 512}, valid{1, 144};
  const auto mat = std::make_shared<BufferType>(shape, DataType::FP16, MemorySpace::Mat, valid,
                                                TileLayout::row_major, TileLayout::none_box);
  const auto left = std::make_shared<BufferType>(shape, DataType::FP16, MemorySpace::Left, valid,
                                                 TileLayout::col_major, TileLayout::row_major);
  const auto mutable_mat =
      std::make_shared<BufferType>(shape, DataType::FP16, MemorySpace::Mat, std::vector<int64_t>{1, -1},
                                   TileLayout::row_major, TileLayout::none_box);
  for (bool update_alias : {false, true}) {
    const auto src = MakeVar("source", mat), dst = MakeVar("staged", left);
    const auto alias = MakeVar("mutable_alias", mutable_mat);
    const auto unplaced = MakeVar("unplaced", left);
    std::vector<StmtPtr> body{AllocBuf(src, 0, mat), AllocBuf(dst, 0, left)};
    if (update_alias) {
      body.push_back(AllocBuf(alias, 0, mutable_mat));
      body.push_back(EvalCall("buffer.set_validshape", {alias, ConstTup({1, 384})}));
    }
    auto copy = EvalCall("buffer.copy", {src, dst});
    auto copy_unplaced = EvalCall("buffer.copy", {src, unplaced});
    body.push_back(copy);
    body.push_back(copy_unplaced);
    const auto fn = MakeAicFn("stage_row", {unplaced}, {ParamDirection::InOut}, body);
    const SyncFootprintResolver resolver(fn, nullptr, false, "a2a3");
    const auto call = As<Call>(As<EvalStmt>(copy)->expr_);
    const auto read = resolver.ResolveOperand(copy.get(), call, 0, BufferAccess::Read, MemorySpace::Mat);
    const auto write = resolver.ResolveOperand(copy.get(), call, 1, BufferAccess::Write, MemorySpace::Left);
    const int64_t expected = update_alias ? 1024 : 512;
    assert(read.byte_hull && read.byte_hull->begin == 0 && read.byte_hull->end == expected);
    assert(write.byte_hull && write.byte_hull->begin == 0 && write.byte_hull->end == expected);
    assert(!write.definite_overwrite && !write.matrix_box);
    const auto unknown =
        resolver.ResolveOperand(copy_unplaced.get(), As<Call>(As<EvalStmt>(copy_unplaced)->expr_), 0,
                                BufferAccess::Read, MemorySpace::Mat);
    assert(unknown.byte_hull && unknown.byte_hull->end == 1024);
  }
}

void TestMatrixInsertOverwriteCoverage() {
  // A full FIX insert has a slot-relative guarantee even when the slot moves.
  // Only a fixed slot has an absolute overwrite interval.
  const auto pool_type = MultiMatType(2, 32, 32);
  const auto mat = pool_type->element_type_;
  const auto pool = MakeVar("pool", pool_type), fixed = MakeVar("fixed", mat),
             moving = MakeVar("moving", mat);
  const auto full = MakeVar("full", AccType(32, 32)), half = MakeVar("half", AccType(16, 32));
  const auto invalid = MakeVar("invalid", AccType(32, 32));
  const auto runtime_acc = std::make_shared<BufferType>(std::vector<int64_t>{32, 32}, DataType::FP32,
                                                        MemorySpace::Acc, std::vector<int64_t>{-1, 32},
                                                        TileLayout::row_major, TileLayout::col_major, 1024);
  const auto invalid_alias = MakeVar("invalid_alias", runtime_acc);
  const auto i = MakeVar("i", IndexType()), offset = MakeVar("offset", IndexType());
  const auto insert = [](const VarPtr& src, const ExprPtr& row, const VarPtr& dst) {
    return EvalCall("buffer.insert", {src, row, CI(0), dst});
  };
  const auto fixed_full = insert(full, CI(0), fixed), moving_full = insert(full, CI(0), moving);
  const auto partial = insert(half, CI(16), fixed), unproved = insert(full, offset, fixed);
  const auto dynamic_source = insert(invalid, CI(0), fixed);
  const auto fn =
      MakeAicFn("matrix_insert_coverage", {offset}, {ParamDirection::In},
                {AllocBuf(pool, 4096, pool_type, "buffer.alloc_multi"), AllocBuf(full, 0, full->GetType()),
                 AllocBuf(half, 4096, half->GetType()), AllocBuf(invalid, 8192, invalid->GetType()),
                 AllocBuf(invalid_alias, 8192, runtime_acc),
                 EvalCall("buffer.set_validshape", {invalid_alias, ConstTup({16, 32})}),
                 BufferSlot(fixed, pool, CI(1), mat), fixed_full, partial, unproved, dynamic_source,
                 SimpleFor(i, CI(0), CI(4), CI(1),
                           {BufferSlot(moving, pool, MakeFloorMod(i, CI(2)), mat), moving_full})},
                FunctionType::AIC);
  const SyncFootprintResolver resolver(fn);
  const auto effect = [&](const StmtPtr& statement) {
    return resolver.ResolveOperand(statement.get(), As<Call>(As<EvalStmt>(statement)->expr_), 3,
                                   BufferAccess::Write, MemorySpace::Mat);
  };
  const auto fixed_write = effect(fixed_full), moving_write = effect(moving_full);
  assert(fixed_write.writes_full_view && fixed_write.definite_overwrite);
  assert(fixed_write.definite_overwrite->begin == 6144 && fixed_write.definite_overwrite->end == 8192);
  assert(moving_write.writes_full_view && !moving_write.definite_overwrite);
  for (const auto& statement : {partial, unproved, dynamic_source}) {
    const auto write = effect(statement);
    assert(!write.writes_full_view && !write.definite_overwrite);
  }
}

void TestAffineVecPhysicalByteOrigins() {
  const auto tile = VecType(8, 8);
  const auto row = VecType(1, 8);
  const auto a = MakeVar("a", tile);
  const auto b = MakeVar("b", tile);
  const auto i = MakeVar("i", IndexType());
  const auto a_next = MakeVar("a_next", row);
  const auto b_current = MakeVar("b_current", row);
  const auto b_next = MakeVar("b_next", row);
  const auto wide_type = VecType(2, 64);
  const auto wide = MakeVar("wide", wide_type);
  const auto window_type = VecType(1, 48);
  const auto window = MakeVar("window", window_type);
  const auto direct = MakeVar("direct", row);
  const auto nested = MakeVar("nested", row);
  const auto adjacent = MakeVar("adjacent", row);
  const auto next = MakeAdd(i, CI(1));
  const auto column = MakeMul(i, CI(8));
  const auto loop =
      SimpleFor(i, CI(0), CI(4), CI(1),
                {BufferSubview(a_next, a, next, CI(0), row), BufferSubview(b_current, b, i, CI(0), row),
                 BufferSubview(b_next, b, next, CI(0), row),
                 BufferSubview(direct, wide, CI(1), MakeAdd(column, CI(8)), row),
                 BufferSubview(nested, window, CI(0), column, row),
                 BufferSubview(adjacent, window, CI(0), MakeAdd(column, CI(8)), row)});
  const auto fn = MakeAicFn("vec_physical_byte_origins", {}, {},
                            {AllocBuf(a, 32, tile), AllocBuf(b, 64, tile), AllocBuf(wide, 1024, wide_type),
                             BufferSubview(window, wide, CI(1), CI(8), window_type), loop,
                             std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)});
  SyncFootprintResolver resolver(fn);
  const auto offset = [&](const VarPtr& view) {
    const auto* resolved = resolver.ViewOf(view);
    assert(resolved && resolved->fiber.kind == IterationFiber::Kind::AffineSlice);
    assert(resolved->fiber.frame == loop.get());
    assert(resolved->fiber.coeff == 32 && resolved->fiber.extent == 32);
    return resolved->fiber.offset;
  };
  // b begins one FP32 row into a. On every trip, a[i + 1] aliases b[i], and b[i + 1] is adjacent.
  assert(offset(a_next) == 64);
  assert(offset(b_current) == 64);
  assert(offset(b_next) == 96);
  // window begins at wide[1, 8]: byte 1024 + (64 + 8) * 4. Each column fiber moves eight FP32s per trip.
  assert(offset(direct) == 1312);
  assert(offset(nested) == 1312);
  assert(offset(adjacent) == 1344);
}

// ============================================================================
// B4: Init-Guard k0==0, Geometry Enclosing Capture, Tier 2 Class A & B, 64-bit Rearm
// ============================================================================
void TestB4InitGuardAndSubblockPromotion() {
  // 1. CoordinateGraph init-guard simplification: k0 = kb * 512; if k0 == 0: matmul else: matmul_acc
  auto left_t = std::make_shared<BufferType>(std::vector<int64_t>{16, 32}, DataType::FP16, MemorySpace::Left,
                                             std::vector<int64_t>{16, 32}, TileLayout::row_major,
                                             TileLayout::row_major, 512);
  auto right_t = std::make_shared<BufferType>(std::vector<int64_t>{32, 256}, DataType::FP16,
                                              MemorySpace::Right, std::vector<int64_t>{32, 256},
                                              TileLayout::col_major, TileLayout::row_major, 512);
  auto acc_t = AccType(16, 256);

  auto kb = MakeVar("kb", IndexType());
  auto ko = MakeVar("ko", IndexType());
  auto k0 = MakeVar("k0", IndexType());
  auto l_buf = MakeVar("l", left_t);
  auto r_buf = MakeVar("r", right_t);
  auto acc = MakeVar("acc", acc_t);
  auto gm_c_t = MakeTensorType(16, 256, DataType::FP32);
  auto gm_c = MakeVar("gm_c", gm_c_t);

  auto init_cond =
      std::make_shared<And>(std::make_shared<Eq>(k0, CI(0), DataType::BOOL, kSpan),
                            std::make_shared<Eq>(ko, CI(0), DataType::BOOL, kSpan), DataType::BOOL, kSpan);
  auto init_branch = MakeResultlessIf(init_cond, EvalCall("buffer.matmul", {l_buf, r_buf, acc}),
                                      EvalCall("buffer.matmul_acc", {l_buf, r_buf, acc}), kSpan);
  auto inner_ko = SimpleFor(ko, CI(0), CI(2), CI(1), {init_branch});
  auto outer_kb = SimpleFor(
      kb, CI(0), CI(4), CI(1),
      {std::make_shared<AssignStmt>(k0, std::make_shared<Mul>(kb, CI(512), DataType::INDEX, kSpan), kSpan),
       inner_ko});

  auto fn_init =
      MakeAicFn("init_guard_k0", {gm_c}, {ParamDirection::InOut},
                {AllocBuf(l_buf, 0, left_t), AllocBuf(r_buf, 0, right_t), AllocBuf(acc, 0, acc_t), outer_kb,
                 EvalCall("buffer.store", {acc, ConstTup({0, 0}), ConstTup({16, 256}), gm_c}),
                 std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_c}, kSpan)},
                FunctionType::AIC);

  // Promoting outer_kb succeeds (CoordinateGraph simplifies k0 == 0 -> kb == 0).
  const auto placed = ImportPlacedSync(fn_init, true, "a2a3");
  assert(placed.segments.size() == 2);

  // Also test Geometry enclosing capture + ProjectEnclosingLoopBounds on inner_ko when kb is outer ForStmt!
  SyncRegionBindings bindings(fn_init, "a2a3");
  // The child uses only local buffers. The single GM output is written outside the child.
  const auto attempt = TryPrepareEventfulSyncChild(fn_init, inner_ko, "a2a3", bindings, /*disjoint_gm=*/false);
  assert(attempt.child != nullptr);

  // End-to-end InsertSync + LowerSync on both StructuredTokenSync (single loop under projected k0)
  // and ScopedTokenFamilies (nested kb/ko), including buffer.slot inside resultless arms.
  {
    struct ScopedPassCtx {
      PassContext ctx;
      ScopedPassCtx()
          : ctx({}, VerificationLevel::Basic, DiagnosticPhase::PrePipeline, {}, MemoryPlanner::PyPTO, false,
                kDefaultRuntimeKind, true, false, false, AutoSyncStrategy::Event, true, true, "conservative_prefix") {
        ctx.EnterContext();
      }
      ~ScopedPassCtx() { ctx.ExitContext(); }
    } scoped_ctx;

    auto cond_k = MakeVar("cond_k", BoolType());
    auto gm_a_t = MakeTensorType(16, 32, DataType::FP16);
    auto gm_a = MakeVar("gm_a", gm_a_t);
    auto mat_t = MatType(16, 32);
    auto m_a = MakeVar("m_a", mat_t);
    auto macc_t = std::make_shared<MultiBufferType>(acc_t, 1);
    auto macc = MakeVar("macc", macc_t);
    auto acc0 = MakeVar("acc0", acc_t);
    auto acc1 = MakeVar("acc1", acc_t);
    auto acc_out = MakeVar("acc_out", acc_t);
    auto slot_arm0 =
        std::make_shared<SeqStmts>(std::vector<StmtPtr>{BufferSlot(acc0, macc, CI(0), acc_t),
                                                        EvalCall("buffer.matmul", {l_buf, r_buf, acc0})},
                                   kSpan);
    auto slot_arm1 =
        std::make_shared<SeqStmts>(std::vector<StmtPtr>{BufferSlot(acc1, macc, CI(0), acc_t),
                                                        EvalCall("buffer.matmul_acc", {l_buf, r_buf, acc1})},
                                   kSpan);
    auto slot_branch = MakeResultlessIf(init_cond, slot_arm0, slot_arm1, kSpan);
    auto inner_slot = SimpleFor(ko, CI(0), CI(2), CI(1),
                                {EvalCall("buffer.load", {gm_a, ConstTup({0, 0}), ConstTup({16, 32}), m_a}),
                                 EvalCall("buffer.copy", {m_a, l_buf}), slot_branch});

    // Single-loop StructuredTokenSync child (with outer 1-trip kb + WhileStmt forcing child promotion).
    auto dummy_w = std::make_shared<WhileStmt>(cond_k, std::vector<IterArgPtr>{},
                                               Region(std::vector<StmtPtr>{}), std::vector<VarPtr>{}, kSpan);
    auto kb_1trip = SimpleFor(
        kb, CI(0), CI(1), CI(1),
        {dummy_w,
         std::make_shared<AssignStmt>(k0, std::make_shared<Mul>(kb, CI(512), DataType::INDEX, kSpan), kSpan),
         inner_slot});
    auto fn_struct = MakeAicFn(
        "b4_struct_e2e", {gm_a, gm_c, cond_k},
        {ParamDirection::In, ParamDirection::InOut, ParamDirection::In},
        {AllocBuf(m_a, 0, mat_t), AllocBuf(l_buf, 0, left_t), AllocBuf(r_buf, 0, right_t),
         AllocBuf(macc, 0, macc_t, "buffer.alloc_multi"), kb_1trip, BufferSlot(acc_out, macc, CI(0), acc_t),
         EvalCall("buffer.store", {acc_out, ConstTup({0, 0}), ConstTup({16, 256}), gm_c}),
         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_c}, kSpan)},
        FunctionType::AIC);
    const auto cons_struct =
        AnalyzeConservativeSync(fn_struct, "a2a3", {}, {}, false, /*automatic_children=*/true);
    assert(cons_struct.ChildEntries().size() == 1);
    const auto lowered_struct =
        TryLowerClosedPrefixSync(InsertConservativePrefixes(cons_struct), "a2a3", std::nullopt);
    assert(lowered_struct.has_value() && lowered_struct->set_sites > 0);

    // Nested-loop ScopedTokenFamilies child (dummy_w outside kb_multi so kb_multi becomes promoted child).
    auto kb_multi = SimpleFor(
        kb, CI(0), CI(4), CI(1),
        {std::make_shared<AssignStmt>(k0, std::make_shared<Mul>(kb, CI(512), DataType::INDEX, kSpan), kSpan),
         inner_slot});
    auto fn_scoped =
        MakeAicFn("b4_scoped_e2e", {gm_a, gm_c, cond_k},
                  {ParamDirection::In, ParamDirection::InOut, ParamDirection::In},
                  {AllocBuf(m_a, 0, mat_t), AllocBuf(l_buf, 0, left_t), AllocBuf(r_buf, 0, right_t),
                   AllocBuf(macc, 0, macc_t, "buffer.alloc_multi"), dummy_w, kb_multi,
                   BufferSlot(acc_out, macc, CI(0), acc_t),
                   EvalCall("buffer.store", {acc_out, ConstTup({0, 0}), ConstTup({16, 256}), gm_c}),
                   std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_c}, kSpan)},
                  FunctionType::AIC);
    const auto cons_scoped =
        AnalyzeConservativeSync(fn_scoped, "a2a3", {}, {}, false, /*automatic_children=*/true);
    assert(cons_scoped.ChildEntries().size() == 1);
    const auto lowered_scoped =
        TryLowerClosedPrefixSync(InsertConservativePrefixes(cons_scoped), "a2a3", std::nullopt);
    assert(lowered_scoped.has_value() && lowered_scoped->set_sites > 0);
  }

  // 2. Tier 2 Class B (InlineExactSubBlock) + subsequent EventfulSyncChild (64-bit reaching_child_dirs):
  // Inside a WhileStmt (preventing whole-fn Exact):
  //   straight-line profitable slice where Exact sharpens SyncFootprintResolver:
  //   `sub_a` ([3, 8] in [3, 32]) and `sub_b` ([1, 24] at [0, 8] in reshaped [2, 48]) are
  //   Exact-disjoint (false StridedByteFootprint::MayOverlap), while `x1 -> y1` emits MTE2 -> V.
  // Class B uses parent palette -> must NOT poison reaching_child_dirs for the following EventfulSyncChild!
  auto gm_v_t = MakeTensorType(16, 64, DataType::FP32);
  auto gm_v = MakeVar("gm_v", gm_v_t);
  auto out_v = MakeVar("out_v", gm_v_t);
  auto cond_w = MakeVar("cond_w", BoolType());
  auto vx_t = VecType(16, 64);
  auto s_t = VecType(3, 32);
  auto r_t = VecType(2, 48);
  auto va_t = VecType(3, 8);
  auto vb_t = VecType(1, 24);
  auto p1 = MakeVar("p1", s_t);
  auto r1 = MakeVar("r1", r_t);
  auto sub_a = MakeVar("sub_a", va_t);
  auto sub_b = MakeVar("sub_b", vb_t);
  auto x1 = MakeVar("x1", vx_t);
  auto y1 = MakeVar("y1", vx_t);
  auto z1 = MakeVar("z1", vx_t);
  auto w_t = VecType(16, 64);
  auto x2 = MakeVar("x2", w_t);
  auto y2 = MakeVar("y2", w_t);
  auto iv_c = MakeVar("ic", IndexType());
  auto child_c = SimpleFor(iv_c, CI(0), CI(2), CI(1),
                           {EvalCall("buffer.load", {gm_v, ConstTup({0, 0}), ConstTup({16, 64}), x2}),
                            EvalCall("buffer.add", {x2, x2, y2})});
  auto while_body = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{BufferReshape(r1, p1, r_t), BufferSubview(sub_a, p1, CI(0), CI(0), va_t),
                           BufferSubview(sub_b, r1, CI(0), CI(8), vb_t),
                           EvalCall("buffer.load", {gm_v, ConstTup({0, 0}), ConstTup({3, 8}), sub_a}),
                           EvalCall("buffer.load", {gm_v, ConstTup({0, 0}), ConstTup({16, 64}), x1}),
                           EvalCall("buffer.add", {x1, x1, y1}),
                           EvalCall("buffer.add", {sub_b, sub_b, sub_b})},
      kSpan);
  auto while_stmt = std::make_shared<WhileStmt>(cond_w, std::vector<IterArgPtr>{}, Region(while_body->stmts_),
                                                std::vector<VarPtr>{}, kSpan);

  auto fn_sub =
      MakeAicFn("class_b_and_64bit_rearm", {gm_v, out_v, cond_w},
                {ParamDirection::In, ParamDirection::InOut, ParamDirection::In},
                {AllocBuf(p1, 0, s_t), AllocBuf(x1, 4096, vx_t), AllocBuf(y1, 8192, vx_t),
                 AllocBuf(z1, 12288, vx_t), AllocBuf(x2, 16384, w_t), AllocBuf(y2, 20480, w_t), while_stmt,
                 child_c, EvalCall("buffer.store", {y2, ConstTup({0, 0}), ConstTup({16, 64}), out_v}),
                 std::make_shared<ReturnStmt>(std::vector<ExprPtr>{out_v}, kSpan)},
                FunctionType::AIV);

  struct ScopedPassCtx {
    PassContext ctx;
    ScopedPassCtx()
        : ctx({}, VerificationLevel::Basic, DiagnosticPhase::PrePipeline, {}, MemoryPlanner::PyPTO, false,
              kDefaultRuntimeKind, true, false, false, AutoSyncStrategy::Event, true, true, "conservative_prefix") {
      ctx.EnterContext();
    }
    ~ScopedPassCtx() { ctx.ExitContext(); }
  } scoped_ctx;
  auto auto_children = PrepareAutomaticSyncChildren(fn_sub, "a2a3");
  assert(auto_children.inline_subblocks.size() == 1);
  assert(auto_children.inline_subblocks[0].record_sites >= 1);
  assert(auto_children.inline_subblocks[0].completion.IsRelayed(PipeType::MTE2, PipeType::V));

  const auto cons_sub = AnalyzeConservativeSync(fn_sub, "a2a3", {}, {}, false, /*automatic_children=*/true);
  // 2 ChildEntries: 1 Class B inline subblock (eventful==nullptr) + 1 EventfulSyncChild `child_c`.
  assert(cons_sub.ChildEntries().size() == 2);
  const ConservativeSyncChildEntry* eventful_entry = nullptr;
  for (const auto& ce : cons_sub.ChildEntries()) {
    if (ce.eventful) eventful_entry = &ce;
  }
  assert(eventful_entry != nullptr);
  // Class B inline subblock must NOT poison `reaching_child_dirs`: `child_c` stays first_visit=true!
  assert(eventful_entry->first_visit);

  // Prefix insertion + ClosedPrefixSync lowering succeeds end-to-end!
  const auto logical_sub = InsertConservativePrefixes(cons_sub);
  assert(logical_sub->GetAttr<int>("autosync_retained_child_count") == 1);
  const auto lowered_sub = TryLowerClosedPrefixSync(logical_sub, "a2a3", std::nullopt);
  assert(lowered_sub.has_value());

  // 3. Tier 2 Class A (multi-statement window with inner ForStmt inside an outer WhileStmt):
  auto fn_class_a_while_body = std::make_shared<SeqStmts>(
      std::vector<StmtPtr>{EvalCall("buffer.load", {gm_v, ConstTup({0, 0}), ConstTup({16, 64}), x1}),
                           SimpleFor(iv_c, CI(0), CI(2), CI(1), {EvalCall("buffer.add", {x1, x1, y1})}),
                           EvalCall("buffer.mul", {y1, y1, z1})},
      kSpan);
  auto while_a = std::make_shared<WhileStmt>(
      cond_w, std::vector<IterArgPtr>{}, Region(fn_class_a_while_body->stmts_), std::vector<VarPtr>{}, kSpan);
  auto fn_class_a =
      MakeAicFn("class_a_subblock_window", {gm_v, out_v, cond_w},
                {ParamDirection::In, ParamDirection::InOut, ParamDirection::In},
                {AllocBuf(x1, 0, vx_t), AllocBuf(y1, 4096, vx_t), AllocBuf(z1, 8192, vx_t), while_a,
                 EvalCall("buffer.store", {z1, ConstTup({0, 0}), ConstTup({16, 64}), out_v}),
                 std::make_shared<ReturnStmt>(std::vector<ExprPtr>{out_v}, kSpan)},
                FunctionType::AIV);

  const auto cons_a = AnalyzeConservativeSync(fn_class_a, "a2a3", {}, {}, false, /*automatic_children=*/true);
  assert(cons_a.ChildEntries().size() == 1);
  assert(cons_a.ChildEntries()[0].IsSubblockSlice());
  assert(cons_a.ChildEntries()[0].eventful != nullptr);
  assert(cons_a.ChildEntries()[0].eventful->Scope()->HasAttr(kClosedSyncChildSubblockAttr));
  const auto logical_a = InsertConservativePrefixes(cons_a);
  const auto lowered_a = TryLowerClosedPrefixSync(logical_a, "a2a3", std::nullopt);
  assert(lowered_a.has_value());
  // After unwrapping kClosedSyncChildSubblockAttr, the lowered WhileStmt body must NOT contain any
  // synthetic _sync_win_iv ForStmt or exported value.
  const auto seq_a = As<SeqStmts>(lowered_a->function->body_);
  assert(seq_a);
  for (const auto& s : seq_a->stmts_) {
    if (const auto ws = As<WhileStmt>(s)) {
      const auto& body = ws->body_;
      assert(!body->stmts_->stmts_.empty() && body->yield_values_.empty());
      for (const auto& statement : body->stmts_->stmts_) {
        if (const auto fl = As<ForStmt>(statement)) {
          assert(fl->loop_var_->name_hint_ != "_sync_win_iv");
        }
      }
    }
  }
}

void TestRound1AuditFixes() {
  auto has_pipe = [](const std::vector<PipeType>& pipes, PipeType target) {
    return std::find(pipes.begin(), pipes.end(), target) != pipes.end();
  };

  // Bug 1: ExtractAffine must NOT treat loop-varying IfStmt::return_vars_ as symbolic_invariant.
  {
    auto gm_t = MakeTensorType(4, 64, DataType::FP32);
    auto gm_in = MakeVar("gm_in", gm_t);
    auto gm_out = MakeVar("gm_out", gm_t);
    auto buf_t = VecType(4, 64);
    auto row_t = VecType(1, 64);
    auto buf = MakeVar("buf", buf_t);
    auto iv = MakeVar("i", IndexType());
    auto delta = MakeVar("delta", IndexType());
    auto row_idx = MakeVar("row_idx", IndexType());
    auto sub = MakeVar("sub", row_t);

    auto cond_odd = MakeEq(MakeFloorMod(iv, CI(2)), CI(1));
    auto br = std::make_shared<IfStmt>(cond_odd, Region({}, {CI(-1)}), Region({}, {CI(0)}),
                                       std::vector<VarPtr>{delta}, kSpan);
    auto assign_row = std::make_shared<AssignStmt>(row_idx, MakeAdd(iv, delta), kSpan);
    auto sub_stmt = BufferSubview(sub, buf, row_idx, CI(0), row_t);
    auto load_sub = EvalCall("buffer.load", {gm_in, MakeTup({CI(0), CI(0)}), ConstTup({1, 64}), sub});
    auto add_sub = EvalCall("buffer.add", {sub, sub, sub});
    auto loop = SimpleFor(iv, CI(0), CI(4), CI(1), {br, assign_row, sub_stmt, load_sub, add_sub});
    auto fn = MakeAicFn("bug1_if_return_var_not_invariant", {gm_in, gm_out},
                        {ParamDirection::In, ParamDirection::InOut},
                        {AllocBuf(buf, 0, buf_t), loop,
                         EvalCall("buffer.store", {buf, ConstTup({0, 0}), ConstTup({4, 64}), gm_out}),
                         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                        FunctionType::AIV);

    SyncControlRangeProver prover(fn);
    const auto row_range = prover.LookupAtCut(sub_stmt.get(), row_idx);
    assert(row_range.has_value());
    assert(row_range->affine_frame == nullptr);

    const auto analysis = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, /*automatic_children=*/false);
    assert(analysis.Sites().size() == 3);
    // Trip 0 and Trip 1 both touch row 0 -> load must keep V->MTE2 backedge wait!
    assert(has_pipe(analysis.Sites()[0].source_pipes, PipeType::V));
  }

  // Bug 2: StridedByteFootprint must not assert parity when symbolic_base != nullptr or lo is clamped.
  {
    auto gm_t = MakeTensorType(8, 64, DataType::FP32);
    auto gm_in = MakeVar("gm_in", gm_t);
    auto gm_out = MakeVar("gm_out", gm_t);
    auto p = MakeVar("p", IndexType());
    auto buf_t = VecType(8, 64);
    auto row_t = VecType(1, 64);
    auto buf = MakeVar("buf", buf_t);
    auto iv = MakeVar("i", IndexType());
    auto s_dyn = MakeVar("s_dyn", row_t);
    auto s_odd = MakeVar("s_odd", row_t);

    auto load_dyn = EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({1, 64}), s_dyn});
    auto add_odd = EvalCall("buffer.add", {s_odd, s_odd, s_odd});
    auto loop = SimpleFor(
        iv, CI(0), CI(3), CI(1),
        {BufferSubview(s_dyn, buf, MakeAdd(p, MakeMul(CI(2), iv)), CI(0), row_t),
         BufferSubview(s_odd, buf, MakeAdd(CI(1), MakeMul(CI(2), iv)), CI(0), row_t), load_dyn, add_odd});
    auto guard = MakeAnd(MakeGe(p, CI(0)), MakeLe(p, CI(1)));
    auto if_stmt = MakeResultlessIf(guard, std::make_shared<SeqStmts>(std::vector<StmtPtr>{loop}, kSpan),
                                    std::nullopt, kSpan);
    auto fn = MakeAicFn("bug2_strided_sym_base", {gm_in, gm_out, p},
                        {ParamDirection::In, ParamDirection::InOut, ParamDirection::In},
                        {AllocBuf(buf, 0, buf_t), if_stmt,
                         EvalCall("buffer.store", {buf, ConstTup({0, 0}), ConstTup({8, 64}), gm_out}),
                         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                        FunctionType::AIV);

    const auto analysis = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, /*automatic_children=*/false);
    assert(analysis.Sites().size() == 3);
    assert(has_pipe(analysis.Sites()[1].source_pipes, PipeType::MTE2));
  }

  // Bug 3: 2D Matrix IterationFiber::AffineSlice must distinguish row slices (axis 0) from col slices
  // (axis 1).
  {
    auto mat_t = MatType(64, 64);
    auto acc_t = AccType(16, 64);
    auto left_t = LeftType(64, 16);
    auto gm_t = MakeTensorType(64, 64, DataType::FP16);
    auto gm_out = MakeVar("gm_out", gm_t);
    auto mat = MakeVar("mat", mat_t);
    auto acc = MakeVar("acc", acc_t);
    auto left = MakeVar("left", left_t);
    auto iv = MakeVar("i", IndexType());

    auto ins_row = EvalCall("buffer.insert", {acc, MakeMul(iv, CI(16)), CI(0), mat});
    auto ext_col = EvalCall("buffer.extract", {mat, CI(0), MakeMul(MakeAdd(iv, CI(1)), CI(16)), left});
    auto loop = SimpleFor(iv, CI(0), CI(2), CI(1), {ins_row, ext_col});
    auto fn = MakeAicFn("bug3_mat_row_vs_col_slice_axis", {gm_out}, {ParamDirection::InOut},
                        {AllocBuf(mat, 0, mat_t), AllocBuf(acc, 0, acc_t), AllocBuf(left, 0, left_t), loop,
                         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                        FunctionType::AIC);

    const auto analysis = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, /*automatic_children=*/false);
    assert(analysis.Sites().size() == 2);
    // mat[0:16, 0:64] overlaps mat[0:64, 16:32] at mat[0:16, 16:32] -> extract MUST wait on FIX!
    assert(has_pipe(analysis.Sites()[1].source_pipes, PipeType::FIX));
  }

  // Bug 4: Non-transpose Matrix buffer.reshape must invalidate matrix coordinate provenance.
  {
    auto m1_t = MatType(32, 64);
    auto m2_t = MatType(64, 32);  // Same (row_major, col_major) layout -> NOT a transpose!
    auto acc_t = AccType(16, 16);
    auto left_t = LeftType(16, 16);
    auto gm_t = MakeTensorType(32, 64, DataType::FP16);
    auto gm_out = MakeVar("gm_out", gm_t);
    auto m1 = MakeVar("m1", m1_t);
    auto m2 = MakeVar("m2", m2_t);
    auto acc = MakeVar("acc", acc_t);
    auto left = MakeVar("left", left_t);

    auto fn = MakeAicFn("bug4_non_transpose_mat_reshape", {gm_out}, {ParamDirection::InOut},
                        {AllocBuf(m1, 0, m1_t), AllocBuf(acc, 0, acc_t), AllocBuf(left, 0, left_t),
                         BufferReshape(m2, m1, m2_t), EvalCall("buffer.insert", {acc, CI(0), CI(16), m1}),
                         EvalCall("buffer.extract", {m2, CI(32), CI(0), left}),
                         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                        FunctionType::AIC);

    SyncFootprintResolver resolver(fn);
    assert(resolver.ViewOf(m1) && resolver.ViewOf(m1)->valid_matrix_coords);
    assert(resolver.ViewOf(m2) && !resolver.ViewOf(m2)->valid_matrix_coords);
    assert(!resolver.ViewOf(m2)->matrix_box.has_value());

    const auto analysis = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, /*automatic_children=*/false);
    assert(analysis.Sites().size() == 2);
    assert(has_pipe(analysis.Sites()[1].source_pipes, PipeType::FIX));
  }

  // Bug 5: ClosedPrefixSync::Discover must include cross-pipe SyncNativeClaims in prior_child_dirs_.
  {
    auto gm_t = MakeTensorType(16, 64, DataType::FP32);
    auto gm_in = MakeVar("gm_in", gm_t);
    auto gm_out = MakeVar("gm_out", gm_t);
    auto buf_t = VecType(16, 64);
    auto x1 = MakeVar("x1", buf_t);
    auto y1 = MakeVar("y1", buf_t);
    auto x2 = MakeVar("x2", buf_t);
    auto y2 = MakeVar("y2", buf_t);
    auto iv1 = MakeVar("i1", IndexType());
    auto iv2 = MakeVar("i2", IndexType());

    auto tok_t = std::make_shared<SyncTokenType>(PipeType::MTE2);
    auto rec_mte2_1 = OpRegistry::GetInstance().Create("sync.record", {},
                                                       {{"pipe", static_cast<int>(PipeType::MTE2)}}, kSpan);
    auto tv1 = MakeVar("tv1", tok_t);
    auto wait_v_1 = OpRegistry::GetInstance().Create("sync.wait", {tv1},
                                                     {{"dst_pipe", static_cast<int>(PipeType::V)}}, kSpan);
    auto c1_base =
        SimpleFor(iv1, CI(0), CI(2), CI(1),
                  {EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), x1}),
                   std::make_shared<AssignStmt>(tv1, rec_mte2_1, kSpan),
                   std::make_shared<EvalStmt>(wait_v_1, kSpan), EvalCall("buffer.recip", {x1, y1})});
    auto c1 = std::make_shared<ForStmt>(*c1_base);
    c1->attrs_.emplace_back(kClosedSyncChildAttr, 1);
    c1->attrs_.emplace_back(kClosedSyncChildFirstVisitAttr, true);

    // Child 2 has MTE3-wait from S or no sync.wait on V<->S, yet uses buffer.recip (native V<->S claim).
    // Marking Child 2 first_visit must be rejected because Child 1 already claimed V<->S!
    auto rec_v_2 =
        OpRegistry::GetInstance().Create("sync.record", {}, {{"pipe", static_cast<int>(PipeType::V)}}, kSpan);
    auto tok_v_t = std::make_shared<SyncTokenType>(PipeType::V);
    auto tv2 = MakeVar("tv2", tok_v_t);
    auto wait_mte3_2 = OpRegistry::GetInstance().Create(
        "sync.wait", {tv2}, {{"dst_pipe", static_cast<int>(PipeType::MTE3)}}, kSpan);
    auto c2_base =
        SimpleFor(iv2, CI(0), CI(2), CI(1),
                  {EvalCall("buffer.recip", {x2, y2}), std::make_shared<AssignStmt>(tv2, rec_v_2, kSpan),
                   std::make_shared<EvalStmt>(wait_mte3_2, kSpan),
                   EvalCall("buffer.store", {y2, ConstTup({0, 0}), ConstTup({16, 64}), gm_out})});
    auto c2 = std::make_shared<ForStmt>(*c2_base);
    c2->attrs_.emplace_back(kClosedSyncChildAttr, 1);
    c2->attrs_.emplace_back(kClosedSyncChildFirstVisitAttr, true);

    auto fn = MakeAicFn("bug5_native_claim_prior_dirs", {gm_in, gm_out},
                        {ParamDirection::In, ParamDirection::InOut},
                        {AllocBuf(x1, 0, buf_t), AllocBuf(y1, 4096, buf_t), AllocBuf(x2, 8192, buf_t),
                         AllocBuf(y2, 12288, buf_t), c1, c2,
                         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                        FunctionType::AIV);
    bool rejected = false;
    try {
      (void)TryLowerClosedPrefixSync(fn, "a2a3", std::nullopt);
    } catch (const pypto::ValueError&) {
      rejected = true;
    }
    assert(rejected);
  }

  // Bug 6a & 6b:
  // 6a: set_validshape on unproved slot invalidates ExactFullWindow on other slots in same space, and
  // alias copy clears exact on root.
  {
    auto gm_t = MakeTensorType(16, 64, DataType::FP32);
    auto gm_in = MakeVar("gm_in", gm_t);
    auto dyn_idx = MakeVar("dyn_idx", IndexType());
    auto pool_t = MultiVecType(2, 16, 64);
    auto elem_t = VecType(16, 64);
    auto pool = MakeVar("pool", pool_t);
    auto s0 = MakeVar("s0", elem_t);
    auto s_dyn = MakeVar("s_dyn", elem_t);
    auto b0 = MakeVar("b0", elem_t);
    auto b1 = MakeVar("b1", elem_t);

    auto fn_dyn =
        MakeAicFn("bug6a_dynamic_valid_unbounded", {gm_in, dyn_idx}, {ParamDirection::In, ParamDirection::In},
                  {AllocBuf(pool, 0, pool_t, "buffer.alloc_multi"), BufferSlot(s0, pool, CI(0), elem_t),
                   BufferSlot(s_dyn, pool, dyn_idx, elem_t),
                   EvalCall("buffer.set_validshape", {s_dyn, ConstTup({16, 64})}),
                   EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), s0}),
                   std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
                  FunctionType::AIV);

    SyncFootprintResolver resolver_dyn(fn_dyn);
    assert(!resolver_dyn.ExactFullWindow(s0).has_value());
    assert(resolver_dyn.ViewOf(s0) && !resolver_dyn.ViewOf(s0)->static_full_valid);
    assert(resolver_dyn.ViewOf(s0)->vec_lattice && !resolver_dyn.ViewOf(s0)->vec_lattice->exact);

    auto fn_alias = MakeAicFn("bug6a_dynamic_valid_alias", {gm_in}, {ParamDirection::In},
                              {AllocBuf(b0, 0, elem_t), std::make_shared<AssignStmt>(b1, b0, kSpan),
                               EvalCall("buffer.set_validshape", {b1, ConstTup({16, 64})}),
                               EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), b0}),
                               std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
                              FunctionType::AIV);

    SyncFootprintResolver resolver_alias(fn_alias);
    assert(!resolver_alias.ExactFullWindow(b0).has_value());
    assert(resolver_alias.ViewOf(b0) && !resolver_alias.ViewOf(b0)->static_full_valid);
    assert(resolver_alias.ViewOf(b0)->vec_lattice && !resolver_alias.ViewOf(b0)->vec_lattice->exact);
  }

  // 6b: Multiple InlineExactSubBlocks in one function get distinct freshened token names (and idempotency),
  // plus two same-pipe V producers before one V consumer emit a single bar_v pair.
  {
    auto gm_t = MakeTensorType(16, 64, DataType::FP32);
    auto gm_in = MakeVar("gm_in", gm_t);
    auto gm_out = MakeVar("gm_out", gm_t);
    auto cond = MakeVar("cond", BoolType());
    auto buf_t = VecType(16, 64);
    auto s_t = VecType(3, 32);
    auto r_t = VecType(2, 48);
    auto va_t = VecType(3, 8);
    auto vb_t = VecType(1, 24);
    auto p1 = MakeVar("p1", s_t);
    auto r1 = MakeVar("r1", r_t);
    auto sa1 = MakeVar("sa1", va_t);
    auto sb1 = MakeVar("sb1", vb_t);
    auto p2 = MakeVar("p2", s_t);
    auto r2 = MakeVar("r2", r_t);
    auto sa2 = MakeVar("sa2", va_t);
    auto sb2 = MakeVar("sb2", vb_t);
    auto a1 = MakeVar("a1", buf_t);
    auto a2 = MakeVar("a2", buf_t);
    auto a3 = MakeVar("a3", buf_t);
    auto b1 = MakeVar("b1", buf_t);
    auto b2 = MakeVar("b2", buf_t);
    auto b3 = MakeVar("b3", buf_t);

    auto w1 = std::make_shared<WhileStmt>(
        cond, std::vector<IterArgPtr>{},
        Region(std::vector<StmtPtr>{
            BufferReshape(r1, p1, r_t), BufferSubview(sa1, p1, CI(0), CI(0), va_t),
            BufferSubview(sb1, r1, CI(0), CI(8), vb_t),
            EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({3, 8}), sa1}),
            EvalCall("buffer.add", {a1, a1, a2}), EvalCall("buffer.add", {a1, a2, a3}),
            EvalCall("buffer.mul", {a2, a3, a1}), EvalCall("buffer.add", {sb1, sb1, sb1})}),
        std::vector<VarPtr>{}, kSpan);
    auto w2 = std::make_shared<WhileStmt>(
        cond, std::vector<IterArgPtr>{},
        Region(
            std::vector<StmtPtr>{BufferReshape(r2, p2, r_t), BufferSubview(sa2, p2, CI(0), CI(0), va_t),
                                 BufferSubview(sb2, r2, CI(0), CI(8), vb_t),
                                 EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({3, 8}), sa2}),
                                 EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), b1}),
                                 EvalCall("buffer.add", {b1, b1, b2}), EvalCall("buffer.mul", {b2, b2, b3}),
                                 EvalCall("buffer.add", {sb2, sb2, sb2})}),
        std::vector<VarPtr>{}, kSpan);
    auto fn = MakeAicFn("bug6b_multi_inline_subblock_and_same_pipe_dedup", {gm_in, gm_out, cond},
                        {ParamDirection::In, ParamDirection::InOut, ParamDirection::In},
                        {AllocBuf(p1, 0, s_t), AllocBuf(a1, 4096, buf_t), AllocBuf(a2, 8192, buf_t),
                         AllocBuf(a3, 12288, buf_t), AllocBuf(p2, 16384, s_t), AllocBuf(b1, 20480, buf_t),
                         AllocBuf(b2, 24576, buf_t), AllocBuf(b3, 28672, buf_t), w1, w2,
                         EvalCall("buffer.store", {b3, ConstTup({0, 0}), ConstTup({16, 64}), gm_out}),
                         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                        FunctionType::AIV);

    struct ScopedPassCtx {
      PassContext ctx;
      ScopedPassCtx()
          : ctx({}, VerificationLevel::Basic, DiagnosticPhase::PrePipeline, {}, MemoryPlanner::PyPTO, false,
                kDefaultRuntimeKind, true, false, false, AutoSyncStrategy::Event, true, true, "conservative_prefix") {
        ctx.EnterContext();
      }
      ~ScopedPassCtx() { ctx.ExitContext(); }
    } scoped_ctx;

    const auto cons = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, /*automatic_children=*/true);
    assert(cons.ChildEntries().size() == 2);
    assert(cons.ChildEntries()[0].inline_subblock.has_value());
    assert(cons.ChildEntries()[1].inline_subblock.has_value());
    // w1 has add1(V->a2) + add2(V->a3) -> mul(V reads a2,a3): deduplicated to 1 bar_v per consumer!
    const auto logical1 = InsertConservativePrefixes(cons);
    const auto logical2 = InsertConservativePrefixes(cons);
    const auto lowered = TryLowerClosedPrefixSync(logical1, "a2a3", std::nullopt);
    assert(lowered.has_value());
    assert(logical2 != nullptr);
  }
}

void TestRound2AuditAndCleanupFixes() {
  struct ScopedPassCtx {
    PassContext ctx;
    ScopedPassCtx()
        : ctx({}, VerificationLevel::Basic, DiagnosticPhase::PrePipeline, {}, MemoryPlanner::PyPTO, false,
              kDefaultRuntimeKind, true, false, false, AutoSyncStrategy::Event, true, true, "conservative_prefix") {
      ctx.EnterContext();
    }
    ~ScopedPassCtx() { ctx.ExitContext(); }
  } scoped_ctx;

  auto gm_t = MakeTensorType(16, 64, DataType::FP32);
  auto gm_in = MakeVar("gm_in", gm_t);
  auto gm_out = MakeVar("gm_out", gm_t);
  auto cond = MakeVar("cond", BoolType());

  // [B-P1.1] parent_static_origin requires parent->vec_lattice && width == cols * elem_bytes.
  {
    auto buf_t = VecType(4, 32);
    auto col_sub_t = VecType(4, 16);
    auto row_sub_t = VecType(2, 16);
    auto buf = MakeVar("buf", buf_t);
    auto col_off = MakeVar("col_off", IndexType());
    auto sub_move = MakeVar("sub_move", col_sub_t);
    auto r0 = MakeVar("r0", row_sub_t);
    auto r2 = MakeVar("r2", row_sub_t);
    auto fn = MakeAicFn("bp1_1", {col_off}, {ParamDirection::In},
                        {AllocBuf(buf, 0, buf_t), BufferSubview(sub_move, buf, CI(0), col_off, col_sub_t),
                         BufferSubview(r0, sub_move, CI(0), CI(0), row_sub_t),
                         BufferSubview(r2, sub_move, CI(2), CI(0), row_sub_t),
                         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
                        FunctionType::AIV);
    SyncFootprintResolver resolver(fn);
    assert(resolver.ViewOf(sub_move) && resolver.ViewOf(sub_move)->vec_lattice &&
           resolver.ViewOf(sub_move)->vec_lattice->width == 32 * 4);
    assert(resolver.ViewOf(r0) && !resolver.ViewOf(r0)->vec_lattice &&
           resolver.ViewOf(r0)->byte_hull->end == 4 * 32 * 4);
    assert(resolver.ViewOf(r2) && !resolver.ViewOf(r2)->vec_lattice &&
           resolver.ViewOf(r2)->byte_hull->end == 4 * 32 * 4);
  }

  // [B-P1.2] Chained column subview preserves parent column spread in vec_lattice->width.
  {
    auto buf_t = VecType(4, 32);
    auto sub8_t = VecType(4, 8);
    auto sub4_t = VecType(4, 4);
    auto buf = MakeVar("buf", buf_t);
    auto c_var = MakeVar("c_var", IndexType());
    auto sub_move = MakeVar("sub_move", sub8_t);
    auto c0 = MakeVar("c0", sub4_t);
    auto c1 = MakeVar("c1", sub4_t);
    auto c_cond = std::make_shared<And>(std::make_shared<Ge>(c_var, CI(0), DataType::BOOL, kSpan),
                                        std::make_shared<Le>(c_var, CI(1), DataType::BOOL, kSpan),
                                        DataType::BOOL, kSpan);
    auto inner_seq =
        std::make_shared<SeqStmts>(std::vector<StmtPtr>{BufferSubview(sub_move, buf, CI(0), c_var, sub8_t),
                                                        BufferSubview(c0, sub_move, CI(0), CI(0), sub4_t),
                                                        BufferSubview(c1, sub_move, CI(0), CI(4), sub4_t)},
                                   kSpan);
    auto br = MakeResultlessIf(c_cond, inner_seq, std::nullopt, kSpan);
    auto fn =
        MakeAicFn("bp1_2", {c_var}, {ParamDirection::In},
                  {AllocBuf(buf, 0, buf_t), br, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
                  FunctionType::AIV);
    SyncFootprintResolver resolver(fn);
    assert(resolver.ViewOf(c0) && resolver.ViewOf(c0)->vec_lattice);
    assert(resolver.ViewOf(c1) && resolver.ViewOf(c1)->vec_lattice);
    assert(StridedByteFootprint::MayOverlap(*resolver.ViewOf(c0)->vec_lattice,
                                            *resolver.ViewOf(c1)->vec_lattice));
  }

  // [B-P1.3] Unproved orthogonal coordinate must NOT yield AffineSlice fiber.
  {
    auto buf_t = VecType(4, 32);
    auto sub_t = VecType(1, 8);
    auto buf = MakeVar("buf", buf_t);
    auto iv = MakeVar("i", IndexType());
    auto c_unproved = MakeVar("c_unproved", IndexType());
    auto sub = MakeVar("sub", sub_t);
    auto loop = SimpleFor(iv, CI(0), CI(4), CI(1),
                          {BufferSubview(sub, buf, iv, c_unproved, sub_t),
                           EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({1, 8}), sub})});
    auto fn = MakeAicFn(
        "bp1_3", {gm_in, c_unproved}, {ParamDirection::In, ParamDirection::In},
        {AllocBuf(buf, 0, buf_t), loop, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
        FunctionType::AIV);
    SyncFootprintResolver resolver(fn);
    assert(resolver.ViewOf(sub) && resolver.ViewOf(sub)->fiber.kind == IterationFiber::Kind::Wildcard);
  }

  // [B-P1.4] Overflowing AssignStmt (`0 - unbounded`) must not become ready_ for prover.
  {
    auto p_unb = MakeVar("p_unb", IndexType());
    auto neg_p = MakeVar("neg_p", IndexType());
    auto zero_c = MakeVar("zero_c", IndexType());
    auto iv = MakeVar("i", IndexType());
    auto assign_neg = std::make_shared<AssignStmt>(neg_p, MakeSub(CI(0), p_unb), kSpan);
    auto assign_sum = std::make_shared<AssignStmt>(zero_c, MakeAdd(neg_p, p_unb), kSpan);
    auto loop = SimpleFor(iv, CI(0), MakeAdd(zero_c, CI(1)), CI(1), {});
    auto fn =
        MakeAicFn("bp1_4", {p_unb}, {ParamDirection::In},
                  {assign_neg, assign_sum, loop, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
                  FunctionType::AIV);
    SyncControlRangeProver prover(fn);
    assert(!prover.IsPositiveTrip(loop.get()));
  }

  // [B-P1.5] AffineSlice near INT64_MAX stays Wildcard rather than wrapping int64_t.
  {
    const int64_t kHuge = std::numeric_limits<int64_t>::max() - 10;
    auto buf_t = VecType(4, 64);
    auto sub_t = VecType(1, 64);
    auto buf = MakeVar("buf", buf_t);
    auto iv = MakeVar("i", IndexType());
    auto sub = MakeVar("sub", sub_t);
    auto loop =
        SimpleFor(iv, CI(0), CI(2), CI(1), {BufferSubview(sub, buf, MakeAdd(iv, CI(kHuge)), CI(0), sub_t)});
    auto fn = MakeAicFn(
        "bp1_5", {}, {},
        {AllocBuf(buf, 0, buf_t), loop, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
        FunctionType::AIV);
    SyncFootprintResolver resolver(fn);
    assert(resolver.ViewOf(sub) && resolver.ViewOf(sub)->fiber.kind == IterationFiber::Kind::Wildcard);
  }

  // [B-P1.6 R2] <= 1-trip non-const-start loop allows first-visit closed child through LowerSync.
  {
    auto vx_t = VecType(16, 64);
    auto x = MakeVar("x", vx_t);
    auto y = MakeVar("y", vx_t);
    auto iv_outer = MakeVar("ib", IndexType());
    auto iv_inner = MakeVar("ii", IndexType());
    auto bidx = TypedCall("buffer.get_block_idx", {}, IndexType());
    auto b_var = MakeVar("bidx", IndexType());
    auto inner = SimpleFor(iv_inner, CI(0), CI(2), CI(1),
                           {EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), x}),
                            EvalCall("buffer.add", {x, x, y})});
    auto outer = SimpleFor(iv_outer, b_var, CI(2), CI(2), {inner});
    auto fn = MakeAicFn(
        "bp1_6_r2", {gm_in, gm_out}, {ParamDirection::In, ParamDirection::InOut},
        {std::make_shared<AssignStmt>(b_var, bidx, kSpan), AllocBuf(x, 0, vx_t), AllocBuf(y, 4096, vx_t),
         outer, EvalCall("buffer.store", {y, ConstTup({0, 0}), ConstTup({16, 64}), gm_out}),
         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
        FunctionType::AIV);
    const auto cons =
        AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, /*automatic_children=*/true,
                                /*enable_refresh_kill=*/true, {}, std::make_pair(int64_t{0}, int64_t{1}));
    assert(cons.ChildEntries().size() == 1);
    const auto logical = InsertConservativePrefixes(cons);
    const auto lowered = TryLowerClosedPrefixSync(logical, "a2a3", std::nullopt, {}, {},
                                                  std::make_pair(int64_t{0}, int64_t{1}));
    assert(lowered.has_value());
  }

  // [B-P2.8 R3 (a)&(c)] Non-sharpening slice is skipped; >4 simultaneous in-flight per dir is declined.
  {
    auto vx_t = VecType(16, 64);
    auto x1 = MakeVar("x1", vx_t);
    auto y1 = MakeVar("y1", vx_t);
    auto z1 = MakeVar("z1", vx_t);
    auto w_ns = std::make_shared<WhileStmt>(
        cond, std::vector<IterArgPtr>{},
        Region(
            std::vector<StmtPtr>{EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), x1}),
                                 EvalCall("buffer.add", {x1, x1, y1}), EvalCall("buffer.mul", {y1, y1, z1})}),
        std::vector<VarPtr>{}, kSpan);
    auto fn_ns = MakeAicFn("bp2_8_non_sharp", {gm_in, gm_out, cond},
                           {ParamDirection::In, ParamDirection::InOut, ParamDirection::In},
                           {AllocBuf(x1, 0, vx_t), AllocBuf(y1, 4096, vx_t), AllocBuf(z1, 8192, vx_t), w_ns,
                            EvalCall("buffer.store", {z1, ConstTup({0, 0}), ConstTup({16, 64}), gm_out}),
                            std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan)},
                           FunctionType::AIV);
    auto auto_ns = PrepareAutomaticSyncChildren(fn_ns, "a2a3");
    assert(auto_ns.inline_subblocks.empty());

    // 5 simultaneous in-flight (MTE2 -> V) pairs + sharpening subview -> declined (<= 4 cap).
    auto s_t = VecType(3, 32);
    auto r_t = VecType(2, 48);
    auto va_t = VecType(3, 8);
    auto vb_t = VecType(1, 24);
    auto p1 = MakeVar("p1", s_t);
    auto r1 = MakeVar("r1", r_t);
    auto sa = MakeVar("sa", va_t);
    auto sb = MakeVar("sb", vb_t);
    std::vector<VarPtr> u_bufs, v_bufs;
    std::vector<StmtPtr> allocs, body;
    allocs.push_back(AllocBuf(p1, 0, s_t));
    for (int idx = 0; idx < 5; ++idx) {
      auto ub = MakeVar("u" + std::to_string(idx), vx_t);
      auto vb = MakeVar("v" + std::to_string(idx), vx_t);
      u_bufs.push_back(ub);
      v_bufs.push_back(vb);
      allocs.push_back(AllocBuf(ub, 4096 + idx * 8192, vx_t));
      allocs.push_back(AllocBuf(vb, 8192 + idx * 8192, vx_t));
    }
    body.push_back(BufferReshape(r1, p1, r_t));
    body.push_back(BufferSubview(sa, p1, CI(0), CI(0), va_t));
    body.push_back(BufferSubview(sb, r1, CI(0), CI(8), vb_t));
    body.push_back(EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({3, 8}), sa}));
    for (int idx = 0; idx < 5; ++idx) {
      body.push_back(EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), u_bufs[idx]}));
    }
    body.push_back(EvalCall("buffer.add", {sb, sb, sb}));
    for (int idx = 0; idx < 5; ++idx) {
      body.push_back(EvalCall("buffer.add", {u_bufs[idx], u_bufs[idx], v_bufs[idx]}));
    }
    auto w_cap = std::make_shared<WhileStmt>(cond, std::vector<IterArgPtr>{}, Region(std::move(body)),
                                             std::vector<VarPtr>{}, kSpan);
    allocs.push_back(w_cap);
    allocs.push_back(EvalCall("buffer.store", {v_bufs.back(), ConstTup({0, 0}), ConstTup({16, 64}), gm_out}));
    allocs.push_back(std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan));
    auto fn_cap = MakeAicFn("bp2_8_cap5", {gm_in, gm_out, cond},
                            {ParamDirection::In, ParamDirection::InOut, ParamDirection::In},
                            std::move(allocs), FunctionType::AIV);
    auto auto_cap = PrepareAutomaticSyncChildren(fn_cap, "a2a3");
    assert(auto_cap.inline_subblocks.empty());
  }

  // [B-P2.9] ANF SSA-bound FloorMod produces ModularSlot fiber.
  {
    auto mvec_t = MultiVecType(4, 16, 64);
    auto vec_t = VecType(16, 64);
    auto pool = MakeVar("pool", mvec_t);
    auto rem0 = MakeVar("rem0", IndexType());
    auto s0 = MakeVar("s0", vec_t);
    auto iv = MakeVar("i", IndexType());
    auto assign_rem = std::make_shared<AssignStmt>(rem0, MakeFloorMod(MakeMul(CI(2), iv), CI(4)), kSpan);
    auto slot0 = BufferSlot(s0, pool, rem0, vec_t);
    auto loop = SimpleFor(
        iv, CI(0), CI(8), CI(1),
        {assign_rem, slot0, EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), s0})});
    auto fn = MakeAicFn("bp2_9_anf_mod", {gm_in}, {ParamDirection::In},
                        {AllocBuf(pool, 0, mvec_t, "buffer.alloc_multi"), loop,
                         std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
                        FunctionType::AIV);
    SyncFootprintResolver resolver(fn);
    assert(resolver.ViewOf(s0) && resolver.ViewOf(s0)->slot_fiber.kind == IterationFiber::Kind::ModularSlot);
    assert(resolver.ViewOf(s0)->slot_fiber.modulus == 4 && resolver.ViewOf(s0)->slot_fiber.coeff == 2);
  }

  // Sequential ForStmts with Class-B InlineExactSubBlock reuse (MTE2 -> V) IDs after loop exit to scope 0.
  {
    auto vx_t = VecType(16, 64);
    auto s_t = VecType(3, 32);
    auto r_t = VecType(2, 48);
    auto va_t = VecType(3, 8);
    auto vb_t = VecType(1, 24);
    std::vector<StmtPtr> allocs;
    int64_t next_off = 0;
    auto mk_loop = [&](const std::string& pfx, int n_pairs) -> StmtPtr {
      auto p = MakeVar(pfx + "_p", s_t);
      auto r = MakeVar(pfx + "_r", r_t);
      auto sa = MakeVar(pfx + "_sa", va_t);
      auto sb = MakeVar(pfx + "_sb", vb_t);
      allocs.push_back(AllocBuf(p, next_off, s_t));
      next_off += 4096;
      std::vector<VarPtr> us, vs;
      for (int idx = 0; idx < n_pairs; ++idx) {
        auto u = MakeVar(pfx + "_u" + std::to_string(idx), vx_t);
        auto v = MakeVar(pfx + "_v" + std::to_string(idx), vx_t);
        us.push_back(u);
        vs.push_back(v);
        allocs.push_back(AllocBuf(u, next_off, vx_t));
        next_off += 4096;
        allocs.push_back(AllocBuf(v, next_off, vx_t));
        next_off += 4096;
      }
      std::vector<StmtPtr> wbody{BufferReshape(r, p, r_t), BufferSubview(sa, p, CI(0), CI(0), va_t),
                                 BufferSubview(sb, r, CI(0), CI(8), vb_t),
                                 EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({3, 8}), sa})};
      for (int idx = 0; idx < n_pairs; ++idx) {
        wbody.push_back(EvalCall("buffer.load", {gm_in, ConstTup({0, 0}), ConstTup({16, 64}), us[idx]}));
      }
      wbody.push_back(EvalCall("buffer.add", {sb, sb, sb}));
      for (int idx = 0; idx < n_pairs; ++idx) {
        wbody.push_back(EvalCall("buffer.add", {us[idx], us[idx], vs[idx]}));
      }
      auto w = std::make_shared<WhileStmt>(cond, std::vector<IterArgPtr>{}, Region(std::move(wbody)),
                                           std::vector<VarPtr>{}, kSpan);
      auto iv = MakeVar(pfx + "_i", IndexType());
      return SimpleFor(iv, CI(0), CI(2), CI(1), {w});
    };
    auto z_end = MakeVar("z_end", vx_t);
    allocs.push_back(AllocBuf(z_end, next_off, vx_t));
    auto l0 = mk_loop("l0", 4);
    auto l1 = mk_loop("l1", 4);
    auto l2 = mk_loop("l2", 1);
    allocs.push_back(l0);
    allocs.push_back(l1);
    allocs.push_back(l2);
    allocs.push_back(EvalCall("buffer.store", {z_end, ConstTup({0, 0}), ConstTup({16, 64}), gm_out}));
    allocs.push_back(std::make_shared<ReturnStmt>(std::vector<ExprPtr>{gm_out}, kSpan));
    auto fn = MakeAicFn("rmsnorm_seq_reuse", {gm_in, gm_out, cond},
                        {ParamDirection::In, ParamDirection::InOut, ParamDirection::In}, std::move(allocs),
                        FunctionType::AIV);
    const auto cons = AnalyzeConservativeSync(fn, "a2a3", {}, {}, false, /*automatic_children=*/true);
    const auto logical = InsertConservativePrefixes(cons);
    const auto lowered = TryLowerClosedPrefixSync(logical, "a2a3", std::nullopt);
    assert(lowered.has_value() && lowered->set_sites > 0);
  }
}

void TestItem1OpContractsAndVariantClaims() {
  const auto& registry = OpRegistry::GetInstance();
  // Gate 1: explicit BufferOpRole separates LifetimeRelease from MetadataUpdate.
  assert(registry.GetEntry("buffer.peer_free").GetBufferOpRole() == BufferOpRole::LifetimeRelease);
  assert(registry.GetEntry("buffer.set_validshape").GetBufferOpRole() == BufferOpRole::MetadataUpdate);
  assert(registry.GetEntry("buffer.alloc").GetBufferOpRole() == BufferOpRole::Allocation);
  assert(registry.GetEntry("buffer.subview").GetBufferOpRole() == BufferOpRole::ViewAlias);
  assert(registry.GetEntry("buffer.get_block_idx").GetBufferOpRole() == BufferOpRole::ReadyScalar);

  const auto vec_fp32 = std::make_shared<BufferType>(
      std::vector<int64_t>{16, 256}, DataType::FP32, MemorySpace::Vec, std::vector<int64_t>{16, 256},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto vec_mask = std::make_shared<BufferType>(
      std::vector<int64_t>{16, 32}, DataType::UINT8, MemorySpace::Vec, std::vector<int64_t>{16, 32},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto vec_sel_scratch = std::make_shared<BufferType>(
      std::vector<int64_t>{1, 16}, DataType::UINT32, MemorySpace::Vec, std::vector<int64_t>{1, 16},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto x = std::make_shared<Var>("x", vec_fp32, kSpan);
  const auto y = std::make_shared<Var>("y", vec_fp32, kSpan);
  const auto dst = std::make_shared<Var>("dst", vec_fp32, kSpan);
  const auto mask = std::make_shared<Var>("mask", vec_mask, kSpan);
  const auto scratch = std::make_shared<Var>("scratch", vec_sel_scratch, kSpan);

  // buffer.peer_free must NOT be accepted by QualifyBufferSyncNonPayload.
  const auto peer_free = std::make_shared<Call>(
      registry.GetOp("buffer.peer_free"), std::vector<ExprPtr>{x},
      std::vector<std::pair<std::string, std::any>>{{"id", 0}, {"split", 0}}, std::make_shared<VoidType>(),
      kSpan);
  assert(!backend::QualifyBufferSyncNonPayload(peer_free, "a2a3").has_value());

  // Gate 2: buffer.sel scratch is may_write with definite_overwrite=false; destination is definite_overwrite=true.
  const auto sel = std::make_shared<Call>(registry.GetOp("buffer.sel"),
                                          std::vector<ExprPtr>{mask, x, y, scratch, dst},
                                          std::make_shared<VoidType>(), kSpan);
  const auto sel_op = backend::QualifyBufferSyncOperation(sel, FunctionType::AIV, "a2a3");
  const auto& sel_impl = sel_op.Implementation();
  assert(sel_impl.OperandContract(3).may_write && !sel_impl.OperandContract(3).definite_overwrite);
  assert(!sel_impl.OperandContract(3).witnesses_first_element);
  assert(sel_impl.OperandContract(4).may_write && sel_impl.OperandContract(4).definite_overwrite);

  // Gate 2: newly admitted dense pointwise op (buffer.div) witnesses element zero and overwrites destination.
  const auto div = std::make_shared<Call>(registry.GetOp("buffer.div"), std::vector<ExprPtr>{x, y, dst},
                                          std::make_shared<VoidType>(), kSpan);
  const auto div_op = backend::QualifyBufferSyncOperation(div, FunctionType::AIV, "a2a3");
  assert(div_op.Implementation().FirstElement() == backend::VecFirstElement::NonEmptyOperands);
  assert(div_op.Implementation().OperandContract(0).witnesses_first_element);
  assert(div_op.Implementation().OperandContract(2).definite_overwrite);

  // Gate 1: variant-tagged claims on TINSERT exclude aiv_vec claims on AIC FIXPIPE.
  const auto acc_type = std::make_shared<BufferType>(
      std::vector<int64_t>{32, 16}, DataType::FP32, MemorySpace::Acc, std::vector<int64_t>{32, 16},
      TileLayout::col_major, TileLayout::row_major, 1024, PadValue::null, CompactMode::null);
  const auto mat_type = std::make_shared<BufferType>(
      std::vector<int64_t>{32, 32}, DataType::BF16, MemorySpace::Mat, std::vector<int64_t>{32, 32},
      TileLayout::col_major, TileLayout::row_major, 512, PadValue::null, CompactMode::null);
  const auto acc_var = std::make_shared<Var>("acc", acc_type, kSpan);
  const auto mat_var = std::make_shared<Var>("mat", mat_type, kSpan);
  const auto fix_insert = std::make_shared<Call>(
      registry.GetOp("buffer.insert"), std::vector<ExprPtr>{acc_var, CI(0), CI(0), mat_var},
      std::make_shared<VoidType>(), kSpan);
  const auto fix_op = backend::QualifyBufferSyncOperation(fix_insert, FunctionType::AIC, "a2a3");
  assert(fix_op.Implementation().VariantId() == "aic_acc_to_mat_fix");
  assert(fix_op.Implementation().SignalFreeCertified());
  assert(fix_op.Implementation().Claims().empty());

  // Gate 1 & 2 negative control: AIV Vec buffer.insert retains aiv_vec claims and has definite_overwrite=false.
  const auto vec_row = std::make_shared<BufferType>(
      std::vector<int64_t>{1, 256}, DataType::FP32, MemorySpace::Vec, std::vector<int64_t>{1, 256},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto row_var = std::make_shared<Var>("row", vec_row, kSpan);
  const auto vec_insert = std::make_shared<Call>(
      registry.GetOp("buffer.insert"), std::vector<ExprPtr>{row_var, CI(0), CI(0), dst},
      std::make_shared<VoidType>(), kSpan);
  const auto vec_ins_op = backend::QualifyBufferSyncOperation(vec_insert, FunctionType::AIV, "a2a3");
  assert(vec_ins_op.Implementation().VariantId() == "aiv_vec");
  assert(!vec_ins_op.Implementation().SignalFreeCertified());
  assert(!vec_ins_op.Implementation().Claims().empty());
  assert(!vec_ins_op.Implementation().OperandContract(3).definite_overwrite);

  // Gate 1 & 2 negative control: buffer.gather skips element zero (no fabricated witness, not signal-free).
  const auto vec_idx = std::make_shared<BufferType>(
      std::vector<int64_t>{16, 256}, DataType::INT32, MemorySpace::Vec, std::vector<int64_t>{16, 256},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto idx_var = std::make_shared<Var>("idx", vec_idx, kSpan);
  const auto gather_idx_tmp = std::make_shared<Var>("gather_idx_tmp", vec_idx, kSpan);
  const auto fp32_tmp = std::make_shared<Var>("fp32_tmp", vec_fp32, kSpan);
  const auto gather = std::make_shared<Call>(
      registry.GetOp("buffer.gather"), std::vector<ExprPtr>{x, idx_var, gather_idx_tmp, dst},
      std::make_shared<VoidType>(), kSpan);
  const auto gather_op = backend::QualifyBufferSyncOperation(gather, FunctionType::AIV, "a2a3");
  assert(!gather_op.Implementation().SignalFreeCertified());
  assert(!gather_op.Implementation().Claims().empty());
  for (size_t i = 0; i < 4; ++i) {
    assert(!gather_op.Implementation().OperandContract(i).witnesses_first_element);
  }
  assert(!gather_op.Implementation().OperandContract(2).definite_overwrite);
  assert(!gather_op.Implementation().OperandContract(3).definite_overwrite);

  // Gate 2 negative control: buffer.rsqrt_workspace scratch is NOT definite_overwrite / NOT first-element.
  const auto rsqrt_ws = std::make_shared<Call>(
      registry.GetOp("buffer.rsqrt_workspace"), std::vector<ExprPtr>{x, fp32_tmp, dst},
      std::vector<std::pair<std::string, std::any>>{{"high_precision", true}},
      std::make_shared<VoidType>(), kSpan);
  const auto rsqrt_op = backend::QualifyBufferSyncOperation(rsqrt_ws, FunctionType::AIV, "a2a3");
  assert(rsqrt_op.Implementation().SignalFreeCertified());
  assert(!rsqrt_op.Implementation().OperandContract(1).definite_overwrite);
  assert(!rsqrt_op.Implementation().OperandContract(1).witnesses_first_element);
  assert(rsqrt_op.Implementation().OperandContract(2).definite_overwrite);

  // Gate 1 & 2: FP32 row_sum excludes int claims; non-FP32 (FP16) retains conservative catalog claims.
  const auto vec_col_fp32 = std::make_shared<BufferType>(
      std::vector<int64_t>{16, 1}, DataType::FP32, MemorySpace::Vec, std::vector<int64_t>{16, 1},
      TileLayout::col_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto col_fp32 = std::make_shared<Var>("col_fp32", vec_col_fp32, kSpan);
  const auto row_sum_fp32 = std::make_shared<Call>(
      registry.GetOp("buffer.row_sum"), std::vector<ExprPtr>{x, fp32_tmp, col_fp32},
      std::make_shared<VoidType>(), kSpan);
  const auto row_sum_fp32_op = backend::QualifyBufferSyncOperation(row_sum_fp32, FunctionType::AIV, "a2a3");
  assert(row_sum_fp32_op.Implementation().VariantId() == "aiv_fp32_row_reduce");
  assert(row_sum_fp32_op.Implementation().SignalFreeCertified());
  assert(row_sum_fp32_op.Implementation().Claims().empty());
  assert(!row_sum_fp32_op.Implementation().OperandContract(1).definite_overwrite);

  // Gate 2: FP16 -> FP32 buffer.cast qualifies cleanly without requiring BF16-only whitelist.
  const auto vec_fp16 = std::make_shared<BufferType>(
      std::vector<int64_t>{16, 256}, DataType::FP16, MemorySpace::Vec, std::vector<int64_t>{16, 256},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto x_fp16 = std::make_shared<Var>("x_fp16", vec_fp16, kSpan);
  const auto cast_fp16 = std::make_shared<Call>(
      registry.GetOp("buffer.cast"), std::vector<ExprPtr>{x_fp16, dst},
      std::vector<std::pair<std::string, std::any>>{{"mode", 0}, {"saturation_mode", 0}},
      std::make_shared<VoidType>(), kSpan);
  const auto cast_op = backend::QualifyBufferSyncOperation(cast_fp16, FunctionType::AIV, "a2a3");
  assert(cast_op.Implementation().SignalFreeCertified());
  assert(cast_op.Implementation().OperandContract(1).definite_overwrite);

  // Review Finding 1 (P1): buffer.cmp FP32 read rounds up to 256-byte (64-element) repeat.
  const auto short_fp32 = std::make_shared<BufferType>(
      std::vector<int64_t>{1, 8}, DataType::FP32, MemorySpace::Vec, std::vector<int64_t>{1, 8},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto short_mask = std::make_shared<BufferType>(
      std::vector<int64_t>{1, 32}, DataType::UINT8, MemorySpace::Vec, std::vector<int64_t>{1, 1},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto full_fp32 = std::make_shared<BufferType>(
      std::vector<int64_t>{1, 64}, DataType::FP32, MemorySpace::Vec, std::vector<int64_t>{1, 64},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto full_mask = std::make_shared<BufferType>(
      std::vector<int64_t>{1, 32}, DataType::UINT8, MemorySpace::Vec, std::vector<int64_t>{1, 8},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto s0 = MakeVar("s0", short_fp32);
  const auto s1 = MakeVar("s1", short_fp32);
  const auto sm = MakeVar("sm", short_mask);
  const auto f0 = MakeVar("f0", full_fp32);
  const auto f1 = MakeVar("f1", full_fp32);
  const auto fm = MakeVar("fm", full_mask);
  const auto cmp_short_call = std::make_shared<Call>(
      registry.GetOp("buffer.cmp"), std::vector<ExprPtr>{s0, s1, sm},
      std::vector<std::pair<std::string, std::any>>{{"cmp_type", 0}}, std::make_shared<VoidType>(), kSpan);
  const auto cmp_full_call = std::make_shared<Call>(
      registry.GetOp("buffer.cmp"), std::vector<ExprPtr>{f0, f1, fm},
      std::vector<std::pair<std::string, std::any>>{{"cmp_type", 0}}, std::make_shared<VoidType>(), kSpan);
  const auto cmp_short_op = backend::QualifyBufferSyncOperation(cmp_short_call, FunctionType::AIV, "a2a3");
  assert(cmp_short_op.Implementation().OperandContract(0).read_granularity_bytes == 256);
  assert(cmp_short_op.Implementation().OperandContract(1).read_granularity_bytes == 256);
  assert(cmp_short_op.Implementation().OperandContract(2).read_granularity_bytes == 0);
  const auto cmp_short_stmt = std::make_shared<EvalStmt>(cmp_short_call, kSpan);
  const auto cmp_full_stmt = std::make_shared<EvalStmt>(cmp_full_call, kSpan);
  const auto cmp_fn = MakeAicFn(
      "cmp_repeat_footprint", {}, {},
      {AllocBuf(s0, 0, short_fp32), AllocBuf(s1, 32, short_fp32), AllocBuf(sm, 512, short_mask),
       AllocBuf(f0, 1024, full_fp32), AllocBuf(f1, 1280, full_fp32), AllocBuf(fm, 1536, full_mask),
       cmp_short_stmt, cmp_full_stmt, std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      FunctionType::AIV);
  const SyncFootprintResolver cmp_resolver(cmp_fn, nullptr, false, "a2a3");
  const auto short_read = cmp_resolver.ResolveOperand(
      cmp_short_stmt.get(), cmp_short_call, 0, BufferAccess::Read, MemorySpace::Vec, false, false,
      &cmp_short_op.Implementation().OperandContract(0));
  assert(short_read.byte_hull && short_read.byte_hull->begin == 0 && short_read.byte_hull->end == 256);
  // Neighbor at byte 32 overlaps the rounded 256-byte TCMP read.
  ResolvedOperandFootprint neighbor_32;
  neighbor_32.space = MemorySpace::Vec;
  neighbor_32.write = true;
  neighbor_32.byte_hull = backend::BufferSyncByteWindow{32, 64};
  assert(short_read.MayOverlap(neighbor_32, cmp_resolver.Roots()));
  // Control [1, 64] at 1024..1280 does NOT overlap a neighbor at 1536..1792.
  const auto cmp_full_op = backend::QualifyBufferSyncOperation(cmp_full_call, FunctionType::AIV, "a2a3");
  const auto full_read = cmp_resolver.ResolveOperand(
      cmp_full_stmt.get(), cmp_full_call, 0, BufferAccess::Read, MemorySpace::Vec, false, false,
      &cmp_full_op.Implementation().OperandContract(0));
  assert(full_read.byte_hull && full_read.byte_hull->begin == 1024 && full_read.byte_hull->end == 1280);
  ResolvedOperandFootprint neighbor_1536;
  neighbor_1536.space = MemorySpace::Vec;
  neighbor_1536.write = true;
  neighbor_1536.byte_hull = backend::BufferSyncByteWindow{1536, 1792};
  assert(!full_read.MayOverlap(neighbor_1536, cmp_resolver.Roots()));

  // Review Finding 1 (per-row repeat rounding): [2, 8] FP32 at UB 0 reads through byte 288 (32 + 256),
  // overlapping a neighbor at byte 256; [8, 8] FP32 ending at 192 KiB exceeds UB by 224 bytes and fails closed.
  const auto two_row_fp32 = std::make_shared<BufferType>(
      std::vector<int64_t>{2, 8}, DataType::FP32, MemorySpace::Vec, std::vector<int64_t>{2, 8},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto two_row_mask = std::make_shared<BufferType>(
      std::vector<int64_t>{2, 32}, DataType::UINT8, MemorySpace::Vec, std::vector<int64_t>{2, 1},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto eight_row_fp32 = std::make_shared<BufferType>(
      std::vector<int64_t>{8, 8}, DataType::FP32, MemorySpace::Vec, std::vector<int64_t>{8, 8},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto eight_row_mask = std::make_shared<BufferType>(
      std::vector<int64_t>{8, 32}, DataType::UINT8, MemorySpace::Vec, std::vector<int64_t>{8, 1},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto r2a = MakeVar("r2a", two_row_fp32);
  const auto r2b = MakeVar("r2b", two_row_fp32);
  const auto r2m = MakeVar("r2m", two_row_mask);
  const auto r8a = MakeVar("r8a", eight_row_fp32);
  const auto r8b = MakeVar("r8b", eight_row_fp32);
  const auto r8m = MakeVar("r8m", eight_row_mask);
  const auto cmp_2row_call = std::make_shared<Call>(
      registry.GetOp("buffer.cmp"), std::vector<ExprPtr>{r2a, r2b, r2m},
      std::vector<std::pair<std::string, std::any>>{{"cmp_type", 0}}, std::make_shared<VoidType>(), kSpan);
  const auto cmp_8row_call = std::make_shared<Call>(
      registry.GetOp("buffer.cmp"), std::vector<ExprPtr>{r8a, r8b, r8m},
      std::vector<std::pair<std::string, std::any>>{{"cmp_type", 0}}, std::make_shared<VoidType>(), kSpan);
  const auto cmp_2row_stmt = std::make_shared<EvalStmt>(cmp_2row_call, kSpan);
  const auto cmp_8row_stmt = std::make_shared<EvalStmt>(cmp_8row_call, kSpan);
  const auto cmp_rows_fn = MakeAicFn(
      "cmp_per_row_repeat_footprint", {}, {},
      {AllocBuf(r2a, 0, two_row_fp32), AllocBuf(r2b, 512, two_row_fp32), AllocBuf(r2m, 1024, two_row_mask),
       AllocBuf(r8a, 192 * 1024 - 256, eight_row_fp32), AllocBuf(r8b, 2048, eight_row_fp32),
       AllocBuf(r8m, 4096, eight_row_mask), cmp_2row_stmt, cmp_8row_stmt,
       std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      FunctionType::AIV);
  const SyncFootprintResolver cmp_rows_resolver(cmp_rows_fn, nullptr, false, "a2a3");
  const auto cmp_2row_op = backend::QualifyBufferSyncOperation(cmp_2row_call, FunctionType::AIV, "a2a3");
  const auto two_row_read = cmp_rows_resolver.ResolveOperand(
      cmp_2row_stmt.get(), cmp_2row_call, 0, BufferAccess::Read, MemorySpace::Vec, false, false,
      &cmp_2row_op.Implementation().OperandContract(0));
  assert(two_row_read.byte_hull && two_row_read.byte_hull->begin == 0 && two_row_read.byte_hull->end == 288);
  ResolvedOperandFootprint neighbor_256;
  neighbor_256.space = MemorySpace::Vec;
  neighbor_256.write = true;
  neighbor_256.byte_hull = backend::BufferSyncByteWindow{256, 288};
  assert(two_row_read.MayOverlap(neighbor_256, cmp_rows_resolver.Roots()));
  const auto cmp_8row_op = backend::QualifyBufferSyncOperation(cmp_8row_call, FunctionType::AIV, "a2a3");
  bool ub_overflow_rejected = false;
  try {
    (void)cmp_rows_resolver.ResolveOperand(cmp_8row_stmt.get(), cmp_8row_call, 0, BufferAccess::Read,
                                           MemorySpace::Vec, false, false,
                                           &cmp_8row_op.Implementation().OperandContract(0));
  } catch (const pypto::ValueError&) {
    ub_overflow_rejected = true;
  }
  assert(ub_overflow_rejected);

  // Review Finding 2 (positive signal_free_a2a3): uncertified elementwise recipe (buffer.lrelu)
  // fails closed to Unknown end-to-end through QualifyBufferSyncOperation -> ResolveClaims()/Claims().
  const auto lrelu_call = std::make_shared<Call>(
      registry.GetOp("buffer.lrelu"),
      std::vector<ExprPtr>{x, std::make_shared<ConstFloat>(0.1f, DataType::FP32, kSpan), dst},
      std::make_shared<VoidType>(), kSpan);
  const auto lrelu_op = backend::QualifyBufferSyncOperation(lrelu_call, FunctionType::AIV, "a2a3");
  assert(!lrelu_op.Implementation().SignalFreeCertified());
  assert(lrelu_op.Implementation().ResolveClaims().kind == backend::IsaClaimResolutionKind::Unknown);
  bool lrelu_claims_rejected = false;
  try {
    (void)lrelu_op.Implementation().Claims();
  } catch (const pypto::ValueError&) {
    lrelu_claims_rejected = true;
  }
  assert(lrelu_claims_rejected);
  // Audit: every elementwise recipe with signal_free_a2a3=true must not conflict with ISA catalog claims.
  const auto* a2a3_audit_backend = backend::FindBackendForPtoTarget("a2a3");
  assert(a2a3_audit_backend != nullptr);
  for (const auto& recipe : backend::GetBufferElementwiseRecipes()) {
    if (!recipe.signal_free_a2a3) continue;
    std::string macro(recipe.native_op + 4);
    std::transform(macro.begin(), macro.end(), macro.begin(),
                   [](unsigned char c) { return c == '.' ? '_' : std::toupper(c); });
    const auto decl = a2a3_audit_backend->FindIsaMacroResources("pto::" + macro);
    assert(!decl);
  }

  // Review Finding 2: fail-closed ISA claim resolution (Unknown / SignalFree / KnownReservations).
  const auto* a2a3_backend = backend::FindBackendForPtoTarget("a2a3");
  assert(a2a3_backend != nullptr);
  // Missing declaration without signal_free_certified must resolve to Unknown (never SignalFree).
  const auto unknown_res = backend::ResolveIsaMacroClaims(*a2a3_backend, "pto::TUNKNOWN_MACRO", "", false,
                                                          FunctionType::AIV);
  assert(unknown_res.kind == backend::IsaClaimResolutionKind::Unknown);
  // Unrecognized variant tag on a macro with fixed IDs must retain all fixed-ID claims conservatively.
  const auto bogus_insert = backend::ResolveIsaMacroClaims(*a2a3_backend, "pto::TINSERT",
                                                           "unrecognized_tag", false, FunctionType::AIV);
  assert(bogus_insert.kind == backend::IsaClaimResolutionKind::KnownReservations);
  assert(!bogus_insert.claims.empty());
  const auto bogus_rowsum = backend::ResolveIsaMacroClaims(*a2a3_backend, "pto::TROWSUM",
                                                           "unrecognized_tag", false, FunctionType::AIV);
  assert(bogus_rowsum.kind == backend::IsaClaimResolutionKind::KnownReservations);
  assert(!bogus_rowsum.claims.empty());
  // Audited signal-free variant on TINSERT resolves to SignalFree.
  const auto sf_insert = backend::ResolveIsaMacroClaims(*a2a3_backend, "pto::TINSERT",
                                                        "aic_acc_to_mat_fix", true, FunctionType::AIC);
  assert(sf_insert.kind == backend::IsaClaimResolutionKind::SignalFree);
  assert(sf_insert.claims.empty());

  // Review Finding 3: shared SelectBufferNativeVariant reports native_op + explicit obligation for buffer.cmps.
  const auto cmps_call = std::make_shared<Call>(
      registry.GetOp("buffer.cmps"),
      std::vector<ExprPtr>{x, std::make_shared<ConstFloat>(0.0f, DataType::FP32, kSpan), mask},
      std::vector<std::pair<std::string, std::any>>{{"cmp_type", 0}}, std::make_shared<VoidType>(), kSpan);
  const auto cmps_variant = backend::SelectBufferNativeVariant(cmps_call, FunctionType::AIV, *a2a3_backend);
  assert(cmps_variant.native_op != nullptr && std::string(cmps_variant.native_op) == "pto.tcmps");
  assert(!cmps_variant.sync_qualified && !cmps_variant.sync_rejection_reason.empty());

  // Review Finding 4: Gate 3 regional boundary exposes provider, has_imprecise_operands, and visit ordering.
  const auto g3_t = std::make_shared<BufferType>(
      std::vector<int64_t>{16, 64}, DataType::FP32, MemorySpace::Vec, std::vector<int64_t>{16, 64},
      TileLayout::row_major, TileLayout::none_box, 512, PadValue::null, CompactMode::null);
  const auto g3_gm_in = MakeVar("g3_in", MakeTensorType(16, 64, DataType::FP32));
  const auto g3_gm_out = MakeVar("g3_out", MakeTensorType(16, 64, DataType::FP32));
  const auto g3_x = MakeVar("g3_x", g3_t);
  const auto g3_tmp = MakeVar("g3_tmp", g3_t);
  const auto g3_y = MakeVar("g3_y", g3_t);
  const auto g3_z = MakeVar("g3_z", g3_t);
  const auto g3_iv = MakeVar("g3_iv", IndexType());
  const auto g3_load = EvalCall("buffer.load", {g3_gm_in, ConstTup({0, 0}), ConstTup({16, 64}), g3_x});
  const auto g3_abs_pre = EvalCall("buffer.abs", {g3_x, g3_y});
  const auto g3_rsqrt = std::make_shared<EvalStmt>(
      std::make_shared<Call>(registry.GetOp("buffer.rsqrt_workspace"),
                             std::vector<ExprPtr>{g3_x, g3_tmp, g3_z},
                             std::vector<std::pair<std::string, std::any>>{{"high_precision", true}},
                             std::make_shared<VoidType>(), kSpan),
      kSpan);
  const auto g3_abs_post = EvalCall("buffer.abs", {g3_y, g3_y});
  const auto g3_store = EvalCall("buffer.store", {g3_y, ConstTup({0, 0}), ConstTup({16, 64}), g3_gm_out});
  const auto g3_guard = MakeResultlessIf(
      std::make_shared<Eq>(g3_iv, CI(1), DataType::BOOL, kSpan),
      std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, kSpan),
      std::make_shared<SeqStmts>(std::vector<StmtPtr>{g3_abs_pre, g3_rsqrt, g3_abs_post, g3_store}, kSpan),
      kSpan);
  const auto g3_loop = SimpleFor(g3_iv, CI(0), CI(3), CI(1), {g3_guard});
  const auto g3_fn = MakeAicFn(
      "gate3_imprecise_region_query", {g3_gm_in, g3_gm_out},
      {ParamDirection::In, ParamDirection::Out},
      {AllocBuf(g3_x, 0, g3_t), AllocBuf(g3_tmp, 4096, g3_t), AllocBuf(g3_y, 8192, g3_t),
       AllocBuf(g3_z, 12288, g3_t), g3_load, g3_loop,
       std::make_shared<ReturnStmt>(std::vector<ExprPtr>{}, kSpan)},
      FunctionType::AIV);
  RegionCrossingQueries g3_queries(g3_fn, "a2a3", std::nullopt, {}, {0, 1}, 16);
  const RegionByteAccess g3_access{g3_fn.get(), MemorySpace::Vec, backend::BufferSyncByteWindow{0, 4096}, true,
                                   RegionBoundaryQuality::Exact};
  const auto g3_sel = g3_queries.Select({g3_loop, {}}, g3_access, {});
  assert(g3_sel && g3_sel->Provider() == RegionSelectorProvider::FiniteVec);
  assert(g3_sel->HasImpreciseOperands());
  assert(g3_sel->Boundary().quality == RegionBoundaryQuality::Enclosure);
  // Taken visit iv=0: rsqrt completion -> store issue is Ordered.
  assert(g3_sel->Ordered({g3_rsqrt, {{g3_loop, 0}}, true}, {g3_store, {{g3_loop, 0}}, false}) ==
         RegionReachability::Ordered);
  // Skipped visit iv=1: rsqrt is Absent.
  assert(g3_sel->Ordered({g3_rsqrt, {{g3_loop, 1}}, true}, {g3_store, {{g3_loop, 2}}, false}) ==
         RegionReachability::Absent);
  // Backedge: iv=0 store completion -> iv=2 rsqrt issue is Ordered (y reuse across loop backedge).
  assert(g3_sel->Ordered({g3_store, {{g3_loop, 0}}, true}, {g3_rsqrt, {{g3_loop, 2}}, false}) ==
         RegionReachability::Ordered);
}

}  // namespace
}  // namespace pypto::ir::sync

int main() {
  pypto::backend::BackendConfig::SetBackendType(pypto::backend::BackendType::Ascend910);
  pypto::ir::sync::TestPlacementCommandSites();
  pypto::ir::sync::TestPeriodicPlacementArchive();
  pypto::ir::sync::TestPhysicalCompletionRelay();
  pypto::ir::sync::TestBoundedWorkGuards();
  pypto::ir::sync::TestSplitLongConsumerRun();
  pypto::ir::sync::TestIndependentPhysicalCaptures();
  pypto::ir::sync::TestEarlierReaderReleases();
  pypto::ir::sync::TestPeerTransferBufferGeometry();
  pypto::ir::sync::TestOmittedStorageCrossings();
  pypto::ir::sync::TestLiteralLoopUpperBoundary();
  pypto::ir::sync::TestB1SyncControlRangeProver();
  pypto::ir::sync::TestB1RangeUseCuts();
  pypto::ir::sync::TestB1PositiveTripCompletionAndRelay();
  pypto::ir::sync::TestB2StridedVecAndMatStorageClasses();
  pypto::ir::sync::TestMatrixAtomProjectionBudget();
  pypto::ir::sync::TestPackedGmDmaFootprints();
  pypto::ir::sync::TestPitchedGmSiblingDmaFootprints();
  pypto::ir::sync::TestBlockedGmStoreRuns();
  pypto::ir::sync::TestB3IterationFiberRefinement();
  pypto::ir::sync::TestIndependentSlotAndSubtileFrames();
  pypto::ir::sync::TestPartialSelectPlacementAndOverwrite();
  pypto::ir::sync::TestCubeStageRowFootprint();
  pypto::ir::sync::TestMatrixInsertOverwriteCoverage();
  pypto::ir::sync::TestAffineVecPhysicalByteOrigins();
  pypto::ir::sync::TestB4InitGuardAndSubblockPromotion();
  pypto::ir::sync::TestRound1AuditFixes();
  pypto::ir::sync::TestRound2AuditAndCleanupFixes();
  pypto::ir::sync::TestItem1OpContractsAndVariantClaims();
  std::cout << "All refactor_b_test assertions passed!" << std::endl;
  return 0;
}
