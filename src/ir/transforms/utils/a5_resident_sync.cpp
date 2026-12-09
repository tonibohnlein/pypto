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

#include "src/ir/transforms/utils/a5_resident_sync.h"

#include <algorithm>
#include <map>
#include <set>
#include <vector>

#include "pypto/backend/common/buffer_sync_contract.h"
#include "pypto/backend/common/buffer_view_semantics.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/finite_sync_analysis.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/sync/resource_catalog.h"
#include "src/backend/ascend/a5_nz_insert.h"
#include "src/ir/transforms/utils/physical_sync_plan.h"
#include "src/ir/transforms/utils/sync_control_flow.h"
#include "src/ir/transforms/utils/sync_loop_trip_proof.h"

namespace pypto::ir::sync {

std::optional<int64_t> ResidentCoordinates::Value(const ExprPtr& expr, int lane) const {
  if (!expr) return std::nullopt;
  const auto type = As<ScalarType>(expr->GetType());
  if (!type || type->dtype_ != DataType::INDEX) return std::nullopt;
  if (const auto literal = As<ConstInt>(expr)) return literal->value_;
  if (const auto var = AsVarLike(expr)) {
    const auto value = values_.find(var.get());
    if (value != values_.end()) return value->second[lane];
    return std::nullopt;
  }
  if (IsOp(As<Call>(expr), "buffer.get_subblock_idx")) return lane;
  if (!As<Add>(expr) && !As<Mul>(expr)) return std::nullopt;
  const auto binary = As<BinaryExpr>(expr);
  const auto a = Value(binary->left_, lane), b = Value(binary->right_, lane);
  if (!a || !b) return std::nullopt;
  const __int128 v = As<Add>(expr) ? __int128(*a) + *b : __int128(*a) * *b;
  if (v < INT64_MIN || v > INT64_MAX) return std::nullopt;
  return static_cast<int64_t>(v);
}

std::vector<int64_t> ResidentCoordinates::LoopVisits(const ForStmtPtr& loop) {
  if (!loop->iter_args_.empty()) return {};
  const auto domain = LiteralIndexLoop::From(loop.get(), 4);
  std::vector<int64_t> visits;
  if (domain) {
    for (int64_t i = 0; i < domain->count; ++i)
      visits.push_back(As<ConstInt>(domain->At(i, loop->span_))->value_);
  }
  return visits;
}

bool ResidentCoordinates::Define(const AssignStmtPtr& assign) {
  const auto a = Value(assign->value_, 0), b = Value(assign->value_, 1);
  if (!a || !b) return false;
  values_[assign->var_.get()] = {*a, *b};
  return true;
}

CallPtr ResidentCoordinates::AtLane(const CallPtr& call, int lane) const {
  if (!IsOp(call, "buffer.insert") && !IsOp(call, "buffer.load") && !IsOp(call, "buffer.store")) return call;
  if (call->args_.size() != 4) return nullptr;
  auto concrete = MutableCopy(call);
  auto index = [&](const ExprPtr& expr) -> ExprPtr {
    if (As<ConstInt>(expr)) return expr;
    const auto v = Value(expr, lane);
    return v ? std::make_shared<ConstInt>(*v, DataType::INDEX, expr->span_) : nullptr;
  };
  if (IsOp(call, "buffer.insert")) {
    for (size_t i : {1u, 2u}) {
      concrete->args_[i] = index(call->args_[i]);
      if (!concrete->args_[i]) return nullptr;
    }
  } else {
    auto offsets = As<MakeTuple>(call->args_[1]);
    if (!offsets) return nullptr;
    auto resolved = MutableCopy(offsets);
    for (auto& e : resolved->elements_) {
      e = index(e);
      if (!e) return nullptr;
    }
    concrete->args_[1] = resolved;
  }
  return concrete;
}

namespace {
struct Reservation {
  std::string owner, name;
  int base = -1, size = 0;
  BufferTypePtr mat;
  std::vector<std::pair<int, int>> grants;
};

class LocalPlan {
 public:
  LocalPlan(FunctionPtr fn, const backend::Backend& backend, Reservation& reservation)
      : fn_(std::move(fn)),
        backend_(backend),
        reservation_(reservation),
        cube_(fn_->func_type_ == FunctionType::AIC),
        resources_{
            backend.RequireExtension<pypto::sync::ResourceCatalog>().GetTarget(), fn_->func_type_, {}} {}

  FunctionPtr Run() {
    CHECK(fn_->ir_stage_ == FunctionIRStage::Buffer &&
          GetFunctionMemoryPlanner(fn_) != MemoryPlanner::PtoAS && fn_->GetAttr<bool>(kAttrSplitAiv, false) &&
          !fn_->requires_runtime_binding_ && !fn_->HasAttr(kAttrExternalSource) &&
          !fn_->HasAttr(kAttrBuiltinTemplateDir))
        << "Resident endpoint needs placed local Buffer IR";
    const auto lexical = transform_utils::FlattenToStmts(fn_->body_);
    std::vector<StmtPtr> statements;
    std::map<const Stmt*, std::vector<std::pair<size_t, ExprPtr>>> visits;
    std::set<const Stmt*> unique;
    std::map<size_t, std::pair<VarPtr, int64_t>> iterations;
    for (const auto& stmt : lexical) {
      CHECK(unique.insert(stmt.get()).second) << "Shared resident statement occurrence";
      const auto loop = As<ForStmt>(stmt);
      if (!loop) {
        statements.push_back(stmt);
        continue;
      }
      const auto values = ResidentCoordinates::LoopVisits(loop);
      CHECK(!values.empty()) << "Unbounded resident update loop";
      const auto body = transform_utils::FlattenToStmts(loop->body_->stmts_);
      CHECK(body.size() * values.size() + statements.size() <= 256) << "Resident visit budget exceeded";
      for (const auto& child : body)
        CHECK(unique.insert(child.get()).second && !As<ReturnStmt>(child))
            << "Invalid repeated resident statement";
      for (const auto visit : values) {
        const auto value = std::make_shared<ConstInt>(visit, DataType::INDEX, loop->span_);
        iterations.emplace(statements.size(), std::pair{loop->loop_var_, visit});
        const auto predicate = MakeEq(loop->loop_var_, value);
        for (const auto& child : body) {
          visits[child.get()].emplace_back(statements.size(), predicate);
          statements.push_back(child);
        }
      }
    }
    CHECK(statements.size() <= 256) << "Resident endpoint exceeds finite-region budget";
    for (size_t i = 0; i < statements.size(); ++i) {
      if (const auto iter = iterations.find(i); iter != iterations.end())
        coordinates_.BindVisit(iter->second.first, iter->second.second);
      const auto& stmt = statements[i];
      if (const auto ret = As<ReturnStmt>(stmt)) {
        CHECK(i + 1 == statements.size() &&
              std::all_of(ret->value_.begin(), ret->value_.end(),
                          [](const auto& expr) { return AsVarLike(expr) != nullptr; }))
            << "Unsupported resident exit";
        continue;
      }
      if (const auto assign = As<AssignStmt>(stmt)) {
        Declare(assign);
        continue;
      }
      const auto eval = As<EvalStmt>(stmt);
      const auto call = eval ? As<Call>(eval->expr_) : nullptr;
      CHECK(call && !As<GlobalVar>(call->op_)) << "Resident visit needs a structured local order proof";
      if (IsOp(call, "system.bar_all")) {
        CHECK(cube_ && call->GetKwarg<std::string>("core_type", "") == "aic") << "Unknown resident fence";
        CHECK(protocol_phase_ == 0 || protocol_phase_ == 3 || protocol_phase_ == 6)
            << "Misplaced resident fence";
        // A full load initializes the reservation. The first fence, the
        // inter-writer fence and the exit fence each drain the local pipes.
        CHECK(initialized_) << "No completed initializer for the resident Mat";
        protocol_phase_ = (protocol_phase_ + 1) % 7;
        CloseRegion();
      } else if (IsOp(call, "system.set_intra_block") || IsOp(call, "system.wait_intra_block")) {
        CHECK(call->args_.empty() && call->kwargs_.size() == 3 &&
              call->GetKwarg<std::string>("core_type", "") == (cube_ ? "aic" : "aiv") &&
              call->GetKwarg<int>("pipe", -1) == static_cast<int>(cube_ ? PipeType::MTE1 : PipeType::MTE3))
            << "Unknown resident handoff";
        const bool set = IsOp(call, "system.set_intra_block");
        const int id = call->GetKwarg<int>("event_id", -1);
        if (cube_) {
          CHECK(protocol_phase_ == (set ? 1 : 2) || protocol_phase_ == (set ? 4 : 5))
              << "Unexpected grant sequence";
          if (protocol_phase_ < 3) {
            CHECK(id >= 0 && id < 12) << "Reserved intra-block event";
            if (set)
              ready_ = id;
            else {
              CHECK(id != ready_) << "Overlapping resident signals";
              reservation_.grants.emplace_back(ready_, id);
            }
          } else
            CHECK(id == 16 + (set ? reservation_.grants.back().first : reservation_.grants.back().second))
                << "Incorrect second AIV bank";
          ++protocol_phase_;
        } else {
          CHECK(update_count_ < reservation_.grants.size() &&
                (set ? protocol_phase_ == 2 && id == reservation_.grants[update_count_].second
                     : protocol_phase_ == 0 && id == reservation_.grants[update_count_].first))
              << "Mismatched AIV acknowledgement";
          protocol_phase_ = set ? 0 : 1;
          if (set) ++update_count_;
        }
      } else {
        Payload(i, call);
      }
    }
    CloseRegion();
    CHECK(!protocol_phase_ && !reservation_.grants.empty() &&
          (cube_ || update_count_ == reservation_.grants.size()))
        << "Incomplete resident handoff";
    // The shared Mat leases this interval for the whole protocol. Other
    // allocation roots cannot use the interval on either endpoint.
    for (const auto& [var, base] : bases_) {
      const auto buffer = As<BufferType>(var->GetType());
      if (var == bound_ || buffer->memory_space_ != MemorySpace::Mat) continue;
      const auto size = backend::PhysicalBufferBytes(buffer);
      CHECK(size && (base + static_cast<int64_t>(*size) <= reservation_.base ||
                     base >= int64_t(reservation_.base) + reservation_.size))
          << "Shared Mat overlaps another placed allocation";
    }
    CHECK(bound_ && updated_) << "Incomplete resident endpoint";
    std::vector<StmtPtr> out;
    const auto& execution = backend::RequireLocalSyncExecutionContract(backend_);
    const auto script = [&](const std::vector<replay::Step>& steps, const Span& span) {
      return MaterializeSyncPlacementScript(steps, fn_->func_type_, span, execution);
    };
    const auto drain = std::make_shared<EvalStmt>(
        OpRegistry::GetInstance().Create(execution.terminal_completion_op, {},
                                         {{"core_type", std::string(cube_ ? "aic" : "aiv")}}, fn_->span_),
        fn_->span_);
    size_t index = 0;
    for (const auto& stmt : lexical) {
      if (const auto loop = As<ForStmt>(stmt)) {
        std::vector<StmtPtr> body;
        for (const auto& child : transform_utils::FlattenToStmts(loop->body_->stmts_)) {
          const auto& active = visits.at(child.get());
          auto emit = [&](auto& scripts) {
            const auto& first = scripts[active.front().first];
            if (std::all_of(active.begin(), active.end(),
                            [&](const auto& item) { return scripts[item.first] == first; })) {
              if (!first.empty()) body.push_back(script(first, child->span_));
            } else {
              for (const auto& [visit, predicate] : active)
                if (!scripts[visit].empty())
                  body.push_back(MakeResultlessIf(predicate, script(scripts[visit], child->span_),
                                                  std::nullopt, child->span_));
            }
          };
          emit(before_);
          body.push_back(child);
          emit(after_);
          index += active.size();
        }
        auto rewritten = MutableCopy(loop);
        rewritten->body_ = loop->body_->WithStmts(EnsureFlatSeqStmts(SeqStmts::Flatten(body, loop->span_)));
        out.push_back(rewritten);
      } else {
        if (!before_[index].empty()) out.push_back(script(before_[index], stmt->span_));
        if (As<ReturnStmt>(stmt)) out.push_back(drain);
        out.push_back(stmt);
        if (!after_[index].empty()) out.push_back(script(after_[index], stmt->span_));
        ++index;
      }
    }
    if (!As<ReturnStmt>(out.back())) out.push_back(drain);
    auto result = std::make_shared<Function>(*fn_);
    result->body_ = SeqStmts::Flatten(out, fn_->span_);
    CHECK(VerifySyncPlacementResources(fn_, result, resources_)) << "Invalid local placement resources";
    return result;
  }

 private:
  void Declare(const AssignStmtPtr& assign) {
    if (!cube_ && coordinates_.Define(assign)) return;
    const auto call = As<Call>(assign->value_);
    CHECK(call && !As<GlobalVar>(call->op_)) << "Unsupported resident SSA definition";
    const auto var = assign->var_.get();
    CHECK(structural_equal(assign->var_->GetType(), call->GetType())) << "Resident descriptor mismatch";
    if (IsOp(call, "system.reserve_buffer") || IsOp(call, "system.import_peer_buffer")) {
      CHECK(!address_ && cube_ == IsOp(call, "system.reserve_buffer")) << "Ambiguous resident reservation";
      address_ = var;
      const auto name = call->GetKwarg<std::string>("name", "");
      CHECK(!name.empty()) << "Unnamed resident reservation";
      if (cube_) {
        reservation_ = {fn_->name_, name, call->GetKwarg<int>("base", -1), call->GetKwarg<int>("size", 0),
                        nullptr,    {}};
      } else {
        CHECK(name == reservation_.name && call->GetKwarg<std::string>("peer_func", "") == reservation_.owner)
            << "Resident import must name its paired AIC reservation";
      }
      return;
    }
    const auto type = As<BufferType>(var->GetType());
    CHECK(type) << "Unknown resident descriptor";
    const auto bytes = backend::PhysicalBufferBytes(type);
    int64_t base = -1;
    if (IsOp(call, "buffer.bind_reserved_mat")) {
      CHECK(address_ && !bound_ && AsVarLike(call->args_.at(0)).get() == address_ &&
            backend::IsA5NZInsertDescriptor(type, MemorySpace::Mat) && type->shape_ == type->valid_shape_ &&
            reservation_.size > 0 && bytes && *bytes == static_cast<uint64_t>(reservation_.size))
          << "Shared Mat bind must cover the paired reservation";
      if (cube_)
        reservation_.mat = type;
      else
        CHECK(structural_equal(reservation_.mat, type)) << "Peer Mat descriptor mismatch";
      bound_ = var;
      base = reservation_.base;
    } else {
      CHECK(IsOp(call, "buffer.alloc") && call->args_.size() == 2) << "Unknown local allocation";
      const auto offset = As<ConstInt>(call->args_[1]);
      CHECK(offset && As<MakeTuple>(call->args_[0]) && As<MakeTuple>(call->args_[0])->elements_.empty())
          << "Resident storage requires static placed descriptors";
      base = offset->value_;
    }
    const auto cap = backend_.GetMemSize(type->memory_space_);
    const auto alignment = backend_.GetMemAlignment(type->memory_space_);
    CHECK(bytes && alignment && base >= 0 && base % alignment == 0 && base % 32 == 0 &&
          static_cast<uint64_t>(base) <= cap && *bytes <= cap - base && *bytes % 32 == 0)
        << "Resident storage exceeds aligned physical capacity";
    auto [entry, inserted] = bases_.emplace(var, base);
    CHECK(inserted || entry->second == base) << "Redefined resident descriptor";
  }

  void Payload(size_t site, const CallPtr& call) {
    auto& registry = OpRegistry::GetInstance();
    CHECK(registry.IsRegistered(call->op_->name_) &&
          registry.GetEntry(call->op_->name_).GetBufferOpRole() == BufferOpRole::Payload)
        << "Unaudited resident instruction";
    registry.ValidateBufferCall(call);
    const auto lane0 = coordinates_.AtLane(call, 0), lane1 = coordinates_.AtLane(call, 1);
    CHECK(lane0 && lane1) << "Unproved resident update coordinates";
    const auto variant = backend::SelectA5ResidentNativeVariant(lane0, fn_->func_type_, backend_);
    const auto other = backend::SelectA5ResidentNativeVariant(lane1, fn_->func_type_, backend_);
    CHECK(other.sync_qualified && other.variant_id == variant.variant_id && other.pipe == variant.pipe)
        << "Resident lowering requires the same qualified instruction for both subblocks";
    CHECK(variant.sync_qualified && variant.implicit_effects.empty() &&
          (variant.variant_id == "aiv_nz_mat_insert" || variant.variant_id == "a5_resident_full_box"))
        << "Resident operation lacks a qualified native footprint";
    CHECK(backend::ResolveIsaMacroClaims(backend_, variant.macro, variant.variant_id,
                                         variant.signal_free_certified, fn_->func_type_)
              .kind == backend::IsaClaimResolutionKind::SignalFree)
        << "Resident variant has unqualified hidden resources";
    const auto window = IsOp(call, "buffer.insert") ? backend::A5NZInsertOperands(lane0) : std::nullopt;
    if (IsOp(call, "buffer.insert")) {
      CHECK(window && !cube_ && bound_ && AsVarLike(call->args_[3]).get() == bound_)
          << "AIV update must target the imported Mat";
      CHECK(protocol_phase_ == 1) << "AIV write must be inside the granted window";
      protocol_phase_ = 2;
      updated_ = true;
      if (!window->panels) return;
    } else if (cube_ && IsOp(call, "buffer.load") && bound_ && AsVarLike(call->args_[3]).get() == bound_) {
      initialized_ = true;
    } else if (cube_ && IsOp(call, "buffer.copy") && bound_ && AsVarLike(call->args_[0]).get() == bound_) {
      CHECK(!reservation_.grants.empty()) << "Mat consumption precedes the first update";
      updated_ = true;
    }
    CHECK((!cube_ && window) || protocol_phase_ == 0) << "Unexpected payload inside handoff";
    FiniteOccurrence event{variant.pipe, true, {}, {}};
    for (size_t i = 0; i < call->args_.size(); ++i) {
      const auto mode = registry.GetEntry(call->op_->name_).GetBufferArgEffect(i, call->kwargs_).data;
      if (mode == BufferAccess::None) continue;
      const auto arg = AsVarLike(call->args_[i]);
      CHECK(arg) << "Unknown resident payload operand";
      const auto type = As<BufferType>(arg->GetType());
      std::vector<Cell> cells;
      if (!type) {
        CHECK(As<TensorType>(arg->GetType())) << "Expected GM data operand";
        cells.push_back(UINT64_MAX);  // All external GM may alias.
      } else {
        const auto base = bases_.find(arg.get());
        CHECK(base != bases_.end()) << "Unplaced resident data operand";
        auto add = [&](int64_t offset, int64_t bytes) {
          CHECK(bytes > 0 && offset >= 0 && offset % 32 == 0 &&
                static_cast<uint64_t>(base->second + offset + bytes) <=
                    backend_.GetMemSize(type->memory_space_))
              << "Native access exceeds physical memory";
          const Cell space = static_cast<Cell>(type->memory_space_) << 48;
          for (auto at = base->second + offset; at < base->second + offset + bytes; at += 32)
            cells.push_back(space | static_cast<Cell>(at / 32));
        };
        if (window) {
          const auto second = backend::A5NZInsertOperands(lane1);
          CHECK(second) << "Missing subblock insert window";
          for (const auto& w : {*window, *second}) {
            for (int64_t p = 0; p < w.panels; ++p)
              add(i == 0 ? p * w.source_pitch : w.destination_offset + p * w.destination_pitch,
                  w.bytes_per_panel);
          }
        } else {
          auto bytes = static_cast<int64_t>(*backend::PhysicalBufferBytes(type));
          const int64_t gran = variant.operand_contracts.at(i).read_granularity_bytes;
          if (gran > 0) {
            const auto pitch = type->shape_[1] * type->dtype_.GetByte();
            bytes += (gran - pitch % gran) % gran;
          }
          add(0, bytes);
        }
      }
      if (mode != BufferAccess::Write) event.reads.insert(event.reads.end(), cells.begin(), cells.end());
      if (mode != BufferAccess::Read) event.writes.insert(event.writes.end(), cells.begin(), cells.end());
    }
    sites_.push_back(site);
    input_.occurrences.push_back(std::move(event));
  }

  void CloseRegion() {
    if (sites_.empty()) return;
    // Coordinate in 32-byte blocks. Conservative envelopes are explicitly
    // marked as such; the numerical reducer operates on physical cells.
    std::set<Cell> domain;
    for (const auto& access : input_.occurrences) {
      domain.insert(access.reads.begin(), access.reads.end());
      domain.insert(access.writes.begin(), access.writes.end());
    }
    input_.covered_cells.assign(domain.begin(), domain.end());
    const auto order = AnalyzeFiniteSync(input_);
    const auto& execution = backend::RequireLocalSyncExecutionContract(backend_);
    for (const auto& [u, v] : order.demands) {
      const auto src = order.pipes[u], dst = order.pipes[v];
      auto flag = [&](PipeType from, PipeType to, bool relay) {
        SyncDirection d{from, to};
        const auto ids = SyncEligibleIds(fn_, resources_.target, d, std::nullopt, {});
        auto& n = next_id_[d];
        CHECK(n < ids.size()) << "Resident local event palette exhausted";
        const int id = ids[n++];
        (relay ? before_[sites_[v]] : after_[sites_[u]]).push_back({replay::StepKind::Set, d, id});
        before_[sites_[v]].push_back({replay::StepKind::Wait, d, id});
      };
      if (src != dst)
        flag(src, dst, false);
      else if (execution.local_barrier_op(fn_->func_type_, src))
        before_[sites_[v]].push_back({replay::StepKind::Barrier, {src, src}});
      else {
        const auto relay = cube_ ? PipeType::MTE2 : PipeType::MTE3;
        flag(src, relay, false);
        flag(relay, src, true);
      }
    }
    replay::QueryQueues queues(false);
    std::vector<std::vector<size_t>> consumers(sites_.size());
    for (const auto& [u, v] : order.generators) consumers[u].push_back(v);
    std::vector<replay::Ranks> required(sites_.size());
    for (size_t n = 0; n < sites_.size(); ++n) {
      for (const auto& step : before_[sites_[n]]) CHECK(queues.Apply(step)) << "Unsafe resident wait";
      CHECK(queues.Apply({replay::StepKind::Payload, {order.pipes[n], order.pipes[n]}}, &required[n]))
          << "Uncovered local memory demand";
      for (const auto v : consumers[n]) required[v][order.pipes[n]] = queues.Cut();
      for (const auto& step : after_[sites_[n]]) CHECK(queues.Apply(step)) << "Unsafe resident publication";
    }
    CHECK(queues.AllConsumed()) << "Unconsumed resident event";
    sites_.clear();
    input_ = {};
  }

  ResidentCoordinates coordinates_;
  FunctionPtr fn_;
  const backend::Backend& backend_;
  Reservation& reservation_;
  bool cube_, initialized_ = false, updated_ = false;
  int protocol_phase_ = 0, ready_ = -1;
  size_t update_count_ = 0;
  const Var *address_ = nullptr, *bound_ = nullptr;
  PhysicalSyncResources resources_;
  std::map<const Var*, int64_t> bases_;
  FiniteSyncInput input_;
  std::vector<size_t> sites_;
  std::map<SyncDirection, size_t> next_id_;
  std::map<size_t, std::vector<replay::Step>> before_, after_;
};
}  // namespace

std::vector<std::pair<FunctionPtr, FunctionPtr>> ResidentGroupEndpoints(const ProgramPtr& program) {
  class References : public IRVisitor {
   public:
    std::map<std::string, size_t> count;
    void VisitExpr_(const CallPtr& call) override {
      if (As<GlobalVar>(call->op_)) ++count[call->op_->name_];
      IRVisitor::VisitExpr_(call);
    }
    void VisitExpr_(const SubmitPtr& call) override {
      if (As<GlobalVar>(call->op_)) ++count[call->op_->name_];
      IRVisitor::VisitExpr_(call);
    }
  } uses;
  for (const auto& [_, fn] : program->functions_) uses.VisitStmt(fn->body_);
  std::vector<std::pair<FunctionPtr, FunctionPtr>> pairs;
  for (const auto& [_, group] : program->functions_) {
    if (group->func_type_ != FunctionType::Group) continue;
    const auto stmts = transform_utils::FlattenToStmts(group->body_);
    if (stmts.size() != 3 || !As<ReturnStmt>(stmts.back())) continue;
    const auto endpoint = [&](size_t i) -> FunctionPtr {
      const auto eval = As<EvalStmt>(stmts[i]);
      const auto call = eval ? As<Call>(eval->expr_) : nullptr;
      const auto callee = call ? As<GlobalVar>(call->op_) : nullptr;
      return callee && uses.count[callee->name_] == 1 ? program->GetFunction(callee->name_) : nullptr;
    };
    auto cube = endpoint(0), vec = endpoint(1);
    if (cube && vec && cube->func_type_ == FunctionType::AIC && vec->func_type_ == FunctionType::AIV)
      pairs.emplace_back(cube, vec);
  }
  return pairs;
}

std::pair<FunctionPtr, FunctionPtr> PlanA5ResidentPair(const FunctionPtr& cube, const FunctionPtr& vec,
                                                       const backend::Backend& backend) {
  Reservation reservation;
  auto planned_cube = LocalPlan(cube, backend, reservation).Run();
  return {planned_cube, LocalPlan(vec, backend, reservation).Run()};
}

std::map<std::string, FunctionPtr> PlanA5ResidentUnits(const ProgramPtr& program,
                                                       const backend::Backend& backend) {
  std::map<std::string, FunctionPtr> plans;
  for (const auto& [cube_fn, vec_fn] : ResidentGroupEndpoints(program)) {
    if (cube_fn->ir_stage_ != FunctionIRStage::Buffer || vec_fn->ir_stage_ != FunctionIRStage::Buffer)
      continue;
    try {
      auto [cube, vec] = PlanA5ResidentPair(cube_fn, vec_fn, backend);
      plans.emplace(cube->name_, cube);
      plans.emplace(vec->name_, vec);
    } catch (const pypto::ValueError& error) {
      LOG_DEBUG << "A5 resident local ownership: " << error.what();
    }
  }
  return plans;
}
}  // namespace pypto::ir::sync
