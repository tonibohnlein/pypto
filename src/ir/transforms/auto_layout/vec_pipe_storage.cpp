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

#include "src/ir/transforms/auto_layout/vec_pipe_storage.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/common/backend.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/core_affinity.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/type.h"

namespace pypto::ir::auto_layout::detail {
namespace {

class VecPipeFacts : public IRVisitor {
 public:
  cross_core_pipe::CrossCorePipeMetadata metadata;
  std::vector<VarPtr> popped_vec;
  std::vector<AssignStmtPtr> reserves;
  std::vector<CallPtr> initializers;
  std::vector<VarPtr> allocated_vec;
  std::vector<AssignStmtPtr> casts;
  bool opaque_geometry = false;
  bool can_promote_gm_exchange = false;
  bool has_cube = false;
  bool has_vector = false;

  void Analyze(const FunctionPtr& function) {
    VisitStmt(function->body_);
    can_promote_gm_exchange = cube_store_ && vec_load_;
  }

 private:
  bool cube_store_ = false;
  bool vec_load_ = false;

  void VisitStmt_(const AssignStmtPtr& stmt) override {
    if (const auto call = As<Call>(stmt->value_)) {
      if (IsOp(call, "system.reserve_buffer")) reserves.push_back(stmt);
      if (IsOp(call, "tile.cast")) casts.push_back(stmt);
      if (IsOp(call, "tile.load") || IsOp(call, "tile.cast") || IsOp(call, "tile.full")) {
        const auto tile = As<TileType>(stmt->var_->GetType());
        if (tile && tile->GetMemorySpace() == MemorySpace::Vec) allocated_vec.push_back(stmt->var_);
      }
      const auto direction = core_affinity::ClassifyMoveDirection(call);
      if (direction != core_affinity::CVDirection::NONE) {
        const bool c2v = direction == core_affinity::CVDirection::CUBE_TO_VECTOR;
        auto& transfer = c2v ? metadata.c2v : metadata.v2c;
        // Mixed expansion sizes both endpoints. A transport slot holds the
        // same logical payload even when AutoLayout changes producer pitch
        // or transposes N×K to K×N on the receiving Mat side.
        for (const auto& type : {call->args_.front()->GetType(), stmt->var_->GetType()}) {
          const auto size = cross_core_pipe::TryGetTileSlotSizeBytes(type);
          if (size && *size > 0) {
            cross_core_pipe::RecordObservedSlotSize(transfer, *size);
          } else {
            opaque_geometry = true;
          }
        }
        if (c2v) popped_vec.push_back(stmt->var_);
      } else if (IsOp(call, "tile.tpop_from_aic")) {
        popped_vec.push_back(stmt->var_);
      }
    }
    IRVisitor::VisitStmt_(stmt);
  }

  void VisitExpr_(const CallPtr& call) override {
    const auto affinity = core_affinity::ClassifyCallAffinity(call);
    has_cube |=
        affinity == core_affinity::CoreAffinity::CUBE || affinity == core_affinity::CoreAffinity::MIXED;
    has_vector |=
        affinity == core_affinity::CoreAffinity::VECTOR || affinity == core_affinity::CoreAffinity::MIXED;
    if (op_predicates::IsInitializePipe(call)) initializers.push_back(call);
    metadata.has_reserve_buffer |= IsOp(call, "system.reserve_buffer");
    metadata.has_import_peer_buffer |= IsOp(call, "system.import_peer_buffer");
    metadata.has_aiv_initialize_pipe |= IsOp(call, "system.aiv_initialize_pipe");
    metadata.has_aic_initialize_pipe |= IsOp(call, "system.aic_initialize_pipe");
    opaque_geometry |= op_predicates::IsTPop(call) || op_predicates::IsTPush(call) ||
                       IsOp(call, "tile.aic_gather") || IsOp(call, "tile.aiv_shard");
    if (IsOp(call, "tile.store") && !call->args_.empty()) {
      const auto type = As<TileType>(call->args_.front()->GetType());
      cube_store_ |= type && type->GetMemorySpace() == MemorySpace::Acc;
    } else if (IsOp(call, "tile.load")) {
      const auto type = As<TileType>(call->GetType());
      vec_load_ |= type && type->GetMemorySpace() == MemorySpace::Vec;
    }
    IRVisitor::VisitExpr_(call);
  }

  void VisitStmt_(const ForStmtPtr& loop) override {
    opaque_geometry |= loop->kind_ == ForKind::Pipeline && loop->GetAttr<int>(kPipelineStagesAttr, 1) > 1;
    IRVisitor::VisitStmt_(loop);
  }

  void VisitStmt_(const SplitAivScopeStmtPtr& region) override {
    opaque_geometry = true;
    IRVisitor::VisitStmt_(region);
  }
};

VecMemoryRegion::PipeStorage ResolveVecPipeStorage(const FunctionPtr& function,
                                                   const backend::Backend& target,
                                                   const VecPipeFacts& facts) {
  using Kind = VecMemoryRegion::PipeStorageKind;
  const auto& metadata = facts.metadata;
  VecMemoryRegion::PipeStorage result;
  result.function = function->name_;
  const auto policy = target.CreateMemoryAllocatorPolicy();
  const auto read_reserve = [&](const FunctionPtr& owner, MemorySpace space) {
    const auto bytes = ResolveReserveBufferBases(owner, *policy).reserved_end_by_space;
    const auto it = bytes.find(space);
    return it == bytes.end() ? uint64_t{0} : it->second;
  };
  if (metadata.HasAnySetup()) {
    if (function->func_type_ == FunctionType::AIV || function->func_type_ == FunctionType::AIC) {
      const auto space = GetReserveBufferMemorySpace(function);
      (space == MemorySpace::Vec ? result.vec_bytes : result.mat_bytes) = read_reserve(function, space);
    } else if (facts.initializers.empty() && !facts.opaque_geometry &&
               !(facts.has_cube && facts.has_vector)) {
      // A single-lane InCore reservation follows the eventual kernel side,
      // including an operand-free reservation with an explicit base.
      auto owned = MutableCopy(function);
      owned->func_type_ = facts.has_cube ? FunctionType::AIC : FunctionType::AIV;
      const auto space = GetReserveBufferMemorySpace(owned);
      (space == MemorySpace::Vec ? result.vec_bytes : result.mat_bytes) = read_reserve(owned, space);
    } else {
      // The argument position and initializer side prove the owner of a
      // top-level reserve. The peer's import carries no local allocation.
      const auto body = As<SeqStmts>(function->body_);
      std::vector<StmtPtr> vec_reserves;
      std::vector<StmtPtr> mat_reserves;
      if (metadata.has_reserve_buffer && facts.reserves.empty()) {
        result.kind = Kind::Unknown;
        return result;
      }
      std::unordered_set<const Stmt*> top_level;
      if (body) {
        for (const auto& statement : body->stmts_) top_level.insert(statement.get());
      }
      std::unordered_map<const Expr*, unsigned> owners;
      constexpr unsigned kCube = 1;
      constexpr unsigned kVector = 2;
      for (const auto& init : facts.initializers) {
        if (init->args_.size() != 2) continue;
        if (IsOp(init, "system.aic_initialize_pipe")) owners[init->args_[1].get()] |= kCube;
        if (IsOp(init, "system.aiv_initialize_pipe")) owners[init->args_[0].get()] |= kVector;
      }
      for (const auto& reserve : facts.reserves) {
        const auto owner = owners.find(reserve->var_.get());
        if (!top_level.count(reserve.get()) || owner == owners.end() ||
            (owner->second != kCube && owner->second != kVector)) {
          result.kind = Kind::Unknown;
          return result;
        }
        (owner->second == kCube ? mat_reserves : vec_reserves).push_back(reserve);
      }
      auto owned = MutableCopy(function);
      owned->func_type_ = FunctionType::AIV;
      owned->body_ = std::make_shared<SeqStmts>(std::move(vec_reserves), function->span_);
      result.vec_bytes = read_reserve(owned, MemorySpace::Vec);
      owned->func_type_ = FunctionType::AIC;
      owned->body_ = std::make_shared<SeqStmts>(std::move(mat_reserves), function->span_);
      result.mat_bytes = read_reserve(owned, MemorySpace::Mat);
    }
    result.kind = Kind::Authored;
    if (facts.initializers.size() == 1) {
      const auto& init = facts.initializers.front();
      result.direction_mask = init->GetKwarg<int>("dir_mask", 0);
      result.slot_size_bytes = init->GetKwarg<int>("slot_size", 0);
      result.depth =
          init->GetKwarg<int>("slot_num", cross_core_pipe::GetPtoasImplicitSlotNum(result.direction_mask));
      result.local_depth = init->GetKwarg<int>("local_slot_num", result.depth);
    }
    return result;
  }
  if (function->func_type_ != FunctionType::InCore) return result;
  const auto* spec = target.GetExtension<backend::AscendCrossCoreSpec>();
  const auto split = function->GetSplitMode();
  if (facts.opaque_geometry || function->GetAttr<bool>(kAttrSplitAiv, false) ||
      (split && *split != SplitMode::None)) {
    result.kind = Kind::Unknown;
    return result;
  }
  if (!metadata.HasCrossCoreOps()) {
    // Acc-store/Vec-load promotion is decided by mixed lowering's GM alias
    // and access-order analysis. It does not run in the presence of a move.
    if (facts.can_promote_gm_exchange) result.kind = Kind::Unknown;
    return result;
  }
  if (!spec || spec->requires_gm_pipe_buffer) {
    result.kind = Kind::Unknown;
    return result;
  }
  const auto attr = [&](const char* name) -> std::optional<int> {
    return function->HasAttr(name) ? std::optional<int>(function->GetAttr<int>(name, 0)) : std::nullopt;
  };
  const auto depth = attr("slot_num");
  const auto local_depth = attr("local_slot_num");
  if ((depth && *depth <= 0) || (local_depth && !spec->supports_local_pipe_depth)) {
    result.kind = Kind::Unknown;
    return result;
  }
  const auto ring = cross_core_pipe::GetAutomaticPipeStorage(
      metadata, depth, local_depth, spec->supports_local_pipe_depth, function->span_);
  if (!ring) {
    result.kind = Kind::Unknown;
    return result;
  }
  result.kind = Kind::Automatic;
  result.direction_mask = ring->direction_mask;
  result.slot_size_bytes = ring->slot_size_bytes;
  result.depth = ring->depth;
  result.local_depth = ring->local_depth;
  if (ring->direction_mask & core_affinity::kDirMaskC2V) {
    result.vec_bytes = policy->AlignAddress(ring->BytesPerConsumer(), MemorySpace::Vec);
  }
  if (ring->direction_mask & core_affinity::kDirMaskV2C) {
    result.mat_bytes = policy->AlignAddress(ring->BytesPerConsumer(), MemorySpace::Mat);
  }
  return result;
}

}  // namespace

VecPipeAnalysis AnalyzeVecPipeStorage(const FunctionPtr& function, const backend::Backend& target) {
  VecPipeFacts facts;
  facts.Analyze(function);
  auto storage = ResolveVecPipeStorage(function, target, facts);
  return {std::move(storage), std::move(facts.popped_vec), std::move(facts.allocated_vec),
          std::move(facts.casts)};
}

}  // namespace pypto::ir::auto_layout::detail
