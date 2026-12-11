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

#include "src/ir/transforms/utils/sync_region_import.h"

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/buffer_scalar_recipes.h"
#include "pypto/core/logging.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "pypto/ir/type.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto::ir::sync {

SyncRegionImport::SyncRegionImport(FunctionPtr owner, std::string target, SyncParameterBounds parameters,
                                   std::optional<std::pair<int64_t, int64_t>> blocks)
    : owner_(std::move(owner)),
      target_(std::move(target)),
      selected_(target_.empty() ? nullptr : backend::FindBackendForPtoTarget(target_)),
      parameters_(std::move(parameters)),
      blocks_(blocks) {}

SyncRegionImport::~SyncRegionImport() = default;
SyncRegionImport::SyncRegionImport(SyncRegionImport&&) noexcept = default;
SyncRegionImport& SyncRegionImport::operator=(SyncRegionImport&&) noexcept = default;

const SyncControlRangeProver& SyncRegionImport::Prover() const {
  if (!prover_) {
    prover_ = std::make_unique<SyncControlRangeProver>(owner_, parameters_, blocks_);
  }
  return *prover_;
}

const BufferRuntimeValidAnalysis& SyncRegionImport::RuntimeValid() const {
  if (!runtime_valid_) {
    runtime_valid_ = std::make_unique<BufferRuntimeValidAnalysis>(
        owner_, /*collect_guards=*/true, /*check_payload_capacity=*/false, std::vector<int>{}, parameters_,
        /*collect_nonempty_operands=*/true);
  }
  return *runtime_valid_;
}

void SyncRegionImport::RequireRuntimeValid() const {
  if (const auto& issue = RuntimeValid().issue()) {
    CHECK_SPAN(false, issue->call->span_) << issue->message;
  }
}

const SyncFootprintResolver& SyncRegionImport::Resolver(bool resolve_peer_slots) const {
  const size_t slot = resolve_peer_slots ? 1 : 0;
  if (!resolvers_[slot]) {
    resolvers_[slot] = std::make_unique<SyncFootprintResolver>(
        owner_, &Prover(), /*run_scalar_layout_check=*/false, target_, resolve_peer_slots,
        OffsetAlignmentQuery{}, &RuntimeValid());
  }
  return *resolvers_[slot];
}

void SyncRegionImport::RequireScalarLayout() const {
  if (scalar_layout_checked_) return;
  RequireBufferSyncScalarLayout(owner_);
  scalar_layout_checked_ = true;
}

void SyncRegionImport::RequireBufferIRProperties() const {
  if (buffer_ir_verified_) return;
  CHECK(owner_) << "Buffer IR property verification requires an owner function";
  const auto program =
      std::make_shared<Program>(std::vector<FunctionPtr>{owner_}, owner_->name_, owner_->span_);
  std::vector<Diagnostic> diagnostics;
  CreateBufferIRPropertyVerifier()->Verify(program, diagnostics);
  for (const auto& diagnostic : diagnostics) {
    CHECK(diagnostic.severity != DiagnosticSeverity::Error) << diagnostic.message;
  }
  buffer_ir_verified_ = true;
}

const std::vector<GmFormalInfo>& SyncRegionImport::GmFormals() const {
  if (!gm_formals_) {
    std::vector<GmFormalInfo> formals;
    std::map<const Expr*, size_t> base_counts;
    if (owner_) {
      for (size_t i = 0; i < owner_->params_.size(); ++i) {
        const auto& param = owner_->params_[i];
        const auto tensor = As<TensorType>(param->GetType());
        if (!tensor) continue;
        const auto memory = tensor->memref_.value_or(nullptr);
        ExprPtr gm_root = memory ? ExprPtr(memory->base_) : ExprPtr(param);
        const Expr* base = gm_root.get();
        ++base_counts[base];
        formals.push_back(GmFormalInfo{i, param, base, std::move(gm_root), true});
      }
      for (auto& info : formals) {
        info.unique_base = base_counts.at(info.memref_base) == 1;
      }
    }
    gm_formals_ = std::move(formals);
  }
  return *gm_formals_;
}

const std::optional<backend::BufferSyncOperation>& SyncRegionImport::NonPayload(const CallPtr& call) const {
  const auto it = non_payload_cache_.find(call.get());
  if (it != non_payload_cache_.end()) return it->second;
  auto qualified = selected_ ? backend::QualifyBufferSyncNonPayload(call, *selected_)
                             : backend::QualifyBufferSyncNonPayload(call, target_);
  return non_payload_cache_.emplace(call.get(), std::move(qualified)).first->second;
}

bool SyncRegionImport::IsNonPayload(const CallPtr& call) const { return NonPayload(call).has_value(); }

const backend::BufferSyncOperation& SyncRegionImport::QualifyCall(const CallPtr& call,
                                                                  bool verify_readonly_gm) const {
  auto& cache = call_cache_[verify_readonly_gm ? 1 : 0];
  const auto it = cache.find(call.get());
  if (it != cache.end()) return it->second;
  const FunctionType core = owner_ ? owner_->func_type_ : FunctionType::AIV;
  const bool select = IsOp(call, "buffer.sel");
  const auto select_subview = select ? Resolver(false).SelectHasSubviewBacking(call) : std::nullopt;
  CHECK(!select || select_subview.has_value()) << "Select backing is unavailable";
  auto operation =
      selected_
          ? backend::QualifyBufferSyncOperation(call, core, *selected_, verify_readonly_gm, select_subview)
          : backend::QualifyBufferSyncOperation(call, core, target_, verify_readonly_gm, select_subview);
  if (operation.Implementation().VariantId() == "aiv_partsel") {
    RequireBufferIRProperties();
    Resolver(false).RequirePartialSelectPlacement(call);
  }
  return cache.emplace(call.get(), std::move(operation)).first->second;
}

const backend::BufferSyncOperation& SyncRegionImport::QualifyPayload(const CallPtr& call,
                                                                     bool verify_readonly_gm) const {
  const auto& operation = QualifyCall(call, verify_readonly_gm);
  auto& checked = payload_placement_checked_[verify_readonly_gm ? 1 : 0];
  if (!checked.count(call.get())) {
    const auto& resolver = Resolver(/*resolve_peer_slots=*/false);
    resolver.RequireVecTransferPlacement(operation);
    resolver.RequireCubePlacement(call, operation.Implementation().VariantId() == "aic_mat_to_left_row");
    resolver.RequireAccReluInsertPlacement(call);
    resolver.RequireWorkspaceSeparation(operation);
    checked.insert(call.get());
  }
  return operation;
}

void SyncRegionImport::ValidateChainContract() const {
  CHECK(owner_ && owner_->func_type_ == FunctionType::AIV &&
        backend::RequireLocalSyncExecutionContract(target_).scalar_prefix_serialized)
      << "Vec chain requires an AIV with serialized scalar instructions";
  CHECK(parameters_.empty() && !blocks_.has_value())
      << "Vec chain proof cannot depend on unexported caller bounds";
  RequireScalarLayout();
  RequireRuntimeValid();
}

std::optional<SyncChainAccess> SyncRegionImport::ChainWitness(const StmtPtr& stmt,
                                                              const CallPtr& call) const {
  if (IsNonPayload(call)) return std::nullopt;
  const bool load = IsOp(call, "buffer.load");
  const bool dma = load || IsOp(call, "buffer.store");
  const bool read = IsOp(call, "buffer.read");
  CHECK(dma || read || IsOp(call, "buffer.write")) << "No mandatory local access for " << call->op_->name_;
  const auto& operation = QualifyCall(call, /*verify_readonly_gm=*/false);
  const auto& implementation = operation.Implementation();
  CHECK(implementation.ImplicitEffects().empty()) << "Vec chain has no contract for implicit payload effects";
  CHECK(!As<AssignStmt>(stmt) || implementation.ProducesReadyScalar())
      << "A payload result must be ready after its original instruction";
  const size_t local = load ? 3 : 0;
  const auto& resolver = Resolver(/*resolve_peer_slots=*/false);
  const auto* view = resolver.ViewOf(call->args_[local]);
  CHECK(view && view->fixed_vec_origin && view->byte_hull && view->type && !view->peer_borrow &&
        !resolver.OverlapsDynamicValid(MemorySpace::Vec, *view->byte_hull))
      << "Vec chain needs a stationary placed view with immutable validity";
  const auto& type = view->type;
  const auto& active = type->valid_shape_.empty() ? type->shape_ : type->valid_shape_;
  CHECK(active.size() == 2 && active[0] > 0 && active[1] > 0 && type->dtype_.GetBit() % 8 == 0)
      << "Vec chain needs a statically nonempty payload";
  const int64_t bytes = type->dtype_.GetByte();
  __int128 begin = view->base_byte_offset;
  if (dma) {
    // Both rectangular DMA and point staging transfer at least their
    // first element. The padded part of a point carrier is only an enclosure.
    const auto shape = As<MakeTuple>(call->args_[2]);
    CHECK(shape && !shape->elements_.empty() &&
          std::all_of(shape->elements_.begin(), shape->elements_.end(),
                      [](const ExprPtr& expr) {
                        const auto extent = As<ConstInt>(expr);
                        return extent && extent->value_ > 0;
                      }))
        << "Vec DMA has no proved nonempty transfer";
  } else {
    const auto layout = backend::GetBufferScalarPointLayout(type, call->args_[1]);
    CHECK(layout) << "Scalar Vec access has no qualified native layout";
    const auto point = As<MakeTuple>(call->args_[1]);
    const auto row = As<ConstInt>(point->elements_[0]), col = As<ConstInt>(point->elements_[1]);
    CHECK(row && col) << "Vec chain needs a stationary scalar point";
    begin +=
        (__int128(row->value_) * layout->row_stride + __int128(col->value_) * layout->col_stride) * bytes;
  }
  CHECK(begin >= view->byte_hull->begin && begin + bytes <= view->byte_hull->end)
      << "Mandatory access must lie within the qualified storage";
  const auto mode = operation.ArgumentEffects().at(local).data;
  CHECK(mode == BufferAccess::Write || mode == BufferAccess::Read || mode == BufferAccess::ReadWrite)
      << "Missing registered local access";
  return SyncChainAccess{implementation.Pipe(), static_cast<int64_t>(begin),
                         static_cast<int64_t>(begin + bytes), mode != BufferAccess::Read};
}

}  // namespace pypto::ir::sync
