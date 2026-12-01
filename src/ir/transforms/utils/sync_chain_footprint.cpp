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

#include "src/ir/transforms/utils/sync_chain_footprint.h"

#include <algorithm>
#include <optional>
#include <string>

#include "pypto/backend/common/buffer_scalar_recipes.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/transforms/utils/buffer_runtime_valid_analysis.h"
#include "src/ir/transforms/utils/sync_transform_common.h"

namespace pypto::ir::sync {

SyncChainFootprints::SyncChainFootprints(const FunctionPtr& owner, const std::string& target)
    : target_(target), resolver_(owner, nullptr, true, target) {
  CHECK(owner && owner->func_type_ == FunctionType::AIV &&
        backend::RequireLocalSyncExecutionContract(target).scalar_prefix_serialized)
      << "Vec chain requires an AIV with serialized scalar instructions";
  RequireBufferRuntimeValid(owner);
}

std::optional<SyncChainAccess> SyncChainFootprints::Lookup(const StmtPtr& statement,
                                                           const CallPtr& call) const {
  if (backend::QualifyBufferSyncNonPayload(call, target_)) return std::nullopt;
  const bool load = IsOp(call, "buffer.load");
  const bool dma = load || IsOp(call, "buffer.store");
  const bool read = IsOp(call, "buffer.read");
  CHECK(dma || read || IsOp(call, "buffer.write")) << "No mandatory local access for " << call->op_->name_;
  const auto operation = backend::QualifyBufferSyncOperation(call, FunctionType::AIV, target_);
  const auto& implementation = operation.Implementation();
  CHECK(implementation.ImplicitEffects().empty()) << "Vec chain has no contract for implicit payload effects";
  CHECK(!As<AssignStmt>(statement) || implementation.ProducesReadyScalar())
      << "A payload result must be ready after its original instruction";
  const size_t local = load ? 3 : 0;
  const auto* view = resolver_.ViewOf(call->args_[local]);
  CHECK(view && view->fixed_vec_origin && view->byte_hull && view->type && !view->peer_borrow &&
        !resolver_.OverlapsDynamicValid(MemorySpace::Vec, *view->byte_hull))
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
