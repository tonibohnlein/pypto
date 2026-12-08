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

#ifndef SRC_IR_TRANSFORMS_UTILS_PACKED_FIFO_SOURCES_H_
#define SRC_IR_TRANSFORMS_UTILS_PACKED_FIFO_SOURCES_H_

#include <unordered_set>

#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

/// A dense single-panel type alone cannot prove the backing row pitch. Track
/// fresh Vec allocations and their plain SSA aliases in definition order.
class PackedFifoSources {
 public:
  void Record(const AssignStmtPtr& assign) {
    const auto tile = As<TileType>(assign->var_->GetType());
    if (!tile || tile->memory_space_ != MemorySpace::Vec) return;
    if (auto alias = AsVarLike(assign->value_)) {
      if (sources_.count(alias.get())) sources_.insert(assign->var_.get());
    } else if (auto call = As<Call>(assign->value_);
               call && OpRegistry::GetInstance().IsRegistered(call->op_->name_) &&
               !op_predicates::IsTPop(call) && !op_predicates::OutputInheritsSourceBuffer(call->op_->name_)) {
      sources_.insert(assign->var_.get());
    }
  }

  bool Contains(const VarPtr& var) const {
    if (!var || !sources_.count(var.get())) return false;
    const auto tile = As<TileType>(var->GetType());
    if (!tile->memref_ || !*tile->memref_) return true;
    const auto address = As<ConstInt>((*tile->memref_)->byte_offset_);
    return address && address->value_ >= 0 && address->value_ % 32 == 0;
  }

 private:
  std::unordered_set<const Var*> sources_;
};

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_PACKED_FIFO_SOURCES_H_
