/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it, and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#ifndef SRC_IR_TRANSFORMS_A5_DMA_PILOT_H_
#define SRC_IR_TRANSFORMS_A5_DMA_PILOT_H_

#include <set>

#include "pypto/ir/expr.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/type.h"

namespace pypto::ir {

// Selection and ownership each inspect their actual stage. No selection
// metadata certifies a later body. Native recipes independently check the
// transfer windows and placed physical storage.
class A5DmaPilot : public IRVisitor {
 public:
  explicit A5DmaPilot(bool buffer) : buffer_(buffer) {}
  bool supported = true;
  bool control_supported = true;
  size_t bypass_reads = 0;
  std::set<const Var*> sources;
  std::set<const Var*> destinations;

 protected:
  void VisitExpr_(const CallPtr& call) override {
    const bool load = IsOp(call, buffer_ ? "buffer.load" : "tile.load");
    const bool store = IsOp(call, buffer_ ? "buffer.store" : "tile.store");
    if (load || store) {
      if (load && saw_store_) {
        control_supported = false;
      }
      saw_store_ |= store;
      const size_t index = load ? 0 : (buffer_ ? 3 : 2);
      if (call->args_.size() <= index) {
        supported = false;
        return;
      }
      const auto root = As<Var>(call->args_[index]);
      const auto tensor = root ? As<TensorType>(root->GetType()) : nullptr;
      if (!tensor) {
        supported = false;
      } else {
        (load ? sources : destinations).insert(root.get());
        if (!buffer_) {
          const auto tile = load ? As<TileType>(call->GetType()) : As<TileType>(call->args_[0]->GetType());
          if (!tile || tensor->dtype_ != DataType::FP32 || tile->dtype_ != DataType::FP32 ||
              tile->GetMemorySpace() != MemorySpace::Vec) {
            supported = false;
          }
          for (const auto& dim : tensor->shape_) {
            const auto value = As<ConstInt>(dim);
            if (!value || value->value_ <= 0) {
              supported = false;
            }
          }
        }
      }
    } else if (buffer_ ? IsOp(call, "buffer.gm_read_bypass") : op_predicates::IsDCacheBypassRead(call)) {
      ++bypass_reads;
    } else if (!IsOp(call, buffer_ ? "buffer.alloc" : "tile.alloc")) {
      supported = false;
    }
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr&) override { supported = false; }
  // Backedges and branches need separate GM visibility and ordering proof.
  void VisitStmt_(const ForStmtPtr&) override { control_supported = false; }
  void VisitStmt_(const WhileStmtPtr&) override { control_supported = false; }
  void VisitStmt_(const IfStmtPtr&) override { control_supported = false; }

 private:
  bool buffer_;
  bool saw_store_ = false;
};

}  // namespace pypto::ir
#endif  // SRC_IR_TRANSFORMS_A5_DMA_PILOT_H_
