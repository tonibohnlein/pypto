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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_COMPILER_TASK_ID_USES_H_
#define PYPTO_IR_TRANSFORMS_UTILS_COMPILER_TASK_ID_USES_H_

#include <any>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"

namespace pypto::ir::transform_utils {

// Orchestration codegen resolves compiler-derived task IDs by identity or
// compatible SSA name. The latter also affects aliases of loop results.
inline std::string CompilerTaskIdKey(const Var* var) {
  if (!var->name_hint_.empty()) return auto_name::GetCompatibleBaseName(var->name_hint_);
  return std::to_string(var->UniqueId());
}

class CompilerTaskIdUses final : public IRVisitor {
 public:
  std::unordered_set<const Var*> vars;
  std::unordered_set<std::string> keys;
  std::unordered_set<std::string> loop_return_keys;

 protected:
  void VisitStmt_(const ForStmtPtr& loop) override {
    for (const auto& result : loop->return_vars_) {
      if (result) loop_return_keys.insert(CompilerTaskIdKey(result.get()));
    }
    IRVisitor::VisitStmt_(loop);
  }
  void VisitExpr_(const CallPtr& call) override {
    Collect(call->attrs_);
    IRVisitor::VisitExpr_(call);
  }
  void VisitExpr_(const SubmitPtr& submit) override {
    Collect(submit->attrs_);
    IRVisitor::VisitExpr_(submit);
  }

 private:
  void Collect(const std::vector<std::pair<std::string, std::any>>& attrs) {
    for (const auto& [key, value] : attrs) {
      if (key != kAttrCompilerManualDepEdges) continue;
      const auto* edges = std::any_cast<std::vector<VarPtr>>(&value);
      if (!edges) continue;
      for (const auto& edge : *edges) {
        if (edge && vars.insert(edge.get()).second) keys.insert(CompilerTaskIdKey(edge.get()));
      }
    }
  }
};
}  // namespace pypto::ir::transform_utils
#endif  // PYPTO_IR_TRANSFORMS_UTILS_COMPILER_TASK_ID_USES_H_
