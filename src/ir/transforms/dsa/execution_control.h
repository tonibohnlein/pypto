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

#ifndef PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_CONTROL_H_
#define PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_CONTROL_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"

namespace pypto::ir::dsa_adapter {

struct StructuredPath {
  size_t id = 0;
  bool in_loop = false;

  bool operator==(const StructuredPath& other) const { return id == other.id; }

  bool operator!=(const StructuredPath& other) const { return !(*this == other); }

  bool operator<(const StructuredPath& other) const { return id < other.id; }
};

// Edges apply their bindings simultaneously. A guard or loop test uses
// the original statement at its source point. Backedge advances a ForStmt
// induction variable by its original step after the body yields.
struct ControlEdge {
  enum class Kind : uint8_t {
    Next,
    Then,
    Else,
    Enter,
    Body,
    Exit,
    Yield,
    Backedge,
    Break,
    Continue,
    Return,
    Opaque,
  };

  size_t target;
  Kind kind;
  std::vector<std::pair<VarPtr, ExprPtr>> bindings;
};

struct ControlPoint {
  size_t region;
  StmtPtr statement;           // Null for synthetic points. Retains scalar definitions and return values.
  std::optional<size_t> site;  // Lexical Call/Submit occurrence, independent of point ID and global_order.
  std::vector<ControlEdge> successors;
};

struct ControlRegion {
  size_t parent;
  StmtPtr owner;  // If or loop introducing this StructuredPath. Root has no owner.
};

struct ExecutionControl {
  // Point zero is entry and point one is the function exit. Regions are
  // indexed by StructuredPath::id, with region zero denoting the function.
  std::vector<ControlPoint> points;
  std::vector<ControlRegion> regions;
};

// Visit assignment RHSs, evaluations and direct calls/submits in returns,
// including unreachable lexical suffixes. Only calls and submits have a
// site ID. All values in a return share the statement's global order.
using OccurrenceVisitor = std::function<void(const ExprPtr& value, const VarPtr& result, size_t global_order,
                                             StructuredPath path, std::optional<size_t> site)>;

// The graph and visitor are independent outputs of the same iterative walk.
// Passing a null graph collects occurrences without allocating points.
void WalkExecutionControl(const FunctionPtr& func, ExecutionControl* control, const OccurrenceVisitor& visit);
ExecutionControl BuildExecutionControl(const FunctionPtr& func);

}  // namespace pypto::ir::dsa_adapter

#endif  // PYPTO_SRC_IR_TRANSFORMS_DSA_EXECUTION_CONTROL_H_
