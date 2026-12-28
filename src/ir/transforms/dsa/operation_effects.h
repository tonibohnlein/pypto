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

#ifndef PYPTO_SRC_IR_TRANSFORMS_DSA_OPERATION_EFFECTS_H_
#define PYPTO_SRC_IR_TRANSFORMS_DSA_OPERATION_EFFECTS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"

namespace pypto {
namespace backend {
class Backend;
}

namespace ir::dsa_adapter {

// Only If carries a predicate. Keep its original IR and the value enabling
// this direction, independently of any effect on the opposite direction.
struct Effect {
  enum Kind : uint8_t { Unknown, Never, Always, If };

  Effect(Kind kind = Unknown, ExprPtr condition = nullptr, bool sense = false)
      : kind(kind), condition(std::move(condition)), sense(sense) {}

  Kind kind;
  ExprPtr condition;
  bool sense;
};

enum class Role : uint8_t { Unknown, Payload, Workspace, Descriptor, Session };
enum class Ordering : uint8_t { Unknown, None, Explicit };

struct SlotEffects {
  // Position in the original argument list or result tuple. A single result is field zero.
  size_t index;
  bool is_result;
  VarPtr binding;  // Null for a non-variable operand or an unbound result.
  Role role = Role::Unknown;
  Effect read = Effect::Unknown;
  Effect write = Effect::Unknown;
  // A tied result names this original argument. Its data effects belong to
  // the argument slot, even if multiple arguments hold the same value.
  std::optional<size_t> aliased_argument = std::nullopt;
};

struct OperationEffects {
  std::vector<SlotEffects> slots;
  std::optional<PipeType> pipe;
  // Explicit names an ordering operation. Its scope, pipes and event ID
  // remain on the original IR. It does not imply a full completion fence.
  Ordering ordering = Ordering::Unknown;
  bool may_have_unlisted_effects = true;
  // The whole-allocation projection still uses the original registry classification.
  ExecutionMemoryAccessEvidence evidence = ExecutionMemoryAccessEvidence::Unknown;
};

struct StructuredPath {
  size_t id = 0;
  bool in_loop = false;

  bool operator==(const StructuredPath& other) const { return id == other.id; }

  bool operator!=(const StructuredPath& other) const { return !(*this == other); }

  bool operator<(const StructuredPath& other) const { return id < other.id; }
};

struct OperationSite {
  ExprPtr operation;  // Keep the original Call or Submit, including scalar inputs and dependencies.
  VarPtr result;
  size_t global_order;
  StructuredPath path;
  OperationEffects effects;
};

std::vector<OperationSite> CollectOperationSites(const FunctionPtr& func, const backend::Backend& backend);

}  // namespace ir::dsa_adapter
}  // namespace pypto

#endif  // PYPTO_SRC_IR_TRANSFORMS_DSA_OPERATION_EFFECTS_H_
