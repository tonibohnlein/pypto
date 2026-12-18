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
#ifndef SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_CONTRACTS_H_
#define SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_CONTRACTS_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"
#include "src/ir/transforms/dsa/reuse_access_facts.h"
#include "src/ir/transforms/dsa/reuse_control_flow.h"
#include "src/ir/transforms/dsa/reuse_execution_order.h"

namespace pypto::ir::dsa_adapter::reuse_access {

/// Portable memory classes used to identify an access route. L0A/L0B/L0C stay
/// separate physical arenas; they are merged only in this taxonomy.
enum class MemoryClass : uint8_t {
  External,
  Ub,
  L1,
  L0,
  Scalar,
};

constexpr size_t kNoAccessRecord = std::numeric_limits<size_t>::max();

constexpr size_t kDirectionalAccessLimit = 32;
// Bound production MAT issue effects, carried roots and combined transitions.
constexpr size_t kMatDiscoveryLimit = 64;
constexpr size_t kDirectionalControlDepthLimit = 16;

struct AccessRoute {
  MemoryClass source = MemoryClass::Scalar;
  MemoryClass destination = MemoryClass::Scalar;
  AccessResource resource = AccessResource::ScalarAccess;
};

struct AccessEndpoint {
  /// Ordering-index node of the hosting statement.
  size_t node = 0;
  const Stmt* statement = nullptr;
  size_t global_order = 0;
  AccessRoute route;
  MemorySpace memory_space = MemorySpace::ScalarLocal;
  AccessKind access_kind = AccessKind::Read;
  std::vector<BranchChoice> branch_path;
  size_t preceding_early_exits = 0;
  std::vector<size_t> loop_stack;
  uint64_t byte_offset = 0;
  uint64_t byte_size = 0;
  bool range_known = false;
  bool full_allocation = false;
  size_t record = kNoAccessRecord;
  // Node, expression and phase are already stored above; retain just the
  // operand coordinates here so frontiers do not duplicate the full site.
  size_t operand_index = 0;
  OperandPosition operand_position = OperandPosition::Argument;
  [[nodiscard]] Site GetSite() const {
    return {node, global_order, operand_position, operand_index, access_kind};
  }
  void SetSite(const Site& site) {
    operand_position = site.position;
    operand_index = site.operand;
  }
  bool proved_explicit_store = false;
  bool proved_whole_load = false;
  bool exact_operand_role_access = false;
  bool whole_matrix_operand = false;
};

// Logical MAD mode is separate from physical accumulator coverage.
enum class AccumulatorMode { Initialize, Accumulate, Conditional, Mixed, Unknown, None };

const char* ResourceName(AccessResource resource);

const char* ExplicitStoreStatusName(ExplicitStoreStatus status);

std::optional<MemorySpace> GetMemorySpace(const VarPtr& var);

bool SameAllocation(const VarPtr& first, const VarPtr& second);

ArgEffect GetArgumentEffect(const CallPtr& call, size_t argument_index);

bool ResultWriteIsRepresentedByArgument(const VarPtr& result, const std::vector<VarPtr>& arguments);

std::optional<AccessRoute> ClassifyOperationRoute(const CallPtr& call, const std::vector<VarPtr>& results);

const char* AccumulatorModeName(AccumulatorMode mode);

std::optional<AccumulatorMode> GetAccumulatorMode(const CallPtr& call, const char* position, size_t index,
                                                  bool write);

std::pair<CallPtr, VarPtr> GetStatementCall(const Stmt* statement);

bool IsAllPipeBarrier(const CallPtr& call);

bool IsManualSync(const CallPtr& call);

}  // namespace pypto::ir::dsa_adapter::reuse_access
#endif  // SRC_IR_TRANSFORMS_DSA_REUSE_ACCESS_CONTRACTS_H_
