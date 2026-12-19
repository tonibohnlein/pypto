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

#ifndef PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_CAPACITY_H_
#define PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_CAPACITY_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <variant>
#include <vector>

#include "src/ir/transforms/auto_layout/problem.h"
#include "src/ir/transforms/auto_layout/solver.h"

namespace pypto::ir::auto_layout {

// A materialized copy is shared by every demand for the same destination.
struct Conversion {
  ValueId value;
  uint16_t source;
  uint16_t target;
};

// Repair can exclude either the selected choice at an operation or a copy.
using Exclusion = std::variant<OpId, Conversion>;

struct Allocation {
  size_t first;
  size_t last;  // Inclusive. Include alias uses and loop-carried lifetime extensions.
  uint64_t bytes;
  uint64_t scratch = 0;  // Temporary bytes shared by copies at the same insertion point.
  // Empty for fixed allocations, which are reserved before any optional copies.
  std::vector<Exclusion> owners;
};

struct MemoryRegion {
  uint64_t capacity;
  uint64_t mandatory = 0;
  std::vector<uint64_t> baseline;
  // One entry per physical allocation, in deterministic repair priority order.
  std::vector<Allocation> allocations;
};

struct CapacityReport {
  uint64_t peak = 0;
  SolveError error = SolveError::None;
  std::vector<Exclusion> conflicts;
};

[[nodiscard]] CapacityReport CheckCapacity(const MemoryRegion& region);

// The adapter resolves conditional lifetimes only for legal assignments in original
// choice IDs. It owns placement and alias proofs. No IR enters the search.
using PlanMemory = std::function<std::vector<MemoryRegion>(const Assignment&)>;

/// Repair preserves the selected algorithm and shares its evaluation budget.
/// Strict DP reports limit failures even during retries. A feasible initial
/// assignment can improve a repair. The declared assignment is a last resort.
/// Bounded exclusions do not prove global capacity-constrained optimality.
[[nodiscard]] LayoutSolverResult SolveWithCapacity(const Problem& problem, const PlanMemory& plan,
                                                   const LayoutSolverConfig& config = {},
                                                   Algorithm algorithm = Algorithm::Auto,
                                                   const std::optional<Assignment>& initial = std::nullopt,
                                                   const std::optional<Assignment>& declared = std::nullopt);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_CAPACITY_H_
