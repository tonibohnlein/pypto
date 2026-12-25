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

#ifndef PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_MATERIALIZE_H_
#define PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_MATERIALIZE_H_

#include <optional>
#include <vector>

#include "pypto/ir/program.h"
#include "src/ir/transforms/auto_layout/instance.h"

namespace pypto::ir::auto_layout {

/// Backend capacities for spaces whose ownership or temporary usage can
/// change from the ordinary assignment, keyed by function execution domain.
[[nodiscard]] std::vector<MemoryLimit> LayoutMemoryLimits(const LayoutInstance& instance,
                                                          const backend::Backend& backend);

struct LayoutMemoryConstraints {
  std::vector<MemoryLimit> limits;
  std::vector<bool> pinned_sites;
  std::optional<Problem> restricted;
  // Nested analysis regions map to their original allocation root.
  std::vector<RegionId> roots;
  std::vector<bool> independent_roots;

  [[nodiscard]] const Problem& Numeric(const LayoutInstance& instance) const {
    return restricted ? *restricted : instance.Numeric();
  }

  [[nodiscard]] bool RespectsPinnedDomains(const LayoutInstance& instance, const SelectedPlan& plan) const;
  /// Preserve ordinary work in these roots while retaining their memory limits.
  void RestrictToOrdinaryRoots(const LayoutInstance& instance, const std::vector<bool>& pinned_roots);
};

[[nodiscard]] LayoutMemoryConstraints BuildLayoutMemoryConstraints(const LayoutInstance& instance,
                                                                   const backend::Backend& backend);

/// Validate a resolved assignment without consuming any search evaluations.
[[nodiscard]] bool CheckLayoutAssignment(const LayoutInstance& instance, const SelectedPlan& plan,
                                         const LayoutMemoryConstraints& constraints);

[[nodiscard]] LayoutSolverResult SolveLayout(const LayoutInstance& instance, const backend::Backend& backend);

// Use the constraints' numeric problem, or further restrict it without changing the original IDs.
[[nodiscard]] LayoutSolverResult SolveLayout(const LayoutInstance& instance, const Problem& problem,
                                             const LayoutMemoryConstraints& constraints,
                                             LayoutSolverConfig config = {});

/// Rebuild the instance's snapshot from a capacity-validated selection.
/// An unbound action or inconsistent physical binding rejects the entire
/// replacement. Ordinary assignments return the original program. Pass the
/// checked limits to reuse their original external reservation evidence.
[[nodiscard]] std::optional<ProgramPtr> MaterializeLayout(const LayoutInstance& instance,
                                                          const SelectedPlan& plan,
                                                          const backend::Backend& backend,
                                                          std::vector<SiteId>* reader_rejections = nullptr,
                                                          const std::vector<MemoryLimit>* limits = nullptr);

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_SRC_IR_TRANSFORMS_AUTO_LAYOUT_MATERIALIZE_H_
