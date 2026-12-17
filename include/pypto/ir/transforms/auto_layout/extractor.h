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

#ifndef PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_EXTRACTOR_H_
#define PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_EXTRACTOR_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/expr.h"
#include "pypto/ir/program.h"
#include "pypto/ir/transforms/auto_layout/model.h"
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {
namespace auto_layout {

/// Call-site and static invocation multiplicity metadata gathered from Orchestration functions.
struct OrchCallAnalysis {
  using GmNames = std::unordered_map<const Var*, std::string>;

  struct CallSite {
    std::vector<std::optional<std::string>> arg_names;
    int64_t multiplicity = 1;
    GmNames gm_names;
    std::vector<const Expr*> calls;
  };

  std::unordered_map<std::string, int64_t> call_counts;
  std::unordered_map<std::string, std::vector<std::optional<std::string>>> call_arg_names;
  std::unordered_map<std::string, std::vector<CallSite>> call_sites;
  std::unordered_map<std::string, size_t> call_order;
  /// Non-InCore functions in topological order, including those with no caller.
  std::vector<std::string> caller_first_order;
  std::map<std::pair<std::string, size_t>, int64_t> param_steps;
  std::unordered_set<std::string> reshaped_names;
  std::unordered_set<std::string> nz_ineligible_names;
  std::unordered_set<std::string> dn_ineligible_names;
  std::unordered_set<std::string> internal_buffers;
  std::unordered_set<std::string> external_outputs;
  // A caller's In parameter can still be supplied to an Out or InOut formal.
  // Track writes separately so named input permissions never change its representation.
  std::unordered_set<std::string> written_storage;
  std::unordered_map<std::string, std::string> nz_restrictions;
  std::unordered_set<std::string> unknown_rank_counts;
  // Distinct device/whole-matrix projections, or an upper bound if dynamic.
  std::unordered_map<std::string, double> projected_dispatches;
  // Unpinned dispatches proven to forward a whole rank-2 input to the sole
  // worker, keyed by that input's public storage root.
  std::unordered_map<std::string, std::vector<const Expr*>> unpinned_host_matrix_dispatches;
  GmNames gm_names;
};

/// Analyze Orchestration functions in `program` for static call multiplicities and GM aliases.
OrchCallAnalysis AnalyzeOrchestration(const ProgramPtr& program);

/// Return the effective on-chip `LayoutSpec` of a post-`InferTileMemorySpace` `TileType`.
LayoutSpec EffectiveTileLayout(const TileTypePtr& tile_type);

/// Extract a `LayoutProblemInstance` from a post-`InferTileMemorySpace` `Program`.
LayoutProblemInstance ExtractLayoutInstance(const ProgramPtr& program, const LayoutCostModel& cost_model = {},
                                            const std::unordered_set<std::string>& reusable_tensors = {},
                                            const std::unordered_set<std::string>& nz_inputs = {});

}  // namespace auto_layout
}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_EXTRACTOR_H_
