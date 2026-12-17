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

#ifndef PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_OPTIONS_H_
#define PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_OPTIONS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>

#include "pypto/ir/transforms/auto_layout/model.h"
#include "pypto/ir/transforms/passes.h"

namespace pypto::ir::pass {

/**
 * @brief Options for the native C++ AutoLayout compiler pass
 */
struct AutoLayoutOptions {
  auto_layout::LayoutCostModel cost_model;
  auto_layout::CustomConversionCostMap custom_conversion_costs;
  std::unordered_set<std::string> reusable_tensors;
  std::string solver = "auto";
  int64_t max_treewidth = 8;
  std::string name = "AutoLayout";
  bool fail_on_writeback_issues = false;
  std::optional<int64_t> host_world_size;
  // Only for callers able to supply every eligible input in its selected layout.
  bool allow_external_input_relayout = false;
  bool reselect_internal_layouts = false;
  // Read-only entry inputs whose loader can supply dense ND or packed NZ bytes.
  std::unordered_set<std::string> nz_inputs;
};

}  // namespace pypto::ir::pass

#endif  // PYPTO_IR_TRANSFORMS_AUTO_LAYOUT_OPTIONS_H_
