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

#ifndef SRC_IR_TRANSFORMS_AUTO_LAYOUT_INPUT_USE_H_
#define SRC_IR_TRANSFORMS_AUTO_LAYOUT_INPUT_USE_H_

#include <cstddef>
#include <optional>
#include <vector>

#include "pypto/core/error.h"
#include "pypto/ir/transforms/auto_layout/model.h"

namespace pypto::ir::auto_layout::detail {

struct InputUse {
  LayoutSpec demand;
  std::optional<LayoutSpec> required_source;
  std::optional<LayoutSpec> local_target;
};

// Populate operand uses once their backing and any adapter have been proved legal.
// Use one setter for the configuration so recording many private adapters stays linear.
class InputUseSetter {
 public:
  explicit InputUseSetter(OperatorConfig& config) : config_(config) {}

  void Set(size_t slot, const InputUse& use) {
    INTERNAL_CHECK(slot < config_.input_layouts.size()) << "Invalid input layout slot for " << config_.op_id;
    INTERNAL_CHECK(!config_.required_source_input ||
                   *config_.required_source_input < config_.input_layouts.size())
        << "Invalid required source slot for " << config_.op_id;
    const bool owns_requirement = config_.required_source_input == slot;
    if (use.required_source) {
      INTERNAL_CHECK(!config_.required_source_input || owns_requirement)
          << "Cannot require a second source slot for " << config_.op_id;
    } else {
      INTERNAL_CHECK(!owns_requirement) << "Cannot drop the source requirement for " << config_.op_id;
    }
    INTERNAL_CHECK(!use.local_target ||
                   (use.demand.IsTile() && use.local_target->IsTile() && use.demand != *use.local_target))
        << "Invalid private adapter layout for " << config_.op_id;

    if (private_slots_.empty() && !config_.local_vec_conversions.empty()) {
      private_slots_.resize(config_.input_layouts.size());
      for (const auto& [existing_slot, _] : config_.local_vec_conversions) {
        INTERNAL_CHECK(existing_slot < private_slots_.size() && !private_slots_[existing_slot])
            << "Invalid existing private adapter slot for " << config_.op_id;
        private_slots_[existing_slot] = true;
      }
    }
    INTERNAL_CHECK(private_slots_.empty() || !private_slots_[slot])
        << "Input slot already has a private adapter for " << config_.op_id;

    if (use.required_source) {
      // An existing implicit requirement follows the demand. Keep that encoding
      // only when the new demand still expresses the required physical source.
      if (!owns_requirement || config_.required_source_layout || use.demand != *use.required_source)
        config_.required_source_layout = use.required_source;
      config_.required_source_input = slot;
    }
    config_.input_layouts[slot] = use.demand;
    if (use.local_target) {
      config_.local_vec_conversions.emplace_back(slot, *use.local_target);
      if (!private_slots_.empty()) private_slots_[slot] = true;
    }
  }

 private:
  OperatorConfig& config_;
  std::vector<bool> private_slots_;
};

}  // namespace pypto::ir::auto_layout::detail

#endif  // SRC_IR_TRANSFORMS_AUTO_LAYOUT_INPUT_USE_H_
