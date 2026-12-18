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

#include <algorithm>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/ir/memory_space.h"
#include "pypto/ir/transforms/auto_layout/model.h"
#include "src/ir/transforms/auto_layout/extraction_internal.h"

namespace pypto {
namespace ir {
namespace auto_layout {

namespace {

bool HasLayout(const ValueNode& value, const LayoutSpec& layout) {
  return std::find(value.admissible_layouts.begin(), value.admissible_layouts.end(), layout) !=
         value.admissible_layouts.end();
}

bool CanUseHandoffConversion(const LayoutProblemInstance& instance, const OperatorConfig& config, size_t slot,
                             const ValueNode& value) {
  return config.vec_to_mat_source == slot &&
         instance.cost_model.GetVecConversionStorage(value, value.current_layout, config.input_layouts[slot])
             .has_value();
}

bool IsConfigInputRepresentable(const LayoutProblemInstance& instance, const OperatorConfig& config,
                                size_t slot, const ValueNode* value) {
  return value && (HasLayout(*value, config.input_layouts[slot]) ||
                   CanUseHandoffConversion(instance, config, slot, *value));
}

}  // namespace

bool detail::IsConfigRepresentable(const LayoutProblemInstance& instance, const OperationNode& op,
                                   const OperatorConfig& config, const ValueNode& output) {
  if (config.input_layouts.size() != op.inputs.size() || !HasLayout(output, config.output_layout)) {
    return false;
  }
  for (size_t slot = 0; slot < op.inputs.size(); ++slot) {
    if (!IsConfigInputRepresentable(instance, config, slot, instance.FindValue(op.inputs[slot]))) {
      return false;
    }
  }
  return true;
}

namespace {

// Maintain per-operand support counts. Removing a layout visits only the
// configs that require it, and retiring a config visits each of its slots once.
// Repeated uses of the same value remain separate incidences. The total work
// is proportional to the candidate/slot incidences and original value domains.
class LayoutSupportPruner {
 public:
  explicit LayoutSupportPruner(LayoutProblemInstance& instance) : instance_(instance) {
    values_.reserve(instance.values.size());
    for (const auto& name : instance.value_order) {
      auto& value = instance.values.at(name);
      ValueState state{value, {}, {}, value.admissible_layouts.size()};
      state.layouts.resize(value.admissible_layouts.size());
      for (size_t i = 0; i < value.admissible_layouts.size(); ++i) {
        state.indices.try_emplace(value.admissible_layouts[i], i);
      }
      values_.emplace(name, std::move(state));
    }
    operations_.resize(instance.operations.size());
    for (size_t i = 0; i < operations_.size(); ++i) IndexOperation(i);
  }

  detail::LayoutPruningWork Run(const std::unordered_set<std::string>& nz_ineligible,
                                const std::unordered_set<std::string>& dn_ineligible,
                                const std::unordered_set<std::string>& reshaped) {
    for (const auto& name : instance_.value_order) {
      auto& state = values_.at(name);
      const auto& value = state.value;
      for (const auto& [layout, index] : state.indices) {
        auto& entry = state.layouts[index];
        if (value.memory_space == MemorySpace::Vec && layout == LayoutSpec::FractalNZ()) {
          entry.check_support = true;
        } else if (value.memory_space == MemorySpace::DDR && state.layouts.size() > 1 &&
                   layout != value.current_layout) {
          entry.check_support =
              layout == LayoutSpec::NZ() || layout == LayoutSpec::ND() || layout == LayoutSpec::DN();
          const bool excluded =
              (layout == LayoutSpec::NZ() && (nz_ineligible.count(name) || reshaped.count(name))) ||
              (layout == LayoutSpec::DN() && (dn_ineligible.count(name) || reshaped.count(name))) ||
              ((layout == LayoutSpec::ND() || layout == LayoutSpec::DN()) && !state.incidences);
          if (excluded) QueueRemoval(state, index);
        }
        if (entry.check_support && entry.unsupported_slots) QueueRemoval(state, index);
      }
    }
    while (!gm_removals_.empty() || !dirty_ops_.empty() || !vec_removals_.empty()) {
      RemoveLayouts(gm_removals_);
      for (const auto index : dirty_ops_) DropInvalidCandidates(index);
      dirty_ops_.clear();
      RemoveLayouts(vec_removals_);
    }
    for (auto& [_, state] : values_) {
      if (state.remaining == state.layouts.size()) continue;
      std::vector<LayoutSpec> retained;
      for (size_t i = 0; i < state.layouts.size(); ++i) {
        if (!state.layouts[i].removed) retained.push_back(std::move(state.value.admissible_layouts[i]));
      }
      if (retained.empty()) retained.push_back(state.value.current_layout);
      state.value.admissible_layouts = std::move(retained);
    }
    for (size_t i = 0; i < operations_.size(); ++i) {
      auto& configs = instance_.operations[i].configs;
      const auto& candidates = operations_[i].candidates;
      auto retained = configs.begin();
      for (size_t k = 0; k < candidates.size(); ++k) {
        if (candidates[k].retained) {
          if (retained != configs.begin() + static_cast<std::ptrdiff_t>(k)) {
            *retained = std::move(configs[k]);
          }
          ++retained;
        }
      }
      configs.erase(retained, configs.end());
    }
    return work_;
  }

 private:
  struct CandidateRef {
    size_t operation;
    size_t config;
  };

  struct LayoutState {
    std::vector<CandidateRef> required_by;
    size_t unsupported_slots = 0;
    bool check_support = false;
    bool queued = false;
    bool removed = false;
  };

  struct ValueState {
    ValueNode& value;
    std::unordered_map<LayoutSpec, size_t, LayoutSpecHash> indices;
    std::vector<LayoutState> layouts;
    size_t remaining;
    size_t incidences = 0;
  };

  struct SlotState {
    ValueState* value;
    std::vector<size_t> supports;
  };

  struct CandidateState {
    bool representable = true;
    bool retained = true;
  };

  struct OperationState {
    std::vector<SlotState> slots;
    std::vector<CandidateState> candidates;
    std::vector<size_t> invalid;
    size_t viable = 0;
    bool queued = false;
  };

  using LayoutRef = std::pair<ValueState*, size_t>;

  void IndexOperation(size_t index) {
    const auto& op = instance_.operations[index];
    auto& state = operations_[index];
    auto add_slot = [&](const std::string& name) {
      auto found = values_.find(name);
      if (found == values_.end()) {
        state.slots.push_back({nullptr, {}});
      } else {
        auto& value = found->second;
        ++value.incidences;
        state.slots.push_back({&value, std::vector<size_t>(value.layouts.size())});
      }
    };
    for (const auto& input : op.inputs) add_slot(input);
    add_slot(op.output);
    state.candidates.resize(op.configs.size());
    state.viable = op.configs.size();
    for (size_t k = 0; k < op.configs.size(); ++k) {
      ++work_.candidate_checks;
      const auto& cfg = op.configs[k];
      const auto* output = instance_.FindValue(op.output);
      if (!output || !detail::IsConfigRepresentable(instance_, op, cfg, *output)) RejectCandidate(index, k);
      if (cfg.input_layouts.size() != op.inputs.size()) continue;
      for (size_t slot = 0; slot < state.slots.size(); ++slot) {
        ++work_.candidate_slots;
        auto& incidence = state.slots[slot];
        if (!incidence.value) continue;
        const bool is_output = slot == op.inputs.size();
        const auto& demanded = is_output ? cfg.output_layout : cfg.input_layouts[slot];
        auto layout = incidence.value->indices.find(demanded);
        if (layout == incidence.value->indices.end()) continue;
        ++incidence.supports[layout->second];
        if (is_output || !CanUseHandoffConversion(instance_, cfg, slot, incidence.value->value)) {
          incidence.value->layouts[layout->second].required_by.push_back({index, k});
        }
      }
    }
    for (auto& incidence : state.slots) {
      for (size_t i = 0; i < incidence.supports.size(); ++i) {
        if (!incidence.supports[i]) ++incidence.value->layouts[i].unsupported_slots;
      }
    }
  }

  void RejectCandidate(size_t operation, size_t config) {
    auto& state = operations_[operation];
    auto& candidate = state.candidates[config];
    if (!candidate.representable) return;
    candidate.representable = false;
    ++work_.invalidations;
    --state.viable;
    state.invalid.push_back(config);
    if (!state.queued) {
      state.queued = true;
      dirty_ops_.push_back(operation);
    }
  }

  void DropInvalidCandidates(size_t index) {
    auto& state = operations_[index];
    state.queued = false;
    if (!state.viable) return;  // Keep the previous catalog for sanitation.
    const auto& op = instance_.operations[index];
    for (const size_t k : state.invalid) {
      state.candidates[k].retained = false;
      const auto& cfg = op.configs[k];
      if (cfg.input_layouts.size() != op.inputs.size()) continue;
      for (size_t slot = 0; slot < state.slots.size(); ++slot) {
        ++work_.retired_candidate_slots;
        auto& incidence = state.slots[slot];
        if (!incidence.value) continue;
        const auto& demanded = slot == op.inputs.size() ? cfg.output_layout : cfg.input_layouts[slot];
        auto layout = incidence.value->indices.find(demanded);
        if (layout == incidence.value->indices.end()) continue;
        if (--incidence.supports[layout->second] != 0) continue;
        auto& entry = incidence.value->layouts[layout->second];
        ++entry.unsupported_slots;
        if (entry.check_support) QueueRemoval(*incidence.value, layout->second);
      }
    }
    state.invalid.clear();
  }

  void QueueRemoval(ValueState& value, size_t layout) {
    auto& entry = value.layouts[layout];
    if (entry.queued) return;
    entry.queued = true;
    auto& work = value.value.memory_space == MemorySpace::DDR ? gm_removals_ : vec_removals_;
    work.emplace_back(&value, layout);
  }

  void RemoveLayouts(std::vector<LayoutRef>& work) {
    for (const auto& [value, index] : work) {
      auto& entry = value->layouts[index];
      if (value->remaining == 1 && value->value.admissible_layouts[index] == value->value.current_layout)
        continue;
      entry.removed = true;
      --value->remaining;
      for (const auto& reference : entry.required_by) {
        ++work_.invalidated_layout_edges;
        RejectCandidate(reference.operation, reference.config);
      }
    }
    work.clear();
  }

  LayoutProblemInstance& instance_;
  std::unordered_map<std::string, ValueState> values_;
  std::vector<OperationState> operations_;
  std::vector<LayoutRef> gm_removals_;
  std::vector<LayoutRef> vec_removals_;
  std::vector<size_t> dirty_ops_;
  detail::LayoutPruningWork work_;
};

}  // namespace

detail::LayoutPruningWork detail::PruneLayoutSupport(LayoutProblemInstance& instance,
                                                     const std::unordered_set<std::string>& nz_ineligible,
                                                     const std::unordered_set<std::string>& dn_ineligible,
                                                     const std::unordered_set<std::string>& reshaped) {
  return LayoutSupportPruner(instance).Run(nz_ineligible, dn_ineligible, reshaped);
}

}  // namespace auto_layout
}  // namespace ir
}  // namespace pypto
