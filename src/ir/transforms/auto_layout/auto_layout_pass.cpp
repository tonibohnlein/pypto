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

#include "src/ir/transforms/auto_layout/auto_layout_pass.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/layout_implementation.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "src/ir/transforms/auto_layout/materialize.h"

namespace pypto::ir::pass {
namespace {

using namespace auto_layout;

std::optional<RegionId> FailedAllocationRoot(const LayoutAnalysis& graph,
                                             const LayoutMemoryConstraints& constraints,
                                             const LayoutPreflightFailure& failure) {
  if (!failure.lowered) return std::nullopt;
  const auto failed = failure.lowered->GetFunction(failure.allocation.function);
  if (!failed || failed->name_ != failure.allocation.function || !IsInCoreType(failed->func_type_)) {
    return std::nullopt;
  }

  std::optional<RegionId> owner;
  for (RegionId root = 0; root < graph.regions.size(); ++root) {
    const auto& original = graph.regions[root];
    if (original.enclosing_site) continue;
    const auto lowered = failure.lowered->GetFunction(original.function->name_);
    if (!lowered || lowered->name_ != original.function->name_) continue;
    if (lowered != failed) {
      if (lowered->func_type_ != FunctionType::Group) continue;
      const auto calls = CollectInnerCalls(lowered, failure.lowered);
      if (std::none_of(calls.begin(), calls.end(),
                       [&](const auto& call) { return call.inner_callee == failed; })) {
        continue;
      }
    }
    // A preexisting Group can absorb a mixed split. Its identity does not
    // prove which original kernel owns the allocation.
    if (owner || !constraints.independent_roots[root]) return std::nullopt;
    owner = root;
  }
  return owner;
}

void ExcludePhysicalOverflow(Problem& restricted, const Exclusion& owner, const Assignment& choices) {
  if (const auto* op = std::get_if<OpId>(&owner)) {
    restricted.operations[*op].choices[choices[*op]].incompatible = true;
  } else {
    const auto [value, source, target] = std::get<Conversion>(owner);
    auto& numeric = restricted.values[value];
    if (numeric.forbidden_targets.empty()) numeric.forbidden_targets.resize(numeric.boundary_counts.size());
    numeric.forbidden_targets[source] |= uint64_t{1} << target;
  }
}

void RestoreOrdinaryChoices(const LayoutInstance& instance, const LayoutMemoryConstraints& constraints,
                            const std::vector<bool>& restore, Assignment& choices) {
  const auto& graph = instance.Analysis();
  for (OpId op = 0; op < instance.Sites().size(); ++op) {
    const auto root = constraints.roots[graph.sites[instance.Sites()[op].site].region];
    if (restore[root]) choices[op] = (*instance.Baseline())[op];
  }
}

std::optional<std::vector<bool>> ReaderFailureRoots(const LayoutInstance& instance,
                                                    const LayoutMemoryConstraints& constraints,
                                                    const SelectedPlan& plan,
                                                    const std::vector<SiteId>& rejected) {
  const auto& graph = instance.Analysis();
  std::vector<bool> changed(graph.regions.size());
  for (OpId op = 0; op < instance.Sites().size(); ++op) {
    if (plan.choices[op] != (*instance.Baseline())[op]) {
      changed[constraints.roots[graph.sites[instance.Sites()[op].site].region]] = true;
    }
  }
  for (const auto& copy : plan.copies) {
    if (instance.IsOrdinaryCopy(copy)) continue;
    const auto site = instance.CopyPlacementFor(copy.binding).placement.after;
    changed[constraints.roots[graph.sites[site].region]] = true;
  }
  std::vector<bool> roots(graph.regions.size());
  for (const auto site : rejected) {
    if (site >= graph.sites.size()) return std::nullopt;
    const auto root = constraints.roots[graph.sites[site].region];
    if (!changed[root] || !constraints.independent_roots[root]) return std::nullopt;
    roots[root] = true;
  }
  return roots;
}

struct Candidate {
  SelectedPlan plan;
  ProgramPtr program;
};

// Reader recovery restores the participating original domains once, before
// physical preflight. It adds assignment restrictions without removing any
// of their capacity checks or spending an additional solve.
std::optional<Candidate> BuildCandidate(const LayoutInstance& instance, const backend::Backend& backend,
                                        LayoutMemoryConstraints& constraints, Assignment choices,
                                        std::optional<std::vector<bool>>& reader_roots) {
  auto plan = instance.Resolve(choices);
  if (!CheckLayoutAssignment(instance, plan, constraints)) return std::nullopt;
  std::vector<SiteId> rejected;
  auto replacement = MaterializeLayout(instance, plan, backend, &rejected, &constraints.limits);
  if (replacement) return Candidate{std::move(plan), *replacement};
  if (rejected.empty() || reader_roots) return std::nullopt;
  reader_roots = ReaderFailureRoots(instance, constraints, plan, rejected);
  if (!reader_roots) return std::nullopt;
  RestoreOrdinaryChoices(instance, constraints, *reader_roots, choices);
  if (choices == *instance.Baseline()) return std::nullopt;
  constraints.RestrictToOrdinaryRoots(instance, *reader_roots);
  plan = instance.Resolve(choices);
  if (!CheckLayoutAssignment(instance, plan, constraints)) return std::nullopt;
  replacement = MaterializeLayout(instance, plan, backend, &rejected, &constraints.limits);
  if (!replacement) return std::nullopt;
  return Candidate{std::move(plan), *replacement};
}

}  // namespace

Pass AutoLayoutWithPreflight(const backend::Backend* pipeline_backend, LayoutPreflight preflight) {
  return CreateProgramPass(
      [pipeline_backend, preflight = std::move(preflight)](const ProgramPtr& program) -> ProgramPtr {
        const auto* context = PassContext::Current();
        const auto* target = context ? context->TryGetBackend() : nullptr;
        if (!target) target = pipeline_backend;
        if (!target && backend::BackendConfig::IsConfigured()) target = PassContext::CurrentBackend();
        if (!target || !target->GetExtension<backend::LayoutImplementation>()) return program;

        const auto instance = auto_layout::BuildLayoutInstance(auto_layout::AnalyzeLayout(program), *target);
        const auto& ordinary = instance.Baseline();
        const auto& operations = instance.Numeric().operations;
        if (!ordinary || std::none_of(operations.begin(), operations.end(),
                                      [](const auto& op) { return op.choices.size() > 1; })) {
          return program;
        }
        auto constraints = BuildLayoutMemoryConstraints(instance, *target);
        LayoutSolverConfig config;
        const auto selection = SolveLayout(instance, constraints.Numeric(instance), constraints, config);
        if (!selection.Feasible() || selection.choices == *ordinary) return program;

        std::optional<std::vector<bool>> reader_roots;
        const auto first = BuildCandidate(instance, *target, constraints, selection.choices, reader_roots);
        if (!first) return program;
        if (!preflight) return first->program;
        const auto failure = preflight(first->program);
        if (!failure) return first->program;

        const auto& graph = instance.Analysis();
        const auto root = FailedAllocationRoot(graph, constraints, *failure);
        if (!root) return program;
        auto second_root = *root;
        config.max_evaluations -= selection.stats.evaluated_moves;
        if (config.max_evaluations > 0) {
          const auto owner =
              instance.UniqueChangedStorageOwner(first->plan, *root, failure->allocation.space);
          if (owner) {
            auto restricted = constraints.Numeric(instance);
            ExcludePhysicalOverflow(restricted, *owner, first->plan.choices);
            const auto retry = SolveLayout(instance, restricted, constraints, config);
            if (retry.Feasible() && retry.choices != *ordinary && retry.choices != first->plan.choices) {
              const auto alternative =
                  BuildCandidate(instance, *target, constraints, retry.choices, reader_roots);
              if (!alternative) return program;
              if (alternative->plan.choices != first->plan.choices) {
                const auto retry_failure = preflight(alternative->program);
                if (!retry_failure) return alternative->program;
                const auto retry_root = FailedAllocationRoot(graph, constraints, *retry_failure);
                if (!retry_root) return program;
                second_root = *retry_root;
              }
            }
          }
        }

        // Reuse the first verified plan outside the failed, independent
        // physical domains and preserve any reader recovery done on retry.
        auto restored = first->plan.choices;
        auto roots = reader_roots.value_or(std::vector<bool>(graph.regions.size()));
        roots[*root] = roots[second_root] = true;
        RestoreOrdinaryChoices(instance, constraints, roots, restored);
        if (restored == *ordinary || restored == first->plan.choices) return program;
        const auto localized =
            BuildCandidate(instance, *target, constraints, std::move(restored), reader_roots);
        if (!localized || preflight(localized->program)) return program;
        return localized->program;
      },
      "AutoLayout", kAutoLayoutProperties);
}

Pass AutoLayout(const backend::Backend* pipeline_backend) {
  return AutoLayoutWithPreflight(pipeline_backend, {});
}

}  // namespace pypto::ir::pass
