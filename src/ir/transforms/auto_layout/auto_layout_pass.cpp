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
#include "pypto/ir/verifier/property_verifier_registry.h"
#include "src/ir/transforms/auto_layout/materialize.h"

namespace pypto::ir::pass {
namespace {

using namespace auto_layout;

std::optional<Exclusion> FailedStorageOwner(const LayoutInstance& instance, const SelectedPlan& plan,
                                            const AllocationCapacityFailure& failure) {
  const auto& graph = instance.Analysis();
  std::optional<RegionId> domain;
  for (RegionId id = 0; id < graph.regions.size(); ++id) {
    const auto& region = graph.regions[id];
    if (region.enclosing_site || region.function->name_ != failure.function) continue;
    if (domain) return std::nullopt;
    domain = id;
  }
  // An exact name confines attribution to its original domain. Mixed lowering
  // may rename the failing function, so an unmatched name permits a single
  // trial only if one changed owner accounts for the reported memory space.
  return instance.UniqueChangedStorageOwner(plan, domain, failure.space);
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

std::optional<ProgramPtr> BuildVerifiedCandidate(const LayoutInstance& instance, const SelectedPlan& plan,
                                                 const backend::Backend& backend) {
  const auto replacement = MaterializeLayout(instance, plan, backend);
  if (!replacement) return std::nullopt;

  // Physical feasibility and rebuilt SSA invariants are separate checks.
  const auto diagnostics =
      PropertyVerifierRegistry::GetInstance().VerifyProperties(kAutoLayoutProperties.produced, *replacement);
  if (std::any_of(diagnostics.begin(), diagnostics.end(),
                  [](const auto& diagnostic) { return diagnostic.severity == DiagnosticSeverity::Error; })) {
    return std::nullopt;
  }
  return replacement;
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
        const auto constraints = BuildLayoutMemoryConstraints(instance, *target);
        LayoutSolverConfig config;
        const auto selection = SolveLayout(instance, constraints.Numeric(instance), constraints, config);
        if (!selection.Feasible() || selection.choices == *ordinary) return program;

        const auto plan = instance.Resolve(selection.choices);
        const auto replacement = BuildVerifiedCandidate(instance, plan, *target);
        if (!replacement) return program;
        if (!preflight) return *replacement;
        const auto failure = preflight(*replacement);
        if (!failure) return *replacement;

        // Keep the original IDs and declared assignment. An ambiguous failure
        // provides no constraint we can add safely, so use the original IR.
        config.max_evaluations -= selection.stats.evaluated_moves;
        if (config.max_evaluations <= 0) return program;
        const auto owner = FailedStorageOwner(instance, plan, *failure);
        if (!owner) return program;
        auto restricted = constraints.Numeric(instance);
        ExcludePhysicalOverflow(restricted, *owner, selection.choices);
        const auto retry = SolveLayout(instance, restricted, constraints, config);
        if (!retry.Feasible() || retry.choices == *ordinary || retry.choices == selection.choices) {
          return program;
        }
        const auto alternative = BuildVerifiedCandidate(instance, instance.Resolve(retry.choices), *target);
        if (!alternative || preflight(*alternative)) return program;
        return *alternative;
      },
      "AutoLayout", kAutoLayoutProperties);
}

Pass AutoLayout(const backend::Backend* pipeline_backend) {
  return AutoLayoutWithPreflight(pipeline_backend, {});
}

}  // namespace pypto::ir::pass
