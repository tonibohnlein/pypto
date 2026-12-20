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

#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/layout_implementation.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/verifier/property_verifier_registry.h"
#include "src/ir/transforms/auto_layout/materialize.h"

namespace pypto::ir::pass {

Pass AutoLayout(const backend::Backend* pipeline_backend) {
  return CreateProgramPass(
      [pipeline_backend](const ProgramPtr& program) -> ProgramPtr {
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
        const auto selection = auto_layout::SolveLayout(instance, *target);
        if (!selection.Feasible() || selection.choices == *ordinary) return program;

        const auto plan = instance.Resolve(selection.choices);
        const auto replacement = auto_layout::MaterializeLayout(instance, plan, *target);
        if (!replacement) return program;

        // The selected physical plan and the rebuilt SSA program have
        // different invariants. Check the completed replacement while the
        // ordinary program is still available for atomic fallback.
        const auto diagnostics = PropertyVerifierRegistry::GetInstance().VerifyProperties(
            kAutoLayoutProperties.produced, *replacement);
        if (std::any_of(diagnostics.begin(), diagnostics.end(), [](const auto& diagnostic) {
              return diagnostic.severity == DiagnosticSeverity::Error;
            })) {
          return program;
        }
        return *replacement;
      },
      "AutoLayout", kAutoLayoutProperties);
}

}  // namespace pypto::ir::pass
