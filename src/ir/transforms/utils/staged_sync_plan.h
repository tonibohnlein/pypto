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

#ifndef SRC_IR_TRANSFORMS_UTILS_STAGED_SYNC_PLAN_H_
#define SRC_IR_TRANSFORMS_UTILS_STAGED_SYNC_PLAN_H_

#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "pypto/ir/function.h"

namespace pypto::ir::sync {

inline constexpr char kConservativePrefixPolicy[] = "conservative_prefix";
inline constexpr char kExactCompactPolicy[] = "exact_compact";
inline constexpr char kExactFiniteVecPolicy[] = "exact_finite_vec";
inline constexpr char kExactLocalChainPolicy[] = "exact_local_chain";
inline constexpr char kExactStructuredChainPolicy[] = "exact_structured_chain";
inline constexpr char kRegionSequencePolicy[] = "regional_sequence";

// The invocation option controls which alternatives insertion may attempt.
// The separate staged analysis tag records which construction was selected.
enum class AutoSyncPolicy { Exact, ConservativePrefix };

inline std::optional<AutoSyncPolicy> ParseAutoSyncPolicy(std::string_view name) {
  if (name == "exact") {
    return AutoSyncPolicy::Exact;
  }
  if (name == kConservativePrefixPolicy) {
    return AutoSyncPolicy::ConservativePrefix;
  }
  return std::nullopt;
}

enum class StagedSyncAnalysis {
  Absent,
  Unrecognized,
  ConservativePrefix,
  ExactCompact,
  ExactLocalChain,
  ExactStructuredChain,
  ExactFiniteVec,
  RegionalSequence,
};

// Decoded transport for staged and fused token binding. A tag only selects a
// candidate parser or recurrence check. Proof and placement come from the
// current token graph, the registered target, and the invocation evidence.
struct StagedSyncPlan {
  StagedSyncAnalysis analysis = StagedSyncAnalysis::Absent;

  bool HasAnalysisTag() const { return analysis != StagedSyncAnalysis::Absent; }

  bool PrefersClosedPrefix() const {
    return analysis == StagedSyncAnalysis::ConservativePrefix ||
           analysis == StagedSyncAnalysis::ExactLocalChain ||
           analysis == StagedSyncAnalysis::ExactStructuredChain ||
           analysis == StagedSyncAnalysis::ExactFiniteVec;
  }
};

inline StagedSyncPlan DecodeStagedSyncPlan(const FunctionPtr& owner) {
  if (!owner->HasAttr(kAttrAutosyncAnalysisPolicy)) {
    return {};
  }
  constexpr std::pair<std::string_view, StagedSyncAnalysis> names[] = {
      {kConservativePrefixPolicy, StagedSyncAnalysis::ConservativePrefix},
      {kExactCompactPolicy, StagedSyncAnalysis::ExactCompact},
      {kExactLocalChainPolicy, StagedSyncAnalysis::ExactLocalChain},
      {kExactStructuredChainPolicy, StagedSyncAnalysis::ExactStructuredChain},
      {kExactFiniteVecPolicy, StagedSyncAnalysis::ExactFiniteVec},
      {kRegionSequencePolicy, StagedSyncAnalysis::RegionalSequence},
  };
  const auto name = owner->GetAttr<std::string>(kAttrAutosyncAnalysisPolicy);
  for (const auto& [wire, analysis] : names) {
    if (name == wire) {
      return {analysis};
    }
  }
  // Unrecognized report tags have always used syntax-directed lowering.
  // Preserve their presence for the staged caller-evidence collection path.
  return {StagedSyncAnalysis::Unrecognized};
}

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_STAGED_SYNC_PLAN_H_
