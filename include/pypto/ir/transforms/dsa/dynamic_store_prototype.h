// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

namespace pypto::ir::dsa_adapter {
// Optional checked fixture specialization. One [base, byte length] per GM formal;
// addresses are used only to establish disjoint storage for this experiment.
using GmRanges = std::vector<std::pair<uint64_t, uint64_t>>;
struct DynamicStoreReport {
  std::vector<RecognizedReusePenalty> added;
  std::map<std::string, size_t> decisions;
};
DynamicStoreReport AnalyzeDynamicStores(const ProgramPtr& program, const FunctionPtr& func,
                                        const AllocationPlan& plan, const backend::Backend& backend,
                                        const GmRanges& ranges,
                                        const std::vector<RecognizedReusePenalty>& existing);
ProgramPtr AllocateDynamicStoreForTesting(const ProgramPtr& program, const std::string& name,
                                          const GmRanges& ranges);
}  // namespace pypto::ir::dsa_adapter
