// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "caller_gm_disjointness.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

namespace pypto::ir::dsa_adapter {
using DynamicStoreDecisions = std::map<std::string, size_t>;
std::vector<RecognizedReusePenalty> RecognizeDynamicStores(
    const FunctionPtr& func, CallerGmDisjointness& caller, const AllocationPlan& plan,
    const std::vector<RecognizedReusePenalty>& existing, DynamicStoreDecisions* decisions = nullptr,
    ReuseRecognitionWork* work = nullptr);
std::vector<RecognizedReusePenalty> RecognizeWithCaller(const FunctionPtr& func, const AllocationPlan& plan,
                                                        const backend::Backend& backend,
                                                        ReuseEnumeration enumeration,
                                                        CallerGmDisjointness& caller,
                                                        ReuseRecognitionWork* work = nullptr);
}  // namespace pypto::ir::dsa_adapter
