// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "caller_gm_disjointness.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"
#include "reuse_penalty_policy.h"

namespace pypto::ir::dsa_adapter {
using DynamicStoreDecisions = std::map<std::string, size_t>;
void RecognizeDynamicStores(const FunctionPtr& func, CallerGmDisjointness& caller, const AllocationPlan& plan,
                            const reuse_access::AccessAnalysis& analysis,
                            reuse_access::ReusePenaltyPolicy& policy,
                            DynamicStoreDecisions* decisions = nullptr, ReuseRecognitionWork* work = nullptr);
std::vector<RecognizedReusePenalty> RecognizeWithCaller(const FunctionPtr& func, const AllocationPlan& plan,
                                                        const backend::Backend& backend,
                                                        ReuseEnumeration enumeration,
                                                        CallerGmDisjointness& caller,
                                                        ReuseRecognitionWork* work = nullptr);
}  // namespace pypto::ir::dsa_adapter
