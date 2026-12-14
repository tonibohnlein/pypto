// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

#include "pypto/ir/transforms/dsa/memref_dsa_adapter.h"

namespace pypto::ir::dsa_adapter {

// Refine a feasible A2/A3 Tile IR plan before MemRef writeback. All
// members of an allocation (including transpose views) follow its root.
void RefineMatPipelinePlacement(const FunctionPtr& func, const AllocationPlan& plan,
                                const PreparedProblem& prepared, const dsa::DsaProblem& problem,
                                dsa::DsaResult& result);

}  // namespace pypto::ir::dsa_adapter
