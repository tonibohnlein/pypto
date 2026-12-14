// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

#include <cstddef>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "reuse_access_analysis.h"

namespace pypto::ir::dsa_adapter {

struct SplitStoreHandoff {
  const Var* load_root;
  const Var* store_root;
  const Var* load_result;
  const Var* store_result;
  size_t crossed_loop;
};

// Inspect immediate staged bodies reached through the shared loop index.
std::vector<SplitStoreHandoff> DiscoverPipelineHandoffs(const AllocationPlan& plan,
                                                        const backend::Backend& backend,
                                                        const reuse_access::AccessAnalysis& analysis,
                                                        std::vector<PipelineTurnoverWitness>* turnovers);

}  // namespace pypto::ir::dsa_adapter
