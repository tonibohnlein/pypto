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

#ifndef SRC_IR_TRANSFORMS_DSA_PIPELINE_REUSE_H_
#define SRC_IR_TRANSFORMS_DSA_PIPELINE_REUSE_H_

#include <cstddef>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"
#include "src/ir/transforms/dsa/reuse_access_analysis.h"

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

#endif  // SRC_IR_TRANSFORMS_DSA_PIPELINE_REUSE_H_
