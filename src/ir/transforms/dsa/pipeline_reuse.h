// Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.
#pragma once

#include <utility>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/ir/function.h"

namespace pypto::ir::dsa_adapter {

// Pairs of Vec allocation roots. The caller maps roots to its own interval or buffer IDs.
using PipelineRootPairs = std::vector<std::pair<const Var*, const Var*>>;
PipelineRootPairs FindGuardedScratchHandoffs(const FunctionPtr& func, const backend::Backend* backend);
struct SplitStoreHandoff {
  const Var* load_root;
  const Var* store_root;
  const Var* load_result;
  const Var* store_result;
};
std::vector<SplitStoreHandoff> FindSplitStoreHandoffs(const FunctionPtr& func);

}  // namespace pypto::ir::dsa_adapter
