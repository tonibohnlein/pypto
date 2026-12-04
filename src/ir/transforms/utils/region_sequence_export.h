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

#ifndef SRC_IR_TRANSFORMS_UTILS_REGION_SEQUENCE_EXPORT_H_
#define SRC_IR_TRANSFORMS_UTILS_REGION_SEQUENCE_EXPORT_H_

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <vector>

#include "pypto/ir/function.h"
#include "pypto/ir/pipe.h"
#include "src/ir/transforms/utils/finite_vec_activation_guard.h"

namespace pypto::ir::sync {
inline constexpr char kRegionSequencePolicy[] = "regional_sequence";

class EventfulSyncChild;
struct ExactFiniteVecSync;

struct RegionSequenceVisitServices {
  FiniteVecActivationVisits active;
  std::map<PipeType, FiniteVecActivationVisits> sources;
};

struct RegionSequenceCutServices {
  PipeType destination;
  std::vector<ForStmtPtr> frames;
  // Group by enclosing visit. The innermost ordinal is part of the
  // activation guard alongside the worker and predicate mask.
  std::map<std::vector<int64_t>, RegionSequenceVisitServices> visits;
};

using RegionSequenceServices = std::map<const Stmt*, RegionSequenceCutServices>;

FunctionPtr ExportRegionSequence(const FunctionPtr& owner,
                                 const std::shared_ptr<const EventfulSyncChild>& compact,
                                 const ExactFiniteVecSync& tail, const RegionSequenceServices& services);
}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_REGION_SEQUENCE_EXPORT_H_
