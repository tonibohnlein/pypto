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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_TASK_OCCURRENCE_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_TASK_OCCURRENCE_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "pypto/ir/stmt.h"

namespace pypto::ir::sync {

// Trip counts are usable only for representable CHIP orchestration int64
// range operands. The body inventory and the occurrence replay share this.
std::optional<int64_t> TaskOccurrenceTripCount(const ForStmtPtr& loop);

// Only concrete CHIP submissions can create a runtime TaskId. Other indexed
// effects still participate in co-occurrence checks as orchestration statements.
struct TaskOccurrenceSite {
  bool submits = false;
  bool early_resolve = false;
  bool managed_table_dependency = false;
  // Nonempty, directly named, tracked private tensors. TensorMap looks up
  // INPUT/INOUT and registers OUTPUT_EXISTING/INOUT after the lookup.
  std::vector<const Var*> modifier_inputs{};
  std::vector<const Var*> modifier_outputs{};
};

struct TaskOccurrenceQuery {
  const Stmt* source = nullptr;
  const Stmt* sink = nullptr;
  // Both actuals directly name this create. Its next execution ends the
  // watched allocation generation, even if the old task is still in flight.
  const Stmt* renews_storage = nullptr;
  bool runtime_wait_edges = false;
  bool needs_cache_visibility = false;
  bool publishes_to_gm = false;
  bool automatic_predecessor = false;
};

// Empty means every co-executing source-before-sink pair is qualified.
// The same statement can be both endpoints; it then denotes distinct visits.
std::string ProveTaskOccurrenceOrder(const StmtPtr& body,
                                     const std::map<const Stmt*, TaskOccurrenceSite>& tasks,
                                     const std::unordered_set<std::string>& compiler_task_keys,
                                     const TaskOccurrenceQuery& query, size_t& work);

}  // namespace pypto::ir::sync
#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_TASK_OCCURRENCE_H_
