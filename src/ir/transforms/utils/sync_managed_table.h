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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_MANAGED_TABLE_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_MANAGED_TABLE_H_

#include <cstddef>
#include <functional>
#include <string>

#include "pypto/ir/program.h"

namespace pypto::ir::sync {

inline constexpr auto kManagedTableDependency = "__autosync_managed_table_dependency";

// Qualify and chain private table reuse in AUTO orchestration scopes.
using ManagedTableFormalQuery = std::function<bool(const std::string&, size_t)>;
using ManagedTableOrderQuery =
    std::function<bool(const FunctionPtr&, const Stmt* allocation, const Stmt* writer, const Stmt* reader)>;
ProgramPtr ChainManagedCachedTableDependencies(const ProgramPtr& program,
                                               const ManagedTableFormalQuery& reads_cached,
                                               const ManagedTableFormalQuery& publishes_independently,
                                               const ManagedTableOrderQuery& already_ordered);

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_MANAGED_TABLE_H_
