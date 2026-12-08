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

#ifndef PYPTO_BACKEND_ASCEND_ASCEND_SYNC_RESOURCES_H_
#define PYPTO_BACKEND_ASCEND_ASCEND_SYNC_RESOURCES_H_

#include <cstdint>
#include <optional>
#include <string>

#include "pypto/ir/function.h"
#include "pypto/sync/resource_catalog.h"

namespace pypto::backend {
class Backend;
struct LocalSyncExecutionContract;

enum class BufferCreditAction { Acquire, Release };

/// A mode-0 token accesses an endpoint-local ID shared across its issuing pipes.
/// An absent static_id denotes a dynamic selection from the pool's legal IDs.
struct AuthoredBufferCredit {
  BufferCreditAction action;
  sync::PoolKey pool;
  ir::PipeType pipe;
  std::optional<uint32_t> static_id;
};

/// Describe the resource instruction itself. Evaluation of the ID expression
/// remains subject to its own effects. This description supplies no pipe drain.
[[nodiscard]] std::optional<AuthoredBufferCredit> DescribeAuthoredBufferCredit(
    const ir::CallPtr& call, ir::FunctionType endpoint, const Backend& selected,
    std::string* refusal = nullptr);

[[nodiscard]] const LocalSyncExecutionContract& GetAscend910LocalSyncExecutionContract();
// Unregistered until A5 ownership admission and replay are independently qualified.
[[nodiscard]] const LocalSyncExecutionContract& GetAscend950DmaLocalSyncExecutionContract();

[[nodiscard]] sync::ResourceCatalog MakeAscendSyncResourceCatalog(std::string target,
                                                                  uint32_t buffer_credit_count);
[[nodiscard]] const sync::ResourceCatalog& GetAscend910SyncResourceCatalog();
[[nodiscard]] const sync::ResourceCatalog& GetAscend950SyncResourceCatalog();

}  // namespace pypto::backend

#endif  // PYPTO_BACKEND_ASCEND_ASCEND_SYNC_RESOURCES_H_
