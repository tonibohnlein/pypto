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

#ifndef SRC_BACKEND_COMMON_BLOCKED_STORE_SUPPORT_H_
#define SRC_BACKEND_COMMON_BLOCKED_STORE_SUPPORT_H_

#include "pypto/ir/function.h"

namespace pypto::ir {
struct BlockedStoreDescriptor;
}

namespace pypto::backend {
class Backend;

// Shared admission predicate for the selected native Acc-to-GM implementation.
bool SupportsBlockedAccStore(const Backend* backend, ir::FunctionType core,
                             const ir::BlockedStoreDescriptor& store, DataType source, DataType destination,
                             bool scaled);
}  // namespace pypto::backend

#endif  // SRC_BACKEND_COMMON_BLOCKED_STORE_SUPPORT_H_
