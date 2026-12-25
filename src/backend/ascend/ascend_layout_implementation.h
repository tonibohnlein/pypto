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

#ifndef PYPTO_SRC_BACKEND_ASCEND_ASCEND_LAYOUT_IMPLEMENTATION_H_
#define PYPTO_SRC_BACKEND_ASCEND_ASCEND_LAYOUT_IMPLEMENTATION_H_

#include "pypto/backend/common/layout_implementation.h"
#include "src/backend/ascend/layout_pricing.h"

namespace pypto::backend {

layout::OrdinaryEvidence DescribeAscendOrdinaryOperation(const Backend& backend, const ir::CallPtr& call,
                                                         const ir::VarPtr& result,
                                                         const layout::OperationFacts& facts);

class Backend;

[[nodiscard]] LayoutImplementation MakeAscendLayoutImplementation(const Backend& backend,
                                                                  A5LayoutPricing pricing = {});

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_ASCEND_LAYOUT_IMPLEMENTATION_H_
