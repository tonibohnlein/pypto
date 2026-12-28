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

#include <functional>
#include <initializer_list>
#include <optional>

#include "pypto/backend/common/layout_implementation.h"
#include "src/backend/ascend/layout_pricing.h"
#include "src/ir/transforms/utils/layout/analysis.h"

namespace pypto::backend {

layout::OrdinaryEvidence DescribeAscendOrdinaryOperation(const Backend& backend, const ir::CallPtr& call,
                                                         const ir::VarPtr& result,
                                                         const layout::OperationFacts& facts);

enum class A5ReceiptReader { Store, Pointwise, Transpose };

/// Check a direct read of the current receipt on this snapshot. Reservation
/// and transport payload are proved separately.
[[nodiscard]] std::optional<A5ReceiptReader> CheckA5ReceiptRead(
    const Backend& backend, const ir::layout_analysis::LayoutAnalysis& graph,
    ir::layout_analysis::TensorId receipt, ir::layout_analysis::UseId reader);

class Backend;

// Optional local capture used by the coverage probe. The layout instance
// and executable recipes carry only the existing numeric prices and bindings.
struct A5WorkCapture {
  std::function<void(const ir::CallPtr&, const ir::VarPtr&, const layout::Offer&,
                     std::initializer_list<A5ActionWork>)>
      offer;
  A5CopyWorkRecorder copy;
};

[[nodiscard]] LayoutImplementation MakeAscendLayoutImplementation(const Backend& backend,
                                                                  A5LayoutPricing pricing = {},
                                                                  const A5WorkCapture* capture = nullptr);

}  // namespace pypto::backend

#endif  // PYPTO_SRC_BACKEND_ASCEND_ASCEND_LAYOUT_IMPLEMENTATION_H_
