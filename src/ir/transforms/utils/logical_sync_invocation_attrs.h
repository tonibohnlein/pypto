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

#ifndef SRC_IR_TRANSFORMS_UTILS_LOGICAL_SYNC_INVOCATION_ATTRS_H_
#define SRC_IR_TRANSFORMS_UTILS_LOGICAL_SYNC_INVOCATION_ATTRS_H_

namespace pypto::ir {

// Rows of INDEX constants retain DMA alignment, scalar and launch bounds,
// and caller-proved GM row coverage. Keep the ExprPtr format for saved plans.
inline constexpr const char* kAttrAutosyncRequiredInvocationFacts = "autosync_required_dma_offset_facts";

// Staged logical IR records the tensor formal indices (vector<int32_t>) whose
// GM isolation LowerSync must re-establish from the invocation contract.
inline constexpr const char* kAttrAutosyncRequiredGmIsolation = "autosync_required_isolated_gm_formals";
inline constexpr const char* kAttrAutosyncRequiredCachedReads = "autosync_required_readonly_gm_formals";

}  // namespace pypto::ir

#endif  // SRC_IR_TRANSFORMS_UTILS_LOGICAL_SYNC_INVOCATION_ATTRS_H_
