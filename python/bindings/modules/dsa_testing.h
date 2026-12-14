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

#ifndef PYPTO_PYTHON_BINDINGS_MODULES_DSA_TESTING_H_
#define PYPTO_PYTHON_BINDINGS_MODULES_DSA_TESTING_H_

#include <nanobind/nanobind.h>

#include <string>
#include <vector>

#include "pypto/ir/transforms/dsa/allocation_plan.h"
#include "pypto/ir/transforms/dsa/reuse_penalty_recognizer.h"

namespace pypto::python {

nanobind::dict SerializeDsaReusePenaltyEdge(const ir::dsa_adapter::RecognizedReusePenalty& penalty,
                                            const std::string& first_name, const std::string& second_name);
nanobind::list AllocationSeparationReasons(
    const std::vector<ir::dsa_adapter::AllocationSeparationReason>& values);
void BindDsaAllocationTesting(nanobind::module_& testing);

}  // namespace pypto::python

#endif  // PYPTO_PYTHON_BINDINGS_MODULES_DSA_TESTING_H_
