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
#include <pto/pto-inst.hpp>

#include "generated_names.inc"
#include "generated_probe.inc"

#if CAL_BF16
using WitnessElem = bfloat16_t;
#else
using WitnessElem = half;
#endif

// This fixture reuses the same ABI as the hand-forced host launcher. The three
// operands passed to the generated kernel are src, rhs, and out. The extra
// pointers remain guarded and untouched.
extern "C" __global__ __aicore__ void generated_witness(__gm__ WitnessElem* src, __gm__ WitnessElem* rhs,
                                                        __gm__ float* out) {
  set_atomic_none();
#if defined(__DAV_CUBE__)
  set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
  WITNESS_AIC(src, rhs, out);
#elif defined(__DAV_VEC__)
  if (get_subblockid() == 0) {
    WITNESS_AIV(src, rhs, out);
  }
#endif
}

void launchV2M(int, bool, uint16_t* src, uint16_t*, uint16_t* rhs, uint16_t*, float* out, uint16_t*, int, int,
               int, void* stream) {
  generated_witness<<<1, nullptr, stream>>>(reinterpret_cast<WitnessElem*>(src),
                                            reinterpret_cast<WitnessElem*>(rhs), out);
}
