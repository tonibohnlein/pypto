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

#ifndef SRC_IR_TRANSFORMS_UTILS_SYNC_CHAIN_FOOTPRINT_H_
#define SRC_IR_TRANSFORMS_UTILS_SYNC_CHAIN_FOOTPRINT_H_

#include "src/ir/transforms/utils/sync_footprint_resolver.h"

namespace pypto::ir::sync {

// An inner bound: every execution of this payload accesses [begin,end) in
// placed Vec memory. A conservative enclosure cannot serve as this witness.
struct SyncChainAccess {
  PipeType pipe;
  int64_t begin, end;
  bool write;
};

class SyncChainFootprints {
 public:
  SyncChainFootprints(const FunctionPtr& owner, const std::string& target);
  // Nonpayloads have no access. Unsupported payloads refuse the proof.
  std::optional<SyncChainAccess> Lookup(const StmtPtr& statement, const CallPtr& call) const;

 private:
  std::string target_;
  SyncFootprintResolver resolver_;
};

}  // namespace pypto::ir::sync

#endif  // SRC_IR_TRANSFORMS_UTILS_SYNC_CHAIN_FOOTPRINT_H_
