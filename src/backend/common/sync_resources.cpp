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

#include <string>

#include "pypto/backend/common/backend.h"
#include "pypto/core/logging.h"
#include "pypto/sync/resource_catalog.h"

namespace pypto::backend {

const Backend* FindBackendForPtoTarget(const std::string& target) {
  const Backend* selected = nullptr;
  for (const auto* backend : GetBuiltInBackends()) {
    const auto* catalog = backend->GetExtension<sync::ResourceCatalog>();
    if (!catalog || catalog->GetTarget() != target) continue;
    CHECK(!selected) << "Ambiguous serialized synchronization target '" << target << "'";
    selected = backend;
  }
  return selected;
}

}  // namespace pypto::backend

namespace pypto::sync {

const ResourceCatalog* FindResourceCatalog(const std::string& target) {
  const auto* selected = backend::FindBackendForPtoTarget(target);
  return selected ? selected->GetExtension<ResourceCatalog>() : nullptr;
}

}  // namespace pypto::sync
