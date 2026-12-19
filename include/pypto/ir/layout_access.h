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

#ifndef PYPTO_IR_LAYOUT_ACCESS_H_
#define PYPTO_IR_LAYOUT_ACCESS_H_

#include <array>
#include <variant>

#include "pypto/ir/core.h"

namespace pypto::ir::auto_layout {

enum class Index { Row, Column, Zero };
using Projection = std::array<Index, 2>;

struct PointwiseSiteAccess {
  ObjectKind scalar_op;
  std::array<Projection, 2> inputs;  ///< Indexed by original call argument slot.
};

struct TransferSiteAccess {};  ///< Preserves logical indices and element values.
using SiteAccess = std::variant<PointwiseSiteAccess, TransferSiteAccess>;

}  // namespace pypto::ir::auto_layout

#endif  // PYPTO_IR_LAYOUT_ACCESS_H_
