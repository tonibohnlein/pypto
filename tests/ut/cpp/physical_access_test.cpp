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

#include "pypto/ir/transforms/utils/physical_access.h"

#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>

using pypto::ir::physical::AccessBounds;
using pypto::ir::physical::ByteRows;

int main() {
  const ByteRows empty{};
  const AccessBounds known_empty{empty, empty, empty};
  assert(known_empty.must && known_empty.must->FitsWithin(0));
  assert(!known_empty.ExactRows(0));
  assert(!AccessBounds{}.must);

  const ByteRows pitched{8, 4, 32, 24};
  const ByteRows envelope{0, 1, 0, 128};
  assert((!AccessBounds{pitched, pitched, std::nullopt}.ExactRows(128)));
  assert((!AccessBounds{pitched, pitched, envelope}.ExactRows(128)));
  const AccessBounds exact{pitched, pitched, pitched};
  assert(exact.ExactRows(128) == pitched);
  assert(!exact.ExactRows(127));
  assert(pitched.CoalesceAdjacent(128) == pitched);
  assert(!pitched.SingleSpan(128));

  const ByteRows adjacent{0, 4, 32, 32};
  assert(!adjacent.SingleSpan(128));
  assert(adjacent.CoalesceAdjacent(128) == envelope);
  const auto span = envelope.SingleSpan(128);
  assert(span && span->begin == 0 && span->end == 128);

  constexpr auto limit = std::numeric_limits<uint64_t>::max();
  assert((!ByteRows{limit, 1, 0, 1}.SingleSpan(limit)));
  assert((!ByteRows{0, 3, limit / 2 + 1, 1}.FitsWithin(limit)));
  assert((!ByteRows{0, limit / 2 + 1, 2, 2}.CoalesceAdjacent(limit)));
  return 0;
}
