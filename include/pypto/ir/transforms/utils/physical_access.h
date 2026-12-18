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

#ifndef PYPTO_IR_TRANSFORMS_UTILS_PHYSICAL_ACCESS_H_
#define PYPTO_IR_TRANSFORMS_UTILS_PHYSICAL_ACCESS_H_

#include <cstdint>
#include <optional>

namespace pypto::ir::physical {

enum class AccessKind : uint8_t { Read, Write };
enum class OperandPosition : uint8_t { Argument, Result, Dependency };

// Callers establish a common storage origin before comparing spans.
struct ByteSpan {
  uint64_t begin;
  uint64_t end;

  [[nodiscard]] bool Contains(ByteSpan other) const { return begin <= other.begin && other.end <= end; }
  [[nodiscard]] bool Overlaps(ByteSpan other) const { return begin < other.end && other.begin < end; }
};

/// `rows` half-open ranges starting at `offset + row * pitch`, each of `width`
/// bytes. The empty set has no rows. Offsets are relative to the allocation base.
struct ByteRows {
  uint64_t offset = 0;
  uint64_t rows = 0;
  uint64_t pitch = 0;
  uint64_t width = 0;

  [[nodiscard]] bool operator==(const ByteRows& other) const {
    return offset == other.offset && rows == other.rows && pitch == other.pitch && width == other.width;
  }

  // Subtract before multiplying to check the last exclusive end without overflow.
  [[nodiscard]] bool FitsWithin(uint64_t extent) const {
    if (!rows || !width) return true;
    return offset <= extent && width <= extent - offset &&
           (rows == 1 || pitch <= (extent - offset - width) / (rows - 1));
  }

  // Some consumers require a single physical row even when rows are adjacent.
  [[nodiscard]] std::optional<ByteSpan> SingleSpan(uint64_t extent) const {
    if (rows != 1 || !width || !FitsWithin(extent)) return std::nullopt;
    return ByteSpan{offset, offset + width};
  }

  [[nodiscard]] std::optional<ByteRows> CoalesceAdjacent(uint64_t extent) const {
    if (!rows || !width || !FitsWithin(extent)) return std::nullopt;
    if (width == pitch) return ByteRows{offset, 1, 0, rows * width};
    return *this;
  }
};

// Missing bounds are unknown. Present empty bounds describe a known empty access.
// Logical validity alone cannot prove which padding bytes the implementation touches.
struct AccessBounds {
  std::optional<ByteRows> logical_valid_rows;
  std::optional<ByteRows> must;
  std::optional<ByteRows> may;

  [[nodiscard]] std::optional<ByteRows> ExactRows(uint64_t extent) const {
    if (!must || !may || !(*must == *may) || !must->rows || !must->width || !must->FitsWithin(extent)) {
      return std::nullopt;
    }
    return must;
  }
};

}  // namespace pypto::ir::physical

#endif  // PYPTO_IR_TRANSFORMS_UTILS_PHYSICAL_ACCESS_H_
