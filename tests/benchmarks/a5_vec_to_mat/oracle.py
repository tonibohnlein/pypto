# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Independent test inputs and exact host golden for the mixed launcher."""

import random
import struct
from pathlib import Path

GUARD_BYTES = 512


def words(values: list[int]) -> bytes:
    return struct.pack(f"<{len(values)}H", *values)


def nz(logical: list[int], rows: int, cols: int, padding: int = 0) -> list[int]:
    """Enumerate logical indices in 16-column NZ panels, including padding."""
    physical: list[int] = []
    for panel in range(0, cols, 16):
        for row in range(rows):
            physical.extend(logical[row * cols + panel : row * cols + panel + 16])
        if padding:
            physical.extend([padding] * 16)
    return physical


def make_buffers(
    rows: int, cols: int, dtype: str, route: str, fanout: int, mode: str, verify: bool, seed: int
) -> dict[str, bytes]:
    if mode == "wrap":
        if (rows, cols, route, fanout, verify) != (16, 16, "plain", 6, True):
            raise ValueError(
                "FIFO wrap witness requires 16x16 plain NZ, six epochs, and physical verification"
            )
        base = make_buffers(rows, cols, dtype, route, fanout, "full", True, seed)
        epochs = [
            make_buffers(rows, cols, dtype, route, 1, "full", True, seed + epoch + 1)
            for epoch in range(fanout)
        ]
        slot_bytes = 2 * GUARD_BYTES + rows * cols * 2
        initial = base["l1_initial"]
        raw = []
        for epoch, data in enumerate(epochs):
            offset = (epoch % 4) * slot_bytes
            guards = initial[offset : offset + slot_bytes]
            raw.append(
                guards[:GUARD_BYTES] + data["raw_expected"][GUARD_BYTES:-GUARD_BYTES] + guards[-GUARD_BYTES:]
            )
        base["nd"] = b"".join(data["nd"] for data in epochs)
        base["out_expected"] = b"".join(data["out_expected"] for data in epochs)
        base["raw_expected"] = b"".join(raw)
        return base
    elements = rows * cols
    rng = random.Random(seed)
    # Every position has a distinct positive, finite, normal 16-bit value.
    # These are dyadic numbers, so multiplication by one, multiplication by
    # zero, and accumulation of only one nonzero term are exact in FP32.
    base = 0x1000 if dtype == "fp16" else 0x3000
    logical = rng.sample(range(base, base + 0x2000), elements)
    if dtype == "fp16":
        exact = b"".join(struct.pack("<f", struct.unpack("<e", words([value]))[0]) for value in logical)
    else:
        exact = struct.pack(f"<{elements}I", *(value << 16 for value in logical))
    one = 0x3C00 if dtype == "fp16" else 0x3F80
    identity = [one if row == col else 0 for row in range(cols) for col in range(cols)]
    pad_word = 0x7E61
    packed = words(nz(logical, rows, cols, pad_word if route == "padded" else 0))
    guards = [(rng.randbytes(GUARD_BYTES), rng.randbytes(GUARD_BYTES)) for _ in range(fanout)]
    poison = bytes([0xD5]) * (elements * 2)
    initial = b"".join(left + poison + right for left, right in guards)
    out_start = struct.pack("<I", 0x7FC0A501) * (fanout * elements)
    raw_start = bytes([0xA9]) * len(initial)
    raw_expected = raw_start
    out_expected = exact * fanout
    if mode in {"repack", "baseline"}:
        raw_expected = packed + raw_start[len(packed) :]
        out_expected = out_start
    elif verify:
        mat = words(nz(logical, rows, cols))
        raw_expected = b"".join(left + mat + right for left, right in guards)
    return {
        "nd": words(logical),
        "packed": words([pad_word] * (len(packed) // 2)) if mode == "repack" else packed,
        "identity": words(identity),
        "l1_initial": initial,
        "out_initial": out_start,
        "raw_initial": raw_start,
        "out_expected": out_expected,
        "raw_expected": raw_expected,
    }


def write_buffers(directory: Path, payloads: dict[str, bytes]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (directory / f"{name}.bin").write_bytes(payload)
