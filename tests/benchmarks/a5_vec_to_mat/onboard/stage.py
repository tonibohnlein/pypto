# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Stage audited 64-epoch AIV callers with only the external protocol added."""

import argparse
import re
from pathlib import Path


def instrument(source: str, route: str, pitch: int, serial: bool) -> str:
    signature = "AICORE void explicit_insert(__gm__ bfloat16_t* v1)"
    body = source[source.index(signature) :].replace(
        signature,
        f"AICORE inline void generated_{route}(__gm__ Elem* v1, __gm__ Elem* raw, bool perSlot, bool verify)",
    )
    # The wrapper's Cube side relies on this exact loop bound and slot map.
    # Validate the actual TASSIGN operands before staging a mixed dispatch.
    constants = dict(re.findall(r"const int64_t (v\d+) = (\d+);", body))
    addresses = dict(re.findall(r"uint64_t (v\d+) = \(uint64_t\) (v\d+);", body))
    assignments = {
        tile: int(constants[addresses[address]])
        for tile, address in re.findall(r"TASSIGN\((v\d+), (v\d+)\);", body)
    }
    ((epoch, start, bound, step),) = re.findall(
        r"for \(int64_t (v\d+) = (v\d+); \1 < (v\d+); \1 \+= (v\d+)\)", body
    )
    assert [constants[x] for x in (start, bound, step)] == ["0", "64", "1"]
    ((packed, nd),) = re.findall(r"TMOV\((v\d+), (v\d+)\);", body)
    assert assignments[nd] == 0 and assignments[packed] == 8192
    slots = re.findall(r"TINSERT\((v\d+), (v\d+),", body)
    assert [assignments[slot] for slot, _ in slots] == [8192, 24576, 40960, 57344]
    assert all(src == packed for _, src in slots)
    assert body.count("TLOAD(") == body.count("TMOV(") == 1 and body.count("TINSERT(") == 4
    assert "wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);" in body
    output = []
    slot = 0
    for line in body.splitlines():
        if "TINSERT(" not in line:
            output.append(line)
            continue
        gate = " && perSlot" if slot else ""
        output.append(f"    if ({epoch} > 0{gate}) wait_intra_block(PIPE_MTE3, {4 + slot});")
        output.append(line)
        output.append(f"    set_intra_block(PIPE_MTE3, {slot});")
        slot += 1
        if slot == 4:
            output.extend(
                [
                    "    if (verify) {",
                    f"      Vec<{pitch}, kCols> bytes;",
                    "      TASSIGN(bytes, kVecRepackBase);",
                    f"      GlobalND<{pitch}, kCols> target(raw + kFanout * kRawElems "
                    f"+ {epoch} * {pitch} * kCols);",
                    "      TSTORE(target, bytes);",
                    "    }",
                ]
            )
            if serial:
                output.append("    fence<PIPE_MTE3, PIPE_MTE2>();")
    return "\n".join(output)


def main(root: Path, serial: bool) -> None:
    for index, variant in enumerate(("reuse", "stream")):

        def source(label: str) -> str:
            return (root / f"{variant}-{label}/ptoas/explicit_insert.cpp").read_text()

        selected = source("selected")
        padded = source("row-plus-one")
        assert (" % " in selected) == (variant == "reuse")
        assert selected == source("plain")
        assert padded.count("CompactMode::RowPlusOne") == 2
        assert selected == padded.replace("_row_plus_one", "").replace(
            "CompactMode::RowPlusOne", "CompactMode::Null"
        )
        common = selected[: selected.index("AICORE void explicit_insert")].split("\n", 1)[1]
        directory = root / f"serial{index}" if serial else root / f"replay{index}"
        directory.mkdir(exist_ok=True)
        bodies = [common, instrument(selected, "plain", 64, serial), instrument(padded, "padded", 65, serial)]
        (directory / "replay.inc").write_text("\n".join(bodies) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    main(args.root, args.serial)
