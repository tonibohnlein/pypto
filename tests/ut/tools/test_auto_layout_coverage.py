# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check the CSV contract between the AutoLayout probe and the collector."""

import runpy
from pathlib import Path

import pytest

COLLECTOR = Path(__file__).resolve().parents[2] / "benchmarks" / "auto_layout_coverage.py"
_read_inventory = runpy.run_path(str(COLLECTOR))["_inventory"]
_HEADER = "op,category,access,disposition\n"


def test_inventory_preserves_quoted_disposition() -> None:
    rows = _read_inventory(
        _HEADER + 'tile.expand,TileOp,absent,"pending axis, bounds and workspace proof"\n', "Tile audit"
    )
    assert rows == [
        {
            "op": "tile.expand",
            "category": "TileOp",
            "access": "absent",
            "disposition": "pending axis, bounds and workspace proof",
        }
    ]


@pytest.mark.parametrize(
    "row",
    [
        "tile.expand,TileOp,absent,pending axis, bounds and workspace proof",
        "tile.expand,TileOp,absent",
    ],
)
def test_inventory_rejects_invalid_column_counts(row: str) -> None:
    with pytest.raises(ValueError, match="Tile audit produced the wrong number of CSV columns on line 2"):
        _read_inventory(_HEADER + row + "\n", "Tile audit")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
