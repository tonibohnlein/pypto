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
_collector = runpy.run_path(str(COLLECTOR))
_read_inventory = _collector["_inventory"]
_parse_records = _collector["parse_records"]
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


def test_capacity_records_keep_limit_scope_and_blocking_site() -> None:
    rows = _parse_records(
        "solve,ok,1,0,9,3,optimal\n"
        "capacity_solve,unknown_lifetime,0,0,9,3,optimal\n"
        "limit,0,Vec,effective,245760,0\n"
        "limit,1,Vec,pinned,245760,\n"
        "limit,1,Mat,inventory,524288,0\n"
        "pinned_domain,1,fixed\n"
        "memory_blocker,probe_selected,0,,scratch,8\n"
        "memory_blocker,declared,1,Vec,c2v_ring,\n"
    )
    assert rows["solve"][0]["numerically_feasible"] == "1"
    assert rows["capacity_solve"][0]["feasible"] == "0"
    assert [row["scope"] for row in rows["limit"]] == ["effective", "pinned", "inventory"]
    assert rows["pinned_domain"] == [{"region": "1", "function": "fixed"}]
    assert [(row["evidence"], row["site"]) for row in rows["memory_blocker"]] == [
        ("scratch", "8"),
        ("c2v_ring", ""),
    ]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
