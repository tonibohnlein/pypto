# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Diagnostic SSA paths from a tile-produced position to a later tile index."""

import pypto.language as pl
import pytest
from pypto import ir, passes, testing


def _index_program(mode: str) -> ir.Function:
    index = {
        "positive": "pl.cast(position, pl.INDEX)",
        "constant": "0",
        "unrelated": "i",
        "data_only": "0",
        "scope": "pl.cast(position, pl.INDEX)",
        "dynamic": "pl.cast(position, pl.INDEX)",
        "zero": "pl.cast(position, pl.INDEX)",
        "opaque": "pl.cast(position + 0, pl.INDEX)",
        "read_budget": "pl.cast(position, pl.INDEX)",
        "trace_budget": "last_index",
        "same_loop_zero": "pl.cast(position, pl.INDEX)",
    }[mode]
    trip = "n" if mode == "dynamic" else "0" if mode in {"zero", "same_loop_zero"} else "2"
    consumer = f"picked = pl.tile.read(lookup, [0, {index}])"
    if mode == "data_only":
        consumer = "pl.tile.write(lookup, [0, 0], position)\n        " + consumer
    before_loop = "incoming = pl.tile.full([1, 8], dtype=pl.INT32, value=0)"
    loop_prefix = ""
    if mode == "same_loop_zero":
        before_loop = ""
        loop_prefix = "incoming = pl.tile.full([1, 8], dtype=pl.INT32, value=0)\n        "
    extra = ""
    if mode == "read_budget":
        extra = "\n".join(f"    unused_{i} = pl.tile.read(lookup, [0, 0])" for i in range(65))
    if mode == "trace_budget":
        casts = []
        previous = "position"
        for i in range(100):
            name = f"cast_{i}"
            casts.append(f"{name} = pl.cast({previous}, pl.INDEX)")
            previous = name
        casts.append(f"last_index = {previous}")
        consumer = "\n        ".join([*casts, consumer])
    consumer = f"if predicate:\n            {consumer}" if mode == "scope" else consumer
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(inp: pl.Tensor[[1, 8], pl.INT32], out: pl.Tensor[[1, 8], pl.FP32],
         n: pl.Scalar[pl.INDEX], predicate: pl.Scalar[pl.BOOL]):
    lookup = pl.load(inp, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
    prior = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
    _saved = pl.store(prior, [0, 0], out)
    {before_loop}
{extra}
    for i in pl.range({trip}):
        {loop_prefix}position = pl.tile.read(incoming, [0, i])
        {consumer}
""")
    assert isinstance(function, ir.Function)
    initialized = passes.init_mem_ref()(ir.Program([function], "main", function.span))
    return next(iter(initialized.functions.values()))


@pytest.mark.parametrize(
    ("mode", "status"),
    [
        ("positive", "proved_ssa_index_path"),
        ("constant", "no_matching_tile_read_index"),
        ("unrelated", "no_matching_tile_read_index"),
        ("data_only", "no_matching_tile_read_index"),
        ("scope", "unknown_scope_or_generation"),
        ("dynamic", "unknown_scope_or_generation"),
        ("zero", "unknown_scope_or_generation"),
        ("opaque", "unknown_index_expression"),
        ("same_loop_zero", "unknown_scope_or_generation"),
        ("read_budget", "read_site_limit"),
        ("trace_budget", "index_trace_budget"),
    ],
)
def test_tile_read_scalar_index_dependency(ascend_backend, mode, status):
    function = _index_program(mode)
    intervals = testing.get_dsa_allocation_plan(function)["intervals"]
    ids = {entry["name"]: index for index, entry in enumerate(intervals)}
    report = testing.explain_dsa_reuse_penalties(function, ids["prior"], ids["incoming"])
    assert report["index_dependency_status"] == status
    reversed_report = testing.explain_dsa_reuse_penalties(
        function, ids["incoming"], ids["prior"], reference_enumeration=True
    )
    assert report["index_dependency_status"] == reversed_report["index_dependency_status"]
    assert report["index_dependencies"] == reversed_report["index_dependencies"]
    assert report["production_edges"] == testing.recognize_dsa_reuse_penalties(
        function, reference_enumeration=True
    )
    if mode == "positive":
        (dependency,) = report["index_dependencies"]
        writer = report["accesses"][dependency["writer_access"]]
        source = report["accesses"][dependency["source_read_access"]]
        assert (writer["op"], writer["phase"]) == ("tile.full", "write")
        assert (source["op"], source["position"], source["index"]) == ("tile.read", "argument", 0)
        assert dependency["consumer_interval"] == ids["lookup"]
        assert dependency["consumer_operand"] == 1
        assert dependency["cast_container_statement"] == dependency["consumer_statement"]
        assert dependency["cast_container_expression"] == dependency["consumer_expression"]
        assert dependency["scope"] == "same_iteration_if_executed"
        assert dependency["payload_freshness"] == "not_proved"
    else:
        assert not report["index_dependencies"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
