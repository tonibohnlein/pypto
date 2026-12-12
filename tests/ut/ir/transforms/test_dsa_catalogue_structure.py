# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import pypto.language as pl
import pytest
from pypto.pypto_core import ir, passes, testing
from pypto.tools._dsa_catalogue_structure import analyze_structure


def _find(body: str, pattern: str):
    source = """@pl.program
class Example:
    @pl.function(type=pl.FunctionType.AIV)
    def main(x: pl.Tensor[[8, 128], pl.FP32], c: pl.Tensor[[8, 128], pl.FP32],
             s: pl.Tensor[[8, 128], pl.FP32], out: pl.Out[pl.Tensor[[8, 128], pl.FP32]]
    ) -> pl.Tensor[[8, 128], pl.FP32]:
"""
    program = pl.parse(source + "\n".join("        " + line for line in body.splitlines()))
    assert isinstance(program, ir.Program)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
        program = passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))
    function = program.get_function("main")
    assert function is not None
    plan = testing.get_dsa_allocation_plan(function)
    return [r for r in analyze_structure(function, plan) if r["pattern"] == pattern]


@pytest.mark.parametrize("trips", [0, 1, 2, 4])
def test_self_reuse_requires_successor(ascend_backend, trips):
    body = f"""a = pl.load(x, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
for i in pl.range({trips}):
    b = pl.add(a, a)
    out = pl.store(b, [0, 0], out)
return out"""
    rows = _find(body, "SELF_REUSE")
    assert len(rows) == int(trips >= 2)
    if rows:
        assert rows[0]["trip_count"] == trips
        assert rows[0]["writer_op"] == "tile.add"


def test_repeated_read_of_invariant_payload_has_no_self_rewrite(ascend_backend):
    body = """a = pl.load(x, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
for i in pl.range(3):
    out = pl.store(a, [0, 0], out)
return out"""
    assert not _find(body, "SELF_REUSE")


def test_scratch_is_actual_operand_and_view_has_common_root(ascend_backend):
    body = """payload = pl.load(x, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
decoy = pl.tile.create([8, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
actual = pl.tile.create([8, 128], dtype=pl.FP32, target_memory=pl.Mem.Vec)
r = pl.tile.row_sum(payload, actual)
view = pl.tile.reshape(r, [1, 8])
out = pl.store(view, [0, 0], out)
return out"""
    rows = _find(body, "REDUCTION_SCRATCH")
    assert len(rows) == 1
    assert rows[0]["op"] == "tile.row_sum"
    assert rows[0]["operand"] == 1
    assert rows[0]["write_coverage"] == "unproven"
    aliases = _find(body, "ALIASED_STORAGE")
    assert {row["op"] for row in aliases} == {"tile.reshape"}
    assert aliases[0]["source_view"] == "r"


@pytest.mark.parametrize("col,high_source,positive", [(64, "c", True), (32, "c", False), (64, "s", False)])
def test_rotation_requires_adjacent_halves_and_matching_coefficient_sources(
    ascend_backend, col, high_source, positive
):
    body = f"""payload = pl.load(x, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
a = pl.tile.slice(payload, [8, 64], [0, 0])
b = pl.tile.slice(payload, [8, 64], [0, {col}])
u = pl.load(c, [0, 0], [8, 64], target_memory=pl.Mem.Vec)
v = pl.load(s, [0, 0], [8, 64], target_memory=pl.Mem.Vec)
w = pl.load({high_source}, [0, 64], [8, 64], target_memory=pl.Mem.Vec)
z = pl.load(s, [0, 64], [8, 64], target_memory=pl.Mem.Vec)
left0 = pl.mul(a, u)
left1 = pl.mul(b, v)
low = pl.sub(left0, left1)
right0 = pl.mul(b, w)
right1 = pl.mul(a, z)
high = pl.add(right0, right1)
out = pl.store(low, [0, 0], out)
out = pl.store(high, [0, 64], out)
return out"""
    rows = _find(body, "ROTARY_STAGING")
    assert bool(rows) == positive
    if rows:
        assert rows[0]["half_shape"] == [8, 64]


@pytest.mark.parametrize("exit_stmt", ["break", "continue"])
def test_loop_exit_precludes_self_witness(ascend_backend, exit_stmt):
    body = f"""a = pl.load(x, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
for i in pl.range(3):
    b = pl.add(a, a)
    out = pl.store(b, [0, 0], out)
    if i == 0:
        {exit_stmt}
return out"""
    assert not _find(body, "SELF_REUSE")


def test_parallel_iterations_do_not_share_a_worker(ascend_backend):
    body = """a = pl.load(x, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
for i in pl.parallel(3):
    b = pl.add(a, a)
    out = pl.store(b, [0, 0], out)
return out"""
    assert not _find(body, "SELF_REUSE")


def test_nested_loop_uses_innermost_successor(ascend_backend):
    body = """a = pl.load(x, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
for i in pl.range(3):
    for j in pl.range(1):
        b = pl.add(a, a)
        out = pl.store(b, [0, 0], out)
return out"""
    assert not _find(body, "SELF_REUSE")


def test_same_shape_and_offset_do_not_identify_aliased_storage(ascend_backend):
    body = """left = pl.load(x, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
right = pl.load(c, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
value = pl.add(left, right)
out = pl.store(value, [0, 0], out)
return out"""
    assert not _find(body, "ALIASED_STORAGE")


if __name__ == "__main__":
    pytest.main([__file__])
