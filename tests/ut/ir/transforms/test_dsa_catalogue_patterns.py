# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import TYPE_CHECKING

import pypto.language as pl
import pytest
from pypto.pypto_core import passes, testing
from pypto.tools.dsa_catalogue import inspect_program

if TYPE_CHECKING:
    from pypto.pypto_core.testing import DsaReusePenaltyEdge


def _prepare(program):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
        return passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))


def _intervals(program):
    roots = testing.get_dsa_allocation_plan(program.get_function("main"))["intervals"]
    return {root["name"]: i for i, root in enumerate(roots)}


def test_cross_pipe_catalogue_witnesses(ascend_backend):
    @pl.program
    class Example:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            a: pl.Tensor[[8, 128], pl.FP32],
            b: pl.Tensor[[8, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[8, 128], pl.FP32]],
        ) -> pl.Tensor[[8, 128], pl.FP32]:
            left = pl.load(a, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
            first = pl.add(left, left)
            tmp = pl.store(first, [0, 0], out)
            right = pl.load(b, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
            second = pl.add(right, right)
            return pl.store(second, [0, 0], tmp)

    program = _prepare(Example)
    ids = _intervals(program)
    pairs = [(ids[a], ids[b]) for a, b in [("first", "right"), ("left", "right"), ("first", "second")]]
    result = inspect_program(program, "main", [*pairs, (pairs[0][1], pairs[0][0])])
    assert len(result["pairs"]) == 3
    for (a, b), pattern in zip(pairs, ("STORE_LOAD", "VECTOR_INPUT", "STORE_VECTOR"), strict=True):
        item = next(p for p in result["pairs"] if set(p["intervals"]) == {a, b})
        assert any(
            x["pattern"] == pattern
            and x["status"] == "frontier_candidate"
            and x["read_interval"] == a
            and x["write_interval"] == b
            for x in item["patterns"]
        )
        assert item["existing_edges"] and all(e["cost"] == 1 for e in item["existing_edges"])
    for pair in ((-1, 0), (0, 0), (0, len(ids))):
        with pytest.raises(ValueError, match="distinct interval"):
            inspect_program(program, "main", [pair])
    with pytest.raises(ValueError, match="Unknown function"):
        inspect_program(program, "absent")


def test_exclusive_paths_report_blocked_frontier(ascend_backend):
    @pl.program
    class Guarded:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            a: pl.Tensor[[8, 128], pl.FP32],
            b: pl.Tensor[[8, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[8, 128], pl.FP32]],
            pred: pl.Scalar[pl.BOOL],
        ) -> pl.Tensor[[8, 128], pl.FP32]:
            if pred:
                a_tile = pl.load(a, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
                _consume = pl.add(a_tile, a_tile)
            else:
                _b_tile = pl.load(b, [0, 0], [8, 128], target_memory=pl.Mem.Vec)
            value = pl.tile.full([8, 128], dtype=pl.FP32, value=1.0)
            return pl.store(value, [0, 0], out)

    program = _prepare(Guarded)
    ids = _intervals(program)
    (item,) = inspect_program(program, "main", [(ids["a_tile"], ids["_b_tile"])])["pairs"]
    assert item["existing_edges"] == []
    assert any(
        p["pattern"] == "VECTOR_INPUT" and p["reason"] == "mutually_exclusive" and p["status"] == "blocked"
        for p in item["patterns"]
    )


def test_catalogue_byte_window_charge_matches_solver_semantics():
    from pypto.tools.dsa_catalogue import _edge_cost  # noqa: PLC0415

    sizes = [128, 256]
    edge: DsaReusePenaltyEdge = dict(
        first_interval=0, second_interval=1, first_name="K_high", second_name="V", cost=1
    )
    assert _edge_cost(edge, sizes, {0: 73728, 1: 73792}) == 1
    assert _edge_cost(edge, sizes, {0: 73728, 1: 73856}) == 0
    assert _edge_cost(edge, sizes, {0: 73728}) is None
    edge["windows"] = [(32, 64, 0, 32), (48, 96, 0, 64)]
    assert _edge_cost(edge, sizes, {0: 100, 1: 150}) == 1
    assert _edge_cost(edge, sizes, {0: 100, 1: 196}) == 0
