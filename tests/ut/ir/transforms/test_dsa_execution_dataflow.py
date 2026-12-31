# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Observe the dataflow prototype before address assignment."""

from __future__ import annotations

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


def _observe(program: ir.Program, buffer: bool = False) -> testing._DsaExecutionReport:
    captured: list[ir.Function] = []

    def before_pass(pass_obj: passes.Pass, candidate: ir.Program) -> None:
        if pass_obj.get_name() == "AllocateMemoryAddr":
            function = candidate.get_function("main")
            assert function is not None
            captured.append(function)

    instrument = passes.CallbackInstrument(before_pass=before_pass)
    with passes.PassContext(
        [instrument], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=buffer
    ):
        PassManager(OptimizationStrategy.Default).run_passes(program)
        (function,) = captured
        assert function.attrs.get("buffer_ir_selected", False) is buffer
        return testing._collect_dsa_pending_accesses(function)


def _pending(run: testing._DsaPendingRun, site: int) -> set[int]:
    assert not run["over_budget"]
    mask = int.from_bytes(run["pending"][site], "little")
    return {i for i in range(mask.bit_length()) if mask & (1 << i)}


@pytest.mark.parametrize("buffer", [False, True])
def test_direct_handoff(ascend_backend, buffer: bool):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, x: pl.Tensor[[8, 16], pl.FP32], out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]
        ) -> pl.Tensor[[4, 16], pl.FP32]:
            a = pl.load(x, [0, 0], [4, 16])
            b = pl.load(x, [4, 0], [4, 16])
            c = pl.tile.add(a, a)
            d = pl.tile.add(c, b)
            return pl.store(d, [0, 0], out)

    report = _observe(Before, buffer)
    accesses = report["accesses"]
    writes = [i for i, a in enumerate(accesses) if a["direction"] == "write" and a["is_result"]]
    first, second, add, _ = writes
    consumer = accesses[add]["site"]
    assert {first, second} <= _pending(report["issues"], consumer)
    # A2A3 Tile has exact DMA and consumer rectangles. Buffer gives no proof.
    expected = _pending(report["issues"], consumer) - (set() if buffer else {first})
    assert _pending(report["direct"], consumer) == expected
    assert _pending(report["synchronized"], consumer) == expected
    assert report["direct"]["direct"] == (0 if buffer else 2)


@pytest.mark.parametrize("fenced", [False, True])
def test_barrier_before_refill(ascend_backend, fenced: bool):
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if fenced else ""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self, x: pl.Tensor[[8,16],pl.FP32], out: pl.Out[pl.Tensor[[8,16],pl.FP32]]
    ) -> pl.Tensor[[8,16],pl.FP32]:
        a = pl.load(x,[0,0],[4,16])
        out = pl.store(a,[0,0],out)
        {fence}
        b = pl.load(x,[4,0],[4,16])
        return pl.store(b,[4,0],out)
""")
    report = _observe(program)
    accesses = report["accesses"]
    read = next(i for i, a in enumerate(accesses) if a["direction"] == "read" and a["interval"] is not None)
    a, b = [a for a in accesses if a["is_result"] and a["direction"] == "write"]
    old, new = a["interval"], b["interval"]
    assert old is not None and new is not None and old != new
    assert (min(old, new), max(old, new)) not in report["excluded"]
    assert report["intervals"][old][1] <= report["intervals"][new][0]
    assert read in _pending(report["direct"], b["site"])
    assert (read in _pending(report["synchronized"], b["site"])) is not fenced
    assert report["synchronized"]["barriers"] == int(fenced)


def test_delayed_flag(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, x: pl.Tensor[[8, 16], pl.FP32], out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]
        ) -> pl.Tensor[[4, 16], pl.FP32]:
            a = pl.load(x, [0, 0], [4, 16])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            b = pl.load(x, [4, 0], [4, 16])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            c = pl.tile.add(a, a)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1)
            d = pl.tile.add(c, b)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            return pl.store(d, [0, 0], out)

    report = _observe(Before)
    accesses = report["accesses"]
    first, second, add, final = [
        i for i, a in enumerate(accesses) if a["direction"] == "write" and a["is_result"]
    ]
    assert report["direct"]["direct"] == 0
    run = report["synchronized"]
    assert run["waits"] == 3
    assert _pending(run, accesses[add]["site"]) & {first, second} == {second}
    assert not _pending(run, accesses[final]["site"]) & {first, second}


def _chain(length: int, trips: int) -> testing._DsaPendingRun:
    adds = "\n".join(f"            x{i + 1} = pl.tile.add(x{i}, x{i})" for i in range(length))
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(
        self, x: pl.Tensor[[4,16],pl.FP32], out: pl.Out[pl.Tensor[[4,16],pl.FP32]]
    ) -> pl.Tensor[[4,16],pl.FP32]:
        for i in pl.range({trips}):
            x0 = pl.load(x, [0,0], [4,16])
{adds}
            out = pl.store(x{length}, [0,0], out)
        return out
""")
    return _observe(program)["synchronized"]


def test_loop_cost_depends_on_static_body(ascend_backend):
    small, large = _chain(24, 4), _chain(48, 4)
    longer = _chain(24, 1024)
    for key in ("state_bytes", "updates"):
        assert 0 < small[key] == longer[key] < large[key]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
