# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 binary traversal is a property of a call, independent of the layout strategy."""

import re
from textwrap import indent

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes


def _emit(program, target, planner=passes.MemoryPlanner.PYPTO, strategy=ir.OptimizationStrategy.Default):
    backend.reset_for_testing()
    backend.set_backend_type(target)
    try:
        with passes.PassContext([], memory_planner=planner):
            optimized = ir.PassManager.get_strategy(strategy).run_passes(program)
        func = next(f for f in optimized.functions.values() if f.name == "kernel")
        return codegen.PTOCodegen().generate(
            ir.Program([func], "kernel", optimized.span),
            emit_tile_addr=planner == passes.MemoryPlanner.PYPTO,
        )
    finally:
        backend.reset_for_testing()


@pytest.mark.parametrize("strategy", [ir.OptimizationStrategy.Default, ir.OptimizationStrategy.AutoLayout])
def test_partial_window_binary_reads_one_dense_extract_from_original_pitch(strategy):
    @pl.program
    class PartialWindow:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, x: pl.Tensor[[8, 96], pl.FP32], out: pl.Out[pl.Tensor[[8, 56], pl.FP32]]
        ) -> pl.Tensor[[8, 56], pl.FP32]:
            parent = pl.tile.load(x, [0, 0], [8, 96], target_memory=pl.Mem.Vec)
            outer = pl.tile.slice(parent, [8, 64], [0, 1], valid_shape=[8, 56])
            for col in pl.range(0, 56, 8):
                chunk = pl.tile.slice(outer, [8, 8], [0, col])
                product = pl.tile.mul(chunk, chunk)
                out = pl.tile.store(product, [0, col], out)
            return out

    pto = _emit(PartialWindow, backend.BackendType.Ascend950, strategy=strategy)
    (extract,) = [line for line in pto.splitlines() if "pto.textract " in line]
    assert "rows=8, cols=96" in extract
    (binary,) = [line for line in pto.splitlines() if "pto.tmul " in line]
    assert re.search(r"ins\((%\w+), \1 :", binary)


@pytest.mark.parametrize(
    ("target", "op", "dtype", "rows", "cols", "specialize"),
    [
        (backend.BackendType.Ascend950, "add", "FP32", 16, 64, True),
        (backend.BackendType.Ascend950, "mul", "FP16", 16, 64, True),
        (backend.BackendType.Ascend950, "sub", "FP32", 8, 8, True),
        (backend.BackendType.Ascend950, "add", "FP32", 9, 8, False),  # Unproven final register read.
        (backend.BackendType.Ascend950, "add", "FP32", 8, 512, False),  # Throughput limited.
        (backend.BackendType.Ascend910, "mul", "FP16", 16, 64, False),
    ],
)
def test_same_handle_binary(target, op, dtype, rows, cols, specialize):
    tensor = f"pl.Tensor[[{rows}, {cols}], pl.{dtype}]"
    program = pl.parse_program(f"""
@pl.program
class Binary:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: {tensor}, out: pl.Out[{tensor}]) -> {tensor}:
        a = pl.load(x, [0, 0], [{rows}, {cols}], target_memory=pl.Mem.Vec)
        result = pl.tile.{op}(a, a)
        return pl.store(result, [0, 0], out)
""")
    pto = _emit(program, target)
    (binary,) = [line for line in pto.splitlines() if f"pto.t{op} ins(" in line]
    # A repeated input needs one view. The store must still use the original output handle.
    assert re.search(r"ins\((%\w+), \1 :", binary)
    if specialize:
        assert binary.count(f"v_row={rows}, v_col={cols}") == 3
        assert pto.count("pto.treshape ") == 2
        (store,) = [line for line in pto.splitlines() if "pto.tstore " in line]
        assert "v_row=?, v_col=?" in store
    else:
        # The A2/A3 Buffer emitter can already declare static rectangles.
        # It must not get the new A5 operation-local alias transformation.
        assert "pto.treshape " not in pto
        if target == backend.BackendType.Ascend950:
            assert binary.count("v_row=?, v_col=?") == 3


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_dynamic_join_keeps_runtime_validity(planner):
    @pl.program
    class DynamicJoin:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16, 64], pl.FP32],
            rows: pl.Scalar[pl.INDEX],
            flag: pl.Scalar[pl.INT32],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ) -> pl.Tensor[[16, 64], pl.FP32]:
            a = pl.load(x, [0, 0], [16, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Vec)
            if flag == 0:
                value = pl.yield_(pl.tile.add(a, a))
            else:
                value = pl.yield_(pl.tile.mul(a, a))
            final = pl.tile.add(value, value)
            return pl.store(final, [0, 0], out)

    pto = _emit(DynamicJoin, backend.BackendType.Ascend950, planner)
    calls = [line for line in pto.splitlines() if "pto.tadd " in line or "pto.tmul " in line]
    assert len(calls) == 3
    assert all("full_width" not in line and "v_row=16, v_col=64" not in line for line in calls)


def test_validity_change_through_alias_blocks_static_views():
    @pl.program
    class Updated:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[16, 64], pl.FP32],
            rows: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ) -> pl.Tensor[[16, 64], pl.FP32]:
            a = pl.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
            pl.tile.set_validshape(a, rows, 64)
            result = pl.tile.add(a, a)
            return pl.store(result, [0, 0], out)

    pto = _emit(Updated, backend.BackendType.Ascend950)
    assert "pto.set_validshape " in pto
    (binary,) = [line for line in pto.splitlines() if "pto.tadd " in line]
    assert binary.count("v_row=?, v_col=?") == 3


@pytest.mark.parametrize(
    ("case", "specialize"),
    [
        ("baseline", True),
        ("recycled", True),
        ("other_width", True),
        ("direct", False),
        ("alias", False),
        ("backedge", False),
        ("loop_control", True),
    ],
)
def test_reused_address_preserves_independent_descriptor_validity(case, specialize):
    dtype, cols = ("FP16", 128) if case == "other_width" else ("FP32", 64)
    previous_extent = f"pl.Tensor[[16, {cols}], pl.{dtype}]"
    prev_update = (
        f"pl.tile.set_validshape(prev, valid, {cols})" if case in ("recycled", "other_width") else ""
    )
    update = {
        "direct": "pl.tile.set_validshape(a, 16, valid)",
        "alias": "other = a\npl.tile.set_validshape(other, valid, 64)",
    }.get(case, "")
    body = "result = pl.tile.add(a, a)\nout = pl.tile.store(result, [0, 0], out)"
    if case in ("backedge", "loop_control"):
        if case == "backedge":
            body += "\npl.tile.set_validshape(a, valid, 64)"
        body = f"for i in pl.range(2):\n{indent(body, '    ')}"

    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, earlier: {previous_extent}, x: pl.Tensor[[16, 64], pl.FP32], valid: pl.Scalar[pl.INDEX],
               previous_out: pl.Out[{previous_extent}],
               out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]
    ) -> tuple[{previous_extent}, pl.Tensor[[16, 64], pl.FP32]]:
        prev = pl.tile.load(earlier, [0, 0], [16, {cols}], target_memory=pl.Mem.Vec)
        {prev_update}
        previous_out = pl.tile.store(prev, [0, 0], previous_out)
        a = pl.tile.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
{indent(update, "        ")}
{indent(body, "        ")}
        return previous_out, out
""")
    pto = _emit(program, backend.BackendType.Ascend950)
    # Memory reuse gives both loads the same address. Only a change to the
    # later descriptor itself, including on a loop backedge, blocks the view.
    (prev_addr,) = re.findall(r"%prev\w* = pto.alloc_tile addr = (%\w+)", pto)
    (current_addr,) = re.findall(r"%a\w* = pto.alloc_tile addr = (%\w+)", pto)
    assert prev_addr == current_addr
    (binary,) = [line for line in pto.splitlines() if "pto.tadd " in line]
    assert binary.count("v_row=16, v_col=64") == (3 if specialize else 0)


@pytest.mark.parametrize("target", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
@pytest.mark.parametrize(("source", "destination"), [("FP32", "BF16"), ("FP16", "FP32")])
def test_native_nd_cast_consumes_pitched_subview(target, source, destination):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[8, 96], pl.{source}],
               out: pl.Out[pl.Tensor[[8, 32], pl.{destination}]]) -> pl.Tensor[[8, 32], pl.{destination}]:
        parent = pl.tile.load(x, [0, 0], [8, 96], target_memory=pl.Mem.Vec)
        window = pl.tile.slice(parent, [8, 32], [0, 16])
        result = pl.tile.cast(window, pl.{destination})
        return pl.tile.store(result, [0, 0], out)
""")
    pto = _emit(program, target)
    (view,) = re.findall(r"(%\w+) = pto.subview ", pto)
    assert re.search(rf"pto.tcvt ins\({re.escape(view)}\b", pto)
    assert "pto.textract " not in pto
