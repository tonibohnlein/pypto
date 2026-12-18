# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile issue #3049 without copying either live If input."""

import re
import subprocess

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _get_ptoas_flags
from pypto.pypto_core import codegen
from pypto.runtime import ExecutionMode


@pl.jit.incore
def mat_phi_core(
    x: pl.Tensor[[32, 16], pl.BF16],
    y: pl.Tensor[[16, 16], pl.BF16],
    flag: pl.Tensor[[1], pl.INT32],
    out: pl.Out[pl.Tensor[[48, 16], pl.FP32]],
):
    a = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
    b = pl.load(x, [16, 0], [16, 16], target_memory=pl.Mem.Mat)
    rhs = pl.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
    if pl.read(flag, [0]) > 0:
        selected = pl.yield_(a)
    else:
        selected = pl.yield_(b)
    product = pl.matmul(selected, rhs, out_dtype=pl.FP32)
    pl.store(product, [0, 0], out)
    # Both inputs remain live after selection, so their storage must stay distinct.
    keep_a = pl.matmul(a, rhs, out_dtype=pl.FP32)
    pl.store(keep_a, [16, 0], out)
    keep_b = pl.matmul(b, rhs, out_dtype=pl.FP32)
    pl.store(keep_b, [32, 0], out)
    return out


@pl.jit
def mat_phi(
    x: pl.Tensor[[32, 16], pl.BF16],
    y: pl.Tensor[[16, 16], pl.BF16],
    flag: pl.Tensor[[1], pl.INT32],
    out: pl.Out[pl.Tensor[[48, 16], pl.FP32]],
):
    with pl.spmd(1):
        out = mat_phi_core(x, y, flag, out)
    return out


@pytest.mark.parametrize(
    "planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS]
)
@pytest.mark.parametrize("enable_buffer_ir", [False, True], ids=["tile", "buffer"])
def test_if_selection_does_not_copy_live_inputs(
    tmp_path, ascend_backend, pass_verification_instruments, planner, enable_buffer_ir
):
    """Keep the public producer/consumer order and compile the resulting PTO."""
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is unavailable")
    with passes.PassContext(
        pass_verification_instruments, memory_planner=planner, enable_buffer_ir=enable_buffer_ir
    ):
        ir.compile(
            mat_phi.specialize(),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend910,
            execution_mode=ExecutionMode.ONBOARD,
            dump_passes=True,
            skip_ptoas=True,
        )
    kernels = list(tmp_path.rglob("*.pto"))
    assert kernels
    for kernel in kernels:
        for line in kernel.read_text().splitlines():
            if "pto.tmov" in line:
                spaces = re.findall(r"\bloc\s*=\s*(\w+)", line)
                assert len(spaces) == 2 and spaces[0] != spaces[1], line
        result = subprocess.run(
            [binary, str(kernel), "-o", str(kernel.with_suffix(".checked.cpp")), *_get_ptoas_flags(planner)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr


_LOOP_JOIN = """@pl.function(type=pl.FunctionType.AIC)
def main(x: pl.Tensor[[32, 32], pl.BF16], flag: pl.Scalar[pl.BOOL],
         out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
    for i in pl.range(2):
        if flag:
            a = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
            w = pl.yield_(a)
        else:
            b = pl.load(x, [16, 0], [16, 32], target_memory=pl.Mem.Mat)
            w = pl.yield_(b)
        lhs = pl.tile.extract(w, 0, 0, [16, 16], target_memory=pl.Mem.Left)
        rhs = pl.tile.extract(w, 0, 16, [16, 16], target_memory=pl.Mem.Right)
        c = pl.tile.matmul(lhs, rhs)
        t = pl.store(c, [0, 0], out)
    return out
"""


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("enable_buffer_ir", [False, True], ids=["tile", "buffer"])
def test_loop_local_mat_branches_share_destination(
    tmp_path, ascend_backend, pass_verification_instruments, planner, enable_buffer_ir
):
    """Two private Mat producers can load directly into the conditional destination."""
    with passes.PassContext(
        pass_verification_instruments, memory_planner=planner, enable_buffer_ir=enable_buffer_ir
    ):
        func = pl.parse(_LOOP_JOIN)
        assert isinstance(func, ir.Function)
        program = ir.Program([func], "main", func.span)
        result = ir.PassManager(ir.OptimizationStrategy.Default).run_passes(program)
        text = codegen.PTOCodegen().generate(result, emit_tile_addr=True, emit_source_loc=False)
    assert text.count("pto.tload") == 2
    assert "pto.tmov" not in text
    binary = find_ptoas_binary()
    if binary is not None:
        kernel = tmp_path / "mat_join.pto"
        kernel.write_text(text)
        subprocess.run(
            [binary, str(kernel), "-o", str(kernel.with_suffix(".cpp")), *_get_ptoas_flags(planner)],
            check=True,
            timeout=60,
        )


@pytest.mark.parametrize("protected", ["pin", "view"])
def test_loop_local_mat_join_respects_storage_contract(ascend_backend, protected):
    """Keep the original base for an explicitly bound producer or an aliasing view."""
    if protected == "pin":
        source = _LOOP_JOIN.replace(
            "b = pl.load",
            'b: pl.Tile[[16, 32], pl.BF16, pl.MemRef("specific"), pl.Mem.Mat] = pl.load',
        )
    else:
        source = _LOOP_JOIN.replace(
            "w = pl.yield_(b)", "view = pl.tile.reshape(b, [16, 32])\n            w = pl.yield_(view)"
        )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        func = pl.parse(source)
        assert isinstance(func, ir.Function)
        program = ir.Program([func], "main", func.span)
        pipeline = ir.PassManager(ir.OptimizationStrategy.Default)
        for name, step in zip(pipeline.pass_names, pipeline.passes, strict=True):
            program = step(program)
            if name == "MaterializeSemanticAliases":
                break

    bases = {}

    class CollectBases(ir.IRVisitor):
        def visit_assign_stmt(self, op):
            tile = op.var.type
            if isinstance(tile, ir.TileType) and tile.memref is not None:
                bases[op.var.name_hint] = tile.memref.base_.name_hint
            super().visit_assign_stmt(op)

    main = program.get_function("main")
    assert main is not None
    CollectBases().visit_stmt(main.body)
    assert bases["a__ssa_v0"] != bases["b__ssa_v0"]
    if protected == "pin":
        assert bases["b__ssa_v0"] == "specific"
    else:
        assert bases["view__ssa_v0"] == bases["b__ssa_v0"]
