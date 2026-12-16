# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A Vec TMOV destination window is independent of the source pitch."""

import re

import pypto.language as pl
import pytest
from pypto import backend, codegen, ir, passes
from pypto.backend import pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


@pytest.mark.parametrize("column", [False, True], ids=["int32-row", "fp32-column"])
@pytest.mark.parametrize(
    ("length", "pitch", "offset", "step", "diagnostic"),
    [
        pytest.param(8, 16, 8, 0, None, id="overaligned-source"),
        pytest.param(5, 8, 8, 0, None, id="partial-block"),
        pytest.param(5, 8, 11, 0, "Vec window exceeds the destination", id="partial-block-overrun"),
        pytest.param(5, 8, 0, 8, None, id="aligned-dynamic-window"),
        pytest.param(5, 8, 0, 1, "provably 32-byte-aligned dynamic offset", id="unproven-dynamic-window"),
        pytest.param(8, 16, 0, 1, None, id="whole-block-dynamic-window"),
    ],
)
def test_pitched_vec_assemble_window(tmp_path, column, length, pitch, offset, step, diagnostic):
    src_shape = [length, 1] if column else [1, length]
    dst_shape = [16, 1] if column else [1, 16]
    row_origin, col_origin = (offset, 0) if column else (0, offset)
    row_step, col_step = (step, 0) if column else (0, step)
    dtype = pl.FP32 if column else pl.INT32
    row_stride, col_stride = (1, pitch) if column else (pitch, 1)

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            x: pl.Tensor[src_shape, dtype],
            initial: pl.Tensor[dst_shape, dtype],
            idx: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[dst_shape, dtype]],
        ) -> pl.Tensor[dst_shape, dtype]:
            target = pl.tile.load(initial, [0, 0], dst_shape, target_memory=pl.Mem.Vec)
            source: pl.Tile[src_shape, dtype, pl.Mem.Vec, pl.TileView(stride=[row_stride, col_stride])] = (
                pl.tile.load(x, [0, 0], src_shape, target_memory=pl.Mem.Vec)
            )
            result = pl.tile.assemble(
                target, source, [row_origin + idx * row_step, col_origin + idx * col_step]
            )
            return pl.tile.store(result, [0, 0], out)

    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    with passes.PassContext([], enable_buffer_ir=False):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
        if diagnostic:
            with pytest.raises(ValueError, match=diagnostic):
                codegen.PTOCodegen().generate(optimized)
            return
        mlir = codegen.PTOCodegen().generate(optimized)

    window = next(line for line in mlir.splitlines() if " = pto.subview " in line)
    assert ("sizes [8, 1]" if column else "sizes [1, 8]") in window
    move = next(line for line in mlir.splitlines() if "pto.tmov ins" in line)
    source_type, destination_type = move.split("outs(")
    assert (f"rows={pitch}, cols=1," if column else f"rows=1, cols={pitch},") in source_type
    assert ("rows=8, cols=1," if column else "rows=1, cols=8,") in destination_type
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    assert "TMOV(" in pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("authored_nz", [False, True], ids=["solver-repack", "authored-nz"])
def test_dynamic_bf16_insert_extends_partial_mat(tmp_path, authored_nz):
    # k=0 writes within the valid rows; k=1 writes into the second half of
    # the same allocation. The source extent and destination pitch stay fixed.
    producer = (
        "pl.tile.move(nd, target_memory=pl.Mem.Vec, "
        "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)"
        if authored_nz
        else "nd"
    )
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(k: pl.Scalar[pl.INDEX]):
    nd = pl.tile.full([16, 128], pl.BF16, 1)
    parent = pl.tile.create([32, 128], pl.BF16, target_memory=pl.Mem.Mat)
    partial = pl.tile.set_validshape(parent, 16, 128)
    source = {producer}
    result = pl.tile.assemble(partial, source, [(k % 2) * 16, 0])
""")
    assert isinstance(function, ir.Function)
    target = backend.BackendType.Ascend950
    backend.reset_for_testing()
    backend.set_backend_type(target)
    strategy = OptimizationStrategy.Default if authored_nz else OptimizationStrategy.AutoLayout
    with passes.PassContext([], _backend=backend.get_backend_instance(target)):
        optimized = PassManager.get_strategy(strategy).run_passes(
            ir.Program([function], "Insert", ir.Span.unknown())
        )
        mlir = codegen.PTOCodegen().generate_bundle(optimized, emit_source_loc=False).caller_source
    row = re.search(r"(%\w+) = arith.muli .*%c16_index : index", mlir)
    assert row
    insert = next(line for line in mlir.splitlines() if "pto.tinsert ins(" in line)
    assert f", {row.group(1)}, %c0_index :" in insert
    assert "loc=vec, dtype=bf16, rows=16, cols=128" in insert
    assert "blayout=col_major, slayout=row_major" in insert
    assert "loc=mat, dtype=bf16, rows=32, cols=128" in insert
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable")
    assert "TINSERT(" in pto_backend._compile_pto_module(mlir, "kernel", str(tmp_path))
