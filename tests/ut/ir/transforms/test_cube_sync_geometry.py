# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A2/A3 Cube placement, active extents and native stage overlap."""

import pytest
from pypto import codegen, ir, passes, testing
from pypto import language as pl
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.ir.pass_manager import PassManager

from .sync_closed_command_oracle import ClosedCommands, assert_payload_hazards
from .test_compact_sync_analysis import placed_tile

pytestmark = pytest.mark.usefixtures("ascend_backend")
SPAN = ir.Span.unknown()


def dims(*items):
    return ir.MakeTuple([ir.ConstInt(item, ir.DataType.INDEX, SPAN) for item in items], SPAN)


def issue(name, *args):
    return ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), SPAN), SPAN)


def leaf(body, params=()):
    return ir.Function(
        "cube_geometry",
        list(params),
        [],
        ir.SeqStmts([*body, ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def row_stage(neighbor_addr):
    row, boxed = ir.TileLayout.row_major, ir.TileLayout.col_major
    mat, left, fp = ir.MemorySpace.Mat, ir.MemorySpace.Left, ir.DataType.FP16
    # At active K=144 the source formally has 288 valid bytes. Native
    # TExtractToAVector rounds the transfer to a 512-byte block.
    staged = ir.BufferType([1, 512], fp, mat, [1, 144], row, ir.TileLayout.none_box)
    target = ir.BufferType([1, 512], fp, left, [1, 144], boxed, row)
    neighbor = ir.BufferType([1, 256], fp, mat, [1, 256], row, ir.TileLayout.none_box)
    a = ir.Var("a", ir.TensorType([1, 256], fp), SPAN)
    b = ir.Var("b", ir.TensorType([1, 256], fp), SPAN)
    src, a_alloc = placed_tile("src", staged, 0, SPAN)
    dst, b_alloc = placed_tile("dst", target, 0, SPAN)
    seed, seed_alloc = placed_tile("seed", neighbor, 0, SPAN)
    other, n_alloc = placed_tile("next", neighbor, neighbor_addr, SPAN)
    ops = [
        issue("buffer.load", a, dims(0, 0), dims(1, 256), seed),
        issue("buffer.copy", src, dst),
        issue("buffer.load", b, dims(0, 0), dims(1, 256), other),
    ]
    return leaf([a_alloc, b_alloc, seed_alloc, n_alloc, *ops], [a, b])


class StageReplay(ClosedCommands):
    def memory_footprint(self, call, env):
        name = call.op.name
        if name not in ("buffer.load", "buffer.copy"):
            return super().memory_footprint(call, env)

        def window(operand, width):
            space, base, *_ = self.storage[operand]
            return frozenset((space, address) for address in range(base, base + width))

        if name == "buffer.load":
            src, _, shape, dst = call.args
            width = shape.elements[1].value * 2
            pipe, direction = ir.PipeType.MTE2, (window(src, width), window(dst, width))
        else:
            src, dst = call.args
            block = 512
            pipe, direction = ir.PipeType.MTE1, (window(src, block), window(dst, block))
        return pipe, *direction, (name, self.signature(src), self.signature(dst)), None


def emit_native(function, tmp_path, *, ptoas_sync=False):
    program = ir.Program([function], "CubeGeometry", SPAN)
    text = codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    source, output = tmp_path / "cube.pto", tmp_path / "cube.cpp"
    source.write_text(text)
    _run_ptoas(
        str(source),
        str(output),
        ["--pto-level=level3", "--pto-arch=a2", f"--enable-insert-sync={str(ptoas_sync).lower()}"],
    )
    return text, output.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("neighbor_addr", [384, 512], ids=["rounded-block-overlap", "neighbor"])
def test_row_stage_wait_uses_native_rounded_byte_window(neighbor_addr, tmp_path):
    original = row_stage(neighbor_addr)
    expected = StageReplay(original, {}, range(8))
    expected.run()
    overlap = expected.payloads[1][2] & expected.payloads[2][3]
    assert len(overlap) == 512 - neighbor_addr
    program = ir.Program([original], "Stage", SPAN)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
        assert report["attempts"][0]["stage"] == "analysis"
        realized = passes.realize_sync()(program)[original.name]
    assert realized.attrs["pypto_autosync"]
    assert realized.attrs["autosync_analysis_policy"] == "conservative_prefix"
    actual = StageReplay(realized, {}, range(8))
    order = actual.run()
    assert actual.payloads == expected.payloads
    assert_payload_hazards(expected.payloads, order)
    assert ((("payload", 1, "C"), ("payload", 2, "I")) in order) == bool(overlap)
    text, cpp = emit_native(realized, tmp_path)
    assert text.count("pto.tmov ") == 1
    assert text.count("pto.set_flag") == 1 + bool(overlap)
    assert cpp.count("TMOV(") == 1


def cube_product(*, active_m=12, active_k=24, right_active_k=24, left_address=0):
    fp = ir.DataType.FP16
    col, row = ir.TileLayout.col_major, ir.TileLayout.row_major
    mat, left, right, acc = (
        ir.MemorySpace.Mat,
        ir.MemorySpace.Left,
        ir.MemorySpace.Right,
        ir.MemorySpace.Acc,
    )
    a = ir.Var("a", ir.TensorType([16, 32], fp), SPAN)
    b = ir.Var("b", ir.TensorType([32, 16], fp), SPAN)
    o = ir.Var("o", ir.TensorType([16, 16], ir.DataType.FP32), SPAN)

    def alloc(name, space, shape, valid, base, dtype=fp):
        major, minor = (row, col) if space == right else (col, row)
        return placed_tile(
            name,
            ir.BufferType(shape, dtype, space, valid, major, minor, 1024 if space == acc else 512),
            base,
            SPAN,
        )

    am, d_am = alloc("am", mat, [16, 32], [active_m, active_k], 0)
    bm, d_bm = alloc("bm", mat, [32, 16], [right_active_k, 8], 1024)
    al, d_al = alloc("al", left, [16, 32], [active_m, active_k], left_address)
    br, d_br = alloc("br", right, [32, 16], [right_active_k, 8], 0)
    co, d_co = alloc("co", acc, [16, 16], [active_m, 8], 0, ir.DataType.FP32)
    body = [
        d_am,
        d_bm,
        d_al,
        d_br,
        d_co,
        issue("buffer.load", a, dims(0, 0), dims(active_m, active_k), am),
        issue("buffer.load", b, dims(0, 0), dims(right_active_k, 8), bm),
        issue("buffer.copy", am, al),
        issue("buffer.copy", bm, br),
        issue("buffer.matmul", al, br, co),
        issue("buffer.store", co, dims(0, 0), dims(active_m, 8), o),
    ]
    return leaf(body, [a, b, (o, ir.ParamDirection.Out)])


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("active_m", [1, 12], ids=["padded-active-one", "tail"])
def test_active_cube_tail_emits_tmatmul(active_m, tmp_path):
    original = cube_product(active_m=active_m)
    program = ir.Program([original], "Product", SPAN)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
        assert report["attempts"][0]["stage"] == "analysis"
        assert "fully valid byte-addressable rank-two buffers" in report["attempts"][0]["reason"]
        realized = passes.realize_sync()(program)[original.name]
    assert realized.attrs["pypto_autosync"]
    reference = ClosedCommands(original, {}, range(8))
    reference.run()
    replay = ClosedCommands(realized, {}, range(8))
    order = replay.run()
    assert replay.payloads == reference.payloads
    assert_payload_hazards(reference.payloads, order)
    text, cpp = emit_native(realized, tmp_path)
    assert "pto.tmatmul " in text
    assert "TMATMUL(" in cpp
    assert f"rows=16, cols=32, v_row={active_m}, v_col=24" in text
    assert "v_row=24, v_col=8" in text


@pytest.mark.parametrize(
    "options, reason",
    [({"right_active_k": 16}, "matching valid K"), ({"left_address": 128}, "512-byte aligned Left address")],
)
def test_invalid_cube_product_has_specific_diagnostic(options, reason):
    original = cube_product(**options)
    program = ir.Program([original], "InvalidProduct", SPAN)
    with pytest.raises((ValueError, RuntimeError), match=reason):
        codegen.PTOCodegen().generate(program, emit_tile_addr=True)


GEMV_SOURCE = """
@pl.program
class Gemv:
    @pl.function(type=pl.FunctionType.InCore)
    def gemv(self, a: pl.Tensor[[1, 128], pl.FP32],
             b: pl.Tensor[[128, 64], pl.FP32],
             o: pl.Out[pl.Tensor[[1, 64], pl.FP32]]) -> pl.Tensor[[1, 64], pl.FP32]:
        lhs = pl.load(a, [0, 0], [1, 128], target_memory=pl.MemorySpace.Mat)
        rhs = pl.load(b, [0, 0], [128, 64], target_memory=pl.MemorySpace.Mat)
        result = pl.tile.gemv(lhs, rhs)
        return pl.store(result, [0, 0], o)
"""


@pytest.mark.ptoas_compile
def test_one_row_gemv_keeps_tile_native_route(tmp_path):
    authored = pl.parse_program(GEMV_SOURCE)
    with passes.PassContext([], enable_pypto_autosync=True, enable_buffer_ir=True):
        manager = PassManager.get_strategy(ir.OptimizationStrategy.Default)
        program = manager.run_passes(authored)
    (function,) = [f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC]
    assert not function.attrs.get("pypto_autosync")
    assert function.attrs["buffer_admission_stage"] == "SelectBufferIRFunctions"
    assert function.attrs["buffer_admission_property"] == "type_layout"
    assert function.attrs["buffer_admission_operation"] == "Var"
    text, cpp = emit_native(function, tmp_path, ptoas_sync=True)
    assert "pto.tgemv " in text
    assert "TGEMV(" in cpp


MX_SOURCE = """
@pl.program
class Mx:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, 64], pl.FP8E4M3FN], b: pl.Tensor[[64, 32], pl.FP8E4M3FN],
               sa: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
               sb: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
               out: pl.Out[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
        lhs = pl.load(a, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        rhs = pl.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        ls = pl.load(sa, [0, 0], [16, 2], target_memory=pl.Mem.Mat)
        rs = pl.load(sb, [0, 0], [2, 32], target_memory=pl.Mem.Mat)
        product = pl.tile.matmul_mx(lhs, ls, rhs, rs)
        return pl.store(product, [0, 0], out)
"""


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_mx_stays_with_existing_target_route(ascend_backend):
    authored = pl.parse_program(MX_SOURCE)
    with passes.PassContext([], enable_pypto_autosync=True, enable_buffer_ir=True):
        manager = PassManager.get_strategy(ir.OptimizationStrategy.Default)
        if ascend_backend == BackendType.Ascend910:
            with pytest.raises(ValueError, match=r"tile.matmul_mx is only supported on.*Ascend950"):
                manager.run_passes(authored)
            return
        program = manager.run_passes(authored)
    (function,) = [f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC]
    assert not function.attrs["pypto_autosync"]
    assert function.attrs["buffer_admission_stage"] == "SelectBufferIRFunctions"
    assert function.attrs["buffer_admission_property"] == "target_architecture"
    mlir = codegen.PTOCodegen().generate(program, emit_tile_addr=True)
    (mx,) = [line for line in mlir.splitlines() if "pto.tmatmul.mx " in line]
    assert mx.count("loc=scaling") == 2
