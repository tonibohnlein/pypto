# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the native A2/A3 select family with explicit placed operands."""

import pytest
from pypto import codegen, ir, passes, testing
from pypto import language as pl
from pypto.ir.pass_manager import PassManager

from .sync_closed_command_oracle import ClosedCommands, assert_payload_hazards
from .test_compact_sync_analysis import placed_tile
from .test_cube_sync_geometry import SPAN, dims, emit_native

pytestmark = pytest.mark.usefixtures("ascend_backend")


def issue(name, *args, **attrs):
    return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), attrs, ir.VoidType(), SPAN), SPAN)


def placed_select(form, *, width=64, column=None, unknown=False, scratch_alias=False, reshape=False):
    vec = ir.MemorySpace.Vec
    fp32 = ir.DataType.FP32
    lhs_cols = max(128, 2 * width) if form != "dense" else width
    a_global = ir.Var("a", ir.TensorType([2, lhs_cols], fp32), SPAN)
    b_global = ir.Var("b", ir.TensorType([2, width], fp32), SPAN)
    out = ir.Var("out", ir.TensorType([1, width], fp32), SPAN)
    body = []

    def buf(name, dtype, shape, valid, address):
        kind = ir.BufferType(shape, dtype, vec, valid)
        var, stmt = placed_tile(name, kind, address, SPAN)
        if unknown and name == "lhs":
            stmt = ir.AssignStmt(var, ir.Call(ir.get_op("buffer.alloc"), [dims()], kind, SPAN), SPAN)
        body.append(stmt)
        return var

    shape = [2, width]
    lhs_valid = [2, lhs_cols] if form != "different" else shape
    lhs = buf("lhs", fp32, [2, lhs_cols], lhs_valid, 0)
    rhs_address = max(2048, lhs_cols * 8)
    mask_address = rhs_address + max(2048, width * 8)
    dst_address = mask_address + 2048
    rhs = buf("rhs", fp32, shape, shape, rhs_address)
    mask = buf("mask", ir.DataType.UINT8, [2, 32], [2, width // 8], mask_address)
    tmp = buf("tmp", ir.DataType.UINT32, [1, 16], [1, 16], mask_address + (0 if scratch_alias else 256))
    dst_cols = 128 if form == "different" else width
    dst = buf("dst", fp32, [2, dst_cols], shape, dst_address)
    access = buf("store_row", fp32, [1, width], [1, width], dst_address + dst_cols * 4)
    body += [
        issue("buffer.load", a_global, dims(0, 0), dims(*lhs_valid), lhs),
        issue("buffer.load", b_global, dims(0, 0), dims(*shape), rhs),
    ]
    piece = lhs
    if form == "subview":
        piece = ir.Var("piece", rhs.type, SPAN)
        view = ir.Call(
            ir.get_op("buffer.subview"), [lhs, dims(0, width if column is None else column)], piece.type, SPAN
        )
        body.append(ir.AssignStmt(piece, view, SPAN))
    if reshape:
        reshaped = ir.Var("reshaped", piece.type, SPAN)
        reshape_view = ir.Call(ir.get_op("buffer.reshape"), [piece], reshaped.type, SPAN)
        body.append(ir.AssignStmt(reshaped, reshape_view, SPAN))
        piece = reshaped
    body += [
        issue("buffer.cmp", rhs, rhs, mask, cmp_type=0),
        issue("buffer.sel", mask, piece, rhs, tmp, dst),
        issue("buffer.store", access, dims(0, 0), dims(1, width), out),
        ir.ReturnStmt([], SPAN),
    ]
    function = ir.Function(
        "partial_select",
        [a_global, b_global, (out, ir.ParamDirection.Out)],
        [],
        ir.SeqStmts(body, SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return function


class SelectReplay(ClosedCommands):
    """Infer independent pinned ISA bytes, with parent pitch for the sliced input."""

    def __init__(self, function):
        super().__init__(function, {}, range(8))
        self.slice_pitches = {}

    def assign(self, statement, env):
        call = statement.value
        if isinstance(call, ir.Call) and call.op.name == "buffer.subview":
            parent, offsets = call.args
            space, base, _, pitch, item = self.storage[parent]
            row, col = [part.value for part in offsets.elements]
            self.slice_pitches[statement.var] = pitch * item
            self.storage[statement.var] = (
                space,
                base + (row * pitch + col) * item,
                *statement.var.type.shape,
                item,
            )
            return
        super().assign(statement, env)

    def compute_footprint(self, call, env):
        def rows(var, count, width, pitch=None):
            space, base, _, physical_cols, item_bytes = self.storage[var]
            stride = physical_cols * item_bytes if pitch is None else pitch
            return frozenset((space, base + r * stride + byte) for r in range(count) for byte in range(width))

        if call.op.name == "buffer.cmp":
            a, b, mask = call.args
            # Vcmp produces one packed bit per input lane in each row.
            bits = a.type.valid_shape[1]
            footprint = rows(a, 2, bits * 4) | rows(b, 2, bits * 4), rows(mask, 2, bits // 8)
        elif call.op.name == "buffer.sel":
            mask, a, b, tmp, dst = call.args
            active = dst.type.valid_shape[1]
            # FP32 TPARTSEL uses two uint32 scalar-address scratch slots.
            footprint = (
                rows(mask, 2, active // 8)
                | rows(a, 2, active * 4, self.slice_pitches.get(a))
                | rows(b, 2, active * 4),
                rows(tmp, 1, 8) | rows(dst, 2, active * 4),
            )
        else:
            return super().compute_footprint(call, env)
        return (
            ir.PipeType.V,
            *footprint,
            (call.op.name, tuple(self.signature(arg) for arg in call.args)),
            None,
        )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "form,width",
    [("dense", 64), ("subview", 64), ("different", 64), ("subview", 256)],
    ids=["dense", "matching-type-subview", "different-capacities", "four-repeats"],
)
def test_native_select_variants_keep_mask_and_destination_hazards(form, width, tmp_path):
    original = placed_select(form, width=width)
    program = ir.Program([original], "Select", SPAN)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        realized = passes.realize_sync()(program)[original.name]
    assert realized.attrs["pypto_autosync"], realized.attrs
    replay = SelectReplay(realized)
    order = replay.run()
    expected = SelectReplay(original)
    expected.run()
    assert replay.payloads == expected.payloads
    assert_payload_hazards(expected.payloads, order)
    assert (("payload", 2, "C"), ("payload", 3, "I")) in order
    assert (("payload", 3, "C"), ("payload", 4, "I")) in order
    text, cpp = emit_native(realized, tmp_path)
    if form == "dense":
        assert "pto.tsel " in text and "TSEL(" in cpp
    else:
        assert "pto.tpartsel " in text and "TPARTSEL(" in cpp
    if form == "subview":
        assert "pto.subview " in text
        (selection,) = [line for line in text.splitlines() if "pto.tpartsel " in line]
        assert selection.count(f"dtype=f32, rows=2, cols={width},") == 3
        assert f"float, 2, {2 * width}, BLayout::RowMajor, 2, {width}," in cpp
    if form == "different":
        [[_, _, _, written]] = [payload for payload in expected.payloads if payload[0][0] == "buffer.sel"]
        assert (ir.MemorySpace.Vec, 6144 + 255) in written
        assert (ir.MemorySpace.Vec, 6144 + 256) not in written


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"width": 32}, "complete 64-lane repeats"),
        ({"column": 1}, "placed aligned Vec origins"),
        ({"unknown": True}, "provably disjoint constant addresses"),
        ({"scratch_alias": True}, "disjoint placed source and destination"),
    ],
)
def test_partial_select_has_explicit_reason_for_unqualified_operands(options, reason):
    original = placed_select("subview", **options)
    program = ir.Program([original], "UnqualifiedSelect", SPAN)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
    assert not report["function"].attrs["pypto_autosync"]
    assert any(reason in attempt.get("reason", "") for attempt in report["attempts"]), report["attempts"]


@pytest.mark.parametrize("form", ["dense", "subview", "padded"])
def test_tile_and_buffer_select_use_same_physical_variant(form):
    lhs_columns = 128 if form == "subview" else 64
    lhs_operand = "piece" if form == "subview" else "wide"
    rhs_operand = "padded" if form == "padded" else "rhs"
    setup = {
        "dense": "",
        "subview": "piece = pl.tile.slice(wide, [2, 64], [0, 64])",
        "padded": "padded = pl.tile.fillpad(rhs, pad_value=pl.PadValue.zero)",
    }[form]
    source = f"""
@pl.program
class Select:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[2, {lhs_columns}], pl.FP32], b: pl.Tensor[[2, 64], pl.FP32],
               o: pl.Out[pl.Tensor[[2, 64], pl.FP32]]) -> pl.Tensor[[2, 64], pl.FP32]:
        wide = pl.load(a, [0, 0], [2, {lhs_columns}])
        rhs = pl.load(b, [0, 0], [2, 64])
        {setup}
        pred = pl.tile.cmps(rhs, 0.0, cmp_type=0)
        result = pl.tile.select(pred, {lhs_operand}, {rhs_operand})
        return pl.store(result, [0, 0], o)
"""
    original = pl.parse_program(source)
    generator = codegen.PTOCodegen()
    programs = []
    for enable_buffer in [False, True]:
        with passes.PassContext([], enable_buffer_ir=enable_buffer):
            manager = PassManager.get_strategy(ir.OptimizationStrategy.Default)
            program = manager.run_passes(original)
        function = next(fn for fn in program.functions.values() if fn.func_type == ir.FunctionType.AIV)
        assert (function.ir_stage == ir.FunctionIRStage.Buffer) == enable_buffer, function.attrs
        programs.append(program)

    # A lowered, placed select carries a real ownership decision from RealizeSync.
    placed = placed_select(form if form != "padded" else "different")
    input_program = ir.Program([placed], "OwnedSelect", SPAN)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        owned = passes.realize_sync()(input_program)
    assert owned[placed.name].attrs["pypto_autosync"]

    opcode = "pto.tsel" if form == "dense" else "pto.tpartsel"
    for program in [*programs, owned, *programs]:
        code = generator.generate(program, emit_tile_addr=True, emit_source_loc=False)
        assert code == codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
        assert f"{opcode} ins(" in code


def test_reused_buffer_emitter_tracks_subview_backing_through_reshape():
    generator = codegen.PTOCodegen()
    for form, opcode in [("subview", "tpartsel"), ("dense", "tsel"), ("subview", "tpartsel")]:
        # The same %reshaped SSA name has a pitched ancestor in only one body.
        # Descriptor equality alone would choose TSEL for the pitched case.
        original = placed_select(form, reshape=True)
        program = ir.Program([original], "ReshapedSelect", SPAN)
        code = generator.generate(program, emit_tile_addr=True, emit_source_loc=False)
        assert code == codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
        assert "%reshaped = pto.treshape" in code
        assert f"pto.{opcode} ins(" in code


@pytest.mark.parametrize("cut", ["mask", "dst"])
def test_select_replay_detects_missing_native_order(cut):
    original = placed_select("subview")
    program = ir.Program([original], "SelectMutation", SPAN)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        owned = passes.realize_sync()(program)[original.name]
    assert owned.attrs["pypto_autosync"]

    class DropOrder(ir.IRMutator):
        def visit_eval_stmt(self, op):
            call = op.expr
            if cut == "mask" and call.op.name == "system.bar_v":
                return ir.SeqStmts([], op.span)
            if (
                cut == "dst"
                and call.op.name in ("system.set_flag", "system.wait_flag")
                and call.kwargs["src_pipe"] == int(ir.PipeType.V)
                and call.kwargs["dst_pipe"] == int(ir.PipeType.MTE3)
            ):
                return ir.SeqStmts([], op.span)
            return super().visit_eval_stmt(op)

    replay = SelectReplay(DropOrder().visit_function(owned))
    order = replay.run()
    before, after = (2, 3) if cut == "mask" else (3, 4)
    assert (("payload", before, "C"), ("payload", after, "I")) not in order
    with pytest.raises(AssertionError, match="unordered physical-byte conflict"):
        assert_payload_hazards(replay.payloads, order)
