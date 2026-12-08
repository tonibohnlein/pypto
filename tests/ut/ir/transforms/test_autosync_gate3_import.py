# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Gate 3 acceptance controls: owner-scoped SyncRegionImport across all 4 sync providers."""

import pytest
from pypto import codegen, ir, passes, testing

from .test_autosync_op_generalization import _alloc, _gm_tensor, _load, _store, _vec_type

pytestmark = pytest.mark.usefixtures("ascend_backend")

SPAN = ir.Span("gate3.py", 1, 1)


def _idx(value: int) -> ir.ConstInt:
    return ir.ConstInt(value, ir.DataType.INDEX, SPAN)


def test_gate3_partial_rows_and_dynamic_valid():
    """Partial rows (valid_shape + buffer.set_validshape) lower cleanly through shared SyncRegionImport."""
    dyn_t = ir.BufferType(
        [8, 8],
        ir.DataType.FP32,
        ir.MemorySpace.Vec,
        [-1, 8],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
        ir.CompactMode.null,
    )
    gm0 = _gm_tensor("in0", 8, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("out0", 8, 16, ir.DataType.FP32)
    a = ir.Var("a", dyn_t, SPAN)
    alloc_a = ir.AssignStmt(
        a,
        ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([_idx(4)], SPAN), _idx(0)], dyn_t, SPAN),
        SPAN,
    )
    set_valid = ir.EvalStmt(
        ir.Call(ir.get_op("buffer.set_validshape"), [a, ir.MakeTuple([_idx(2), _idx(8)], SPAN)], ir.VoidType(), SPAN),
        SPAN,
    )
    fn = ir.Function(
        "worker",
        [gm0, gm1],
        [],
        ir.SeqStmts(
            [alloc_a, _load(gm0, a, 4, 8), set_valid, _store(a, gm1, 2, 8), ir.ReturnStmt([], SPAN)],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([fn], "PartialRows", SPAN)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
    assert audit["function"].attrs["pypto_autosync"], audit["attempts"]


def test_gate3_subview_reshape_aliases():
    """buffer.subview + buffer.reshape aliases succeed through shared SyncRegionImport."""
    full_t = _vec_type(8, 8, ir.DataType.FP32)
    sub_t = _vec_type(4, 8, ir.DataType.FP32)
    rsh_t = _vec_type(2, 16, ir.DataType.FP32)
    gm0 = _gm_tensor("in0", 8, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("out0", 8, 16, ir.DataType.FP32)
    a, alloc_a = _alloc("a", full_t, 0)
    sub = ir.Var("sub", sub_t, SPAN)
    sub_stmt = ir.AssignStmt(
        sub,
        ir.Call(
            ir.get_op("buffer.subview"),
            [a, ir.MakeTuple([_idx(0), _idx(0)], SPAN), ir.MakeTuple([_idx(4), _idx(8)], SPAN)],
            sub_t,
            SPAN,
        ),
        SPAN,
    )
    rsh = ir.Var("rsh", rsh_t, SPAN)
    rsh_stmt = ir.AssignStmt(rsh, ir.Call(ir.get_op("buffer.reshape"), [sub], rsh_t, SPAN), SPAN)
    b, alloc_b = _alloc("b", rsh_t, 1024)
    add_stmt = ir.EvalStmt(ir.Call(ir.get_op("buffer.add"), [rsh, rsh, b], ir.VoidType(), SPAN), SPAN)
    fn = ir.Function(
        "worker",
        [gm0, gm1],
        [],
        ir.SeqStmts(
            [alloc_a, sub_stmt, rsh_stmt, alloc_b, _load(gm0, a, 8, 8), add_stmt, _store(b, gm1, 2, 16), ir.ReturnStmt([], SPAN)],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([fn], "Aliases", SPAN)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
    assert audit["function"].attrs["pypto_autosync"], audit["attempts"]


def test_gate3_rotating_slots():
    """buffer.alloc_multi + buffer.slot rotating double-buffer succeeds on exact compact via shared import."""
    elem_t = _vec_type(8, 8, ir.DataType.FP32)
    multi_t = ir.MultiBufferType(elem_t, 2)
    gm0 = _gm_tensor("in0", 32, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("out0", 32, 8, ir.DataType.FP32)
    mbuf = ir.Var("mbuf", multi_t, SPAN)
    alloc_multi = ir.AssignStmt(
        mbuf,
        ir.Call(ir.get_op("buffer.alloc_multi"), [ir.MakeTuple([], SPAN), _idx(0)], multi_t, SPAN),
        SPAN,
    )
    dst, alloc_dst = _alloc("dst", elem_t, 2048)
    iv = ir.Var("i", ir.ScalarType(ir.DataType.INDEX), SPAN)
    slot_var = ir.Var("s", elem_t, SPAN)
    slot_stmt = ir.AssignStmt(
        slot_var,
        ir.Call(
            ir.get_op("buffer.slot"),
            [mbuf, ir.FloorMod(iv, _idx(2), ir.DataType.INDEX, SPAN)],
            elem_t,
            SPAN,
        ),
        SPAN,
    )
    loop = ir.ForStmt(
        iv,
        _idx(0),
        _idx(4),
        _idx(1),
        [],
        ir.ControlFlowBody(
            ir.SeqStmts(
                [
                    slot_stmt,
                    _load(gm0, slot_var, 8, 8),
                    ir.EvalStmt(ir.Call(ir.get_op("buffer.add"), [slot_var, slot_var, dst], ir.VoidType(), SPAN), SPAN),
                    _store(dst, gm1, 8, 8),
                ],
                SPAN,
            ),
            [],
            SPAN,
        ),
        [],
        SPAN,
        ir.ForKind.Sequential,
    )
    fn = ir.Function(
        "worker",
        [gm0, gm1],
        [],
        ir.SeqStmts([alloc_multi, alloc_dst, loop, ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([fn], "RotatingSlots", SPAN)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
    assert audit["function"].attrs["pypto_autosync"], audit["attempts"]
    assert audit["attempts"][-1]["candidate"] == "exact geometry", audit["attempts"]


def test_gate3_scalar_chain_and_implicit_scratch():
    """Structured scalar chain (buffer.read/buffer.write) and implicit scratch (buffer.row_sum)."""
    # 1. Structured scalar chain
    carrier_t = _vec_type(1, 8, ir.DataType.FP32)
    gm0 = _gm_tensor("in0", 1, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("out0", 1, 8, ir.DataType.FP32)
    buf, alloc_buf = _alloc("buf", carrier_t, 64)
    val = ir.Var("val", ir.ScalarType(ir.DataType.FP32), SPAN)
    read_stmt = ir.AssignStmt(
        val,
        ir.Call(
            ir.get_op("buffer.read"),
            [buf, ir.MakeTuple([_idx(0), _idx(0)], SPAN)],
            ir.ScalarType(ir.DataType.FP32),
            SPAN,
        ),
        SPAN,
    )
    write_stmt = ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.write"),
            [buf, ir.MakeTuple([_idx(0), _idx(0)], SPAN), val],
            ir.VoidType(),
            SPAN,
        ),
        SPAN,
    )
    fn_chain = ir.Function(
        "worker",
        [gm0, gm1],
        [],
        ir.SeqStmts(
            [alloc_buf, _load(gm0, buf, 1, 8), read_stmt, write_stmt, _store(buf, gm1, 1, 8), ir.ReturnStmt([], SPAN)],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        audit_chain = testing.audit_ordinary_sync(ir.Program([fn_chain], "Chain", SPAN), "worker", bind_physical=True)
    assert audit_chain["function"].attrs["pypto_autosync"], audit_chain["attempts"]

    # 2. Implicit scratch (buffer.row_expand_mul)
    src_t = _vec_type(8, 8, ir.DataType.FP32)
    col_t = ir.BufferType(
        [8, 1],
        ir.DataType.FP32,
        ir.MemorySpace.Vec,
        [8, 1],
        ir.TileLayout.col_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
        ir.CompactMode.null,
    )
    gm_in = _gm_tensor("in0", 8, 8, ir.DataType.FP32)
    a, alloc_a = _alloc("a", src_t, 0)
    col, alloc_col = _alloc("col", col_t, 1024)
    dst, alloc_dst = _alloc("dst", src_t, 2048)
    row_mul = ir.EvalStmt(ir.Call(ir.get_op("buffer.row_expand_mul"), [a, col, dst], ir.VoidType(), SPAN), SPAN)
    fn_scratch = ir.Function(
        "worker",
        [gm_in],
        [],
        ir.SeqStmts([alloc_a, alloc_col, alloc_dst, _load(gm_in, a, 8, 8), row_mul, ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        audit_scratch = testing.audit_ordinary_sync(
            ir.Program([fn_scratch], "Scratch", SPAN), "worker", bind_physical=True
        )
    assert audit_scratch["function"].attrs["pypto_autosync"], audit_scratch["attempts"]


def test_gate3_ssa_addr_cmps_and_single_valid_row():
    """SSA 188128 + 32 address, buffer.cmps overflow rejection, and [8, 8] 1-valid-row acceptance."""
    eight_row_t = _vec_type(8, 8, ir.DataType.FP32)
    one_valid_t = ir.BufferType(
        [8, 8],
        ir.DataType.FP32,
        ir.MemorySpace.Vec,
        [1, 8],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
        ir.CompactMode.null,
    )
    mask_full_t = ir.BufferType(
        [8, 32],
        ir.DataType.UINT8,
        ir.MemorySpace.Vec,
        [8, 1],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
        ir.CompactMode.null,
    )
    mask_one_t = ir.BufferType(
        [8, 32],
        ir.DataType.UINT8,
        ir.MemorySpace.Vec,
        [1, 1],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
        ir.CompactMode.null,
    )
    gm0 = _gm_tensor("in0", 8, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("in1", 8, 8, ir.DataType.FP32)

    # 1. SSA 188128 + 32 with buffer.cmps -> rejected by UB overflow check.
    addr_var = ir.Var("addr_expr", ir.ScalarType(ir.DataType.INDEX), SPAN)
    addr_stmt = ir.AssignStmt(addr_var, ir.Add(_idx(188128), _idx(32), ir.DataType.INDEX, SPAN), SPAN)
    a_ssa = ir.Var("a_ssa", eight_row_t, SPAN)
    alloc_ssa = ir.AssignStmt(
        a_ssa,
        ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], SPAN), addr_var], eight_row_t, SPAN),
        SPAN,
    )
    m_full, alloc_m_full = _alloc("m_full", mask_full_t, 1024)
    fn_cmps = ir.Function(
        "worker",
        [gm0],
        [],
        ir.SeqStmts(
            [
                addr_stmt,
                alloc_ssa,
                alloc_m_full,
                _load(gm0, a_ssa, 8, 8),
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.cmps"),
                        [a_ssa, ir.ConstFloat(0.0, ir.DataType.FP32, SPAN), m_full],
                        {"cmp_type": 0},
                        ir.VoidType(),
                        SPAN,
                    ),
                    SPAN,
                ),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        audit_overflow = testing.audit_ordinary_sync(ir.Program([fn_cmps], "Overflow", SPAN), "worker", bind_physical=True)
    assert not audit_overflow["function"].attrs["pypto_autosync"]
    with pytest.raises(ValueError, match="exceeds UB backing storage capacity"):
        codegen.PTOCodegen().generate(ir.Program([fn_cmps], "Overflow", SPAN))

    # 2. [8, 8] with valid_shape=[1, 8] at 188160 -> accepted by autosync & codegen.
    a_ok, alloc_a_ok = _alloc("a_ok", one_valid_t, 188160)
    b_ok, alloc_b_ok = _alloc("b_ok", one_valid_t, 0)
    m_one, alloc_m_one = _alloc("m_one", mask_one_t, 1024)
    fn_ok = ir.Function(
        "worker",
        [gm0, gm1],
        [],
        ir.SeqStmts(
            [
                alloc_a_ok,
                alloc_b_ok,
                alloc_m_one,
                _load(gm0, a_ok, 1, 8),
                _load(gm1, b_ok, 1, 8),
                ir.EvalStmt(
                    ir.Call(ir.get_op("buffer.cmp"), [a_ok, b_ok, m_one], {"cmp_type": 0}, ir.VoidType(), SPAN),
                    SPAN,
                ),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        audit_ok = testing.audit_ordinary_sync(ir.Program([fn_ok], "Fits", SPAN), "worker", bind_physical=True)
    assert audit_ok["function"].attrs["pypto_autosync"], audit_ok["attempts"]
    codegen.PTOCodegen().generate(ir.Program([audit_ok["function"]], "Fits", SPAN))


def test_gate3_structured_chain_does_not_leak_caller_bounds():
    """Structured chain must not rely on unexported caller parameter bounds when staging a plan."""
    buf_t = _vec_type(2, 8, ir.DataType.FP32)
    row_t = _vec_type(1, 8, ir.DataType.FP32)
    src = _gm_tensor("src", 1, 8, ir.DataType.FP32)
    dst = _gm_tensor("dst", 1, 8, ir.DataType.FP32)
    row = ir.Var("row", ir.ScalarType(ir.DataType.INDEX), SPAN)

    buf, alloc_buf = _alloc("buf", buf_t, 64)
    row0 = ir.Var("row0", row_t, SPAN)
    sub_row0 = ir.AssignStmt(
        row0,
        ir.Call(
            ir.get_op("buffer.subview"),
            [buf, ir.MakeTuple([_idx(0), _idx(0)], SPAN), ir.MakeTuple([_idx(1), _idx(8)], SPAN)],
            row_t,
            SPAN,
        ),
        SPAN,
    )
    row_sel = ir.Var("row_sel", row_t, SPAN)
    sub_sel = ir.AssignStmt(
        row_sel,
        ir.Call(
            ir.get_op("buffer.subview"),
            [buf, ir.MakeTuple([row, _idx(0)], SPAN), ir.MakeTuple([_idx(1), _idx(8)], SPAN)],
            row_t,
            SPAN,
        ),
        SPAN,
    )
    write_sel = ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.write"),
            [row_sel, ir.MakeTuple([_idx(0), _idx(0)], SPAN), ir.ConstFloat(1.0, ir.DataType.FP32, SPAN)],
            ir.VoidType(),
            SPAN,
        ),
        SPAN,
    )
    worker = ir.Function(
        "worker",
        [(src, ir.ParamDirection.In), (dst, ir.ParamDirection.Out), row],
        [],
        ir.SeqStmts(
            [
                alloc_buf,
                sub_row0,
                sub_sel,
                _load(src, row0, 1, 8),
                write_sel,
                _store(row0, dst, 1, 8),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )

    def make_program(row_val: int, leaf: ir.Function) -> ir.Program:
        m_src = _gm_tensor("src", 1, 8, ir.DataType.FP32)
        m_dst = _gm_tensor("dst", 1, 8, ir.DataType.FP32)
        call = ir.EvalStmt(
            ir.Call(ir.GlobalVar(leaf.name), [m_src, m_dst, _idx(row_val)], ir.VoidType(), SPAN), SPAN
        )
        main = ir.Function(
            "main",
            [(m_src, ir.ParamDirection.In), (m_dst, ir.ParamDirection.Out)],
            [],
            ir.SeqStmts([call, ir.ReturnStmt([], SPAN)], SPAN),
            SPAN,
            ir.FunctionType.Orchestration,
        )
        return ir.Program([leaf, main], f"ChainCallerRow{row_val}", SPAN)

    prog_row0 = make_program(0, worker)
    prog_row1 = make_program(1, worker)

    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        # 1. Under row=0, exact structured chain must NOT claim the leaf using unexported caller bounds;
        # the staged plan must succeed under the original row=0 caller.
        audit0 = testing.audit_ordinary_sync(prog_row0, "worker", bind_physical=True)
        assert audit0["function"].attrs["pypto_autosync"], audit0["attempts"]
        assert audit0["attempts"][-1]["candidate"] != "exact structured chain", audit0["attempts"]
        assert any(
            a["candidate"] == "exact structured chain" and a["stage"] != "ready" for a in audit0["attempts"]
        ), audit0["attempts"]

        staged0 = passes.insert_sync()(prog_row0)
        lowered0 = passes.lower_sync()(staged0)
        assert lowered0.get_function("worker").attrs["pypto_autosync"]

        # 2. Fresh analysis under row=1 succeeds with a single direct MTE2 -> MTE3 pair (disjoint row 1).
        audit1 = testing.audit_ordinary_sync(prog_row1, "worker", bind_physical=True)
        assert audit1["function"].attrs["pypto_autosync"], audit1["attempts"]
        text1 = str(audit1["function"])
        assert "PipeType.MTE2" in text1 and "PipeType.MTE3" in text1
        assert "PipeType.S" not in text1

        # 3. Reusing the staged row=0 worker under the changed row=1 caller must be rejected by lower_sync.
        mismatched = make_program(1, staged0.get_function("worker"))
        with pytest.raises(ValueError):
            passes.lower_sync()(mismatched)
