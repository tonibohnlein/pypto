# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Gates 1-4 qualification for data-driven op sync contracts, per-operand footprints, and held-out variants."""

import pytest

from pypto import backend, codegen, ir, passes, testing

SPAN = ir.Span.unknown()
PYPTO_AUTOSYNC_ATTR = "pypto_autosync"
AUTOSYNC_POLICY_ATTR = "autosync_analysis_policy"


@pytest.fixture(autouse=True)
def _a2a3_backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend910)
    try:
        yield
    finally:
        backend.reset_for_testing()


def _vec_type(
    rows: int = 16,
    cols: int = 64,
    dtype: ir.DataType = ir.DataType.FP32,
    pad: ir.PadValue = ir.PadValue.null,
) -> ir.BufferType:
    return ir.BufferType(
        [rows, cols],
        dtype,
        ir.MemorySpace.Vec,
        [rows, cols],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        pad,
        ir.CompactMode.null,
    )


def _alloc(name: str, buf_type: ir.BufferType, addr: int) -> tuple[ir.Var, ir.AssignStmt]:
    var = ir.Var(name, buf_type, SPAN)
    stmt = ir.AssignStmt(
        var,
        ir.Call(
            ir.get_op("buffer.alloc"),
            [ir.MakeTuple([], SPAN), ir.ConstInt(addr, ir.DataType.INDEX, SPAN)],
            buf_type,
            SPAN,
        ),
        SPAN,
    )
    return var, stmt


def _gm_tensor(name: str, rows: int = 16, cols: int = 64, dtype: ir.DataType = ir.DataType.FP32) -> ir.Var:
    t = ir.TensorType(
        [ir.ConstInt(rows, ir.DataType.INDEX, SPAN), ir.ConstInt(cols, ir.DataType.INDEX, SPAN)],
        dtype,
    )
    return ir.Var(name, t, SPAN)


def _load(tensor: ir.Var, dst: ir.Var, rows: int = 16, cols: int = 64) -> ir.EvalStmt:
    zero = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
    return ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.load"),
            [
                tensor,
                ir.MakeTuple([zero, zero], SPAN),
                ir.MakeTuple(
                    [ir.ConstInt(rows, ir.DataType.INDEX, SPAN), ir.ConstInt(cols, ir.DataType.INDEX, SPAN)],
                    SPAN,
                ),
                dst,
            ],
            {"cache": 0},
            ir.VoidType(),
            SPAN,
        ),
        SPAN,
    )


def _store(src: ir.Var, tensor: ir.Var, rows: int = 16, cols: int = 64) -> ir.EvalStmt:
    zero = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
    return ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.store"),
            [
                src,
                ir.MakeTuple([zero, zero], SPAN),
                ir.MakeTuple(
                    [ir.ConstInt(rows, ir.DataType.INDEX, SPAN), ir.ConstInt(cols, ir.DataType.INDEX, SPAN)],
                    SPAN,
                ),
                tensor,
            ],
            ir.VoidType(),
            SPAN,
        ),
        SPAN,
    )


def _realize(fn: ir.Function, *, policy: str = "conservative_prefix", disjoint_gm: bool = True) -> ir.Function:
    program = ir.Program([fn], "OpGeneralization", SPAN)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_disjoint_gm=disjoint_gm,
        autosync_policy=policy,
        memory_planner=passes.MemoryPlanner.PYPTO,
    ):
        out = passes.realize_sync()(program)
    return out.get_function(fn.name)


@pytest.mark.parametrize(
    ("op_name", "arity"),
    [
        ("buffer.abs", 2),
        ("buffer.neg", 2),
        ("buffer.relu", 2),
        ("buffer.log", 2),
        ("buffer.div", 3),
        ("buffer.minimum", 3),
    ],
)
def test_gate2_unwhitelisted_pointwise_ops_compile_through_autosync(op_name: str, arity: int) -> None:
    """Gate 2: previously unwhitelisted dense FP32 elementwise ops qualify via the family rule."""
    vt = _vec_type(16, 64, ir.DataType.FP32)
    gm_in0, gm_in1, gm_out = _gm_tensor("in0"), _gm_tensor("in1"), _gm_tensor("out")
    a, alloc_a = _alloc("a", vt, 0)
    b, alloc_b = _alloc("b", vt, 4096)
    c, alloc_c = _alloc("c", vt, 8192)
    op = ir.get_op(op_name)
    if arity == 2:
        args = [a, c]
        stmts = [alloc_a, alloc_c, _load(gm_in0, a), ir.EvalStmt(ir.Call(op, args, ir.VoidType(), SPAN), SPAN), _store(c, gm_out)]
        params = [gm_in0, (gm_out, ir.ParamDirection.Out)]
    else:
        args = [a, b, c]
        stmts = [
            alloc_a,
            alloc_b,
            alloc_c,
            _load(gm_in0, a),
            _load(gm_in1, b),
            ir.EvalStmt(ir.Call(op, args, ir.VoidType(), SPAN), SPAN),
            _store(c, gm_out),
        ]
        params = [gm_in0, gm_in1, (gm_out, ir.ParamDirection.Out)]
    fn = ir.Function(
        f"pointwise_{op_name.split('.')[1]}",
        params,
        [],
        ir.SeqStmts(stmts + [ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.tload" in pto and "pto.tstore" in pto


def test_gate2_select_scratch_preserves_preceding_access() -> None:
    """Gate 2 negative control: buffer.sel's scratch operand is NOT definite_overwrite."""
    vt = _vec_type(16, 256, ir.DataType.FP32)
    mask_t = _vec_type(16, 32, ir.DataType.UINT8)
    scratch_t = _vec_type(1, 16, ir.DataType.UINT32)
    alias_t = _vec_type(1, 16, ir.DataType.FP32)
    gm_in0, gm_in1, gm_out = _gm_tensor("in0", 16, 256), _gm_tensor("in1", 16, 256), _gm_tensor("out", 16, 256)
    gm_s_in, gm_s_out = _gm_tensor("s_in", 1, 16, ir.DataType.FP32), _gm_tensor("s_out", 1, 16, ir.DataType.FP32)
    x, alloc_x = _alloc("x", vt, 0)
    y, alloc_y = _alloc("y", vt, 16384)
    out, alloc_out = _alloc("out", vt, 32768)
    scratch, alloc_scratch = _alloc("scratch", scratch_t, 49152)
    scratch_fp32, alloc_scratch_fp32 = _alloc("scratch_fp32", alias_t, 49152)
    mask, alloc_mask = _alloc("mask", mask_t, 65536)
    cmp_call = ir.EvalStmt(
        ir.Call(ir.get_op("buffer.cmp"), [x, y, mask], {"cmp_type": 0}, ir.VoidType(), SPAN),
        SPAN,
    )
    sel_call = ir.EvalStmt(
        ir.Call(ir.get_op("buffer.sel"), [mask, x, y, scratch, out], ir.VoidType(), SPAN),
        SPAN,
    )
    # Write bytes [49152, 49216) via MTE2 load before buffer.sel, then store those bytes via MTE3 after.
    # Because buffer.sel's scratch is NOT definite_overwrite, AutoSync must preserve the MTE2->V->MTE3
    # ordering and must NOT treat buffer.sel as killing the preceding MTE2 load.
    fn = ir.Function(
        "select_scratch_control",
        [gm_in0, gm_in1, gm_s_in, (gm_out, ir.ParamDirection.Out), (gm_s_out, ir.ParamDirection.Out)],
        [],
        ir.SeqStmts(
            [
                alloc_x,
                alloc_y,
                alloc_out,
                alloc_scratch,
                alloc_scratch_fp32,
                alloc_mask,
                _load(gm_in0, x, 16, 256),
                _load(gm_in1, y, 16, 256),
                _load(gm_s_in, scratch_fp32, 1, 16),
                cmp_call,
                sel_call,
                _store(scratch_fp32, gm_s_out, 1, 16),
                _store(out, gm_out, 16, 256),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.tcmp" in pto and "pto.tsel" in pto
    assert "pto.set_flag" in pto and "pto.wait_flag" in pto


def test_gate4_held_out_loop_branch_composition_with_newly_admitted_variants() -> None:
    """Gate 4: held-out loop/branch kernel combining div, abs, relu, cmp, sel without solver edits."""
    vt = _vec_type(16, 256, ir.DataType.FP32)
    mask_t = _vec_type(16, 32, ir.DataType.UINT8)
    scratch_t = _vec_type(1, 16, ir.DataType.UINT32)
    gm_in0, gm_in1, gm_out = _gm_tensor("in0", 16, 256), _gm_tensor("in1", 16, 256), _gm_tensor("out", 16, 256)
    flag = ir.Var("flag", ir.ScalarType(ir.DataType.INDEX), SPAN)
    iv = ir.Var("iv", ir.ScalarType(ir.DataType.INDEX), SPAN)
    zero = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
    one = ir.ConstInt(1, ir.DataType.INDEX, SPAN)
    four = ir.ConstInt(4, ir.DataType.INDEX, SPAN)

    a, alloc_a = _alloc("a", vt, 0)
    b, alloc_b = _alloc("b", vt, 16384)
    c, alloc_c = _alloc("c", vt, 32768)
    scratch, alloc_scratch = _alloc("scratch", scratch_t, 49152)
    mask, alloc_mask = _alloc("mask", mask_t, 65536)

    then_body = ir.ControlFlowBody(
        [
            ir.EvalStmt(ir.Call(ir.get_op("buffer.div"), [a, b, c], ir.VoidType(), SPAN), SPAN),
            ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [c, c], ir.VoidType(), SPAN), SPAN),
        ],
        [],
        SPAN,
    )
    else_body = ir.ControlFlowBody(
        [
            ir.EvalStmt(
                ir.Call(ir.get_op("buffer.cmp"), [a, b, mask], {"cmp_type": 0}, ir.VoidType(), SPAN),
                SPAN,
            ),
            ir.EvalStmt(ir.Call(ir.get_op("buffer.sel"), [mask, a, b, scratch, c], ir.VoidType(), SPAN), SPAN),
            ir.EvalStmt(ir.Call(ir.get_op("buffer.relu"), [c, c], ir.VoidType(), SPAN), SPAN),
        ],
        [],
        SPAN,
    )
    branch = ir.IfStmt(ir.Gt(flag, zero, ir.DataType.BOOL, SPAN), then_body, else_body, [], SPAN)
    loop = ir.ForStmt(
        iv,
        zero,
        four,
        one,
        [],
        ir.ControlFlowBody([_load(gm_in0, a, 16, 256), _load(gm_in1, b, 16, 256), branch, _store(c, gm_out, 16, 256)], [], SPAN),
        [],
        SPAN,
    )
    fn = ir.Function(
        "held_out_mixed_variants",
        [gm_in0, gm_in1, (gm_out, ir.ParamDirection.Out), flag],
        [],
        ir.SeqStmts([alloc_a, alloc_b, alloc_c, alloc_scratch, alloc_mask, loop, ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.tdiv" in pto and "pto.tabs" in pto and "pto.trelu" in pto and "pto.tsel" in pto


@pytest.mark.parametrize("parent_already_ordered", [True, False])
def test_gate3_imprecise_child_under_two_parents_with_skip_and_backedge(
    parent_already_ordered: bool,
) -> None:
    """Gate 3: same imprecise retained child (rsqrt_workspace, skipped visit + backedge) under two parents.

    - Outer dynamic loop + guarded skip branch forces regional composition so the inner 3-trip loop is
      retained as a child (`len(analysis["children"]) == 1`, `child["entry_qualified"]`).
    - Parent A already orders the MTE2->V crossing on x via an earlier V op (`buffer.abs`) before the child.
    - Parent B leaves the MTE2 load of x unordered before the child, requiring a new MTE2->V wait for the child.
    """
    vt = _vec_type(16, 64, ir.DataType.FP32)
    gm_in, gm_out = _gm_tensor("in0"), _gm_tensor("out")
    n = ir.Var("n", ir.ScalarType(ir.DataType.INDEX), SPAN)
    flag = ir.Var("flag", ir.ScalarType(ir.DataType.INDEX), SPAN)
    outer_iv = ir.Var("outer_iv", ir.ScalarType(ir.DataType.INDEX), SPAN)
    iv = ir.Var("iv", ir.ScalarType(ir.DataType.INDEX), SPAN)
    zero = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
    one = ir.ConstInt(1, ir.DataType.INDEX, SPAN)
    three = ir.ConstInt(3, ir.DataType.INDEX, SPAN)

    x, alloc_x = _alloc("x", vt, 0)
    tmp, alloc_tmp = _alloc("tmp", vt, 4096)
    y, alloc_y = _alloc("y", vt, 8192)

    # Child: 3-trip loop with backedge using imprecise rsqrt_workspace, guarded by a skip branch in parent.
    rsqrt_ws = ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.rsqrt_workspace"),
            [x, tmp, y],
            {"high_precision": True},
            ir.VoidType(),
            SPAN,
        ),
        SPAN,
    )
    child_loop = ir.ForStmt(
        iv,
        zero,
        three,
        one,
        [],
        ir.ControlFlowBody([rsqrt_ws, _store(y, gm_out)], [], SPAN),
        [],
        SPAN,
    )
    guarded_child = ir.IfStmt(
        ir.Gt(flag, zero, ir.DataType.BOOL, SPAN),
        ir.ControlFlowBody([child_loop], [], SPAN),
        ir.ControlFlowBody(SPAN),
        [],
        SPAN,
    )
    parent_body = [_load(gm_in, x)]
    if parent_already_ordered:
        # An earlier V consumer of x already forces MTE2->V completion before the child loop begins.
        parent_body.append(ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [x, y], ir.VoidType(), SPAN), SPAN))
    parent_body.append(guarded_child)
    outer_loop = ir.ForStmt(
        outer_iv,
        zero,
        n,
        one,
        [],
        ir.ControlFlowBody(parent_body, [], SPAN),
        [],
        SPAN,
    )

    fn = ir.Function(
        f"imprecise_child_parent_{'ordered' if parent_already_ordered else 'needs_wait'}",
        [gm_in, (gm_out, ir.ParamDirection.Out), n, flag],
        [],
        ir.SeqStmts([alloc_x, alloc_tmp, alloc_y, outer_loop, ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    analysis = testing.analyze_conservative_sync(fn, automatic_children=True)
    assert len(analysis["children"]) == 1, analysis
    (child_summary,) = analysis["children"]
    assert child_summary["entry_qualified"], child_summary

    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)

    # Walk realized Buffer IR directly to verify producer-completion -> consumer-issue
    # and event-lifetime balance across the skipped branch (flag <= 0) and recurring visits.
    def _find_outer_loop(stmt):
        if isinstance(stmt, ir.ForStmt):
            return stmt
        if isinstance(stmt, ir.SeqStmts):
            for s in stmt.stmts:
                found = _find_outer_loop(s)
                if found is not None:
                    return found
        return None

    def _op_name(stmt) -> str | None:
        if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call):
            return stmt.expr.op.name
        return None

    def _flag_key(stmt):
        if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call):
            name = stmt.expr.op.name
            if name in ("system.set_flag", "system.wait_flag"):
                src = stmt.expr.kwargs.get("src_pipe", stmt.expr.args[0] if len(stmt.expr.args) > 0 else None)
                dst = stmt.expr.kwargs.get("dst_pipe", stmt.expr.args[1] if len(stmt.expr.args) > 1 else None)
                ev = stmt.expr.kwargs.get("event_id", stmt.expr.args[2] if len(stmt.expr.args) > 2 else None)
                return name, str(src), str(dst), str(ev)
        return None

    def _collect_events_in_order(stmt, out):
        if isinstance(stmt, (ir.SeqStmts, ir.ControlFlowBody)):
            for s in stmt.stmts:
                _collect_events_in_order(s, out)
        elif isinstance(stmt, ir.ForStmt):
            _collect_events_in_order(stmt.body, out)
        elif isinstance(stmt, ir.IfStmt):
            out.append(("if_begin", stmt))
            _collect_events_in_order(stmt.then_body, out)
            out.append(("if_else", stmt))
            if stmt.else_body is not None:
                _collect_events_in_order(stmt.else_body, out)
            out.append(("if_end", stmt))
        else:
            fk = _flag_key(stmt)
            if fk is not None:
                out.append(fk)
            else:
                op = _op_name(stmt)
                if op is not None:
                    out.append(("op", op))

    def _net_flag_balance(stmt) -> dict[tuple[str, str, str], int]:
        counts: dict[tuple[str, str, str], int] = {}
        events: list = []
        _collect_events_in_order(stmt, events)
        for ev in events:
            if len(ev) == 4 and ev[0] in ("system.set_flag", "system.wait_flag"):
                key = (ev[1], ev[2], ev[3])
                counts[key] = counts.get(key, 0) + (1 if ev[0] == "system.set_flag" else -1)
        return {k: v for k, v in counts.items() if v != 0}

    outer = _find_outer_loop(realized.body)
    assert outer is not None
    events: list = []
    _collect_events_in_order(outer.body, events)
    load_idx = next(i for i, e in enumerate(events) if e == ("op", "buffer.load"))
    rsqrt_idx = next(i for i, e in enumerate(events) if e == ("op", "buffer.rsqrt_workspace"))
    # Must have a set_flag(MTE2 -> V, ev) AFTER buffer.load and a matching wait_flag(MTE2 -> V, ev)
    # AFTER that set_flag and BEFORE the consumer (buffer.abs for Parent A, buffer.rsqrt_workspace for Parent B).
    consumer_idx = (
        next(i for i, e in enumerate(events) if e == ("op", "buffer.abs"))
        if parent_already_ordered
        else rsqrt_idx
    )
    assert load_idx < consumer_idx <= rsqrt_idx
    mte2_code = str(int(ir.PipeType.MTE2))
    v_code = str(int(ir.PipeType.V))
    mte2_v_sets = [
        (i, e[3])
        for i, e in enumerate(events)
        if load_idx < i < consumer_idx
        and len(e) == 4
        and e[0] == "system.set_flag"
        and e[1] == mte2_code
        and e[2] == v_code
    ]
    assert mte2_v_sets, f"Missing MTE2->V set_flag after buffer.load: {events}"
    matched_wait = False
    for set_idx, ev_id in mte2_v_sets:
        waits = [
            i
            for i, e in enumerate(events)
            if set_idx < i < consumer_idx
            and len(e) == 4
            and e[0] == "system.wait_flag"
            and e[1] == mte2_code
            and e[2] == v_code
            and e[3] == ev_id
        ]
        if waits:
            matched_wait = True
            break
    assert matched_wait, f"Missing matching MTE2->V wait_flag between buffer.load and consumer: {events}"

    # Verify event-lifetime balance across the skip branch (flag > 0 vs flag <= 0):
    # skipping the child must preserve every event's net (set - wait) balance.
    skip_ifs = [s for s in outer.body.stmts if isinstance(s, ir.IfStmt)]
    assert skip_ifs, f"Expected skip branch IfStmt in outer loop: {outer.body.stmts}"
    for skip_if in skip_ifs:
        then_bal = _net_flag_balance(skip_if.then_body)
        else_bal = _net_flag_balance(skip_if.else_body) if skip_if.else_body is not None else {}
        assert then_bal == else_bal, f"Unbalanced event lifetime across skip branch: {then_bal} vs {else_bal}"

    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.trsqrt" in pto
    tload_pos = pto.index("pto.tload")
    trsqrt_pos = pto.index("pto.trsqrt", tload_pos)
    between_load_and_rsqrt = pto[tload_pos:trsqrt_pos]
    assert "pto.set_flag" in between_load_and_rsqrt and "pto.wait_flag" in between_load_and_rsqrt
    if parent_already_ordered:
        assert "pto.tabs" in between_load_and_rsqrt
    else:
        assert "pto.tabs" not in pto


def test_gate1_cmp_short_row_reproducer_orders_neighbor_dma() -> None:
    """P1 reproducer: FP32 [1, 8] buffer.cmp at UB 0 reads 256 bytes, overlapping neighbor DMA at UB 32."""
    short_t = _vec_type(1, 8, ir.DataType.FP32)
    mask_t = ir.BufferType(
        [1, 32],
        ir.DataType.UINT8,
        ir.MemorySpace.Vec,
        [1, 1],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
        ir.CompactMode.null,
    )
    gm0 = _gm_tensor("in0", 1, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("in1", 1, 8, ir.DataType.FP32)
    gm_nb = _gm_tensor("in_nb", 1, 8, ir.DataType.FP32)
    gm_out = _gm_tensor("out", 1, 8, ir.DataType.FP32)

    a, aa = _alloc("a", short_t, 0)
    nb, anb = _alloc("nb", short_t, 32)
    b, ab = _alloc("b", short_t, 512)
    m, am = _alloc("m", mask_t, 1024)

    fn = ir.Function(
        "cmp_short_row_neighbor_dma",
        [gm0, gm1, gm_nb, (gm_out, ir.ParamDirection.Out)],
        [],
        ir.SeqStmts(
            [
                aa,
                anb,
                ab,
                am,
                _load(gm0, a, 1, 8),
                _load(gm1, b, 1, 8),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.cmp"), [a, b, m], {"cmp_type": 0}, ir.VoidType(), SPAN), SPAN),
                _load(gm_nb, nb, 1, 8),
                _store(nb, gm_out, 1, 8),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.tcmp" in pto
    # Rounded 256-byte TCMP read overlaps nb at byte 32 -> must emit V->MTE2 sync between tcmp and neighbor tload.
    tcmp_idx = pto.index("pto.tcmp")
    after_tcmp = pto[tcmp_idx:]
    assert "PIPE_V" in after_tcmp and "PIPE_MTE2" in after_tcmp
    assert after_tcmp.index("pto.wait_flag") < after_tcmp.index("pto.tload")


def test_gate1_cmp_full_repeat_control_disjoint_neighbor() -> None:
    """Control: FP32 [1, 64] buffer.cmp at UB 0..256 is disjoint from neighbor DMA at UB 512..768."""
    full_t = _vec_type(1, 64, ir.DataType.FP32)
    mask_t = ir.BufferType(
        [1, 32],
        ir.DataType.UINT8,
        ir.MemorySpace.Vec,
        [1, 8],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
        ir.CompactMode.null,
    )
    gm0 = _gm_tensor("in0", 1, 64, ir.DataType.FP32)
    gm1 = _gm_tensor("in1", 1, 64, ir.DataType.FP32)
    gm_nb = _gm_tensor("in_nb", 1, 64, ir.DataType.FP32)
    gm_out = _gm_tensor("out", 1, 64, ir.DataType.FP32)

    a, aa = _alloc("a", full_t, 0)
    b, ab = _alloc("b", full_t, 256)
    nb, anb = _alloc("nb", full_t, 512)
    m, am = _alloc("m", mask_t, 1024)

    fn = ir.Function(
        "cmp_full_repeat_disjoint_neighbor",
        [gm0, gm1, gm_nb, (gm_out, ir.ParamDirection.Out)],
        [],
        ir.SeqStmts(
            [
                aa,
                ab,
                anb,
                am,
                _load(gm0, a, 1, 64),
                _load(gm1, b, 1, 64),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.cmp"), [a, b, m], {"cmp_type": 0}, ir.VoidType(), SPAN), SPAN),
                _load(gm_nb, nb, 1, 64),
                _store(nb, gm_out, 1, 64),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.tcmp" in pto
    # Neighbor at byte 512 is disjoint from [0, 256) and [256, 512): no V->MTE2 sync between tcmp and neighbor tload.
    between = pto[pto.index("pto.tcmp") : pto.index("pto.tload", pto.index("pto.tcmp"))]
    assert "PIPE_V" not in between or "PIPE_MTE2" not in between


def test_gate1_cmp_two_row_reproducer_orders_neighbor_dma() -> None:
    """P1 reproducer: FP32 [2, 8] buffer.cmp at UB 0 reads row 1 at [32, 288), overlapping neighbor DMA at UB 256."""
    two_row_t = _vec_type(2, 8, ir.DataType.FP32)
    mask_t = ir.BufferType(
        [2, 32],
        ir.DataType.UINT8,
        ir.MemorySpace.Vec,
        [2, 1],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
        ir.CompactMode.null,
    )
    gm0 = _gm_tensor("in0", 2, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("in1", 2, 8, ir.DataType.FP32)
    gm_nb = _gm_tensor("in_nb", 2, 8, ir.DataType.FP32)
    gm_out = _gm_tensor("out", 2, 8, ir.DataType.FP32)

    a, aa = _alloc("a", two_row_t, 0)
    nb, anb = _alloc("nb", two_row_t, 256)
    b, ab = _alloc("b", two_row_t, 512)
    m, am = _alloc("m", mask_t, 1024)

    fn = ir.Function(
        "cmp_two_row_neighbor_dma",
        [gm0, gm1, gm_nb, (gm_out, ir.ParamDirection.Out)],
        [],
        ir.SeqStmts(
            [
                aa,
                anb,
                ab,
                am,
                _load(gm0, a, 2, 8),
                _load(gm1, b, 2, 8),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.cmp"), [a, b, m], {"cmp_type": 0}, ir.VoidType(), SPAN), SPAN),
                _load(gm_nb, nb, 2, 8),
                _store(nb, gm_out, 2, 8),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.tcmp" in pto
    tcmp_idx = pto.index("pto.tcmp")
    next_tload_idx = pto.index("pto.tload", tcmp_idx)
    between = pto[tcmp_idx:next_tload_idx]
    assert "PIPE_V" in between and "PIPE_MTE2" in between and "pto.wait_flag" in between


@pytest.mark.parametrize("ub_addr", [188160, 192 * 1024 - 256])
def test_gate1_cmp_eight_row_at_ub_end_declined(ub_addr: int) -> None:
    """P1 reproducer: FP32 [8, 8] buffer.cmp ending at usable UB (188,416) or 192 KiB overflows UB -> both AutoSync and codegen reject."""
    eight_row_t = _vec_type(8, 8, ir.DataType.FP32)
    mask_t = ir.BufferType(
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
    gm0 = _gm_tensor("in0", 8, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("in1", 8, 8, ir.DataType.FP32)
    a, aa = _alloc("a", eight_row_t, ub_addr)
    b, ab = _alloc("b", eight_row_t, 0)
    m, am = _alloc("m", mask_t, 1024)

    fn = ir.Function(
        f"cmp_eight_row_ub_overflow_{ub_addr}",
        [gm0, gm1],
        [],
        ir.SeqStmts(
            [
                aa,
                ab,
                am,
                _load(gm0, a, 8, 8),
                _load(gm1, b, 8, 8),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.cmp"), [a, b, m], {"cmp_type": 0}, ir.VoidType(), SPAN), SPAN),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is not True, dict(realized.attrs)
    # Direct Buffer codegen must also reject the out-of-bounds native repeat rather than emitting pto.tcmp.
    with pytest.raises(ValueError, match="exceeds UB backing storage capacity"):
        codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))


def test_gate1_cmp_ssa_folded_address_and_cmps_ub_overflow_rejected() -> None:
    """Baseline control: SSA address 188128 + 32 (=188160) and buffer.cmps at 188160 both fail closed at codegen."""
    eight_row_t = _vec_type(8, 8, ir.DataType.FP32)
    mask_t = ir.BufferType(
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
    gm0 = _gm_tensor("in0", 8, 8, ir.DataType.FP32)
    gm1 = _gm_tensor("in1", 8, 8, ir.DataType.FP32)
    addr_var = ir.Var("addr_expr", ir.ScalarType(ir.DataType.INDEX), SPAN)
    addr_stmt = ir.AssignStmt(
        addr_var,
        ir.Add(
            ir.ConstInt(188128, ir.DataType.INDEX, SPAN),
            ir.ConstInt(32, ir.DataType.INDEX, SPAN),
            ir.DataType.INDEX,
            SPAN,
        ),
        SPAN,
    )
    a = ir.Var("a", eight_row_t, SPAN)
    aa = ir.AssignStmt(
        a,
        ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], SPAN), addr_var], eight_row_t, SPAN),
        SPAN,
    )
    b, ab = _alloc("b", eight_row_t, 0)
    m, am = _alloc("m", mask_t, 1024)

    fn_cmp = ir.Function(
        "cmp_ssa_addr_overflow",
        [gm0, gm1],
        [],
        ir.SeqStmts(
            [
                addr_stmt,
                aa,
                ab,
                am,
                _load(gm0, a, 8, 8),
                _load(gm1, b, 8, 8),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.cmp"), [a, b, m], {"cmp_type": 0}, ir.VoidType(), SPAN), SPAN),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with pytest.raises(ValueError, match="exceeds UB backing storage capacity"):
        codegen.PTOCodegen().generate(ir.Program([fn_cmp], "P", SPAN))

    a_lit, aa_lit = _alloc("a_lit", eight_row_t, 188160)
    fn_cmps = ir.Function(
        "cmps_ub_overflow",
        [gm0],
        [],
        ir.SeqStmts(
            [
                aa_lit,
                am,
                _load(gm0, a_lit, 8, 8),
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.cmps"),
                        [a_lit, ir.ConstFloat(0.0, ir.DataType.FP32, SPAN), m],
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
    with pytest.raises(ValueError, match="exceeds UB backing storage capacity"):
        codegen.PTOCodegen().generate(ir.Program([fn_cmps], "P", SPAN))


def test_gate1_cmp_eight_row_single_valid_row_at_ub_end_accepted() -> None:
    """Baseline control: [8, 8] allocation with 1 statically valid row at 188160 fits [188160, 188416) -> accepted."""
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
    mask_t = ir.BufferType(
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
    a, aa = _alloc("a", one_valid_t, 188160)
    b, ab = _alloc("b", one_valid_t, 0)
    m, am = _alloc("m", mask_t, 1024)
    fn = ir.Function(
        "cmp_single_valid_row_fits",
        [gm0, gm1],
        [],
        ir.SeqStmts(
            [
                aa,
                ab,
                am,
                _load(gm0, a, 1, 8),
                _load(gm1, b, 1, 8),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.cmp"), [a, b, m], {"cmp_type": 0}, ir.VoidType(), SPAN), SPAN),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.tcmp" in pto


def test_gate2_uncertified_elementwise_recipe_fails_closed() -> None:
    """Finding 2: elementwise recipe without positive signal_free_a2a3 (buffer.lrelu) fails closed to Unknown."""
    vt = _vec_type(16, 64, ir.DataType.FP32)
    gm0 = _gm_tensor("in0", 16, 64, ir.DataType.FP32)
    gm_out = _gm_tensor("out", 16, 64, ir.DataType.FP32)
    a, aa = _alloc("a", vt, 0)
    c, ac = _alloc("c", vt, 4096)
    fn = ir.Function(
        "uncertified_lrelu",
        [gm0, (gm_out, ir.ParamDirection.Out)],
        [],
        ir.SeqStmts(
            [
                aa,
                ac,
                _load(gm0, a, 16, 64),
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.lrelu"),
                        [a, ir.ConstFloat(0.1, ir.DataType.FP32, SPAN), c],
                        ir.VoidType(),
                        SPAN,
                    ),
                    SPAN,
                ),
                _store(c, gm_out, 16, 64),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is not True, dict(realized.attrs)


def test_gate4_buffer_cmps_explicit_outstanding_obligation() -> None:
    """Finding 3: buffer.cmps is emitted via shared SelectBufferNativeVariant (pto.tcmps) and explicitly declined by AutoSync."""
    vt = _vec_type(16, 256, ir.DataType.FP32)
    mask_t = _vec_type(16, 32, ir.DataType.UINT8)
    gm0 = _gm_tensor("in0", 16, 256, ir.DataType.FP32)
    a, aa = _alloc("a", vt, 0)
    m, am = _alloc("m", mask_t, 16384)
    fn = ir.Function(
        "cmps_obligation",
        [gm0],
        [],
        ir.SeqStmts(
            [
                aa,
                am,
                _load(gm0, a, 16, 256),
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.cmps"),
                        [a, ir.ConstFloat(0.0, ir.DataType.FP32, SPAN), m],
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
    # Direct Buffer codegen emits pto.tcmps through the shared SelectBufferNativeVariant descriptor.
    pto = codegen.PTOCodegen().generate(ir.Program([fn], "P", SPAN))
    assert "pto.tcmps" in pto
    # AutoSync explicitly declines buffer.cmps (outstanding obligation) instead of silently admitting it.
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is not True, dict(realized.attrs)


@pytest.mark.parametrize(
    ("variant_name", "build_op"),
    [
        ("add_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.add"), [a, b, c], ir.VoidType(), SPAN)),
        ("sub_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.sub"), [a, b, c], ir.VoidType(), SPAN)),
        ("mul_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.mul"), [a, b, c], ir.VoidType(), SPAN)),
        ("div_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.div"), [a, b, c], ir.VoidType(), SPAN)),
        ("max_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.maximum"), [a, b, c], ir.VoidType(), SPAN)),
        ("min_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.minimum"), [a, b, c], ir.VoidType(), SPAN)),
        ("abs_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.abs"), [a, c], ir.VoidType(), SPAN)),
        ("neg_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.neg"), [a, c], ir.VoidType(), SPAN)),
        ("relu_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.relu"), [a, c], ir.VoidType(), SPAN)),
        ("exp_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.exp"), [a, c], ir.VoidType(), SPAN)),
        ("sqrt_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.sqrt"), [a, c], ir.VoidType(), SPAN)),
        ("recip_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.recip"), [a, c], ir.VoidType(), SPAN)),
        ("log_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.log"), [a, c], ir.VoidType(), SPAN)),
        ("rsqrt_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.rsqrt"), [a, c], ir.VoidType(), SPAN)),
        ("rsqrt_ws_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.rsqrt_workspace"), [a, t, c], {"high_precision": True}, ir.VoidType(), SPAN)),
        ("adds_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.adds"), [a, ir.ConstFloat(1.0, ir.DataType.FP32, SPAN), c], ir.VoidType(), SPAN)),
        ("muls_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.muls"), [a, ir.ConstFloat(2.0, ir.DataType.FP32, SPAN), c], ir.VoidType(), SPAN)),
        ("full_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.full"), [ir.ConstFloat(0.0, ir.DataType.FP32, SPAN), c], ir.VoidType(), SPAN)),
        ("fillpad_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.fillpad"), [a, c], ir.VoidType(), SPAN)),
        ("cast_fp16_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.cast"), [a16, c], {"mode": 0, "saturation_mode": 0}, ir.VoidType(), SPAN)),
        ("sel_fp32", lambda a, b, c, t, m, s, col, a16: ir.Call(ir.get_op("buffer.sel"), [m, a, b, s, c], ir.VoidType(), SPAN)),
    ],
)
def test_gate4_a2a3_emitted_variant_inventory(variant_name: str, build_op) -> None:
    """Gate 4: qualify actual emitted A2/A3 variants end-to-end through AutoSync and PTOCodegen."""
    vt = _vec_type(16, 256, ir.DataType.FP32)
    vt_dst = _vec_type(16, 256, ir.DataType.FP32, pad=ir.PadValue.zero if variant_name == "fillpad_fp32" else ir.PadValue.null)
    vt16 = _vec_type(16, 256, ir.DataType.FP16)
    mask_t = _vec_type(16, 32, ir.DataType.UINT8)
    scratch_t = _vec_type(1, 16, ir.DataType.UINT32)
    col_t = _vec_type(16, 1, ir.DataType.FP32)
    gm0 = _gm_tensor("in0", 16, 256, ir.DataType.FP32)
    gm1 = _gm_tensor("in1", 16, 256, ir.DataType.FP32)
    gm16 = _gm_tensor("in16", 16, 256, ir.DataType.FP16)
    gm_out = _gm_tensor("out", 16, 256, ir.DataType.FP32)

    a, aa = _alloc("a", vt, 0)
    b, ab = _alloc("b", vt, 16384)
    c, ac = _alloc("c", vt_dst, 32768)
    t, at = _alloc("t", vt, 49152)
    m, am = _alloc("m", mask_t, 65536)
    s, as_ = _alloc("s", scratch_t, 66048)
    col, acol = _alloc("col", col_t, 66112)
    a16, aa16 = _alloc("a16", vt16, 66560)

    stmts = [aa, ab, ac, at, am, as_, acol, aa16, _load(gm0, a, 16, 256), _load(gm1, b, 16, 256)]
    params = [gm0, gm1, (gm_out, ir.ParamDirection.Out)]
    if variant_name == "cast_fp16_fp32":
        stmts.append(_load(gm16, a16, 16, 256))
        params = [gm0, gm1, gm16, (gm_out, ir.ParamDirection.Out)]
    if variant_name == "sel_fp32":
        stmts.append(ir.EvalStmt(ir.Call(ir.get_op("buffer.cmp"), [a, b, m], {"cmp_type": 0}, ir.VoidType(), SPAN), SPAN))
    stmts.append(ir.EvalStmt(build_op(a, b, c, t, m, s, col, a16), SPAN))
    stmts.append(_store(c, gm_out, 16, 256))
    stmts.append(ir.ReturnStmt([], SPAN))

    fn = ir.Function(
        f"variant_{variant_name}",
        params,
        [],
        ir.SeqStmts(stmts, SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn)
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, (variant_name, dict(realized.attrs))
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.set_flag" in pto and "pto.wait_flag" in pto
