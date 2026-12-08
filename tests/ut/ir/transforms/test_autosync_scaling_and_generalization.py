# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Held-out stress & qualification tests for Item 1.4 (barrier-only ownership), 1.2 (hard caps), and 1.3 (generalization)."""

import pytest

from pypto import backend, codegen, ir, passes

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


def _vec_type(rows: int = 16, cols: int = 64, dtype: ir.DataType = ir.DataType.FP32) -> ir.BufferType:
    return ir.BufferType(
        [rows, cols],
        dtype,
        ir.MemorySpace.Vec,
        [rows, cols],
        ir.TileLayout.row_major,
        ir.TileLayout.none_box,
        512,
        ir.PadValue.null,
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
    r = ir.ConstInt(rows, ir.DataType.INDEX, SPAN)
    c = ir.ConstInt(cols, ir.DataType.INDEX, SPAN)
    return ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.load"),
            [tensor, ir.MakeTuple([zero, zero], SPAN), ir.MakeTuple([r, c], SPAN), dst],
            ir.VoidType(),
            SPAN,
        ),
        SPAN,
    )


def _store(src: ir.Var, tensor: ir.Var, rows: int = 16, cols: int = 64) -> ir.EvalStmt:
    zero = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
    r = ir.ConstInt(rows, ir.DataType.INDEX, SPAN)
    c = ir.ConstInt(cols, ir.DataType.INDEX, SPAN)
    return ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.store"),
            [src, ir.MakeTuple([zero, zero], SPAN), ir.MakeTuple([r, c], SPAN), tensor],
            ir.VoidType(),
            SPAN,
        ),
        SPAN,
    )


def _realize(fn: ir.Function, *, policy: str = "exact", require_whole_module: bool = False) -> ir.Function:
    program = ir.Program([fn], "P", SPAN)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_disjoint_gm=True,
        autosync_policy=policy,
    ):
        out = passes.realize_sync(require_whole_module=require_whole_module)(program)
    result = out.get_function(fn.name)
    assert result is not None
    return result


def test_gate1_4_barrier_only_kernel_owned_in_whole_module_mode() -> None:
    """Barrier-only PIPE_V kernel is owned in whole-module mode (manifest suppresses PTOAS insert-sync)."""
    vt = _vec_type(16, 64, ir.DataType.FP32)
    a, alloc_a = _alloc("a", vt, 0)
    b, alloc_b = _alloc("b", vt, 4096)
    fn = ir.Function(
        "barrier_only_vec_kernel",
        [],
        [],
        ir.SeqStmts(
            [
                alloc_a,
                alloc_b,
                ir.EvalStmt(ir.Call(ir.get_op("buffer.full"), [ir.ConstFloat(1.0, ir.DataType.FP32, SPAN), a], ir.VoidType(), SPAN), SPAN),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [a, b], ir.VoidType(), SPAN), SPAN),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.exp"), [b, a], ir.VoidType(), SPAN), SPAN),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    # Per-kernel mode delegates (PTOAS InsertSyncPass ignores pto.barrier without --enable-insert-sync=false).
    per_kernel = _realize(fn, require_whole_module=False)
    assert per_kernel.attrs.get(PYPTO_AUTOSYNC_ATTR) is False
    # Whole-module mode owns cleanly and emits pto.barrier without SET/WAIT.
    owned = _realize(fn, require_whole_module=True)
    assert owned.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(owned.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([owned], "P", SPAN))
    assert "pto.barrier" in pto
    assert "pto.set_flag" not in pto and "pto.wait_flag" not in pto


def test_noop_lower_sync_preserves_unclaimed_for_later_whole_module_realize() -> None:
    """P2 regression: default lower_sync() on a return-only AIV function must not block later whole-module realize_sync."""
    empty_aiv = ir.Function(
        "empty_aiv",
        [],
        [],
        ir.ReturnStmt([], SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    prog = ir.Program([empty_aiv], "Empty", SPAN)
    with passes.PassContext([]):
        after_lower = passes.lower_sync()(prog)
    lowered_fn = after_lower.get_function("empty_aiv")
    assert lowered_fn is not None
    assert lowered_fn.attrs.get(PYPTO_AUTOSYNC_ATTR) is not True
    with passes.PassContext([], enable_buffer_ir=True, enable_pypto_autosync=True, autosync_disjoint_gm=True):
        owned_prog = passes.realize_sync(require_whole_module=True)(after_lower)
    owned_fn = owned_prog.get_function("empty_aiv")
    assert owned_fn is not None and owned_fn.attrs.get(PYPTO_AUTOSYNC_ATTR) is True


def test_gate1_2a_six_predicates_finite_vec() -> None:
    """Gate 1.2A + 1.3C: 6 independent invariant predicates (including Gt/Ge/Lt/Eq/Ne) succeed in exact_finite_vec."""
    vt = _vec_type(16, 64, ir.DataType.FP32)
    gm_in = _gm_tensor("in0")
    gm_out = _gm_tensor("out")
    flags = [ir.Var(f"f{i}", ir.ScalarType(ir.DataType.INDEX), SPAN) for i in range(6)]
    zero = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
    one = ir.ConstInt(1, ir.DataType.INDEX, SPAN)
    a, alloc_a = _alloc("a", vt, 0)
    b, alloc_b = _alloc("b", vt, 4096)
    cmps = [
        ir.Gt(flags[0], zero, ir.DataType.BOOL, SPAN),
        ir.Ge(flags[1], one, ir.DataType.BOOL, SPAN),
        ir.Lt(flags[2], one, ir.DataType.BOOL, SPAN),
        ir.Le(flags[3], zero, ir.DataType.BOOL, SPAN),
        ir.Eq(flags[4], zero, ir.DataType.BOOL, SPAN),
        ir.Ne(flags[5], zero, ir.DataType.BOOL, SPAN),
    ]
    stmts: list[ir.Stmt] = [alloc_a, alloc_b, _load(gm_in, a)]
    for cmp_expr in cmps:
        stmts.append(
            ir.IfStmt(
                cmp_expr,
                ir.ControlFlowBody([ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [a, b], ir.VoidType(), SPAN), SPAN)], [], SPAN),
                ir.ControlFlowBody(SPAN),
                [],
                SPAN,
            )
        )
    stmts.extend([_store(b, gm_out), ir.ReturnStmt([], SPAN)])
    fn = ir.Function(
        "six_predicates_finite_vec",
        [gm_in, (gm_out, ir.ParamDirection.Out), *flags],
        [],
        ir.SeqStmts(stmts, SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn, policy="exact")
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)


def test_gate1_2b_four_nested_loops_overwrite_splits() -> None:
    """Gate 1.2B: 4-level nested loops succeed cleanly past the old kMaxNestedSplits=3 depth cap."""
    vt = _vec_type(16, 64, ir.DataType.FP32)
    gm_in = _gm_tensor("in0")
    gm_out = _gm_tensor("out")
    n = ir.Var("n", ir.ScalarType(ir.DataType.INDEX), SPAN)
    zero = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
    one = ir.ConstInt(1, ir.DataType.INDEX, SPAN)
    two = ir.ConstInt(2, ir.DataType.INDEX, SPAN)
    a, alloc_a = _alloc("a", vt, 0)
    b, alloc_b = _alloc("b", vt, 4096)

    body: list[ir.Stmt] = [
        _load(gm_in, a),
        ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [a, b], ir.VoidType(), SPAN), SPAN),
        _store(b, gm_out),
    ]
    for depth in range(4):
        iv = ir.Var(f"iv{depth}", ir.ScalarType(ir.DataType.INDEX), SPAN)
        stop = n if depth == 3 else two
        body = [ir.ForStmt(iv, zero, stop, one, [], ir.ControlFlowBody(body, [], SPAN), [], SPAN)]

    fn = ir.Function(
        "four_nested_loops_conservative",
        [gm_in, (gm_out, ir.ParamDirection.Out), n],
        [],
        ir.SeqStmts([alloc_a, alloc_b, *body, ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn, policy="conservative_prefix")
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)


def test_gate1_2c_100_trip_small_vec_loop_exact_finite_vec() -> None:
    """Gate 1.2C: 100-trip 2-op Vec loop qualifies through exact_finite_vec (previously refused at kMaxVisits=64)."""
    vt = _vec_type(16, 64, ir.DataType.FP32)
    gm_in = _gm_tensor("in0")
    gm_out = _gm_tensor("out")
    iv = ir.Var("iv", ir.ScalarType(ir.DataType.INDEX), SPAN)
    zero = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
    one = ir.ConstInt(1, ir.DataType.INDEX, SPAN)
    hundred = ir.ConstInt(100, ir.DataType.INDEX, SPAN)
    a, alloc_a = _alloc("a", vt, 0)
    b, alloc_b = _alloc("b", vt, 4096)

    loop = ir.ForStmt(
        iv,
        zero,
        hundred,
        one,
        [],
        ir.ControlFlowBody(
            [
                _load(gm_in, a),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [a, b], ir.VoidType(), SPAN), SPAN),
                _store(b, gm_out),
            ],
            [],
            SPAN,
        ),
        [],
        SPAN,
    )
    fn = ir.Function(
        "hundred_trip_small_vec_loop",
        [gm_in, (gm_out, ir.ParamDirection.Out)],
        [],
        ir.SeqStmts([alloc_a, alloc_b, loop, ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    realized = _realize(fn, policy="exact")
    assert realized.attrs.get(PYPTO_AUTOSYNC_ATTR) is True, dict(realized.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([realized], "P", SPAN))
    assert "pto.tabs" in pto and "pto.set_flag" in pto and "pto.wait_flag" in pto
