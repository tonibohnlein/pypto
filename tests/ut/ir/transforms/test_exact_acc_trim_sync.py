# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Exact composition of dynamic accumulator writeback and counted matrix work."""

import pytest
from pypto import ir, passes, testing
from pypto import language as pl

from .test_conservative_sync_children import resident_child_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def trim_program(
    *,
    static_rows=None,
    overlap=False,
    another_payload=False,
    correlated=False,
    bad_call=False,
    repeat=False,
    reorder=False,
):
    base, _ = resident_child_fixture(m=16, n=16)
    span = base.span
    index = ir.DataType.INDEX
    scalar = ir.ScalarType(index)

    def ci(x):
        return ir.ConstInt(x, index, span)

    def var(name):
        return ir.Var(name, scalar, span)

    def tup(*items):
        return ir.MakeTuple([ci(x) if isinstance(x, int) else x for x in items], span)

    def seq(*stmts):
        return ir.SeqStmts(list(stmts), span)

    def op(name, *args, ty=None):
        return ir.Call(ir.get_op(name), list(args), ty or ir.VoidType(), span)

    def payload(name, *args):
        return ir.EvalStmt(op(name, *args), span)

    assert isinstance(base.body, ir.SeqStmts)
    allocs = base.body.stmts[:5]
    data, weights, _ = base.params
    old_loop = base.body.stmts[5]
    assert isinstance(old_loop, ir.ForStmt) and isinstance(old_loop.body, ir.ControlFlowBody)
    active = var("active")
    leading = var("leading") if correlated else active
    row_origin = var("row_origin") if correlated else ci(0)
    out = ir.Var("out", ir.TensorType([leading, 32], ir.DataType.FP32), span)
    trim_type = ir.BufferType(
        [16, 16],
        ir.DataType.FP32,
        ir.MemorySpace.Acc,
        valid_shape=[-1, -1],
        blayout=ir.TileLayout.col_major,
        slayout=ir.TileLayout.row_major,
        fractal=1024,
    )
    trim = ir.Var("trim", trim_type, span)
    alloc = ir.AssignStmt(trim, op("buffer.alloc", tup(16, 16), ci(0), ty=trim_type), span)
    if correlated:
        rows = active
        definitions = []
    else:
        rows = var("active_capped")
        definitions = [ir.AssignStmt(rows, ir.Min(active, ci(16), index, span), span)]
    column = ir.Mul(old_loop.loop_var, ci(8 if overlap else 16), index, span)
    row_count = tup(rows, 16)
    store = payload("buffer.store", trim, tup(row_origin, column), row_count, out)
    arm = [payload("buffer.set_validshape", trim, row_count), store]
    if another_payload:
        first_transfer = old_loop.body.stmts.stmts[0]
        assert isinstance(first_transfer, ir.EvalStmt) and isinstance(first_transfer.expr, ir.Call)
        # A further DMA after writeback would have its own synchronization cut.
        arm.append(payload(first_transfer.expr.op.name, *first_transfer.expr.args))
    guard = ir.Gt(rows, ci(0), ir.DataType.BOOL, span)
    if correlated:
        guard = ir.And(guard, ir.Le(rows, ci(16), ir.DataType.BOOL, span), ir.DataType.BOOL, span)
    selected = ir.IfStmt(guard, ir.ControlFlowBody(arm, [], span), ir.ControlFlowBody(span), [], span)
    body = old_loop.body.with_stmts([*old_loop.body.stmts.stmts[:-1], selected])
    outer = ir.ForStmt(old_loop.loop_var, ci(0), ci(2), ci(1), [], body, [], span)
    if repeat:
        outer = ir.ForStmt(
            var("revisit"), ci(0), ci(2), ci(1), [], ir.ControlFlowBody([outer], [], span), [], span
        )
    tail = [row_origin] if correlated else []
    leaf_params = [active, data, weights, (out, ir.ParamDirection.Out), *tail]
    leaf = ir.Function(
        "worker",
        leaf_params,
        [out.type],
        seq(*allocs, alloc, *definitions, outer, ir.ReturnStmt([out], span)),
        span,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )

    def forwarded(target, arguments, shape):
        handles = [
            ir.Var("data", data.type, span),
            ir.Var("weights", weights.type, span),
            ir.Var("out", ir.TensorType([shape, 32], ir.DataType.FP32), span),
        ]
        values = [arguments[0], *handles, *arguments[1:]]
        invocation = ir.EvalStmt(ir.Call(ir.GlobalVar(target), values, ir.VoidType(), span), span)
        return handles, values, invocation

    wrapper_active = var("active")
    wrapper_leading = var("leading") if correlated else wrapper_active
    wrapper_extra = [var("row_origin")] if correlated else []
    _, wrapper_params, wrapper_call = forwarded("worker", [wrapper_active, *wrapper_extra], wrapper_leading)
    if reorder:
        wrapper_params[0], wrapper_params[-1] = wrapper_params[-1], wrapper_params[0]
    wrapper = ir.Function(
        "dispatch",
        [*wrapper_params[:3], (wrapper_params[3], ir.ParamDirection.Out), *wrapper_params[4:]],
        [],
        seq(wrapper_call, ir.ReturnStmt([], span)),
        span,
        ir.FunctionType.Spmd,
        attrs={"core_num": ci(1)},
    )

    host_leading = var("leading")
    host_rows = ci(static_rows) if static_rows is not None else host_leading
    host_origin, slab = var("row_origin"), var("slab")
    if correlated:
        host_rows = var("active")
    arguments = [host_rows, host_origin] if correlated else [host_rows]
    if reorder:
        arguments.reverse()
    host_handles, _, host_call = forwarded(
        "dispatch",
        arguments,
        host_leading if correlated else host_rows,
    )
    if correlated:
        origin = ir.AssignStmt(host_origin, ir.Mul(slab, ci(16), index, span), span)
        remaining = ir.Sub(host_leading, host_origin, index, span)
        count = ir.AssignStmt(host_rows, ir.Min(remaining, ci(16), index, span), span)
        upper = ir.FloorDiv(ir.Add(host_leading, ci(15), index, span), ci(16), index, span)
        host_call = ir.ForStmt(
            slab, ci(0), upper, ci(1), [], ir.ControlFlowBody([origin, count, host_call], [], span), [], span
        )
    extra = []
    if bad_call:
        extra.append(
            ir.EvalStmt(
                ir.Call(ir.GlobalVar("dispatch"), [ci(16), *host_handles, ci(16)], ir.VoidType(), span),
                span,
            )
        )
    host = ir.Function(
        "host",
        host_handles,
        [],
        seq(host_call, *extra, ir.ReturnStmt([], span)),
        span,
        ir.FunctionType.Orchestration,
    )
    return ir.Program([leaf, wrapper, host], "DynamicStore", span)


def audit(program, *, disjoint=False, physical=True):
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=disjoint,
        memory_planner=passes.MemoryPlanner.PYPTO,
    ):
        return testing.audit_ordinary_sync(program, "worker", bind_physical=physical)


@pytest.mark.parametrize("disjoint", [False, True])
@pytest.mark.parametrize("static_rows", [None, 0, 8])
def test_acc_trim_composes_whole_root(static_rows, disjoint):
    report = audit(trim_program(static_rows=static_rows), disjoint=disjoint)
    assert report["attempts"][-1]["candidate"] == "exact geometry", [
        (attempt["candidate"], attempt["stage"], attempt["reason"]) for attempt in report["attempts"]
    ]


@pytest.mark.parametrize("reorder", [False, True])
def test_original_caller_proves_tail_row_coverage_across_forwarding(reorder):
    report = audit(trim_program(correlated=True, reorder=reorder))
    assert report["attempts"][-1]["candidate"] == "exact geometry", report["attempts"][-1]["reason"]


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"overlap": True}, "column bands must be disjoint"),
        ({"repeat": True}, "column bands must be disjoint"),
        ({"another_payload": True}, "requires a sole writeback payload"),
        ({"correlated": True, "bad_call": True}, "Dynamic allocation extent"),
    ],
)
def test_acc_trim_declines_unproved_conflicts(arguments, reason):
    report = audit(trim_program(**arguments), physical=False)
    attempt = report["attempts"][0]
    assert attempt["stage"] != "ready"
    assert reason in attempt["reason"]


@pytest.mark.parametrize("encoding", ["python", "msgpack"])
def test_staged_lower_rechecks_original_output_coverage(encoding):
    program = trim_program(correlated=True)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        memory_planner=passes.MemoryPlanner.PYPTO,
    ):
        logical = passes.insert_sync()(program)
        bad = trim_program(correlated=True, bad_call=True)
        placed = ir.Program([logical.get_function("worker")], "StagedAcc", program.span)
        if encoding == "python":
            restored = pl.parse_program(placed.as_python(format=False))
        else:
            restored = ir.deserialize(ir.serialize(placed))
        ir.assert_structural_equal(restored, placed, enable_auto_mapping=True)
        worker = restored.get_function("worker")
        good = ir.Program(
            [worker, logical.get_function("dispatch"), logical.get_function("host")],
            logical.name,
            logical.span,
        )
        changed = ir.Program(
            [worker, logical.get_function("dispatch"), bad.get_function("host")],
            logical.name,
            logical.span,
        )
        bound = passes.lower_sync()(good)
        assert bound.get_function("worker").attrs["pypto_autosync"]
        with pytest.raises(Exception, match="GM row coverage used by InsertSync"):
            passes.lower_sync()(changed)


@pytest.mark.parametrize("disjoint", [False, True])
def test_trim_store_completion_orders_next_weight_load_only_when_it_may_alias(disjoint):
    attempt = audit(trim_program(static_rows=8), disjoint=disjoint)["attempts"][0]
    assert attempt["stage"] == "ready", attempt["reason"]
    numeric = attempt["mathematics"].select_case(0, {0: 8})
    regions = numeric.describe()["regions"]
    next_weight_load = list(
        (r, s)
        for r, region in enumerate(regions)
        for s, site in enumerate(region["sites"])
        if site["original"].op.name == "buffer.load"
    )[1]
    store = next(
        (r, s)
        for r, region in enumerate(regions)
        for s, site in enumerate(region["sites"])
        if site["original"].op.name == "buffer.store"
    )
    source = (store[0], 0, store[1])
    target = (next_weight_load[0], 1, next_weight_load[1])
    assert numeric.precedes(source, True, target, False) is not disjoint


def test_unresolved_recursive_dispatch_supplies_no_row_coverage():
    program = trim_program(correlated=True)
    wrapper = program.get_function("dispatch")
    assert isinstance(wrapper.body, ir.SeqStmts)
    span = wrapper.span
    backedge = ir.Call(ir.GlobalVar(wrapper.name), list(wrapper.params), ir.VoidType(), span)
    recursive = ir.Function(
        wrapper.name,
        list(zip(wrapper.params, wrapper.param_directions, strict=True)),
        [],
        ir.SeqStmts([ir.EvalStmt(backedge, span), *wrapper.body.stmts], span),
        span,
        wrapper.func_type,
        attrs=wrapper.attrs,
    )
    unresolved = ir.Program(
        [program.get_function("worker"), recursive, program.get_function("host")], program.name, span
    )
    coverage = testing.sync_invocation_evidence(unresolved)["gm_row_coverage"]
    assert "dispatch" not in coverage
    assert "worker" not in coverage
