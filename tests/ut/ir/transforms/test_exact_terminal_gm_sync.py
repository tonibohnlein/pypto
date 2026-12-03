# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The selected matrix child can discharge unknown aliases at a sole GM exit."""

import pytest
from pypto import ir, passes, testing

from .test_conservative_sync_children import resident_child_fixture
from .test_scalar_tile_buffer_bridge import calls

pytestmark = pytest.mark.usefixtures("ascend_backend")


def terminal_dispatch(*, after_store=False, extra_visit=False):
    base, child = resident_child_fixture()
    span = base.span
    index = ir.DataType.INDEX
    scalar = ir.ScalarType(index)

    def ci(value):
        return ir.ConstInt(value, index, span)

    def payload(op, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(op), list(args), ir.VoidType(), span), span)

    assert isinstance(base.body, ir.SeqStmts)
    allocs = base.body.stmts[:5]
    mat_a, mat_b, left, right, acc = [stmt.var for stmt in allocs]
    source, weights, output = base.params
    rows = ir.Var("rows", scalar, span)
    # The formal tensor has a dynamic descriptor extent that ordinary exact
    # geometry cannot recover from this open orchestration signature.
    dynamic = ir.Var("dynamic", ir.TensorType([rows, source.type.shape[1]], source.type.dtype), span)
    block = ir.Var("block", scalar, span)
    block_def = ir.AssignStmt(block, ir.Call(ir.get_op("buffer.get_block_idx"), [], scalar, span), span)
    worker = ir.Var("worker", scalar, span)
    zero = ir.MakeTuple([ci(0), ci(0)], span)

    def shape(buffer):
        return ir.MakeTuple([ci(x) for x in buffer.type.shape], span)

    second_output = ir.Var("second_output", output.type, span)

    def region(name, target):
        load = payload("buffer.load", dynamic, zero, shape(mat_a), mat_a)
        coordinate = ir.Var(name, scalar, span)
        inner = ir.ForStmt(
            coordinate,
            child.start,
            child.stop,
            child.step,
            [],
            ir.SeqStmts([payload("buffer.matmul_acc", left, right, acc), ir.YieldStmt([], span)], span),
            [],
            span,
        )
        body = [
            load,
            payload("buffer.load", weights, zero, shape(mat_b), mat_b),
            payload("buffer.copy", mat_a, left),
            payload("buffer.copy", mat_b, right),
            payload("buffer.matmul", left, right, acc),
            inner,
            payload("buffer.store", acc, zero, shape(acc), target),
        ]
        if after_store:
            body.append(payload("buffer.load", dynamic, zero, shape(mat_a), mat_a))
        return ir.SeqStmts([*body, ir.YieldStmt([], span)], span)

    split = ir.IfStmt(
        ir.Lt(worker, ci(1), ir.DataType.BOOL, span),
        region("left_k", output),
        region("right_k", second_output),
        [],
        span,
    )
    selected = ir.ForStmt(
        worker,
        block,
        ci(4 if extra_visit else 2),
        ci(2),
        [],
        ir.SeqStmts([split, ir.YieldStmt([], span)], span),
        [],
        span,
    )
    params = [dynamic, weights, (output, ir.ParamDirection.Out), (second_output, ir.ParamDirection.Out)]
    leaf = ir.Function(
        "leaf",
        params,
        [],
        ir.SeqStmts([*allocs, block_def, selected, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )

    def call_forward(name, kind, target, attrs):
        arguments = [ir.Var(v.name_hint, v.type, span) for v in leaf.params]
        call = ir.Call(ir.GlobalVar(target), arguments, ir.VoidType(), span)
        signature = list(zip(arguments, leaf.param_directions, strict=True))
        body = ir.SeqStmts([ir.EvalStmt(call, span), ir.ReturnStmt([], span)], span)
        return ir.Function(name, signature, [], body, span, kind, attrs=attrs)

    wrapper = call_forward("wrapper", ir.FunctionType.Spmd, "leaf", {"core_num": ci(2)})
    main = call_forward("main", ir.FunctionType.Orchestration, "wrapper", {})
    return ir.Program([leaf, wrapper, main], "TerminalChild", span)


@pytest.mark.parametrize("after_store", [False, True])
def test_terminal_gm_projection_covers_both_selected_children(after_store):
    program = terminal_dispatch(after_store=after_store)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        report = testing.audit_ordinary_sync(program, "leaf")
    exact = next(
        attempt for attempt in report["attempts"] if attempt["candidate"] == "exact terminal GM projection"
    )
    if after_store:
        assert exact["stage"] == "analysis"
        assert exact["mathematics"] is None
        assert "not ordered after all potentially aliased input loads" in exact["reason"]
    else:
        assert exact["stage"] == "ready", exact["reason"]
        assert exact["mathematics"] is not None
        # Each block reaches a different physical store. The merged logical
        # export must retain both source arms and no alias assumption.
        logical = exact["logical"]
        assert len(calls(ir.Program([logical], "TerminalLeaf", logical.span), "buffer.store")) == 2


def test_a_second_outer_visit_revokes_the_terminal_projection():
    # The added visit can issue a later GM read and a second store. The
    # singleton branch proof from the original launch no longer applies.
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        report = testing.audit_ordinary_sync(terminal_dispatch(extra_visit=True), "leaf")
    attempt = next(row for row in report["attempts"] if row["candidate"] == "exact terminal GM projection")
    assert attempt["stage"] == "analysis"
    assert attempt["mathematics"] is None
