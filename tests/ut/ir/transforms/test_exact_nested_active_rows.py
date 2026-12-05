# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Original row guards and the selected native reduction workspace."""

import pytest
from pypto import ir, passes, testing

pytestmark = pytest.mark.usefixtures("ascend_backend")


def row_reduction(width, *, overlap_scratch=True, unproved_tail=False):
    span = ir.Span.unknown()
    index = ir.DataType.INDEX
    scalar = ir.ScalarType(index)
    fp32 = ir.DataType.FP32

    def ci(n):
        return ir.ConstInt(n, index, span)

    def var(name):
        return ir.Var(name, scalar, span)

    def tup(*items):
        return ir.MakeTuple([ci(v) if isinstance(v, int) else v for v in items], span)

    def call(name, *args, type=None):
        return ir.Call(ir.get_op(name), list(args), type or ir.VoidType(), span)

    def eval_(name, *args):
        return ir.EvalStmt(call(name, *args), span)

    def body(*statements):
        return ir.ControlFlowBody(list(statements), [], span)

    def loop(iv, count, *statements):
        return ir.ForStmt(iv, ci(0), ci(count), ci(1), [], body(*statements), [], span)

    def tile(name, shape, address, *, dynamic=False, column=False):
        type = ir.BufferType(
            shape,
            fp32,
            ir.MemorySpace.Vec,
            valid_shape=[-1, -1] if dynamic else [],
            blayout=ir.TileLayout.col_major if column else ir.TileLayout.row_major,
        )
        handle = ir.Var(name, type, span)
        return handle, ir.AssignStmt(
            handle, call("buffer.alloc", tup(*(shape if dynamic else [])), ci(address), type=type), span
        )

    source = ir.Var("source", ir.TensorType([16, 2 * width], fp32), span)
    carrier = ir.Var("carrier", ir.TensorType([1, width], fp32), span)
    total, work, inner = [var(name) for name in ("total", "work", "inner")]
    row0, rows = var("row0"), var("rows")
    data, data_def = tile("data", [8, width], 0, dynamic=True)
    scratch, scratch_def = tile("scratch", [8, width], 8 * width * 4)
    gamma, gamma_def = tile("gamma", [1, width], (8 if overlap_scratch else 17) * width * 4)
    result, result_def = tile("result", [8, 1], 16 * width * 4, dynamic=True, column=True)
    offset = ir.Mul(inner, ci(width), index, span)
    condition = ir.And(
        ir.Gt(rows, ci(1 if unproved_tail else 0), ir.DataType.BOOL, span),
        ir.Le(rows, ci(8), ir.DataType.BOOL, span),
        ir.DataType.BOOL,
        span,
    )
    gamma_load = eval_("buffer.load", carrier, tup(0, 0), tup(1, width), gamma)
    work_body = loop(
        inner,
        2,
        eval_("buffer.set_validshape", data, tup(rows, width)),
        eval_("buffer.load", source, tup(row0, offset), tup(rows, width), data),
        eval_("buffer.set_validshape", result, tup(rows, 1)),
        eval_("buffer.row_sum", data, scratch, result),
        ir.IfStmt(condition, body(gamma_load), ir.ControlFlowBody(span), [], span),
    )
    work_shape = ir.AssignStmt(rows, ir.Min(ir.Sub(total, row0, index, span), ci(8), index, span), span)
    selected = ir.IfStmt(
        ir.Lt(row0, total, ir.DataType.BOOL, span),
        body(work_shape, work_body),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    visits = loop(work, 2, ir.AssignStmt(row0, ir.Mul(work, ci(8), index, span), span), selected)
    leaf = ir.Function(
        "worker",
        [source, carrier, total],
        [],
        ir.SeqStmts([data_def, scratch_def, gamma_def, result_def, visits, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([leaf], "ReductionPrefix", span)


@pytest.mark.parametrize(("width", "overlap_scratch"), [(64, True), (256, True), (256, False)])
def test_nested_prefix_distinguishes_reduction_workspace_effects(width, overlap_scratch):
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        report = testing.audit_ordinary_sync(
            row_reduction(width, overlap_scratch=overlap_scratch), "worker", bind_physical=True
        )
    attempt = report["attempts"][-1]
    assert attempt["candidate"] == "exact finite Vec", report["attempts"]
    assert attempt["stage"] == "ready"
    math = attempt["mathematics"]
    assert math["active_visit_prefix"]
    (case,) = math["cases"]
    assert case["payloads"] == 12
    # Reducing 256 FP32 columns writes the gamma carrier's actual address
    # through FillTmp when their addresses overlap. One-repeat reduction of
    # 64 columns skips scratch.
    assert ((1, 2) in case["demands"]) == (width == 256 and overlap_scratch)


def test_nested_prefix_refuses_a_payload_guard_that_can_skip_one_active_row():
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        report = testing.audit_ordinary_sync(row_reduction(256, unproved_tail=True), "worker")
    attempt = next(a for a in report["attempts"] if a["candidate"] == "exact finite Vec")
    assert attempt["stage"] == "analysis"
    assert "no active-row implication" in attempt["reason"]
