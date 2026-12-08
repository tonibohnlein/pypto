# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Exact scalar scan control and original native Vec byte windows."""

import pytest
from pypto import ir, passes, testing

from .sync_control_metrics import statements
from .test_compact_sync_analysis import placed_tile

pytestmark = pytest.mark.usefixtures("ascend_backend")


def scan_program(
    *, payload_inside_scan=False, narrow_overflow=False, partial_transfer=False, gm_unordered=False
):
    span = ir.Span.unknown()
    index, i32, i8, fp32, boolean = (
        ir.DataType.INDEX,
        ir.DataType.INT32,
        ir.DataType.INT8,
        ir.DataType.FP32,
        ir.DataType.BOOL,
    )

    def int_(n, dtype=index):
        return ir.ConstInt(n, dtype, span)

    def tup(*items):
        return ir.MakeTuple([int_(v) if isinstance(v, int) else v for v in items], span)

    def seq(*items):
        return ir.SeqStmts(list(items), span)

    def region(*stmts, values=()):
        return ir.ControlFlowBody(list(stmts), list(values), span)

    def op(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    logits = ir.Var("logits", ir.TensorType([1, 128], fp32), span)
    output = ir.Var("output", ir.TensorType([1, 8], i32), span)
    tile_type = ir.BufferType([1, 128], fp32, ir.MemorySpace.Vec)
    transfer_type = (
        ir.BufferType([1, 128], fp32, ir.MemorySpace.Vec, valid_shape=[-1, -1])
        if partial_transfer
        else tile_type
    )
    dm, alloc_dma = placed_tile("dma", transfer_type, 0, span)
    if partial_transfer:
        alloc_dma = ir.AssignStmt(
            dm,
            ir.Call(ir.get_op("buffer.alloc"), [tup(1, 8), int_(0)], transfer_type, span),
            span,
        )
    src, alloc_src = placed_tile("scan_tile", tile_type, 0, span)
    dst, alloc_dst = placed_tile(
        "result_tile", ir.BufferType([1, 8], i32, ir.MemorySpace.Vec), 512 if gm_unordered else 0, span
    )
    iteration = ir.Var("visit", ir.ScalarType(index), span)
    choice = ir.IterArg("choice", ir.ScalarType(i32), int_(0, i32), span)
    selected = ir.Var("selected", ir.ScalarType(i32), span)
    update = ir.Var("update", choice.type, span)
    offset = ir.Var("column", iteration.type, span)
    value = ir.Var("value", ir.ScalarType(fp32), span)
    condition = ir.Eq(value, ir.ConstFloat(0.0, fp32, span), boolean, span)
    prefix = []
    if narrow_overflow:
        wrapped = ir.Var("wrapped", ir.ScalarType(i8), span)
        prefix.append(ir.AssignStmt(wrapped, ir.Add(int_(127, i8), int_(1, i8), i8, span), span))
        condition = ir.Eq(wrapped, int_(-128, i8), boolean, span)
        payload_inside_scan = True
    set_choice = region(values=[ir.Cast(offset, i32, span)])
    if payload_inside_scan:
        set_choice = set_choice.append_stmt(op("buffer.full", int_(0, i32), dst))
    body = region(
        ir.AssignStmt(offset, ir.Sub(int_(95), iteration, index, span), span),
        ir.AssignStmt(
            value,
            ir.Call(ir.get_op("buffer.read"), [src, tup(0, offset)], value.type, span),
            span,
        ),
        *prefix,
        ir.IfStmt(condition, set_choice, region(values=[choice]), [update], span),
        values=[update],
    )
    scan = ir.ForStmt(iteration, int_(0), int_(96), int_(1), [choice], body, [selected], span)
    selected_arm = ir.IfStmt(
        ir.Eq(selected, int_(95, i32), boolean, span),
        region(op("buffer.full", int_(0, i32), dst)),
        region(op("buffer.full", int_(1, i32), dst)),
        [],
        span,
    )
    early_store = []
    if gm_unordered:
        early_store = [
            op("buffer.full", int_(0, i32), dst),
            op("buffer.store", dst, tup(0, 0), tup(1, 8), output),
        ]
    leaf = ir.Function(
        "scan",
        [logits, (output, ir.ParamDirection.Out)],
        [],
        seq(
            alloc_dma,
            alloc_src,
            alloc_dst,
            op("buffer.load", logits, tup(0, 0), tup(1, 128), dm),
            *early_store,
            scan,
            selected_arm,
            op("buffer.write", dst, tup(0, 0), selected),
            op("buffer.store", dst, tup(0, 0), tup(1, 8), output),
            ir.ReturnStmt([], span),
        ),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([leaf], "ExactScans", span)


def exact_attempt(report):
    return next(a for a in report["attempts"] if a["candidate"] == "exact finite Vec")


def test_long_static_scan_keeps_scalar_choices_and_unconditional_may_alias_order():
    program = scan_program()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        report = testing.audit_ordinary_sync(program, "scan", bind_physical=True)
        logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        assert passes.lower_sync()(logical).get_function("scan").attrs["pypto_autosync"]
    attempt = exact_attempt(report)
    assert attempt["stage"] == "ready", report["attempts"]
    assert [case["payloads"] for case in attempt["mathematics"]["cases"]] == [100, 100]
    for case in attempt["mathematics"]["cases"]:
        assert {(0, 1), (96, 97), (97, 98), (98, 99)} <= set(case["demands"])
    body = report["function"].body
    (scan,) = [s for s in statements(body) if isinstance(s, ir.ForStmt)]
    # Initial waits execute outside the fixed scan. The remaining condition
    # selects the original scalar value without affecting payload traffic.
    assert sum(isinstance(s, ir.IfStmt) for s in statements(scan.body.stmts)) == 1
    reads = [
        s
        for s in statements(body)
        if isinstance(s, ir.AssignStmt) and isinstance(s.value, ir.Call) and s.value.op.name == "buffer.read"
    ]
    assert len(reads) == 1


@pytest.mark.parametrize(
    "variant", ["payload_inside_scan", "narrow_overflow", "partial_transfer", "gm_unordered"]
)
def test_finite_scan_refuses_unproved_native_shape_or_dynamic_payload_selection(variant):
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        report = testing.audit_ordinary_sync(scan_program(**{variant: True}), "scan")
    attempt = exact_attempt(report)
    assert attempt["stage"] == "analysis"
    if variant in {"partial_transfer", "gm_unordered"}:
        assert "physical conflict" in attempt["reason"]
    else:
        assert "no original static case" in attempt["reason"]
