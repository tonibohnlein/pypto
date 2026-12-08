# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check borrowed event banks against the actual compact child byte ports."""

import pytest
import torch
from pypto import ir, passes, testing

from .sync_control_metrics import trace_control
from .test_autosync_switch import clone
from .test_tilelang_gemm_sync import (
    aic_function,
    collect_sync_metrics,
    jit_tilelang_swizzle_gemm,
    jit_tilelang_swizzle_tail_gemm,
    lower_jit,
    specialize_launch_bounds,
)

pytestmark = pytest.mark.usefixtures("ascend_backend")


def test_swizzled_child_banks_match_original_slot_ports():
    program = lower_jit(
        jit_tilelang_swizzle_tail_gemm,
        [((4096, 4096), torch.float16), ((4096, 2560), torch.float16), ((4096, 2560), torch.float16)],
    )
    worker = aic_function(program)
    src, dst = ir.PipeType.MTE1, ir.PipeType.MTE2

    def key(port):
        return port["operation"], tuple(n for _, n in port["visits_outer_first"])

    with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=False):
        report = testing.analyze_conservative_sync(worker, automatic_children=True)
        (child,) = [i for i, row in enumerate(report["children"]) if isinstance(row["scope"], ir.ForStmt)]
        ports = []
        for address, length in ((0, 65536), (65536, 65536), (131072, 131072), (262144, 131072)):
            boundary = testing.query_child_region_byte(
                worker, child, ir.MemorySpace.Mat, address, True, src, 0, length=length
            )["exact"]
            (first_write,) = boundary["first_conflicts"]
            readers = [port for port in boundary["outstanding"] if not port["write"]]
            last_reader = max(readers, key=lambda port: key(port)[1])
            ports.append((key(last_reader), key(first_write)))

        logical = aic_function(passes.optimize_sync()(passes.insert_sync()(program)))
        (physical,) = testing.lower_sync_schedule(logical, complete_invocation=True)["physical_cases"]

    bank_rows = [
        bank
        for region in physical["retained_region_resources"]
        for bank in region["recurring_banks"]
        if bank["bank"][:2] == (src, dst)
    ]
    # The four bank lifetimes reopen at different original cuts. Check both
    # sides against independent byte queries, including the nested reader visit.
    assert len({bank["bank"] for bank in bank_rows}) == len(bank_rows) == 4
    bank_ports = [(key(bank["publish_after"]), key(bank["consume_before"])) for bank in bank_rows]

    def matches(pair, candidate):
        return all(
            original.same_as(operation) and visits == observed
            for (original, visits), (operation, observed) in zip(pair, candidate, strict=True)
        )

    matched = set()
    for pair in ports:
        (index,) = [i for i, candidate in enumerate(bank_ports) if matches(pair, candidate)]
        assert index not in matched
        matched.add(index)
    assert len(matched) == len(bank_ports)


def test_generated_recurrence_uses_slot_banks_only_between_visits():
    program = lower_jit(
        jit_tilelang_swizzle_tail_gemm,
        [((4096, 4096), torch.float16), ((4096, 2560), torch.float16), ((4096, 2560), torch.float16)],
    )
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=True,
    ):
        fused = aic_function(passes.realize_sync()(program))
        staged = aic_function(passes.lower_sync()(passes.optimize_sync()(passes.insert_sync()(program))))

    # Every extended bank reuses its original command sites. One of the
    # publication guards uses a branch-local INDEX binding.
    before, after = collect_sync_metrics(staged), collect_sync_metrics(fused)
    for command in ("set_flag", "wait_flag"):
        assert before[command] == after[command]

    def publications(fn, worker, stride):
        bound = specialize_launch_bounds(fn, block_idx=worker, block_num=stride)
        commands = trace_control(bound).trace
        ids = []
        for op, *fields in commands:
            if op == ir.get_op("system.set_flag").name:
                kwargs = dict(fields[0])
                if (kwargs["src_pipe"], kwargs["dst_pipe"]) == (
                    ir.PipeType.MTE1.value,
                    ir.PipeType.MTE2.value,
                ):
                    ids.append(kwargs["event_id"])
        return ids

    # The same loop body runs zero, one, two, or three times. The staged
    # input contains an explicit whole-prefix handoff on every visit.
    for worker, stride, visits in ((320, 321, 0), (319, 320, 1), (1, 160, 2), (0, 150, 3)):
        old = publications(staged, worker, stride)
        new = publications(fused, worker, stride)
        assert old.count(0) == visits
        assert new.count(0) == min(1, visits)
        for event in set(old) | set(new):
            if event != 0:
                assert new.count(event) == old.count(event) + max(0, visits - 1)


@pytest.mark.parametrize(
    ("kernel", "width", "separated", "improves"),
    [
        (jit_tilelang_swizzle_gemm, 8192, False, False),
        (jit_tilelang_swizzle_tail_gemm, 2560, False, False),
        (jit_tilelang_swizzle_tail_gemm, 2560, True, True),
    ],
    ids=["full-may-alias", "tail-may-alias", "tail-separated"],
)
def test_retained_recurrence_requires_strict_frontier_improvement(kernel, width, separated, improves):
    program = lower_jit(
        kernel,
        [((4096, 4096), torch.float16), ((4096, width), torch.float16), ((4096, width), torch.float16)],
    )
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=separated,
    ):
        report = testing.audit_ordinary_sync(
            program,
            aic_function(program).name,
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy(),
        )
    direction = (ir.PipeType.MTE1, ir.PipeType.MTE2)
    (attempt,) = [
        row
        for row in report["schedule"]["allocation_attempts"]
        if row["direction"] == direction and row["status"].startswith("retained_recurring_handoff")
    ]
    assert report["function"].attrs["pypto_autosync"]
    if improves:
        assert attempt["status"] == "retained_recurring_handoff", attempt
    else:
        assert attempt["status"] == "retained_recurring_handoff_declined", attempt
        # The independent FIX service already delivers the relevant prefix
        # to MTE2, so the extra bank traffic would change no payload order.
        assert "every original payload completion frontier unchanged" in attempt["reason"]


def test_overlapping_parent_reader_keeps_recurring_entry_service():
    program = lower_jit(
        jit_tilelang_swizzle_tail_gemm,
        [((4096, 4096), torch.float16), ((4096, 2560), torch.float16), ((4096, 2560), torch.float16)],
    )
    worker = aic_function(program)
    root = worker.body.stmts
    parent = next(stmt for stmt in root if isinstance(stmt, ir.ForStmt))
    child = next(stmt for stmt in parent.body.stmts.stmts if isinstance(stmt, ir.ForStmt))
    leaf = next(stmt for stmt in child.body.stmts.stmts if isinstance(stmt, ir.ForStmt))
    leaf_body = leaf.body.stmts.stmts
    extract = ir.get_op("buffer.extract").name
    sample = next(
        stmt.expr
        for stmt in leaf_body
        if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call) and stmt.expr.op.name == extract
    )
    span = worker.span
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)

    def slot_for(handle, name):
        definition = next(
            stmt for stmt in leaf_body if isinstance(stmt, ir.AssignStmt) and stmt.var.same_as(handle)
        )
        assert definition.value.op.name == ir.get_op("buffer.slot").name
        result = ir.Var(name, handle.type, span)
        selected = ir.Call(definition.value.op, [definition.value.args[0], zero], handle.type, span)
        return result, ir.AssignStmt(result, selected, span)

    resident, select_mat = slot_for(sample.args[0], "late_mat_slot")
    scratch, select_left = slot_for(sample.args[-1], "late_left_slot")
    late_read = ir.EvalStmt(ir.Call(sample.op, [resident, zero, zero, scratch], sample.type, span), span)
    # This read issues after the last eligible child publication for slot
    # zero, and the next K invocation's first load overwrites that slot.
    repeated = ir.ForStmt(
        parent.loop_var,
        parent.start,
        parent.stop,
        parent.step,
        [],
        ir.ControlFlowBody([*parent.body.stmts.stmts, select_mat, select_left, late_read], [], span),
        [],
        span,
    )
    changed = clone(
        worker, body=ir.SeqStmts([repeated if stmt.same_as(parent) else stmt for stmt in root], span)
    )
    mutated = ir.Program(
        [changed if function.same_as(worker) else function for function in program.functions.values()],
        program.name,
        program.span,
    )
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        report = testing.audit_ordinary_sync(
            mutated, changed.name, bind_physical=True, schedule_policy=testing.SyncSchedulePolicy()
        )
    assert report["function"].attrs["pypto_autosync"]
    direction = (ir.PipeType.MTE1, ir.PipeType.MTE2)
    attempts = [row for row in report["schedule"]["allocation_attempts"] if row["direction"] == direction]
    assert not any(row["status"] == "retained_recurring_handoff" for row in attempts)
    assert any(
        row["status"] == "retained_recurring_handoff_declined"
        and "original byte hazard unordered" in row["reason"]
        and "buffer.extract -> buffer.load" in row["reason"]
        for row in attempts
    )
