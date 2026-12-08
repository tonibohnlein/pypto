# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay byte-specific reader release across branch, inner slot wrap and outer recurrence."""

from itertools import product

import pytest
from pypto import codegen, ir, passes, testing
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas

from .sync_closed_command_oracle import opname
from .test_finite_sync_analysis import closure
from .test_regional_reader_boundary import OPTIONS, FlagCuts, compile_family, replay

pytestmark = pytest.mark.usefixtures("ascend_backend")


def rotating_reader(target_slot, arms, *, moving_origin=False, overwrite_both=False, siblings=None):
    span = ir.Span.unknown()
    index, fp, boolean = ir.DataType.INDEX, ir.DataType.FP32, ir.DataType.BOOL

    def ci(n):
        return ir.ConstInt(n, index, span)

    def pair(a, b):
        return ir.MakeTuple([ci(a), ci(b)], span)

    def op(name, args, result=None):
        return ir.Call(ir.get_op("buffer." + name), args, result or ir.VoidType(), span)

    def payload(name, *args):
        return ir.EvalStmt(op(name, list(args)), span)

    def allocate(name, kind, address):
        v = ir.Var(name, kind, span)
        return v, ir.AssignStmt(v, op("alloc", [ir.MakeTuple([], span), ci(address)], kind), span)

    def loop(iv, stop, body):
        return ir.ForStmt(iv, ci(0), stop, ci(1), [], ir.ControlFlowBody(body, [], span), [], span)

    slot_type = ir.BufferType([1, 64], fp, ir.MemorySpace.Vec)
    half_type = ir.BufferType([1, 32], fp, ir.MemorySpace.Vec)
    ring_type = ir.MultiBufferType(slot_type, 2)
    ring = ir.Var("ring", ring_type, span)
    ring_alloc = ir.AssignStmt(ring, op("alloc_multi", [ir.MakeTuple([], span), ci(0)], ring_type), span)
    dest, dest_alloc = allocate("destination", slot_type, 512)
    other, other_alloc = allocate("other", slot_type, 768)
    partial, partial_alloc = allocate("upper_half", half_type, target_slot * 256 + 128)
    opposite, opposite_alloc = allocate("opposite_half", half_type, (1 - target_slot) * 256 + 128)
    all_bytes = ir.BufferType([1, 128], fp, ir.MemorySpace.Vec)
    initial, initial_alloc = allocate("both_slots", all_bytes, 0)
    x = ir.Var("x", ir.TensorType([1, 128], fp), span)
    repeat, outer, inner = (ir.Var(n, ir.ScalarType(index), span) for n in ("repeat", "outer", "inner"))
    enabled = ir.Var("enabled", ir.ScalarType(boolean), span)
    prefill = payload("load", x, pair(0, 0), pair(1, 128), initial)
    init_other = payload("full", ir.ConstFloat(2.0, fp, span), other)
    slot = ir.Var("slot", slot_type, span)
    position = ir.Add(inner, outer, index, span) if moving_origin else inner
    select = ir.AssignStmt(
        slot, op("slot", [ring, ir.FloorMod(position, ci(2), index, span)], slot_type), span
    )
    yes = payload("abs", slot, dest)
    if arms == "skip":
        no = None
    else:
        no = payload("rsqrt", slot if arms == "equivalent" else other, dest)
    if arms == "else_only":
        yes, no = payload("rsqrt", other, dest), yes
    branch = ir.IfStmt(
        enabled,
        ir.ControlFlowBody([yes], [], span),
        ir.ControlFlowBody([no] if no is not None else [], [], span),
        [],
        span,
    )
    trailing = payload("full", ir.ConstFloat(3.0, fp, span), other)
    inner_loop = loop(inner, outer, [select, branch, trailing])
    overwrite = payload("load", x, pair(0, 0), pair(1, 32), partial)
    epilogue = [overwrite]
    extra_allocs = []
    if overwrite_both:
        extra_allocs.append(opposite_alloc)
        epilogue.append(payload("load", x, pair(0, 0), pair(1, 32), opposite))
    repeated = [inner_loop]
    if siblings is not None:
        # Two siblings can execute different numbers of visits. Only reads of
        # the overwritten bytes can change which child supplies the release.
        for name, count in (("before", repeat), ("after", outer)):
            iv = ir.Var(name, ir.ScalarType(index), span)
            if siblings == name:
                sibling_slot = ir.Var(name + "_slot", slot_type, span)
                bind = ir.AssignStmt(sibling_slot, op("slot", [ring, ci(target_slot)], slot_type), span)
                work = [bind, payload("abs", sibling_slot, dest)]
            else:
                work = [payload("abs", other, dest)]
            sibling = loop(iv, count, work)
            if name == "before":
                repeated.insert(0, sibling)
            else:
                repeated.append(sibling)
    outer_loop = loop(outer, repeat, [*repeated, *epilogue])
    return ir.Function(
        "repeat_reader",
        [x, repeat, enabled],
        [],
        ir.SeqStmts(
            [
                ring_alloc,
                dest_alloc,
                other_alloc,
                partial_alloc,
                *extra_allocs,
                initial_alloc,
                prefill,
                init_other,
                outer_loop,
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def allocated_reader_flag(staged):
    with passes.PassContext([], **OPTIONS):
        physical = testing.lower_sync_schedule(staged, complete_invocation=True)
    return next(
        int(row["reason"].split()[-1])
        for row in physical["physical_cases"][0]["allocation_attempts"]
        if row["status"] == "regional_reader_boundary"
        and row["direction"] == (ir.PipeType.V, ir.PipeType.MTE2)
    )


@pytest.mark.parametrize("arms,target", tuple(product(("skip", "equivalent", "different"), (0, 1))))
def test_repeat_slot_exit_orders_only_the_last_conflicting_reader(arms, target):
    original = rotating_reader(target, arms)
    staged, lowered, realized, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "regional last reader", report["attempts"]
    ir.assert_structural_equal(lowered, realized)
    flag = allocated_reader_flag(staged)
    for trips, enabled in product((0, 1, 2, 3, 5), (False, True)):
        outcome = replay(original, realized, {1: trips, 2: enabled})
        expected = []
        cursor = 2  # initialization of the ring and independent tile
        witness = None
        for outer in range(trips):
            last = None
            for inner in range(outer):
                if enabled or arms != "skip":
                    if (enabled or arms == "equivalent") and inner % 2 == target:
                        last = cursor
                    cursor += 1
                cursor += 1  # unrelated V fill
            if last is not None:
                expected.extend([(opname("system.set_flag"), last + 1), (opname("system.wait_flag"), cursor)])
                witness = (("payload", last, "C"), ("payload", cursor, "I"))
                assert witness in outcome.order
                assert (("payload", cursor - 1, "C"), ("payload", cursor, "I")) not in outcome.order
            cursor += 1
        assert cursor == len(outcome.payloads)
        observed = [
            (op, cut)
            for op, src, dst, event, cut in outcome.flag_cuts
            if (src, dst, event) == (int(ir.PipeType.V), int(ir.PipeType.MTE2), flag)
        ]
        assert observed == expected
        if trips == 3 and enabled and witness:

            class DropWait(ir.IRMutator):
                def visit_eval_stmt(self, stmt):
                    call = stmt.expr
                    if isinstance(call, ir.Call) and call.op.name == opname("system.wait_flag"):
                        kw = call.kwargs
                        if (kw["src_pipe"], kw["dst_pipe"], kw["event_id"]) == (
                            int(ir.PipeType.V),
                            int(ir.PipeType.MTE2),
                            flag,
                        ):
                            return ir.SeqStmts([], stmt.span)
                    return super().visit_eval_stmt(stmt)

            mutant = DropWait().visit_function(realized)
            # Keep one outer iteration with a publication to isolate the memory witness.
            broken = FlagCuts(mutant, {1: target + 2, 2: True})
            broken.execute(mutant.body, dict(broken.env))
            overwrite = len(broken.payloads) - 1
            preceding = next(
                i for i in reversed(range(overwrite)) if broken.payloads[i][2] & broken.payloads[overwrite][3]
            )
            assert (("payload", preceding, "C"), ("payload", overwrite, "I")) not in closure(
                broken.vertices, broken.edges
            )


@pytest.mark.parametrize("target", [0, 1])
def test_reversed_branch_arm_releases_the_same_rotating_slot(target):
    source = rotating_reader(target, "else_only")
    logical, _, final, report = compile_family(source)
    assert report["attempts"][-1]["candidate"] == "regional last reader", report["attempts"]
    event = allocated_reader_flag(logical)
    for enabled in (True, False):
        result = replay(source, final, {1: 5, 2: enabled})
        pairs = [
            (name, cut)
            for name, src, dst, flag, cut in result.flag_cuts
            if (src, dst, flag) == (int(ir.PipeType.V), int(ir.PipeType.MTE2), event)
        ]
        if enabled:
            assert pairs == []
        else:
            assert len(pairs) == 2 * (4 - target)


@pytest.mark.parametrize("target", [0, 1])
def test_later_overwrite_keeps_other_slot_reader(target):
    original = rotating_reader(target, "different", overwrite_both=True)
    _, _, realized, _ = compile_family(original)
    for trips, enabled in product((0, 2, 5), (False, True)):
        # The first partial write must leave the opposite slot's reader live.
        replay(original, realized, {1: trips, 2: enabled})


def test_unresolved_slot_phase_preserves_all_original_byte_hazards():
    original = rotating_reader(0, "skip", moving_origin=True)
    _, _, realized, report = compile_family(original)
    assert realized.attrs["pypto_autosync"]
    assert report.get("regional_reader_limitation"), report["attempts"]
    for trips, enabled in product((1, 2, 5), (False, True)):
        replay(original, realized, {1: trips, 2: enabled})


@pytest.mark.parametrize("siblings", ["disjoint", "before", "after"])
def test_reader_release_composes_across_repeated_siblings(siblings):
    source = rotating_reader(1, "skip", siblings=siblings)
    logical, lowered, fused, _ = compile_family(source)
    assert bool(logical.attrs.get("autosync_regional_reader_boundary")) == (siblings == "disjoint")
    ir.assert_structural_equal(lowered, fused)
    release = allocated_reader_flag(logical) if siblings == "disjoint" else None
    for trips, enabled in product((0, 1, 3, 5), (False, True)):
        execution = replay(source, fused, {1: trips, 2: enabled})
        if release is None:
            continue
        waits = [
            cut
            for op, src, dst, event, cut in execution.flag_cuts
            if (op, src, dst, event)
            == (opname("system.wait_flag"), int(ir.PipeType.V), int(ir.PipeType.MTE2), release)
        ]
        # Slot 1 is first read on inner visit 1. A later disjoint sibling
        # can still be running when the corresponding overwrite issues.
        assert len(waits) == (max(trips - 2, 0) if enabled else 0)
        for cut in waits:
            assert (("payload", cut - 1, "C"), ("payload", cut, "I")) not in execution.order


def test_nested_live_reader_keeps_staged_conservative_prefix():
    class AddNestedReader(ir.IRMutator):
        def visit_eval_stmt(self, stmt):
            call = stmt.expr
            if not isinstance(call, ir.Call) or call.op.name != opname("buffer.abs"):
                return super().visit_eval_stmt(stmt)
            span = stmt.span
            index = ir.DataType.INDEX
            iv = ir.Var("nested_reader", ir.ScalarType(index), span)
            zero, one = ir.ConstInt(0, index, span), ir.ConstInt(1, index, span)
            reader = ir.EvalStmt(ir.Call(call.op, call.args, call.type, call.span), span)
            body = ir.ControlFlowBody([reader], [], span)
            nested = ir.ForStmt(iv, zero, one, one, [], body, [], span)
            return ir.SeqStmts([nested, stmt], span)

    original = AddNestedReader().visit_function(rotating_reader(0, "skip"))
    staged, lowered, realized, report = compile_family(original)
    assert not staged.attrs.get("autosync_regional_reader_boundary")
    assert report["attempts"][-1]["candidate"] == "regional prefixes"
    ir.assert_structural_equal(lowered, realized)
    replay(original, realized, {1: 5, 2: True})


@pytest.mark.ptoas_compile
def test_repeat_release_survives_native_translation(tmp_path):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS compiler unavailable")
    original = rotating_reader(1, "different")
    staged, _, realized, report = compile_family(original)
    assert staged.attrs["autosync_regional_reader_boundary"]
    assert report["attempts"][-1]["candidate"] == "regional last reader"
    pto, cpp = tmp_path / "repeat.pto", tmp_path / "repeat.cpp"
    pto.write_text(
        codegen.PTOCodegen().generate(
            ir.Program([realized], "GuardedRing", original.span), emit_tile_addr=True, emit_source_loc=False
        )
    )
    _run_ptoas(str(pto), str(cpp), ["--pto-arch=a2", "--pto-level=level3", "--enable-insert-sync=false"])
    native = cpp.read_text()
    assert "set_flag(PIPE_V, PIPE_MTE2," in native and "wait_flag(PIPE_V, PIPE_MTE2," in native
