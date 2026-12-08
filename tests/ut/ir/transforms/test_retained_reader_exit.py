# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay parent overwrites reached through a retained child's reader result."""

from itertools import combinations

import pytest
from pypto import ir, passes, testing

from .sync_closed_command_oracle import ClosedCommands

pytestmark = pytest.mark.usefixtures("ascend_backend")
OPTIONS = dict(enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=False)


def fixture(
    *,
    target_slot=0,
    seams=3,
    visits=3,
    overlapping=False,
    skipped=False,
    late_destination=False,
    dynamic_parent=True,
):
    span = ir.Span.unknown()
    index = ir.DataType.INDEX
    fp = ir.DataType.FP32

    def ci(value):
        return ir.ConstInt(value, index, span)

    def pair(a, b):
        return ir.MakeTuple([a, b], span)

    def op(name, args, result=None):
        return ir.Call(ir.get_op(name), args, result or ir.VoidType(), span)

    def fill(buffer):
        return ir.EvalStmt(op("buffer.full", [ir.ConstFloat(0, fp, span), buffer]), span)

    def store(buffer, column, out):
        return ir.EvalStmt(op("buffer.store", [buffer, pair(ci(0), column), pair(ci(2), ci(8)), out]), span)

    buffers = [
        ir.Var(f"slot_{slot}", ir.BufferType([2, 8], fp, ir.MemorySpace.Vec), span) for slot in range(2)
    ]
    body = [
        ir.AssignStmt(buffer, op("buffer.alloc", [ir.MakeTuple([], span), ci(address)], buffer.type), span)
        for buffer, address in zip(buffers, (0, 32 if overlapping else 64), strict=True)
    ]
    sink = ir.Var("late_read_sink", buffers[0].type, span)
    if late_destination:
        body.append(
            ir.AssignStmt(sink, op("buffer.alloc", [ir.MakeTuple([], span), ci(128)], sink.type), span)
        )
    outputs = []
    enabled = ir.Var("enabled", ir.ScalarType(ir.DataType.BOOL), span)
    tail_shift = ir.Var("tail_shift", ir.ScalarType(index), span)
    first, second = buffers[target_slot], buffers[1 - target_slot]
    for i in range(seams + 1):
        count = visits if isinstance(visits, int) else visits[i]
        out = ir.Var(f"out_{i}", ir.TensorType([2, max(8 * (2 * count + 2), 32)], fp), span)
        outputs.append(out)
        if i == 0 and count == 0:
            # A skipped child leaves the prior read outstanding at the parent.
            body.extend([fill(first), store(first, ci(8), out)])
        iv = ir.Var(f"tile_{i}", ir.ScalarType(index), span)
        column = ir.Mul(iv, ci(8), index, span)
        read = store(first, column, out)
        if skipped:
            read = ir.IfStmt(
                enabled, ir.ControlFlowBody([read], [], span), ir.ControlFlowBody(span), [], span
            )
        loop_body = [fill(first), read]
        if late_destination:
            # This V read must finish before the parent V overwrite. The
            # earlier store's V→MTE3 acquire cannot include this later read.
            loop_body.append(ir.EvalStmt(op("buffer.abs", [first, sink]), span))
        loop_body.extend(
            [
                fill(second),
                store(second, ir.Add(column, ci(8), index, span), out),
            ]
        )
        body.append(
            ir.ForStmt(iv, ci(0), ci(count * 2), ci(2), [], ir.ControlFlowBody(loop_body, [], span), [], span)
        )
        if i < seams:
            tail = ci(count * 16)
            if dynamic_parent:
                # A separately bounded child still has an exact local plan when
                # the parent's GM address depends on an unknown scalar formal.
                delta = ir.Mul(ir.FloorMod(tail_shift, ci(2), index, span), ci(8), index, span)
                tail = ir.Add(tail, delta, index, span)
            body.extend([fill(first), store(first, tail, out)])
    body.append(ir.ReturnStmt([], span))
    params = [(out, ir.ParamDirection.Out) for out in outputs]
    if skipped:
        params.append(enabled)
    if dynamic_parent:
        params.append(tail_shift)
    return ir.Function(
        "retained_reader_exit",
        params,
        [],
        ir.SeqStmts(body, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def compile_family(function):
    program = ir.Program([function], "RetainedReaderExit", function.span)
    with passes.PassContext([], **OPTIONS):
        report = testing.audit_ordinary_sync(program, function.name, bind_physical=True)
        logical = passes.insert_sync()(program)
        lowered = passes.lower_sync()(passes.optimize_sync()(ir.deserialize(ir.serialize(logical))))
        realized = passes.realize_sync()(program)
    return (
        logical.get_function(function.name),
        lowered.get_function(function.name),
        realized.get_function(function.name),
        report,
    )


def case_parameters(function, parameters):
    defaults = {i: 0 for i, param in enumerate(function.params) if param.name_hint == "tail_shift"}
    return {**defaults, **parameters}


class ReaderCommands(ClosedCommands):
    # The regression includes one child whose visit count is outside the
    # whole-root Vec expansion limit.
    max_loop_visits = 65


def replay(original, physical, parameters, *, tensor_bases=None):
    parameters = case_parameters(original, parameters)
    before = ReaderCommands(original, parameters, range(8), tensor_bases=tensor_bases)
    before.run()
    after = ReaderCommands(physical, parameters, range(8), tensor_bases=tensor_bases)
    order = after.run()
    assert before.payloads == after.payloads
    assert before.descriptors == after.descriptors
    for a, b in combinations(range(len(after.payloads)), 2):
        _, _, ar, aw = after.payloads[a]
        _, _, br, bw = after.payloads[b]
        if aw & (br | bw) or ar & bw:
            assert (("payload", a, "C"), ("payload", b, "I")) in order, (a, b)
    return after


def check_exit_orders(outcome, visits):
    offset = 0
    for count in visits[:-1]:
        overwrite = offset + 4 * count
        reader, tail_fill, tail_store = range(overwrite - 3, overwrite)
        assert (("payload", reader, "C"), ("payload", overwrite, "I")) in outcome.order
        for tail in (tail_fill, tail_store):
            assert (("payload", tail, "C"), ("payload", overwrite, "I")) not in outcome.order
        assert (("payload", tail_store, "C"), ("payload", overwrite + 1, "I")) not in outcome.order
        offset = overwrite + 2


def test_exact_composition_keeps_the_translated_child_and_parent_windows():
    visits = (2, 3, 4, 2)
    original = fixture(visits=visits, dynamic_parent=False)
    _, standalone, fused, report = compile_family(original)
    assert [(a["candidate"], a["stage"]) for a in report["attempts"]] == [("exact geometry", "ready")]
    ir.assert_structural_equal(standalone, fused, enable_auto_mapping=True)
    for bases in (None, dict.fromkeys(range(len(visits)), 0)):
        check_exit_orders(replay(original, fused, {}, tensor_bases=bases), visits)


# Keep the sibling reader-exit path exercised on a final child that exceeds
# the bounded whole-root Vec expansion. Earlier child windows are unchanged.
REGIONAL_VISITS = (2, 3, 4, 65)


@pytest.mark.parametrize("slot", [0, 1])
def test_uses_the_exit_result_for_the_bytes_overwritten_by_the_parent(slot):
    visits = REGIONAL_VISITS
    original = fixture(target_slot=slot, visits=visits)
    logical, standalone, fused, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "retained child reader exits", report["attempts"]
    assert logical.attrs["autosync_retained_reader_exports"]
    ir.assert_structural_equal(standalone, fused, enable_auto_mapping=True)
    for bases in (None, dict.fromkeys(range(len(visits)), 0)):
        outcome = replay(original, fused, {}, tensor_bases=bases)
        check_exit_orders(outcome, visits)


def test_finite_vec_capture_keeps_the_precise_reader_cut():
    visits = (2, 3, 4, 2)
    original = fixture(visits=visits)
    _, standalone, physical, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "exact finite Vec"
    ir.assert_structural_equal(standalone, physical, enable_auto_mapping=True)
    for bases in (None, dict.fromkeys(range(len(visits)), 0)):
        check_exit_orders(replay(original, physical, {}, tensor_bases=bases), visits)


@pytest.mark.parametrize("control", ["overlapping", "empty", "skipped", "late_destination"])
def test_retains_the_baseline_when_the_exit_result_cannot_cover_the_overwrite(control):
    if control == "empty":
        original = fixture(seams=1, visits=(0, 2))
    else:
        original = fixture(seams=1, **{control: True})
    logical, _, fused, report = compile_family(original)
    assert all(a["candidate"] != "retained child reader exits" for a in report["attempts"])
    for params in ({2: False}, {2: True}) if control == "skipped" else ({},):
        replay(original, fused, params)
    if control == "late_destination":
        assert logical.attrs["autosync_retained_child_count"]


def test_retained_reader_events_respect_the_supplied_palette():
    original = fixture(seams=1, visits=(3, REGIONAL_VISITS[-1]))
    logical, _, _, _ = compile_family(original)
    with passes.PassContext([], **OPTIONS):
        with pytest.raises(ValueError, match="No eligible directional event ID for a retained reader result"):
            testing.lower_sync_schedule(logical, eligible_ids=[])
        ids = [1, 2, 4, 6, 7]
        receipt = testing.lower_sync_schedule(logical, eligible_ids=ids, complete_invocation=True)
    assert logical.attrs["autosync_retained_reader_exports"]
    plan = receipt["physical_cases"][0]
    transport = [a for a in plan["allocation_attempts"] if a["status"] == "retained_reader_exit"]
    assert len(transport) == 1 and int(transport[0]["reason"].split()[-1]) in ids
    commands = ReaderCommands(plan["function"], case_parameters(original, {}), ids)
    commands.run()


def test_more_seams_than_event_ids_use_the_existing_reverse_acquire():
    seams = 10
    original = fixture(seams=seams, visits=2)
    logical, _, _, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "retained child reader exits", report["attempts"]
    with passes.PassContext([], **OPTIONS):
        receipt = testing.lower_sync_schedule(logical, complete_invocation=True)["physical_cases"][0]
    transport = [a for a in receipt["allocation_attempts"] if a["status"] == "retained_reader_exit"]
    assert len(transport) == seams
    assert len({a["reason"] for a in transport}) == 1
    # The oracle separately checks each prior WAIT reaches the new SET on
    # the source pipe. Having visited the WAIT first on the host is insufficient.
    assert replay(original, receipt["function"], {}).reuses


def test_final_reader_publication_shares_the_existing_backedge_condition():
    original = fixture(visits=REGIONAL_VISITS)
    _, _, selected, _ = compile_family(original)
    program = ir.Program([original], "ReaderGuardCost", original.span)
    with passes.PassContext([], **OPTIONS):
        attempts = testing.analyze_conservative_sync(original, automatic_children=True)["child_attempts"]
        children = [attempt["child"] for attempt in attempts if attempt["child"]]
        # An explicit request exports the same retained recipes and the
        # baseline parent captures. Automatic insertion also tries the exit.
        baseline = passes.lower_sync()(
            passes.optimize_sync()(passes.insert_sync(eventful_children=children)(program))
        )
    assert len(children) == 4

    class GuardCount(ReaderCommands):
        guards = 0

        def conditional(self, statement, env):
            self.guards += 1
            return super().conditional(statement, env)

    parameters = case_parameters(original, {})
    ordinary, early = (
        GuardCount(f, parameters, range(8)) for f in (baseline.get_function(original.name), selected)
    )
    ordinary.run()
    early.run()
    assert early.guards == ordinary.guards


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
