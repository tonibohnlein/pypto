# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Checked round trips of original closed-prefix cuts before physical emission."""

import pytest
from pypto import ir, passes, testing

from .sync_closed_command_oracle import ClosedCommands, check_closed_commands, opname
from .sync_matmul_oracle import sequence_stmts
from .test_closed_prefix_sync import Services, ci, command_fixture, first_visit_transactions, seq
from .test_fixed_schedule_guard_folding import LiteralCommandTrace
from .test_regional_reader_boundary import OPTIONS as REGIONAL_OPTIONS
from .test_regional_reader_boundary import compile_family as compile_regional_readers
from .test_regional_reader_boundary import family as regional_readers
from .test_retained_reader_exit import OPTIONS as RETAINED_OPTIONS
from .test_retained_reader_exit import case_parameters as retained_reader_parameters
from .test_retained_reader_exit import compile_family as compile_retained_readers
from .test_retained_reader_exit import fixture as retained_readers
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def rebuild(owner, *, name=None, attrs=None):
    return ir.Function(
        owner.name if name is None else name,
        list(zip(owner.params, owner.param_directions, strict=True)),
        owner.return_types,
        owner.body,
        owner.span,
        type=owner.func_type,
        attrs=dict(owner.attrs) if attrs is None else attrs,
        ir_stage=owner.ir_stage,
    )


def test_authored_closed_plan_rebinds_verified_ack_selection():
    authored = first_visit_transactions("siblings-skipped")
    bounds = {0: (0, 2**30), 1: (1, 3), 2: (4, 2**30)}
    palette = [0, 2, 3, 5, 6, 7]
    options = {"parameter_bounds": bounds, "eligible_ids": palette, "complete_invocation": True}
    archive = testing.freeze_closed_prefix_sync_plan(authored, **options)
    rebound_owner = ir.deserialize(ir.serialize(authored))
    assert archive == testing.freeze_closed_prefix_sync_plan(rebound_owner, **options)
    emitted = testing.emit_closed_prefix_sync_plan(rebound_owner, archive, **options)
    baseline = testing.lower_sync_schedule(authored, parameter_bounds=bounds, eligible_ids=palette)
    selected = testing.lower_sync_schedule(authored, **options)
    assert selected["physical_cases"][0]["closed_prefix_removed_ack_pairs"] == 3
    for count, active, relay in ((0, True, True), (4, False, False), (4, True, False), (4, True, True)):
        inputs = {0: count, 1: 1, 2: 4, 3: active, 4: relay}
        check_closed_commands(baseline["function"], emitted, inputs, palette, compare_commands=False)
        before = LiteralCommandTrace(selected["function"], inputs)
        after = LiteralCommandTrace(emitted, inputs)
        before.run()
        after.run()
        assert before.literal_commands == after.literal_commands
        assert before.visited_ifs == after.visited_ifs

    with pytest.raises(ValueError, match="target or invocation evidence"):
        testing.emit_closed_prefix_sync_plan(
            rebound_owner, archive, **{**options, "complete_invocation": False}
        )
    with pytest.raises(ValueError, match="target or invocation evidence"):
        testing.emit_closed_prefix_sync_plan(
            rebound_owner, archive, **{**options, "eligible_ids": palette[::-1]}
        )
    with pytest.raises(ValueError, match="different original owner"):
        testing.emit_closed_prefix_sync_plan(rebuild(rebound_owner, name="another_owner"), archive, **options)

    source, target = ir.PipeType.MTE2, ir.PipeType.V
    before = LiteralCommandTrace(emitted, {0: 4, 1: 1, 2: 4, 3: True, 4: False})
    before.run()
    old_id = min(before.ids[source, target])
    alternate_id = max(set(palette) - before.ids[source, target])
    alternate = testing.edit_closed_prefix_sync_plan(archive, source, target, old_id, alternate_id)
    alternate_emission = testing.emit_closed_prefix_sync_plan(rebound_owner, alternate, **options)
    _, replay = check_closed_commands(
        emitted, alternate_emission, {0: 4, 1: 1, 2: 4, 3: True, 4: False}, palette
    )
    assert alternate_id in replay.ids[source, target] and old_id not in replay.ids[source, target]
    # Giving both independent publications one bank again removes the exact
    # wait-to-next-set witness at the skipped relay.
    conflicting_id = max(before.ids[source, target])
    assert old_id != conflicting_id
    aliased_bank = testing.edit_closed_prefix_sync_plan(archive, source, target, old_id, conflicting_id)
    with pytest.raises(ValueError, match="cannot prove consuming-event reuse"):
        testing.emit_closed_prefix_sync_plan(rebound_owner, aliased_bank, **options)
    damaged = testing.edit_closed_prefix_sync_plan(archive, source, target, old_id)
    with pytest.raises(ValueError, match="authored publication or consuming wait|missing command"):
        testing.emit_closed_prefix_sync_plan(rebound_owner, damaged, **options)


def test_rebind_closed_plan_rejects_native_macro_reserved_id():
    source = vec_fixture(operation="buffer.recip")
    span = source.span
    *allocations, load, _, compute, _, _, terminal = sequence_stmts(source.body)
    services = Services()
    scalar, vector = ir.PipeType.S, ir.PipeType.V
    authored = ir.Function(
        source.name,
        list(zip(source.params, source.param_directions, strict=True)),
        source.return_types,
        seq(
            *allocations,
            load,
            *services.closed(ir.PipeType.MTE2, vector)[:2],
            compute,
            *services.closed(scalar, vector)[:2],
            terminal,
        ),
        span,
        type=source.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=source.ir_stage,
    )
    archive = testing.freeze_closed_prefix_sync_plan(authored, complete_invocation=True)
    testing.emit_closed_prefix_sync_plan(authored, archive, complete_invocation=True)
    # TRECIP owns ID 0 in both scalar/vector directions; ID 1 is the
    # allocator's first available bank for the authored S-to-V service.
    damaged = testing.edit_closed_prefix_sync_plan(archive, scalar, vector, 1, 0)
    with pytest.raises(ValueError, match="natively reserved directional ID"):
        testing.emit_closed_prefix_sync_plan(authored, damaged, complete_invocation=True)


def test_retained_child_stays_executable_and_refuses_parent_only_snapshot():
    source = vec_fixture(operation="buffer.abs")
    span = source.span
    *allocations, load, _, compute, _, _, terminal = sequence_stmts(source.body)
    child = ir.ForStmt(
        ir.Var("child", ir.ScalarType(ir.DataType.INDEX), span),
        ci(0),
        ci(1),
        ci(1),
        [],
        ir.ControlFlowBody([compute], [], span),
        [],
        span,
        attrs={"pypto.closed_sync_child": 1, "pypto.closed_sync_child_first_visit": True},
    )
    authored = ir.Function(
        source.name,
        list(zip(source.params, source.param_directions, strict=True)),
        source.return_types,
        seq(*allocations, load, *Services().closed(ir.PipeType.MTE2, ir.PipeType.V)[:2], child, terminal),
        span,
        type=source.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=source.ir_stage,
    )
    result = testing.lower_sync_schedule(authored, complete_invocation=True)
    check_closed_commands(authored, result["function"], {}, compare_commands=False)
    with pytest.raises(ValueError, match="childless, nonrotating owner"):
        testing.freeze_closed_prefix_sync_plan(authored, complete_invocation=True)


def test_regional_reader_placement_reloads_across_skip_and_recurrence():
    original = regional_readers()
    logical, _, _, _ = compile_regional_readers(original)
    owner = ir.deserialize(ir.serialize(logical))
    with passes.PassContext([], **REGIONAL_OPTIONS):
        archive = testing.freeze_closed_prefix_sync_plan(owner, complete_invocation=True)
        expected = testing.lower_sync_schedule(logical, complete_invocation=True)["function"]
        actual = testing.emit_closed_prefix_sync_plan(owner, archive, complete_invocation=True)
        assert archive == testing.freeze_closed_prefix_sync_plan(logical, complete_invocation=True)
        visits = ((0, True, True), (4, False, False), (4, False, True), (5, True, True))
        for trips, enabled, incoming in visits:
            params = {3: trips, 4: enabled, 5: incoming}
            before = LiteralCommandTrace(expected, params)
            after = LiteralCommandTrace(actual, params)
            before.run()
            after.run()
            assert before.literal_commands == after.literal_commands
            assert before.visited_ifs == after.visited_ifs
            assert before.order == after.order
        # A legal alternate directional ID must survive reload. Re-running
        # the original first-free reader allocation would restore its old ID.
        params = {3: 5, 4: True, 5: True}
        before = LiteralCommandTrace(actual, params)
        before.run()
        direction = (ir.PipeType.V, ir.PipeType.MTE2)
        alternate_id = max(set(range(8)) - before.ids[direction])
        alternate = testing.edit_reader_sync_plan(archive, "reader_ids", 0, alternate_id)
        modified = testing.emit_closed_prefix_sync_plan(owner, alternate, complete_invocation=True)
        after = LiteralCommandTrace(modified, params)
        after.run()
        assert alternate_id in after.ids[direction]
        assert before.order == after.order
        for field, replacement, error in (
            ("reader_cuts", -1, "changes an original capture cut"),
            ("reader_ids", 99, "ineligible, reserved or overlapping directional event ID"),
            ("reader_ids", None, "missing directional event ID"),
        ):
            edited = testing.edit_reader_sync_plan(archive, field, 0, replacement)
            with pytest.raises(ValueError, match=error):
                testing.emit_closed_prefix_sync_plan(owner, edited, complete_invocation=True)


def test_retained_reader_placement_reloads_wait_to_republication():
    # More transports than directional IDs forces sharing through each
    # original reverse acquire. The rebuilt parent and child must preserve it.
    original = retained_readers(seams=10, visits=2)
    logical, _, _, report = compile_retained_readers(original)
    assert report["attempts"][-1]["candidate"] == "retained child reader exits"
    owner = ir.deserialize(ir.serialize(logical))
    with passes.PassContext([], **RETAINED_OPTIONS):
        archive = testing.freeze_closed_prefix_sync_plan(logical, complete_invocation=True)
        expected = testing.lower_sync_schedule(logical, complete_invocation=True)["function"]
        actual = testing.emit_closed_prefix_sync_plan(owner, archive, complete_invocation=True)
        before = LiteralCommandTrace(expected, retained_reader_parameters(original, {}))
        after = LiteralCommandTrace(actual, retained_reader_parameters(original, {}))
        before.run()
        after.run()
        assert after.reuses
        assert before.literal_commands == after.literal_commands
        assert before.order == after.order


def test_rebind_refuses_unmodeled_nested_while_protocol():
    authored = command_fixture("while")
    result = testing.lower_sync_schedule(authored)
    for inputs in ({0: 0, 1: 2, 2: 0}, {0: 3, 1: 2, 2: 0}):
        check_closed_commands(authored, result["function"], inputs, compare_commands=False)
    with pytest.raises(ValueError, match="cannot prove consuming-event reuse"):
        testing.freeze_closed_prefix_sync_plan(authored)


def test_flat_and_counted_authored_plans_rebind_the_same_payload_orders():
    source = vec_fixture(operation="buffer.abs")
    span = source.span
    *allocations, load, _, compute, inplace, store, terminal = sequence_stmts(source.body)
    dma, vector, output = ir.PipeType.MTE2, ir.PipeType.V, ir.PipeType.MTE3
    services = Services()

    def payload(statement):
        call = statement.expr
        return ir.EvalStmt(ir.Call(call.op, call.args, call.type, span), span)

    def visit():
        return [
            payload(load),
            *services.closed(dma, vector)[:2],
            payload(compute),
            *services.closed(vector, vector),
            payload(inplace),
            *services.closed(vector, dma)[:2],
            *services.closed(vector, output)[:2],
            payload(store),
            *services.closed(output, vector)[:2],
        ]

    def owner(name, statements, attrs=None):
        return ir.Function(
            name,
            list(zip(source.params, source.param_directions, strict=True)),
            source.return_types,
            seq(*allocations, *statements, terminal),
            span,
            type=source.func_type,
            attrs=attrs,
            ir_stage=source.ir_stage,
        )

    flat = owner("authored_flat", [*visit(), *visit()])
    loop = ir.ForStmt(
        ir.Var("visit", ir.ScalarType(ir.DataType.INDEX), span),
        ci(-2),
        ci(2),
        ci(2),
        [],
        ir.ControlFlowBody([*visit()], [], span),
        [],
        span,
    )
    structured = owner("authored_counted", [loop], {"autosync_analysis_policy": "conservative_prefix"})
    flat_archive = testing.freeze_finite_sync_plan(flat)
    scoped_archive = testing.freeze_closed_prefix_sync_plan(structured, complete_invocation=True)
    flat_rebound = testing.emit_finite_sync_plan(ir.deserialize(ir.serialize(flat)), flat_archive)
    scoped_rebound = testing.emit_closed_prefix_sync_plan(
        ir.deserialize(ir.serialize(structured)), scoped_archive, complete_invocation=True
    )

    for authored, physical in ((flat, flat_rebound), (structured, scoped_rebound)):
        _, trace = check_closed_commands(authored, physical, {}, compare_commands=False)
        assert len(trace.payloads) == 8
        assert trace.barriers == 2
        assert trace.reuses
        # Each load feeds its compute, each in-place use requires the manual
        # V barrier, and each store needs its producer. Across visits the old
        # input reader and old store both finish before their storage is reused.
        required = {(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (1, 4), (3, 5)}
        for earlier, later in required:
            assert (("payload", earlier, "C"), ("payload", later, "I")) in trace.order

    check_closed_commands(flat_rebound, scoped_rebound, {}, compare_commands=False)


@pytest.mark.parametrize("swap_second", [False, True], ids=["reuse-forward", "reuse-child-ack"])
def test_child_resource_summary_preserves_forward_and_reverse_reuse_on_skips(swap_second):
    span = ir.Span.unknown()
    enabled = ir.Var("enabled", ir.ScalarType(ir.DataType.BOOL), span)
    dma, vector = ir.PipeType.MTE2, ir.PipeType.V
    services = Services()

    def child(name, source, destination, first_visit=False):
        attrs = {"pypto.closed_sync_child": 1}
        if first_visit:
            attrs["pypto.closed_sync_child_first_visit"] = True
        return ir.ForStmt(
            ir.Var(name, ir.ScalarType(ir.DataType.INDEX), span),
            ci(0),
            ci(2),
            ci(1),
            [],
            ir.ControlFlowBody([*services.closed(source, destination)[:2]], [], span),
            [],
            span,
            attrs=attrs,
        )

    optional = ir.IfStmt(
        enabled,
        ir.ControlFlowBody([child("first", dma, vector, first_visit=True)], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    rearm = services.closed(dma, vector)
    second = child("second", vector, dma) if swap_second else child("second", dma, vector)
    relay_source, relay_target = (dma, vector) if swap_second else (vector, dma)

    def owner(statements):
        return ir.Function(
            "retained_bank_reentry",
            [enabled],
            [],
            seq(*statements, ir.ReturnStmt([], span)),
            span,
            type=ir.FunctionType.AIV,
            attrs={"autosync_analysis_policy": "conservative_prefix"},
            ir_stage=ir.FunctionIRStage.Buffer,
        )

    authored = owner([optional, *rearm, second])
    eligible = [0, 1]
    result = testing.lower_sync_schedule(authored, eligible_ids=eligible, complete_invocation=True)
    (case,) = result["physical_cases"]
    first_summary, second_summary = case["retained_region_resources"]
    for summary in (first_summary, second_summary):
        # The reverse bank is synthesized by the child selection, never
        # visible in its original logical token stream. The caller owns drain.
        assert summary["target"] == "a2a3" and summary["core"] == ir.FunctionType.AIV
        assert set(summary["consuming"]) == {(dma, vector, 1), (vector, dma, 1)}
        assert not summary["native"] and not summary["dynamic_consuming"]
        assert not summary["terminal_completion_op"]
        assert not summary["recurring_banks"]
    for selected in (False, True):
        _, replay = check_closed_commands(
            authored, result["function"], {0: selected}, eligible, compare_commands=False
        )
        assert replay.reuses

    with pytest.raises(ValueError, match="acknowledgment"):
        other_relay = rearm[2:] if swap_second else rearm[:2]
        testing.lower_sync_schedule(owner([optional, *other_relay, second]), eligible_ids=eligible)
    with pytest.raises(ValueError, match="role reservation unavailable"):
        testing.lower_sync_schedule(authored, eligible_ids=[0])

    def retained_command(statement):
        if not isinstance(statement, ir.EvalStmt) or not isinstance(statement.expr, ir.Call):
            return True
        call = statement.expr
        return not (
            call.op.name in (opname("system.set_flag"), opname("system.wait_flag"))
            and call.kwargs["src_pipe"] == int(relay_source)
            and call.kwargs["dst_pipe"] == int(relay_target)
            and call.kwargs["event_id"] == 0
        )

    # Remove just the parent relay that makes the first child's consumption
    # visible to the second. It protects either the old forward bank or the
    # old synthetic ACK bank, depending on the second child's direction.
    original = result["function"]
    statements = list(sequence_stmts(original.body))
    first_branch = next(statement for statement in statements if isinstance(statement, ir.IfStmt))
    testing.check_retained_recipe_banks(first_branch.then_body.stmts, first_summary["consuming"])
    with pytest.raises(ValueError, match="claim disagrees"):
        testing.check_retained_recipe_banks(first_branch.then_body.stmts, [(dma, vector, 1)])
    if swap_second:
        kept = [statement for statement in statements if retained_command(statement)]
        assert len(statements) - len(kept) == 2
    else:
        # Both children publish first on the same pipe. The first child's
        # final synthetic ACK delivers its forward consumption to the next
        # publisher directly, so the parent relay can disappear.
        assert all(retained_command(statement) for statement in statements)
        (first_loop,) = sequence_stmts(first_branch.then_body.stmts)
        assert isinstance(first_loop, ir.ForStmt)
        body = list(sequence_stmts(first_loop.body.stmts))
        ack = [
            i
            for i, statement in enumerate(body)
            if isinstance(statement, ir.EvalStmt)
            and isinstance(call := statement.expr, ir.Call)
            and call.op.name in (opname("system.set_flag"), opname("system.wait_flag"))
            and call.kwargs["src_pipe"] == int(vector)
            and call.kwargs["dst_pipe"] == int(dma)
            and call.kwargs["event_id"] == 1
        ]
        assert len(ack) == 2 and ack[1] == ack[0] + 1
        # Keep the ACK within the first child but skip its last execution.
        # The next child then lacks a causal path from the last forward WAIT.
        before_final = ir.Ne(first_loop.loop_var, ci(1), ir.DataType.BOOL, span)
        guarded_ack = ir.IfStmt(
            before_final,
            ir.ControlFlowBody([*body[ack[0] : ack[1] + 1]], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )
        broken_loop = ir.ForStmt(
            first_loop.loop_var,
            first_loop.start,
            first_loop.stop,
            first_loop.step,
            first_loop.iter_args,
            ir.ControlFlowBody([*body[: ack[0]], guarded_ack, *body[ack[1] + 1 :]], [], span),
            first_loop.return_vars,
            span,
            first_loop.kind,
            first_loop.attrs,
            first_loop.hardware_loop_policy,
        )
        broken_branch = ir.IfStmt(
            first_branch.condition,
            ir.ControlFlowBody([broken_loop], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )
        kept = [broken_branch if statement is first_branch else statement for statement in statements]
    damaged = ir.Function(
        original.name,
        original.params,
        [],
        seq(*kept),
        span,
        type=original.func_type,
        attrs=dict(original.attrs),
        ir_stage=original.ir_stage,
    )
    ClosedCommands(damaged, {0: False}, eligible).run()
    with pytest.raises(AssertionError, match="consumption does not precede republication"):
        ClosedCommands(damaged, {0: True}, eligible).run()
