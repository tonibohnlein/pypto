# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Control sharing preserves ordered consuming commands, not just graph closure."""

import pytest
from pypto import codegen, ir, passes, testing

from .qualify_token_production import program_of
from .sync_control_metrics import ControlTrace, static_control, trace_control
from .sync_physical_oracle import run_physical
from .sync_qwen_prefill_cases import capture_qwen_projection
from .test_parameterized_token_sync import apply, check, worker
from .test_qwen_prefill_pipeline import activation_fixture
from .test_streamed_slot_composition import streamed_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")
SPAN = ir.Span.unknown()


def command(identifier=0, source=ir.PipeType.MTE2, destination=ir.PipeType.M, *, literal=False):
    return ir.EvalStmt(
        ir.Call(
            ir.get_op("system.set_flag"),
            [],
            {
                "src_pipe": int(source),
                "dst_pipe": int(destination),
                "event_id": identifier,
                "core_type": "aic",
            },
            ir.UnknownType() if literal else ir.TupleType([]),
            SPAN,
        ),
        SPAN,
    )


def seq(*children):
    return ir.SeqStmts(list(children), SPAN)


def guarded(condition, *children):
    return ir.IfStmt(condition, ir.ControlFlowBody(children, [], SPAN), ir.ControlFlowBody(SPAN), [], SPAN)


def evaluate(statement, environment):
    state = ControlTrace()
    state.execute(statement, dict(environment))
    return state


def encode_bound(statement, *parameters):
    return testing.encode_bound_sync_guards(
        ir.Function("bound_guards", list(parameters), [], statement, SPAN, ir.FunctionType.AIC)
    ).body


@pytest.mark.parametrize("negated", [False, True])
def test_bound_exhaustive_cut_guards_keep_one_identical_nested_wait(negated):
    dtype = ir.DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), SPAN)
    ready = ir.Var("ready", ir.ScalarType(ir.DataType.BOOL), SPAN)
    bound = ir.Add(ir.ConstInt(-2, dtype, SPAN), ir.ConstInt(1, dtype, SPAN), dtype, SPAN)
    left = ir.Le(x, ir.ConstInt(-2, dtype, SPAN), ir.DataType.BOOL, SPAN)
    right = ir.Not(left, ir.DataType.BOOL, SPAN) if negated else ir.Ge(x, bound, ir.DataType.BOOL, SPAN)

    def nested():
        record = command(2, literal=True).expr
        wait = ir.EvalStmt(
            ir.Call(ir.get_op("system.wait_flag"), [], record.kwargs, ir.UnknownType(), SPAN), SPAN
        )
        return guarded(ready, wait)

    original = seq(guarded(left, nested()), guarded(right, nested()))
    encoded = encode_bound(original, x, ready)
    assert len(encoded.stmts) == 1
    ir.assert_structural_equal(encoded.stmts[0], nested())
    for value in (-(2**63), -3, -2, -1, 0, 2**63 - 1):
        for enabled in (False, True):
            before = evaluate(original, {x: value, ready: enabled})
            after = evaluate(encoded, {x: value, ready: enabled})
            assert before.trace == after.trace
            assert after.counts["conditions"] == 1


def test_bound_shared_guard_preserves_literal_order_and_duplicate_commands():
    a = ir.Var("a", ir.ScalarType(ir.DataType.BOOL), SPAN)
    b = ir.Var("b", a.type, SPAN)
    first = guarded(b, command(0, literal=True))
    original = seq(guarded(a, first), guarded(a, command(1, literal=True), first))
    encoded = encode_bound(original, a, b)
    assert len(encoded.stmts) == 1
    for av in (False, True):
        for bv in (False, True):
            before = evaluate(original, {a: av, b: bv})
            after = evaluate(encoded, {a: av, b: bv})
            assert before.trace == after.trace
            assert after.counts["conditions"] + 1 == before.counts["conditions"]


@pytest.mark.parametrize(
    "case", ["overlap", "gap", "different_event", "different_ssa", "payload", "result_yield"]
)
def test_bound_adjacent_fold_rejects_changed_trace_or_control_protocol(case):
    dtype = ir.DataType.INDEX
    x = ir.Var("x", ir.ScalarType(dtype), SPAN)
    other = ir.Var("x", x.type, SPAN)
    left = ir.Le(x, ir.ConstInt(0, dtype, SPAN), ir.DataType.BOOL, SPAN)
    limit = {"overlap": 0, "gap": 2}.get(case, 1)
    coordinate = other if case == "different_ssa" else x
    right = ir.Ge(coordinate, ir.ConstInt(limit, dtype, SPAN), ir.DataType.BOOL, SPAN)
    first = guarded(left, command(literal=True))
    last = guarded(right, command(int(case == "different_event"), literal=True))
    middle = ()
    if case == "payload":
        payload = ir.Call(ir.GlobalVar("payload"), [], ir.UnknownType(), SPAN)
        middle = (ir.EvalStmt(payload, SPAN),)
        last = guarded(left, command(literal=True))
    if case == "result_yield":
        first = ir.IfStmt(
            left,
            ir.ControlFlowBody([command(literal=True)], [x], SPAN),
            ir.ControlFlowBody([], [x], SPAN),
            [ir.Var("result", x.type, SPAN)],
            SPAN,
        )
    original = seq(first, *middle, last)
    ir.assert_structural_equal(original, encode_bound(original, x, other))


@pytest.mark.parametrize("compare", [ir.Ge, ir.Lt])
@pytest.mark.parametrize("threshold", [-2, 0, 5])
def test_bound_positive_divisor_cut_preserves_signed_extremes(compare, threshold):
    dtype = ir.DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), SPAN)
    quotient = ir.FloorDiv(x, ir.ConstInt(3, dtype, SPAN), dtype, SPAN)
    condition = compare(quotient, ir.ConstInt(threshold, dtype, SPAN), ir.DataType.BOOL, SPAN)
    active = ir.Ge(x, ir.ConstInt(-10, dtype, SPAN), ir.DataType.BOOL, SPAN)
    original = seq(guarded(ir.And(active, condition, ir.DataType.BOOL, SPAN), command(literal=True)))
    encoded = encode_bound(original, x)
    assert encoded.stmts[0].condition.right.left == x
    cut = 3 * threshold
    assert encoded.stmts[0].condition.right.right.value == cut
    # Compare both inside a constrained domain and against the unrestricted
    # signed inputs, including negative dividends and the exact transition.
    unrestricted = seq(guarded(condition, command(literal=True)))
    unrestricted_encoded = encode_bound(unrestricted, x)
    for value in (-(2**63), -11, -10, cut - 1, cut, cut + 1, 2**63 - 1):
        for before, after in ((original, encoded), (unrestricted, unrestricted_encoded)):
            assert evaluate(before, {x: value}).trace == evaluate(after, {x: value}).trace


@pytest.mark.parametrize(
    ("dtype", "divisor", "threshold"),
    [
        (ir.DataType.INT64, None, 2),
        (ir.DataType.INT64, -3, 2),
        (ir.DataType.INT64, 0, 2),
        (ir.DataType.INT64, 2**62, 2),
        (ir.DataType.INT32, 1 << 30, 2),
    ],
)
def test_bound_quotient_cut_does_not_rewrite_unproved_arithmetic(dtype, divisor, threshold):
    x = ir.Var("x", ir.ScalarType(dtype), SPAN)
    stride = ir.Var("stride", x.type, SPAN)
    divisor = stride if divisor is None else ir.ConstInt(divisor, dtype, SPAN)
    quotient = ir.FloorDiv(x, divisor, dtype, SPAN)
    condition = ir.Ge(quotient, ir.ConstInt(threshold, dtype, SPAN), ir.DataType.BOOL, SPAN)
    original = seq(guarded(condition, command(literal=True)))
    ir.assert_structural_equal(original, encode_bound(original, x, stride))


def test_bound_quotient_cut_declines_overflowing_literal_arithmetic_and_payload():
    dtype = ir.DataType.INT64
    x = ir.Var("x", ir.ScalarType(dtype), SPAN)
    quotient = ir.FloorDiv(x, ir.ConstInt(3, dtype, SPAN), dtype, SPAN)
    one = ir.ConstInt(1, dtype, SPAN)
    overflow = ir.Add(ir.ConstInt(2**63 - 1, dtype, SPAN), one, dtype, SPAN)
    guarded_command = guarded(ir.Ge(quotient, overflow, ir.DataType.BOOL, SPAN), command(literal=True))
    payload = ir.EvalStmt(ir.Call(ir.GlobalVar("payload"), [], ir.UnknownType(), SPAN), SPAN)
    guarded_payload = guarded(ir.Ge(quotient, one, ir.DataType.BOOL, SPAN), payload)
    original = seq(guarded_command, guarded_payload)
    ir.assert_structural_equal(original, encode_bound(original, x))


def test_consecutive_prefixes_keep_duplicate_leaves_and_guard_order():
    a = ir.Var("a", ir.ScalarType(ir.DataType.BOOL), SPAN)
    b = ir.Var("b", a.type, SPAN)
    original = seq(
        guarded(a, command()),
        guarded(a, guarded(b, command(1))),
        guarded(a, guarded(b, command(1))),
        guarded(b, command(2)),
        guarded(a, command(3)),
    )
    output = testing.share_sync_command_guards(original)
    assert isinstance(output, ir.SeqStmts)
    # Share the initial A prefix and consecutive nested B prefixes, but never
    # collect the trailing A through B. Both identical ID-1 leaves survive.
    assert isinstance(output, ir.SeqStmts)
    assert len(output.stmts) == 3
    first = output.stmts[0]
    assert isinstance(first, ir.IfStmt)
    assert isinstance(first.then_body, ir.ControlFlowBody)
    assert len(first.then_body.stmts.stmts) == 2
    nested = first.then_body.stmts.stmts[1]
    assert isinstance(nested, ir.IfStmt)
    assert isinstance(nested.then_body, ir.ControlFlowBody)
    assert len(nested.then_body.stmts.stmts) == 2
    for av in (False, True):
        for bv in (False, True):
            before, after = evaluate(original, {a: av, b: bv}), evaluate(output, {a: av, b: bv})
            assert before.trace == after.trace
            assert after.counts["conditions"] <= before.counts["conditions"]


def test_free_variable_identity_and_shared_else():
    a = ir.Var("same", ir.ScalarType(ir.DataType.BOOL), SPAN)
    b = ir.Var("same", a.type, SPAN)
    choice = ir.IfStmt(
        a, ir.ControlFlowBody([command(1)], [], SPAN), ir.ControlFlowBody([command(2)], [], SPAN), [], SPAN
    )
    original = seq(guarded(a, command()), guarded(b, command()), choice, guarded(a, command(3)))
    output = testing.share_sync_command_guards(original)
    assert isinstance(output, ir.SeqStmts)
    assert isinstance(output, ir.SeqStmts)
    assert len(output.stmts) == 3
    for av in (False, True):
        for bv in (False, True):
            assert evaluate(original, {a: av, b: bv}).trace == evaluate(output, {a: av, b: bv}).trace


def test_adjacent_nested_decisions_share_both_arms_without_deduplication():
    a = ir.Var("outer", ir.ScalarType(ir.DataType.BOOL), SPAN)
    b = ir.Var("inner", a.type, SPAN)

    def choice(condition, yes, no):
        return ir.IfStmt(
            condition, ir.ControlFlowBody([yes], [], SPAN), ir.ControlFlowBody([no], [], SPAN), [], SPAN
        )

    original = seq(
        choice(a, command(0), choice(b, command(1), command(2))),
        choice(a, command(0), choice(b, command(3), guarded(a, command(4)))),
        choice(a, command(5), guarded(b, command(1))),
    )
    output = testing.share_sync_command_guards(original)
    assert isinstance(output, ir.SeqStmts)
    assert len(output.stmts) == 1
    branch = output.stmts[0]
    assert isinstance(branch, ir.IfStmt)
    assert isinstance(branch.then_body, ir.ControlFlowBody)
    assert isinstance(branch.else_body, ir.ControlFlowBody)
    assert len(branch.then_body.stmts.stmts) == 3
    assert len(branch.else_body.stmts.stmts) == 1
    for av in (False, True):
        for bv in (False, True):
            before, after = evaluate(original, {a: av, b: bv}), evaluate(output, {a: av, b: bv})
            assert before.trace == after.trace
            assert after.counts["conditions"] < before.counts["conditions"]


def test_unconditional_command_fences_decision_sharing():
    a = ir.Var("a", ir.ScalarType(ir.DataType.BOOL), SPAN)
    decision = ir.IfStmt(
        a, ir.ControlFlowBody([command(1)], [], SPAN), ir.ControlFlowBody([command(2)], [], SPAN), [], SPAN
    )
    original = seq(decision, command(3), decision)
    output = testing.share_sync_command_guards(original)
    assert isinstance(output, ir.SeqStmts)
    assert len(output.stmts) == 3
    for av in (False, True):
        assert evaluate(original, {a: av}).trace == evaluate(output, {a: av}).trace


def test_partial_residue_decisions_do_not_acquire_an_exhaustive_else():
    # Only the ID-table producer knows that every residue was enumerated.
    # The generic sharing service must preserve holes even for modulo syntax.
    x = ir.Var("x", ir.ScalarType(ir.DataType.INDEX), SPAN)

    def literal(value):
        return ir.ConstInt(value, ir.DataType.INDEX, SPAN)

    residue = ir.FloorMod(x, literal(3), ir.DataType.INDEX, SPAN)
    zero = ir.Eq(residue, literal(0), ir.DataType.BOOL, SPAN)
    two = ir.Eq(residue, literal(2), ir.DataType.BOOL, SPAN)
    decision = ir.IfStmt(
        zero,
        ir.ControlFlowBody([command(0)], [], SPAN),
        ir.ControlFlowBody([guarded(two, command(2))], [], SPAN),
        [],
        SPAN,
    )
    original = seq(decision, decision)
    output = testing.share_sync_command_guards(original)
    for value in range(9):
        before, after = evaluate(original, {x: value}), evaluate(output, {x: value})
        assert before.trace == after.trace
        if value % 3 == 1:
            assert not after.trace


def test_unproved_decision_expression_keeps_separate_trees():
    x = ir.Var("x", ir.ScalarType(ir.DataType.INDEX), SPAN)
    divisor = ir.Var("divisor", x.type, SPAN)
    residue = ir.FloorMod(x, divisor, ir.DataType.INDEX, SPAN)
    condition = ir.Eq(residue, ir.ConstInt(0, ir.DataType.INDEX, SPAN), ir.DataType.BOOL, SPAN)
    choice = ir.IfStmt(
        condition,
        ir.ControlFlowBody([command(0)], [], SPAN),
        ir.ControlFlowBody([command(1)], [], SPAN),
        [],
        SPAN,
    )
    original = seq(choice, choice)
    output = testing.share_sync_command_guards(original)
    # The descriptor service has no positive-divisor premise for this value.
    assert isinstance(output, ir.SeqStmts)
    assert len(output.stmts) == 2
    for value in range(6):
        for period in (1, 2, 3):
            env = {x: value, divisor: period}
            assert evaluate(original, env).trace == evaluate(output, env).trace


def test_unavailable_structural_comparison_keeps_unfactored_plan():
    x = ir.Var("x", ir.ScalarType(ir.DataType.INDEX), SPAN)
    expression = x
    for _ in range(520):
        expression = ir.Add(expression, ir.ConstInt(1, ir.DataType.INDEX, SPAN), ir.DataType.INDEX, SPAN)
    condition = ir.Lt(expression, ir.ConstInt(999, ir.DataType.INDEX, SPAN), ir.DataType.BOOL, SPAN)
    original = seq(guarded(condition, command()), guarded(condition, command(1)))
    output = testing.share_sync_command_guards(original)
    assert isinstance(output, ir.SeqStmts)
    # Optional equality has its own traversal limit. Do not turn that into a
    # new physical-export refusal or assume equality without a proof.
    assert isinstance(output, ir.SeqStmts)
    assert len(output.stmts) == 2


def test_invocation_hole_is_not_coalesced_into_active_domain():
    original = activation_fixture()
    owner = testing.analyze_sync_invocation(original, True, "a2a3", {1: (0, 0), 3: (32, 32)}, (0, 7))
    assert [c["block_bounds"] for c in owner.describe()["cases"]] == [(0, 1), (2, 4), (5, 7)]
    result = owner.realize_physical("a2a3", list(range(6)))
    for block in range(8):
        state, _, _ = run_physical(original, result["function"], range(6), {1: 0, 3: 32}, block_index=block)
        assert bool(state.records) == (block < 2 or block >= 5)
    stats = static_control(result["function"])
    assert result["if_sites"] == stats["if_sites"]
    assert result["set_sites"] == stats[ir.get_op("system.set_flag").name]


@pytest.mark.parametrize("count", [0, 1, 7, 70, 7000, 1000000])
def test_residue_selection_stays_compact_and_matches_original_accesses(count):
    original = streamed_fixture(count, start=5, step=2)
    physical = worker(apply(passes.realize_sync, program_of(original)), original.name)
    if count == 0:
        # Existing empty rotating ownership delegates transactionally. Guard
        # normalization must neither invent commands nor broaden admission.
        assert not dict(physical.attrs)["pypto_autosync"]
        ir.assert_structural_equal(original.body, physical.body)
        return
    assert dict(physical.attrs)["pypto_autosync"]
    stats = static_control(physical)
    # The no-clone production path retains compact per-cut ID dispatch;
    # this inherited branch bound is conservative for the guarded default.
    assert stats["if_sites"] <= 3 * 20
    if count <= 7:
        run_physical(original, physical, range(6))
    if count == 7:
        state = trace_control(physical)
        # Ten executions reach the exhaustive final ID arm; its equality
        # test is no longer constructed. Endpoint presence tests remain.
        assert state.counts["conditions"] == 70
        logical = worker(apply(passes.insert_sync, program_of(original)), original.name)
        specialized = testing.lower_sync_schedule(
            logical,
            schedule_policy=testing.SyncSchedulePolicy(mode="boundary_periodic", no_clone=False),
        )["function"]
        run_physical(original, specialized, range(6))
        optimized = trace_control(specialized)
        # The research helper lowers an internal plan with pending payloads.
        # Public ownership separately completes the invocation. Compare the
        # schedules at equal boundaries and explicitly retain that final drain.
        internal = testing.lower_sync_schedule(logical)["function"]
        internal_state = trace_control(internal)
        assert state.trace[-1] == ("system.bar_all", internal_state.payload_count)
        assert state.trace[:-1] == internal_state.trace
        assert optimized.trace == internal_state.trace
        # RadixBoxGuard exact single-iteration boundary narrowing eliminates
        # the 6 redundant residue checks inside the singleton boundary phase.
        assert optimized.counts["conditions"] == 25


@pytest.mark.parametrize("band,bound", [(0, 111), (1, 115), (2, 147), (3, 149)])
def test_qwen_whole_cut_coalescing_reduces_control_without_new_coloring(band, bound):
    program = capture_qwen_projection("gate_up", layers=2, hidden=5120, band=band)
    original = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC)
    physical = worker(apply(passes.realize_sync, program), original.name)
    stats = static_control(physical)
    assert stats["if_sites"] <= bound
    # These conservative site bounds also covered the prior versioned output.
    # Separate exact regressions enforce the new no-clone default.
    command_bound = [92, 92, 96, 96][band]
    assert stats["system.set_flag"] <= command_bound
    assert stats["system.wait_flag"] <= command_bound
    if band == 2:
        # The guarded default retains this band's residual guards; bounded
        # source control complements the independent domain/trace checks.
        assert stats["system.set_flag"] <= 96
        assert stats["guard_expression_visits"] <= 485
    source = codegen.PTOCodegen().generate(program_of(physical))
    assert source.count("scf.if") == stats["if_sites"]
    # Large cases use source-control enumeration here. Bounded independent
    # access/matching/reuse checks remain in test_invocation_token_sync.
    for block in (0, 11, 19, 23):
        state = trace_control(physical, {3: block % 2}, block)
        assert (
            state.counts[ir.get_op("system.set_flag").name]
            == state.counts[ir.get_op("system.wait_flag").name]
        )


def test_qwen_selected_loop_entry_shares_decision_without_changing_actual_tokens():
    program = capture_qwen_projection("gate_up", layers=2, hidden=512, band=2)
    original = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC)
    logical = worker(apply(passes.insert_sync, program), original.name)
    evidence = testing.sync_invocation_evidence(program)
    parameters = evidence["parameters"][original.name]
    first, last = evidence["block_indices"][original.name]
    blocks = (first, last)
    result = testing.lower_sync_schedule(logical, parameter_bounds=parameters, block_bounds=blocks)
    # Without boundary extraction the command remains inside the first visit;
    # ordered payload/command traces still provide an independent placement check.
    unhoisted = testing.lower_sync_schedule(
        logical,
        parameter_bounds=parameters,
        block_bounds=blocks,
        schedule_policy=testing.SyncSchedulePolicy(boundary_motion=False),
    )
    assert not unhoisted["schedule"]["parent_gaps"]
    assert not result["schedule"]["parent_gaps"]
    for schedule in (result, unhoisted):
        stats = static_control(schedule["function"])
        assert schedule["set_sites"] == stats["system.set_flag"]
        assert schedule["wait_sites"] == stats["system.wait_flag"]
    assert static_control(result["function"])["if_sites"] == 39
    assert static_control(result["function"])["if_sites"] <= static_control(unhoisted["function"])["if_sites"]
    for layer in (0, 1):
        for block in range(24):
            actual = trace_control(result["function"], {3: layer}, block)
            assert actual.trace == trace_control(unhoisted["function"], {3: layer}, block).trace
        check(original, logical, result["function"], {3: layer}, block=0 if layer == 0 else 23)


def test_unsupported_control_before_loop_remains_unavailable():
    program = capture_qwen_projection("gate_up", layers=2, hidden=512, band=2)
    original = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC)
    logical = worker(apply(passes.insert_sync, program), original.name)
    evidence = testing.sync_invocation_evidence(program)

    class FenceLoops(ir.IRMutator):
        def visit_for_stmt(self, op):
            nested = super().visit_for_stmt(op)
            constant = ir.ConstInt(0, ir.DataType.INDEX, SPAN)
            return seq(guarded(ir.Eq(logical.params[3], constant, ir.DataType.BOOL, SPAN)), nested)

    fenced = FenceLoops().visit_function(logical)
    # This guard is rejected by scoped-token admission, before parent-gap
    # planning. Retained statement fences are tested independently by the
    # executable-gap tests in test_sync_boundary_schedule.
    with pytest.raises(ValueError, match="Scoped token guard requires an active original coordinate"):
        testing.lower_sync_schedule(
            fenced,
            parameter_bounds=evidence["parameters"][original.name],
            block_bounds=tuple(evidence["block_indices"][original.name]),
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
