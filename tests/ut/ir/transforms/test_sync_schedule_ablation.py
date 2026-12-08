# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent emitted-IR checks for the bounded scheduling catalogue.

An unavailable forced mode is a reported refusal, never a successful ablation.
The token/access/flag interpreters do not consume scheduler cost certificates.
"""

from typing import cast

import pytest
from pypto import ir, passes, testing

from .sync_control_metrics import COMMANDS, statements, trace_control
from .sync_matmul_cases import staged_fixture
from .sync_physical_oracle import PhysicalExecution, checked_payload_calls, run_physical
from .sync_qwen_prefill_cases import capture_qwen_projection
from .test_autosync_switch import clone
from .test_finite_sync_analysis import closure
from .test_nested_sync_repetition import BOUNDS as NESTED_DMA_BOUNDS
from .test_nested_sync_repetition import nested_fixture
from .test_parameterized_token_sync import check, worker
from .test_rotating_sync_analysis import rotating_fixture
from .test_streamed_slot_composition import SCHEDULE, streamed_fixture
from .test_sync_case_only_schedule import case_only_fixture
from .test_sync_command_control import command, guarded, seq
from .test_sync_range_proofs import caller_program
from .test_token_sync_lowering import _apply, _check_actual_tokens, _two_streams

pytestmark = pytest.mark.usefixtures("ascend_backend")

MODES = (
    "guarded",
    "case",
    "boundary",
    "periodic",
    "case_boundary",
    "case_periodic",
    "boundary_periodic",
    "combined",
)
WORK_KEYS = (
    "scalar_arithmetic_ops",
    "scalar_comparisons",
    "scalar_boolean_ops",
    "conditions",
    "loop_header_work",
    "scalar_evaluations",
)


class ExpandedCensus:
    """Walk occurrences explicitly, independently of the C++ visitor callbacks."""

    def __init__(self):
        self.nodes = 0
        self.payloads = 0
        self.commands = 0

    def attributes(self, attributes):
        for value in dict(attributes).values():
            if isinstance(value, ir.Expr):
                self.visit_expr(value)
            elif isinstance(value, (tuple, list)):
                for element in value:
                    if isinstance(element, ir.Expr):
                        self.visit_expr(element)

    def visit_function(self, function):
        for parameter in function.params:
            self.visit_expr(parameter)
        self.attributes(function.attrs)
        self.visit_stmt(function.body)

    def count_issue(self, expr, standalone):
        if not isinstance(expr, ir.Call):
            return
        name = expr.op.name
        if name in COMMANDS:
            self.commands += 1
        elif not isinstance(expr.op, ir.GlobalVar) and ir.get_op_ir_stage(name) == ir.OpIRStage.Buffer:
            self.payloads += any(
                ir.get_op_buffer_arg_effect(name, arg, dict(expr.kwargs)).data != ir.BufferAccess.None_
                for arg in range(len(expr.args))
            )
        else:
            self.payloads += standalone

    def visit_expr(self, op):
        self.nodes += 1
        if isinstance(op, (ir.MemRef, ir.WindowBuffer)):
            return
        if isinstance(op, ir.Var):
            if isinstance(op.type, ir.TensorType):
                for dimension in op.type.shape:
                    self.visit_expr(dimension)
            if isinstance(op, ir.IterArg):
                self.visit_expr(op.initValue)
        elif isinstance(op, ir.BinaryExpr):
            self.visit_expr(op.left)
            self.visit_expr(op.right)
        elif isinstance(op, ir.UnaryExpr):
            self.visit_expr(op.operand)
        elif isinstance(op, ir.Call):
            for argument in op.args:
                self.visit_expr(argument)
            self.attributes(op.kwargs)
        elif isinstance(op, ir.MakeTuple):
            for element in op.elements:
                self.visit_expr(element)
        else:
            assert isinstance(op, (ir.ConstInt, ir.ConstFloat, ir.ConstBool)), type(op)

    def visit_region(self, body):
        self.visit_stmt(body.stmts)
        for value in body.yield_values:
            self.visit_expr(value)

    def visit_stmt(self, op):
        self.nodes += 1
        if isinstance(op, ir.SeqStmts):
            for child in op.stmts:
                self.visit_stmt(child)
        elif isinstance(op, ir.AssignStmt):
            self.count_issue(op.value, False)
            self.visit_expr(op.var)
            self.visit_expr(op.value)
        elif isinstance(op, ir.IfStmt):
            self.visit_expr(op.condition)
            self.visit_region(op.then_body)
            self.visit_region(op.else_body)
            for variable in op.return_vars:
                self.visit_expr(variable)
        elif isinstance(op, ir.ForStmt):
            for expression in (op.loop_var, op.start, op.stop, op.step, *op.iter_args):
                self.visit_expr(expression)
            self.visit_region(op.body)
            for variable in op.return_vars:
                self.visit_expr(variable)
        elif isinstance(op, ir.EvalStmt):
            self.count_issue(op.expr, True)
            self.visit_expr(op.expr)
        else:
            assert isinstance(op, ir.ReturnStmt), type(op)
            for value in op.value:
                self.visit_expr(value)


def census(function):
    result = ExpandedCensus()
    result.visit_function(function)
    return result


def emitted_work(function, parameters=None, block=None):
    state = trace_control(function, parameters, block)
    return state, tuple(state.counts[key] for key in WORK_KEYS)


def fingerprint(result):
    # Independent lowering transactions own different stripped loop objects.
    # Compare their structure, not Python wrapper or C++ allocation addresses.
    return [
        (
            [
                {
                    **family,
                    "axes": [
                        (ir.structural_hash(frame, True), count, source_stride, target_stride)
                        for frame, count, source_stride, target_stride in family["axes"]
                    ],
                }
                for family in case["families"]
            ],
            case["native_reserved_ids"],
        )
        for case in result["physical_cases"]
    ]


def lower(logical, mode, *, parameter_bounds=None, block_bounds=None, complete_invocation=False, **policy):
    # Ablation explicitly opts into bounded duplication; production defaults
    # are checked separately and never inferred from these forced modes.
    policy.setdefault("no_clone", False)
    return testing.lower_sync_schedule(
        logical,
        parameter_bounds=parameter_bounds or {},
        block_bounds=block_bounds,
        schedule_policy=testing.SyncSchedulePolicy(mode=mode, **policy),
        complete_invocation=complete_invocation,
    )


def selected(result):
    return [row for row in result["schedule"]["choices"] if row["selected"]]


def assert_receipt(result, requested):
    rows = result["schedule"]["choices"]
    assert selected(result)
    for row in rows:
        assert row["model_scope"] == "standalone_candidate_before_parent_gap_composition"
    labels = {row["loop"] for row in selected(result)}
    for gap in result["schedule"]["parent_gaps"]:
        assert gap["loop"] in labels
        assert gap["scope"] == "parent_gap_after_candidate_selection"
        assert gap["count_order"] == ("guards", "expressions", "statements")
        assert gap["command_sites"] > 0
        assert gap["after"][0] < gap["before"][0]
        assert all(a <= b for a, b in zip(gap["after"], gap["before"], strict=True))
    for row in selected(result):
        assert row["status"] in ("selected", "selected_forced", "fallback")
        if requested != "auto" and row["mode"] != requested:
            assert row["mode"] == "guarded" and row["status"] == "fallback"
            assert any(
                other["loop"] == row["loop"]
                and other["mode"] == requested
                and not other["selected"]
                and other["status"] in ("ineligible", "over_budget")
                and other["reason"]
                for other in rows
            )
    if result["physical_cases"]:
        actual = census(result["function"])
        assert actual.nodes == result["schedule"]["emitted_control_nodes"]
        assert actual.payloads == result["schedule"]["emitted_payload_sites"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("count,start,step", [(1, 0, 1), (2, 0, 1), (4, 5, 2), (7, 0, 1), (11, 5, 2)])
def test_forced_catalogue_preserves_actual_tokens_operands_and_order(mode, count, start, step):
    original = streamed_fixture(count, start=start, step=step)
    logical = _apply(passes.insert_sync, original)
    baseline = lower(logical, "guarded")
    result = lower(logical, mode)
    assert_receipt(result, mode)
    assert fingerprint(result) == fingerprint(baseline)
    _check_actual_tokens(original, logical, result["function"], check_codegen=False)
    assert trace_control(result["function"]).trace == trace_control(baseline["function"]).trace


@pytest.mark.parametrize("mode", MODES)
def test_case_only_matrix_preserves_extra_actual_token_uses(mode):
    original, logical = case_only_fixture()
    parameters = {4: (0, 0)}
    blocks = (0, 1)
    baseline = lower(logical, "guarded", parameter_bounds=parameters, block_bounds=blocks)
    result = lower(logical, mode, parameter_bounds=parameters, block_bounds=blocks)
    assert_receipt(result, mode)
    assert fingerprint(result) == fingerprint(baseline)
    for block in (0, 1):
        check(original, logical, result["function"], {4: 0}, block=block, minimum_protocol=False)
        assert (
            trace_control(result["function"], {4: 0}, block).trace
            == trace_control(baseline["function"], {4: 0}, block).trace
        )
    if mode == "case":
        assert any(row["mode"] == mode for row in selected(result))
    if mode in ("case_periodic", "combined"):
        assert not any(row["mode"] == mode for row in selected(result))


@pytest.mark.parametrize("mode", ["boundary", "periodic", "boundary_periodic"])
def test_period_and_interval_candidates_are_independent(mode):
    original = streamed_fixture(11, start=5, step=2)
    logical = _apply(passes.insert_sync, original)
    result = lower(logical, mode, boundary_motion=False)
    assert any(row["mode"] == mode for row in selected(result))
    if mode == "periodic":
        loops = [s for s in statements(result["function"].body) if isinstance(s, ir.ForStmt)]
        expanded = [loop for loop in loops if isinstance(loop.step, ir.ConstInt) and loop.step.value > 2]
        assert expanded
        assert any(isinstance(s, ir.IfStmt) for loop in expanded for s in statements(loop.body.stmts))
    assert any(len(family["ids"]) > 1 for case in result["physical_cases"] for family in case["families"])
    _check_actual_tokens(original, logical, result["function"], check_codegen=False)


def test_fixed_phase_replay_rejects_a_wait_moved_past_a_payload():
    original = streamed_fixture(2, start=5, step=2)
    span = original.span
    index = ir.DataType.INDEX
    first = command(0, ir.PipeType.MTE2, ir.PipeType.V)
    kwargs = {**dict(first.expr.kwargs), "core_type": "aiv"}
    give = ir.EvalStmt(ir.Call(ir.get_op("system.set_flag"), [], kwargs, ir.VoidType(), span), span)
    wait = ir.EvalStmt(ir.Call(ir.get_op("system.wait_flag"), [], kwargs, ir.VoidType(), span), span)
    allocation, *_, tail = cast(ir.SeqStmts, original.body).stmts
    tile = allocation.var
    payload = ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [tile, tile], ir.VoidType(), span), span)
    x = ir.Var("x", ir.ScalarType(index), span)

    def physical(grouped, *, moved=False, unknown=False, drop_guard=False):
        iv = ir.Var("phase", ir.ScalarType(index), span)
        stop = ir.ConstInt(2, index, span)
        flag = give
        if unknown and not drop_guard:
            conditional = ir.Gt(
                ir.Add(x, ir.ConstInt(1, index, span), index, span), x, ir.DataType.BOOL, span
            )
            flag = guarded(conditional, give)
        cut = [flag, payload, wait] if moved else [flag, wait, payload]
        # The only intended difference is two explicitly encoded visits in
        # one group. Swapping the wait with the use must fail its cut replay.
        body = ir.ControlFlowBody(cut * (2 if grouped else 1), [], span)
        loop = ir.ForStmt(
            iv,
            ir.ConstInt(0, index, span),
            stop,
            ir.ConstInt(2 if grouped else 1, index, span),
            [],
            body,
            [],
            span,
        )
        parameters = list(zip(original.params, original.param_directions, strict=True))
        return ir.Function(
            original.name,
            [*parameters, x],
            original.return_types,
            seq(allocation, loop, tail),
            span,
            original.func_type,
            ir_stage=original.ir_stage,
        )

    rolled, phase = physical(False), physical(True)
    assert not testing.verify_fixed_sync_encoding(rolled, phase)
    assert testing.verify_fixed_sync_encoding(rolled, phase, allow_loop_phases=True)
    assert not testing.verify_fixed_sync_encoding(rolled, physical(True, moved=True), allow_loop_phases=True)
    assert not testing.verify_fixed_sync_encoding(
        physical(False, unknown=True), physical(True, unknown=True, drop_guard=True), allow_loop_phases=True
    )


def test_fixed_phase_replay_aligns_only_equal_dominating_coordinate_bindings():
    original = streamed_fixture(2, start=5, step=2)
    span, index = original.span, ir.DataType.INDEX
    scalar = ir.ScalarType(index)
    allocation, *_, tail = cast(ir.SeqStmts, original.body).stmts
    x, y = (ir.Var(name, scalar, span) for name in ("x", "y"))
    zero, one, two = (ir.ConstInt(value, index, span) for value in range(3))
    tile = allocation.var

    def payload():
        return ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [tile, tile], ir.VoidType(), span), span)

    def physical(grouped, captured):
        parity = ir.Var("outer_parity", scalar, span)
        define = ir.AssignStmt(parity, ir.FloorMod(captured, two, index, span), span)
        condition = ir.Eq(parity, zero, ir.DataType.BOOL, span)
        iv = ir.Var("visit", scalar, span)
        loop = ir.ForStmt(
            iv,
            zero,
            two,
            two if grouped else one,
            [],
            ir.ControlFlowBody([guarded(condition, payload()) for _ in range(2 if grouped else 1)], [], span),
            [],
            span,
        )
        params = list(zip(original.params, original.param_directions, strict=True))
        return ir.Function(
            original.name,
            [*params, x, y],
            original.return_types,
            seq(allocation, define, loop, tail),
            span,
            original.func_type,
            ir_stage=original.ir_stage,
        )

    incumbent = physical(False, x)
    candidate = physical(True, x)
    bounds = {len(original.params): (0, 3), len(original.params) + 1: (0, 3)}
    assert testing.verify_fixed_sync_encoding(
        incumbent, candidate, parameter_bounds=bounds, allow_loop_phases=True
    )
    # Both captures have the same interval and fresh syntactic names. The
    # replay may pair their definitions only when they read the same source.
    assert not testing.verify_fixed_sync_encoding(
        incumbent, physical(True, y), parameter_bounds=bounds, allow_loop_phases=True
    )


@pytest.mark.parametrize("coordinate", ["pure", "overflow", "zero_divisor", "load", "rebind", "scope"])
def test_fixed_phase_replay_normalizes_only_defined_index_coordinates(coordinate):
    original = streamed_fixture(2, start=5, step=2)
    span, index = original.span, ir.DataType.INDEX
    index_type = ir.ScalarType(index)
    allocation, *_, tail = cast(ir.SeqStmts, original.body).stmts
    tile = allocation.var
    source = ir.Var("outer_coordinate", index_type, span)
    zero, one, two = (ir.ConstInt(value, index, span) for value in range(3))

    def physical(grouped):
        iv = ir.Var("phase_visit", index_type, span)
        steps = []
        for _ in range(2 if grouped else 1):
            local = ir.Var("slot", index_type, span)
            rhs = ir.FloorMod(source, two, index, span)
            if coordinate == "overflow":
                rhs = ir.Add(source, one, index, span)
            elif coordinate == "zero_divisor":
                rhs = ir.FloorDiv(source, zero, index, span)
            elif coordinate == "load":
                rhs = ir.Call(
                    ir.get_op("buffer.gm_read"),
                    [original.params[0], ir.MakeTuple([zero, zero], span)],
                    index_type,
                    span,
                )
            if not grouped:
                assignment = ir.AssignStmt(local, rhs, span)
                if coordinate == "scope":
                    assignment = guarded(ir.ConstBool(True, span), assignment)
                steps.append(assignment)
            if coordinate == "rebind":
                steps.append(ir.AssignStmt(source, zero, span))
            test = ir.Eq(rhs if grouped else local, zero, ir.DataType.BOOL, span)
            payload = ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [tile, tile], ir.VoidType(), span), span)
            steps.append(guarded(test, payload))
        loop = ir.ForStmt(
            iv,
            zero,
            two,
            two if grouped else one,
            [],
            ir.ControlFlowBody(steps, [], span),
            [],
            span,
        )
        return ir.Function(
            original.name,
            [*zip(original.params, original.param_directions, strict=True), source],
            original.return_types,
            seq(allocation, loop, tail),
            span,
            original.func_type,
            ir_stage=original.ir_stage,
        )

    before, after = physical(False), physical(True)
    source_index = len(original.params)
    bounds = {source_index: (0, (1 << 63) - 1)} if coordinate == "overflow" else {source_index: (0, 7)}
    assert testing.verify_fixed_sync_encoding(
        before, after, parameter_bounds=bounds, allow_loop_phases=True
    ) is (coordinate == "pure")


def test_experimental_short_loop_matches_rolled_allocation_and_fixed_tape():
    original = streamed_fixture(2, start=5, step=2)
    logical = _apply(passes.insert_sync, original)
    options = {"keep_allocated_events": True}
    rolled = lower(logical, "experimental_loop_phase", no_clone=True, **options)
    phase = lower(logical, "experimental_loop_phase", **options)
    assert any(row["mode"] == "experimental_loop_phase" for row in selected(phase)), phase["schedule"]
    assert fingerprint(rolled) == fingerprint(phase)
    assert trace_control(rolled["function"]).trace == trace_control(phase["function"]).trace
    assert testing.verify_fixed_sync_encoding(rolled["function"], phase["function"], allow_loop_phases=True)
    _check_actual_tokens(original, logical, phase["function"], check_codegen=False)


def test_fixed_phase_replay_covers_a_nested_period_two_and_odd_tail():
    original = rotating_fixture(5, [(2, 1)], SCHEDULE, start=5, step=3, stream_input=True, stream_output=True)
    logical = _apply(passes.insert_sync, original)
    opts = {"keep_allocated_events": True, "boundary_motion": False}
    rolled = lower(logical, "guarded", **opts)["function"]
    periodic = lower(logical, "periodic", **opts)
    assert [row["mode"] for row in selected(periodic)] == ["periodic"]
    assert [
        (loop.start.value, loop.stop.value, loop.step.value)
        for loop in statements(periodic["function"].body)
        if isinstance(loop, ir.ForStmt)
    ] == [
        (5, 17, 6),
        (17, 20, 3),
    ]
    span, index = original.span, ir.DataType.INDEX
    outer = ir.Var("outer", ir.ScalarType(index), span)

    def nested(function, *, drop_tail=False):
        allocate, *physical, ret = cast(ir.SeqStmts, function.body).stmts
        if drop_tail:
            physical = [
                item for item in physical if not (isinstance(item, ir.ForStmt) and item.start.value == 17)
            ]
        wrapper = ir.ForStmt(
            outer,
            ir.ConstInt(0, index, span),
            ir.ConstInt(2, index, span),
            ir.ConstInt(1, index, span),
            [],
            ir.ControlFlowBody(physical, [], span),
            [],
            span,
        )
        return clone(function, body=seq(allocate, wrapper, ret))

    incumbent, candidate = nested(rolled), nested(periodic["function"])
    assert testing.verify_fixed_sync_encoding(incumbent, candidate, allow_loop_phases=True)
    assert trace_control(incumbent).trace == trace_control(candidate).trace
    assert not testing.verify_fixed_sync_encoding(
        incumbent, nested(periodic["function"], drop_tail=True), allow_loop_phases=True
    )


@pytest.mark.parametrize(
    "bound,local_cap,leaf_cap,slot",
    [
        ("payload-site", "max_loop_extra_payload_sites", "max_extra_payload_sites", 0),
        ("expanded control-node", "max_loop_extra_control_nodes", "max_extra_control_nodes", 1),
    ],
)
def test_experimental_phase_growth_debits_both_local_and_shared_leaf_bounds(bound, local_cap, leaf_cap, slot):
    original = streamed_fixture(2)
    body = cast(ir.SeqStmts, original.body)
    loop = cast(ir.ForStmt, body.stmts[-2])
    copied, _ = ir.deep_clone(loop)

    class DistinctCalls(ir.IRMutator):
        def visit_call(self, op):
            return ir.Call(op.op, op.args, op.kwargs, op.type, op.span)

    whole = clone(original, body=seq(*body.stmts[:-1], DistinctCalls().visit_stmt(copied), body.stmts[-1]))
    logical = _apply(passes.insert_sync, whole)
    mode = "experimental_loop_phase"

    def trials(result):
        return [row for row in result["schedule"]["choices"] if row["mode"] == mode]

    unrestricted = trials(lower(logical, mode))
    assert len(unrestricted) == 2 and all(row["selected"] for row in unrestricted), unrestricted
    first = unrestricted[0]
    charge = first["leaf_before"][slot] - first["leaf_after"][slot]
    assert charge > 0
    local = trials(lower(logical, mode, **{local_cap: charge - 1}))
    assert all(row["status"] == "over_budget" and row["reason"] == f"{bound} per-loop limit" for row in local)
    assert all(row["leaf_before"] == row["leaf_after"] for row in local)
    aggregate = trials(lower(logical, mode, **{leaf_cap: charge}))
    assert aggregate[0]["selected"]
    assert aggregate[0]["leaf_after"][slot] == aggregate[1]["leaf_before"][slot] == 0
    assert aggregate[1]["reason"] == f"{bound} remaining leaf limit"
    assert aggregate[1]["leaf_after"] == aggregate[1]["leaf_before"]


@pytest.mark.parametrize(
    "policy", [{"no_clone": True}, {"max_extra_payload_sites": 0}, {"max_extra_control_nodes": 0}]
)
def test_forced_mode_never_bypasses_growth_policy(policy):
    original, logical = case_only_fixture()
    parameters = {4: (0, 0)}
    blocks = (0, 1)
    result = lower(logical, "case", parameter_bounds=parameters, block_bounds=blocks, **policy)
    assert_receipt(result, "case")
    assert not any(row["mode"] == "case" for row in selected(result))
    assert any(
        row["mode"] == "case" and row["status"] == "over_budget" for row in result["schedule"]["choices"]
    )
    for block in (0, 1):
        check(original, logical, result["function"], {4: 0}, block=block, minimum_protocol=False)


@pytest.mark.parametrize("count", [2, 4, 7, 11, 17])
def test_automatic_choice_does_not_increase_executed_source_work(count):
    original = streamed_fixture(count, start=5, step=2)
    logical = _apply(passes.insert_sync, original)
    baseline = lower(logical, "guarded")
    result = lower(logical, "auto")
    assert_receipt(result, "auto")
    before, baseline_cost = emitted_work(baseline["function"])
    after, selected_cost = emitted_work(result["function"])
    assert before.trace == after.trace
    assert sum(selected_cost) <= sum(baseline_cost)


def projection_schedule_inputs(name, disjoint, *, retain_children=False):
    program = capture_qwen_projection(name, layers=2, hidden=5120, band=0)
    original = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC)
    with passes.PassContext(
        [],
        enable_pypto_autosync=True,
        autosync_disjoint_gm=disjoint,
        autosync_policy="exact" if disjoint else "conservative_prefix",
        memory_planner=passes.MemoryPlanner.PYPTO,
    ):
        insertion = passes.insert_sync()
        if retain_children:
            # Exact whole-owner analysis also accepts this projection. Request
            # the two qualified regions explicitly to exercise their shared budget.
            analysis = testing.analyze_conservative_sync(
                original, automatic_children=True, retain_incoming_diagnostics=False
            )
            children = [row["child"] for row in analysis["child_attempts"] if row["child"] is not None]
            assert len(children) > 1
            insertion = passes.insert_sync(eventful_children=children)
        logical = worker(passes.optimize_sync()(insertion(program)), original.name)
        optimized = worker(passes.realize_sync()(program), original.name)
    evidence = testing.sync_invocation_evidence(program)
    bounds = {
        "parameter_bounds": evidence["parameters"][original.name],
        "block_bounds": tuple(evidence["block_indices"][original.name]),
    }
    return logical, optimized, bounds


@pytest.mark.parametrize("name,block", [("output", 0), ("gate_up", 7)])
@pytest.mark.parametrize("disjoint", [True, False])
def test_projection_production_boundary_phases_preserve_order_with_less_control(name, block, disjoint):
    logical, optimized, bounds = projection_schedule_inputs(name, disjoint)
    # Keep invocation-owned handoff reduction enabled in both arms. This
    # comparison changes only the representation of the selected schedule.
    baseline = lower(logical, "guarded", complete_invocation=True, **bounds)["function"]
    before, before_work = emitted_work(baseline, {3: 0}, block=block)
    after, after_work = emitted_work(optimized, {3: 0}, block=block)
    # Production appends a drain. The remaining ordered commands, event IDs,
    # and payload cuts must match guarded lowering through all phase edges.
    assert after.trace[-1] == ("system.bar_all", before.payload_count)
    assert before.trace == after.trace[:-1]
    assert sum(after_work) < sum(before_work)
    assert (
        after.counts["conditions"] + after.counts["loop_header_work"]
        < (before.counts["conditions"] + before.counts["loop_header_work"]) * 0.65
    )
    before_size, after_size = census(baseline), census(optimized)
    assert 1 < after_size.payloads - before_size.payloads <= 57  # Includes the production drain.
    assert after_size.nodes < 2 * before_size.nodes


@pytest.mark.parametrize(
    "budget", [{"no_clone": True}, {"max_extra_payload_sites": 0}, {"max_extra_control_nodes": 0}]
)
def test_projection_boundary_growth_limits_preserve_guarded_schedule(budget):
    logical, _, bounds = projection_schedule_inputs("output", True)
    # Both encodings can fold payload/flag decisions after event binding.
    # Apply the same growth policy so only boundary specialization varies.
    baseline = lower(logical, "guarded", **bounds, **budget)
    result = lower(logical, "auto_boundary", **bounds, **budget)
    ir.assert_structural_equal(result["function"], baseline["function"])
    assert result["schedule"]["payload_growth_debit"] == baseline["schedule"]["payload_growth_debit"] == 0
    assert all(row["mode"] == "guarded" for row in selected(result))
    assert any(
        row["mode"] == "boundary" and row["status"] == "over_budget" for row in result["schedule"]["choices"]
    )


def test_retained_projection_children_share_a_payload_growth_budget():
    logical, _, bounds = projection_schedule_inputs("gate_up", False, retain_children=True)
    retained = [
        s
        for s in statements(logical.body)
        if isinstance(s, ir.ForStmt) and "pypto.closed_sync_child" in s.attrs
    ]
    assert len(retained) > 1
    baseline = lower(logical, "guarded", no_clone=True, **bounds)
    budget = 14
    limited = lower(logical, "auto_boundary", max_extra_payload_sites=budget, **bounds)
    before, after = baseline["function"], limited["function"]
    growth = census(after).payloads - census(before).payloads
    assert 0 < growth <= budget
    schedule = limited["schedule"]
    assert schedule["emitted_payload_sites"] - baseline["schedule"]["emitted_payload_sites"] == growth
    assert schedule["payload_growth_debit"] == growth
    assert baseline["schedule"]["payload_growth_debit"] == 0
    assert 0 < schedule["control_growth_debit"] <= limited["schedule_policy"]["max_extra_control_nodes"]

    # The growth belongs to the selected child boundary schedule. A guarded
    # identity for the parent alone used to hide the child choices and savings.
    chosen = selected(limited)
    labels = [row["loop"] for row in chosen]
    assert len(set(labels)) == len(labels)
    assert list(dict.fromkeys(label.split("/", 1)[0] for label in labels)) == [
        f"retained[{ordinal}]:{child.loop_var.name_hint}" for ordinal, child in enumerate(retained)
    ]
    guarded_payloads = {row["loop"]: row["payload_sites"] for row in selected(baseline)}
    assert set(guarded_payloads) == set(labels)
    assert all(row["mode"] == "guarded" for row in selected(baseline))
    boundary_loops = sum(row["mode"] == "boundary" for row in chosen)
    assert boundary_loops > 0
    assert sum(row["payload_sites"] - guarded_payloads[row["loop"]] for row in chosen) == growth
    work = limited["physical_cases"][0]
    assert work["regular_schedule_loops"] == boundary_loops
    assert work["regular_schedule_candidates"] >= boundary_loops
    assert work["regular_schedule_payload_copies"] >= growth
    assert work["regular_schedule_model_saving"] > 0
    assert baseline["physical_cases"][0]["regular_schedule_model_saving"] == 0
    assert {gap["loop"] for gap in schedule["parent_gaps"]}.issubset(labels)
    for block in (0, 7, 23):
        assert trace_control(before, {3: 1}, block).trace == trace_control(after, {3: 1}, block).trace


def test_retained_projection_children_share_an_exact_control_growth_limit():
    logical, _, bounds = projection_schedule_inputs("gate_up", False, retain_children=True)
    baseline = lower(logical, "guarded", no_clone=True, **bounds)
    unrestricted = lower(logical, "auto_boundary", **bounds)
    boundaries = [row for row in selected(unrestricted) if row["mode"] == "boundary"]
    first = boundaries[0]
    first_region = first["loop"].split("/", 1)[0]
    assert any(not row["loop"].startswith(f"{first_region}/") for row in boundaries[1:])

    limit = first["control_node_bound"]
    assert limit > 0
    limited = lower(logical, "auto_boundary", max_extra_control_nodes=limit, **bounds)
    assert limited["schedule"]["control_growth_debit"] == limit
    assert [row["loop"] for row in selected(limited) if row["mode"] == "boundary"] == [first["loop"]]
    later = {row["loop"] for row in boundaries[1:] if not row["loop"].startswith(f"{first_region}/")}
    refusals = [row for row in limited["schedule"]["choices"] if row["loop"] in later]
    assert any(row["mode"] == "boundary" and row["status"] == "over_budget" for row in refusals)

    saved = 0
    for block in (0, 7, 23):
        before = trace_control(baseline["function"], {3: 1}, block)
        after = trace_control(limited["function"], {3: 1}, block)
        assert before.trace == after.trace
        saved += before.counts["conditions"] - after.counts["conditions"]
    assert saved > 0


def _nested_staged_matmul():
    original = staged_fixture(3, start=3, step=2, n=160)
    outer = next(stmt for stmt in original.body.stmts if isinstance(stmt, ir.ForStmt))
    load_a, load_b, move_a, move_b, init, load_c, load_d, move_c, move_d, accumulate = outer.body.stmts.stmts
    span, index = outer.span, ir.DataType.INDEX

    def inner_counter(name):
        return ir.Var(name, ir.ScalarType(index), span)

    def inner_loop(counter, *payloads):
        return ir.ForStmt(
            counter,
            ir.ConstInt(5, index, span),
            ir.ConstInt(17, index, span),
            ir.ConstInt(4, index, span),
            [],
            ir.ControlFlowBody(list(payloads), [], span),
            [],
            span,
        )

    def copy_payload(stmt, args=None):
        call = stmt.expr
        return ir.EvalStmt(ir.Call(call.op, call.args if args is None else args, call.type, span), span)

    inner = inner_counter("inner")
    first = ir.And(
        init.condition,
        ir.Eq(inner, ir.ConstInt(5, index, span), ir.DataType.BOOL, span),
        ir.DataType.BOOL,
        span,
    )
    repeated = ir.ForStmt(
        outer.loop_var,
        outer.start,
        outer.stop,
        outer.step,
        [],
        ir.ControlFlowBody(
            [
                load_a,
                load_b,
                load_c,
                load_d,
                inner_loop(
                    inner,
                    move_a,
                    move_b,
                    ir.IfStmt(first, init.then_body, init.else_body, [], span),
                    copy_payload(move_c, [move_a.expr.args[0], move_c.expr.args[1]]),
                    copy_payload(move_d, [move_b.expr.args[0], move_d.expr.args[1]]),
                    accumulate,
                ),
                inner_loop(
                    inner_counter("second"),
                    copy_payload(move_a, [move_c.expr.args[0], move_a.expr.args[1]]),
                    copy_payload(move_b, [move_d.expr.args[0], move_b.expr.args[1]]),
                    copy_payload(init.else_body.stmts.stmts[0]),
                    copy_payload(move_c),
                    copy_payload(move_d),
                    copy_payload(accumulate),
                ),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    return clone(
        original, body=seq(*(repeated if stmt.same_as(outer) else stmt for stmt in original.body.stmts))
    )


@pytest.mark.parametrize("retain", [False, True])
def test_nested_nonunit_boundary_schedule_preserves_order_after_roundtrip(retain):
    original = _nested_staged_matmul()
    program = ir.Program([original], "NestedMatmul", original.span)
    outer = next(stmt for stmt in original.body.stmts if isinstance(stmt, ir.ForStmt))
    with passes.PassContext(
        [],
        enable_pypto_autosync=True,
        autosync_disjoint_gm=True,
        autosync_policy="conservative_prefix" if retain else "exact",
    ):
        children = passes.prepare_eventful_sync_children(original, [outer]) if retain else []
        inserted = passes.insert_sync(eventful_children=children)(program)
        logical = worker(passes.optimize_sync()(inserted), original.name)
    replay_owner = ir.deserialize(ir.serialize(logical))
    assert isinstance(replay_owner, ir.Function)

    def replay(function):
        _, payloads = checked_payload_calls(original, function)
        vertices = [(i, kind) for i in range(len(payloads)) for kind in (False, True)]
        state = PhysicalExecution(payloads, vertices, range(8))
        state.execute(function.body, {})
        assert state.payload_count == len(payloads)
        assert not state.live
        assert state.reuses
        order = closure(state.vertices, state.edges)
        assert all(pair in order for pair in state.reuses)
        payload_frontier = {
            (source, consumer)
            for source, consumer in order
            if isinstance(source[0], int)
            and isinstance(consumer[0], int)
            and source[1] is True
            and consumer[1] is False
        }
        return state.handoffs, state.reuses, payload_frontier

    # Compare encodings of the same allocated banks. Optional recoloring can
    # be certified for one encoding and decline on the other.
    fixed = dict(complete_invocation=True, keep_allocated_events=True)
    baseline = lower(logical, "guarded", **fixed)["function"]
    handoffs, reuses, frontier = replay(baseline)

    def original_cuts(function):
        cuts = []
        for row in trace_control(function).trace:
            if row[0] in ("system.set_flag", "system.wait_flag"):
                name, operands, cut = row
                row = (name, tuple(item for item in operands if item[0] != "event_id"), cut)
            cuts.append(row)
        return cuts

    fixed_cuts = original_cuts(baseline)
    for owner in (logical, replay_owner):
        for mode in ("guarded", "auto_boundary"):
            production = lower(owner, mode, complete_invocation=True)["function"]
            actual_handoffs, _, actual_frontier = replay(production)
            assert original_cuts(production) == fixed_cuts
            assert actual_handoffs == handoffs
            assert actual_frontier == frontier
    expected = trace_control(baseline)
    for owner in (logical, replay_owner):
        result = lower(owner, "auto_boundary", **fixed)
        assert selected(result)
        assert all(
            row["mode"] == "boundary" and row["loop"].startswith("retained[0]:") == retain
            for row in selected(result)
        )
        physical = result["function"]
        observed = trace_control(physical)
        assert observed.trace == expected.trace
        assert observed.counts["conditions"] < expected.counts["conditions"]
        assert replay(physical) == (handoffs, reuses, frontier)


@pytest.mark.parametrize("count", [2, 7])
def test_boundary_auto_leaves_flat_or_short_repetition_guarded(count):
    logical = _apply(passes.insert_sync, streamed_fixture(count))
    result = lower(logical, "auto_boundary", no_clone=False)
    assert all(row["mode"] == "guarded" for row in selected(result))
    ir.assert_structural_equal(lower(logical, "guarded")["function"], result["function"])


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("two_tiles", [False, True])
def test_boundary_auto_short_single_visit_phases(count, two_tiles):
    original = nested_fixture((4, count), repeats=2)
    if two_tiles:
        original = add_independent_dma_tile(original)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_disjoint_gm=True):
        logical = worker(passes.insert_sync()(caller_program(original)), original.name)
    bounds = {"parameter_bounds": NESTED_DMA_BOUNDS}
    baseline = lower(logical, "guarded", **bounds)
    growth_per_loop = (4 if two_tiles else 2) * (count - 1)
    result = lower(logical, "auto_boundary", max_extra_payload_sites=growth_per_loop, **bounds)

    choices = result["schedule"]["choices"]
    boundary = [row for row in choices if row["mode"] == "boundary"]
    assert len(boundary) == 2
    if not two_tiles:
        # Extra singleton headers consume the proved decision saving for one tile.
        assert all(row["status"] in ("not_profitable", "cost_unproved") for row in boundary)
        ir.assert_structural_equal(result["function"], baseline["function"])
        return

    parameters = {1: 16, 3: 64}
    before, before_work = emitted_work(baseline["function"], parameters)
    after, after_work = emitted_work(result["function"], parameters)

    # The nonzero, nonunit inner counter indexes the original scope. Both
    # qualifying loops compete for one leaf budget, so exactly one can split.
    assert [row["status"] for row in boundary] == ["selected", "over_budget"]
    assert result["schedule"]["payload_growth_debit"] == growth_per_loop
    assert census(result["function"]).payloads - census(baseline["function"]).payloads == growth_per_loop
    assert before.trace == after.trace
    assert sum(after_work) < sum(before_work)
    run_physical(original, result["function"], range(6), parameters)


def add_independent_dma_tile(function):
    """Copy each DMA and vector access into an independent UB tile and GM column range."""
    span = function.span
    allocation, *rest = cast(ir.SeqStmts, function.body).stmts
    assert isinstance(allocation, ir.AssignStmt) and isinstance(allocation.value, ir.Call)
    tile = allocation.var
    other = ir.Var("second_tile", tile.type, span)
    second_address = ir.ConstInt(4096, ir.DataType.INDEX, span)
    second_alloc_call = ir.Call(
        allocation.value.op, [allocation.value.args[0], second_address], other.type, span
    )
    second_allocation = ir.AssignStmt(other, second_alloc_call, span)
    dma_ops = {ir.get_op(name).name for name in ("buffer.load", "buffer.store")}

    def duplicate_access(stmt):
        assert isinstance(stmt.expr, ir.Call)
        call = stmt.expr
        args = [other if operand.same_as(tile) else operand for operand in call.args]
        if call.op.name in dma_ops:
            offsets = cast(ir.MakeTuple, args[1])
            args[1] = ir.MakeTuple([offsets.elements[0], ir.ConstInt(32, ir.DataType.INDEX, span)], span)
        return ir.EvalStmt(ir.Call(call.op, args, call.type, span), span)

    def duplicate_payload(body):
        # Keep each loop body flat so the placed-sync importer sees the
        # repeated access sites at their original loop depth.
        output = []
        for stmt in body:
            if isinstance(stmt, ir.ForStmt):
                nested = duplicate_payload(stmt.body.stmts.stmts)
                output.append(
                    ir.ForStmt(
                        stmt.loop_var,
                        stmt.start,
                        stmt.stop,
                        stmt.step,
                        [],
                        stmt.body.with_stmts(nested),
                        [],
                        span,
                    )
                )
            else:
                output.append(stmt)
                if isinstance(stmt, ir.EvalStmt):
                    output.append(duplicate_access(stmt))
        return ir.SeqStmts(output, span)

    payload = duplicate_payload(rest)
    return clone(function, body=ir.SeqStmts([allocation, second_allocation, *payload.stmts], span))


def test_no_clone_policy_keeps_static_payload_sites_for_every_mode():
    original = streamed_fixture(11)
    logical = _apply(passes.insert_sync, original)
    baseline = lower(logical, "guarded")
    for mode in MODES:
        result = lower(logical, mode, no_clone=True)
        assert census(result["function"]).payloads <= census(baseline["function"]).payloads
        assert_receipt(result, mode)


@pytest.mark.parametrize("fixture", ["streamed", "case"])
def test_production_default_keeps_payload_body_count_and_actual_semantics(fixture):
    if fixture == "streamed":
        original = streamed_fixture(11, start=5, step=2)
        logical = _apply(passes.insert_sync, original)
        parameters = {}
        blocks = None
    else:
        original, logical = case_only_fixture()
        parameters = {4: (0, 0)}
        blocks = (0, 1)
    result = testing.lower_sync_schedule(logical, parameter_bounds=parameters, block_bounds=blocks)
    baseline = lower(logical, "guarded", parameter_bounds=parameters, block_bounds=blocks)
    assert result["schedule_policy"]["no_clone"] is True
    assert census(result["function"]).payloads <= census(baseline["function"]).payloads
    if fixture == "streamed":
        _check_actual_tokens(original, logical, result["function"], check_codegen=False)
    else:
        for block in (0, 1):
            check(original, logical, result["function"], {4: 0}, block=block, minimum_protocol=False)


@pytest.mark.parametrize("mode", MODES)
def test_selected_loop_bound_dominates_independent_expanded_ir_census(mode):
    original = streamed_fixture(11, start=5, step=2)
    original_loop = next(s for s in statements(original.body) if isinstance(s, ir.ForStmt))
    loop_size = ExpandedCensus()
    loop_size.visit_stmt(original_loop)
    outside = census(original).nodes - loop_size.nodes
    result = lower(_apply(passes.insert_sync, original), mode)
    choices = selected(result)
    assert len(choices) == 1
    assert census(result["function"]).nodes <= outside + choices[0]["control_node_bound"]
    assert census(result["function"]).payloads == choices[0]["payload_sites"]


@pytest.mark.parametrize("source", ["finite_tokens", "no_tokens", "empty_loop"])
def test_unavailable_forced_mode_has_explicit_fallback_without_a_plannable_loop(source):
    original, logical = _two_streams(strengthen=True)
    if source == "no_tokens":
        logical = original
    elif source == "empty_loop":
        original = streamed_fixture(0)
        logical = _apply(passes.insert_sync, original)
    result = lower(logical, "periodic")
    assert_receipt(result, "periodic")
    assert any(
        row["mode"] == "periodic" and row["status"] == "ineligible" for row in result["schedule"]["choices"]
    )
    assert any(row["mode"] == "guarded" and row["status"] == "fallback" for row in selected(result))
    if source == "no_tokens":
        ir.assert_structural_equal(original.body, result["function"].body)
    else:
        _check_actual_tokens(original, logical, result["function"], check_codegen=False)


def predicate_sharing_pair():
    """Emitter-only scalar sharing with one unchanged payload, not loop versioning."""
    original, _ = _two_streams()
    span = original.span
    iv = ir.Var("coordinate", ir.ScalarType(ir.DataType.INDEX), span)

    def integer(value):
        return ir.ConstInt(value, ir.DataType.INDEX, span)

    conditions = seq(
        *[
            guarded(
                ir.Lt(
                    ir.FloorDiv(iv, integer(2), ir.DataType.INDEX, span),
                    integer(bound),
                    ir.DataType.BOOL,
                    span,
                ),
                command(bound),
            )
            for bound in (2, 3, 4)
        ]
    )
    payload = cast(ir.SeqStmts, original.body).stmts[2]

    def owner(commands):
        return ir.Function(
            "predicate_sharing",
            [*zip(original.params, original.param_directions), iv],
            [],
            seq(*cast(ir.SeqStmts, original.body).stmts[:2], commands, payload, ir.ReturnStmt([], span)),
            span,
            original.func_type,
            ir_stage=original.ir_stage,
        )

    baseline = owner(conditions)
    output = owner(testing.materialize_sync_command_values(baseline, conditions))
    return baseline, output


def test_predicate_sharing_is_a_separate_no_clone_control_measurement():
    baseline, output = predicate_sharing_pair()
    assert census(baseline).payloads == census(output).payloads == 1
    for coordinate in (-1, 0, 3, 8, 10):
        before, old_cost = emitted_work(baseline, {4: coordinate})
        after, new_cost = emitted_work(output, {4: coordinate})
        assert before.trace == after.trace
        assert sum(new_cost) < sum(old_cost)


def invocation_scaling_fixture(case_count):
    """Empty activation frames partition cases without adding payload hazards."""
    original, logical = case_only_fixture()
    span = original.span
    block = cast(ir.AssignStmt, cast(ir.SeqStmts, original.body).stmts[0]).var
    prefixes = []
    for boundary in range(1, case_count):
        iv = ir.Var(f"activation_{boundary}", block.type, span)
        prefixes.append(
            ir.ForStmt(
                iv,
                block,
                ir.ConstInt(boundary, ir.DataType.INDEX, span),
                ir.ConstInt(case_count, ir.DataType.INDEX, span),
                [],
                ir.ControlFlowBody([], [], span),
                [],
                span,
            )
        )

    def replace(function):
        body = ir.SeqStmts(
            [
                *cast(ir.SeqStmts, function.body).stmts[:3],
                *prefixes,
                *cast(ir.SeqStmts, function.body).stmts[-2:],
            ],
            span,
        )
        return clone(function, body=body)

    return replace(original), replace(logical)


@pytest.mark.parametrize("case_count", [2, 4, 8, 16])
def test_invocation_profile_scaling_keeps_actual_case_protocols(case_count):
    original, logical = invocation_scaling_fixture(case_count)
    parameters = {4: (0, 0)}
    blocks = (0, case_count - 1)
    baseline = lower(logical, "guarded", parameter_bounds=parameters, block_bounds=blocks)
    result = lower(logical, "case", parameter_bounds=parameters, block_bounds=blocks)
    assert len(result["physical_cases"]) == case_count
    assert any(row["mode"] == "case" for row in selected(result))
    assert fingerprint(result) == fingerprint(baseline)
    for block in (0, 1, case_count - 1):
        check(original, logical, result["function"], {4: 0}, block=block, minimum_protocol=False)
        assert (
            trace_control(result["function"], {4: 0}, block).trace
            == trace_control(baseline["function"], {4: 0}, block).trace
        )


def test_growth_budget_is_cumulative_and_source_order_is_stable_after_serialization():
    original, logical = case_only_fixture()

    def twice(function):
        loop = cast(ir.SeqStmts, function.body).stmts[-2]
        copied, _ = ir.deep_clone(loop)

        class DistinctCalls(ir.IRMutator):
            def visit_call(self, op):
                return ir.Call(op.op, op.args, op.kwargs, op.type, op.span)

        # DeepClone can share immutable calls whose captured operands do not
        # change. Each repeated payload needs its own source cut identity.
        copied = DistinctCalls().visit_stmt(copied)
        return clone(
            function,
            body=ir.SeqStmts(
                [
                    *cast(ir.SeqStmts, function.body).stmts[:-1],
                    copied,
                    cast(ir.SeqStmts, function.body).stmts[-1],
                ],
                function.span,
            ),
        )

    original, logical = twice(original), twice(logical)
    first_loop = cast(ir.SeqStmts, original.body).stmts[-3]
    extra = ExpandedCensus()
    extra.visit_stmt(first_loop)
    policy = {
        "max_extra_payload_sites": extra.payloads,
        "parameter_bounds": {4: (0, 0)},
        "block_bounds": (0, 1),
    }
    result = lower(logical, "case", **policy)
    chosen = selected(result)
    assert [row["mode"] for row in chosen] == ["case", "guarded"]
    assert len({row["loop"] for row in chosen}) == 2
    assert any(
        row["mode"] == "case" and row["status"] == "over_budget" for row in result["schedule"]["choices"]
    )
    restored = ir.deserialize(ir.serialize(logical))
    assert isinstance(restored, ir.Function)
    repeated = lower(restored, "case", **policy)
    assert result["schedule"]["choices"] == repeated["schedule"]["choices"]
    for block in (0, 1):
        check(original, logical, result["function"], {4: 0}, block=block, minimum_protocol=False)


@pytest.mark.parametrize("block", [0, 1])
def test_complete_case_cost_delta_matches_independent_active_execution(block):
    original, logical = case_only_fixture()
    parameters = {4: (0, 0)}
    blocks = (0, 1)
    baseline = lower(logical, "guarded", parameter_bounds=parameters, block_bounds=blocks)
    candidate = lower(logical, "case", parameter_bounds=parameters, block_bounds=blocks)
    before_rows, after_rows = selected(baseline), selected(candidate)
    assert len(before_rows) == len(after_rows) == 1
    before, after = before_rows[0], after_rows[0]
    assert after["mode"] == "case" and after["model_comparable"]
    assert before["model_exact"] and after["model_exact"]
    # The main loop executes once in both valuations. Common prefix/payload
    # work cancels; a conditional per-entry model is not an invocation total.
    old, old_work = emitted_work(baseline["function"], {4: 0}, block)
    new, new_work = emitted_work(candidate["function"], {4: 0}, block)
    assert old.trace == new.trace
    expected = sum(before["model_cost"][block]) - sum(after["model_cost"][block])
    assert expected > 0
    assert sum(old_work) - sum(new_work) == expected
    check(original, logical, candidate["function"], {4: 0}, block=block, minimum_protocol=False)


@pytest.mark.parametrize("mode", ["auto", "case"])
def test_actual_token_lowering_refuses_interior_launch_predicate_before_scheduling(mode):
    _, logical = case_only_fixture()
    block = cast(ir.AssignStmt, cast(ir.SeqStmts, logical.body).stmts[0]).var

    class InteriorPredicate(ir.IRMutator):
        def visit_for_stmt(self, op):
            if op.start.same_as(block):
                # On blocks 0..3 this prefix executes only at block zero.
                # Step four preserves those visits and admits the full launch
                # interval, so this test reaches the interior guard contract.
                return ir.ForStmt(
                    op.loop_var,
                    op.start,
                    op.stop,
                    ir.ConstInt(4, ir.DataType.INDEX, op.span),
                    op.iter_args,
                    self.visit_control_flow_body(op.body),
                    op.return_vars,
                    op.span,
                )
            return super().visit_for_stmt(op)

        def visit_if_stmt(self, op):
            condition = op.condition
            if isinstance(condition, ir.Lt) and condition.left.same_as(block):
                condition = ir.Eq(
                    block, ir.ConstInt(2, ir.DataType.INDEX, op.span), ir.DataType.BOOL, op.span
                )
            return ir.IfStmt(condition, op.then_body, op.else_body, op.return_vars, op.span)

    logical = InteriorPredicate().visit_function(logical)
    # The activation prefix partitions [0,3] into [0,0] and [1,3]. Equality
    # at 2 splits the latter's interior; neither endpoint sample proves it.
    # Actual-token qualification refuses before candidate costing, even forced.
    with pytest.raises(ValueError, match="Scoped invocation guard is not uniform over the complete case"):
        lower(logical, mode, parameter_bounds={4: (0, 0)}, block_bounds=(0, 3))


@pytest.mark.parametrize("kind", ["versioned", "multiphase"])
def test_parent_gap_does_not_cross_dispatch_or_multiple_phases(kind):
    if kind == "versioned":
        original, logical = case_only_fixture()
        mode = "case"
        parameters = {4: (0, 0)}
        blocks = (0, 1)
        values = [({4: 0}, block) for block in (0, 1)]
    else:
        original = streamed_fixture(7, start=5, step=2)
        logical = _apply(passes.insert_sync, original)
        mode, values = "boundary_periodic", [({}, None)]
        parameters = {}
        blocks = None
    result = lower(logical, mode, parameter_bounds=parameters, block_bounds=blocks)
    assert_receipt(result, mode)
    assert any(row["mode"] == mode for row in selected(result))
    assert not result["schedule"]["parent_gaps"]
    for parameters, block in values:
        check(
            original,
            logical,
            result["function"],
            parameters,
            block=block,
            minimum_protocol=kind != "versioned",
        )


def test_repeated_static_loop_pointer_is_rejected_before_parent_composition():
    _, logical = case_only_fixture()
    loop = cast(ir.SeqStmts, logical.body).stmts[-2]
    repeated = clone(
        logical,
        body=ir.SeqStmts(
            [*cast(ir.SeqStmts, logical.body).stmts[:-1], loop, cast(ir.SeqStmts, logical.body).stmts[-1]],
            logical.span,
        ),
    )
    snapshot = ir.serialize(repeated)
    # This malformed actual-token program fails SSA admission first. It does
    # not directly exercise the defensive static-loop census in the planner.
    with pytest.raises(ValueError, match="multiple SSA definitions"):
        lower(repeated, "guarded", parameter_bounds={4: (0, 0)}, block_bounds=(0, 1))
    assert ir.serialize(repeated) == snapshot


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
