# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Physical decisions with identical arms preserve literal command streams."""

import pytest
from pypto import ir, testing

from .sync_closed_command_oracle import LOCAL_BARRIER_PIPES, ClosedCommands, check_closed_commands, opname
from .test_closed_prefix_sync import Services, ci, seq
from .test_structured_token_sync import _guarded_plan_fixture
from .test_sync_schedule_ablation import invocation_scaling_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")
BARRIERS = {*LOCAL_BARRIER_PIPES, ir.get_op("system.bar_all").name}


class LiteralCommandTrace(ClosedCommands):
    def __init__(self, function, inputs):
        super().__init__(function, inputs, range(8))
        self.literal_commands = []
        self.visited_ifs = 0

    def conditional(self, statement, env):
        self.visited_ifs += 1
        return super().conditional(statement, env)

    def physical(self, call):
        self.literal_commands.append((len(self.payloads), call.op.name, dict(call.kwargs)))
        return super().physical(call)


def _event_statement(command, source, destination, event, span):
    return ir.EvalStmt(
        ir.Call(
            ir.get_op(f"system.{command}"),
            [],
            {
                "core_type": "aiv",
                "src_pipe": int(source),
                "dst_pipe": int(destination),
                "event_id": event,
            },
            ir.UnknownType(),
            span,
        ),
        span,
    )


def test_fixed_flag_encoding_preserves_authored_credit_cuts():
    # The tape checker must treat instructions outside its local event
    # model as fixed occurrences, including credits with the same numeric ID.
    span = ir.Span.unknown()
    slot = ir.Var("slot", ir.ScalarType(ir.DataType.INDEX), span)

    def credit(name, token):
        return ir.EvalStmt(
            ir.create_op_call(f"system.{name}", [token], {"pipe": int(ir.PipeType.V)}, span),
            span,
        )

    def owner(*statements):
        return ir.Function(
            "credits", [slot], [], seq(*statements, ir.ReturnStmt([], span)), span,
            ir.FunctionType.AIV, ir_stage=ir.FunctionIRStage.Buffer,
        )

    acquire = credit("get_buf", slot)
    release = credit("rls_buf", slot)
    publish = _event_statement("set_flag", ir.PipeType.MTE2, ir.PipeType.V, 0, span)
    wait = _event_statement("wait_flag", ir.PipeType.MTE2, ir.PipeType.V, 0, span)
    predicate = ir.Eq(slot, ci(0), ir.DataType.BOOL, span)
    arm = ir.ControlFlowBody([publish], [], span)
    guarded = ir.IfStmt(predicate, arm, arm, [], span)
    original = owner(acquire, guarded, release, wait)
    folded = testing.encode_bound_sync_guards(original)
    ir.assert_structural_equal(folded, owner(acquire, publish, release, wait))
    assert testing.verify_fixed_sync_encoding(original, folded)
    for changed in (
        owner(acquire, publish, wait),
        owner(acquire, acquire, publish, release, wait),
        owner(acquire, release, publish, wait),
        owner(credit("get_buf", ci(0)), publish, release, wait),
    ):
        assert not testing.verify_fixed_sync_encoding(original, changed)


def assert_physical_site_counts(result):
    # Walk statement occurrences explicitly. Calling a base typed visitor in
    # a Python override may bypass Python callbacks for nested conditionals.
    sets = waits = barriers = branches = 0
    todo = [result["function"].body]
    while todo:
        statement = todo.pop()
        if isinstance(statement, ir.IfStmt):
            branches += 1
            todo.append(statement.then_body.stmts)
            if statement.has_else():
                todo.append(statement.else_body.stmts)
        elif isinstance(statement, ir.SeqStmts):
            todo.extend(statement.stmts)
        elif isinstance(statement, (ir.ForStmt, ir.WhileStmt)):
            todo.append(statement.body.stmts)
        elif isinstance(statement, ir.EvalStmt):
            call = statement.expr
            if isinstance(call, ir.Call):
                sets += call.op.name == ir.get_op("system.set_flag").name
                waits += call.op.name == ir.get_op("system.wait_flag").name
                barriers += call.op.name in BARRIERS

    assert result["set_sites"] == sets
    assert result["wait_sites"] == waits
    assert result["barrier_sites"] == barriers
    assert result["if_sites"] == branches
    assert result["schedule"]["emitted_set_sites"] == sets
    assert result["schedule"]["emitted_wait_sites"] == waits
    assert result["schedule"]["emitted_barrier_sites"] == barriers
    assert result["schedule"]["emitted_if_sites"] == branches


@pytest.mark.parametrize(
    "mode", ["equivalent", "computed", "different-direction", "non-total", "empty", "one-trip"]
)
def test_fold_uniform_physical_guard_arms(mode):
    span = ir.Span.unknown()
    boolean = ir.ScalarType(ir.DataType.BOOL)
    select = ir.Var("select", boolean, span)
    nested_select = ir.Var("nested_select", boolean, span)
    source, target = ir.PipeType.MTE2, ir.PipeType.V
    alternate = ir.PipeType.MTE3 if mode == "different-direction" else target
    services = Services()
    nested = ir.IfStmt(
        nested_select,
        ir.ControlFlowBody(services.closed(source, target), [], span),
        ir.ControlFlowBody([*services.closed(source, alternate)], [], span),
        [],
        span,
    )
    params = [select, nested_select]
    condition = select
    definitions = []
    if mode == "computed":
        offset = ir.Var("offset", ir.ScalarType(ir.DataType.INDEX), span)
        lane = ir.Var("lane", offset.type, span)
        params.append(offset)
        shifted = ir.Add(offset, ci(3), ir.DataType.INDEX, span)
        definitions.append(ir.AssignStmt(lane, ir.FloorMod(shifted, ci(8), ir.DataType.INDEX, span), span))
        condition = ir.Lt(lane, ci(4), ir.DataType.BOOL, span)
    if mode == "non-total":
        divisor = ir.Var("divisor", ir.ScalarType(ir.DataType.INDEX), span)
        params.append(divisor)
        quotient = ir.FloorDiv(ci(4), divisor, ir.DataType.INDEX, span)
        condition = ir.Gt(quotient, ci(0), ir.DataType.BOOL, span)
    decision = ir.IfStmt(
        condition,
        ir.ControlFlowBody(services.closed(source, target), [], span),
        ir.ControlFlowBody([nested], [], span),
        [],
        span,
    )
    if mode in ("empty", "one-trip"):
        iv = ir.Var("signed_visit", ir.ScalarType(ir.DataType.INDEX), span)
        stop = -1 if mode == "one-trip" else -2
        decision = ir.ForStmt(
            iv, ci(-2), ci(stop), ci(3), [], ir.ControlFlowBody([decision], [], span), [], span
        )
    logical = ir.Function(
        "uniform_flag_arms",
        params,
        [],
        seq(*definitions, decision, ir.ReturnStmt([], span)),
        span,
        type=ir.FunctionType.AIV,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    selected = testing.lower_sync_schedule(logical)
    encoded = testing.lower_sync_schedule(logical, complete_invocation=True)
    rebound = None
    if mode == "equivalent":
        archive = testing.freeze_closed_prefix_sync_plan(logical, complete_invocation=True)
        rebound_owner = ir.deserialize(ir.serialize(logical))
        rebound = testing.emit_closed_prefix_sync_plan(rebound_owner, archive, complete_invocation=True)
    for result in (selected, encoded):
        assert_physical_site_counts(result)
        (case,) = result["physical_cases"]
        assert case["site_counts_scope"] == "emitted_body"
        assert case["set_sites"] == result["set_sites"]
        assert case["wait_sites"] == result["wait_sites"]
        assert case["barrier_sites"] == result["barrier_sites"]
    # Both emitters know the literal IDs. Each can erase uniform decisions.
    expected_branches = {"different-direction": 2, "non-total": 1}.get(mode, 0)
    assert selected["if_sites"] == encoded["if_sites"] == expected_branches
    for first, second in ((True, False), (False, True), (False, False)):
        inputs = {0: first, 1: second}
        if mode == "non-total":
            # This invocation can evaluate the predicate, but the optimizer
            # must retain it because the divisor has no nonzero proof.
            inputs[2] = 2
        if mode == "computed":
            inputs[2] = 2 if first else -3
        before = LiteralCommandTrace(selected["function"], inputs)
        after = LiteralCommandTrace(encoded["function"], inputs)
        before.run()
        after.run()
        assert before.literal_commands == after.literal_commands
        assert before.barriers == after.barriers
        check_closed_commands(selected["function"], encoded["function"], inputs, compare_commands=True)
        if rebound is not None:
            replay = LiteralCommandTrace(rebound, inputs)
            replay.run()
            assert replay.literal_commands == after.literal_commands
            assert replay.visited_ifs == after.visited_ifs
        assert after.visited_ifs == before.visited_ifs


@pytest.mark.parametrize(
    "mode", ["equal", "different", "authored", "result", "native-scratch", "no-clone", "zero-budget"]
)
def test_factor_generated_guards_across_one_payload(mode):
    span = ir.Span.unknown()
    selector = ir.Var("selector", ir.ScalarType(ir.DataType.INDEX), span)
    buffer_type = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    tile = ir.Var("tile", buffer_type, span)
    alloc = ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), ci(0)], buffer_type, span)
    definitions = [ir.AssignStmt(tile, alloc, span)]
    if mode == "result":
        scalar = ir.ScalarType(ir.DataType.FP32)
        read = ir.Call(ir.get_op("buffer.read"), [tile, ir.MakeTuple([ci(0), ci(0)], span)], scalar, span)
        issue = ir.AssignStmt(ir.Var("read", scalar, span), read, span)
        payload = read
    elif mode == "native-scratch":
        column_type = ir.BufferType(
            [1, 1], ir.DataType.FP32, ir.MemorySpace.Vec, blayout=ir.TileLayout.col_major
        )
        column = ir.Var("column", column_type, span)
        column_alloc = ir.Call(
            ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), ci(512)], column_type, span
        )
        definitions.append(ir.AssignStmt(column, column_alloc, span))
        payload = ir.Call(ir.get_op("buffer.row_expand_mul"), [tile, column, tile], ir.VoidType(), span)
        issue = ir.EvalStmt(payload, span)
    else:
        zero = ir.ConstFloat(0, ir.DataType.FP32, span)
        payload = ir.Call(ir.get_op("buffer.full"), [zero, tile], ir.VoidType(), span)
        issue = ir.EvalStmt(payload, span)

    def group(value, source, destination, event):
        predicate = ir.Eq(selector, ci(value), ir.DataType.BOOL, span)
        flags = [
            _event_statement(name, source, destination, event, span) for name in ("set_flag", "wait_flag")
        ]
        return ir.IfStmt(predicate, ir.ControlFlowBody(flags, [], span), ir.ControlFlowBody(span), [], span)

    before = group(1, ir.PipeType.MTE2, ir.PipeType.V, 0)
    after = group(2 if mode == "different" else 1, ir.PipeType.V, ir.PipeType.MTE3, 1)
    prefix = [before] if mode == "authored" else []
    owner = ir.Function(
        "guarded_payload",
        [selector],
        [],
        seq(*definitions, *prefix, issue, ir.ReturnStmt([], span)),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    cuts = [(payload, seq() if prefix else before, after)]
    options = dict(enabled=False, validate_scope=True)
    baseline = testing.emit_sync_boundary_commands(owner, cuts, **options)
    budget = None if mode == "no-clone" else (0 if mode == "zero-budget" else 1)
    encoded = testing.emit_sync_boundary_commands(owner, cuts, payload_growth_limit=budget, **options)
    assert encoded["schedule"]["payload_growth_debit"] == (mode == "equal")
    if budget is not None and mode != "result":
        assert encoded["schedule"]["emitted_payload_sites"] == (2 if mode == "equal" else 1)
    if mode == "equal":
        factored = next(
            statement for statement in encoded["function"].body.stmts if isinstance(statement, ir.IfStmt)
        )
        assert factored.has_else()
        (else_payload,) = factored.else_body.stmts.stmts
        then_payload = next(
            statement
            for statement in factored.then_body.stmts.stmts
            if statement.expr.op.name == opname("buffer.full")
        )
        assert then_payload.expr.op.name == else_payload.expr.op.name
        assert not then_payload.expr.same_as(else_payload.expr)
    else:
        ir.assert_structural_equal(baseline["function"], encoded["function"])
    if mode not in ("result", "native-scratch"):
        for selection in (0, 1, 2):
            previous = LiteralCommandTrace(baseline["function"], {0: selection})
            actual = LiteralCommandTrace(encoded["function"], {0: selection})
            previous.run()
            actual.run()
            assert len(actual.payloads) == 1
            assert previous.payloads == actual.payloads
            assert previous.literal_commands == actual.literal_commands
            assert previous.visited_ifs - actual.visited_ifs == (mode == "equal")


@pytest.mark.parametrize(
    "mode", ["selected", "authored", "two-flags", "zero-budget", "unit-priority", "shared-dag"]
)
def test_factor_generated_guards_across_one_payload_and_flag(mode):
    span = ir.Span.unknown()
    index = ir.ScalarType(ir.DataType.INDEX)
    selector, visit = [ir.Var(name, index, span) for name in ("selector", "visit")]
    buffer_type = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    tile = ir.Var("tile", buffer_type, span)
    alloc = ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), ci(0)], buffer_type, span)
    condition = ir.Eq(selector, ci(1), ir.DataType.BOOL, span)
    vec, load, store = ir.PipeType.V, ir.PipeType.MTE2, ir.PipeType.MTE3

    def payload(value):
        return ir.EvalStmt(
            ir.Call(
                ir.get_op("buffer.full"),
                [ir.ConstFloat(value, ir.DataType.FP32, span), tile],
                ir.VoidType(),
                span,
            ),
            span,
        )

    def flag(command, source, destination):
        # The directions use the same numeric ID. The V→MTE2 ID is also
        # consumed and republished on the taken arm and across visits.
        return _event_statement(command, source, destination, 0, span)

    def pair(source, destination):
        return [flag("set_flag", source, destination), flag("wait_flag", source, destination)]

    def exchange(source, destination):
        return seq(*pair(source, destination), *pair(destination, source))

    issue, continuation = payload(1), payload(2)
    before = ir.IfStmt(
        condition, ir.ControlFlowBody(exchange(vec, load), [], span), ir.ControlFlowBody(span), [], span
    )
    after = ir.IfStmt(
        condition, ir.ControlFlowBody(exchange(vec, store), [], span), ir.ControlFlowBody(span), [], span
    )
    set_flag = flag("set_flag", vec, load)
    gap = [] if mode == "authored" else [set_flag]
    close = [flag("wait_flag", vec, load)]
    if mode == "two-flags":
        gap.extend(close)
        close = []
    steps = [issue, *([set_flag] if mode == "authored" else []), continuation]
    loop = ir.ForStmt(visit, ci(0), ci(3), ci(1), [], ir.ControlFlowBody(steps, [], span), [], span)
    cuts = [(issue.expr, before, seq(*gap)), (continuation.expr, seq(after, *close, *pair(load, vec)), seq())]
    owner_issues = [loop]
    if mode == "shared-dag":
        # The deferred statement rewrite must preserve this unrelated scalar
        # DAG by identity. A recursive expression walk would visit 2**40 leaves.
        expression = selector
        for _ in range(40):
            expression = ir.Add(expression, expression, ir.DataType.INDEX, span)
        dead = ir.AssignStmt(ir.Var("unused", index, span), expression, span)
        unrelated = ir.IfStmt(
            ir.ConstBool(False, span),
            ir.ControlFlowBody([dead], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )
        owner_issues.append(unrelated)
    if mode == "unit-priority":
        # A later, cheaper fold claims the only credit even though the
        # wider candidate appears sooner and its loop executes three times.
        later = payload(3)
        owner_issues.append(later)
        cuts.append((later.expr, before, after))
    owner = ir.Function(
        "guarded_payload_and_flag",
        [selector],
        [],
        seq(ir.AssignStmt(tile, alloc, span), *owner_issues, ir.ReturnStmt([], span)),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    options = dict(enabled=False, validate_scope=True)
    baseline = testing.emit_sync_boundary_commands(owner, cuts, payload_growth_limit=0, **options)
    encoded = testing.emit_sync_boundary_commands(
        owner, cuts, payload_growth_limit=0 if mode == "zero-budget" else 1, **options
    )
    folded = mode in ("selected", "shared-dag")
    unit = mode == "unit-priority"
    if mode == "shared-dag":
        assert encoded["schedule"]["emitted_control_nodes"] > 1 << 40
        assert any(stmt.same_as(unrelated) for stmt in encoded["function"].body.stmts)
    assert encoded["schedule"]["payload_growth_debit"] == folded + unit
    assert encoded["schedule"]["emitted_payload_sites"] == 2 + folded + 2 * unit
    assert encoded["schedule"]["control_growth_debit"] == 7 * folded + 5 * unit
    assert encoded["schedule"]["emitted_set_sites"] == baseline["schedule"]["emitted_set_sites"] + folded
    assert encoded["schedule"]["emitted_wait_sites"] == baseline["schedule"]["emitted_wait_sites"]
    if not folded and not unit:
        ir.assert_structural_equal(baseline["function"], encoded["function"])
    for selection in (0, 1):
        previous = LiteralCommandTrace(baseline["function"], {0: selection})
        actual = LiteralCommandTrace(encoded["function"], {0: selection})
        previous.run()
        actual.run()
        assert previous.payloads == actual.payloads
        assert len(actual.payloads) == 6 + unit
        assert previous.literal_commands == actual.literal_commands
        assert previous.visited_ifs - actual.visited_ifs == 3 * folded + unit
        assert actual.reuses


@pytest.mark.parametrize("shape_depth,expected_debit", [(0, 13), (3, 27), (4, 0)])
def test_payload_copy_debits_tensor_dimensions(shape_depth, expected_debit):
    span = ir.Span.unknown()
    selector = ir.Var("select", ir.ScalarType(ir.DataType.INDEX), span)
    rows = ci(1)
    for _ in range(shape_depth):
        rows = ir.Add(rows, rows, ir.DataType.INDEX, span)
    source = ir.Var("source", ir.TensorType([rows, ci(8)], ir.DataType.FP32), span)
    tile_type = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    tile = ir.Var("tile", tile_type, span)
    alloc = ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), ci(0)], tile_type, span)
    payload = ir.Call(
        ir.get_op("buffer.load"),
        [source, ir.MakeTuple([ci(0), ci(0)], span), ir.MakeTuple([ci(1), ci(8)], span), tile],
        ir.VoidType(),
        span,
    )
    owner = ir.Function(
        "load_shape_cost",
        [selector, source],
        [],
        seq(ir.AssignStmt(tile, alloc, span), ir.EvalStmt(payload, span), ir.ReturnStmt([], span)),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    predicate = ir.Eq(selector, ci(1), ir.DataType.BOOL, span)

    def guarded(command):
        flag = _event_statement(command, ir.PipeType.MTE2, ir.PipeType.V, 0, span)
        return ir.IfStmt(predicate, ir.ControlFlowBody([flag], [], span), ir.ControlFlowBody(span), [], span)

    result = testing.emit_sync_boundary_commands(
        owner,
        [(payload, guarded("set_flag"), guarded("wait_flag"))],
        enabled=False,
        validate_scope=True,
        payload_growth_limit=1,
    )
    # Both dimensions count on each use of the tensor variable. Depth three
    # exhausts the 24 operand nodes; depth four exceeds the cutoff.
    assert result["schedule"]["control_growth_debit"] == expected_debit
    assert result["schedule"]["payload_growth_debit"] == int(expected_debit != 0)


def test_portable_guarded_archive_keeps_original_cut_encoding():
    _, logical = _guarded_plan_fixture(store=False)
    archive, frozen = testing.freeze_guarded_sync_plan(logical)
    rebound = testing.emit_guarded_sync_plan(ir.deserialize(ir.serialize(logical)), archive)
    policy = testing.SyncSchedulePolicy(
        mode="guarded",
        max_extra_payload_sites=1,
        max_extra_control_nodes=64,
        no_clone=False,
        boundary_motion=False,
    )
    selected = testing.lower_sync_schedule(logical, schedule_policy=policy)
    assert any(
        "Bounded guarded recipe replay verified" in row["reason"] for row in selected["schedule"]["choices"]
    )
    assert selected["schedule"]["payload_growth_debit"] == 0
    ir.assert_structural_equal(frozen, rebound)
    ir.assert_structural_equal(frozen.body, selected["function"].body, True)


def test_shared_invocation_counts_one_emitted_body():
    _, logical = invocation_scaling_fixture(4)
    result = testing.lower_sync_schedule(
        logical,
        parameter_bounds={4: (0, 0)},
        block_bounds=(0, 3),
        schedule_policy=testing.SyncSchedulePolicy("case", no_clone=False),
    )
    assert_physical_site_counts(result)
    cases = result["physical_cases"]
    assert len(cases) == 4
    assert all(case["site_counts_scope"] == "allocation_case" for case in cases)
    assert any(case["set_sites"] for case in cases)
    assert all(case["schedule"]["emitted_set_sites"] == 0 for case in cases[1:])


def test_fused_scalar_cases_report_only_the_final_physical_body():
    _, logical = _guarded_plan_fixture(store=False)
    span = logical.span
    rows = ir.Var("rows", ir.ScalarType(ir.DataType.INDEX), span)
    position = len(logical.params)
    body = logical.body.stmts
    arm = ir.ControlFlowBody([*body[:-1]], [], span)
    zero, _ = ir.deep_clone(arm)
    branch = ir.IfStmt(ir.Gt(rows, ci(0), ir.DataType.BOOL, span), arm, zero, [], span)
    partitioned = ir.Function(
        logical.name,
        [*zip(logical.params, logical.param_directions, strict=True), rows],
        logical.return_types,
        seq(branch, body[-1]),
        span,
        logical.func_type,
        attrs={**logical.attrs, "pypto.logical_sync_nonzero_parameter": position},
        ir_stage=logical.ir_stage,
    )
    shared = testing.lower_sync_schedule(partitioned, parameter_bounds={position: (0, 1)})
    assert_physical_site_counts(shared)
    assert shared["set_sites"] > 0
    first, second = shared["physical_cases"]
    assert all(
        case["function"] is None and case["site_counts_scope"] == "allocation_case"
        for case in (first, second)
    )
    assert first["schedule"]["emitted_set_sites"] == shared["set_sites"]
    assert all(value == 0 for name, value in second["schedule"].items() if name.startswith("emitted_"))
    for active in (0, 1):
        standalone = testing.lower_sync_schedule(partitioned, parameter_bounds={position: (active, active)})
        left, right = (
            LiteralCommandTrace(result["function"], {position: active}) for result in (standalone, shared)
        )
        left.run()
        right.run()
        assert left.payloads == right.payloads
        assert left.literal_commands == right.literal_commands


@pytest.mark.parametrize("mode", ["bounded", "caller-bounded", "overflow", "unavailable", "scalar-event"])
def test_adjacent_flag_guards_require_ready_nonoverflowing_coordinates(mode):
    span = ir.Span.unknown()
    dtype = ir.DataType.INDEX
    visit = ir.Var("visit", ir.ScalarType(dtype), span)
    unknown = ir.Var("unknown", visit.type, span)
    symbolic = mode in ("unavailable", "caller-bounded")
    operand = unknown if symbolic else ci(-(1 << 63) if mode == "overflow" else 2)
    delta = ir.Sub(visit, operand, dtype, span)
    reaches_second = ir.Ge(delta, ci(-2), ir.DataType.BOOL, span)
    first = ir.Lt(visit, ci(0), ir.DataType.BOOL, span)
    second = ir.Eq(visit, ci(0), ir.DataType.BOOL, span)
    source = ir.PipeType.S if mode == "scalar-event" else ir.PipeType.MTE2
    target = ir.PipeType.V

    def guarded(command):
        flag = _event_statement(command, source, target, 0, span)
        outer = ir.IfStmt(first, ir.ControlFlowBody([flag], [], span), ir.ControlFlowBody(span), [], span)
        inner = ir.IfStmt(second, ir.ControlFlowBody([flag], [], span), ir.ControlFlowBody(span), [], span)
        return outer, ir.IfStmt(
            reaches_second, ir.ControlFlowBody([inner], [], span), ir.ControlFlowBody(span), [], span
        )

    body = ir.ControlFlowBody([*guarded("set_flag"), *guarded("wait_flag")], [], span)
    loop = ir.ForStmt(visit, ci(-2), ci(3), ci(2), [], body, [], span)
    function = ir.Function(
        "disjoint_flag_chain",
        [unknown] if symbolic else [],
        [],
        seq(loop, ir.ReturnStmt([], span)),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    bounds = {0: (2, 2)} if mode == "caller-bounded" else {}
    folded = testing.encode_bound_sync_guards(function, coalesce_disjoint_flags=True, parameter_bounds=bounds)
    if mode not in ("bounded", "caller-bounded"):
        ir.assert_structural_equal(function, folded)
        return
    assert testing.verify_fixed_sync_encoding(function, folded, parameter_bounds=bounds)
    if symbolic:
        assert not testing.verify_fixed_sync_encoding(function, folded)
    before, after = (LiteralCommandTrace(fn, {0: 2} if symbolic else {}) for fn in (function, folded))
    for item in (before, after):
        # This fixture tests encoding of commands at one cut. Its original
        # loop does not supply a causal cross-pipe reuse edge.
        item.execute(item.function.body, dict(item.env))
        assert not item.live
    assert before.literal_commands == after.literal_commands
    assert len(after.literal_commands) == 4
    assert before.visited_ifs > after.visited_ifs


@pytest.mark.parametrize(
    ("compare", "reversed_operands", "threshold", "bound", "relation"),
    [
        (ir.Lt, False, -2, -6, ir.Lt),
        (ir.Le, False, -2, -3, ir.Lt),
        (ir.Gt, False, -2, -3, ir.Ge),
        (ir.Ge, False, -2, -6, ir.Ge),
        (ir.Lt, True, -2, -3, ir.Ge),
        (ir.Le, True, -2, -6, ir.Ge),
        (ir.Gt, True, -2, -6, ir.Lt),
        (ir.Ge, True, -2, -3, ir.Lt),
        (ir.Le, False, 0, 3, ir.Lt),
        (ir.Ge, True, 7, 24, ir.Lt),
    ],
)
def test_signed_floor_guard_preserves_every_side_of_the_cut(
    compare, reversed_operands, threshold, bound, relation
):
    span = ir.Span.unknown()
    dtype = ir.DataType.INDEX
    coordinate = ir.Var("coordinate", ir.ScalarType(dtype), span)
    floor = ir.FloorDiv(coordinate, ci(3), dtype, span)
    left, right = (ci(threshold), floor) if reversed_operands else (floor, ci(threshold))
    commands = seq(
        _event_statement("set_flag", ir.PipeType.MTE2, ir.PipeType.V, 0, span),
        _event_statement("wait_flag", ir.PipeType.MTE2, ir.PipeType.V, 0, span),
    )

    def function(guard):
        return ir.Function(
            "floor_guard",
            [coordinate],
            [],
            seq(
                ir.IfStmt(guard, ir.ControlFlowBody(commands, [], span), ir.ControlFlowBody(span), [], span),
                ir.ReturnStmt([], span),
            ),
            span,
            ir.FunctionType.AIV,
            ir_stage=ir.FunctionIRStage.Buffer,
        )

    original = function(compare(left, right, ir.DataType.BOOL, span))
    folded = testing.encode_bound_sync_guards(original)
    assert isinstance(folded.body.stmts[0].condition, relation)
    assert folded.body.stmts[0].condition.left.same_as(coordinate)
    assert folded.body.stmts[0].condition.right.value == bound
    assert testing.verify_fixed_sync_encoding(original, folded)
    mutant = function(relation(coordinate, ci(bound + 1), ir.DataType.BOOL, span))
    assert not testing.verify_fixed_sync_encoding(original, mutant)
    for sample in (-(1 << 63), -7, -1, 0, bound - 1, bound, bound + 1, (1 << 63) - 1):
        before, after = (LiteralCommandTrace(owner, {0: sample}) for owner in (original, folded))
        before.run()
        after.run()
        assert before.literal_commands == after.literal_commands


def test_signed_floor_reuses_a_guarded_dividend_only_at_its_original_evaluation_cut():
    span = ir.Span.unknown()
    dtype = ir.DataType.INDEX
    left, right = (ir.Var(name, ir.ScalarType(dtype), span) for name in ("left", "right"))
    ready = ir.Var("ready", ir.ScalarType(ir.DataType.BOOL), span)
    delta = ir.Sub(left, right, dtype, span)
    quotient = ir.FloorDiv(delta, ci(8), dtype, span)
    old = ir.Le(quotient, ci(0), ir.DataType.BOOL, span)
    encoded = ir.Lt(delta, ci(8), ir.DataType.BOOL, span)
    commands = seq(
        _event_statement("set_flag", ir.PipeType.MTE2, ir.PipeType.V, 0, span),
        _event_statement("wait_flag", ir.PipeType.MTE2, ir.PipeType.V, 0, span),
    )

    def function(guard):
        return ir.Function(
            "guarded_dividend",
            [left, right, ready],
            [],
            seq(
                ir.IfStmt(guard, ir.ControlFlowBody(commands, [], span), ir.ControlFlowBody(span), [], span),
                ir.ReturnStmt([], span),
            ),
            span,
            ir.FunctionType.AIV,
            ir_stage=ir.FunctionIRStage.Buffer,
        )

    original = function(ir.And(ready, old, ir.DataType.BOOL, span))
    expected = function(ir.And(ready, encoded, ir.DataType.BOOL, span))
    folded = testing.encode_bound_sync_guards(original)
    ir.assert_structural_equal(folded, expected)
    assert testing.verify_fixed_sync_encoding(original, folded)

    # On a skipped arm the subtraction may be undefined. Moving it ahead
    # of the original guard therefore requires a separate range proof.
    speculative = function(ir.And(encoded, ready, ir.DataType.BOOL, span))
    assert not testing.verify_fixed_sync_encoding(original, speculative)
    assert testing.verify_fixed_sync_encoding(
        original, speculative, parameter_bounds={0: (-16, 16), 1: (-16, 16)}
    )


@pytest.mark.parametrize(
    ("dtype", "divisor", "threshold", "compare"),
    [
        (ir.DataType.INDEX, 1, (1 << 63) - 1, ir.Le),  # k + 1 would not fit.
        (ir.DataType.INDEX, 2, -(1 << 63), ir.Ge),  # d*k would not fit.
        (ir.DataType.INT32, 2, (1 << 30), ir.Lt),  # Check the operand width.
        (ir.DataType.INDEX, 0, 1, ir.Ge),
        (ir.DataType.INDEX, -1, 1, ir.Ge),
    ],
)
def test_floor_guard_keeps_an_unrepresentable_or_nonpositive_division(dtype, divisor, threshold, compare):
    span = ir.Span.unknown()
    coordinate = ir.Var("coordinate", ir.ScalarType(dtype), span)
    divide = ir.FloorDiv(coordinate, ir.ConstInt(divisor, dtype, span), dtype, span)
    test = compare(divide, ir.ConstInt(threshold, dtype, span), ir.DataType.BOOL, span)
    flag = _event_statement("wait_flag", ir.PipeType.MTE2, ir.PipeType.V, 0, span)
    function = ir.Function(
        "unfolded_floor_guard",
        [coordinate],
        [],
        seq(
            ir.IfStmt(test, ir.ControlFlowBody([flag], [], span), ir.ControlFlowBody(span), [], span),
            ir.ReturnStmt([], span),
        ),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    ir.assert_structural_equal(function, testing.encode_bound_sync_guards(function))


def test_final_encoding_checks_command_order_and_payload_cuts():
    span = ir.Span.unknown()
    src, dst = ir.PipeType.MTE2, ir.PipeType.V
    first_set = _event_statement("set_flag", src, dst, 0, span)
    first_wait = _event_statement("wait_flag", src, dst, 0, span)
    second_set = _event_statement("set_flag", src, dst, 1, span)
    second_wait = _event_statement("wait_flag", src, dst, 1, span)
    row = ir.Var("row", ir.ScalarType(ir.DataType.INDEX), span)
    cut = ir.AssignStmt(row, ci(0), span)
    condition = ir.Var("take", ir.ScalarType(ir.DataType.BOOL), span)

    def body(*statements):
        return ir.Function(
            "worker",
            [condition],
            [],
            seq(*statements, ir.ReturnStmt([], span)),
            span,
            ir.FunctionType.AIV,
            ir_stage=ir.FunctionIRStage.Buffer,
        )

    guarded_set = ir.IfStmt(
        condition,
        ir.ControlFlowBody([first_set], [], span),
        ir.ControlFlowBody([first_set], [], span),
        [],
        span,
    )
    original = body(guarded_set, second_set, cut, first_wait, second_wait)
    assert testing.verify_fixed_sync_encoding(
        original, body(first_set, second_set, cut, first_wait, second_wait)
    )
    assert not testing.verify_fixed_sync_encoding(
        original, body(first_set, second_set, first_wait, cut, second_wait)
    )
    assert not testing.verify_fixed_sync_encoding(
        original, body(first_set, first_set, cut, first_wait, first_wait)
    )
    assert not testing.verify_fixed_sync_encoding(
        original,
        body(
            ir.IfStmt(
                condition, ir.ControlFlowBody([first_set], [], span), ir.ControlFlowBody(span), [], span
            ),
            second_set,
            cut,
            first_wait,
            second_wait,
        ),
    )


@pytest.mark.parametrize(
    ("source", "pending", "issue", "acquired", "expected"),
    [
        (ir.PipeType.MTE2, 1 << int(ir.PipeType.V), ir.PipeType.V, 1 << int(ir.PipeType.MTE2), True),
        (ir.PipeType.MTE2, 1 << int(ir.PipeType.V), ir.PipeType.V, 1 << 31, False),
        (ir.PipeType.MTE2, 1 << 31, ir.PipeType.V, 0, False),
        (ir.PipeType.ALL, 0, ir.PipeType.V, 0, False),
        (ir.PipeType.MTE2, 0, ir.PipeType.ALL, 0, False),
    ],
)
def test_region_completion_rejects_nonphysical_masks(source, pending, issue, acquired, expected):
    assert testing.proves_region_prefix_completion(source, pending, issue, acquired) is expected


@pytest.mark.parametrize(
    "invalid_direction, event_id, message",
    [
        (True, 1, "event pipe is unavailable"),
        (False, 8, "outside the legal target pool"),
        (False, -1, "Invalid/duplicate eligible ID"),
    ],
)
def test_native_reservations_validate_directions_and_target_id_bank(invalid_direction, event_id, message):
    _, logical = _guarded_plan_fixture(store=False)
    cube = logical.func_type is ir.FunctionType.AIC
    destination = ir.PipeType.MTE1 if cube != invalid_direction else ir.PipeType.V
    reservation = (ir.PipeType.MTE2, destination, event_id)
    with pytest.raises(ValueError, match=message):
        testing.lower_sync_schedule(logical, native_reserved_ids=[reservation])
