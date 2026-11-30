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

from .sync_closed_command_oracle import LOCAL_BARRIER_PIPES, ClosedCommands, check_closed_commands
from .test_closed_prefix_sync import Services, ci, seq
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


def assert_physical_site_counts(result):
    # Walk statement occurrences explicitly. Calling a base typed visitor in
    # a Python override may bypass Python callbacks for nested conditionals.
    sets = waits = barriers = branches = 0
    todo = [result["function"].body]
    while todo:
        statement = todo.pop()
        if isinstance(statement, ir.IfStmt):
            branches += 1
            todo.append(statement.then_body)
            if statement.else_body is not None:
                todo.append(statement.else_body)
        elif isinstance(statement, ir.SeqStmts):
            todo.extend(statement.stmts)
        elif isinstance(statement, (ir.ForStmt, ir.WhileStmt)):
            todo.append(statement.body)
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


@pytest.mark.parametrize("mode", ["equivalent", "different-direction", "non-total", "empty", "one-trip"])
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
        seq(*services.closed(source, target)),
        seq(*services.closed(source, alternate)),
        [],
        span,
    )
    params = [select, nested_select]
    condition = select
    if mode == "non-total":
        divisor = ir.Var("divisor", ir.ScalarType(ir.DataType.INDEX), span)
        params.append(divisor)
        quotient = ir.FloorDiv(ci(4), divisor, ir.DataType.INDEX, span)
        condition = ir.Gt(quotient, ci(0), ir.DataType.BOOL, span)
    decision = ir.IfStmt(condition, seq(*services.closed(source, target)), seq(nested), [], span)
    if mode in ("empty", "one-trip"):
        iv = ir.Var("signed_visit", ir.ScalarType(ir.DataType.INDEX), span)
        stop = -1 if mode == "one-trip" else -2
        decision = ir.ForStmt(iv, ci(-2), ci(stop), ci(3), [], seq(decision), [], span)
    logical = ir.Function(
        "uniform_flag_arms",
        params,
        [],
        seq(decision, ir.ReturnStmt([], span)),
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
    if mode in ("equivalent", "one-trip", "empty"):
        assert encoded["set_sites"] < selected["set_sites"]
        assert encoded["wait_sites"] < selected["wait_sites"]
    elif mode == "different-direction":
        assert encoded["set_sites"] == selected["set_sites"]
        assert encoded["wait_sites"] == selected["wait_sites"]
    for first, second in ((True, False), (False, True), (False, False)):
        inputs = {0: first, 1: second}
        if mode == "non-total":
            # This invocation can evaluate the predicate, but the optimizer
            # must retain it because the divisor has no nonzero proof.
            inputs[2] = 2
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
        if mode in ("equivalent", "one-trip"):
            assert after.visited_ifs < before.visited_ifs
        else:
            assert after.visited_ifs == before.visited_ifs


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
