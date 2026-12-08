# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Construct outstanding storage services without changing actual-token lowering."""

from itertools import product

import pytest
from pypto import ir, passes, testing

from .sync_closed_command_oracle import ClosedCommands, check_closed_commands, opname
from .test_autosync_switch import clone
from .test_closed_prefix_sync import Services, lower
from .test_conservative_sync_dataflow import conservative_fixture
from .test_conservative_sync_storage import fixture
from .test_logical_sync_realization import verify
from .test_regional_reader_boundary import compile_family, replay
from .test_sync_scalar_payload import scalar_payload_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def baseline_program(function, analysis):
    """Build the unchanged whole-service reference at the actual input cuts."""
    services = Services()
    indexed = {site["cut"]: site for site in analysis["sites"]}

    class Baseline(ir.IRMutator):
        def wrap(self, statement):
            site = indexed.get(statement)
            if site is None:
                return statement
            commands = [
                command
                for source in site["required_source_pipes"]
                for command in services.closed(source, site["pipe"])
            ]
            return ir.SeqStmts([*commands, statement], statement.span) if commands else statement

        def visit_eval_stmt(self, op):
            return self.wrap(op)

        def visit_assign_stmt(self, op):
            return self.wrap(op)

    return Baseline().visit_function(function)


def programs(function, disjoint=False):
    before = ir.serialize(function)
    with passes.PassContext([], autosync_disjoint_gm=disjoint):
        analysis = testing.analyze_conservative_sync(function, retain_incoming_diagnostics=False)
        baseline = baseline_program(function, analysis)
        candidate = testing.insert_conservative_prefixes(function)
        verify(baseline)
        verify(candidate)
        baseline_physical = lower(baseline, eligible=list(range(6)))
        candidate_physical = lower(candidate, eligible=list(range(6)))
    assert ir.serialize(function) == before
    cost = analysis["cost"]
    assert cost["baseline_services"] + cost["additional_phase_services"] == (
        cost["services"] + cost["suppressed_services"]
    )
    assert cost["certificate_omissions"] == cost["suppressed_services"]
    assert cost["certificate_visits"] > 0
    for site in analysis["sites"]:
        assert set(site["source_pipes"]) <= set(site["required_source_pipes"])
    return analysis, baseline, candidate, baseline_physical, candidate_physical


def check_execution(programs_, parameters, *, tensor_bases=None, memory=None):
    _, baseline, candidate, baseline_physical, candidate_physical = programs_
    executions = [
        ClosedCommands(f, parameters, range(6), tensor_bases, scalar_memory=memory)
        for f in (baseline, candidate, baseline_physical, candidate_physical)
    ]
    orders = [execution.run() for execution in executions]
    assert all(execution.payloads == executions[0].payloads for execution in executions)
    assert all(execution.scalar_memory == executions[0].scalar_memory for execution in executions)
    assert all(execution.descriptors == executions[0].descriptors for execution in executions)
    assert all(execution.while_tests == executions[0].while_tests for execution in executions)
    pairs = [
        {(a, b) for a, b in order if a[0] == b[0] == "payload" and a[2] == "C" and b[2] == "I"}
        for order in orders
    ]
    # Lowering preserves each actual supplied token program. Construction can
    # remove order; it may never introduce a prerequisite absent from baseline.
    assert pairs[0] == pairs[2] and pairs[1] == pairs[3]
    assert pairs[3] <= pairs[2]
    actual = executions[3]
    assert not actual.live and all(pair in orders[3] for pair in actual.reuses)
    assert all(ids <= set(range(6)) for ids in actual.ids.values())
    for index, (_, _, reads, writes) in enumerate(actual.payloads):
        for previous in range(index):
            _, _, earlier_reads, earlier_writes = actual.payloads[previous]
            if earlier_writes & (reads | writes) or earlier_reads & writes:
                assert (("payload", previous, "C"), ("payload", index, "I")) in pairs[3]
    return executions


@pytest.mark.parametrize("kind", ["for", "while"])
@pytest.mark.parametrize("disjoint", [False, True])
def test_skipped_writers_empty_loops_repeated_visits_and_resets(kind, disjoint):
    result = programs(conservative_fixture(kind), disjoint)
    for count, visits, choice in product((0, 1, 3), (0, 1, 2), (0, 1)):
        check_execution(result, {3: count, 4: visits, 5: choice})
        if not disjoint:
            check_execution(result, {3: count, 4: visits, 5: choice}, tensor_bases={2: 4096})


def repeated_scalar_writes():
    original = scalar_payload_fixture()
    assert isinstance(original.body, ir.SeqStmts)
    definitions, load = original.body.stmts[:2]
    assert isinstance(definitions, ir.AssignStmt)
    local = definitions.var
    span = original.span
    index = ir.DataType.INDEX
    point = ir.MakeTuple([ir.ConstInt(0, index, span)] * 2, span)
    writes = [
        ir.EvalStmt(
            ir.Call(
                ir.get_op("buffer.write"),
                [local, point, ir.ConstFloat(float(number), ir.DataType.FP32, span)],
                ir.VoidType(),
                span,
            ),
            span,
        )
        for number in (1, 2)
    ]
    final = original.body.stmts[-2:]
    return clone(original, body=ir.SeqStmts([definitions, load, *writes, *final], span))


def test_retained_acquire_covers_later_scalar_consumer_without_republishing():
    result = programs(repeated_scalar_writes(), True)
    analysis = result[0]
    writes = [
        site for site in analysis["sites"] if site["operation"].op.name == ir.get_op("buffer.write").name
    ]
    assert len(writes) == 2
    assert all(ir.PipeType.S not in site["required_source_pipes"] for site in writes)
    assert ir.PipeType.MTE2 in writes[1]["required_source_pipes"]
    assert ir.PipeType.MTE2 not in writes[1]["source_pipes"]
    assert analysis["cost"]["suppressed_services"] > 0
    # Both sources are baseline prerequisites at the final MTE3 cut. The
    # later S descriptor already advertises current MTE2 completion, so the
    # builder must not first emit a redundant earlier MTE2 descriptor.
    final_store = analysis["sites"][-1]
    assert final_store["required_source_pipes"] == [ir.PipeType.MTE2, ir.PipeType.S]
    assert final_store["source_pipes"] == [ir.PipeType.S]
    check_execution(result, {2: 0, 3: 0}, memory={("gm", i): 7.0 for i in range(64)})


def test_loop_carried_scalar_writes_keep_only_cross_pipe_requirements():
    original = repeated_scalar_writes()
    alloc, load, first, second, store, ret = original.body.stmts
    span = original.span
    index = ir.DataType.INDEX
    loop = ir.ForStmt(
        ir.Var("visit", ir.ScalarType(index), span),
        ir.ConstInt(0, index, span),
        ir.ConstInt(3, index, span),
        ir.ConstInt(1, index, span),
        [],
        ir.ControlFlowBody([first, second], [], span),
        [],
        span,
    )
    function = clone(original, body=ir.SeqStmts([alloc, load, loop, store, ret], span))
    result = programs(function, True)
    sites = result[0]["sites"]
    assert all(ir.PipeType.S not in s["required_source_pipes"] for s in sites if s["pipe"] == ir.PipeType.S)
    assert ir.PipeType.MTE2 in sites[1]["required_source_pipes"]
    assert ir.PipeType.S in sites[-1]["required_source_pipes"]
    check_execution(result, {2: 0, 3: 0}, memory={("gm", i): 7.0 for i in range(64)})


def destination_still_outstanding():
    original = fixture()
    assert isinstance(original.body, ir.SeqStmts)
    statements = list(original.body.stmts)
    load = statements[-3]
    previous_compute = statements[-4]
    assert isinstance(load, ir.EvalStmt) and isinstance(load.expr, ir.Call)
    assert isinstance(previous_compute, ir.EvalStmt) and isinstance(previous_compute.expr, ir.Call)
    new_compute = ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.abs"),
            [load.expr.args[3], previous_compute.expr.args[1]],
            ir.VoidType(),
            original.span,
        ),
        original.span,
    )
    return clone(original, body=ir.SeqStmts([*statements[:-2], new_compute, *statements[-2:]], original.span))


def test_ack_publication_does_not_complete_its_own_destination_payloads():
    result = programs(destination_still_outstanding(), True)
    # p=MTE2 is serviced first. Its forward acquire/return publication cannot
    # replace the subsequent V barrier protecting the earlier V write.
    site = result[0]["sites"][3]
    assert site["required_source_pipes"] == [ir.PipeType.MTE2, ir.PipeType.V]
    assert ir.PipeType.V in site["source_pipes"]
    check_execution(result, {})


@pytest.mark.parametrize("initial", [-1.0, 1.0])
def test_scalar_produced_control_is_protected_with_both_branch_outcomes(initial):
    result = programs(scalar_payload_fixture(), True)
    for count, visits in product((0, 1, 3), (0, 1, 2)):
        check_execution(result, {2: count, 3: visits}, memory={("gm", i): initial for i in range(64)})


@pytest.mark.parametrize("optimize", [False, True])
def test_public_lowering_preserves_three_pipe_wait_record_forwarding(optimize):
    original = fixture()
    assert isinstance(original.body, ir.SeqStmts)
    statements = list(original.body.stmts)
    load, compute, store = statements[3], statements[4], statements[-2]
    assert isinstance(load, ir.EvalStmt) and isinstance(compute, ir.EvalStmt)
    assert isinstance(store, ir.EvalStmt)
    services = Services()
    p, r, q = ir.PipeType.MTE2, ir.PipeType.V, ir.PipeType.MTE3
    prefix = [
        *statements[:3],
        load,
        *services.closed(p, r),
        compute,
        *services.closed(p, q),  # Old p prefix does not contain r's compute.
        *services.closed(r, p),  # p imports r with no new p payload.
    ]
    old = clone(original, body=ir.SeqStmts([*prefix, store, statements[-1]], original.span))
    logical = clone(
        original,
        body=ir.SeqStmts(
            [*prefix, *services.closed(p, q), store, statements[-1]],
            original.span,
        ),
    )
    verify(logical)
    program = ir.Program([logical], "ForwardedCompletion", original.span)
    if optimize:
        program = passes.optimize_sync()(program)
    physical_program = passes.lower_sync()(program)
    physical = physical_program.get_function(original.name)
    assert physical is not None
    old_prefix = ClosedCommands(old, {}, range(6))
    expected = ClosedCommands(logical, {}, range(6))
    actual = ClosedCommands(physical, {}, range(6))
    stale, before, after = old_prefix.run(), expected.run(), actual.run()
    required = (("payload", 1, "C"), ("payload", 2, "I"))
    assert required not in stale  # Immutable prefix facts differ despite same p payload ordinal.
    assert required in before and required in after
    assert len(expected.payloads) == len(actual.payloads) == 3
    assert expected.payloads == actual.payloads
    assert expected.trace == actual.trace
    assert not actual.live and all(pair in after for pair in actual.reuses)


def branch_completion_fixture(kind):
    """Distinct original payload nodes make equal per-arm issue counts adversarial."""
    original = scalar_payload_fixture()
    assert isinstance(original.body, ir.SeqStmts)
    span = original.span
    definition, load = original.body.stmts[:2]
    assert isinstance(definition, ir.AssignStmt)
    assert isinstance(load, ir.EvalStmt) and isinstance(load.expr, ir.Call)
    load_arguments = list(load.expr.args)
    local = definition.var
    index = ir.DataType.INDEX
    point = ir.MakeTuple([ir.ConstInt(0, index, span)] * 2, span)

    def payload(name, args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), span), span)

    def write():
        return payload("buffer.write", [local, point, ir.ConstFloat(1.0, ir.DataType.FP32, span)])

    def read(name):
        value = ir.Var(name, ir.ScalarType(ir.DataType.FP32), span)
        return ir.AssignStmt(value, ir.Call(ir.get_op("buffer.read"), [local, point], value.type, span), span)

    def reload():
        return payload("buffer.load", load_arguments)

    def sequence(*statements):
        return ir.SeqStmts(list(statements), span)

    condition = ir.Gt(original.params[2], ir.ConstInt(0, index, span), ir.DataType.BOOL, span)
    harmless = ir.AssignStmt(
        ir.Var("unrelated", ir.ScalarType(index), span), ir.ConstInt(7, index, span), span
    )
    prefix = [definition, load, write()]
    final = write()
    alternate = None
    if kind == "unrelated":
        arm = harmless
    elif kind == "nested":
        arm = ir.IfStmt(
            condition, ir.ControlFlowBody([harmless], [], span), ir.ControlFlowBody(span), [], span
        )
    elif kind == "new_write":
        arm = reload()
    elif kind == "new_read":
        # The reload acknowledges the first S read. A later pure S read must
        # invalidate that completion before another MTE2 overwrite (WAR).
        prefix = [definition, load, read("first_read"), reload()]
        arm, final = read("branch_read"), reload()
    elif kind == "both_complete":
        arm = sequence(reload(), write())
        alternate = sequence(reload(), write())
    elif kind == "equal_count_one_complete":
        arm = sequence(reload(), write())
        alternate = reload()
    else:
        raise AssertionError(kind)
    branch = ir.IfStmt(
        condition,
        ir.ControlFlowBody([arm], [], span),
        ir.ControlFlowBody([alternate] if alternate is not None else [], [], span),
        [],
        span,
    )
    body = sequence(*prefix, branch, final, *original.body.stmts[-2:])
    return clone(original, body=body), final


@pytest.mark.parametrize(
    "kind,source,required",
    [
        ("unrelated", ir.PipeType.MTE2, False),
        ("nested", ir.PipeType.MTE2, False),
        ("new_write", ir.PipeType.MTE2, True),
        ("new_read", ir.PipeType.S, True),
        ("both_complete", ir.PipeType.MTE2, False),
        ("equal_count_one_complete", ir.PipeType.MTE2, True),
    ],
)
def test_branch_must_completion_uses_current_prefix_on_every_path(kind, source, required):
    original, final = branch_completion_fixture(kind)
    result = programs(original, True)
    site = next(site for site in result[0]["sites"] if site["cut"] == final)
    assert source in site["required_source_pipes"]
    assert (source in site["source_pipes"]) == required
    for choice in (0, 1):
        # The independent interpreter replays the actual logical AND physical
        # packets, checks every original byte conflict, and matches/reuses IDs.
        check_execution(result, {2: choice, 3: 0}, memory={("gm", i): 7.0 for i in range(64)})


def loop_fixture_parts(function: ir.Function):
    assert isinstance(function.body, ir.SeqStmts)
    x, z, y, load, reader, _, store, ret = function.body.stmts
    assert isinstance(x, ir.AssignStmt) and isinstance(z, ir.AssignStmt) and isinstance(y, ir.AssignStmt)
    assert isinstance(load, ir.EvalStmt)
    assert isinstance(store, ir.EvalStmt) and isinstance(store.expr, ir.Call)
    return x, z, y, load, reader, store.expr, ret


def producer_capture_loop(late_reader):
    """Two vector operations on separate slots, with the input reloaded each visit."""
    original = fixture()
    span = original.span
    index = ir.DataType.INDEX

    def ci(n):
        return ir.ConstInt(n, index, span)

    def payload(op, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(op), list(args), ir.VoidType(), span), span)

    alloc_x, alloc_z, alloc_y, load, first_reader, store_z, ret = loop_fixture_parts(original)
    x, z, y = alloc_x.var, alloc_z.var, alloc_y.var
    definitions = [alloc_x, alloc_z, alloc_y]
    extra_operand = z
    if late_reader:
        # A distinct SSA handle placed over the input's bytes.
        extra_operand = ir.Var("input_alias", x.type, span)
        definitions.append(ir.AssignStmt(extra_operand, alloc_x.value, span))
    later = payload("buffer.add", z, extra_operand, y)
    store_y = payload("buffer.store", y, *store_z.args[1:])
    active = ir.Var("active", ir.ScalarType(ir.DataType.BOOL), span)
    visits = ir.Var("visits", ir.ScalarType(index), span)
    fill = payload("buffer.full", ir.ConstFloat(0.0, ir.DataType.FP32, span), z)
    loop = ir.ForStmt(
        ir.Var("i", ir.ScalarType(index), span),
        ci(0),
        visits,
        ci(1),
        [],
        ir.ControlFlowBody(
            [
                ir.IfStmt(active, ir.ControlFlowBody([load], [], span), ir.ControlFlowBody(span), [], span),
                ir.IfStmt(
                    active,
                    ir.ControlFlowBody([first_reader], [], span),
                    ir.ControlFlowBody([fill], [], span),
                    [],
                    span,
                ),
                later,
                store_y,
            ],
            [],
            span,
        ),
        [],
        span,
    )
    return ir.Function(
        "guarded_vector_work",
        [*zip(original.params, original.param_directions, strict=True), active, visits],
        original.return_types,
        ir.SeqStmts([*definitions, loop, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("late_reader", [False, True])
def test_loop_capture_orders_each_reader_before_input_reuse(late_reader):
    # The later ADD always uses z. If it also reads x, its completion is
    # required. Otherwise that ADD and the next load into x can overlap.
    f = producer_capture_loop(late_reader)
    plans = programs(f, disjoint=True)
    first_reader = plans[0]["sites"][1]
    assert (first_reader["post_destination"] == ir.PipeType.MTE2) == (not late_reader)
    for active, visits in product((False, True), (0, 1, 4)):
        if late_reader and not active:
            continue  # The test's x input is defined by the active arm.
        execution = check_execution(plans, {3: active, 4: visits})[-1]
        if active:
            for i in range(visits - 1):
                next_load = ("payload", 4 * i + 4, "I")
                assert (("payload", 4 * i + 1, "C"), next_load) in execution.order
                assert ((("payload", 4 * i + 2, "C"), next_load) in execution.order) == late_reader


@pytest.mark.parametrize("constraint", ["none", "input_alias", "result_reuse", "exit_load"])
def test_nested_reader_release_preserves_entry_and_aliased_readers(constraint):
    original = fixture()
    span = original.span
    alloc_x, alloc_z, alloc_y, load, reader, store, ret = loop_fixture_parts(original)
    x, z, y = (stmt.var for stmt in (alloc_x, alloc_z, alloc_y))
    alias = ir.Var("input_view", x.type, span)
    definitions = [alloc_x, alloc_z, alloc_y, ir.AssignStmt(alias, alloc_x.value, span)]
    index = ir.ScalarType(ir.DataType.INDEX)
    visits = ir.Var("visits", index, span)

    def ci(n):
        return ir.ConstInt(n, ir.DataType.INDEX, span)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    def loop(name, stop, *statements):
        return ir.ForStmt(
            ir.Var(name, index, span),
            ci(0),
            stop,
            ci(1),
            [],
            ir.ControlFlowBody(list(statements), [], span),
            [],
            span,
        )

    # The preheader writes x; the inner reader releases x. The later add
    # touches the same placed bytes only in the negative control.
    zero = ir.ConstFloat(0.0, ir.DataType.FP32, span)
    # Reading z also needs the later add to finish before the next abs
    # overwrites z. The original V→MTE2→V relay supplies that obligation.
    operand = {"input_alias": alias, "result_reuse": z}.get(constraint, y)
    inner = loop(
        "chunk", visits, load, reader, payload("buffer.abs", z, y), payload("buffer.add", y, operand, y)
    )
    # The final release also reaches the loop exit. An independent load
    # there would acquire a new prerequisite even on the last iteration.
    exit_loads = []
    if constraint == "exit_load":
        free_slot = ir.Var("free_slot", x.type, span)
        definitions.append(
            ir.AssignStmt(
                free_slot,
                ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), ci(192)], x.type, span),
                span,
            )
        )
        exit_loads.append(payload("buffer.load", *load.expr.args[:-1], free_slot))
    outer = loop(
        "group",
        ci(2),
        payload("buffer.full", zero, y),
        payload("buffer.full", zero, x),
        inner,
        *exit_loads,
        payload("buffer.store", y, *store.args[1:]),
    )
    program = ir.Function(
        "nested_slot_reuse",
        [*zip(original.params, original.param_directions, strict=True), visits],
        original.return_types,
        ir.SeqStmts([*definitions, outer, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    plans = programs(program, disjoint=bool(exit_loads))
    for n in (0, 1, 4):
        execution = check_execution(plans, {3: n}, tensor_bases=None if exit_loads else {2: 0})[-1]
        for group in range(2):
            entry = group * (3 + len(exit_loads) + 4 * n) + 1
            if n:
                assert (("payload", entry, "C"), ("payload", entry + 1, "I")) in execution.order
            for j in range(n - 1):
                load_index = entry + 1 + j * 4
                next_load = ("payload", load_index + 4, "I")
                assert (("payload", load_index + 1, "C"), next_load) in execution.order
                assert ((("payload", load_index + 3, "C"), next_load) in execution.order) == (
                    constraint != "none"
                )


def test_producer_capture_preserves_a_possible_gm_relay():
    function = producer_capture_loop(late_reader=False)
    plans = programs(function, disjoint=False)
    # Alias the output and input tensors so the store must finish before the
    # next load, even though the earlier vector reader has released its slot.
    execution = check_execution(plans, {3: True, 4: 4}, tensor_bases={2: 0})[-1]
    for i in range(3):
        assert (("payload", 4 * i + 3, "C"), ("payload", 4 * i + 4, "I")) in execution.order


def test_store_release_allows_next_input_load_to_overlap_an_independent_store():
    original = fixture()
    span = original.span
    alloc_x, alloc_z, _, load, _, store, ret = loop_fixture_parts(original)
    x, z = alloc_x.var, alloc_z.var
    _, offset, valid, out = store.args
    assert isinstance(out, ir.Var)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    def ci(value):
        return ir.ConstInt(value, ir.DataType.INDEX, span)

    loop = ir.ForStmt(
        ir.Var("i", ir.ScalarType(ir.DataType.INDEX), span),
        ci(0),
        ci(4),
        ci(1),
        [],
        ir.ControlFlowBody(
            [
                payload("buffer.full", ir.ConstFloat(7.0, ir.DataType.FP32, span), z),
                load,
                payload("buffer.store", x, offset, valid, out),
                payload("buffer.store", z, offset, valid, original.params[1]),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    function = ir.Function(
        "two_output_stores",
        [original.params[0], (original.params[1], ir.ParamDirection.Out), (out, ir.ParamDirection.Out)],
        original.return_types,
        ir.SeqStmts([alloc_x, alloc_z, loop, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    plans = programs(function, disjoint=True)
    first_store = plans[0]["sites"][2]
    assert first_store["pipe"] == ir.PipeType.MTE3 and first_store["post_destination"] == ir.PipeType.MTE2
    execution = check_execution(plans, {})[-1]
    for i in range(3):
        next_load = ("payload", 4 * i + 5, "I")
        assert (("payload", 4 * i + 2, "C"), next_load) in execution.order
        assert (("payload", 4 * i + 3, "C"), next_load) not in execution.order


def loop_entry_reader_fixture(revisit_reader=False, *, skip_first=False, preceding_store=False):
    source = fixture()
    alloc_x, alloc_z, alloc_y, load, read_x, store, ret = loop_fixture_parts(source)
    assert isinstance(load.expr, ir.Call)
    span = source.span
    idx = ir.ScalarType(ir.DataType.INDEX)
    iv, stop = (ir.Var(name, idx, span) for name in ("iv", "stop"))
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    one = ir.ConstInt(1, ir.DataType.INDEX, span)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    # A vector operation reads x before entry. Every visit overwrites x on
    # MTE2 and drains it to GM on MTE3; a later visit can reuse x only after
    # that store completes. The condition can reintroduce the vector reader.
    store_x = payload("buffer.store", alloc_x.var, *store.args[1:])
    statements: list[ir.Stmt] = [payload("buffer.load", *load.expr.args), store_x]
    if revisit_reader:
        alias = ir.Var("same_slot", alloc_x.var.type, span)
        definitions = [alloc_x, alloc_z, ir.AssignStmt(alias, alloc_x.value, span)]
        statements.append(
            ir.IfStmt(
                ir.Eq(iv, one, ir.DataType.BOOL, span),
                ir.ControlFlowBody([payload("buffer.abs", alias, alloc_z.var)], [], span),
                ir.ControlFlowBody(span),
                [],
                span,
            )
        )
    else:
        definitions = [alloc_x, alloc_z]
    body: ir.Stmt = ir.SeqStmts(statements, span)
    if skip_first:
        body = ir.IfStmt(
            ir.Gt(iv, zero, ir.DataType.BOOL, span),
            ir.ControlFlowBody([body], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )
    loop = ir.ForStmt(iv, zero, stop, one, [], ir.ControlFlowBody([body], [], span), [], span)
    prologue: list[ir.Stmt] = list(definitions)
    if preceding_store:
        _, offsets, valid, _ = store.args
        prologue.extend(
            [
                alloc_y,
                payload("buffer.load", source.params[0], offsets, valid, alloc_y.var),
                payload("buffer.store", alloc_y.var, offsets, valid, source.params[1]),
            ]
        )
    prologue.extend([load, read_x])
    return ir.Function(
        "loop_entry_reader",
        [
            source.params[0],
            (source.params[1], ir.ParamDirection.InOut),
            (source.params[2], ir.ParamDirection.InOut),
            stop,
        ],
        source.return_types,
        ir.SeqStmts([*prologue, loop, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("revisit_reader", [False, True])
def test_loop_entry_reader_and_backedge_have_distinct_release_obligations(revisit_reader):
    plans = programs(loop_entry_reader_fixture(revisit_reader), disjoint=True)
    for visits in (0, 1, 4):
        actual = check_execution(plans, {3: visits})[-1]
        if revisit_reader and visits > 2:
            # At i=1 V also reads the bytes through a different handle. The
            # i=2 load must respect that read as well as the previous store.
            assert (("payload", 6, "C"), ("payload", 7, "I")) in actual.order
        elif not revisit_reader:
            assert actual.trace.count(("acquire", ir.PipeType.V, ir.PipeType.MTE2)) == int(visits > 0)
            assert len(actual.publications) == 1 + int(visits > 0) + 2 * visits
            if visits:
                assert (("payload", 1, "C"), ("payload", 2, "I")) in actual.order
            for i in range(1, visits):
                assert (("payload", 2 * i + 1, "C"), ("payload", 2 * i + 2, "I")) in actual.order


def test_first_executed_use_can_be_later_than_the_first_loop_iteration():
    plans = programs(loop_entry_reader_fixture(skip_first=True), disjoint=True)
    for visits in (0, 1, 2, 4):
        actual = check_execution(plans, {3: visits})[-1]
        assert len(actual.payloads) == 2 + 2 * max(visits - 1, 0)
        if visits <= 1:
            assert ("acquire", ir.PipeType.V, ir.PipeType.MTE2) not in actual.trace
        else:
            assert (("payload", 1, "C"), ("payload", 2, "I")) in actual.order


def test_steady_wait_does_not_capture_independent_pre_loop_store():
    plans = programs(loop_entry_reader_fixture(preceding_store=True), disjoint=True)
    actual = check_execution(plans, {3: 4})[-1]
    # The pre-loop store reads y and writes a separate GM allocation. It can
    # overlap the first load into x. The stores of x inside the loop cannot
    # overlap the next overwrite of x.
    assert (("payload", 1, "C"), ("payload", 4, "I")) not in actual.order
    assert (("payload", 5, "C"), ("payload", 6, "I")) in actual.order


def _parent_capture_fixture(kind: str) -> ir.Function:
    original = fixture()
    alloc_x, alloc_z, alloc_y, load, read_x, store, ret = loop_fixture_parts(original)
    span, index = original.span, ir.DataType.INDEX
    count = ir.Var("count", ir.ScalarType(index), span)
    group = ir.Var("group", count.type, span)
    chunk = ir.Var("chunk", count.type, span)
    x, y = alloc_x.var, alloc_y.var

    def ci(value):
        return ir.ConstInt(value, index, span)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    child_load = payload("buffer.load", *load.expr.args)
    child_store = payload("buffer.store", x, *store.args[1:])
    tail = [payload("buffer.store", y, *store.args[1:])] if kind == "relay" else []
    child = ir.ForStmt(
        chunk,
        ci(0),
        count if kind == "empty" else ci(3),
        ci(1),
        [],
        ir.ControlFlowBody([child_load, child_store, *tail], [], span),
        [],
        span,
    )
    definitions = [alloc_x, alloc_z, alloc_y]
    fill_target = y
    if kind == "overlap":
        fill_target = ir.Var("x_alias", x.type, span)
        definitions.append(ir.AssignStmt(fill_target, alloc_x.value, span))
    fill = payload("buffer.full", ir.ConstFloat(0.0, ir.DataType.FP32, span), fill_target)
    active = ir.Ne(group, ci(1), ir.DataType.BOOL, span)
    work = ir.IfStmt(
        active, ir.ControlFlowBody([read_x, fill, child], [], span), ir.ControlFlowBody(span), [], span
    )
    outer = ir.ForStmt(
        group,
        ci(0),
        ci(3),
        ci(1),
        [],
        ir.ControlFlowBody([work], [], span),
        [],
        span,
    )
    return ir.Function(
        "parent_capture",
        [*zip(original.params, original.param_directions, strict=True), count],
        original.return_types,
        ir.SeqStmts([*definitions, load, outer, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("kind", ["disjoint", "overlap", "relay", "empty"])
def test_parent_capture_keeps_child_entry_consumption_and_original_debts(kind):
    function = _parent_capture_fixture(kind)
    program = ir.Program([function], "ParentCapture", function.span)
    with passes.PassContext(
        [], autosync_policy="conservative_prefix", autosync_disjoint_gm=True, enable_pypto_autosync=True
    ):
        logical = passes.optimize_sync()(passes.insert_sync()(program))
        selected = passes.realize_sync()(program)
        if kind == "relay":
            with pytest.raises(ValueError, match="same-pipe barrier mechanism"):
                passes.lower_sync()(logical)
            audit = testing.audit_ordinary_sync(program, function.name, bind_physical=True)
            winner = audit["attempts"][-1]
            assert winner["stage"] == "ready" and winner["logical"] is not None
            logical = passes.optimize_sync()(ir.Program([winner["logical"]], program.name, program.span))
    physical_owner = selected.get_function("parent_capture")
    assert physical_owner.attrs["pypto_autosync"]
    restored = ir.deserialize(ir.serialize(logical))
    assert isinstance(restored, ir.Program)
    if kind in ("disjoint", "overlap"):
        # This bare program can supply the declared ABI through the public
        # pipeline. The detached diagnostic has no invocation proof.
        with passes.PassContext([]), pytest.raises(ValueError, match="caller-proved GM separation"):
            passes.lower_sync()(restored)
        with pytest.raises(ValueError, match="caller-proved GM separation"):
            testing.lower_sync_schedule(restored.get_function(function.name), complete_invocation=True)
    with passes.PassContext([], autosync_disjoint_gm=True):
        baseline = testing.insert_conservative_prefixes(function)
        replay = passes.lower_sync()(restored).get_function(function.name)

    class CommandsAtCuts(ClosedCommands):
        def __init__(self, owner, count):
            super().__init__(owner, {3: count}, range(8))
            self.direction = []

        def physical(self, call):
            kwargs = call.kwargs
            if kwargs.get("src_pipe") == int(ir.PipeType.V) and kwargs.get("dst_pipe") == int(
                ir.PipeType.MTE2
            ):
                self.direction.append((call.op.name, len(self.payloads)))
            super().physical(call)

    for count in (0, 1, 3) if kind == "empty" else (0,):
        original, old, new, rebuilt = [
            CommandsAtCuts(f, count) for f in (function, baseline, physical_owner, replay)
        ]
        for state in (original, old, new, rebuilt):
            state.run()
        assert original.payloads == old.payloads == new.payloads == rebuilt.payloads
        assert new.direction == rebuilt.direction
        n = count if kind == "empty" else 3
        increment = 2 + n * (3 if kind == "relay" else 2)
        for i, (_, _, reads, writes) in enumerate(original.payloads):
            for j, (_, _, earlier_reads, earlier_writes) in enumerate(original.payloads[:i]):
                if earlier_writes & (reads | writes) or earlier_reads & writes:
                    assert (("payload", j, "C"), ("payload", i, "I")) in new.order
                    assert (("payload", j, "C"), ("payload", i, "I")) in rebuilt.order
        if not n:
            # A reciprocal ACK can precede read_x. The skipped child must
            # contribute no publication of its own.
            assert all(cut in (1, 1 + increment) for _, cut in new.direction)
            continue
        for start in (1, 1 + increment):
            fill, consumer = ("payload", start + 1, "C"), ("payload", start + 2, "I")
            assert new.reuses and rebuilt.reuses
            assert (("payload", start, "C"), consumer) in new.order
            assert (fill, consumer) in old.order
            assert ((fill, consumer) in new.order) == (kind != "disjoint")
            assert ((fill, consumer) in rebuilt.order) == (kind != "disjoint")
            set_cut = start + 1 if kind == "disjoint" else start + 2
            assert (opname("system.set_flag"), set_cut) in new.direction
            assert (opname("system.wait_flag"), start + 2) in new.direction


def _fanout_reader_fixture(mode):
    original = fixture()
    alloc_x, alloc_z, alloc_y, load, _, store, ret = loop_fixture_parts(original)
    span, index = original.span, ir.DataType.INDEX
    count, group = (ir.Var(name, ir.ScalarType(index), span) for name in ("count", "group"))
    x, z, y = (stmt.var for stmt in (alloc_x, alloc_z, alloc_y))
    norm, reduced = (ir.Var(name, x.type, span) for name in ("scale", "reduced"))

    def ci(value):
        return ir.ConstInt(value, index, span)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    def fill(tile, value=1.0):
        return payload("buffer.full", ir.ConstFloat(value, ir.DataType.FP32, span), tile)

    def loop(var, stop, *body):
        return ir.ForStmt(var, ci(0), stop, ci(1), [], ir.ControlFlowBody(list(body), [], span), [], span)

    def visit(name):
        return ir.Var(name, count.type, span)

    definitions = [alloc_x, alloc_z, alloc_y]
    for address, slot in zip((4096, 8192), (norm, reduced), strict=True):
        allocation = ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), ci(address)], x.type, span)
        definitions.append(ir.AssignStmt(slot, allocation, span))
    reduction = loop(
        visit("reduction"),
        ci(2),
        load,
        payload("buffer.abs", x, x),
        payload("buffer.abs", x, reduced),
        payload("buffer.add", norm, reduced, norm),
    )
    chunk = visit("chunk")
    late_reader = []
    if mode == "later-alias":
        alias = ir.Var("weight_alias", y.type, span)
        definitions.append(ir.AssignStmt(alias, alloc_y.value, span))
        participating = ir.Ne(chunk, ci(1), ir.DataType.BOOL, span)
        late_reader.append(
            ir.IfStmt(
                participating,
                ir.ControlFlowBody([payload("buffer.abs", alias, alias)], [], span),
                ir.ControlFlowBody(span),
                [],
                span,
            )
        )
    update = loop(
        chunk,
        count if mode == "skippable" else ci(3),
        payload("buffer.load", *load.expr.args),
        payload("buffer.load", *load.expr.args[:-1], y),
        payload("buffer.add", x, norm, x),
        payload("buffer.abs", x, z),
        payload("buffer.muls", y, ir.ConstFloat(2.0, ir.DataType.FP32, span), y),
        *late_reader,
        ir.EvalStmt(store, span),
    )
    active = ir.Ne(group, ci(1), ir.DataType.BOOL, span)
    work = ir.SeqStmts([fill(x if mode == "outer-alias" else norm), reduction, fill(norm, 2.0), update], span)
    outer = loop(
        group,
        ci(3),
        ir.IfStmt(active, ir.ControlFlowBody([work], [], span), ir.ControlFlowBody(span), [], span),
    )
    return ir.Function(
        "two_reader_loops",
        [*zip(original.params, original.param_directions, strict=True), count],
        original.return_types,
        ir.SeqStmts([*definitions, fill(norm, 0.0), outer, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("mode", ["disjoint", "later-alias", "outer-alias", "skippable"])
def test_fanout_reader_release_reuses_previous_loop_delivery(mode):
    original = _fanout_reader_fixture(mode)
    with passes.PassContext(
        [], autosync_policy="conservative_prefix", autosync_disjoint_gm=True, enable_pypto_autosync=True
    ):
        baseline = testing.lower_sync_schedule(
            testing.insert_conservative_prefixes(original), complete_invocation=True
        )["function"]
        logical = testing.insert_conservative_prefixes(original, refine=True)
        physical = testing.lower_sync_schedule(logical, complete_invocation=True)["function"]

    class Trace(ClosedCommands):
        def __init__(self, function, count):
            super().__init__(function, {3: count}, range(8))
            self.releases = []

        def physical(self, call):
            kwargs = call.kwargs
            if (
                call.op.name == opname("system.set_flag")
                and kwargs["src_pipe"] == int(ir.PipeType.V)
                and kwargs["dst_pipe"] == int(ir.PipeType.MTE2)
            ):
                self.releases.append(len(self.payloads))
            super().physical(call)

    for count in (0, 1, 3) if mode == "skippable" else (3,):
        old, new = Trace(baseline, count), Trace(physical, count)
        old.run()
        new.run()
        assert new.payloads == old.payloads
        assert new.reuses
        for i, (_, _, reads, writes) in enumerate(new.payloads):
            for j, (_, _, prior_reads, prior_writes) in enumerate(new.payloads[:i]):
                if prior_writes & (reads | writes) or prior_reads & writes:
                    assert (("payload", j, "C"), ("payload", i, "I")) in new.order
        tails = [i for i, (call, *_) in enumerate(new.calls) if call.op.name == opname("buffer.muls")]
        assert len(tails) == 2 * count
        if mode in ("disjoint", "outer-alias"):
            assert all(tail + 1 in new.releases for tail in tails)
            assert all(tail + 1 not in old.releases for tail in tails)
        if mode in ("disjoint", "outer-alias"):
            work_length = 10 + 6 * count
            for first_reduction_load in (2, 2 + work_length):
                assert (first_reduction_load in new.releases) == (mode == "outer-alias")
        if mode == "later-alias":
            assert all(tail + 1 not in new.releases for tail in tails)


def nested_loop_entry_fixture():
    source = fixture()
    alloc_x, alloc_z, _, load, read_x, store, ret = loop_fixture_parts(source)
    span = source.span
    idx = ir.ScalarType(ir.DataType.INDEX)
    row, col, tail, rows, visits = (
        ir.Var(name, idx, span) for name in ("row", "col", "tail", "rows", "visits")
    )
    zero, one, two, three = (ir.ConstInt(n, ir.DataType.INDEX, span) for n in range(4))

    # Only the second loop issues stores, but an earlier row's store can
    # still be reading x when the first loop starts overwriting it.
    reduce = ir.ForStmt(col, zero, visits, one, [], ir.ControlFlowBody([load, read_x], [], span), [], span)
    tail_load = ir.EvalStmt(load.expr, span)
    tail_store = ir.EvalStmt(
        ir.Call(ir.get_op("buffer.store"), [alloc_x.var, *store.args[1:]], ir.VoidType(), span),
        span,
    )
    write = ir.ForStmt(
        tail, zero, two, one, [], ir.ControlFlowBody([tail_load, tail_store], [], span), [], span
    )
    body = ir.IfStmt(
        ir.Lt(row, rows, ir.DataType.BOOL, span),
        ir.ControlFlowBody([reduce, write], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    outer = ir.ForStmt(row, zero, three, one, [], ir.ControlFlowBody([body], [], span), [], span)
    final_load = ir.EvalStmt(load.expr, span)
    return ir.Function(
        "nested_loop_entry",
        [source.params[0], source.params[1], (source.params[2], ir.ParamDirection.InOut), rows, visits],
        source.return_types,
        ir.SeqStmts([alloc_x, alloc_z, outer, final_load, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("disjoint", [False, True])
def test_nested_loop_delivers_idle_store_completion_at_entry(disjoint):
    plans = programs(nested_loop_entry_fixture(), disjoint)

    flag_ops = {ir.get_op("system.set_flag").name, ir.get_op("system.wait_flag").name}

    class FlagDirections(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.flags = []
            self.conditionals = 0

        def visit_if_stmt(self, op):
            self.conditionals += 1
            super().visit_if_stmt(op)

        def visit_call(self, op):
            if op.op.name in flag_ops:
                self.flags.append((ir.PipeType(op.kwargs["src_pipe"]), ir.PipeType(op.kwargs["dst_pipe"])))

    def find_reduction(stmt):
        if isinstance(stmt, ir.ForStmt):
            if stmt.loop_var.name_hint == "col":
                yield stmt
            yield from find_reduction(stmt.body.stmts)
        elif isinstance(stmt, ir.IfStmt):
            yield from find_reduction(stmt.then_body.stmts)
            if stmt.has_else():
                yield from find_reduction(stmt.else_body.stmts)
        elif isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                yield from find_reduction(child)

    (reduction,) = find_reduction(plans[-1].body)
    commands = FlagDirections()
    commands.visit_control_flow_body(reduction.body)
    # MTE3 delivers its prefix at entry and issues no payload here. The
    # physical loop needs neither the forward flag nor its return ACK.
    assert all(ir.PipeType.MTE3 not in direction for direction in commands.flags)
    # The two V/MTE2 services continue to establish each other's event reuse.
    # Guarding the first V wait would require a second V/MTE2 pair as an ACK.
    assert commands.conditionals == 0
    assert commands.flags.count((ir.PipeType.V, ir.PipeType.MTE2)) == 2
    assert commands.flags.count((ir.PipeType.MTE2, ir.PipeType.V)) == 2
    tensor_bases = None if disjoint else {2: 0}
    for rows, visits in product((0, 1, 3), (0, 1, 5)):
        execution = check_execution(plans, {3: rows, 4: visits}, tensor_bases=tensor_bases)[-1]
        per_row = 2 * visits + 4
        assert len(execution.payloads) == rows * per_row + 1
        # Consecutive row blocks and the final load must respect the final
        # store even when an inner loop or an outer arm executes zero trips.
        for after_store in range(per_row, len(execution.payloads), per_row):
            assert (("payload", after_store - 1, "C"), ("payload", after_store, "I")) in execution.order


def _paired_consumers(mode):
    original = fixture((0, 128, 32 if mode == "overlap" else 64))
    definitions = original.body.stmts[:3]
    load_a, first_abs, load_b, store, end = original.body.stmts[3:]
    span = original.span
    a, b = load_a.expr.args[3], load_b.expr.args[3]
    z = first_abs.expr.args[1]

    def unary(source, destination):
        return ir.EvalStmt(ir.Call(first_abs.expr.op, [source, destination], ir.VoidType(), span), span)

    def write(source):
        return ir.EvalStmt(ir.Call(store.expr.op, [source, *store.expr.args[1:]], ir.VoidType(), span), span)

    if mode in ("store", "native", "inline_store"):
        consumers = [unary(a, a)]
        if mode == "native":
            zero = ir.ConstInt(0, ir.DataType.INDEX, span)
            extract = ir.Call(ir.get_op("buffer.extract"), [b, zero, zero, z], ir.VoidType(), span)
            consumers.append(ir.EvalStmt(extract, span))
        elif mode == "inline_store":
            consumers.append(unary(b, z))
        consumers.extend([unary(b, b), write(a), write(b)])
    else:
        inputs = {
            "independent": [a, b],
            "swapped": [b, a],
            "shared": [b, b],
            "overlap": [a, b],
            "third": [a, a, b],
        }[mode]
        consumers = [unary(source, z) for source in inputs] + [store]
    return clone(original, body=ir.SeqStmts([*definitions, load_a, load_b, *consumers, end], span))


@pytest.mark.parametrize("overlap", [False, True])
def test_retained_prefix_supplies_only_first_guarded_overwrite(overlap):
    base = _paired_consumers("inline_store")
    span = base.span
    load_a, load_b, abs_a, abs_b_to_z, abs_b, _, _, ret = base.body.stmts[3:]

    def copy_payload(stmt):
        return ir.EvalStmt(stmt.expr, span)

    def ci(value):
        return ir.ConstInt(value, ir.DataType.INDEX, span)

    def body(*stmts):
        return ir.ControlFlowBody(list(stmts), [], span)

    index = ir.ScalarType(ir.DataType.INDEX)
    tiles, active, tile, visit = (ir.Var(n, index, span) for n in ("tiles", "active", "tile", "visit"))
    first_load = ir.IfStmt(
        ir.Lt(visit, active, ir.DataType.BOOL, span),
        body(copy_payload(load_a), copy_payload(abs_a)),
        body(),
        [],
        span,
    )
    repeated = ir.ForStmt(visit, ci(0), ci(4), ci(1), [], body(first_load), [], span)
    last = copy_payload(abs_a) if overlap else abs_b
    parent = ir.ForStmt(
        tile, ci(0), tiles, ci(1), [], body(load_a, load_b, abs_a, abs_b_to_z, last, repeated), [], span
    )
    function = ir.Function(
        "retained_reader",
        [*base.params, tiles, active],
        base.return_types,
        ir.SeqStmts([*base.body.stmts[:3], parent, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    _, lowered, fused, _ = compile_family(function)
    ir.assert_structural_equal(lowered, fused)
    for count, width in product((0, 1, 3), (-1, 0, 1, 3, 5)):
        execution = replay(function, fused, {len(base.params): count, len(base.params) + 1: width})
        visits = min(max(width, 0), 4)
        for block in range(count):
            first = block * (5 + 2 * visits) + 5
            if visits:
                assert (("payload", first - 3, "C"), ("payload", first, "I")) in execution.order
                assert ((("payload", first - 1, "C"), ("payload", first, "I")) in execution.order) == overlap
            for step in range(1, visits):
                cut = first + 2 * step
                assert (("payload", cut - 1, "C"), ("payload", cut, "I")) in execution.order


def _paired_pipeline(original, *, expect_binding_refusal=False):
    program = ir.Program([original], "PairedConsumerPrefixes", original.span)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
    ):
        staged = passes.insert_sync()(program)
        optimized = passes.optimize_sync()(staged)
        realized = passes.realize_sync()(program).get_function(original.name)
        assert realized.attrs["pypto_autosync"]
        if expect_binding_refusal:
            with pytest.raises(ValueError, match="same-pipe barrier mechanism"):
                passes.lower_sync()(optimized)
            assert "exact geometry physical binding" in realized.attrs["autosync_recovery"]
            report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
            winner = report["attempts"][-1]
            assert winner["stage"] == "ready" and winner["logical"] is not None
            replay = ir.Program([winner["logical"]], program.name, program.span)
            lowered = passes.lower_sync()(passes.optimize_sync()(replay)).get_function(original.name)
            return winner["logical"], [lowered, realized]
        lowered = passes.lower_sync()(optimized).get_function(original.name)
        return staged.get_function(original.name), [lowered, realized]


def _reaching_ranks(commands, source, consumers):
    payloads = [i for i, (_, pipe, *_rest) in enumerate(commands.payloads) if pipe == source]
    return [
        max(
            (
                rank
                for rank, producer in enumerate(payloads, start=1)
                if (("payload", producer, "C"), ("payload", consumer, "I")) in commands.order
            ),
            default=0,
        )
        for consumer in consumers
    ]


@pytest.mark.parametrize(
    "mode, source, consumers, ranks",
    [
        ("independent", ir.PipeType.MTE2, [2, 3], [1, 2]),
        ("swapped", ir.PipeType.MTE2, [2, 3], [2, 2]),
        ("shared", ir.PipeType.MTE2, [2, 3], [2, 2]),
        ("overlap", ir.PipeType.MTE2, [2, 3], [2, 2]),
        ("third", ir.PipeType.MTE2, [2, 3, 4], [1, 1, 2]),
        ("store", ir.PipeType.V, [4, 5], [1, 2]),
        # The first store reads only the first V result. The recovered
        # regional program lets it proceed before the native extract's result.
        ("native", ir.PipeType.V, [5, 6], [1, 3]),
        ("inline_store", ir.PipeType.V, [5, 6], [1, 3]),
    ],
)
def test_each_consumer_gets_its_own_required_prefix(mode, source, consumers, ranks):
    original = _paired_consumers(mode)
    if mode == "inline_store":
        with passes.PassContext([], autosync_disjoint_gm=False):
            analysis = testing.analyze_conservative_sync(original, automatic_children=True)
        assert len(analysis["children"]) == 1
    logical, candidates = _paired_pipeline(
        original, expect_binding_refusal=mode in ("overlap", "store", "native", "inline_store")
    )
    original_commands = ClosedCommands(original, {}, range(8))
    original_commands.run()
    for candidate in candidates:
        actual_logical, actual_physical = check_closed_commands(
            logical, candidate, {}, compare_commands=False
        )
        assert actual_physical.payloads == original_commands.payloads
        assert _reaching_ranks(actual_logical, source, consumers) == ranks
        assert _reaching_ranks(actual_physical, source, consumers) == ranks
        if mode in ("inline_store", "native"):
            assert _reaching_ranks(actual_logical, ir.PipeType.MTE2, [2, 3, 4]) == [1, 2, 2]
            assert _reaching_ranks(actual_physical, ir.PipeType.MTE2, [2, 3, 4]) == [1, 2, 2]


def test_removing_a_later_consumer_wait_fails_the_independent_byte_oracle():
    original = _paired_consumers("third")
    logical, _ = _paired_pipeline(original)

    class DropLateWait(ir.IRMutator):
        encounters = 0

        def visit_eval_stmt(self, stmt):
            call = stmt.expr
            if (
                isinstance(call, ir.Call)
                and call.op.name == opname("sync.wait")
                and call.args[0].type.pipe == ir.PipeType.MTE2
                and ir.PipeType(call.kwargs["dst_pipe"]) == ir.PipeType.V
            ):
                self.encounters += 1
                if self.encounters == 2:
                    return ir.SeqStmts([], stmt.span)
            return stmt

    editor = DropLateWait()
    damaged = editor.visit_function(logical)
    assert editor.encounters == 2
    with pytest.raises(AssertionError, match="unordered physical-byte conflict"):
        check_closed_commands(damaged, damaged, {})


@pytest.mark.parametrize("overlap", [False, True])
def test_parent_capture_for_inline_child(overlap):
    base = fixture()
    span = base.span
    allocations = base.body.stmts[:3]
    x, z, y = [allocation.var for allocation in allocations]
    load = base.body.stmts[3]
    index = ir.ScalarType(ir.DataType.INDEX)
    n, escaped = [ir.Var(name, index, span) for name in ("n", "escaped")]
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)

    def compute(src, dst):
        return ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [src, dst], ir.VoidType(), span), span)

    def fill(dst):
        value = ir.ConstFloat(1.0, ir.DataType.FP32, span)
        return ir.EvalStmt(ir.Call(ir.get_op("buffer.full"), [value, dst], ir.VoidType(), span), span)

    # Only the destination of the second fill differs between the two cases.
    guard = ir.IfStmt(
        ir.Gt(n, zero, ir.DataType.BOOL, span),
        ir.ControlFlowBody([fill(x)], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    definition = ir.AssignStmt(escaped, zero, span)
    body = ir.SeqStmts(
        [
            *allocations,
            guard,
            fill(x if overlap else z),
            definition,
            load,
            compute(x, y),
            compute(x, y),
            ir.EvalStmt(ir.Call(load.expr.op, list(load.expr.args), ir.VoidType(), span), span),
            ir.ReturnStmt([escaped], span),
        ],
        span,
    )
    original = ir.Function(
        "worker",
        [base.params[0], n],
        [index],
        body,
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([original], "ParentCapture", span)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        memory_planner=passes.MemoryPlanner.PYPTO,
    ):
        (child,) = testing.analyze_conservative_sync(original, automatic_children=True)["children"]
        assert child["entry_qualified"] and child["services"] == [(ir.PipeType.V, ir.PipeType.MTE2)]
        report = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
    winner = report["attempts"][-1]
    assert winner["stage"] == "ready"
    for count in (0, 1):
        _, commands = check_closed_commands(
            winner["logical"], report["function"], {1: count}, compare_commands=False
        )
        load_index = 1 + count
        before_load = ("payload", load_index, "I")
        if count:
            assert (("payload", 0, "C"), before_load) in commands.order
        assert ((("payload", load_index - 1, "C"), before_load) in commands.order) == overlap
    assert winner["candidate"] in (
        "exact finite Vec",
        "regional prefixes" if overlap else "consumer prefixes",
    )


def _inline_relay_with_later_destination_issue():
    template = fixture()
    span = template.span
    first_load, compute, second_load = template.body.stmts[3:6]
    x, z = compute.expr.args
    y = second_load.expr.args[3]
    local_type, index_type = x.type, ir.DataType.INDEX
    extra, outer = [ir.Var(name, local_type, span) for name in ("extra", "outer")]
    offset = ir.Var("offset", ir.ScalarType(index_type), span)

    def payload(op, args):
        return ir.EvalStmt(ir.Call(op, args, ir.VoidType(), span), span)

    def load(destination):
        return payload(second_load.expr.op, [*second_load.expr.args[:3], destination])

    def compute_to(source, destination):
        return payload(compute.expr.op, [source, destination])

    allocation = template.body.stmts[0].value.op
    definitions = [
        ir.AssignStmt(
            var,
            ir.Call(
                allocation, [ir.MakeTuple([], span), ir.ConstInt(address, index_type, span)], local_type, span
            ),
            span,
        )
        for var, address in [(extra, 256), (outer, 384)]
    ]
    body = ir.SeqStmts(
        [
            *template.body.stmts[:3],
            *definitions,
            first_load,
            compute,
            compute_to(x, z),
            load(x),
            load(y),
            load(extra),
            # This escaping pure definition ends the automatic inline window.
            ir.AssignStmt(offset, ir.ConstInt(0, index_type, span), span),
            compute_to(x, outer),
            compute_to(y, outer),
            ir.ReturnStmt([offset], span),
        ],
        span,
    )
    return ir.Function(
        "inline_relay",
        template.params[:2],
        [offset.type],
        body,
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def test_inline_capture_does_not_complete_a_later_destination_issue():
    original = _inline_relay_with_later_destination_issue()
    with passes.PassContext([], autosync_disjoint_gm=False):
        retained = testing.analyze_conservative_sync(original, automatic_children=True)["children"]
    assert len(retained) == 1
    final_child_load = retained[0]["entry_uses"][-1]
    assert final_child_load["pipe"] == ir.PipeType.MTE2
    # The child has already relayed its V work to MTE2. Its capture still
    # cannot complete the external V issue that happens after publication.
    assert final_child_load["acquired_mask"] & (1 << int(ir.PipeType.V))

    logical, candidates = _paired_pipeline(original)
    for candidate in candidates:
        expected, actual = check_closed_commands(logical, candidate, {}, compare_commands=False)
        for commands in (expected, actual):
            assert _reaching_ranks(commands, ir.PipeType.MTE2, [6, 7]) == [2, 3]
            assert (("payload", 6, "C"), ("payload", 7, "I")) in commands.order

    class DropOuterBarrier(ir.IRMutator):
        issue_count = 0
        removed = False

        def visit_eval_stmt(self, stmt):
            call = stmt.expr
            if isinstance(call, ir.Call) and call.op.name == opname("buffer.abs"):
                self.issue_count += 1
            if (
                self.issue_count == 3
                and isinstance(call, ir.Call)
                and call.op.name == opname("sync.wait")
                and call.args[0].type.pipe == ir.PipeType.V
                and ir.PipeType(call.kwargs["dst_pipe"]) == ir.PipeType.V
            ):
                self.removed = True
                return ir.SeqStmts([], stmt.span)
            return stmt

    editor = DropOuterBarrier()
    damaged = editor.visit_function(logical)
    assert editor.removed
    with pytest.raises(AssertionError, match="unordered physical-byte conflict"):
        check_closed_commands(damaged, damaged, {})


def _guarded_inline_entry_fixture(mode):
    base = fixture()
    span = base.span
    allocations = base.body.stmts[:3]
    x, z, y = [assignment.var for assignment in allocations]
    original_load = base.body.stmts[3].expr

    def ci(value):
        return ir.ConstInt(value, ir.DataType.INDEX, span)

    def load(dst):
        return ir.EvalStmt(
            ir.Call(original_load.op, [*original_load.args[:3], dst], ir.VoidType(), span), span
        )

    def fill(dst):
        value = ir.ConstFloat(1.0, ir.DataType.FP32, span)
        return ir.EvalStmt(ir.Call(ir.get_op("buffer.full"), [value, dst], ir.VoidType(), span), span)

    count = ir.Var("count", ir.ScalarType(ir.DataType.INDEX), span)
    visit = ir.Var("visit", count.type, span)
    active = ir.Ne(visit, ci(1), ir.DataType.BOOL, span)
    active_fill = ir.IfStmt(
        active, ir.ControlFlowBody([fill(x)], [], span), ir.ControlFlowBody(span), [], span
    )
    load_guard = ir.Gt(visit, ci(0), ir.DataType.BOOL, span) if mode == "separate-guard" else active
    active_load = ir.IfStmt(
        load_guard, ir.ControlFlowBody([load(x)], [], span), ir.ControlFlowBody(span), [], span
    )
    late_fill = ir.IfStmt(
        active,
        ir.ControlFlowBody([fill(y if mode == "overlap" else z)], [], span),
        ir.ControlFlowBody([fill(y)], [], span),
        [],
        span,
    )

    def abs_y():
        return ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [y, x], ir.VoidType(), span), span)

    # The trailing fill creates the next visit's outstanding V producer.
    loop = ir.ForStmt(
        visit,
        ci(0),
        count,
        ci(1),
        [],
        ir.ControlFlowBody(
            [
                active_fill,
                active_load,
                late_fill,
                load(y),
                abs_y(),
                abs_y(),
                load(y),
                fill(y),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    return ir.Function(
        "guarded_inline_entry",
        [base.params[0], count],
        [],
        ir.SeqStmts([*allocations, fill(y), loop, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("mode", ["disjoint", "overlap", "separate-guard"])
def test_inline_entry_uses_existing_handoff_only_on_covering_arm(mode):
    original = _guarded_inline_entry_fixture(mode)
    program = ir.Program([original], "GuardedInlineEntry", original.span)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        memory_planner=passes.MemoryPlanner.PYPTO,
    ):
        (child,) = testing.analyze_conservative_sync(original, automatic_children=True)["children"]
        assert child["entry_qualified"]
        assert child["services"] == [(ir.PipeType.V, ir.PipeType.MTE2)]
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
    winner = report["attempts"][-1]
    assert winner["stage"] == "ready"
    assert winner["candidate"] == ("consumer prefixes" if mode == "disjoint" else "regional prefixes")
    for count in range(4):
        before = ClosedCommands(original, {1: count}, range(8))
        before.run()
        _, commands = check_closed_commands(
            winner["logical"], report["function"], {1: count}, compare_commands=False
        )
        assert before.payloads == commands.payloads
        at = 1
        for visit in range(count):
            active = visit != 1
            load_active = visit > 0 if mode == "separate-guard" else active
            first_load = at + int(active)
            late_fill = first_load + int(load_active)
            consumer = late_fill + 1
            # The previous iteration's fill of the consumer slot has to
            # complete even when the late fill in this visit can overlap.
            assert (("payload", at - 1, "C"), ("payload", consumer, "I")) in commands.order
            if active and load_active:
                assert (("payload", at - 1, "C"), ("payload", first_load, "I")) in commands.order
            assert ((("payload", late_fill, "C"), ("payload", consumer, "I")) in commands.order) == (
                mode != "disjoint" or not active
            )
            at = consumer + 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
