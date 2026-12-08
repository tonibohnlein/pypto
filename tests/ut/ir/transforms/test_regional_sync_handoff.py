# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check completion and consuming event lifetimes across retained child loops."""

import pytest
import torch
from pypto import ir, passes, testing

from .sync_closed_command_oracle import ClosedCommands, check_closed_commands, opname
from .sync_matmul_oracle import sequence_stmts
from .test_autosync_switch import clone
from .test_closed_prefix_sync import Services, ci
from .test_tilelang_gemm_sync import (
    MultiSlotClosedCommands,
    aic_function,
    jit_tilelang_gate_up_seq_gemm,
    lower_jit,
    specialize_launch_bounds,
)
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


@pytest.mark.parametrize(
    "mode",
    [
        "concrete",
        "unknown_guard",
        "reuse",
        "nested",
        "nested_reuse",
        "nested_iv_guard",
        "budget",
        "opaque_sibling",
    ],
)
def test_retained_region_handoff_preserves_selected_payload_order(mode):
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    *allocations, load, _, compute, _, store, terminal = sequence_stmts(original.body)
    source, consumer, output = ir.PipeType.MTE2, ir.PipeType.V, ir.PipeType.MTE3
    set_flag = ir.get_op("system.set_flag").name
    wait_flag = ir.get_op("system.wait_flag").name
    barrier = ir.get_op("system.bar_v").name
    services = Services()

    def region(name, payload):
        return ir.ForStmt(
            ir.Var(name, ir.ScalarType(ir.DataType.INDEX), span),
            ci(0),
            ci(1),
            ci(1),
            [],
            ir.ControlFlowBody([payload], [], span),
            [],
            span,
            attrs={"pypto.closed_sync_child": 1, "pypto.closed_sync_child_first_visit": True},
        )

    first, second = region("produce", load), region("consume", compute)
    reuse = mode in ("reuse", "nested_reuse")
    nested = mode.startswith("nested")
    successor = [
        *services.closed(consumer, consumer),
        *services.closed(source, consumer),
        second,
        *(services.closed(source, consumer) if reuse else []),
        *services.closed(consumer, output),
        store,
    ]
    parameters = list(zip(original.params, original.param_directions, strict=True))
    if nested:
        # Each enclosing loop executes zero or one visit. The producer runs
        # for two worker residues; the consumer runs only for the first.
        worker = ir.Var("worker", ir.ScalarType(ir.DataType.INDEX), span)
        parameters.append((worker, ir.ParamDirection.In))
        iv = ir.Var("work_item", worker.type, span)
        if mode == "nested_iv_guard":
            # On one legal visit the source publishes a second event. The
            # trip bound alone cannot prove the reverse relay redundant.
            repeat = ir.IfStmt(
                ir.Eq(iv, ci(1), ir.DataType.BOOL, span),
                ir.ControlFlowBody(services.closed(source, consumer), [], span),
                ir.ControlFlowBody(span),
                [],
                span,
            )
            successor.append(repeat)

        def optional_work(binder, stop, body):
            return ir.ForStmt(
                binder,
                ir.FloorMod(worker, ci(3), ir.DataType.INDEX, span),
                ci(stop),
                ci(3),
                [],
                ir.ControlFlowBody(body, [], span),
                [],
                span,
            )

        # Offset 1 must also reach the conditional republication above.
        # Use the same two active residues in that control.
        first = optional_work(ir.Var("producer_work", worker.type, span), 2, [first])
        successor = [optional_work(iv, 2 if mode == "nested_iv_guard" else 1, successor)]
    statements = [*allocations, first, *successor]
    if mode == "budget":
        later_compute = ir.EvalStmt(
            ir.Call(compute.expr.op, compute.expr.args, compute.expr.type, span), span
        )
        statements.extend(services.closed(output, consumer))
        for _ in range(33):
            statements.extend(services.closed(consumer, consumer))
        statements.append(region("over_budget", later_compute))
    if mode in ("unknown_guard", "opaque_sibling"):
        coordinate = ir.Var("caller_coordinate", ir.ScalarType(ir.DataType.INDEX), span)
        parameters.append((coordinate, ir.ParamDirection.In))
        # A proof must not use x < x+1 as an identity without a bound on x.
        successor = ir.Add(coordinate, ci(1), ir.DataType.INDEX, span)
        guard = ir.Lt(coordinate, successor, ir.DataType.BOOL, span)
        if mode == "opaque_sibling":
            # This sibling carries a scalar out through a control join. The
            # physical proof cannot model it, but can audit safe preceding work.
            result = ir.Var("sibling_result", coordinate.type, span)
            statements.append(
                ir.IfStmt(
                    guard,
                    ir.ControlFlowBody([], [ci(0)], span),
                    ir.ControlFlowBody([], [ci(1)], span),
                    [result],
                    span,
                )
            )
        else:
            statements.append(ir.IfStmt(guard, ir.ControlFlowBody(span), ir.ControlFlowBody(span), [], span))
    logical = ir.Function(
        original.name,
        parameters,
        original.return_types,
        ir.SeqStmts([*statements, terminal], span),
        span,
        type=original.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=original.ir_stage,
    )
    program = ir.Program([logical], "RetainedRegionHandoff", span)
    with passes.PassContext([], autosync_policy="conservative_prefix"):
        baseline = testing.lower_sync_schedule(logical)["function"]
        physical = next(iter(passes.lower_sync()(program).functions.values()))
    assert physical.attrs["pypto_autosync"] is True

    def successor_body(function):
        body = list(sequence_stmts(function.body))
        if nested:
            outer = next(stmt for stmt in reversed(body) if isinstance(stmt, ir.ForStmt))
            return list(sequence_stmts(outer.body.stmts))
        return body

    def handoff(function):
        body = successor_body(function)
        loops = [i for i, stmt in enumerate(body) if isinstance(stmt, ir.ForStmt)]
        first, last = (-1, loops[0]) if nested else loops[:2]
        commands = []
        for stmt in body[first + 1 : last]:
            assert isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call)
            commands.append(stmt.expr)
        return commands

    baseline_handoff = [call.op.name for call in handoff(baseline)]
    optimized_handoff = handoff(physical)
    assert baseline_handoff == [barrier, set_flag, wait_flag, set_flag, wait_flag]
    optimized_names = [call.op.name for call in optimized_handoff]
    if mode == "nested_iv_guard":
        # The unresolved arm can republish, so the reverse pair remains.
        # The independent, empty vector barrier can still be removed.
        assert optimized_names == baseline_handoff[1:]
    elif mode == "opaque_sibling":
        # Dropping the reverse wait would change the bank state at the
        # unsupported sibling. The empty vector barrier has no such effect.
        assert optimized_names == baseline_handoff[1:]
    elif reuse:
        # Both publications use the same MTE2→V bank. The reverse relay
        # conveys consumption of the first wait to the second publication.
        forward_ids = [
            call.kwargs["event_id"]
            for stmt in successor_body(physical)
            if isinstance(stmt, ir.EvalStmt)
            and isinstance(call := stmt.expr, ir.Call)
            and call.op.name == set_flag
            and call.kwargs["src_pipe"] == int(source)
            and call.kwargs["dst_pipe"] == int(consumer)
        ]
        assert len(forward_ids) == 2 and forward_ids[0] == forward_ids[1]
        assert optimized_names == baseline_handoff[1:]
    else:
        # The empty V barrier and reverse relay convey no completion to an
        # issued payload. MTE2→V is the only path from the load to the consume.
        assert optimized_names == [set_flag, wait_flag]
        assert all(
            call.kwargs["src_pipe"] == int(source) and call.kwargs["dst_pipe"] == int(consumer)
            for call in optimized_handoff
        )
    if mode == "budget":

        def oversized_tail(function):
            statements = sequence_stmts(function.body)
            child = next(
                i
                for i, stmt in enumerate(statements)
                if isinstance(stmt, ir.ForStmt) and stmt.loop_var.name_hint == "over_budget"
            )
            return [stmt.expr.op.name for stmt in statements[child - 33 : child]]

        assert oversized_tail(baseline) == oversized_tail(physical) == [barrier] * 33
    inputs = (
        [{len(parameters) - 1: n} for n in (-1, 0, 1, 2, 3)]
        if nested or mode in ("unknown_guard", "opaque_sibling")
        else [{}]
    )
    for params in inputs:
        check_closed_commands(baseline, physical, params, compare_commands=False)


@pytest.mark.parametrize("skip_alternate", [False, True])
def test_one_retained_child_distinguishes_cold_and_recurring_entries(skip_alternate):
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    *allocations, load, _, compute, _, store, terminal = sequence_stmts(original.body)
    source, consumer, output = ir.PipeType.MTE2, ir.PipeType.V, ir.PipeType.MTE3
    index = ir.ScalarType(ir.DataType.INDEX)
    worker, visit, inner = (ir.Var(name, index, span) for name in ("worker", "visit", "inner"))
    # The dynamic bound admits zero visits and far more than a finite replay
    # budget. The producer/consumer handoff still reaches a fixed point.
    stop = ir.FloorMod(worker, ci(2**30), ir.DataType.INDEX, span)
    child = ir.ForStmt(
        inner,
        ci(0),
        ci(1),
        ci(1),
        [],
        ir.ControlFlowBody([load], [], span),
        [],
        span,
        attrs={"pypto.closed_sync_child": 1},
    )
    services = Services()
    body = [
        *services.closed(consumer, consumer),
        *services.closed(output, source),
        child,
        *services.closed(source, consumer),
        compute,
        *services.closed(consumer, output),
        store,
    ]
    if skip_alternate:
        parity = ir.FloorMod(visit, ci(2), ir.DataType.INDEX, span)
        active = ir.Eq(parity, ci(0), ir.DataType.BOOL, span)
        body = [ir.IfStmt(active, ir.ControlFlowBody(body, [], span), ir.ControlFlowBody(span), [], span)]
    outer = ir.ForStmt(visit, ci(0), stop, ci(1), [], ir.ControlFlowBody(body, [], span), [], span)
    parameters = [
        *zip(original.params, original.param_directions, strict=True),
        (worker, ir.ParamDirection.In),
    ]
    logical = ir.Function(
        original.name,
        parameters,
        original.return_types,
        ir.SeqStmts([*allocations, outer, terminal], span),
        span,
        type=original.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=original.ir_stage,
    )
    with passes.PassContext([], autosync_policy="conservative_prefix"):
        baseline = testing.lower_sync_schedule(logical)["function"]
        program = ir.Program([logical], "RepeatedRetainedHandoff", span)
        physical = next(iter(passes.lower_sync()(program).functions.values()))

    assert physical.attrs["pypto_autosync"] is True

    def entry(function):
        outer = next(stmt for stmt in sequence_stmts(function.body) if isinstance(stmt, ir.ForStmt))
        statements = sequence_stmts(outer.body.stmts)
        if skip_alternate:
            statements = sequence_stmts(statements[0].then_body.stmts)
        return statements[: next(i for i, stmt in enumerate(statements) if isinstance(stmt, ir.ForStmt))]

    original_entry = entry(baseline)
    set_flag = ir.get_op("system.set_flag").name
    wait_flag = ir.get_op("system.wait_flag").name
    assert [stmt.expr.op.name for stmt in original_entry] == [
        ir.get_op("system.bar_v").name,
        set_flag,
        wait_flag,
        set_flag,
        wait_flag,
    ]
    (recurring,) = entry(physical)
    assert isinstance(recurring, ir.IfStmt)
    assert isinstance(recurring.condition, ir.Ne)
    recurring_calls = [stmt.expr for stmt in sequence_stmts(recurring.then_body.stmts)]
    assert [call.op.name for call in recurring_calls] == [set_flag, wait_flag]
    assert all(
        call.kwargs["src_pipe"] == int(output) and call.kwargs["dst_pipe"] == int(source)
        for call in recurring_calls
    )
    for visits in (0, 1, 2, 5):
        before, after = check_closed_commands(
            baseline, physical, {len(parameters) - 1: visits}, compare_commands=False
        )
        executed = (visits + 1) // 2 if skip_alternate else visits
        assert len(before.publications) - len(after.publications) == executed + min(1, executed)
        assert bool(after.reuses) == (executed > 1)


@pytest.mark.parametrize("invariant", [True, False])
def test_guarded_exit_relay_at_repeated_child_entry(invariant):
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    *allocations, load, _, compute, _, store, terminal = sequence_stmts(original.body)
    source, consumer, output = ir.PipeType.MTE2, ir.PipeType.V, ir.PipeType.MTE3
    index = ir.ScalarType(ir.DataType.INDEX)
    visits, active, visit, inner = (ir.Var(n, index, span) for n in ("visits", "active", "visit", "inner"))
    condition = ir.Gt(active if invariant else visit, ci(0), ir.DataType.BOOL, span)
    services = Services()
    child = ir.ForStmt(
        inner,
        ci(0),
        ci(1),
        ci(1),
        [],
        ir.ControlFlowBody([load], [], span),
        [],
        span,
        attrs={"pypto.closed_sync_child": 1},
    )
    # When the exit relay runs, the next load already observes the store.
    # Otherwise the recurring entry must still release the same local bytes.
    body = [
        *services.closed(output, source),
        child,
        *services.closed(source, consumer),
        compute,
        *services.closed(consumer, output),
        store,
        ir.IfStmt(
            condition,
            ir.ControlFlowBody(services.closed(output, source), [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        ),
    ]
    stop = ir.FloorMod(visits, ci(1024), ir.DataType.INDEX, span)
    loop = ir.ForStmt(visit, ci(0), stop, ci(1), [], ir.ControlFlowBody(body, [], span), [], span)
    params = list(zip(original.params, original.param_directions, strict=True))
    logical = ir.Function(
        original.name,
        [*params, (visits, ir.ParamDirection.In), (active, ir.ParamDirection.In)],
        original.return_types,
        ir.SeqStmts([*allocations, loop, terminal], span),
        span,
        type=original.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=original.ir_stage,
    )
    with passes.PassContext([], autosync_policy="conservative_prefix"):
        baseline = testing.lower_sync_schedule(logical)["function"]
        physical = next(
            iter(passes.lower_sync()(ir.Program([logical], "ExitRelay", span)).functions.values())
        )
    assert physical.attrs["pypto_autosync"]
    for count in (0, 1, 4):
        for taken in (0, 1):
            before, after = check_closed_commands(
                baseline, physical, {len(params): count, len(params) + 1: taken}, compare_commands=False
            )
            savings = len(before.publications) - len(after.publications)
            # The old entry also contained a reverse ACK eliminated on every visit.
            recurring_omissions = max(0, count - 1) if invariant and taken else 0
            assert savings == count + min(1, count) + recurring_omissions


def test_unknown_inner_stride_cannot_inherit_outer_first_visit():
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    *allocations, load, _, compute, _, store, terminal = sequence_stmts(original.body)
    index = ir.ScalarType(ir.DataType.INDEX)
    outer, inner, stride, iv = (ir.Var(name, index, span) for name in ("outer", "inner", "stride", "child"))
    source, consumer, output = ir.PipeType.MTE2, ir.PipeType.V, ir.PipeType.MTE3
    services = Services()

    def sequence(*statements):
        return ir.ControlFlowBody(statements, [], span)

    child = ir.ForStmt(
        iv,
        ci(0),
        ci(1),
        ci(1),
        [],
        sequence(load),
        [],
        span,
        attrs={"pypto.closed_sync_child": 1},
    )
    work = sequence(
        *services.closed(output, source),
        child,
        *services.closed(source, consumer),
        compute,
        *services.closed(consumer, output),
        store,
    )
    nested = ir.ForStmt(inner, ci(0), ci(2), stride, [], work, [], span)
    body = ir.ForStmt(outer, ci(0), ci(2), ci(1), [], sequence(nested), [], span)
    logical = ir.Function(
        original.name,
        [*zip(original.params, original.param_directions, strict=True), (stride, ir.ParamDirection.In)],
        original.return_types,
        ir.SeqStmts([*allocations, body, terminal], span),
        span,
        type=original.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=original.ir_stage,
    )
    with passes.PassContext([], autosync_policy="conservative_prefix"):
        baseline = testing.lower_sync_schedule(logical)["function"]
        physical = passes.lower_sync()(ir.Program([logical], logical.name, span))[logical.name]
    for step in (1, 2):
        check_closed_commands(baseline, physical, {3: step}, compare_commands=False)


def test_gate_up_entries_retain_distinct_storage_obligations():
    shapes = [(256, 1024), (1024, 512), (1024, 512), (256, 512), (256, 512)]
    original = aic_function(
        lower_jit(jit_tilelang_gate_up_seq_gemm, [(shape, torch.float16) for shape in shapes])
    )
    # Within one task, the up initialization overwrites the accumulator
    # read by the gate store. Automatic discovery can keep both in one window.
    worker = specialize_launch_bounds(original, block_idx=0, block_num=8)
    with passes.PassContext([], autosync_policy="conservative_prefix"):
        result = testing.analyze_conservative_sync(worker, automatic_children=True)
    (window,) = [attempt["mathematics"] for attempt in result["child_attempts"] if attempt["child"]]
    regions = window.describe()["regions"]

    def first_visits(operation):
        return [
            (region, 0, site)
            for region, body in enumerate(regions)
            for site, payload in enumerate(body["sites"])
            if payload["original"].op.name == opname(operation)
        ]

    gate_store, _ = first_visits("buffer.store")
    _, up_init = first_visits("buffer.matmul")
    assert window.precedes(gate_store, True, up_init, False)

    # Request the original children separately to exercise the parent handoff.
    # Disjoint GM inputs let the first up load proceed while the store is live.
    task = next(stmt for stmt in sequence_stmts(worker.body) if isinstance(stmt, ir.ForStmt))
    gate, up = [stmt for stmt in sequence_stmts(task.body.stmts) if isinstance(stmt, ir.ForStmt)]
    program = ir.Program([worker], worker.name, worker.span)
    with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=True):
        children = passes.prepare_eventful_sync_children(worker, [gate, up])
        logical = passes.insert_sync(eventful_children=children)(program)
        assert logical[worker.name].attrs["autosync_retained_child_count"] == 2
        physical = passes.lower_sync()(passes.optimize_sync()(ir.deserialize(ir.serialize(logical))))
    replay = MultiSlotClosedCommands(physical[worker.name], {}, range(8), {i: i << 21 for i in range(5)})
    order = replay.run()
    gate_store, _ = [i for i, (call, *_) in enumerate(replay.calls) if call.op.name == opname("buffer.store")]
    _, up_init = [i for i, (call, *_) in enumerate(replay.calls) if call.op.name == opname("buffer.matmul")]
    up_load = gate_store + 1
    assert replay.calls[up_load][0].op.name == opname("buffer.load")
    assert replay.payloads[gate_store][2] & replay.payloads[up_init][3]
    assert (("payload", gate_store, "C"), ("payload", up_init, "I")) in order
    assert (("payload", gate_store, "C"), ("payload", up_load, "I")) not in order


@pytest.mark.parametrize("visits", [3, 16384])
def test_child_exit_keeps_last_readers_of_independent_slots(visits):
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    *allocations, load_zero, load_one, compute, _, store, terminal = sequence_stmts(original.body)
    slot_one = load_one.expr.args[3]
    read_one = ir.EvalStmt(
        ir.Call(store.expr.op, [slot_one, *store.expr.args[1:]], store.expr.type, span), span
    )

    def repeat(name, count, *statements):
        iv = ir.Var(name, ir.ScalarType(ir.DataType.INDEX), span)
        return ir.ForStmt(
            iv,
            ci(0),
            ci(count),
            ci(1),
            [],
            ir.ControlFlowBody(statements, [], span),
            [],
            span,
        )

    def fresh(stmt):
        return ir.EvalStmt(ir.Call(stmt.expr.op, stmt.expr.args, stmt.expr.type, span), span)

    # The first child reads two different physical slots on different
    # queues. Its repeated exit must not smear either reader onto the other
    # slot. The middle child's different slot can be skipped.
    child = repeat("two_slots", visits, load_zero, load_one, compute, read_one)
    alternative = ir.Var("execute_middle", ir.ScalarType(ir.DataType.BOOL), span)
    temp = compute.expr.args[-1]
    separate = ir.EvalStmt(
        ir.Call(load_zero.expr.op, [*load_zero.expr.args[:-1], temp], load_zero.expr.type, span), span
    )
    middle = ir.IfStmt(
        alternative,
        ir.ControlFlowBody([repeat("optional", 2, separate)], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    overwrite_zero, overwrite_one = fresh(load_zero), fresh(load_one)
    function = ir.Function(
        original.name,
        [*zip(original.params, original.param_directions, strict=True), (alternative, ir.ParamDirection.In)],
        original.return_types,
        ir.SeqStmts([*allocations, child, middle, overwrite_zero, overwrite_one, terminal], span),
        span,
        type=original.func_type,
        ir_stage=original.ir_stage,
    )
    options = {
        "autosync_policy": "conservative_prefix",
        "autosync_disjoint_gm": True,
    }
    with passes.PassContext([], **options):
        evidence = testing.analyze_conservative_sync(function, automatic_children=True)
    entry = next(entry for entry in evidence["children"] if entry["scope"] == child)
    assert entry["entry_qualified"]
    assert len(entry["entry_uses"]) == 4
    assert not entry["may_skip"]
    readers = {
        (item["pipe"], item["domain"])
        for item in entry["exit_effects"]
        if item["space"] == "Vec" and not item["write"]
    }
    assert {pipe for pipe, _ in readers} == {ir.PipeType.V, ir.PipeType.MTE3}
    assert len({domain for _, domain in readers}) == 2
    epilogue = evidence["sites"][-2:]
    assert ir.PipeType.V in epilogue[0]["required_source_pipes"]
    assert ir.PipeType.MTE3 not in epilogue[0]["required_source_pipes"]
    assert ir.PipeType.MTE3 in epilogue[1]["required_source_pipes"]
    assert ir.PipeType.V not in epilogue[1]["required_source_pipes"]

    if visits <= 32:
        with passes.PassContext([], **options):
            candidate = ir.Program([function], function.name, span)
            logical = passes.optimize_sync()(passes.insert_sync()(candidate))
            report = testing.audit_ordinary_sync(candidate, function.name, bind_physical=True)
        with passes.PassContext([], **options):
            physical = passes.lower_sync()(ir.deserialize(ir.serialize(logical)))
        assert report["attempts"][-1]["candidate"] == "regional prefixes"
        assert report["attempts"][-1]["stage"] == "ready"
        assert logical[function.name].attrs["autosync_retained_child_count"] == 2
        assert physical[function.name].attrs["autosync_retained_child_count"] == 2
        for execute in (False, True):
            _, commands = check_closed_commands(
                logical[function.name],
                physical[function.name],
                {3: execute},
                tensor_bases={0: 0, 1: 1 << 20, 2: 2 << 20},
                compare_commands=False,
                hardware_source=function,
            )
            assert len(commands.payloads) == 4 * visits + 2 * execute + 2
            last_pair = 4 * visits - 2
            overwrites = len(commands.payloads) - 2
            for slot in range(2):
                reader_to_overwrite = (
                    ("payload", last_pair + slot, "C"),
                    ("payload", overwrites + slot, "I"),
                )
                assert reader_to_overwrite in commands.order


def test_same_retained_child_protects_either_predecessor_reader():
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    *allocations, load, independent_load, compute, _, store, terminal = sequence_stmts(original.body)
    slot = load.expr.args[3]
    store = ir.EvalStmt(ir.Call(store.expr.op, [slot, *store.expr.args[1:]], store.expr.type, span), span)
    mode = ir.Var("use_vector_reader", ir.ScalarType(ir.DataType.BOOL), span)
    predecessor = ir.IfStmt(
        mode,
        ir.ControlFlowBody([compute], [], span),
        ir.ControlFlowBody([store], [], span),
        [],
        span,
    )
    iv = ir.Var("retained", ir.ScalarType(ir.DataType.INDEX), span)
    reload = ir.EvalStmt(ir.Call(load.expr.op, load.expr.args, load.expr.type, span), span)
    child = ir.ForStmt(
        iv,
        ci(0),
        ci(2),
        ci(1),
        [],
        ir.ControlFlowBody([reload], [], span),
        [],
        span,
    )
    params = [*zip(original.params, original.param_directions, strict=True), (mode, ir.ParamDirection.In)]
    function = ir.Function(
        original.name,
        params,
        original.return_types,
        ir.SeqStmts([*allocations, load, predecessor, child, terminal], span),
        span,
        type=original.func_type,
        ir_stage=original.ir_stage,
    )
    options = {"autosync_policy": "conservative_prefix", "autosync_disjoint_gm": True}
    with passes.PassContext([], **options):
        evidence = testing.analyze_conservative_sync(function, automatic_children=True)
        candidate = ir.Program([function], function.name, span)
        logical = passes.optimize_sync()(passes.insert_sync()(candidate))
        report = testing.audit_ordinary_sync(candidate, function.name, bind_physical=True)
    entry = next(entry for entry in evidence["children"] if entry["scope"] == child)
    assert entry["entry_qualified"]
    (issue,) = entry["entry_uses"]
    # The join carries either reader into the same physical overwrite.
    required = (1 << int(ir.PipeType.V)) | (1 << int(ir.PipeType.MTE3))
    assert issue["pending_mask"] & required == required
    with passes.PassContext([], **options):
        physical = passes.lower_sync()(ir.deserialize(ir.serialize(logical)))
    assert report["attempts"][-1]["candidate"] == "regional prefixes"
    assert report["attempts"][-1]["stage"] == "ready"
    assert logical[function.name].attrs["autosync_retained_child_count"] == 1
    assert physical[function.name].attrs["autosync_retained_child_count"] == 1
    for use_vector in (False, True):
        _, commands = check_closed_commands(
            logical[function.name],
            physical[function.name],
            {len(params) - 1: use_vector},
            tensor_bases={0: 0, 1: 1 << 20, 2: 2 << 20},
            compare_commands=False,
            hardware_source=function,
        )
        assert commands.payloads[1][1] == (ir.PipeType.V if use_vector else ir.PipeType.MTE3)
        assert (("payload", 1, "C"), ("payload", 2, "I")) in commands.order

    owner = logical[function.name]
    statements = sequence_stmts(owner.body)
    (retained,) = (stmt for stmt in statements if isinstance(stmt, ir.ForStmt))
    body = retained.body.stmts.stmts
    (exported,) = retained.body.yield_values
    assert isinstance(body[-1], ir.AssignStmt) and body[-1].var is exported
    # The next visit's wait still refers to the first load's prefix. A barrier
    # there would also complete this independent later load.
    revised_loop = ir.ForStmt(
        retained.loop_var,
        retained.start,
        retained.stop,
        retained.step,
        retained.iter_args,
        retained.body.append_stmt(independent_load),
        retained.return_vars,
        retained.span,
        kind=retained.kind,
        attrs=retained.attrs,
        hardware_loop_policy=retained.hardware_loop_policy,
    )
    revised_body = ir.SeqStmts([revised_loop if stmt is retained else stmt for stmt in statements], span)
    edited = ir.Program([clone(owner, body=revised_body)], logical.name, span)
    edited = ir.deserialize(ir.serialize(edited))
    with passes.PassContext([], **options):
        with pytest.raises(ValueError, match="Retained MTE2 barrier would complete a later issue"):
            passes.lower_sync()(edited)


def test_ack_removal_precedes_payload_handoff_reduction():
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    *allocations, load, _, compute, _, _, terminal = sequence_stmts(original.body)
    source, destination = ir.PipeType.MTE2, ir.PipeType.V
    index = ir.ScalarType(ir.DataType.INDEX)
    services = Services()

    def loop(name, body, retained=False):
        attrs = (
            {"pypto.closed_sync_child": 1, "pypto.closed_sync_child_first_visit": True} if retained else {}
        )
        return ir.ForStmt(
            ir.Var(name, index, span),
            ci(0),
            ci(1),
            ci(1),
            [],
            ir.ControlFlowBody(body, [], span),
            [],
            span,
            attrs=attrs,
        )

    one_shot = loop("one_shot", services.closed(source, destination)[:2])
    overwrite = ir.EvalStmt(ir.Call(load.expr.op, load.expr.args, load.expr.type, span), span)
    child = loop("child_overwrite", [overwrite], retained=True)
    logical = ir.Function(
        original.name,
        list(zip(original.params, original.param_directions, strict=True)),
        original.return_types,
        ir.SeqStmts(
            [
                *allocations,
                load,
                *services.closed(source, destination)[:2],
                compute,
                one_shot,
                *services.closed(destination, source)[:2],
                child,
                terminal,
            ],
            span,
        ),
        span,
        type=original.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=original.ir_stage,
    )
    baseline = testing.lower_sync_schedule(logical)
    candidate = testing.lower_sync_schedule(logical, complete_invocation=True)
    assert candidate["physical_cases"][0]["closed_prefix_removed_ack_pairs"] == 1
    assert baseline["set_sites"] - candidate["set_sites"] == 1
    # The original handoff must still deliver the vector reader before the
    # child overwrites its bytes. It could only have been elided by relying
    # on the synthetic ACK that was removed from the preceding one-shot loop.
    check_closed_commands(
        baseline["function"], candidate["function"], {}, compare_commands=False, hardware_source=logical
    )

    class RemoveHandoff(ir.IRMutator):
        def __init__(self, function):
            super().__init__()
            statements = sequence_stmts(function.body)
            one_shot_index = next(i for i, stmt in enumerate(statements) if isinstance(stmt, ir.ForStmt))
            self.handoff = statements[one_shot_index + 1 : one_shot_index + 3]
            assert all(
                stmt.expr.kwargs["src_pipe"] == int(destination)
                and stmt.expr.kwargs["dst_pipe"] == int(source)
                for stmt in self.handoff
            )

        def visit_eval_stmt(self, stmt):
            return ir.SeqStmts([], span) if stmt in self.handoff else stmt

    # With the ACK still present, removing the handoff keeps the prefix.
    without_handoff = RemoveHandoff(baseline["function"]).visit_function(baseline["function"])
    check_closed_commands(
        baseline["function"], without_handoff, {}, compare_commands=False, hardware_source=logical
    )
    # Removing both drops the required read-before-overwrite edge.
    illegal = RemoveHandoff(candidate["function"]).visit_function(candidate["function"])
    with pytest.raises(AssertionError, match="changed actual-token event order"):
        check_closed_commands(
            baseline["function"], illegal, {}, compare_commands=False, hardware_source=logical
        )


@pytest.mark.parametrize("same_bound", [True, False])
def test_ack_reuse_requires_matching_predicates_on_each_visit(same_bound):
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    index = ir.ScalarType(ir.DataType.INDEX)
    left, right, visit = (ir.Var(name, index, span) for name in ("left", "right", "visit"))
    source, target = ir.PipeType.V, ir.PipeType.MTE2
    services = Services()

    def arm(condition, src, dst):
        return ir.IfStmt(
            condition,
            ir.ControlFlowBody(services.closed(src, dst)[:2], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )

    forward = arm(ir.Gt(left, ci(0), ir.DataType.BOOL, span), source, target)
    reverse = arm(ir.Lt(ci(0), left if same_bound else right, ir.DataType.BOOL, span), target, source)
    loop = ir.ForStmt(
        visit, ci(0), ci(3), ci(1), [], ir.ControlFlowBody([forward, reverse], [], span), [], span
    )
    logical = ir.Function(
        "guarded_bank_reuse",
        [left, right],
        [],
        ir.SeqStmts([loop, ir.ReturnStmt([], span)], span),
        span,
        type=original.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=original.ir_stage,
    )
    result = testing.lower_sync_schedule(logical, eligible_ids=[0, 1, 2], complete_invocation=True)
    for first, second in ((0, 0), (1, 0), (0, 1), (1, 1)):
        _, executed = check_closed_commands(
            logical, result["function"], {0: first, 1: second}, [0, 1, 2], compare_commands=False
        )
        if first and same_bound:
            assert len(executed.publications) == 6
        elif first and not second:
            # A forward publication in every visit still needs its own
            # reverse acknowledgment when the independently guarded relay skips.
            assert len(executed.publications) == 6


@pytest.mark.parametrize(
    ("trips", "second", "palette", "removed", "reassigned"),
    [
        (1, True, [0, 1], 2, True),
        (1, True, [0], 1, False),
        (2, True, [0, 1], 1, True),
        (2, True, [0], 0, False),
        (2, False, [0, 1], 0, False),
    ],
    ids=["spare-id", "one-id", "recurrent-two-sites", "recurrent-one-id", "self-recurrence"],
)
def test_ack_removal_compares_directional_bank_realizations(trips, second, palette, removed, reassigned):
    original = vec_fixture(operation="buffer.abs")
    span = original.span
    *allocations, load, _, compute, _, _, terminal = sequence_stmts(original.body)
    source, consumer = ir.PipeType.MTE2, ir.PipeType.V
    index = ir.ScalarType(ir.DataType.INDEX)
    enabled = ir.Var("enabled", ir.ScalarType(ir.DataType.BOOL), span)
    services = Services()
    first = services.closed(source, consumer)[:2]
    next_pair = services.closed(source, consumer)[:2] if second else []
    loop = ir.ForStmt(
        ir.Var("i", index, span),
        ci(0),
        ci(trips),
        ci(1),
        [],
        ir.ControlFlowBody(
            [*first, compute, *services.closed(consumer, consumer), *next_pair],
            [],
            span,
        ),
        [],
        span,
    )
    branch = ir.IfStmt(enabled, ir.ControlFlowBody([loop], [], span), ir.ControlFlowBody(span), [], span)
    logical = ir.Function(
        "shared_forward_bank",
        [*zip(original.params, original.param_directions, strict=True), (enabled, ir.ParamDirection.In)],
        original.return_types,
        ir.SeqStmts([*allocations, load, branch, terminal], span),
        span,
        type=original.func_type,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=original.ir_stage,
    )
    arguments = {len(original.params): True}
    baseline = testing.lower_sync_schedule(logical, eligible_ids=palette)
    result = testing.lower_sync_schedule(logical, eligible_ids=palette, complete_invocation=True)
    (case,) = result["physical_cases"]
    assert case["closed_prefix_removed_ack_pairs"] == removed
    assignments = case["allocation_attempts"]
    assert any(row["status"] == "closed_prefix_rearm_alternative" for row in assignments) == reassigned
    _, physical = check_closed_commands(
        logical, result["function"], arguments, palette, compare_commands=False
    )
    assert physical.ids[source, consumer] == ({0, 1} if reassigned else {0})
    assert (
        len(physical.publications) == len(physical.acquisitions) == (baseline["set_sites"] - removed) * trips
    )
    assert physical.barriers == trips
    _, skipped = check_closed_commands(
        logical, result["function"], {len(original.params): False}, palette, compare_commands=False
    )
    assert not skipped.publications

    if not reassigned:
        return

    # With the old IDs, deleting the first ACK leaves an unproved wait-to-set
    # edge before the second original forward publication.
    physical_branch = next(
        stmt for stmt in sequence_stmts(baseline["function"].body) if isinstance(stmt, ir.IfStmt)
    )
    (physical_loop,) = sequence_stmts(physical_branch.then_body.stmts)
    reverse = [
        stmt
        for stmt in sequence_stmts(physical_loop.body.stmts)
        if isinstance(stmt, ir.EvalStmt)
        and stmt.expr.op.name in (opname("system.set_flag"), opname("system.wait_flag"))
        and stmt.expr.kwargs["src_pipe"] == int(consumer)
    ][:2]
    assert len(reverse) == 2

    class RemoveRequiredAck(ir.IRMutator):
        def visit_eval_stmt(self, stmt):
            return ir.SeqStmts([], span) if stmt in reverse else stmt

    illegal = RemoveRequiredAck().visit_function(baseline["function"])
    with pytest.raises(AssertionError, match="consumption does not precede republication"):
        ClosedCommands(illegal, arguments, palette).run()

    # The staged public token path and direct realization should agree.
    program = ir.deserialize(ir.serialize(ir.Program([logical], "DirectionalAlternative", span)))
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        staged = passes.lower_sync()(program)[logical.name]
    check_closed_commands(result["function"], staged, arguments, compare_commands=True)


def test_ack_removal_does_not_rebind_to_reserved_scalar_vector_id():
    span = ir.Span.unknown()
    source, destination = ir.PipeType.S, ir.PipeType.V
    services = Services()
    calls = [*services.closed(source, destination)[:2], *services.closed(source, destination)[:2]]
    loop = ir.ForStmt(
        ir.Var("i", ir.ScalarType(ir.DataType.INDEX), span),
        ci(0),
        ci(1),
        ci(1),
        [],
        ir.ControlFlowBody(calls, [], span),
        [],
        span,
    )
    logical = ir.Function(
        "reserved_scalar_bank",
        [],
        [],
        ir.SeqStmts([loop, ir.ReturnStmt([], span)], span),
        span,
        type=ir.FunctionType.AIV,
        attrs={"autosync_analysis_policy": "conservative_prefix"},
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    # ID7 exists in hardware but is reserved in both scalar/vector directions.
    result = testing.lower_sync_schedule(logical, eligible_ids=[0, 7], complete_invocation=True)
    (case,) = result["physical_cases"]
    assert case["closed_prefix_removed_ack_pairs"] == 1
    assert not case["allocation_attempts"]
    _, physical = check_closed_commands(logical, result["function"], {}, [0], compare_commands=False)
    assert physical.ids[source, destination] == {0}
