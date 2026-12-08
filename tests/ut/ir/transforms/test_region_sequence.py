# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay adjacent compact loops and a finite, independently guarded Vec epilogue."""

from itertools import combinations, product

import pytest
from pypto import codegen, ir, passes, testing
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas

from .qualify_captured_child_commands import EventOrder
from .sync_closed_command_oracle import ClosedCommands, opname
from .sync_control_metrics import statements
from .test_autosync_switch import clone
from .test_compact_sync_analysis import placed_tile

pytestmark = pytest.mark.usefixtures("ascend_backend")


def sequence_fixture(trips=65, *, write_source=False, consume_scalar=False):
    span = ir.Span.unknown()
    index, fp32 = ir.DataType.INDEX, ir.DataType.FP32

    def number(n):
        return ir.ConstInt(n, index, span)

    def coords(*values):
        return ir.MakeTuple([number(v) for v in values], span)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    def read(name, buffer):
        result = ir.Var(name, ir.ScalarType(fp32), span)
        call = ir.Call(ir.get_op("buffer.read"), [buffer, coords(0, 0)], result.type, span)
        return ir.AssignStmt(result, call, span)

    wide_type = ir.BufferType([1, 16], fp32, ir.MemorySpace.Vec)
    narrow_type = ir.BufferType([1, 8], fp32, ir.MemorySpace.Vec)
    wide, alloc_wide = placed_tile("wide", wide_type, 0, span)
    high, alloc_high = placed_tile("high", narrow_type, 32, span)
    side, alloc_side = placed_tile("side", narrow_type, 64, span)
    source = ir.Var("source", ir.TensorType([1, 16], fp32), span)
    enabled = ir.Var("enabled", ir.ScalarType(index), span)
    visit = ir.Var("visit", ir.ScalarType(index), span)
    fill = ir.ConstFloat(1.0, fp32, span)
    loop = ir.ForStmt(
        visit,
        number(0),
        number(trips),
        number(1),
        [],
        ir.ControlFlowBody(
            [
                payload("buffer.load", source, coords(0, 0), coords(1, 16), wide),
                payload("buffer.full", fill, side),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    first, second = read("first", wide), read("second", high)
    if write_source:
        last = payload("buffer.store", side, coords(0, 0), coords(1, 8), source)
    elif consume_scalar:
        # The read and fill touch disjoint bytes. The scalar SSA operand is
        # the only dependency from the first read to this fill.
        last = payload("buffer.full", first.var, side)
    else:
        last = payload("buffer.full", fill, high)
    epilogue = ir.IfStmt(
        ir.Gt(enabled, number(0), ir.DataType.BOOL, span),
        ir.ControlFlowBody([first, second, last], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    worker = ir.Function(
        "worker",
        [(source, ir.ParamDirection.InOut if write_source else ir.ParamDirection.In), enabled],
        [],
        ir.SeqStmts([alloc_wide, alloc_high, alloc_side, loop, epilogue, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([worker], "RegionSequence", span)


def sequence_store_fixture():
    # Both payloads survive native lowering: the guarded GM result reads
    # the high half of the last compact-loop fill through a distinct view.
    original = sequence_fixture(write_source=True).get_function("worker")
    span = original.span
    allocations = list(original.body.stmts[:3])
    wide, high = (a.var for a in allocations[:2])
    loop, guard, terminal = original.body.stmts[3:]
    fill = loop.body.stmts.stmts[1].expr
    write = ir.EvalStmt(ir.Call(fill.op, [fill.args[0], wide], fill.type, span), span)
    repeated = ir.ForStmt(
        loop.loop_var,
        loop.start,
        loop.stop,
        loop.step,
        [],
        ir.ControlFlowBody([write], [], span),
        [],
        span,
    )
    store = guard.then_body.stmts.stmts[-1].expr
    publish = ir.EvalStmt(ir.Call(store.op, [high, *store.args[1:]], store.type, span), span)
    tail = ir.IfStmt(
        guard.condition, ir.ControlFlowBody([publish], [], span), ir.ControlFlowBody(span), [], span
    )
    owner = clone(original, body=ir.SeqStmts([*allocations, repeated, tail, terminal], span))
    return ir.Program([owner], "RegionStoreSequence", span)


def compact_siblings_fixture(*, late_target=False):
    owner = sequence_fixture().get_function("worker")
    span = owner.span
    index = ir.DataType.INDEX
    allocations = list(owner.body.stmts[:3])
    _, high, side = (assignment.var for assignment in allocations)
    first, guard, terminal = owner.body.stmts[3:]
    fill = first.body.stmts.stmts[1].expr
    disjoint, allocation = placed_tile("disjoint", side.type, 96, span)

    def make_sibling(name, destinations, count):
        writes = [
            ir.EvalStmt(ir.Call(fill.op, [fill.args[0], destination], fill.type, span), span)
            for destination in destinations
        ]
        return ir.ForStmt(
            ir.Var(name, ir.ScalarType(index), span),
            ir.ConstInt(0, index, span),
            ir.ConstInt(count, index, span),
            ir.ConstInt(1, index, span),
            [],
            ir.ControlFlowBody(writes, [], span),
            [],
            span,
        )

    middle = make_sibling("middle", [disjoint], 3)
    last = make_sibling("last", [side, high] if late_target else [high], 4)
    tail = ir.IfStmt(
        guard.condition,
        ir.ControlFlowBody(guard.then_body.stmts.stmts[:2], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    owner = clone(
        owner, body=ir.SeqStmts([*allocations, allocation, first, middle, last, tail, terminal], span)
    )
    return ir.Program([owner], "IndependentCompactSiblings", span)


def _execute(function, enabled):
    memory = {("gm", byte): float(byte // 4) for byte in range(64)}
    # buffer.full writes 1.0 throughout the disjoint side tile on every visit.
    memory.update({(ir.MemorySpace.Vec, byte): 1.0 for byte in range(64, 96)})
    trace = ClosedCommands(function, {1: enabled}, range(8), scalar_memory=memory)
    trace.max_loop_visits = 65
    trace.execute(function.body, dict(trace.env))
    assert not trace.live, "unconsumed flag at sequence exit"
    order = EventOrder(trace.vertices, trace.edges)
    assert all(pair in order for pair in trace.reuses), "consumption does not precede republication"
    return trace, order


def _required_order(trace):
    # The original execution records pipe issue/completion, scalar native
    # order and actual scalar uses. Enumerate every physical-byte conflict
    # independently of the two providers' cells, demands and selected cuts.
    edges = set(trace.edges)
    for a, b in combinations(range(len(trace.payloads)), 2):
        _, _, reads_a, writes_a = trace.payloads[a]
        _, _, reads_b, writes_b = trace.payloads[b]
        if writes_a & (reads_b | writes_b) or reads_a & writes_b:
            edges.add((("payload", a, "C"), ("payload", b, "I")))
    return EventOrder(trace.vertices, edges)


def _without_load_to_scalar(function):
    flags = {opname("system.set_flag"), opname("system.wait_flag")}
    crossing = int(ir.PipeType.MTE2), int(ir.PipeType.S)

    class RemoveHandoff(ir.IRMutator):
        def visit_eval_stmt(self, op):
            call = op.expr
            if isinstance(call, ir.Call) and call.op.name in flags:
                if (call.kwargs["src_pipe"], call.kwargs["dst_pipe"]) == crossing:
                    return ir.SeqStmts([], op.span)
            return super().visit_eval_stmt(op)

    return RemoveHandoff().visit_function(function)


def _check_sequence_receipt(mathematics, trips):
    assert mathematics["providers"] == ("compact", "finite_vec")
    cases = sorted(mathematics["cases"], key=lambda case: case["predicate_mask"])
    assert [case["finite_occurrences"] for case in cases] == [0, 3]
    last_load, last_fill = 2 * trips - 2, 2 * trips - 1
    vec = ir.MemorySpace.Vec
    for case, high_writer in zip(cases, [last_load, 2 * trips + 2], strict=True):
        expected = {
            (vec, 0, 4): (0, last_load),
            (vec, 4, 32): (0, last_load),
            (vec, 32, 36): (0, high_writer),
            (vec, 36, 64): (0, high_writer),
            (vec, 64, 96): (1, last_fill),
        }
        assert mathematics["partition_cells"] == len(case["cells"]) == len(expected)
        assert {
            cell["interval"]: (cell["first_writer"], cell["last_writer"]) for cell in case["cells"]
        } == expected


def test_sequence_preserves_payloads_and_complete_event_order_on_both_activations():
    program = sequence_fixture()
    original = program.get_function("worker")
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        loop, epilogue = original.body.stmts[3:5]
        load, side_fill = loop.body.stmts.stmts[:2]
        events = [
            (load, [(loop, 64)], True),
            (side_fill, [(loop, 64)], True),
            (epilogue.then_body.stmts.stmts[0], [], False),
            (load, [(loop, 65)], False),
            (load, [(loop, None)], True),
        ]
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True, region_events=events)
        selected = audit["attempts"][-1]
        assert (selected["candidate"], selected["stage"]) == ("regional sequence", "ready"), audit["attempts"]
        _check_sequence_receipt(selected["mathematics"], 65)
        cases = sorted(selected["mathematics"]["cases"], key=lambda case: case["predicate_mask"])
        skipped, taken = (case["order"] for case in cases)
        assert skipped[2] == "absent" and taken[2] == "ordered"
        assert taken[len(events) + 2] == "unordered"
        assert taken[:5] == ["ordered", "unordered", "ordered", "absent", "unavailable"]
        logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        owner = logical.get_function("worker")
        assert owner.attrs["autosync_region_providers"] == "compact,finite_vec"
        staged = passes.lower_sync()(passes.optimize_sync()(logical)).get_function("worker")
        fused = passes.realize_sync()(program).get_function("worker")
        assert staged.attrs["pypto_autosync"] and fused.attrs["pypto_autosync"]

    for enabled in (0, 1):
        baseline, _ = _execute(original, enabled)
        assert len(baseline.payloads) == 130 + 3 * enabled
        required = _required_order(baseline)
        vertices = [v for v in baseline.vertices if v[0] == "payload"]
        for candidate in (owner, audit["function"], staged, fused):
            trace, actual = _execute(candidate, enabled)
            assert trace.descriptors == baseline.descriptors
            assert trace.payloads == baseline.payloads
            if candidate is owner:
                assert trace.trace.count(("acquire", ir.PipeType.MTE2, ir.PipeType.S)) == enabled
            for pair in product(vertices, repeat=2):
                assert (pair in actual) == (pair in required), pair

        if enabled:
            load, first, second, overwrite = 128, 130, 131, 132
            assert baseline.payloads[first][2].isdisjoint(baseline.payloads[second][2])
            assert baseline.payloads[second][2] < baseline.payloads[overwrite][3] < baseline.payloads[load][3]
            # Delivery to the first scalar read also orders the load with
            # the second read on different bytes through native S order.
            assert (("payload", first, "C"), ("payload", second, "I")) in required
            mutant, broken = _execute(_without_load_to_scalar(staged), enabled)
            assert mutant.payloads == baseline.payloads
            witness = (("payload", load, "C"), ("payload", first, "I"))
            assert witness in required and witness not in broken


def test_three_compact_siblings_reach_finite_tail_without_ordering_disjoint_middle():
    program = compact_siblings_fixture()
    owner = program.get_function("worker")
    first, middle, last, tail = owner.body.stmts[4:8]
    load = first.body.stmts.stmts[0]
    middle_fill = middle.body.stmts.stmts[0]
    high_fill = last.body.stmts.stmts[0]
    high_read = tail.then_body.stmts.stmts[1]
    events = [
        (load, [(first, 64)], True),
        (middle_fill, [(middle, 0)], False),
        (high_fill, [(last, 0)], False),
        (high_fill, [(last, 3)], True),
        (high_read, [], False),
        (load, [(middle, 0)], True),
    ]
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True, region_events=events)
        attempt = audit["attempts"][-1]
        assert (attempt["candidate"], attempt["stage"]) == ("regional sequence", "ready"), audit["attempts"]
        for case in attempt["mathematics"]["cases"]:
            order = case["order"]
            assert order[:3] == ["ordered", "unordered", "ordered"]
            assert order[3 * len(events) + 4] == ("ordered" if case["predicate_mask"] else "absent")
            assert order[5] == "unavailable"
            assert case["finite_occurrences"] == 2 * bool(case["predicate_mask"])
        logical = passes.insert_sync()(program)
        cuts = logical.get_function("worker").body.stmts
        assert (
            sum(isinstance(cut, ir.ForStmt) and "pypto.closed_sync_child" in cut.attrs for cut in cuts) == 3
        )
        staged = passes.lower_sync()(passes.optimize_sync()(ir.deserialize(ir.serialize(logical))))
        fused = passes.realize_sync()(program)

    for enabled in (0, 1):
        original, _ = _execute(owner, enabled)
        required = _required_order(original)
        vertices = [v for v in original.vertices if v[0] == "payload"]
        for candidate in (audit["function"], staged.get_function("worker"), fused.get_function("worker")):
            assert candidate.attrs["pypto_autosync"]
            actual, order = _execute(candidate, enabled)
            assert actual.descriptors == original.descriptors
            assert actual.payloads == original.payloads
            assert all((pair in order) == (pair in required) for pair in product(vertices, repeat=2))


def test_compact_sibling_entry_refusal_preserves_exact_demands():
    program = compact_siblings_fixture(late_target=True)
    owner = program.get_function("worker")
    first, _, last = owner.body.stmts[4:7]
    load = first.body.stmts.stmts[0]
    disjoint, overwrite = last.body.stmts.stmts
    events = [(load, [(first, 64)], True), (disjoint, [(last, 0)], False), (overwrite, [(last, 0)], False)]
    baseline, _ = _execute(owner, 0)
    required = _required_order(baseline)
    # The entry service would order the load with both first-visit fills,
    # although only the second shares bytes with the load.
    assert (("payload", 128, "C"), ("payload", 133, "I")) not in required
    assert (("payload", 128, "C"), ("payload", 134, "I")) in required
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True, region_events=events)
    selected = next(row for row in audit["attempts"] if row["candidate"] == "regional sequence")
    assert selected["stage"] == "logical export"
    assert "entry prefix adds ordering" in selected["reason"]
    for case in selected["mathematics"]["cases"]:
        assert case["finite_occurrences"] == 2 * bool(case["predicate_mask"])
        assert case["order"][:3] == ["ordered", "unordered", "ordered"]


def test_sequence_orders_a_live_guarded_output_store(tmp_path):
    program = sequence_store_fixture()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        report = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
    assert report["attempts"][-1]["candidate"] == "regional sequence", report["attempts"]
    for enabled in (0, 1):
        original, _ = _execute(program.get_function("worker"), enabled)
        actual, order = _execute(report["function"], enabled)
        assert original.payloads == actual.payloads
        assert len(original.payloads) == 65 + enabled
        required = _required_order(original)
        vertices = [v for v in original.vertices if v[0] == "payload"]
        assert all(((a, b) in order) == ((a, b) in required) for a, b in product(vertices, repeat=2))
        if enabled:
            assert (("payload", 64, "C"), ("payload", 65, "I")) in order

    if find_ptoas_binary() is not None:
        source, cpp = tmp_path / "sequence.pto", tmp_path / "sequence.cpp"
        owner = ir.Program([report["function"]], program.name, program.span)
        source.write_text(codegen.PTOCodegen().generate(owner, emit_tile_addr=True, emit_source_loc=False))
        _run_ptoas(
            str(source), str(cpp), ["--enable-insert-sync=false", "--pto-level=level3", "--pto-arch=a2"]
        )
        native = cpp.read_text()
        assert (
            native.index("TEXPANDS(") < native.index("wait_flag(PIPE_V, PIPE_MTE3,") < native.index("TSTORE(")
        )


def test_sequence_keeps_a_compact_loop_beyond_whole_finite_scalar_scan_limit():
    program = sequence_fixture(1025)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker")
    selected = audit["attempts"][-1]
    assert (selected["candidate"], selected["stage"]) == ("regional sequence", "ready"), audit["attempts"]
    _check_sequence_receipt(selected["mathematics"], 1025)
    logical = audit["function"]
    assert logical.attrs["autosync_region_providers"] == "compact,finite_vec"
    body = list(statements(logical.body))
    loops = [stmt for stmt in body if isinstance(stmt, ir.ForStmt)]
    assert any(isinstance(loop.stop, ir.ConstInt) and loop.stop.value == 1025 for loop in loops)
    payloads = [
        stmt.expr for stmt in body if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call)
    ]
    assert sum(call.op.name == opname("buffer.load") for call in payloads) == 1


def test_sequence_refuses_a_gm_write_after_projecting_compact_gm_reads():
    program = sequence_fixture(write_source=True)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
    attempt = next(row for row in audit["attempts"] if row["candidate"] == "regional sequence")
    assert "common GM partition" in attempt["reason"], attempt
    assert attempt["stage"] != "ready"
    if audit["function"] is not None and audit["function"].attrs.get("pypto_autosync"):
        original, _ = _execute(program.get_function("worker"), 1)
        actual, order = _execute(audit["function"], 1)
        assert actual.payloads == original.payloads
        assert (("payload", 128, "C"), ("payload", 132, "I")) in order


def test_sequence_refuses_an_unrepresented_scalar_use_across_disjoint_bytes():
    program = sequence_fixture(consume_scalar=True)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker")
    attempt = next(row for row in audit["attempts"] if row["candidate"] == "regional sequence")
    assert attempt["stage"] != "ready"
    assert "scalar-use prerequisite" in attempt["reason"], attempt


def test_both_groupings_with_real_compact_finite_and_conservative_providers():
    program = sequence_fixture(3)
    owner = program.get_function("worker")
    span = owner.span
    allocations = list(owner.body.stmts[:3])
    wide, _, side = (stmt.var for stmt in allocations)
    loop, epilogue, terminal = owner.body.stmts[3:]
    read = epilogue.then_body.stmts.stmts[0].value
    fill = loop.body.stmts.stmts[1].expr
    c_read = ir.AssignStmt(
        ir.Var("side_value", read.type, span),
        ir.Call(read.op, [side, read.args[1]], read.type, span),
        span,
    )
    c_write = ir.EvalStmt(ir.Call(fill.op, [fill.args[0], wide], fill.type, span), span)
    third = [c_read, c_write]
    c_owner = clone(owner, body=ir.SeqStmts([*allocations, *third, terminal], span))
    whole = clone(owner, body=ir.SeqStmts([*allocations, loop, epilogue, *third, terminal], span))
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker")
        attempt = next(row for row in audit["attempts"] if row["candidate"] == "regional sequence")
        assert attempt["stage"] == "ready"
        cases = attempt["mathematics"]["cases"]
        activation, taken = next((i, case) for i, case in enumerate(cases) if case["predicate_mask"])
        selectors = []
        for cell in taken["cells"]:
            space, begin, end = cell["interval"]
            boundary = testing.query_placed_region_bytes(c_owner, None, space, begin, end - begin, True)[
                "structured"
            ]
            assert boundary["quality"] in ("exact", "enclosure")
            ports = []
            for field, first in (("first_conflicts", True), ("outstanding", False)):
                for port in boundary[field]:
                    cut = next(i for i, op in enumerate(third) if op.same_as(port["cut"]))
                    ports.append((cut, port["write"], first))
            selectors.append(ports)
        # No order between these two different pipes is supplied by the closed
        # child. Only the explicit per-pipe native issue/completion order is known.
        left, right = testing.check_regional_groupings(
            program, "worker", activation, [ir.PipeType.S, ir.PipeType.V], selectors, set()
        )
    baseline, _ = _execute(whole, 1)
    order = _required_order(baseline)
    events = [("payload", i, e) for i in range(len(baseline.payloads)) for e in ("I", "C")]
    expected = [a == b or (a, b) in order for a, b in product(events, repeat=2)]
    assert left == right == expected
    # A's last fill must complete before C reads side, even though B only
    # touches wide and high. Unknown cross-pipe order in C cannot remove it.
    assert (("payload", 5, "C"), ("payload", 9, "I")) in order


def _repeated_guarded_tail(nested, *, independent=False):
    program = sequence_fixture()
    owner = program.get_function("worker")
    span = owner.span
    allocations = list(owner.body.stmts[:3])
    prefix, guard, terminal = owner.body.stmts[3:]
    index = ir.DataType.INDEX

    def repeat(name, start, step, count, body):
        return ir.ForStmt(
            ir.Var(name, ir.ScalarType(index), span),
            ir.ConstInt(start, index, span),
            ir.ConstInt(start + step * count, index, span),
            ir.ConstInt(step, index, span),
            [],
            ir.ControlFlowBody(body, [], span),
            [],
            span,
        )

    cuts = list(guard.then_body.stmts.stmts)
    if independent:
        first, second, overwrite = cuts
        fill = prefix.body.stmts.stmts[1].expr
        result, allocation = placed_tile("independent", allocations[2].var.type, 96, span)
        allocations.append(allocation)
        side = ir.EvalStmt(ir.Call(fill.op, [fill.args[0], result], fill.type, span), span)
        cuts = [overwrite, first, second, side]
    else:
        load, original_fill = prefix.body.stmts.stmts
        fill = original_fill.expr
        high = allocations[1].var
        # The compact V prefix already completes at the first high-half read.
        # A recurrent return ACK can preserve that relation on later visits.
        overwrite = ir.EvalStmt(ir.Call(fill.op, [fill.args[0], high], fill.type, span), span)
        prefix = ir.ForStmt(
            prefix.loop_var,
            prefix.start,
            prefix.stop,
            prefix.step,
            [],
            prefix.body.with_stmts([load, overwrite]),
            [],
            span,
        )
    inner = repeat("inner", 2, 3, 2, cuts[:-1] if independent else cuts)
    frames = [inner]
    if nested:
        frames.insert(0, repeat("outer", 4, 2, 2, [inner]))
    body = [frames[0], cuts[-1]] if independent else [frames[0]]
    tail = ir.IfStmt(guard.condition, ir.ControlFlowBody(body, [], span), ir.ControlFlowBody(span), [], span)
    owner = clone(owner, body=ir.SeqStmts([*allocations, prefix, tail, terminal], span))
    return ir.Program([owner], "RepeatedRegionSequence", span), prefix, frames, cuts


@pytest.mark.parametrize("nested", [False, True])
def test_guarded_repeated_sequence_preserves_original_visit_order_and_staged_lowering(nested):
    program, prefix, frames, cuts = _repeated_guarded_tail(nested)
    owner = program.get_function("worker")
    visits = list(product(range(2), repeat=len(frames)))
    prefix_events = [(prefix.body.stmts.stmts[0], [(prefix, 64)], True)]
    known = prefix_events + [
        (cut, list(zip(frames, ordinals, strict=True)), complete)
        for ordinals in visits
        for cut in cuts
        for complete in (False, True)
    ]
    wrong_frame = [(prefix, 0), *zip(frames[1:], visits[0][1:], strict=True)]
    missing_visit = list(zip(frames, (2, *visits[0][1:]), strict=True))
    symbolic_visit = list(zip(frames, (None, *visits[0][1:]), strict=True))
    events = known + [(cuts[0], path, False) for path in (wrong_frame, missing_visit, symbolic_visit)]

    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True, region_events=events)
        selected = audit["attempts"][-1]
        assert (selected["candidate"], selected["stage"]) == ("regional sequence", "ready"), audit["attempts"]
        cases = sorted(selected["mathematics"]["cases"], key=lambda case: case["predicate_mask"])
        assert [case["finite_occurrences"] for case in cases] == [0, 3 * len(visits)]
        logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        staged = passes.lower_sync()(passes.optimize_sync()(logical)).get_function("worker")
        fused = passes.realize_sync()(program).get_function("worker")
        assert staged.attrs["pypto_autosync"] and fused.attrs["pypto_autosync"]
        assert logical.get_function("worker").attrs["autosync_region_providers"] == "compact,finite_vec"

    for enabled, case in enumerate(cases):
        original, _ = _execute(owner, enabled)
        required = _required_order(original)
        assert len(original.payloads) == 130 + 3 * enabled * len(visits)
        vertices = [vertex for vertex in original.vertices if vertex[0] == "payload"]
        for candidate in (logical.get_function("worker"), audit["function"], staged, fused):
            actual_trace, actual_order = _execute(candidate, enabled)
            assert actual_trace.descriptors == original.descriptors
            assert actual_trace.payloads == original.payloads
            assert all(
                ((a, b) in actual_order) == ((a, b) in required) for a, b in product(vertices, repeat=2)
            )

        # Only the initial scalar issue imports the compact load's prefix.
        # Later scalar reads additionally depend on the previous visit's
        # overwrite of the high half, including across enclosing visits.
        logical_trace, _ = _execute(logical.get_function("worker"), enabled)
        assert logical_trace.trace.count(("acquire", ir.PipeType.MTE2, ir.PipeType.S)) == enabled
        assert case["order"][len(known) : len(events)] == ["unavailable", "absent", "unavailable"]
        if not enabled:
            assert case["order"][1 : len(known)] == ["absent"] * (len(known) - 1)
            continue
        queried = [("payload", 128, "C")] + [
            ("payload", ordinal, phase)
            for ordinal in range(130, len(original.payloads))
            for phase in ("I", "C")
        ]
        expected = [
            "ordered" if a == b or (a, b) in required else "unordered" for a, b in product(queried, repeat=2)
        ]
        actual = [case["order"][a * len(events) + b] for a, b in product(range(len(known)), repeat=2)]
        assert actual == expected


def test_repeated_sequence_refuses_a_consuming_repair_that_could_serialize_independent_payloads():
    program, _, frames, cuts = _repeated_guarded_tail(False, independent=True)
    original, _ = _execute(program.get_function("worker"), 1)
    required = _required_order(original)
    # The high-half read requires the V overwrite. A return ACK after its
    # wait would also make the disjoint low-half read complete before V fills
    # the side buffer, which is independent in the original event order.
    assert (("payload", 133, "C"), ("payload", 135, "I")) in required
    assert (("payload", 134, "C"), ("payload", 136, "I")) not in required
    events = [(cuts[1], [(frames[0], 1)], True), (cuts[3], [], False)]
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True, region_events=events)
    attempt = next(row for row in audit["attempts"] if row["candidate"] == "regional sequence")
    assert attempt["stage"] != "ready"
    assert "consuming reuse could add ordering" in attempt["reason"]
    taken = next(case for case in attempt["mathematics"]["cases"] if case["predicate_mask"])
    assert taken["order"][1] == "unordered"


def test_staged_sequence_refuses_to_bind_a_token_fanout_as_closed_prefix():
    program = sequence_fixture()

    class Fanout(ir.IRMutator):
        def visit_eval_stmt(self, stmt):
            call = stmt.expr
            if (
                isinstance(call, ir.Call)
                and call.op.name == opname("sync.wait")
                and call.kwargs["dst_pipe"] == int(ir.PipeType.S)
            ):
                # Logical tokens allow multiple consumers. The regional
                # recipe only certifies the single consuming handoff.
                second = ir.Call(call.op, call.args, dict(call.kwargs), None, call.type, call.span)
                return ir.SeqStmts([stmt, ir.EvalStmt(second, stmt.span)], stmt.span)
            return super().visit_eval_stmt(stmt)

    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        changed = Fanout().visit_function(logical.get_function("worker"))
        edited = ir.Program([changed], program.name, program.span)
        with pytest.raises(ValueError, match="Regional sequence requires its original closed-prefix"):
            passes.lower_sync()(edited)


def _rotating_store_sequence(slots, trips, start=1, step=5, *, carried=False):
    """The epilogue reads the last selected slot through a separately placed handle."""
    owner = sequence_store_fixture().get_function("worker")
    span = owner.span
    old_loop, guard, terminal = owner.body.stmts[-3:]
    tile_type = ir.BufferType([1, 32], ir.DataType.FP32, ir.MemorySpace.Vec)
    ring_type = ir.MultiBufferType(tile_type, slots)
    ring = ir.Var("ring", ring_type, span)
    tile = ir.Var("tile", tile_type, span)
    iv = old_loop.loop_var

    def integer(n):
        return ir.ConstInt(n, ir.DataType.INDEX, span)

    group = ir.AssignStmt(
        ring,
        ir.Call(ir.get_op("buffer.alloc_multi"), [ir.MakeTuple([], span), integer(0)], ring_type, span),
        span,
    )
    slot = ir.FloorMod(iv, integer(slots), ir.DataType.INDEX, span)
    select = ir.AssignStmt(tile, ir.Call(ir.get_op("buffer.slot"), [ring, slot], tile_type, span), span)
    fill = old_loop.body.stmts.stmts[0].expr
    write = ir.EvalStmt(ir.Call(fill.op, [fill.args[0], tile], fill.type, span), span)
    body = [select, write]
    extra = []
    if carried:
        state, alloc_state = placed_tile("state", tile_type, 128 * slots, span)
        extra = [alloc_state]

        def update(src, dst):
            call = ir.Call(ir.get_op("buffer.adds"), [src, fill.args[0], dst], fill.type, span)
            return ir.EvalStmt(call, span)

        body = [select, update(tile, state), update(state, tile)]
    loop = ir.ForStmt(
        iv,
        integer(start),
        integer(start + trips * step),
        integer(step),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
    )
    last_slot = (start + (trips - 1) * step) % slots
    publish = guard.then_body.stmts.stmts[0].expr
    observer, allocation = placed_tile("observer", publish.args[0].type, 128 * last_slot + 32, span)
    store = ir.EvalStmt(ir.Call(publish.op, [observer, *publish.args[1:]], publish.type, span), span)
    guard = ir.IfStmt(
        guard.condition, ir.ControlFlowBody([store], [], span), ir.ControlFlowBody(span), [], span
    )
    function = clone(owner, body=ir.SeqStmts([group, allocation, *extra, loop, guard, terminal], span))
    return ir.Program([function], "RotatingStoreSequence", span)


@pytest.mark.parametrize(
    ("slots", "trips", "step", "carried"),
    [(2, 5, 5, True), (3, 7, 5, True), (3, 1025, 5, False), (6, 7, 2, False), (5, 3, 1, False)],
)
def test_regional_sequence_projects_rotating_producer(slots, trips, step, carried):
    program = _rotating_store_sequence(slots, trips, step=step, carried=carried)
    owner = program.get_function("worker")
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
    attempt = next(row for row in audit["attempts"] if row["candidate"] == "regional sequence")
    assert attempt["stage"] == "ready", audit["attempts"]
    math = attempt["mathematics"]
    assert math["providers"] == ("compact", "finite_vec")
    assert math["partition_cells"] <= slots + 3
    assert sorted(case["finite_occurrences"] for case in math["cases"]) == [0, 1]
    for case in math["cases"]:
        for cell in case["cells"]:
            space, begin, end = cell["interval"]
            if space == ir.MemorySpace.Vec:
                # Check the concrete original IV and physical bytes independently of the selector proof.
                if begin == slots * 128:
                    visits = [2 * k for k in range(trips)]
                else:
                    visits = [
                        (2 * k + 1 if carried else k)
                        for k in range(trips)
                        if (1 + step * k) % slots == begin // 128
                    ]
                assert end <= (1 + begin // 128) * 128
                assert (cell["first_writer"], cell["last_writer"]) == (visits[0], visits[-1])
    if trips <= 65:
        for enabled in (0, 1):
            source, _ = _execute(owner, enabled)
            actual, order = _execute(audit["function"], enabled)
            assert actual.payloads == source.payloads
            reference = _required_order(source)
            vertices = [v for v in source.vertices if v[0] == "payload"]
            for pair in product(vertices, repeat=2):
                # A same-pipe barrier on a nonadjacent WAW can order intervening
                # fills. Check the entire graph on the adjacent RAW recurrence,
                # and every relation involving the tail on the sparse WAW case.
                if carried or any(vertex[1] == trips for vertex in pair):
                    assert (pair in order) == (pair in reference), pair
                else:
                    assert pair not in reference or pair in order


def test_rotating_partition_budget_refuses_large_orbit():
    program = _rotating_store_sequence(257, 1025)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker")
    attempt = next(row for row in audit["attempts"] if row["candidate"] == "regional sequence")
    assert attempt["stage"] == "analysis"
    assert "budget" in attempt["reason"]


def test_rotating_sequence_refuses_a_slot_without_an_in_range_proof():
    original = _rotating_store_sequence(3, 7)
    worker = original.get_function("worker")
    unbounded = worker.params[1]

    class UnknownSlot(ir.IRMutator):
        def visit_assign_stmt(self, stmt):
            call = stmt.value
            if isinstance(call, ir.Call) and call.op.name == opname("buffer.slot"):
                selected = ir.Call(call.op, [call.args[0], unbounded], call.type, call.span)
                return ir.AssignStmt(stmt.var, selected, stmt.span)
            return super().visit_assign_stmt(stmt)

    owner = UnknownSlot().visit_function(worker)
    module = ir.Program([owner], original.name, original.span)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        report = testing.audit_ordinary_sync(module, "worker")
    attempt = next(row for row in report["attempts"] if row["candidate"] == "regional sequence")
    assert attempt["stage"] == "analysis"
    assert "no established caller range" in attempt["reason"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
