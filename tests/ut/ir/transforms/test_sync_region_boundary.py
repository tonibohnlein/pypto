# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare both boundary providers with original finite physical accesses."""

import pytest
from pypto import ir, passes, testing

from .sync_closed_command_oracle import ClosedCommands
from .test_autosync_switch import clone
from .test_compact_sync_analysis import matrix_overlap_fixture
from .test_exact_finite_scalar_scans import scan_program
from .test_finite_sync_analysis import closure
from .test_rotating_sync_analysis import rotating_fixture
from .test_row_sync_analysis import row_fixture
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _query(function, scope, address, *, write, pending=0, space=ir.MemorySpace.Vec, **kwargs):
    with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=True):
        discovery = testing.analyze_conservative_sync(function, automatic_children=True)
        index = next(
            i
            for i, child in enumerate(discovery["children"])
            if child["scope"] is not None and child["scope"].same_as(scope)
        )
        return testing.query_child_region_byte(
            function, index, space, address, write, ir.PipeType.MTE2, pending, **kwargs
        )


def _oracle(function, scope, address, write, space=ir.MemorySpace.Vec):
    body = function.body
    definitions = [stmt for stmt in body.stmts if isinstance(stmt, ir.AssignStmt)]
    selected = clone(function, body=ir.SeqStmts([*definitions, scope, body.stmts[-1]], function.span))
    execution = ClosedCommands(selected, {}, range(6))
    execution.run()
    point = (space, address)
    writers = [i for i, (_, _, _, writes) in enumerate(execution.payloads) if point in writes]
    first_write = writers[0] if writers else len(execution.payloads)
    last_write = writers[-1] if writers else -1
    first = {(execution.payloads[i][1], True): execution.calls[i][0] for i in writers[:1]}
    last = {(execution.payloads[i][1], True): execution.calls[i][0] for i in writers[-1:]}
    for i, (_, pipe, reads, writes) in enumerate(execution.payloads):
        if point not in reads or point in writes:
            continue
        if write and i < first_write:
            first.setdefault((pipe, False), execution.calls[i][0])
        if i > last_write:
            last[pipe, False] = execution.calls[i][0]
    return first, last


def _keys(ports):
    return {(port["pipe"], port["write"]) for port in ports}


@pytest.mark.parametrize("write", [False, True], ids=["incoming-read", "incoming-write"])
@pytest.mark.parametrize("address", [16, 48, 80, 2048, 4096])
def test_same_byte_first_conflicts_completion_and_exit(write, address):
    # Two writes overlap only in bytes [32, 64). An intervening read sees the
    # first write. The narrower intersection cannot kill facts in the rest.
    function = vec_fixture(count=3, visits=2, view="overlap")
    scope = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.ForStmt))
    first, last = _oracle(function, scope, address, write)
    answer = _query(function, scope, address, write=write)
    exact, conservative = answer["exact"], answer["conservative"]
    assert exact["quality"] == "exact"
    assert conservative["quality"] == "enclosure"
    assert _keys(exact["first_conflicts"]) == set(first)
    assert _keys(exact["outstanding"]) == set(last)
    assert set(first) <= _keys(conservative["first_conflicts"])
    assert set(last) <= _keys(conservative["outstanding"])
    for field, expected in (("first_conflicts", first), ("outstanding", last)):
        for port in exact[field]:
            assert port["operation"].same_as(expected[port["pipe"], port["write"]])
            assert port["original_occurrence"] is not None
            assert not port["possible_overlap"]
    # The incoming prefix is already complete at entry for all queues in
    # this control. Both queries preserve that same independently given fact.
    for result in (exact, conservative):
        assert all(port["completed"] for port in result["first_conflicts"])


def test_foreign_basis_and_empty_intervals():
    function = vec_fixture(count=3, visits=2, view="overlap")
    scope = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.ForStmt))
    incoming = _query(function, scope, 48, write=True, pending=127)
    assert incoming["exact"]["first_conflicts"]
    assert not any(port["completed"] for port in incoming["exact"]["first_conflicts"])
    assert all(port["possible_overlap"] for port in incoming["conservative"]["first_conflicts"])
    mismatch = _query(function, scope, 48, write=True, storage_owner=clone(function))
    assert mismatch["exact"]["quality"] == "unknown"
    assert mismatch["exact"]["first_conflicts"] is None
    assert mismatch["conservative"]["first_conflicts"]
    assert all(
        port["possible_overlap"] and not port["completed"]
        for port in mismatch["conservative"]["first_conflicts"]
    )
    empty = _query(function, scope, 48, write=True, length=0)
    for method in ("exact", "conservative"):
        assert not empty[method]["first_conflicts"] and not empty[method]["outstanding"]
    window = _query(function, scope, 31, write=True, length=2)
    assert window["exact"]["quality"] == "unknown"
    assert window["conservative"]["first_conflicts"]
    assert all(port["possible_overlap"] for port in window["conservative"]["first_conflicts"])
    with pytest.raises(ValueError, match="absolute placed byte"):
        _query(function, scope, 48, write=True, length=-1)


def test_static_exact_interval_proves_the_full_window():
    function = vec_fixture(count=3, view="dense")
    scope = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.ForStmt))
    result = _query(function, scope, 0, write=True, length=64)
    assert result["exact"]["quality"] == "exact"
    for address in (0, 31, 63):
        first, last = _oracle(function, scope, address, True)
        assert _keys(result["exact"]["first_conflicts"]) == set(first)
        assert _keys(result["exact"]["outstanding"]) == set(last)
    assert result["conservative"]["first_conflicts"]
    # The first byte's answer cannot describe a window containing bytes from
    # another allocation, nor an interval crossing the end of this allocation.
    assert _query(function, scope, 63, write=True, length=2)["exact"]["quality"] == "unknown"


def test_disjoint_fixed_slot_and_reserved_native_events():
    function = rotating_fixture(3, [(2, 0)], [("load", 0, 1), ("rmw", 0, 1), ("store", 0, 1)])
    scope = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.ForStmt))
    for address in (0, 128):
        first, last = _oracle(function, scope, address, True)
        answer = _query(function, scope, address, write=True)
        assert _keys(answer["exact"]["first_conflicts"]) == set(first)
        assert _keys(answer["exact"]["outstanding"]) == set(last)
        assert set(first) <= _keys(answer["conservative"]["first_conflicts"])
    assert not _query(function, scope, 0, write=True)["conservative"]["first_conflicts"]

    reserved = vec_fixture(operation="buffer.recip")
    result = testing.analyze_placed_sync(reserved, True).realize_physical("a2a3")
    assert set(result["native_reserved_ids"]) == {
        (ir.PipeType.V, ir.PipeType.S, 0),
        (ir.PipeType.S, ir.PipeType.V, 0),
    }


def test_same_child_byte_query_with_overlapping_matrix_layouts():
    function, extract = matrix_overlap_fixture(ir.TileLayout.col_major, 2048)
    allocations = function.body.stmts[:3]
    load_wide = function.body.stmts[3]
    scope = function.body.stmts[-2]
    span = function.span
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    narrow = allocations[1].var
    read_narrow = ir.Call(extract.op, [narrow, zero, zero, extract.args[-1]], extract.type, span)
    loop = ir.ForStmt(
        scope.loop_var,
        scope.start,
        scope.stop,
        scope.step,
        [],
        ir.ControlFlowBody([load_wide, ir.EvalStmt(read_narrow, span)], [], span),
        [],
        span,
    )
    owner = clone(function, body=ir.SeqStmts([*allocations, loop, function.body.stmts[-1]], span))

    for address in (4096, 6144):
        first, last = _oracle(owner, loop, address, True, ir.MemorySpace.Mat)
        result = _query(owner, loop, address, write=True, space=ir.MemorySpace.Mat)
        assert result["exact"]["quality"] == "exact"
        assert _keys(result["exact"]["first_conflicts"]) == set(first)
        assert _keys(result["exact"]["outstanding"]) == set(last)
        assert set(first) <= _keys(result["conservative"]["first_conflicts"])
        assert set(last) <= _keys(result["conservative"]["outstanding"])
    assert _keys(_query(owner, loop, 4096, write=True, space=ir.MemorySpace.Mat)["exact"]["outstanding"]) == {
        (ir.PipeType.MTE2, True),
    }
    assert (ir.PipeType.MTE1, False) in _keys(
        _query(owner, loop, 6144, write=True, space=ir.MemorySpace.Mat)["exact"]["outstanding"]
    )


def test_enclosed_write_cannot_kill_a_possible_reader():
    function = row_fixture(count=3)
    body = function.body.stmts
    scope = body[-2]
    scratch = body[1].var
    span = function.span
    i64 = ir.DataType.INDEX
    shadow = ir.Var("saved_scratch", scratch.type, span)
    allocate = ir.Call(
        ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), ir.ConstInt(2048, i64, span)], shadow.type, span
    )
    read_before_reduction = ir.Call(ir.get_op("buffer.copy"), [scratch, shadow], ir.VoidType(), span)
    sites = scope.body.stmts.stmts
    loop = ir.ForStmt(
        scope.loop_var,
        scope.start,
        scope.stop,
        scope.step,
        [],
        scope.body.with_stmts([sites[0], ir.EvalStmt(read_before_reduction, span), *sites[1:]]),
        [],
        span,
    )
    owner = clone(
        function,
        body=ir.SeqStmts([*body[:-2], ir.AssignStmt(shadow, allocate, span), loop, body[-1]], span),
    )
    result = _query(owner, loop, 512, write=True)
    assert result["exact"]["quality"] == "unknown"
    assert result["exact"]["outstanding"] is None
    enclosed = result["conservative"]
    # These FP32 reductions operate within one repeat and can leave the
    # enclosed scratch untouched. The copy remains a possible last reader.
    assert (ir.PipeType.V, False) in _keys(enclosed["outstanding"])
    assert (ir.PipeType.V, True) in _keys(enclosed["outstanding"])
    assert any(
        not port["write"] and port["operation"].same_as(read_before_reduction)
        for port in enclosed["first_conflicts"]
    )


def test_entry_candidate_keeps_its_lexical_guard():
    function = vec_fixture(count=3, view="overlap")
    statements = function.body.stmts
    before = statements[-2]
    span = function.span
    guard = ir.Lt(before.loop_var, before.stop, ir.DataType.BOOL, span)
    body = ir.ControlFlowBody([ir.IfStmt(guard, before.body, ir.ControlFlowBody(span), [], span)], [], span)
    loop = ir.ForStmt(before.loop_var, before.start, before.stop, before.step, [], body, [], span)
    owner = clone(function, body=ir.SeqStmts([*statements[:-2], loop, statements[-1]], span))
    report = _query(owner, loop, 16, write=True)["conservative"]
    assert report["quality"] == "enclosure"
    assert report["first_conflicts"]
    for cut in report["first_conflicts"]:
        assert cut["in_repeated_frame"]
        assert any(condition.same_as(guard) and taken for condition, taken in cut["guards_inner_first"])


@pytest.mark.parametrize("address", [0, 3, 4, 95, 384])
def test_finite_vec_exports_real_endpoints_for_each_byte(address):
    function = scan_program().get_function("scan")
    span = function.span
    prefix = function.body.stmts[:4]
    original = function.body.stmts[4]
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    src = prefix[1].var
    coordinate = ir.MakeTuple([zero, zero], span)
    reads = []
    for name in ("first", "last"):
        result = ir.Var(name, ir.ScalarType(ir.DataType.FP32), span)
        operation = ir.Call(ir.get_op("buffer.read"), [src, coordinate], result.type, span)
        reads.append(ir.AssignStmt(result, operation, span))
    scope = ir.ForStmt(
        original.loop_var,
        zero,
        ir.ConstInt(3, ir.DataType.INDEX, span),
        original.step,
        [],
        ir.ControlFlowBody(reads, [], span),
        [],
        span,
    )
    owner = clone(function, body=ir.SeqStmts([*prefix, scope, function.body.stmts[-1]], span))
    # Each scalar read touches bytes [0,4), on three original visits. The
    # first and last read have different lexical cuts and visit ordinals.
    expected = {(ir.PipeType.S, False)} if address < 4 else set()
    answer = testing.query_placed_region_bytes(owner, scope, ir.MemorySpace.Vec, address, 1, True)
    finite = answer["finite_vec"]
    assert finite["quality"] == "exact"
    for label, cut, visit in (("first_conflicts", reads[0], 0), ("outstanding", reads[-1], 2)):
        assert _keys(finite[label]) == expected
        for port in finite[label]:
            assert port["cut"].same_as(cut)
            assert len(port["visits_outer_first"]) == 1
            assert port["visits_outer_first"][0][0].same_as(scope.loop_var)
            assert port["visits_outer_first"][0][1] == visit


def test_structured_rotating_visits_identify_the_slot_that_was_read():
    function = rotating_fixture(4, [(2, 1)], [("load", 0, 0), ("rmw", 0, 0), ("store", 0, 0)])
    scope = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.ForStmt))
    with passes.PassContext([], autosync_disjoint_gm=True):
        for address, visits in [(0, {0, 2}), (128, {1, 3})]:
            answer = testing.query_placed_region_bytes(function, scope, ir.MemorySpace.Vec, address, 1, True)[
                "structured"
            ]
            assert answer["quality"] == "enclosure"
            assert {use["visits_outer_first"][0][1] for use in answer["uses"]} == visits
            assert _keys(answer["outstanding"]) >= {(ir.PipeType.MTE3, False)}
            for visit in visits:
                rmw = [
                    use
                    for use in answer["uses"]
                    if use["pipe"] == ir.PipeType.V and use["visits_outer_first"][0][1] == visit
                ]
                assert {use["write"] for use in rmw} == {True, False}
                assert rmw[0]["cut"].same_as(rmw[1]["cut"])


def test_branch_join_keeps_shared_prefix_once_under_nested_unknown_guards():
    function = vec_fixture(view="dense")
    *body, store, terminal = function.body.stmts
    span = function.span
    flag = ir.Var("flag", ir.ScalarType(ir.DataType.BOOL), span)
    nested = ir.SeqStmts([], span)
    for _ in range(16):
        nested = ir.IfStmt(flag, ir.ControlFlowBody([nested], [], span), ir.ControlFlowBody(span), [], span)
    owner = ir.Function(
        function.name,
        [*zip(function.params, function.param_directions, strict=True), flag],
        function.return_types,
        ir.SeqStmts([*body, store, nested, terminal], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        answer = testing.query_placed_region_bytes(owner, None, ir.MemorySpace.Vec, 2048, 1, True)[
            "structured"
        ]
    assert answer["quality"] == "enclosure"
    readers = [port for port in answer["outstanding"] if port["pipe"] == ir.PipeType.MTE3]
    assert len(readers) == 1
    assert readers[0]["cut"].same_as(store)
    with passes.PassContext([], autosync_disjoint_gm=True):
        disjoint = testing.query_placed_region_bytes(owner, None, ir.MemorySpace.Vec, 4096, 1, True)[
            "structured"
        ]
    assert disjoint["quality"] == "exact"
    assert not disjoint["uses"]


@pytest.mark.parametrize("operation", ["fill", "insert"])
def test_structured_partial_write_retires_only_its_covered_bytes(operation):
    original = vec_fixture()
    span = original.span
    definitions = original.body.stmts[:3]
    root = definitions[0].var
    load = original.body.stmts[3]
    old_store = original.body.stmts[-2].expr
    reader = ir.EvalStmt(ir.Call(old_store.op, [root, *old_store.args[1:]], old_store.type, span), span)
    tile_type = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    partial = ir.Var("upper_view" if operation == "fill" else "insert_source", tile_type, span)
    address = ir.ConstInt(32 if operation == "fill" else 4096, ir.DataType.INDEX, span)
    allocation = ir.AssignStmt(
        partial,
        ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), address], tile_type, span),
        span,
    )
    if operation == "fill":
        call = ir.Call(
            ir.get_op("buffer.full"),
            [ir.ConstFloat(1.0, ir.DataType.FP32, span), partial],
            ir.VoidType(),
            span,
        )
    else:
        offsets = [ir.ConstInt(i, ir.DataType.INDEX, span) for i in (1, 0)]
        call = ir.Call(ir.get_op("buffer.insert"), [partial, *offsets, root], ir.VoidType(), span)
    overwrite = ir.EvalStmt(call, span)
    body = ir.SeqStmts([*definitions, allocation, load, reader, overwrite, original.body.stmts[-1]], span)
    fixture = clone(original, body=body)
    oracle = ClosedCommands(fixture, {}, range(6))
    oracle.run()
    remaining = {address for _, address in oracle.payloads[-2][2] - oracle.payloads[-1][3]}
    assert remaining == set(range(32))
    with passes.PassContext([], autosync_disjoint_gm=True):
        boundary = testing.query_placed_region_bytes(fixture, None, ir.MemorySpace.Vec, 0, 64, True)[
            "structured"
        ]
    assert boundary["quality"] == "enclosure"
    fragments = [port["byte_range"] for port in boundary["outstanding"] if port["cut"].same_as(reader)]
    assert {byte for first, last in fragments for byte in range(first, last)} == remaining


def test_finite_crossing_slices_outer_visits_before_selecting_readers():
    source = scan_program().get_function("scan")
    span = source.span
    index = ir.DataType.INDEX

    def ci(value):
        return ir.ConstInt(value, index, span)

    def loop(iv, statements, start, stop, step=1):
        return ir.ForStmt(
            iv,
            ci(start),
            ci(stop),
            ci(step),
            [],
            ir.ControlFlowBody(statements, [], span),
            [],
            span,
        )

    prefix = source.body.stmts[:3]
    tile = prefix[1].var
    outer_iv = ir.Var("outer", ir.ScalarType(index), span)
    inner_iv = ir.Var("inner", ir.ScalarType(index), span)
    # For byte zero alternate *which lexical read* is the last reader.
    # Original induction values 2 and 4 correspond to ordinal digits 0 and 1.
    digit = ir.FloorDiv(ir.Sub(outer_iv, ci(2), index, span), ci(2), index, span)
    reads = []
    for name, column in (("a", digit), ("b", ir.Sub(ci(1), digit, index, span))):
        value = ir.Var(name, ir.ScalarType(ir.DataType.FP32), span)
        point = ir.MakeTuple([ci(0), column], span)
        reads.append(
            ir.AssignStmt(value, ir.Call(ir.get_op("buffer.read"), [tile, point], value.type, span), span)
        )
    inner = loop(inner_iv, reads, 0, 2)
    outer = loop(outer_iv, [inner], 2, 6, 2)
    owner = clone(source, body=ir.SeqStmts([*prefix, outer, source.body.stmts[-1]], span))
    oracle = ClosedCommands(
        owner, {}, range(8), scalar_memory={(ir.MemorySpace.Vec, byte): 0 for byte in range(8)}
    )
    order = oracle.run()
    events, nodes = [], []
    for i, (call, env, _, _, _) in enumerate(oracle.calls):
        cut = next(s for s in reads if s.value.same_as(call))
        visits = [(outer, (env[outer_iv] - 2) // 2), (inner, env[inner_iv])]
        for completion in (False, True):
            events.append((cut, visits, completion))
            nodes.append(("payload", i, "C" if completion else "I"))
    contexts = [([(outer, ordinal)], None) for ordinal in (0, 1, 1, 0, None)]
    contexts.extend([([], None), ([(inner, 0)], None), ([(outer, 0)], 25)])
    events.append((reads[0], [(outer, 0), (inner, 2)], False))
    report = testing.query_placed_region_bytes(
        owner, inner, ir.MemorySpace.Vec, 0, 1, True, contexts=contexts, events=events
    )
    assert report["cache_hits"] == 2 and report["finite_builds"] == 1
    assert report["trace_visits"] == 2 * len(oracle.calls)
    for result, ordinal in zip(report["selections"][:4], (0, 1, 1, 0), strict=True):
        assert result["quality"] == "exact" and result["provider"] == "finite_vec"
        hits = [
            (call, env)
            for call, env, _, accessed, _ in oracle.calls
            if env[outer_iv] == 2 + 2 * ordinal and (ir.MemorySpace.Vec, 0) in accessed
        ]
        for label, (call, env) in (("first_conflicts", hits[0]), ("outstanding", hits[-1])):
            (fact,) = result[label]
            assert fact["operation"].same_as(call)
            assert [n for _, n in fact["visits_outer_first"]] == [ordinal, env[inner_iv]]
        for a, src in enumerate(nodes):
            for b, dst in enumerate(nodes):
                answer = result["order"][a * len(events) + b]
                if events[a][1][0][1] != ordinal or events[b][1][0][1] != ordinal:
                    assert answer == "unavailable"
                else:
                    assert answer == ("ordered" if src == dst or (src, dst) in order else "unordered")
        if ordinal == 0:
            assert result["order"][-1] == "absent"
    for result in report["selections"][4:]:
        assert result["quality"] == "unknown" and result["outstanding"] is None
    assert set(report["selections"][-1]["order"]) == {"unavailable"}

    enabled = ir.Var("enabled", ir.ScalarType(index), span)
    guard = ir.Gt(enabled, ci(0), ir.DataType.BOOL, span)
    guarded = ir.Function(
        owner.name,
        [*zip(owner.params, owner.param_directions, strict=True), enabled],
        owner.return_types,
        ir.SeqStmts(
            [
                *prefix,
                ir.IfStmt(guard, ir.ControlFlowBody([outer], [], span), ir.ControlFlowBody(span), [], span),
                owner.body.stmts[-1],
            ],
            span,
        ),
        span,
        owner.func_type,
        ir_stage=owner.ir_stage,
    )
    selections = testing.query_placed_region_bytes(
        guarded,
        inner,
        ir.MemorySpace.Vec,
        0,
        1,
        True,
        contexts=[([(outer, 0)], case) for case in (0, 1, 1, 0, None)],
        events=[events[0]],
    )
    assert selections["cache_hits"] == 2
    skipped, active, active_again, skipped_again, combined = selections["selections"]
    for result in (skipped, skipped_again):
        assert result["outstanding"] == [] and result["order"] == ["absent"]
    for result in (active, active_again):
        assert result["outstanding"] and result["order"] == ["ordered"]
    assert combined["order"] == ["unavailable"]


def test_compact_and_finite_answer_the_same_placed_selectors_and_event_queries():
    owner = scan_program().get_function("scan")
    span = owner.span
    src, dst = [owner.body.stmts[i].var for i in (1, 2)]
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    read = ir.Var("after", ir.ScalarType(ir.DataType.FP32), span)
    scalar = ir.AssignStmt(
        read,
        ir.Call(ir.get_op("buffer.read"), [src, ir.MakeTuple([zero, zero], span)], read.type, span),
        span,
    )
    iv = ir.Var("visit", ir.ScalarType(ir.DataType.INDEX), span)
    first = ir.EvalStmt(
        ir.Call(
            ir.get_op("buffer.full"), [ir.ConstInt(0, ir.DataType.INT32, span), dst], ir.VoidType(), span
        ),
        span,
    )
    store = owner.body.stmts[-2]
    scope = ir.ForStmt(
        iv,
        zero,
        ir.ConstInt(2, ir.DataType.INDEX, span),
        ir.ConstInt(1, ir.DataType.INDEX, span),
        [],
        ir.ControlFlowBody([first, store], [], span),
        [],
        span,
    )
    owner = clone(owner, body=ir.SeqStmts([*owner.body.stmts[:3], scope, scalar, owner.body.stmts[-1]], span))
    oracle = ClosedCommands(owner, {}, range(8), scalar_memory={(ir.MemorySpace.Vec, i): 0 for i in range(4)})
    oracle.run()
    for b, (_, _, reads, writes) in enumerate(oracle.payloads):
        for a, (_, _, earlier_reads, earlier_writes) in enumerate(oracle.payloads[:b]):
            if earlier_reads & writes or earlier_writes & (reads | writes):
                oracle.edge(("payload", a, "C"), ("payload", b, "I"))
    order = closure(oracle.vertices, oracle.edges)
    events, nodes = [], []
    cuts = scope.body.stmts.stmts
    for i, (call, env, _, _, _) in enumerate(oracle.calls):
        if scope.loop_var not in env:
            continue
        cut = next(c for c in cuts if c.expr.same_as(call))
        for completion in (False, True):
            events.append((cut, [(scope, env[scope.loop_var])], completion))
            nodes.append(("payload", i, "C" if completion else "I"))
    # A different statement wrapping the very same Call has no original occurrence here.
    events.append((ir.EvalStmt(first.expr, span), [(scope, 0)], False))
    nodes.append(None)
    expected_order = [
        "unavailable" if a is None or b is None else "ordered" if a == b or (a, b) in order else "unordered"
        for a in nodes
        for b in nodes
    ]
    assert events and "unordered" in expected_order
    entry = {(ir.PipeType.V, True): first.expr}
    exit_ports = {**entry, (ir.PipeType.MTE3, False): store.expr}
    with passes.PassContext([], autosync_disjoint_gm=True, autosync_policy="conservative_prefix"):
        children = testing.analyze_conservative_sync(owner, automatic_children=True)["children"]
        child = next(
            i for i, c in enumerate(children) if c["scope"] is not None and c["scope"].same_as(scope)
        )
        for expected_provider, source in (("compact", child), ("finite_vec", None)):
            report = testing.query_placed_region_bytes(
                owner,
                scope,
                ir.MemorySpace.Vec,
                0,
                1,
                True,
                isolated={0, 1},
                contexts=[([], None)] * 2,
                events=events,
                child_index=source,
            )
            assert report["cache_hits"] == 1
            for result in report["selections"]:
                assert result["provider"] == expected_provider and result["quality"] == "exact"
                assert result["order"] == expected_order
                for field, expected in (("first_conflicts", entry), ("outstanding", exit_ports)):
                    assert _keys(result[field]) == set(expected)
                    for port in result[field]:
                        assert port["operation"].same_as(expected[port["pipe"], port["write"]])


@pytest.mark.parametrize("slots", [2, 3])
def test_retained_rotating_window_exports_original_reader_visit(slots):
    trips, start, step = 11, 1, 5
    # Load and store on the same slot provide an eventful child, with its last
    # reader exposed separately for each physical slot after repeated wraps.
    function = rotating_fixture(
        trips, [(slots, 1)], [("load", 0, 0), ("store", 0, 0)], start=start, step=step
    )
    scope = next(stmt for stmt in function.body.stmts if isinstance(stmt, ir.ForStmt))
    for slot in range(slots):
        visits = [i for i in range(trips) if (start + step * i) % slots == slot]
        answer = _query(function, scope, 128 * slot + 8, write=True, length=16)["exact"]
        assert answer["quality"] == "exact"
        readers = [port for port in answer["outstanding"] if not port["write"]]
        assert len(readers) == 1
        assert readers[0]["visits_outer_first"][0][1] == visits[-1]
        assert readers[0]["byte_range"] == (128 * slot + 8, 128 * slot + 24)
    # A single-slot witness cannot describe bytes on both sides of the cut.
    crossing = _query(function, scope, 120, write=True, length=16)["exact"]
    assert crossing["quality"] == "unknown"
