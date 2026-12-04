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
        ir.SeqStmts([load_wide, ir.EvalStmt(read_narrow, span), ir.YieldStmt([], span)], span),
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
    sites = scope.body.stmts
    loop = ir.ForStmt(
        scope.loop_var,
        scope.start,
        scope.stop,
        scope.step,
        [],
        ir.SeqStmts([sites[0], ir.EvalStmt(read_before_reduction, span), *sites[1:]], span),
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
    payloads = ir.SeqStmts(before.body.stmts[:-1], span)
    body = ir.SeqStmts([ir.IfStmt(guard, payloads, None, [], span), before.body.stmts[-1]], span)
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
        ir.SeqStmts([*reads, ir.YieldStmt([], span)], span),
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
        nested = ir.IfStmt(flag, nested, None, [], span)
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
