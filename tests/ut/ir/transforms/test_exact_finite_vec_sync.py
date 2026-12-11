# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Finite Vec demand remains exact when mandatory/native paths cover all possible hazards."""

from itertools import combinations

import pytest
from pypto import ir, passes, testing
from pypto import language as pl
from pypto.ir.op import sync

from .sync_control_metrics import expression_nodes, statements, static_control, trace_control
from .sync_logical_oracle import value
from .sync_physical_oracle import checked_payload_calls
from .test_compact_sync_analysis import placed_tile
from .test_runtime_valid_broadcast import ActiveRows

pytestmark = pytest.mark.usefixtures("ascend_backend")


def finite_vec(*, separate_output=False, unguarded_cast=False, independent_mask=False):
    span = ir.Span.unknown()
    index, bf16, fp32 = ir.DataType.INDEX, ir.DataType.BF16, ir.DataType.FP32

    def number(n):
        return ir.ConstInt(n, index, span)

    def coords(*values):
        return ir.MakeTuple([number(v) if isinstance(v, int) else v for v in values], span)

    def payload(op, *args, **kwargs):
        return ir.EvalStmt(ir.Call(ir.get_op(op), list(args), kwargs, ir.VoidType(), span), span)

    def guarded(statement):
        predicate = ir.Gt(rows, number(0), ir.DataType.BOOL, span)
        return ir.IfStmt(
            predicate, ir.ControlFlowBody([statement], [], span), ir.ControlFlowBody(span), [], span
        )

    def allocate(name, dtype, address, *, dynamic):
        shape = [4, 32] if dynamic else [1, 32]
        valid = [-1, -1] if dynamic else shape
        kind = ir.BufferType(shape, dtype, ir.MemorySpace.Vec, valid_shape=valid)
        tile, alloc = placed_tile(name, kind, address, span)
        if dynamic:
            alloc = ir.AssignStmt(
                tile, ir.Call(ir.get_op("buffer.alloc"), [coords(*shape), number(address)], kind, span), span
            )
        return tile, alloc

    def set_rows(tile):
        return payload("buffer.set_validshape", tile, coords(rows, 32))

    source = ir.Var("source", ir.TensorType([4, 96], bf16), span)
    weights = ir.Var("weights", ir.TensorType([1, 96], fp32), span)
    output = ir.Var("output", ir.TensorType([4, 96], bf16), span)
    rows = ir.Var("rows", ir.ScalarType(index), span)
    visit = ir.Var("visit", ir.ScalarType(index), span)
    column = ir.Mul(visit, number(32), index, span)
    a, allocate_a = allocate("a", bf16, 0, dynamic=True)
    b, allocate_b = allocate("b", fp32, 256, dynamic=True)
    weight, allocate_weight = allocate("weight", fp32, 768, dynamic=False)
    # Different handles at the same physical origin must still conflict. The
    # negative variant moves the output and removes store-to-next-load order.
    c, allocate_c = allocate("c", bf16, 896 if separate_output else 0, dynamic=True)
    cast_up = payload("buffer.cast", a, b, mode=1, saturation_mode=0)
    cast = cast_up if unguarded_cast else guarded(cast_up)
    load_weight = payload("buffer.load", weights, coords(0, column), coords(1, 32), weight)
    # An independent prefetch forces the capture route: a wait for the first
    # load must not complete this later issue on the same pipe.
    cast_and_load = [load_weight, cast] if independent_mask else [cast, load_weight]
    extra_params = []
    prefix = []
    if independent_mask:
        choice = ir.Var("selection", rows.type, span)
        extra_params.append(choice)
        dummy = ir.Var("unused_scalar", rows.type, span)
        prefix.append(
            ir.IfStmt(
                ir.Gt(choice, number(0), ir.DataType.BOOL, span),
                ir.ControlFlowBody([ir.AssignStmt(dummy, number(0), span)], [], span),
                ir.ControlFlowBody(span),
                [],
                span,
            )
        )
    loop = ir.ForStmt(
        visit,
        number(0),
        number(3),
        number(1),
        [],
        ir.ControlFlowBody(
            [
                set_rows(a),
                guarded(payload("buffer.load", source, coords(0, column), coords(rows, 32), a)),
                set_rows(a),
                set_rows(b),
                *cast_and_load,
                set_rows(b),
                guarded(payload("buffer.col_expand_mul", b, weight, b)),
                set_rows(b),
                set_rows(c),
                guarded(payload("buffer.cast", b, c, mode=1, saturation_mode=0)),
                set_rows(c),
                guarded(payload("buffer.store", c, coords(0, column), coords(rows, 32), output)),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    worker = ir.Function(
        "worker",
        [source, weights, (output, ir.ParamDirection.Out), rows, *extra_params],
        [],
        ir.SeqStmts(
            [*prefix, allocate_a, allocate_b, allocate_weight, allocate_c, loop, ir.ReturnStmt([], span)],
            span,
        ),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([worker], "FiniteVec", span)


def explicit_graph(payloads):
    """Create a separate two-event graph from physical conflict classes."""
    edges = {(2 * i, 2 * i + 1) for i in range(len(payloads))}
    for a, b in combinations(range(len(payloads)), 2):
        pipe_a, reads_a, writes_a = payloads[a]
        pipe_b, reads_b, writes_b = payloads[b]
        if pipe_a == pipe_b:
            edges.update(((2 * a, 2 * b), (2 * a + 1, 2 * b + 1)))
        if (writes_a & (reads_b | writes_b)) or (reads_a & writes_b):
            edges.add((2 * a + 1, 2 * b))
    return edges


def closure(edges, length):
    reached = [set() for _ in range(2 * length)]
    for a, b in edges:
        reached[a].add(b)
    for row in reversed(reached):
        for successor in tuple(row):
            row.update(reached[successor])
    return reached


@pytest.mark.parametrize("policy", ["exact", "conservative_prefix"])
def test_native_issue_order_discharges_possible_gm_alias(policy):
    program = finite_vec()
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy=policy, autosync_disjoint_gm=False
    ):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
        selected = audit["attempts"][-1]
        assert selected["candidate"] == "exact finite Vec", audit["attempts"]
        assert selected["stage"] == "ready"
        assert audit["function"].attrs["pypto_autosync"]
        public = passes.insert_sync()(program).get_function("worker")
        assert public.attrs["autosync_analysis_policy"] == "exact_finite_vec"

    math = selected["mathematics"]
    assert math["exact_order"]
    zero, positive = math["cases"]
    assert zero["demands"] == [(0, 1), (1, 2)]
    assert positive["payloads"] == 18
    assert positive["possible_conflicts"] > 0
    payloads = [
        (pipe, set(reads), set(writes))
        for pipe, reads, writes in [
            ("mte2", ["gm"], ["a"]),
            ("v", ["a"], ["b"]),
            ("mte2", ["gm"], ["weight"]),
            ("v", ["b", "weight"], ["b"]),
            ("v", ["b"], ["a"]),
            ("mte3", ["a"], ["gm"]),
        ]
    ] * 3
    native = explicit_graph([(pipe, set(), set()) for pipe, _, _ in payloads])
    # The lower graph uses only local conflicts. Treating all external
    # accesses as one shared GM cell must leave that closure intact.
    local = [(pipe, r - {"gm"}, w - {"gm"}) for pipe, r, w in payloads]
    lower = explicit_graph(local)
    upper = explicit_graph(payloads)
    assert (2 * 5 + 1, 2 * 8) in upper - lower  # Previous store to next weight-load issue.
    logical = native | {(2 * a + 1, 2 * b) for a, b in positive["demands"]}
    assert closure(lower, 18) == closure(upper, 18) == closure(logical, 18)
    assert len(positive["demands"]) == 17


@pytest.mark.parametrize("palette", [[2, 5], [2]])
def test_finite_forward_ids_separate_loads_when_the_palette_permits(palette):
    program = finite_vec()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True, eligible_ids=palette)
    assert audit["function"].attrs["pypto_autosync"]
    for rows in (0, 1, 4):
        original = ActiveRows(program.get_function("worker"), {3: rows}, palette)
        physical = ActiveRows(audit["function"], {3: rows}, palette)
        original.run()
        ordered = physical.run()  # Checks every consumption-before-republication obligation.
        assert physical.payloads == original.payloads
        payloads = [(pipe, reads, writes) for _, pipe, reads, writes in original.payloads]
        required = closure(explicit_graph(payloads), len(payloads))
        for i in range(len(payloads)):
            for j in range(i):
                needed = 2 * i in required[2 * j + 1]
                actual = (("payload", j, "C"), ("payload", i, "I")) in ordered
                assert not needed or actual
                if len(palette) == 2:
                    assert actual == needed
        if rows:
            first_to_second = [(("payload", i, "C"), ("payload", i + 2, "I")) for i in range(0, 18, 6)]
            if len(palette) == 2:
                assert all(pair not in ordered for pair in first_to_second)
                assert physical.ids[ir.PipeType.MTE2, ir.PipeType.V] == set(palette)
            else:
                assert physical.ids[ir.PipeType.MTE2, ir.PipeType.V] == {2}
                assert physical.ids[ir.PipeType.V, ir.PipeType.MTE2] == {2}


@pytest.mark.parametrize("complete_invocation", [False, True])
def test_staged_finite_vec_preserves_order_with_one_directional_lane_reserved(complete_invocation):
    program = finite_vec()
    with passes.PassContext([], enable_pypto_autosync=True):
        owner = ir.deserialize(ir.serialize(passes.insert_sync()(program))).get_function("worker")
    forward = (ir.PipeType.MTE2, ir.PipeType.V)
    claims = [(*forward, 2)]
    placed = testing.lower_sync_schedule(
        owner, eligible_ids=[2, 5, 6], native_reserved_ids=claims, complete_invocation=complete_invocation
    )["function"]
    original = program.get_function("worker")
    for rows in (0, 1, 4):
        before = ActiveRows(original, {3: rows}, [2, 5, 6])
        after = ActiveRows(placed, {3: rows}, [2, 5, 6])
        before.run()
        order = after.run()
        assert before.payloads == after.payloads and before.descriptors == after.descriptors
        required = closure(
            explicit_graph([(pipe, r, w) for _, pipe, r, w in before.payloads]), len(before.payloads)
        )
        for i in range(len(before.payloads)):
            for j in range(i):
                ordered = (("payload", j, "C"), ("payload", i, "I")) in order
                needed = 2 * i in required[2 * j + 1]
                assert ordered or not needed
                if complete_invocation:
                    assert ordered == needed
        if rows:
            assert after.ids[forward] and 2 not in after.ids[forward]
            if complete_invocation:
                assert after.ids[forward] == {5, 6}


def test_captured_activation_reduces_only_redundant_mask_bits():
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(finite_vec(independent_mask=True), "worker", bind_physical=True)
    selected = audit["attempts"][-1]
    assert (selected["candidate"], selected["stage"]) == ("exact finite Vec", "ready")
    assert len(selected["mathematics"]["cases"]) == 4

    def phase_guards(function):
        (loop,) = (s for s in statements(function.body) if isinstance(s, ir.ForStmt))
        visit = loop.loop_var
        choice = function.params[4]
        guards = []
        for stmt in statements(loop.body.stmts):
            if not isinstance(stmt, ir.IfStmt):
                continue
            nodes = tuple(expression_nodes(stmt.condition))
            if any(node.same_as(visit) for node in nodes):
                assert not any(node.same_as(choice) for node in nodes)
                guards.append(stmt.condition)
        assert guards
        return visit, guards

    logical = selected["logical"]
    visit, guards = phase_guards(logical)
    phase_guards(audit["function"])
    # The independent scalar branch adds two equal masks per row case. The
    # recurrent zero-row wait still must distinguish zero and positive rows
    # at the original cut even though the visit restriction is the same.
    cases = [(rows, ordinal) for rows in (0, 4) for ordinal in range(3)]
    assert any(
        {case for case in cases if value(guard, {logical.params[3]: case[0], visit: case[1]})}
        == {(0, 1), (0, 2)}
        for guard in guards
    )
    for rows in (0, 4):
        zero = trace_control(audit["function"], {3: rows, 4: 0})
        positive = trace_control(audit["function"], {3: rows, 4: 1})
        assert zero.trace == positive.trace


@pytest.mark.parametrize("loop_op", ["buffer.full", "buffer.load"])
@pytest.mark.parametrize("read_before_loop", [False, True], ids=["late-read", "early-read"])
def test_finite_vec_guard_operands_must_dominate_command_cut(loop_op, read_before_loop):
    span = ir.Span.unknown()
    index, fp32 = ir.DataType.INDEX, ir.DataType.FP32
    zero, one, three = [ir.ConstInt(n, index, span) for n in (0, 1, 3)]
    offset = ir.MakeTuple([zero, zero], span)
    size = ir.MakeTuple([one, ir.ConstInt(8, index, span)], span)
    source = ir.Var("source", ir.TensorType([1, 8], fp32), span)
    tile_type = ir.BufferType([1, 8], fp32, ir.MemorySpace.Vec)
    scalar_tile, alloc_scalar = placed_tile("scalar_tile", tile_type, 0, span)
    work_tile, alloc_work = placed_tile("work_tile", tile_type, 32, span)
    scalar = ir.Var("scalar", ir.ScalarType(fp32), span)
    visit = ir.Var("visit", ir.ScalarType(index), span)

    def payload(name, args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), span), span)

    def load(tile):
        return payload("buffer.load", [source, offset, size, tile])

    fill = payload("buffer.full", [ir.ConstFloat(1.0, fp32, span), work_tile])
    action_args = fill.expr.args if loop_op == "buffer.full" else [source, offset, size, work_tile]
    loop_body = ir.ControlFlowBody([payload(loop_op, action_args)], [], span)
    loop = ir.ForStmt(visit, zero, three, one, [], loop_body, [], span)
    read = ir.AssignStmt(
        scalar, ir.Call(ir.get_op("buffer.read"), [scalar_tile, offset], scalar.type, span), span
    )
    condition = ir.Gt(scalar, ir.ConstFloat(0.0, fp32, span), ir.DataType.BOOL, span)
    branch = ir.IfStmt(
        condition,
        ir.ControlFlowBody([payload(loop_op, action_args)], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    middle = [read, loop] if read_before_loop else [loop, read]
    body = ir.SeqStmts(
        [alloc_scalar, alloc_work, load(scalar_tile), fill, *middle, branch, ir.ReturnStmt([], span)], span
    )
    worker = ir.Function(
        "worker", [source], [], body, span, ir.FunctionType.AIV, ir_stage=ir.FunctionIRStage.Buffer
    )
    program = ir.Program([worker], "FiniteGuardScope", span)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.UseAfterDef)

    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        inserted = passes.insert_sync()(program)
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)

    assert not passes.PropertyVerifierRegistry.verify(properties, inserted)
    physical = ir.Program([audit["function"]], "FiniteGuardScope", span)
    assert not passes.PropertyVerifierRegistry.verify(properties, physical)
    attempt = next(item for item in audit["attempts"] if item["candidate"] == "exact finite Vec")
    if read_before_loop:
        assert attempt["stage"] == "ready", audit["attempts"]
        assert audit["attempts"][-1]["candidate"] == "exact finite Vec"
        assert inserted.get_function("worker").attrs["autosync_analysis_policy"] == "exact_finite_vec"
        logical = attempt["logical"]
        (logical_loop,) = (stmt for stmt in statements(logical.body) if isinstance(stmt, ir.ForStmt))
        assert any(
            node.same_as(scalar)
            for stmt in statements(logical_loop.body.stmts)
            if isinstance(stmt, ir.IfStmt)
            for node in expression_nodes(stmt.condition)
        )
        counts = static_control(audit["function"])
        assert counts["system.set_flag"] > 0 and counts["system.wait_flag"] > 0
    else:
        assert attempt["stage"] == "logical export"
        assert "guard operands must be available at the command cut" in attempt["reason"]
        assert attempt["logical"] is None
        assert audit["attempts"][-1]["candidate"] == "regional prefixes"


def test_possible_store_to_next_load_requires_fallback():
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        audit = testing.audit_ordinary_sync(finite_vec(separate_output=True), "worker", bind_physical=True)
    finite = next(attempt for attempt in audit["attempts"] if attempt["candidate"] == "exact finite Vec")
    assert finite["stage"] == "analysis"
    assert finite["mathematics"] is None
    assert "outside the mandatory/native closure" in finite["reason"]
    assert audit["attempts"][-1]["candidate"] == "regional prefixes"


def test_unprotected_zero_row_cast_cannot_supply_a_mandatory_byte():
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(finite_vec(unguarded_cast=True), "worker")
    finite = next(attempt for attempt in audit["attempts"] if attempt["candidate"] == "exact finite Vec")
    assert finite["stage"] == "analysis"
    assert finite["mathematics"] is None
    assert "positive" in finite["reason"]


def test_exact_analysis_survives_physical_palette_refusal():
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(finite_vec(), "worker", bind_physical=True, eligible_ids=[])
    finite = next(attempt for attempt in audit["attempts"] if attempt["candidate"] == "exact finite Vec")
    assert finite["stage"] == "physical binding"
    assert finite["mathematics"]["exact_order"]
    assert finite["logical"].attrs["autosync_analysis_policy"] == "exact_finite_vec"


def dispatch_fixture(worker, *, alias_output=False, active_rows=4):
    span = worker.span
    source_ty, weights_ty, output_ty = (param.type for param in worker.params[:3])
    source = ir.Var("source", source_ty, span)
    weights = ir.Var("weights", weights_ty, span)
    output = ir.Var("output", output_ty, span)

    def alloc(tensor):
        shape = ir.MakeTuple(list(tensor.type.shape), span)
        return ir.AssignStmt(tensor, ir.Call(ir.get_op("tensor.create"), [shape], tensor.type, span), span)

    def launch(target):
        params = [source, weights, target, ir.ConstInt(active_rows, ir.DataType.INDEX, span)]
        return ir.EvalStmt(ir.Call(ir.GlobalVar(worker.name), params, ir.VoidType(), span), span)

    calls = [launch(output), *([launch(source)] if alias_output else [])]
    driver = ir.Function(
        "main",
        [],
        [],
        ir.SeqStmts([alloc(source), alloc(weights), alloc(output), *calls, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.Orchestration,
    )
    return ir.Program([worker, driver], "CallerVec", span)


@pytest.mark.parametrize("disjoint", [False, True])
@pytest.mark.parametrize("policy", ["exact", "conservative_prefix"])
def test_captured_exact_demand_revalidates_all_dispatch_origins(disjoint, policy):
    worker = finite_vec(separate_output=True).get_function("worker")
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy=policy, autosync_disjoint_gm=disjoint
    ):
        original = dispatch_fixture(worker)
        audit = testing.audit_ordinary_sync(original, "worker", bind_physical=True)
        exact = audit["attempts"][-1]
        assert exact["candidate"] == "exact caller Vec"
        assert exact["stage"] == "ready"
        assert exact["mathematics"]["exact_order"]
        staged = ir.deserialize(ir.serialize(passes.insert_sync()(original)))
        saved = staged.get_function("worker")
        lowered = passes.lower_sync()(staged).get_function("worker")
        ir.assert_structural_equal(lowered, audit["function"], enable_auto_mapping=True)
        # A new dispatch shares an input and output. Replaying a previously
        # recorded exact plan must not use its stale allocation certificate.
        with pytest.raises(ValueError, match="caller-proved GM separation"):
            passes.lower_sync()(dispatch_fixture(saved, alias_output=True))
        with pytest.raises(ValueError, match="established caller range"):
            passes.lower_sync()(dispatch_fixture(saved, active_rows=0))
        rejected = testing.audit_ordinary_sync(dispatch_fixture(worker, alias_output=True), "worker")
        if policy == "conservative_prefix":
            assert rejected["attempts"][-1]["candidate"] == "regional prefixes"
        else:
            assert rejected["function"] is None
        attempt = next(row for row in rejected["attempts"] if row["candidate"] == "exact caller Vec")
        assert "outside the mandatory/native closure" in attempt["reason"]


def test_audit_binds_the_same_placed_owner_through_the_regional_prefixes_candidate():
    worker = finite_vec().get_function("worker")
    program = dispatch_fixture(worker)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        exact = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
        with pytest.raises(ValueError, match="requires full physical binding"):
            testing.audit_ordinary_sync(program, "worker", schedule_policy=testing.SyncSchedulePolicy())
        explicit = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("auto_boundary", 56, 4096, False),
        )
        assert "schedule" in explicit
        ir.assert_structural_equal(exact["function"], explicit["function"], enable_auto_mapping=True)
        regional = testing.audit_ordinary_sync(
            program, "worker", bind_physical=True, regional_prefixes_with_workspace=False
        )
        unavailable = testing.audit_ordinary_sync(
            program, "worker", bind_physical=True, regional_prefixes_with_workspace=True
        )
        selected = passes.realize_sync()(program).get_function("worker")
    assert exact["attempts"][-1]["candidate"] == "exact finite Vec"
    assert regional["attempts"][-1]["candidate"] == "regional prefixes"
    assert regional["attempts"][-1]["stage"] == "ready", regional["attempts"]
    assert regional["function"].attrs["pypto_autosync"]
    assert regional["attempts"][-1]["logical"].params == exact["attempts"][-1]["logical"].params
    assert unavailable["attempts"][-1]["reason"] == "No qualified row broadcast workspace for this owner"
    assert not unavailable["function"].attrs.get("pypto_autosync", False)
    ir.assert_structural_equal(selected, exact["function"], enable_auto_mapping=True)


def test_caller_row_bounds_are_available_without_using_gm_separation():
    worker = finite_vec().get_function("worker")
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        program = dispatch_fixture(worker)
        audit = testing.audit_ordinary_sync(program, "worker")
        assert audit["attempts"][-1]["candidate"] == "exact finite Vec"
        staged = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        saved = staged.get_function("worker")
        assert "autosync_required_isolated_gm_formals" not in saved.attrs
        with pytest.raises(ValueError, match="established caller range"):
            passes.lower_sync()(dispatch_fixture(saved, active_rows=0))


@pytest.mark.parametrize("encoding", ["python", "python-with-docstring", "msgpack"])
def test_staged_buffer_round_trip_rechecks_the_rebuilt_caller(encoding):
    worker = finite_vec(separate_output=True).get_function("worker")
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        source = dispatch_fixture(worker)
        logical = passes.optimize_sync()(passes.insert_sync()(source))
        leaf = ir.Program([logical.get_function(worker.name)], "StagedVecLeaf", worker.span)
        if encoding == "msgpack":
            restored = ir.deserialize(ir.serialize(leaf))
        else:
            text = leaf.as_python(format=False)
            if encoding == "python-with-docstring":
                text = text.replace(
                    "pl._dump.buffer_ir()", '"""Staged worker."""\n        pl._dump.buffer_ir()', 1
                )
            restored = pl.parse_program(text)
        ir.assert_structural_equal(restored, leaf, enable_auto_mapping=True)

        restored_worker = restored.get_function(worker.name)
        assert restored_worker.ir_stage == ir.FunctionIRStage.Buffer
        restored_program = dispatch_fixture(restored_worker)
        properties = passes.IRPropertySet()
        for property_kind in (
            passes.IRProperty.SSAForm,
            passes.IRProperty.BufferIR,
            passes.IRProperty.LogicalSyncValid,
        ):
            properties.insert(property_kind)
        assert not passes.PropertyVerifierRegistry.verify(properties, restored_program)
        physical = passes.lower_sync()(restored_program)
        baseline = passes.lower_sync()(logical)
        assert physical.get_function(worker.name).attrs["pypto_autosync"]
        ir.assert_structural_equal(physical, baseline, enable_auto_mapping=True)
        assert not passes.PropertyVerifierRegistry.verify(properties, physical)

        with pytest.raises(ValueError, match="caller-proved GM separation"):
            passes.lower_sync()(dispatch_fixture(restored_worker, alias_output=True))
        with pytest.raises(ValueError, match="established caller range"):
            passes.lower_sync()(dispatch_fixture(restored_worker, active_rows=0))


@pytest.mark.parametrize("rows", [[[3, 0, 4], [3, 4, 4]], [[3, 4, 0]], [[9, 0, 4]], [[-2, 1, 2]]])
def test_staged_lower_rejects_malformed_or_conflicting_invocation_facts(rows):
    worker = finite_vec(separate_output=True).get_function("worker")
    key = "autosync_required_dma_offset_facts"
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        logical = passes.insert_sync()(dispatch_fixture(worker)).get_function(worker.name)
        malformed = ir.Function(
            logical.name,
            list(zip(logical.params, logical.param_directions, strict=True)),
            logical.return_types,
            logical.body,
            logical.span,
            logical.func_type,
            attrs={**logical.attrs, key: rows},
            ir_stage=logical.ir_stage,
        )
        relocated = dispatch_fixture(malformed)
        with pytest.raises(ValueError, match="established caller range"):
            passes.lower_sync()(ir.deserialize(ir.serialize(relocated)))


def test_captured_vec_binding_consumes_serialized_logical_uses():
    worker = finite_vec(separate_output=True).get_function("worker")
    program = dispatch_fixture(worker)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        bound = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
        assert bound["attempts"][-1]["candidate"] == "exact caller Vec"
        assert bound["attempts"][-1]["stage"] == "ready"
        scarce = testing.audit_ordinary_sync(program, "worker", bind_physical=True, eligible_ids=[])
        refused = next(row for row in scarce["attempts"] if row["candidate"] == "exact caller Vec")
        assert refused["stage"] == "physical binding"
        assert refused["mathematics"]["exact_order"]
        assert "scarcity" in refused["reason"].lower()

        logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        original = logical.get_function("worker")
        lowered = passes.lower_sync()(logical).get_function("worker")
        assert lowered.attrs["pypto_autosync"]

        class CompleteOneUse(ir.IRMutator):
            changed = False

            def visit_eval_stmt(self, op):
                call = op.expr
                if self.changed or not isinstance(call, ir.Call) or call.op.name != "sync.wait":
                    return op
                token = call.args[0]
                if not isinstance(token.type, ir.SyncTokenType):
                    return op
                completed = ir.Call(
                    ir.get_op("sync.completed"), [], {"pipe": int(token.type.pipe)}, token.type, op.span
                )
                self.changed = True
                return ir.EvalStmt(ir.Call(call.op, [completed], call.kwargs, call.type, op.span), op.span)

        edit = CompleteOneUse()
        edited = edit.visit_function(original)
        assert edit.changed
        modified = passes.lower_sync()(dispatch_fixture(edited)).get_function("worker")
        assert not ir.structural_equal(lowered.body, modified.body)


def test_captured_vec_rejects_an_unknown_scalar_payload_definition():
    worker = finite_vec(separate_output=True).get_function("worker")
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        original = passes.insert_sync()(dispatch_fixture(worker)).get_function("worker")

        class InjectScalarPayload(ir.IRMutator):
            def visit_for_stmt(self, loop):
                # A tagged archived plan still cannot drop an authored
                # scalar-producing payload that the allocator never sees.
                shape = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
                local, alloc = placed_tile("local", shape, 2048, loop.span)
                scalar = ir.Var("sample", ir.ScalarType(ir.DataType.FP32), loop.span)
                point = ir.MakeTuple([ir.ConstInt(0, ir.DataType.INDEX, loop.span)] * 2, loop.span)
                read = ir.Call(ir.get_op("buffer.read"), [local, point], scalar.type, loop.span)
                return ir.SeqStmts([alloc, ir.AssignStmt(scalar, read, loop.span), loop], loop.span)

        modified = InjectScalarPayload().visit_function(original)
        with pytest.raises(ValueError, match="descriptor or pure scalar assignment"):
            passes.lower_sync()(dispatch_fixture(modified))


def block_column_worker(*, use_block_column=True, worker_loop=None, gm_view=None, load_column=8):
    span = ir.Span.unknown()
    index, fp32 = ir.DataType.INDEX, ir.DataType.FP32
    scalar = ir.ScalarType(index)

    def number(n):
        return ir.ConstInt(n, index, span)

    def point(column):
        return ir.MakeTuple([number(0), column], span)

    def payload(op, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(op), list(args), ir.VoidType(), span), span)

    tensor = ir.Var("tensor", ir.TensorType([1, 16], fp32, tensor_view=gm_view), span)
    enabled = ir.Var("enabled", scalar, span)
    block = ir.Var("block", scalar, span)
    block_def = ir.AssignStmt(block, ir.Call(ir.get_op("buffer.get_block_idx"), [], scalar, span), span)
    column = ir.Mul(block, number(8), index, span) if use_block_column else number(0)
    ty = ir.BufferType([1, 8], fp32, ir.MemorySpace.Vec)
    a, alloc_a = placed_tile("a", ty, 0, span)
    b, alloc_b = placed_tile("b", ty, 32, span)
    shape = ir.MakeTuple([number(1), number(8)], span)
    loop_body = [
        payload("buffer.load", tensor, point(number(0)), shape, a),
        payload("buffer.store", a, point(column), shape, tensor),
        ir.IfStmt(
            ir.Gt(enabled, number(0), ir.DataType.BOOL, span),
            ir.ControlFlowBody(
                [
                    payload("buffer.load", tensor, point(number(load_column)), shape, b),
                ],
                [],
                span,
            ),
            ir.ControlFlowBody(span),
            [],
            span,
        ),
    ]
    loop = ir.ForStmt(
        ir.Var("visit", scalar, span),
        block if worker_loop else number(0),
        number(worker_loop[0] if worker_loop else 1),
        number(worker_loop[1] if worker_loop else 1),
        [],
        ir.ControlFlowBody(loop_body, [], span),
        [],
        span,
    )
    return ir.Function(
        "worker",
        [(tensor, ir.ParamDirection.InOut), enabled],
        [],
        ir.SeqStmts(
            [
                alloc_a,
                alloc_b,
                *([block_def] if use_block_column or worker_loop else []),
                loop,
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def launch_block_column_worker(worker, cores):
    span = worker.span

    def forward(name, target, kind, attrs):
        tensor = ir.Var("tensor", worker.params[0].type, span)
        enabled = ir.Var("enabled", worker.params[1].type, span)
        call = ir.Call(ir.GlobalVar(target), [tensor, enabled], ir.VoidType(), span)
        return ir.Function(
            name,
            [(tensor, ir.ParamDirection.InOut), enabled],
            [],
            ir.SeqStmts([ir.EvalStmt(call, span), ir.ReturnStmt([], span)], span),
            span,
            kind,
            attrs=attrs,
        )

    wrapper = forward(
        "wrapper",
        worker.name,
        ir.FunctionType.Spmd,
        {"core_num": ir.ConstInt(cores, ir.DataType.INDEX, span)},
    )
    main = forward("main", wrapper.name, ir.FunctionType.Orchestration, {})
    return ir.Program([worker, wrapper, main], "BlockColumnVec", span)


@pytest.mark.parametrize("load_column", [0, 8])
def test_finite_vec_gm_store_to_guarded_load(load_column):
    # The store writes [0, 32). The conditional load uses a separate UB tile,
    # so only the GM proof can distinguish overlap from adjacent columns.
    def analyze(view):
        worker = block_column_worker(use_block_column=False, gm_view=view, load_column=load_column)
        with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
            audit = testing.audit_ordinary_sync(
                launch_block_column_worker(worker, 1), "worker", bind_physical=True
            )
        return next(a for a in audit["attempts"] if a["candidate"] == "exact finite Vec")

    implicit = analyze(None)
    packed = analyze(ir.TensorView([16, 1], ir.TensorLayout.ND))
    pitched = analyze(ir.TensorView([32, 1], ir.TensorLayout.ND))
    unaligned = analyze(ir.TensorView([31, 1], ir.TensorLayout.ND))
    refused = [unaligned]
    if load_column == 8:
        for attempt in (implicit, packed, pitched):
            assert attempt["stage"] == "ready", attempt["reason"]
        assert implicit["mathematics"]["cases"] == packed["mathematics"]["cases"]
    else:
        refused.extend([implicit, packed, pitched])
    for attempt in refused:
        assert attempt["stage"] == "analysis"
        assert "outside the mandatory/native closure" in attempt["reason"]


@pytest.mark.parametrize("use_block_column", [False, True])
def test_finite_vec_revalidates_launch_bounds_used_in_footprints(use_block_column):
    worker = block_column_worker(use_block_column=use_block_column)
    program = launch_block_column_worker(worker, 1)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker")
        assert audit["attempts"][-1]["candidate"] == "exact finite Vec", audit["attempts"]
        assert audit["attempts"][-1]["stage"] == "ready", audit["attempts"]
        logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        staged = logical.get_function("worker")
        assert passes.lower_sync()(logical).get_function("worker").attrs["pypto_autosync"]

        # Worker 1 writes the same column that the following load reads.
        # The original one-worker proof can omit this completion edge.
        widened = launch_block_column_worker(staged, 2)
        standalone = ir.Program([staged], "StandaloneVec", staged.span)
        for changed in (widened, standalone):
            if use_block_column:
                with pytest.raises(ValueError, match="established caller range"):
                    passes.lower_sync()(changed)
            else:
                assert passes.lower_sync()(changed).get_function("worker").attrs["pypto_autosync"]


def test_worker_relative_visit_preserves_unequal_and_empty_launches():
    program = launch_block_column_worker(block_column_worker(use_block_column=False, worker_loop=(8, 3)), 10)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        trial = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("experimental_worker_visit", boundary_motion=False),
        )
        rolled = testing.lower_sync_schedule(
            trial["attempts"][-1]["logical"],
            block_bounds=(0, 9),
            launch_count=10,
            schedule_policy=testing.SyncSchedulePolicy("guarded", boundary_motion=False),
        )
    attempt = trial["attempts"][-1]
    assert attempt["candidate"] == "exact finite Vec" and attempt["stage"] == "ready", trial["attempts"]
    assert trial["function"].attrs["pypto_autosync"]
    assert any(
        row["mode"] == "experimental_worker_visit" and row["selected"] for row in trial["schedule"]["choices"]
    )
    for worker in range(10):
        for enabled in (0, 1):
            before = trace_control(program.get_function("worker"), {1: enabled}, worker)
            after = trace_control(trial["function"], {1: enabled}, worker)
            # Whole-function ownership adds the terminal barrier after local lowering.
            local = trace_control(rolled["function"], {1: enabled}, worker)
            assert after.trace == [*local.trace, ("system.bar_all", local.payload_count)]
            payloads = [edge[0] for edge in after.trace if not edge[0].startswith("system.")]
            assert payloads == [edge[0] for edge in before.trace]
            checked_payload_calls(
                program.get_function("worker"), trial["function"], {1: enabled}, block_index=worker
            )
            assert after.counts["loop_iterations"] == len(range(worker, 8, 3))
            if worker >= 8:
                assert after.trace == [("system.bar_all", 0)]


def worker_visit_growth_fixture():
    span = ir.Span.unknown()
    index, pipe = ir.DataType.INDEX, ir.PipeType.V

    def number(n):
        return ir.ConstInt(n, index, span)

    def compute(source, target):
        return ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [source, target], ir.VoidType(), span), span)

    enabled = ir.Var("enabled", ir.ScalarType(index), span)
    choice = ir.Gt(enabled, number(0), ir.DataType.BOOL, span)
    visit = ir.Var("visit", enabled.type, span)
    token_type = ir.SyncTokenType(pipe)
    completed = ir.Var("completed", token_type, span)
    captured = ir.Var("captured", token_type, span)
    ready = ir.Var("ready", token_type, span)
    tile_type = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    tile, alloc_tile = placed_tile("tile", tile_type, 0, span)
    result, alloc_result = placed_tile("result", tile_type, 32, span)
    fill = ir.Call(
        ir.get_op("buffer.full"), [ir.ConstFloat(1.0, ir.DataType.FP32, span), tile], ir.VoidType(), span
    )
    seed = ir.IfStmt(
        ir.Lt(visit, number(2), ir.DataType.BOOL, span),
        ir.ControlFlowBody(
            [ir.EvalStmt(fill, span), ir.AssignStmt(captured, sync.record(pipe), span)], [captured], span
        ),
        ir.ControlFlowBody([], [completed], span),
        [ready],
        span,
    )
    # Both masks wait at visits 0 and 1. Only the disabled mask skips visit 2,
    # so BeforeLast matches that mask while the other retains the absolute cut.
    active = ir.Or(choice, ir.Ne(visit, number(2), ir.DataType.BOOL, span), ir.DataType.BOOL, span)
    use = ir.IfStmt(
        active,
        ir.ControlFlowBody([ir.EvalStmt(sync.wait(ready, pipe), span), compute(tile, result)], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    loop = ir.ForStmt(
        visit, number(0), number(4), number(1), [], ir.ControlFlowBody([seed, use], [], span), [], span
    )
    return ir.Function(
        "worker_visit_growth",
        [enabled],
        [],
        ir.SeqStmts(
            [
                alloc_tile,
                alloc_result,
                ir.AssignStmt(completed, sync.completed(pipe), span),
                loop,
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        ir.FunctionType.AIV,
        attrs={"autosync_analysis_policy": "exact_finite_vec"},
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def test_worker_relative_visit_growth_budget_preserves_verified_tape():
    logical = worker_visit_growth_fixture()

    def lower(mode, **budget):
        return testing.lower_sync_schedule(
            logical,
            complete_invocation=True,
            schedule_policy=testing.SyncSchedulePolicy(mode, boundary_motion=False, **budget),
        )

    mode = "experimental_worker_visit"
    guarded = lower("guarded")
    admitted = lower(mode)
    limited = lower(mode, max_extra_control_nodes=0)
    assert admitted["schedule"]["control_growth_debit"] > 0
    assert [r["mode"] for r in admitted["schedule"]["choices"] if r["selected"]] == [mode]
    (refused,) = [r for r in limited["schedule"]["choices"] if r["mode"] == mode]
    assert refused["status"] == "over_budget"
    assert refused["reason"] == "expanded control-node remaining leaf limit"
    assert refused["leaf_before"] == refused["leaf_after"]
    assert limited["physical_cases"][0]["schedule_size_refusals"] == 1
    assert limited["schedule"]["control_growth_debit"] == 0
    assert [r["mode"] for r in limited["schedule"]["choices"] if r["selected"]] == ["guarded"]
    ir.assert_structural_equal(limited["function"], guarded["function"])
    for enabled in (0, 1):
        baseline = trace_control(guarded["function"], {0: enabled})
        assert baseline.counts[ir.get_op("system.bar_v").name] == 2
        assert trace_control(admitted["function"], {0: enabled}).trace == baseline.trace


def optional_visits(*, else_load=False, independent_prefetch=False):
    # Three workers get three, two and two opportunities. The runtime guard
    # can skip the first visit, an interior visit, or every visit.
    span = ir.Span.unknown()
    index = ir.DataType.INDEX
    scalar = ir.ScalarType(index)

    def number(n):
        return ir.ConstInt(n, index, span)

    tensor = ir.Var("tensor", ir.TensorType([1, 8], ir.DataType.FP32), span)
    extent = ir.Var("extent", scalar, span)
    block = ir.Var("block", scalar, span)
    visit = ir.Var("visit", scalar, span)
    tile, alloc = placed_tile("tile", ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec), 0, span)
    origin = ir.MakeTuple([number(0), number(0)], span)
    shape = ir.MakeTuple([number(1), number(8)], span)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    def load():
        return payload("buffer.load", tensor, origin, shape, tile)

    items = [load()]
    allocations = [alloc]
    if independent_prefetch:
        other, alloc_other = placed_tile("other", tile.type, 32, span)
        allocations.append(alloc_other)
        items.append(payload("buffer.load", tensor, origin, shape, other))
    items.append(payload("buffer.add", tile, tile, tile))
    if not independent_prefetch:
        items.append(payload("buffer.store", tile, origin, shape, tensor))
    active = ir.ControlFlowBody(items, [], span)
    predicate = ir.Lt(ir.FloorMod(visit, number(2), index, span), extent, ir.DataType.BOOL, span)
    branch = ir.IfStmt(
        predicate, active, ir.ControlFlowBody([load()] if else_load else [], [], span), [], span
    )
    loop = ir.ForStmt(
        visit, block, number(7), number(3), [], ir.ControlFlowBody([branch], [], span), [], span
    )
    worker = ir.Function(
        "worker",
        [(tensor, ir.ParamDirection.InOut), extent],
        [],
        ir.SeqStmts(
            [
                *allocations,
                ir.AssignStmt(block, ir.Call(ir.get_op("buffer.get_block_idx"), [], scalar, span), span),
                loop,
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return launch_block_column_worker(worker, 3)


def test_optional_visits_have_exact_active_prefixes():
    program = optional_visits()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
        attempt = audit["attempts"][-1]
        assert attempt["candidate"] == "exact finite Vec" and attempt["stage"] == "ready", audit["attempts"]
        math = attempt["mathematics"]
        assert math["active_visit_prefix"] and math["block_bounds"] == (0, 2)
        (maximal,) = math["cases"]
        assert maximal["payloads"] == 9
        assert maximal["demands"] == [(i, i + 1) for i in range(8)]
        logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        assert passes.lower_sync()(logical).get_function("worker").attrs["pypto_autosync"]


def test_finite_vec_shared_phase_tape_keeps_literal_ids_and_inactive_visits():
    program = finite_vec()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        rolled = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("experimental_loop_phase", no_clone=True),
        )
        phase = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("experimental_loop_phase", no_clone=False),
        )
    assert rolled["function"].attrs["pypto_autosync"]
    assert phase["function"].attrs["pypto_autosync"]
    receipt = phase["schedule"]
    assert any(row["mode"] == "experimental_loop_phase" and row["selected"] for row in receipt["choices"]), (
        receipt
    )
    for rows in (0, 1, 4):
        assert (
            trace_control(rolled["function"], {3: rows}).trace
            == trace_control(phase["function"], {3: rows}).trace
        )


def test_else_payload_cannot_be_erased_from_optional_visit_proof():
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        attempts = testing.audit_ordinary_sync(optional_visits(else_load=True), "worker")["attempts"]
    refused = next(x for x in attempts if x["candidate"] == "exact finite Vec")
    assert refused["stage"] == "analysis"


def test_active_visit_wait_cannot_capture_an_independent_prefetch():
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        attempts = testing.audit_ordinary_sync(optional_visits(independent_prefetch=True), "worker")[
            "attempts"
        ]
    refused = next(x for x in attempts if x["candidate"] == "exact finite Vec")
    assert refused["mathematics"]["active_visit_prefix"]
    assert "Uniform active-visit wait would complete an independent issue" in refused["reason"]


def loop_event_fixture(
    *, trips=12, unrelated_prefix=False, independent_first_producer=False, enable_dtype=ir.DataType.INDEX
):
    """Two queues alternate on a reused tile and then hand off to a terminal load."""
    span = ir.Span.unknown()
    index, fp = ir.DataType.INDEX, ir.DataType.FP32
    ix = ir.ScalarType(index)
    v, mte2 = ir.PipeType.V, ir.PipeType.MTE2

    def number(n):
        return ir.ConstInt(n, index, span)

    def coords(*dims):
        return ir.MakeTuple([number(n) for n in dims], span)

    def seq(*stmts):
        return ir.SeqStmts(stmts, span)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    def token(name, pipe):
        return ir.Var(name, ir.SyncTokenType(pipe), span)

    def record(var, pipe):
        return ir.AssignStmt(var, sync.record(pipe), span)

    def wait(var, pipe):
        return ir.EvalStmt(sync.wait(var, pipe), span)

    gm = ir.Var("source", ir.TensorType([1, 8], fp), span)
    enabled = ir.Var("enabled", ir.ScalarType(enable_dtype), span)
    tile_type = ir.BufferType([1, 8], fp, ir.MemorySpace.Vec)
    tile, alloc_tile = placed_tile("tile", tile_type, 0, span)
    local, alloc_local = placed_tile("local", tile_type, 32, span)
    other, alloc_other = placed_tile("other", tile_type, 64, span)

    def load(target):
        return payload("buffer.load", gm, coords(0, 0), coords(1, 8), target)

    def compute(source, target):
        return payload("buffer.abs", source, target)

    init, done, loaded, terminal = (
        token("init", v),
        token("done", v),
        token("loaded", mte2),
        token("terminal", v),
    )
    carry = ir.IterArg("carry", init.type, init, span)
    visit = ir.Var("visit", ix, span)
    reverse_wait = wait(loaded, v)
    compute_source = tile
    if independent_first_producer:
        # The later reverse handoffs protect the incumbent's event reuse.
        # The first V publication has no path from a newly inserted MTE2 wait.
        later = ir.Gt(visit, number(0), ir.DataType.BOOL, span)
        reverse_wait = ir.IfStmt(
            later, ir.ControlFlowBody([reverse_wait], [], span), ir.ControlFlowBody(span), [], span
        )
        compute_source = other
    loop = ir.ForStmt(
        visit,
        number(0),
        number(trips),
        number(1),
        [carry],
        ir.ControlFlowBody(
            [
                wait(carry, mte2),
                load(tile),
                record(loaded, mte2),
                reverse_wait,
                compute(compute_source, local),
                record(done, v),
            ],
            [done],
            span,
        ),
        [token("unused", v)],
        span,
    )
    # This physically disjoint V prefix would be imported at the first MTE2
    # issue if a seed were inserted. That new completion is forbidden.
    prefix = [compute(other, other)] if unrelated_prefix else []
    active = ir.Gt(enabled, ir.ConstInt(0, enable_dtype, span), ir.DataType.BOOL, span)
    return ir.Function(
        "loop_event",
        [gm, enabled],
        [],
        seq(
            alloc_tile,
            alloc_local,
            alloc_other,
            *prefix,
            ir.AssignStmt(init, sync.completed(v), span),
            ir.IfStmt(active, ir.ControlFlowBody([loop], [], span), ir.ControlFlowBody(span), [], span),
            compute(local, other),
            record(terminal, v),
            wait(terminal, mte2),
            load(other),
            ir.ReturnStmt([], span),
        ),
        span,
        ir.FunctionType.AIV,
        attrs={"autosync_analysis_policy": "exact_finite_vec", "pypto.finite_vec_scalar_scans": True},
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def test_rolled_finite_script_accepts_a_typed_scalar_mask_at_its_original_cut():
    policy = testing.SyncSchedulePolicy("guarded", boundary_motion=False)

    def lowered(dtype):
        return testing.lower_sync_schedule(
            loop_event_fixture(enable_dtype=dtype), eligible_ids=[1, 2], schedule_policy=policy
        )["function"]

    index_mask = lowered(ir.DataType.INDEX)
    data_mask = lowered(ir.DataType.INT32)
    for enabled in (-1, 0, 1):
        assert trace_control(data_mask, {1: enabled}).trace == trace_control(index_mask, {1: enabled}).trace


def test_finite_loop_event_boundary_keeps_exact_tape_under_palette_pressure():
    logical = loop_event_fixture()
    optimized = testing.lower_sync_schedule(logical, eligible_ids=[1, 2])["function"]
    guarded = testing.lower_sync_schedule(logical, eligible_ids=[1])["function"]
    without_motion = testing.lower_sync_schedule(
        logical, eligible_ids=[1, 2], schedule_policy=testing.SyncSchedulePolicy(boundary_motion=False)
    )["function"]
    ir.assert_structural_equal(guarded, without_motion)
    for enabled in (0, 1):
        incumbent = trace_control(guarded, {1: enabled})
        candidate = trace_control(optimized, {1: enabled})
        before, original = incumbent.counts, incumbent.trace
        after, actual = candidate.counts, candidate.trace
        assert before["conditions"] - after["conditions"] == 24 * enabled
        assert after["system.set_flag"] - before["system.set_flag"] == 2 * enabled
        assert after["system.wait_flag"] - before["system.wait_flag"] == 2 * enabled
        assert [step for step in actual if len(step) == 2] == [step for step in original if len(step) == 2]
        # Only the rerouted terminal event uses the compatible spare.
        pairs = [
            dict(step[1])
            for step in actual
            if step[0] == "system.set_flag" and dict(step[1])["src_pipe"] == int(ir.PipeType.V)
        ]
        assert [flag["event_id"] for flag in pairs] == [1] * (13 * enabled) + [2]


@pytest.mark.parametrize("boundary_motion", [False, True])
def test_worker_visit_ineligibility_reports_the_final_function_schedule(boundary_motion):
    logical = loop_event_fixture()
    policy = testing.SyncSchedulePolicy("experimental_worker_visit", boundary_motion=boundary_motion)
    result = testing.lower_sync_schedule(logical, eligible_ids=[1, 2], schedule_policy=policy)
    rows = result["schedule"]["choices"]
    (refused,) = [row for row in rows if row["mode"] == "experimental_worker_visit"]
    assert refused["status"] == "ineligible" and not refused["selected"]
    (selected,) = [row for row in rows if row["loop"] == "<function>" and row["selected"]]
    assert selected["mode"] == ("boundary" if boundary_motion else "guarded")
    assert selected["status"] == ("selected" if boundary_motion else "fallback")
    reference = testing.lower_sync_schedule(
        logical,
        eligible_ids=[1, 2],
        schedule_policy=testing.SyncSchedulePolicy(boundary_motion=boundary_motion),
    )
    ir.assert_structural_equal(result["function"], reference["function"])


@pytest.mark.parametrize("trips,unrelated_prefix", [(0, False), (2, False), (12, True)])
def test_finite_loop_event_boundary_refuses_short_or_order_changing_trials(trips, unrelated_prefix):
    logical = loop_event_fixture(trips=trips, unrelated_prefix=unrelated_prefix)
    optimized = testing.lower_sync_schedule(logical, eligible_ids=[1, 2])["function"]
    guarded = testing.lower_sync_schedule(
        logical, eligible_ids=[1, 2], schedule_policy=testing.SyncSchedulePolicy("guarded")
    )["function"]
    ir.assert_structural_equal(optimized, guarded)


def test_finite_loop_event_boundary_requires_first_consumption_to_reach_the_next_publication():
    logical = loop_event_fixture(independent_first_producer=True)
    optimized = testing.lower_sync_schedule(logical, eligible_ids=[1, 2])["function"]
    guarded = testing.lower_sync_schedule(
        logical, eligible_ids=[1, 2], schedule_policy=testing.SyncSchedulePolicy("guarded")
    )["function"]
    ir.assert_structural_equal(optimized, guarded)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
