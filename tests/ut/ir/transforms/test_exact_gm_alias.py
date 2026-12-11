# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare unconditional exact demands with independent concrete address assignments."""

from itertools import combinations, product

import pytest
from pypto import ir, passes, testing
from pypto.ir.op.distributed import tensor_ops

from .sync_closed_command_oracle import ClosedCommands, assert_payload_hazards
from .test_compact_sync_analysis import placed_tile
from .test_finite_sync_analysis import closure

pytestmark = pytest.mark.usefixtures("ascend_backend")


def transfer_sequence(trips, *, store_y=True, gm_view=None, readback_row=None):
    span = ir.Span.unknown()
    fp32 = ir.DataType.FP32
    gm_type = ir.TensorType([4, 8], fp32, tensor_view=gm_view)
    gm = [ir.Var(name, gm_type, span) for name in ("x", "y", "z")]
    tile = ir.BufferType([1, 8], fp32, ir.MemorySpace.Vec)
    buffers, allocations = zip(
        *(placed_tile(name, tile, i * 32, span) for i, name in enumerate(("a", "b", "c"))), strict=True
    )

    def dims(*values):
        return ir.MakeTuple([ir.ConstInt(x, ir.DataType.INDEX, span) for x in values], span)

    body = []
    # Independent UB destinations. The two writes to z use different rows.
    # A shifted base can make either write overlap the later read from x.
    for load, root, row, slot in [
        (True, 0, 0, 0),
        (True, 1, 0, 1),
        (False, 2, 0, 0),
        (False, 2, 1, 0),
        (True, 0, 2, 2) if readback_row is None else (True, 2, readback_row, 2),
        (False, 1, 2, 1),
    ]:
        if not load and root == 1 and not store_y:
            continue
        src, dst = (gm[root], buffers[slot]) if load else (buffers[slot], gm[root])
        call = ir.Call(
            ir.get_op("buffer.load" if load else "buffer.store"),
            [src, dims(row, 0), dims(1, 8), dst],
            ir.VoidType(),
            span,
        )
        body.append(ir.EvalStmt(call, span))
    if trips > 1:
        counter = ir.Var("visit", ir.ScalarType(ir.DataType.INDEX), span)
        start, stop, step = (ir.ConstInt(n, ir.DataType.INDEX, span) for n in (0, trips, 1))
        body = [ir.ForStmt(counter, start, stop, step, [], ir.ControlFlowBody(body, [], span), [], span)]
    body = [*allocations, *body, ir.ReturnStmt([], span)]
    return ir.Function(
        "transfers",
        gm,
        [],
        ir.SeqStmts(body, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("disjoint", [False, True])
@pytest.mark.parametrize("trips", [1, 3])
@pytest.mark.parametrize("explicit", [False, True])
def test_exact_demands_and_realization_under_the_gm_contract(disjoint, trips, explicit):
    view = ir.TensorView([8, 1], ir.TensorLayout.ND) if explicit else None
    leaf = transfer_sequence(trips, gm_view=view)
    program = ir.Program([leaf], "Probe", leaf.span)
    analysis = testing.analyze_placed_sync(leaf, disjoint)
    description = analysis.describe()
    aliases = {i for i, domain in enumerate(description["storage"]) if domain["gm_alias_domain"]}
    assert bool(aliases) != disjoint
    for index in aliases:
        assert analysis.boundary(index, 0, 0) is None
    for i, domain in enumerate(description["storage"]):
        if domain["name"] in {"x", "y", "z"}:
            # With an unknown displacement, another formal can access this
            # byte. A boundary for this formal alone cannot identify its users.
            assert (analysis.boundary(i, 0, 0) is not None) == disjoint

    # Choose every relative displacement that can make any two of the accessed
    # rows overlap, plus separated bases. No compiler alias domains enter the oracle.
    placements = [(0, 4096, 8192)] if disjoint else product((0, 32, 64, 96, 4096), repeat=3)
    edges = set()
    for bases in placements:
        original = ClosedCommands(leaf, {}, range(8), tensor_bases=dict(enumerate(bases)))
        original.run()
        edges.update(original.edges)
        for i, j in combinations(range(len(original.payloads)), 2):
            _, _, ar, aw = original.payloads[i]
            _, _, br, bw = original.payloads[j]
            if aw & (br | bw) or ar & bw:
                edges.add((("payload", i, "C"), ("payload", j, "I")))
    required = closure(original.vertices, edges)
    for i, j in combinations(range(len(original.payloads)), 2):
        relation = (("payload", i, "C"), ("payload", j, "I"))
        sites = len(description["regions"][0]["sites"])
        assert analysis.precedes((0, *divmod(i, sites)), True, (0, *divmod(j, sites)), False) == (
            relation in required
        )
    assert (("payload", 2, "C"), ("payload", 3, "I")) not in required
    assert ((("payload", 3, "C"), ("payload", 4, "I")) in required) != disjoint

    first_binding_refuses = disjoint and trips > 1
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="exact", autosync_disjoint_gm=disjoint
    ):
        logical = passes.insert_sync()(program)
        strict = passes.realize_sync()(program).get_function("transfers")
        if first_binding_refuses:
            # Successive disjoint stores still reuse the same rows across
            # visits. The exact tokens need an unavailable MTE3 barrier.
            with pytest.raises(ValueError, match="Unavailable same-pipe barrier mechanism"):
                passes.lower_sync()(passes.optimize_sync()(logical))
            assert strict.attrs["pypto_autosync"]
            assert strict.attrs["autosync_analysis_policy"] == "exact_finite_vec"
            assert "exact geometry physical binding" in strict.attrs["autosync_recovery"]
            assert required <= ClosedCommands(strict, {}, range(8)).run()
        else:
            assert strict.attrs["pypto_autosync"]

    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=disjoint
    ):
        first = passes.insert_sync()(program)
        ir.assert_structural_equal(first, logical)
        fused = passes.realize_sync()(program).get_function("transfers")
        if first_binding_refuses:
            with pytest.raises(ValueError, match="Unavailable same-pipe barrier mechanism"):
                passes.lower_sync()(passes.optimize_sync()(first))
            report = testing.audit_ordinary_sync(program, "transfers", bind_physical=True)
            attempt = report["attempts"][0]
            assert attempt["stage"] == "physical binding"
            assert isinstance(attempt["mathematics"], testing.CompactSyncAnalysis)
            assert attempt["mathematics"].precedes((0, 0, 0), True, (0, 0, 2), False)
            assert attempt["logical"] is not None
            ir.assert_structural_equal(attempt["logical"].body, first.get_function("transfers").body)
            winner = report["attempts"][-1]
            assert winner["stage"] == "ready"
            assert winner["candidate"] == "exact caller Vec"
            ir.assert_structural_equal(fused, strict)
            recovery = fused.attrs["autosync_recovery"]
            assert "exact geometry physical binding" in recovery
            assert f"Recovered with {winner['candidate']}" in recovery
        else:
            staged = passes.lower_sync()(passes.optimize_sync()(first)).get_function("transfers")
            ir.assert_structural_equal(staged, fused)
    assert fused.attrs["pypto_autosync"], fused.attrs
    assert required <= ClosedCommands(fused, {}, range(8)).run()


@pytest.mark.parametrize("readback_row", [1, 2], ids=["overlap", "disjoint"])
@pytest.mark.parametrize("force_prefix", [False, True], ids=["exact", "conservative"])
def test_packed_dma_executes_same_script(readback_row, force_prefix):
    class Commands(ClosedCommands):
        def physical(self, call):
            script.append((len(self.payloads), call.op.name, dict(call.kwargs)))
            super().physical(call)

    snapshots = []
    for view in (None, ir.TensorView([8, 1], ir.TensorLayout.ND, valid_shape=[4, 8])):
        leaf = transfer_sequence(1, gm_view=view, readback_row=readback_row)
        program = ir.Program([leaf], "Packed", leaf.span)
        with passes.PassContext(
            [], enable_pypto_autosync=True, autosync_policy="exact", autosync_disjoint_gm=True
        ):
            if force_prefix:
                logical = testing.insert_conservative_prefixes(leaf)
                emitted = testing.lower_sync_schedule(logical, eligible_ids=list(range(8)))["function"]
                assert emitted.attrs["autosync_analysis_policy"] == "conservative_prefix"
            else:
                emitted = passes.realize_sync()(program)[leaf.name]
                assert emitted.attrs["pypto_autosync"]
                report = testing.audit_ordinary_sync(program, leaf.name, bind_physical=True)
                assert report["attempts"][-1]["candidate"] == "exact geometry"
        script = []
        replay = Commands(emitted, {}, range(8))
        order = replay.run()
        original = ClosedCommands(leaf, {}, range(8))
        original.run()
        assert replay.payloads == original.payloads
        assert_payload_hazards(original.payloads, order)
        edge = (("payload", 3, "C"), ("payload", 4, "I"))
        assert (edge in order) == (readback_row == 1)
        assert script
        snapshots.append((script, order))
    assert snapshots[0] == snapshots[1]


@pytest.mark.parametrize("disjoint", [False, True])
@pytest.mark.parametrize("policy", ["exact", "conservative_prefix"])
def test_ordinary_logical_candidate_is_independent_of_directional_capacity(disjoint, policy):
    leaf = transfer_sequence(1)
    program = ir.Program([leaf], "NoEvents", leaf.span)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy=policy, autosync_disjoint_gm=disjoint
    ):
        inserted = passes.insert_sync()(program).get_function(leaf.name)
        insertion = testing.audit_ordinary_sync(program, leaf.name, eligible_ids=[])
        assert insertion["function"] is not None
        ir.assert_structural_equal(inserted, insertion["function"])
        assert len(insertion["attempts"]) == 1 and insertion["attempts"][0]["stage"] == "ready"
        report = testing.audit_ordinary_sync(program, leaf.name, bind_physical=True, eligible_ids=[])
        attempt = report["attempts"][0]
        assert attempt["stage"] == "physical binding"
        assert "eligible" in attempt["reason"] or "capacity" in attempt["reason"]
        assert attempt["logical"] is not None
        ir.assert_structural_equal(inserted.body, attempt["logical"].body)
        assert isinstance(attempt["mathematics"], testing.CompactSyncAnalysis)
        assert attempt["mathematics"].precedes((0, 0, 0), True, (0, 0, 2), False)
        assert report["function"] is not None
        assert not report["function"].attrs["pypto_autosync"]
        assert "exact geometry physical binding" in report["function"].attrs["autosync_fallback_reason"]
        ir.assert_structural_equal(report["function"].body, leaf.body)


def test_serialized_exact_plan_rechecks_disjoint_gm():
    leaf = transfer_sequence(1)
    program = ir.Program([leaf], "DifferentAliasContract", leaf.span)
    with passes.PassContext([], autosync_disjoint_gm=True):
        archived = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        passes.lower_sync()(archived)
    with passes.PassContext([], autosync_disjoint_gm=False):
        with pytest.raises(ValueError, match="GM separation"):
            passes.lower_sync()(archived)


def dispatch_transfers(leaf, arguments, caller_type=ir.FunctionType.Orchestration):
    span = leaf.span
    params = [ir.Var(param.name_hint, param.type, span) for param in leaf.params]
    call = ir.Call(ir.GlobalVar(leaf.name), [params[i] for i in arguments], ir.VoidType(), span)
    main = ir.Function(
        "main",
        params,
        [],
        ir.SeqStmts([ir.EvalStmt(call, span), ir.ReturnStmt([], span)], span),
        span,
        caller_type,
    )
    return ir.Program([leaf, main], "CallerAlias", span)


@pytest.mark.parametrize("manual", [False, True], ids=["automatic", "manual"])
@pytest.mark.parametrize("origin", ["distinct", "same-destination", "loop-carried"])
def test_transfer_result_provenance_through_wrapper(manual, origin):
    leaf = transfer_sequence(1, store_y=False)
    span = leaf.span
    forward = dispatch_transfers(leaf, [0, 1, 2], ir.FunctionType.Graph)["main"]
    wrapper = ir.Function("forward", forward.params, [], forward.body, span, ir.FunctionType.Graph)
    x, y, z = [ir.Var(v.name_hint, v.type, span) for v in leaf.params]
    window = ir.Var("remote", ir.DistributedTensorType(z.type.shape, z.type.dtype), span)
    transfer = tensor_ops.get_async_event(y if origin == "same-destination" else z, 0, window)
    pair = ir.Var("transfer_result", transfer.type, span)
    nested = ir.MakeTuple([pair], span)
    packet = ir.Var("packet", nested.type, span)
    destination = ir.TupleGetItemExpr(ir.TupleGetItemExpr(packet, 0, span), 0, span)
    assert isinstance(ir.TupleGetItemExpr(pair, 1, span).type, ir.AsyncEventType)
    selected = ir.Var("destination", destination.type, span)
    bindings = [ir.AssignStmt(selected, destination, span)]
    params = [x, y, z, window]
    if origin == "loop-carried":
        # The initial y reaches the consumer on a skipped loop. Each taken
        # visit replaces the carry with the declared z destination.
        index = ir.ScalarType(ir.DataType.INDEX)
        trips, visit = (ir.Var(name, index, span) for name in ("trips", "visit"))
        params.append(trips)
        carry = ir.IterArg("prior_destination", y.type, y, span)
        zero, one = (ir.ConstInt(i, ir.DataType.INDEX, span) for i in (0, 1))
        last = ir.Var("last_destination", y.type, span)
        bindings.append(
            ir.ForStmt(
                visit, zero, trips, one, [carry], ir.ControlFlowBody([], [selected], span), [last], span
            )
        )
        selected = last
    args = [x, y, selected]
    launch = (
        ir.Submit(ir.GlobalVar(wrapper.name), args, [], ir.ScalarType(ir.DataType.TASK_ID), span)
        if manual
        else ir.Call(ir.GlobalVar(wrapper.name), args, ir.VoidType(), span)
    )
    scope = ir.RuntimeScopeStmt(manual, body=ir.SeqStmts([ir.EvalStmt(launch, span)], span), span=span)
    body = [
        ir.AssignStmt(pair, transfer, span),
        ir.AssignStmt(packet, nested, span),
        *bindings,
        scope,
        ir.ReturnStmt([], span),
    ]
    main = ir.Function("main", params, [], ir.SeqStmts(body, span), span, ir.FunctionType.Orchestration)
    program = ir.Program([main, wrapper, leaf], "ProjectedDestination", span)

    with passes.PassContext([], enable_pypto_autosync=True, autosync_disjoint_gm=True):
        planned = passes.realize_sync()(program)[leaf.name]
    assert planned.attrs["pypto_autosync"]
    aliased = origin != "distinct"
    bases = {1: 4096, 2: 4096} if aliased else {}
    order = ClosedCommands(planned, {}, range(8), tensor_bases=bases).run()
    assert ((("payload", 1, "C"), ("payload", 2, "I")) in order) is aliased


@pytest.mark.parametrize("policy", ["exact", "conservative_prefix"])
def test_disjoint_contract_does_not_override_an_aliased_dispatch(policy):
    leaf = transfer_sequence(1, store_y=False)
    hazard = (("payload", 1, "C"), ("payload", 2, "I"))
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy=policy, autosync_disjoint_gm=True
    ):
        distinct = dispatch_transfers(leaf, [0, 1, 2])
        saved = ir.deserialize(ir.serialize(passes.insert_sync()(distinct))).get_function(leaf.name)
        clean = passes.realize_sync()(distinct).get_function(leaf.name)
        assert hazard not in ClosedCommands(clean, {}, range(8)).run()
        # The load through y and store through z now use the same row of one allocation.
        alias = dispatch_transfers(leaf, [0, 1, 1])
        ordinary = passes.realize_sync()(alias).get_function(leaf.name)
        staged = passes.lower_sync()(passes.optimize_sync()(passes.insert_sync()(alias))).get_function(
            leaf.name
        )
        assert ordinary.attrs["pypto_autosync"]
        ir.assert_structural_equal(staged, ordinary)
        assert hazard in ClosedCommands(ordinary, {}, range(8), tensor_bases={1: 4096, 2: 4096}).run()
        with pytest.raises(ValueError, match="caller-proved GM separation"):
            passes.lower_sync()(dispatch_transfers(saved, [0, 1, 1]))
        with pytest.raises(ValueError, match="caller-proved GM separation"):
            passes.lower_sync()(dispatch_transfers(saved, [0, 1, 2], ir.FunctionType.Opaque))


def test_explicit_child_rechecks_disjoint_gm_at_both_boundaries():
    leaf = transfer_sequence(2)
    program = ir.Program([leaf], "DifferentChildAliasContract", leaf.span)
    scope = leaf.body.stmts[-2]
    with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=True):
        child = passes.prepare_eventful_sync_children(leaf, [scope])[0]
        logical = passes.insert_sync(eventful_children=[child])(program)
        with pytest.raises(ValueError, match="original disjoint GM contract"):
            passes.insert_sync(eventful_children=[child])(dispatch_transfers(leaf, [0, 1, 1]))
    with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=False):
        with pytest.raises(ValueError, match="original disjoint GM contract"):
            passes.insert_sync(eventful_children=[child])(program)
        with pytest.raises(ValueError, match="GM separation"):
            passes.lower_sync()(ir.deserialize(ir.serialize(logical)))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
