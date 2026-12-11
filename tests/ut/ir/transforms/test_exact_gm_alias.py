# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare unconditional exact demands with independent concrete address assignments."""

import re
from itertools import combinations, product

import pytest
from pypto import codegen, ir, passes, testing
from pypto import language as pl
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.ir.op.distributed import tensor_ops
from pypto.ir.pass_manager import PassManager

from .sync_closed_command_oracle import ClosedCommands, assert_payload_hazards
from .test_compact_sync_analysis import placed_tile
from .test_finite_sync_analysis import closure

pytestmark = pytest.mark.usefixtures("ascend_backend")


def transfer_sequence(trips, *, store_y=True, gm_view=None, readback_row=None, gm_width=8):
    span = ir.Span.unknown()
    fp32 = ir.DataType.FP32
    gm_type = ir.TensorType([4, gm_width], fp32, tensor_view=gm_view)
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


class PitchedCommands(ClosedCommands):
    def __init__(self, function, env, pitch, *, tensor_bases=None):
        super().__init__(function, env, range(8), tensor_bases=tensor_bases)
        self.pitch = pitch

    def bytes(self, operand, rect=None):
        space, base, height, width, item_bytes = self.storage[operand]
        if space != "gm":
            return super().bytes(operand, rect)
        row, col, rows, cols = rect or (0, 0, height, width)
        return frozenset(
            (space, base + (r * self.pitch + c) * item_bytes + byte)
            for r in range(row, row + rows)
            for c in range(col, col + cols)
            for byte in range(item_bytes)
        )


@pytest.mark.parametrize("pitch", [24, 32], ids=["96-byte", "128-byte"])
@pytest.mark.parametrize("readback_row", [1, 2], ids=["overlap", "gap"])
@pytest.mark.parametrize("clamped", [False, True])
def test_pitched_dma_conservative_replay(pitch, readback_row, clamped):
    view = ir.TensorView([pitch, 1], ir.TensorLayout.ND, valid_shape=[4, 8] if clamped else [4, 16])
    leaf = transfer_sequence(1, gm_view=view, readback_row=readback_row, gm_width=16)
    program = ir.Program([leaf], "Pitched", leaf.span)

    original = PitchedCommands(leaf, {}, pitch)
    original.run()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_disjoint_gm=True):
        logical = testing.insert_conservative_prefixes(leaf)
        realized = testing.lower_sync_schedule(logical, eligible_ids=list(range(8)))["function"]
        assert realized.attrs["autosync_analysis_policy"] == "conservative_prefix"
        report = testing.audit_ordinary_sync(program, leaf.name, bind_physical=True)
        assert report["attempts"][0]["candidate"] == "exact geometry"
        assert report["attempts"][0]["stage"] == ("analysis" if clamped else "ready")
    executed = PitchedCommands(realized, {}, pitch)
    order = executed.run()
    assert executed.payloads == original.payloads
    assert_payload_hazards(original.payloads, order)
    edge = (("payload", 3, "C"), ("payload", 4, "I"))
    assert (edge in order) == (readback_row == 1 or clamped)
    assert len(executed.publications) == (2 if readback_row == 1 or clamped else 1)
    if not clamped:
        with passes.PassContext(
            [], enable_pypto_autosync=True, autosync_disjoint_gm=True, autosync_policy="exact"
        ):
            exact = passes.realize_sync()(program)[leaf.name]
        assert exact.attrs["pypto_autosync"]
        replay = PitchedCommands(exact, {}, pitch)
        exact_order = replay.run()
        assert replay.payloads == original.payloads
        assert_payload_hazards(original.payloads, exact_order)
        assert (edge in exact_order) == (readback_row == 1)


def test_pitched_dma_preserves_possible_alias_at_a_distinct_handle():
    pitch = 24
    view = ir.TensorView([pitch, 1], ir.TensorLayout.ND)
    leaf = transfer_sequence(1, gm_view=view, gm_width=16)
    bases = {0: 0, 1: 4096, 2: 4 * pitch}
    with passes.PassContext([], enable_pypto_autosync=True):
        logical = testing.insert_conservative_prefixes(leaf)
        realized = testing.lower_sync_schedule(logical, eligible_ids=list(range(8)))["function"]
    original = PitchedCommands(leaf, {}, pitch, tensor_bases=bases)
    original.run()
    executed = PitchedCommands(realized, {}, pitch, tensor_bases=bases)
    order = executed.run()
    assert executed.payloads == original.payloads
    one_burst = original.payloads[3][3] & original.payloads[4][2]
    assert one_burst == {("gm", byte) for byte in range(192, 224)}
    assert_payload_hazards(original.payloads, order)
    assert (("payload", 3, "C"), ("payload", 4, "I")) in order


@pytest.mark.parametrize("readback_row", [1, 2], ids=["overlap", "gap"])
def test_pitched_dma_retained_child_before_sibling_and_next_overwrite(readback_row):
    pitch = 16
    view = ir.TensorView([pitch, 1], ir.TensorLayout.ND)
    leaf = transfer_sequence(1, gm_view=view, readback_row=readback_row)
    span = leaf.span
    index = ir.DataType.INDEX

    def ci(value):
        return ir.ConstInt(value, index, span)

    def frame(var, stop, body):
        return ir.ForStmt(var, ci(0), stop, ci(1), [], ir.ControlFlowBody(body, [], span), [], span)

    a, b, c, child_load, parent_load, _, child_store, readback, old_store, terminal = leaf.body.stmts
    args = old_store.expr.args
    store = ir.Call(
        old_store.expr.op,
        [args[0], ir.MakeTuple([ci(readback_row), ci(0)], span), args[2], leaf.params[2]],
        ir.VoidType(),
        span,
    )
    trips, visit, inner = (ir.Var(name, ir.ScalarType(index), span) for name in ("trips", "visit", "inner"))
    child = frame(inner, ci(2), [child_load, child_store])
    active = ir.Eq(ir.FloorMod(visit, ci(2), index, span), ci(0), ir.DataType.BOOL, span)
    guard = ir.IfStmt(active, ir.ControlFlowBody([child], [], span), ir.ControlFlowBody(span), [], span)
    outer = frame(
        visit,
        ir.FloorMod(trips, ci(2**30), index, span),
        [parent_load, guard, readback, ir.EvalStmt(store, span)],
    )
    original = ir.Function(
        leaf.name,
        [
            leaf.params[0],
            (leaf.params[1], ir.ParamDirection.InOut),
            (leaf.params[2], ir.ParamDirection.InOut),
            trips,
        ],
        [],
        ir.SeqStmts([a, b, c, outer, terminal], span),
        span,
        leaf.func_type,
        ir_stage=leaf.ir_stage,
    )
    program = ir.Program([original], "PitchedChild", span)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_disjoint_gm=True, autosync_policy="conservative_prefix"
    ):
        evidence = testing.analyze_conservative_sync(original, automatic_children=True)
        (retained,) = evidence["children"]
        assert retained["scope"] == child
        assert retained["entry_qualified"]
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
        assert report["attempts"][0]["stage"] == "analysis"
        assert report["attempts"][-1]["candidate"] == "regional prefixes"
        assert report["attempts"][-1]["stage"] == "ready"
        realized = passes.realize_sync()(program)[original.name]
    assert realized.attrs["pypto_autosync"]
    assert realized.attrs["autosync_retained_child_count"] == 1

    counts = []
    for visits in (0, 1, 2, 3, 5):
        expected = PitchedCommands(original, {3: visits}, pitch)
        expected.run()
        replay = PitchedCommands(realized, {3: visits}, pitch)
        order = replay.run()
        assert replay.payloads == expected.payloads
        assert len(replay.payloads) == 3 * visits + 4 * ((visits + 1) // 2)
        assert_payload_hazards(expected.payloads, order)
        if visits:
            assert ((("payload", 4, "C"), ("payload", 5, "I")) in order) == (readback_row == 1)
            assert (("payload", 5, "C"), ("payload", 6, "I")) in order
        if visits >= 2:
            # At the skipped visit, the preceding write stays live.
            assert (("payload", 6, "C"), ("payload", 8, "I")) in order
            assert (("payload", 8, "C"), ("payload", 9, "I")) in order
        assert replay.barriers == 1
        counts.append(len(replay.publications))
    assert counts == ([0, 8, 11, 19, 30] if readback_row == 1 else [0, 7, 9, 16, 25])


PITCHED_OUTLINED_SOURCE = """
@pl.program
class Probe:
    @pl.function(type=pl.FunctionType.AIV)
    def worker(self, backing: pl.InOut[pl.Tensor[[4, 16], pl.FP32]]):
        x = pl.tile.load(backing, [0, 0], [2, 8], [2, 8])
        updated = pl.tile.store(x, [1, 0], backing)
        y = pl.tile.load(updated, [2, 0], [2, 8], [2, 8])
        final = pl.tile.store(y, [2, 0], updated)

    @pl.function(type=pl.FunctionType.Graph)
    def forward(self, window: pl.InOut[pl.Tensor[[4, 16], pl.FP32]]):
        self.worker(window)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, parent: pl.InOut[pl.Tensor[[6, PITCH], pl.FP32]]):
        window = pl.tensor.slice(parent, [4, 16], [1, 8])
        self.forward(window)
"""


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("pitch", [24, 32])
def test_outlined_window_emits_propagated_pitched_buffer_dma(pitch, tmp_path):
    original = pl.parse_program(PITCHED_OUTLINED_SOURCE.replace("PITCH", str(pitch)))
    with passes.PassContext([], enable_pypto_autosync=True, enable_buffer_ir=True):
        manager = PassManager.get_strategy(ir.OptimizationStrategy.Default)
        program = manager.run_passes(original)
    leaf = program["worker"]
    assert leaf.ir_stage == ir.FunctionIRStage.Buffer
    assert leaf.attrs["pypto_autosync"]
    assert [item.value for item in leaf.params[0].type.tensor_view.stride] == [pitch, 1]
    text = codegen.PTOCodegen().generate(ir.Program([leaf], "Kernel", leaf.span), emit_tile_addr=True)
    stride = re.search(r"(%[A-Za-z0-9_]+) = arith.constant " + str(pitch) + r" : index", text)[1]
    assert f"strides = [{stride}, " in text
    assert text.count("pto.tload ") == text.count("pto.tstore ") == 2
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    source, output = tmp_path / "pitched.pto", tmp_path / "pitched.cpp"
    source.write_text(text)
    _run_ptoas(
        str(source), str(output), ["--pto-level=level3", "--pto-arch=a2", "--enable-insert-sync=false"]
    )
    cpp = output.read_text()
    assert cpp.count("TLOAD(") == cpp.count("TSTORE(") == 2
    assert f"pto::Stride<{2 * pitch}, {2 * pitch}, {2 * pitch}, {pitch}, 1>" in cpp
    assert "pto::Shape<1, 1, 1, 2, 8>" in cpp


def test_shared_outlined_body_declines_different_physical_pitches():
    source = PITCHED_OUTLINED_SOURCE.replace("PITCH", "24").replace(
        "parent: pl.InOut[pl.Tensor[[6, 24], pl.FP32]]",
        "parent: pl.InOut[pl.Tensor[[6, 24], pl.FP32]], other: pl.InOut[pl.Tensor[[6, 32], pl.FP32]]",
    )
    source += "        second = pl.tensor.slice(other, [4, 16], [1, 8])\n        self.forward(second)\n"
    with pytest.raises(ValueError, match="consistent.*stride"):
        passes.optimize_orch_tensors()(pl.parse_program(source))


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
