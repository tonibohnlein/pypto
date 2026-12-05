# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exact serial demand from original Vec footprints, including optional visits."""

from itertools import combinations

import pytest
from pypto import ir, passes, testing

from .sync_closed_command_oracle import ClosedCommands
from .test_compact_sync_analysis import placed_tile

pytestmark = pytest.mark.usefixtures("ascend_backend")


def fixture(*, suffix=None, separate=False, same_pipe=False, pairs=1):
    span = ir.Span.unknown()
    index = ir.DataType.INDEX
    fp32 = ir.DataType.FP32

    def constant(value):
        return ir.ConstInt(value, index, span)

    def coordinate(name):
        return ir.Var(name, ir.ScalarType(index), span)

    def call(name, arguments):
        return ir.EvalStmt(ir.Call(ir.get_op(name), arguments, ir.VoidType(), span), span)

    output = ir.Var("output", ir.TensorType([4, 8], fp32), span)
    source = ir.Var("input", output.type, span)
    local_type = ir.BufferType([1, 8], fp32, ir.MemorySpace.Vec)
    slot, allocation = placed_tile("slot", local_type, 0, span)
    sink, other = placed_tile("sink", local_type, 32, span) if separate else (slot, None)
    shape = ir.MakeTuple([constant(1), constant(8)], span)
    iv = coordinate("i")
    out_row = coordinate("out_row")
    params = [(output, ir.ParamDirection.Out), out_row]
    if suffix is not None:
        threshold = coordinate("threshold")
        params.append(threshold)
        producer = call("buffer.full", [ir.ConstFloat(0, fp32, span), slot])
    else:
        in_row = coordinate("in_row")
        params.extend([source, in_row])
        producer = call("buffer.load", [source, ir.MakeTuple([in_row, constant(0)], span), shape, slot])
    consumer = (
        call("buffer.full", [ir.ConstFloat(1, fp32, span), sink])
        if same_pipe
        else call("buffer.store", [sink, ir.MakeTuple([out_row, constant(0)], span), shape, output])
    )
    active = [producer, consumer]
    for _ in range(1, pairs):
        active.extend(call(stmt.expr.op.name, stmt.expr.args) for stmt in (producer, consumer))
    if suffix is not None:
        # A punctured activation cannot use the previous physical visit as the
        # previous payload. It must never receive this exact certificate.
        condition = suffix(threshold, iv, ir.DataType.BOOL, span)
        active = [
            ir.IfStmt(condition, ir.ControlFlowBody(active, [], span), ir.ControlFlowBody(span), [], span)
        ]
    loop = ir.ForStmt(
        iv, constant(2), constant(10), constant(2), [], ir.ControlFlowBody(active, [], span), [], span
    )
    body = [allocation, *([other] if other is not None else []), loop, ir.ReturnStmt([], span)]
    return ir.Function(
        "serial_chain",
        params,
        [],
        ir.SeqStmts(body, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def test_exact_local_chain_covers_every_guarded_suffix_and_no_extra_pairs():
    original = fixture(suffix=ir.Le)
    program = ir.Program([original], "ExactLocalChain", original.span)
    with passes.PassContext([], enable_pypto_autosync=True):
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
        logical = passes.insert_sync()(program)
        round_trip = ir.deserialize(ir.serialize(logical))
        physical = passes.lower_sync()(passes.optimize_sync()(round_trip)).get_function(original.name)
    attempt = report["attempts"][-1]
    assert (attempt["candidate"], attempt["stage"]) == ("exact local chain", "ready"), report["attempts"]
    ir.assert_structural_equal(physical, report["function"])
    mathematics = attempt["mathematics"]
    assert isinstance(mathematics, dict) and mathematics["activation"] is not None
    assert [(item["distance"], item["conflicting_bytes"]) for item in mathematics["demands"]] == [
        (1, (0, 32)),
        (0, (0, 32)),
    ]
    owner = round_trip.get_function(original.name)
    archive = testing.freeze_closed_prefix_sync_plan(owner, complete_invocation=True)
    rebound = testing.emit_closed_prefix_sync_plan(owner, archive, complete_invocation=True)
    for threshold in range(-1, 11):
        parameters = {1: 0, 2: threshold}
        assert_order(original, logical.get_function(original.name), parameters, count_pairs=True)
        assert_order(original, physical, parameters, count_pairs=True)
        assert_order(original, rebound, parameters, count_pairs=True)


def assert_order(original, synchronized, parameters, tensor_bases=None, *, count_pairs=False):
    unsynchronized = ClosedCommands(original, parameters, range(8), tensor_bases=tensor_bases)
    unsynchronized.run()
    actual = ClosedCommands(synchronized, parameters, range(8), tensor_bases=tensor_bases)
    order = actual.run()
    assert actual.payloads == unsynchronized.payloads
    assert actual.descriptors == unsynchronized.descriptors
    payload_count = len(actual.payloads)
    required = {
        (("payload", source, "C"), ("payload", target, "I"))
        for source, target in combinations(range(payload_count), 2)
    }
    observed = {
        (source, target)
        for source, target in order
        if source[0] == target[0] == "payload" and source[2] == "C" and target[2] == "I"
    }
    assert observed == required
    if count_pairs:
        assert len(actual.acquisitions) == max(0, payload_count - 1)


def test_exact_local_chain_is_independent_of_gm_alias_and_event_binding():
    original = fixture()
    program = ir.Program([original], "ExactLocalChain", original.span)
    with passes.PassContext([], enable_pypto_autosync=True):
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
        refused = testing.audit_ordinary_sync(program, original.name, bind_physical=True, eligible_ids=[])
    assert report["attempts"][-1]["candidate"] == "exact local chain", report["attempts"]
    assert report["attempts"][-1]["stage"] == "ready", report["attempts"]
    attempt = next(item for item in refused["attempts"] if item["candidate"] == "exact local chain")
    assert (attempt["candidate"], attempt["stage"]) == ("exact local chain", "physical binding")
    assert attempt["mathematics"] is not None and attempt["logical"] is not None
    for item in refused["attempts"]:
        if item["candidate"] == "exact structured chain" and item["mathematics"] is not None:
            assert item["stage"] == "physical binding" and item["logical"] is not None
    assert not refused["function"].attrs["pypto_autosync"]
    ir.assert_structural_equal(refused["function"].body, original.body)
    for bases in (None, {0: 0, 2: 0}, {0: 0, 2: 32}):
        for row in range(4):
            assert_order(original, report["function"], {1: row, 3: 3 - row}, bases, count_pairs=True)


@pytest.mark.parametrize("pairs", [1, 2])
def test_reloaded_chain_respects_directional_native_claims_at_the_original_cuts(pairs):
    original = fixture(suffix=ir.Le, pairs=pairs)
    program = ir.Program([original], "ChainWithReservation", original.span)
    with passes.PassContext([], enable_pypto_autosync=True):
        owner = ir.deserialize(ir.serialize(passes.insert_sync()(program))).get_function(original.name)
    forward = (ir.PipeType.V, ir.PipeType.MTE3)
    reverse = forward[::-1]
    claims = [(*forward, 2), (*reverse, 5)]
    palette = [2, 5, 6]
    placed = testing.lower_sync_schedule(owner, eligible_ids=palette, native_reserved_ids=claims)["function"]
    for threshold in (2, 6, 12):
        params = {1: 0, 2: threshold}
        assert_order(original, placed, params, count_pairs=True)
        trace = ClosedCommands(placed, params, palette)
        trace.run()
        if trace.payloads:
            assert trace.ids[forward] == set([5, 6][:pairs])
            assert trace.ids[reverse] == set([2, 6][:pairs])
    with pytest.raises(ValueError, match="directional event"):
        testing.lower_sync_schedule(owner, eligible_ids=[2], native_reserved_ids=claims)


@pytest.mark.parametrize(
    "options", [{"suffix": ir.Ne}, {"separate": True}, {"suffix": ir.Le, "same_pipe": True}]
)
def test_refuses_chain_with_a_missing_adjacency_proof(options):
    original = fixture(**options)
    program = ir.Program([original], "ExactLocalChain", original.span)
    with passes.PassContext([], enable_pypto_autosync=True):
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
    assert all(attempt["candidate"] != "exact local chain" for attempt in report["attempts"])


@pytest.mark.parametrize("trips", [0, 1])
def test_standalone_archive_with_at_most_one_source_visit(trips):
    class Shorten(ir.IRMutator):
        def visit_for_stmt(self, loop):
            stop = ir.ConstInt(loop.start.value + trips * loop.step.value, ir.DataType.INDEX, loop.span)
            return ir.ForStmt(loop.loop_var, loop.start, stop, loop.step, [], loop.body, [], loop.span)

    original = fixture(suffix=ir.Le)
    program = ir.Program([original], "ExactLocalChain", original.span)
    with passes.PassContext([], enable_pypto_autosync=True):
        logical = passes.insert_sync()(program).get_function(original.name)
    shortened = Shorten().visit_function(logical)
    archive = testing.freeze_closed_prefix_sync_plan(shortened, complete_invocation=True)
    rebound = testing.emit_closed_prefix_sync_plan(shortened, archive, complete_invocation=True)
    assert_order(Shorten().visit_function(original), rebound, {1: 0, 2: 2}, count_pairs=True)


@pytest.mark.parametrize("mutation", ["history guard", "activation formal binding"])
def test_standalone_archive_rechecks_the_actual_history_guard(mutation):
    original = fixture(suffix=ir.Le)
    program = ir.Program([original], "ExactLocalChain", original.span)
    with passes.PassContext([], enable_pypto_autosync=True):
        logical = passes.insert_sync()(program).get_function(original.name)
    span = logical.span
    allocation, loop, terminal = logical.body.stmts
    (branch,) = loop.body.stmts.stmts
    history, *straight_line = branch.then_body.stmts.stmts
    assert isinstance(history.condition, ir.And)
    if mutation == "history guard":
        prefix = [ir.IfStmt(ir.ConstBool(False, span), history.then_body, ir.ControlFlowBody(span), [], span)]
    else:
        threshold = logical.params[2]
        rebind = ir.AssignStmt(threshold, ir.ConstInt(1000, ir.DataType.INDEX, span), span)
        prefix = [rebind, history]
    replacement = ir.IfStmt(
        branch.condition, branch.then_body.with_stmts([*prefix, *straight_line]), branch.else_body, [], span
    )
    damaged_loop = ir.ForStmt(
        loop.loop_var,
        loop.start,
        loop.stop,
        loop.step,
        [],
        loop.body.with_stmts([replacement]),
        [],
        span,
    )
    damaged = ir.Function(
        logical.name,
        list(zip(logical.params, logical.param_directions, strict=True)),
        logical.return_types,
        ir.SeqStmts([allocation, damaged_loop, terminal], span),
        span,
        type=logical.func_type,
        attrs=dict(logical.attrs),
        ir_stage=logical.ir_stage,
    )
    assert damaged.attrs["autosync_analysis_policy"] == "exact_local_chain"
    archive = testing.freeze_closed_prefix_sync_plan(damaged, complete_invocation=True)
    rebound = testing.emit_closed_prefix_sync_plan(damaged, archive, complete_invocation=True)
    actual = ClosedCommands(rebound, {1: 0, 2: 2}, range(8))
    actual.run()
    # With the real reverse handoff disabled, each forward publication needs
    # its own acknowledgment to reuse the same event bank on the next visit.
    assert len(actual.acquisitions) == len(actual.payloads) == 8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
