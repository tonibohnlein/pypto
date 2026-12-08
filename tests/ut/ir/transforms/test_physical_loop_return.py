# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Test opt-in loop-return events over complete physical invocation cuts."""

import pytest
from pypto import ir, testing

from .sync_control_metrics import trace_control
from .sync_cpp_descriptors import profile_descriptors
from .test_exact_finite_vec_sync import loop_event_fixture, placed_tile
from .test_sync_command_control import guarded

pytestmark = pytest.mark.usefixtures("ascend_backend")


def pipeline(
    *,
    prefix=None,
    suffix=False,
    sibling=False,
    skip=False,
    trip_limit=16,
    stride=1,
    builtin=False,
    enclosing=False,
    enclosing_link=None,
    payload_operand=False,
    body_bank_use=False,
    conditional_entry=False,
):
    span, index = ir.Span.unknown(), ir.DataType.INDEX
    scalar = ir.ScalarType(index)
    read_pipe, compute_pipe = ir.PipeType.MTE2, ir.PipeType.V
    rows = 1_000_001 if payload_operand else 1
    gm = ir.Var("source", ir.TensorType([rows, 8], ir.DataType.FP32), span)
    row = ir.Var("row", scalar, span)
    row_alias = ir.Var("row_alias", scalar, span)
    stop_var = ir.Var("stop", scalar, span)
    enabled = ir.Var("enabled", scalar, span)
    start_var = ir.Var("start", scalar, span)
    width = ir.Var("width", scalar, span)
    iv = ir.Var("visit", scalar, span)
    buffer = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    tile, alloc_tile = placed_tile("tile", buffer, 0, span)
    other, alloc_other = placed_tile("other", buffer, 32, span)

    def n(value):
        return ir.ConstInt(value, index, span)

    def payload(name, *operands):
        return ir.EvalStmt(ir.Call(ir.get_op(f"buffer.{name}"), operands, ir.VoidType(), span), span)

    def load(destination):
        origin = ir.MakeTuple([row_alias if payload_operand else n(0), n(0)], span)
        extent = ir.MakeTuple([n(1), n(8)], span)
        return payload("load", gm, origin, extent, destination)

    def compute(destination):
        return payload("abs", destination, destination)

    def flag(name, source, dest, event=0):
        args = {"src_pipe": int(source), "dst_pipe": int(dest), "event_id": event, "core_type": "aiv"}
        return ir.EvalStmt(ir.Call(ir.get_op(f"system.{name}_flag"), [], args, ir.VoidType(), span), span)

    start = n(0) if enclosing else start_var
    step = width if builtin else n(stride)
    later = ir.Gt(iv, start, ir.DataType.BOOL, span)
    stop = stop_var if trip_limit is None else n(trip_limit)
    future = ir.Lt(iv, ir.Sub(stop, step, index, span), ir.DataType.BOOL, span)
    if skip:
        later = ir.And(later, ir.Ne(iv, n(2), ir.DataType.BOOL, span), ir.DataType.BOOL, span)
    definitions = []
    if conditional_entry:
        has_next = ir.Var("has_next", ir.ScalarType(ir.DataType.BOOL), span)
        definitions.append(ir.AssignStmt(has_next, future, span))
        future = has_next
    steps = [
        *definitions,
        guarded(later, flag("wait", compute_pipe, read_pipe)),
        load(tile),
        flag("set", read_pipe, compute_pipe),
        flag("wait", read_pipe, compute_pipe),
    ]
    if enclosing_link == "before_compute":
        # Retire the forward bank across outer visits without ordering the last
        # V payload before the next outer visit's first load.
        steps.append(
            guarded(
                ir.Not(future, ir.DataType.BOOL, span),
                flag("set", compute_pipe, read_pipe, 1),
                flag("wait", compute_pipe, read_pipe, 1),
            )
        )
    if body_bank_use:
        steps.extend((flag("set", compute_pipe, read_pipe), flag("wait", compute_pipe, read_pipe)))
    steps.extend((compute(tile), guarded(future, flag("set", compute_pipe, read_pipe))))
    loop = ir.ForStmt(iv, start, stop, step, [], ir.ControlFlowBody(steps, [], span), [], span)
    body = [alloc_tile, alloc_other]
    if payload_operand:
        body.append(ir.AssignStmt(row_alias, row, span))
    if builtin:
        for result, name in ((start_var, "idx"), (width, "num")):
            query = ir.Call(ir.get_op(f"buffer.get_block_{name}"), [], scalar, span)
            body.append(ir.AssignStmt(result, query, span))
    if enclosing:
        outer = ir.Var("outer", scalar, span)
        inner_steps = [loop]
        if enclosing_link == "after_compute":
            inner_steps += [
                flag("set", compute_pipe, read_pipe, 1),
                flag("wait", compute_pipe, read_pipe, 1),
            ]
        loop = ir.ForStmt(
            outer, n(0), n(2), n(1), [], ir.ControlFlowBody(inner_steps, [], span), [], span
        )
    if prefix == "read":
        body.append(load(other))
    elif prefix == "compute":
        body.append(compute(other))
    if conditional_entry:
        loop = guarded(ir.Ne(enabled, n(0), ir.DataType.BOOL, span), loop)
    body.append(loop)
    if sibling:
        body.extend((compute(other), flag("set", compute_pipe, read_pipe), flag("wait", compute_pipe, read_pipe)))
    if suffix or sibling:
        body.append(load(other))
    if conditional_entry:
        tail = ir.Call(ir.get_op("system.bar_all"), [], {"core_type": "aiv"}, ir.VoidType(), span)
        body.append(ir.EvalStmt(tail, span))
    body.append(ir.ReturnStmt([], span))
    params = [gm] if builtin or enclosing else [gm, start_var]
    if trip_limit is None:
        params.append(stop_var)
    if conditional_entry:
        params.append(enabled)
    if payload_operand:
        params.append(row)
    return ir.Function(
        "physical_vector_pipeline",
        params,
        [],
        ir.SeqStmts(body, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("stride", [1, 3])
@pytest.mark.parametrize("prefix", [None, "read"])
def test_loop_return_dynamic_empty_single_and_many(stride, prefix):
    original = pipeline(prefix=prefix, stride=stride)
    result = testing.qualify_loop_return_schedule(original, parameter_bounds={1: (0, 16)})
    assert result["selected"], result["reason"]
    assert result["invocations"] == (1, stride, 16 - stride)

    for start in (16, 15, 0):
        before = trace_control(original, {1: start})
        after = trace_control(result["function"], {1: start})
        assert [step for step in after.trace if len(step) == 2] == [
            step for step in before.trace if len(step) == 2
        ]
        assert after.counts["system.set_flag"] == before.counts["system.set_flag"] + 2 * (start < 16)
        assert after.counts["system.wait_flag"] == before.counts["system.wait_flag"] + 2 * (start < 16)
        if start == 16:
            assert before.trace == after.trace


@pytest.mark.parametrize("prefix,suffix", [("compute", False), (None, True)])
def test_loop_return_refuses_new_dependencies_at_enclosing_cuts(prefix, suffix):
    original = pipeline(prefix=prefix, suffix=suffix)
    result = testing.qualify_loop_return_schedule(original, parameter_bounds={1: (0, 16)})
    assert not result["selected"]
    assert "payload completion frontier" in result["reason"]
    assert result["function"].same_as(original)


def test_loop_return_one_visit_has_no_reuse_in_the_original_scope():
    original = pipeline()
    result = testing.qualify_loop_return_schedule(original, parameter_bounds={1: (15, 16)})
    assert not result["selected"]
    assert result["invocations"] == (1, 1, 0)
    assert "no recurring visit within the selected event reuse scope" in result["reason"]
    assert result["function"].same_as(original)


def test_loop_return_one_visit_can_recur_in_the_enclosing_scope():
    original = pipeline(enclosing=True, enclosing_link="after_compute", trip_limit=1)
    result = testing.qualify_loop_return_schedule(original)
    assert result["selected"], result["reason"]
    assert result["scope"] == "enclosing loop"
    assert result["invocations"] == (0, 0, 1)


def test_loop_return_zero_trip_does_not_connect_enclosing_payloads():
    original = pipeline(prefix="compute", suffix=True)
    result = testing.qualify_loop_return_schedule(original, parameter_bounds={1: (16, 16)})
    assert not result["selected"]
    assert result["invocations"] == (1, 0, 0)
    assert trace_control(result["function"], {1: 16}).trace == [("buffer.abs", 0), ("buffer.load", 1)]


def test_loop_return_requires_a_distinct_unreserved_bank_for_siblings():
    original = pipeline(sibling=True)
    args = {"parameter_bounds": {1: (0, 16)}, "eligible_ids": [0, 1]}
    assert testing.qualify_loop_return_schedule(original, **args)["selected"]
    reserved = [(ir.PipeType.V, ir.PipeType.MTE2, 1)]
    result = testing.qualify_loop_return_schedule(original, **args, reserved=reserved)
    assert not result["selected"]
    assert "qualified bank" in result["reason"]


def test_loop_return_refuses_skips_and_unqualified_invocation_bounds():
    masked = pipeline(skip=True)
    skipped = testing.qualify_loop_return_schedule(masked, parameter_bounds={1: (0, 16)})
    assert not skipped["selected"]
    assert "first/last visit coverage" in skipped["reason"]
    original = pipeline()
    unbounded = testing.qualify_loop_return_schedule(original)
    assert not unbounded["selected"]
    assert "cannot bound" in unbounded["reason"]


def test_loop_return_omits_payload_only_formal_from_control_cartesian_product():
    original = pipeline(payload_operand=True)
    bounds = {1: (0, 16), 2: (0, 1_000_000)}
    result = testing.qualify_loop_return_schedule(original, parameter_bounds=bounds)
    assert result["selected"], result["reason"]
    assert result["invocations"] == (1, 1, 15)
    assert testing.qualify_loop_return_schedule(original, parameter_bounds={1: bounds[1]})["selected"]
    assert not testing.qualify_loop_return_schedule(original, parameter_bounds={2: bounds[2]})["selected"]


@pytest.mark.parametrize("width,counts", [(7, (0, 0, 7)), (18, (2, 16, 0))])
def test_loop_return_uses_real_dispatch_index_and_width(width, counts):
    original = pipeline(builtin=True)
    result = testing.qualify_loop_return_schedule(
        original, block_bounds=(0, width - 1), launch_count=width
    )
    assert result["selected"] is bool(counts[2]), result["reason"]
    if not counts[2]:
        assert "no recurring visit" in result["reason"]
    assert result["invocations"] == counts
    missing_width = testing.qualify_loop_return_schedule(original, block_bounds=(0, width - 1))
    assert not missing_width["selected"]
    assert "cannot bound" in missing_width["reason"]


@pytest.mark.parametrize("enclosing_link", [None, "after_compute"])
def test_loop_return_compares_original_and_enclosing_reuse_scope(enclosing_link):
    original = pipeline(enclosing=True, enclosing_link=enclosing_link)
    result = testing.qualify_loop_return_schedule(original)
    scope_labels = [label for label, _ in result["candidates"]]
    assert scope_labels == ["outer (enclosing loop)", "visit (original loop)"]
    assert result["selected"] is bool(enclosing_link), result["reason"]
    if enclosing_link:
        assert result["scope"] == "enclosing loop"
    else:
        assert "previous wait completed" in result["reason"]


def pipeline_profile(function, parameters):
    """Check event consumption and the issuing frontier of every pipeline payload."""
    macros = {"buffer.load": "TLOAD", "buffer.abs": "TABS"}
    tape = []
    for op, *operands in trace_control(function, parameters).trace:
        if op in macros:
            tape.append(macros[op])
        elif op == "system.bar_all":
            tape.append("bar ALL")
        else:
            flags = dict(operands[0])
            src = ir.PipeType(flags["src_pipe"]).name
            dst = ir.PipeType(flags["dst_pipe"]).name
            command = {"system.set_flag": "set", "system.wait_flag": "wait"}[op]
            tape.append(f"{command} {src} {dst} {flags['event_id']}")
    payloads, frontiers, profile = profile_descriptors(tape, cube=False)
    assert profile["event_lifetimes"]["unproved"] == 0
    return payloads, frontiers


@pytest.mark.parametrize("stride", [1, 3])
def test_runtime_trip_induction_matches_concrete_event_execution(stride):
    original = pipeline(trip_limit=None, stride=stride, payload_operand=True)
    bounds = {1: (-4, 1_000_000), 2: (0, 1_000_000)}
    result = testing.qualify_loop_return_schedule(original, parameter_bounds=bounds)
    assert result["selected"], result["reason"]
    assert "induct" in result["reason"]
    # The independent finite verifier can also certify the very same IR on a
    # smaller domain containing empty, single and repeated invocations.
    finite = testing.qualify_loop_return_schedule(original, parameter_bounds={1: (0, 2), 2: (0, 8)})
    assert finite["selected"] and all(finite["invocations"]), finite["reason"]
    ir.assert_structural_equal(result["function"], finite["function"])
    for start, stop in ((40, 0), (5, 5), (5, 6), (-4, 8), (8, 301)):
        parameters = {1: start, 2: stop, 3: 19}
        assert pipeline_profile(original, parameters) == pipeline_profile(result["function"], parameters)
        if start >= stop:
            assert trace_control(result["function"], parameters).trace == []


def test_long_single_invocation_uses_the_same_inductive_proof():
    original = pipeline()
    result = testing.qualify_loop_return_schedule(original, parameter_bounds={1: (-1100, -1100)})
    assert result["selected"] and "induct" in result["reason"], result["reason"]
    assert pipeline_profile(original, {1: -1100}) == pipeline_profile(result["function"], {1: -1100})


def test_runtime_trip_induction_preserves_a_bypassed_loop():
    original = pipeline(trip_limit=None, conditional_entry=True)
    result = testing.qualify_loop_return_schedule(
        original, parameter_bounds={1: (0, 512), 2: (0, 512), 3: (0, 1)}
    )
    assert result["selected"], result["reason"]
    for enabled in (0, 1):
        values = {1: 0, 2: 70, 3: enabled}
        assert pipeline_profile(original, values) == pipeline_profile(result["function"], values)
        if not enabled:
            assert trace_control(result["function"], values).trace == [("system.bar_all", 0)]


def test_runtime_trip_induction_requires_nonwrapping_frame_arithmetic():
    maximum = 2**63 - 1
    original = pipeline(trip_limit=None, stride=3)
    result = testing.qualify_loop_return_schedule(
        original, parameter_bounds={1: (maximum - 300, maximum), 2: (maximum, maximum)}
    )
    assert not result["selected"]
    assert result["function"].same_as(original)


@pytest.mark.parametrize("options", [
    {"prefix": "compute"}, {"suffix": True}, {"skip": True}, {"body_bank_use": True},
])
def test_runtime_trip_induction_rejects_unsafe_changes(options):
    original = pipeline(trip_limit=None, **options)
    result = testing.qualify_loop_return_schedule(original, parameter_bounds={1: (0, 512), 2: (0, 512)})
    assert not result["selected"], result["reason"]
    assert result["function"].same_as(original)


def test_valid_incumbent_rejects_enclosing_prime_that_orders_previous_compute():
    original = pipeline(enclosing=True, enclosing_link="before_compute")
    pipeline_profile(original, {})
    result = testing.qualify_loop_return_schedule(original)
    assert not result["selected"]
    assert any(
        scope == "outer (enclosing loop)" and "payload completion frontier" in reason
        for scope, reason in result["candidates"]
    ), result["candidates"]


@pytest.mark.parametrize("trip_limit", [16, None])
def test_enclosing_reuse_with_a_sibling_on_the_same_directional_bank(trip_limit):
    original = pipeline(enclosing=True, enclosing_link="after_compute", sibling=True, trip_limit=trip_limit)
    bounds = {1: (1, 512)} if trip_limit is None else {}
    result = testing.qualify_loop_return_schedule(original, parameter_bounds=bounds, eligible_ids=[0, 1, 2])
    assert result["selected"], result["reason"]
    assert result["scope"] == "enclosing loop"
    for values in ([{1: 1}, {1: 23}] if trip_limit is None else [{}]):
        assert pipeline_profile(original, values) == pipeline_profile(result["function"], values)
    limited = testing.qualify_loop_return_schedule(original, parameter_bounds=bounds, eligible_ids=[0, 1])
    assert not limited["selected"]


def test_loop_return_is_a_post_allocation_opt_in_with_a_structured_receipt():
    logical = loop_event_fixture()
    policy = testing.SyncSchedulePolicy("guarded", boundary_motion=False)
    inputs = {"parameter_bounds": {1: (0, 1)}, "eligible_ids": [1, 2], "schedule_policy": policy}
    incumbent = testing.lower_sync_schedule(logical, **inputs)
    trial = testing.lower_sync_schedule(logical, **inputs, loop_return_trial=True)
    assert "loop_return" not in incumbent
    decision = trial["loop_return"]
    row = trial["schedule"]["choices"][-1]
    assert row["mode"] == "experimental_loop_return"
    assert row["selected"] == decision["selected"]
    assert row["reason"] == decision["reason"]
    if not decision["selected"]:
        ir.assert_structural_equal(incumbent["function"], trial["function"])


@pytest.mark.parametrize("starts", [(0, 16), (0, 512)])
def test_loop_return_refuses_a_native_wait_nested_in_a_return(starts):
    original = pipeline()
    span, index = original.span, ir.DataType.INDEX
    scalar = ir.ScalarType(index)
    wait = ir.Call(
        ir.get_op("system.wait_flag"),
        [],
        {"src_pipe": int(ir.PipeType.V), "dst_pipe": int(ir.PipeType.MTE2), "event_id": 0, "core_type": "aiv"},
        scalar,
        span,
    )
    malformed = ir.Function(
        original.name,
        list(zip(original.params, original.param_directions, strict=True)),
        [scalar],
        ir.SeqStmts([*original.body.stmts[:-1], ir.ReturnStmt([wait], span)], span),
        span,
        original.func_type,
        ir_stage=original.ir_stage,
    )
    result = testing.qualify_loop_return_schedule(malformed, parameter_bounds={1: starts})
    assert not result["selected"]
    assert "nested expression effects" in result["reason"]
