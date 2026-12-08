# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Blocking local scalar values remain payloads through prefix/token lowering."""

import pytest
from pypto import codegen, ir, passes, testing
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.pypto_core import ir as core_ir

from .sync_closed_command_oracle import ClosedCommands
from .test_runtime_valid_broadcast import diagnostics

pytestmark = pytest.mark.usefixtures("ascend_backend")


def scalar_payload_fixture(point="static", view="direct", stage=ir.FunctionIRStage.Buffer):
    span = ir.Span.unknown()
    index, fp = ir.DataType.INDEX, ir.DataType.FP32

    def ci(v):
        return ir.ConstInt(v, index, span)

    def tup(values):
        return ir.MakeTuple([ci(v) for v in values], span)

    def var(name, ty):
        return ir.Var(name, ty, span)

    def call(name, args, ty=None):
        return ir.Call(ir.get_op(name), args, ty or ir.VoidType(), span)

    def op(name, args):
        return ir.EvalStmt(call(name, args), span)

    a, out = [var(name, ir.TensorType([2, 8], fp)) for name in ("a", "out")]
    count, visits = [var(name, ir.ScalarType(index)) for name in ("count", "visits")]
    local = ir.BufferType([2, 8], fp, ir.MemorySpace.Vec)
    x = var("x", local)
    carrier = x
    before = []
    if view != "direct":
        # Both view descriptors have 16 elements. Their actual source rows
        # have a 64-byte pitch and cannot be flattened using the 32-byte pitch.
        parent = var("parent", ir.BufferType([2, 16], fp, ir.MemorySpace.Vec))
        carrier = var("narrow", local)
        before = [
            ir.AssignStmt(parent, call("buffer.alloc", [tup([]), ci(64)], parent.type), span),
            ir.AssignStmt(carrier, call("buffer.subview", [parent, tup([0, 0])], carrier.type), span),
        ]
        if view == "relabel":
            reshaped = var("relabelled", ir.BufferType([1, 16], fp, ir.MemorySpace.Vec))
            before.append(ir.AssignStmt(reshaped, call("buffer.reshape", [carrier], reshaped.type), span))
            carrier = reshaped
    coordinates = ir.MakeTuple([ci(0), count if point == "unbounded" else ci(0)], span)
    scalar = var("loaded_control", ir.ScalarType(fp))
    body = ir.ControlFlowBody(
        [
            ir.AssignStmt(scalar, call("buffer.read", [carrier, coordinates], scalar.type), span),
            ir.IfStmt(
                ir.Gt(scalar, ir.ConstFloat(0.0, fp, span), ir.DataType.BOOL, span),
                ir.ControlFlowBody(
                    [op("buffer.write", [carrier, coordinates, ir.ConstFloat(-1.0, fp, span)])], [], span
                ),
                ir.ControlFlowBody(
                    [op("buffer.write", [carrier, coordinates, ir.ConstFloat(1.0, fp, span)])], [], span
                ),
                [],
                span,
            ),
            op("buffer.store", [x, tup([0, 0]), tup([2, 8]), out]),
        ],
        [],
        span,
    )
    inner = ir.ForStmt(var("i", ir.ScalarType(index)), ci(0), count, ci(1), [], body, [], span)
    outer = ir.ForStmt(
        var("visit", ir.ScalarType(index)),
        ci(0),
        visits,
        ci(1),
        [],
        ir.ControlFlowBody([inner], [], span),
        [],
        span,
    )
    return ir.Function(
        "scalar_payload",
        [a, (out, ir.ParamDirection.InOut), count, visits],
        [out.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(x, call("buffer.alloc", [tup([]), ci(0)], local), span),
                op("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                *before,
                outer,
                op("buffer.store", [x, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], span),
            ],
            span,
        ),
        span,
        ir.FunctionType.AIV,
        ir_stage=stage,
    )


def scalar_pipeline(optimize):
    source = scalar_payload_fixture()
    program = ir.Program([source], "ScalarPayload", source.span)
    with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=True):
        logical = passes.insert_sync()(program)
        if optimize:
            logical = passes.optimize_sync()(logical)
    # Reparse the actual tokens: no insertion-time readiness sidecar may be
    # required to implement the original scalar definition and branch.
    logical = ir.deserialize(ir.serialize(logical))
    assert isinstance(logical, ir.Program)
    with passes.PassContext([], autosync_disjoint_gm=True):
        physical = passes.lower_sync()(logical)
    return logical, physical


def _scalar_scan_fixture(refill_in_scan):
    span = ir.Span.unknown()
    index, fp = ir.DataType.INDEX, ir.DataType.FP32
    gm = ir.TensorType([1, 8], fp)
    local = ir.BufferType([1, 8], fp, ir.MemorySpace.Vec)
    source = ir.Var("source", gm, span)
    refill = ir.Var("refill", gm, span)
    count = ir.Var("count", ir.ScalarType(index), span)
    visits = ir.Var("visits", ir.ScalarType(index), span)
    tile = ir.Var("tile", local, span)
    alias = ir.Var("alias", local, span)
    scalar = ir.Var("element", ir.ScalarType(fp), span)

    def ci(number):
        return ir.ConstInt(number, index, span)

    def tup(*numbers):
        return ir.MakeTuple([ci(number) for number in numbers], span)

    def call(name, args, result=None):
        return ir.Call(ir.get_op(name), args, result or ir.VoidType(), span)

    def load(argument, target):
        return ir.EvalStmt(call("buffer.load", [argument, tup(0, 0), tup(1, 8), target]), span)

    def seq(*statements):
        return ir.SeqStmts(statements, span)

    def loop(name, stop, body):
        iv = ir.Var(name, ir.ScalarType(index), span)
        return ir.ForStmt(iv, ci(0), stop, ci(1), [], ir.ControlFlowBody(body, [], span), [], span)

    scan_body = [ir.AssignStmt(scalar, call("buffer.read", [tile, tup(0, 0)], scalar.type), span)]
    if refill_in_scan:
        negative = ir.Lt(scalar, ir.ConstFloat(0.0, fp, span), ir.DataType.BOOL, span)
        scan_body.append(
            ir.IfStmt(
                negative,
                ir.ControlFlowBody([load(refill, alias)], [], span),
                ir.ControlFlowBody(span),
                [],
                span,
            )
        )
    scan = loop("column", count, scan_body)
    outer = loop("invocation", visits, [load(source, tile), scan, load(refill, alias)])
    # The two independent descriptors intentionally bind the same placed bytes.
    allocations = [
        ir.AssignStmt(var, call("buffer.alloc", [tup(), ci(0)], local), span) for var in (tile, alias)
    ]
    return ir.Function(
        "scalar_scan",
        [source, refill, count, visits],
        [],
        seq(*allocations, outer, ir.ReturnStmt([], span)),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("refill_in_scan", [False, True])
@pytest.mark.parametrize("count,visits", [(0, 0), (0, 2), (1, 1), (4, 2)])
@pytest.mark.parametrize("initial", [-1.0, 1.0])
def test_scalar_scan_readiness_is_retained_only_for_stable_storage(refill_in_scan, count, visits, initial):
    source = _scalar_scan_fixture(refill_in_scan)
    program = ir.Program([source], "ScalarScan", source.span)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        analysis = testing.analyze_conservative_sync(source)
        logical = passes.optimize_sync()(passes.insert_sync()(program))
    (site,) = [row for row in analysis["sites"] if row["operation"].op.name == "buffer.read"]
    assert site["entry_only_source_pipes"] == ([] if refill_in_scan else [ir.PipeType.MTE2])
    logical = ir.deserialize(ir.serialize(logical))
    assert isinstance(logical, ir.Program)
    (logical_owner,) = logical.functions.values()
    with passes.PassContext([], enable_pypto_autosync=True):
        (physical_owner,) = passes.lower_sync()(logical).functions.values()

    inputs = {
        ("gm", offset): float(sign)
        for start, sign in [(0, initial), (4096, 1.0)]
        for offset in range(start, start + 32)
    }
    states = [
        ClosedCommands(f, {2: count, 3: visits}, range(8), scalar_memory=inputs)
        for f in (source, logical_owner, physical_owner)
    ]
    for state in states:
        state.run()
    original, inserted, emitted = states
    assert original.payloads == inserted.payloads == emitted.payloads
    assert original.scalar_memory == inserted.scalar_memory == emitted.scalar_memory
    readiness = ("acquire", ir.PipeType.MTE2, ir.PipeType.S)
    expected_pairs = visits * (count if refill_in_scan else int(count > 0))
    assert inserted.trace.count(readiness) == expected_pairs
    # The later writer acquires reader completion in the opposite direction.
    # Its physical return acknowledgment adds one MTE2-to-S pair per outer visit.
    assert emitted.trace.count(readiness) == expected_pairs + visits
    for i, (_, _, reads, writes) in enumerate(original.payloads):
        for j, (_, _, earlier_reads, earlier_writes) in enumerate(original.payloads[:i]):
            if earlier_writes & (reads | writes) or earlier_reads & writes:
                assert (("payload", j, "C"), ("payload", i, "I")) in emitted.order
    if refill_in_scan:
        assert sum(call.op.name == "buffer.load" for call, *_ in emitted.calls) == visits * (
            2 + int(count > 0 and initial < 0)
        )
    if visits > 1 and count:
        assert emitted.reuses


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize("count,visits", [(0, 0), (0, 2), (1, 1), (3, 1), (1, 3), (3, 2)])
@pytest.mark.parametrize("initial", [-1.0, 1.0])
def test_scalar_control_matching_coverage_and_counter_resets(optimize, count, visits, initial):
    logical, physical = scalar_pipeline(optimize)
    first = next(iter(logical.functions.values()))
    second = next(iter(physical.functions.values()))
    inputs = {("gm", i): initial for i in range(64)}
    before = ClosedCommands(first, {2: count, 3: visits}, range(6), scalar_memory=inputs)
    after = ClosedCommands(second, {2: count, 3: visits}, range(6), scalar_memory=inputs)
    expected, actual = before.run(), after.run()
    assert before.payloads == after.payloads
    assert before.scalar_memory == after.scalar_memory
    common = {node for node in before.vertices if node[0] == "payload"}
    assert {(a, b) for a, b in expected if a in common and b in common} == {
        (a, b) for a, b in actual if a in common and b in common
    }
    for i, (_, _, reads, writes) in enumerate(after.payloads):
        for j in range(i):
            _, _, r, w = after.payloads[j]
            if w & (reads | writes) or r & writes:
                assert (("payload", j, "C"), ("payload", i, "I")) in actual
    reads = [entry[0] for entry in after.payloads if entry[0][0] == ir.get_op("buffer.read").name]
    assert len(reads) == count * visits
    assert not any(a == b for a, b in actual)
    assert all(pair in actual for pair in after.reuses)
    assert all(ids <= set(range(6)) for ids in after.ids.values())


@pytest.mark.ptoas_compile
def test_scalar_payload_cpp_and_existing_native_scalar_rule(tmp_path):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    _, physical = scalar_pipeline(True)
    source, output = tmp_path / "scalar.pto", tmp_path / "scalar.cpp"
    text = codegen.PTOCodegen().generate(physical, emit_tile_addr=True, emit_source_loc=False)
    assert "pto.tgetval" in text and "pto.tsetval" in text
    source.write_text(text)
    _run_ptoas(str(source), str(output), ["--pto-level=level3", "--pto-arch=a2", "--enable-insert-sync=true"])
    cpp = output.read_text()
    assert ".GetValue(" in cpp and ".SetValue(" in cpp
    assert "pipe_barrier(PIPE_S)" not in cpp


def test_scalar_payload_rejects_unknown_metadata_or_nonlocal_storage():
    span = ir.Span.unknown()
    coords = ir.MakeTuple([ir.ConstInt(0, ir.DataType.INDEX, span)] * 2, span)
    for space, valid in [(ir.MemorySpace.Mat, [2, 8]), (ir.MemorySpace.Vec, [-1, 8])]:
        descriptor = ir.BufferType([2, 8], ir.DataType.FP32, space, valid_shape=valid)
        source = ir.Var("source", descriptor, span)
        with pytest.raises(ValueError, match="Buffer scalar"):
            core_ir._create_internal_op_call("buffer.read", [source, coords], {}, span)


@pytest.mark.parametrize("stage", [ir.FunctionIRStage.Buffer, ir.FunctionIRStage.Functional])
@pytest.mark.parametrize(
    "point,view,reason",
    [
        ("unbounded", "direct", "proved in-range point"),
        ("static", "subview", "require dense physical row pitch"),
        ("static", "relabel", "require dense physical row pitch"),
    ],
)
def test_raw_scalar_points_check_lexical_range_and_inherited_pitch(stage, point, view, reason):
    function = scalar_payload_fixture(point, view, stage)
    if stage == ir.FunctionIRStage.Buffer:
        assert any(reason in issue.message for issue in diagnostics(function))
    with pytest.raises(ValueError, match=reason):
        codegen.PTOCodegen().generate(ir.Program([function], "RawScalarPoint", function.span))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
