# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Slot recognition checks; no reduction is inferred from successful import."""

import pytest
from pypto import backend, codegen, ir, passes, testing
from pypto import language as pl
from pypto._function_attrs import PYPTO_AUTOSYNC_ATTR
from pypto.ir.pass_manager import PassManager

from .buffer_test_utils import calls
from .sync_closed_command_oracle import ClosedCommands, assert_payload_hazards, opname
from .sync_matmul_cases import staged_fixture
from .sync_matmul_oracle import check_imported_accesses, interpret, sequence_stmts, validate
from .sync_physical_oracle import run_physical
from .test_indexed_sync_analysis import indexed_fixture
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def slot_fixture(count=5, slots=3, stride=1, phase=0, start=0, step=1, alias=False, *, selector="affine"):
    """One explicit Vec slot family; addresses and selection are original IR."""
    span = ir.Span.unknown()
    index, fp = ir.DataType.INDEX, ir.DataType.FP32

    def ci(x):
        return ir.ConstInt(x, index, span)

    def tup(xs):
        return ir.MakeTuple([ci(x) for x in xs], span)

    def call(name, args, ty=None):
        return ir.Call(ir.get_op(name), args, ty or ir.VoidType(), span)

    ty = ir.BufferType([1, 32], fp, ir.MemorySpace.Vec)
    group_ty = ir.MultiBufferType(ty, slots)
    group = ir.Var("ring", group_ty, span)
    row_indexed = selector != "affine"
    rows = max(1, start + count * step) if row_indexed else 1
    a = ir.Var("a", ir.TensorType([rows, 32], fp), span)
    out = ir.Var("out", a.type, span)
    base = ci(4096 if row_indexed else 0)
    definitions = [ir.AssignStmt(group, call("buffer.alloc_multi", [tup([]), base], group_ty), span)]
    if alias:
        group2 = ir.Var("alias", group_ty, span)
        definitions.append(
            ir.AssignStmt(group2, call("buffer.alloc_multi", [tup([]), ci(0)], group_ty), span)
        )
    else:
        group2 = group
    iv = ir.Var("i", ir.ScalarType(index), span)
    expression = iv if row_indexed else ir.Add(ir.Mul(iv, ci(stride), index, span), ci(phase), index, span)
    selection = iv if selector == "direct" else ir.FloorMod(expression, ci(slots), index, span)
    offsets = ir.MakeTuple([iv, ci(0)], span) if row_indexed else tup([0, 0])
    x, y = ir.Var("x", ty, span), ir.Var("y", ty, span)
    body: list[ir.Stmt] = [
        ir.AssignStmt(x, call("buffer.slot", [group, selection], ty), span),
        ir.AssignStmt(y, call("buffer.slot", [group2, selection], ty), span),
        ir.EvalStmt(call("buffer.load", [a, offsets, tup([1, 32]), x]), span),
        ir.EvalStmt(call("buffer.abs", [x, x]), span),
        ir.EvalStmt(call("buffer.store", [y, offsets, tup([1, 32]), out]), span),
    ]
    loop = ir.ForStmt(
        iv, ci(start), ci(start + count * step), ci(step), [], ir.ControlFlowBody(body, [], span), [], span
    )
    return ir.Function(
        "rotating_vec",
        [a, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts([*definitions, loop, ir.ReturnStmt([out], span)], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def _compare_rotating_slots(base, *, direct, adjacent):
    """Each iteration compares a 128-byte row using a full 256-byte repeat."""
    span = ir.Span.unknown()
    index = ir.DataType.INDEX

    def ci(value):
        return ir.ConstInt(value, index, span)

    def assign(var, name, *args):
        return ir.AssignStmt(var, ir.Call(ir.get_op(name), list(args), var.type, span), span)

    row = ir.BufferType([1, 32], ir.DataType.FP32, ir.MemorySpace.Vec)
    slots = 3 if adjacent else 2
    ring = ir.Var("ring", ir.MultiBufferType(row, slots), span)
    source = ir.Var("source", ir.TensorType([1, 32], ir.DataType.FP32), span)
    mask = ir.Var("mask", ir.BufferType([1, 32], ir.DataType.UINT8, ir.MemorySpace.Vec, [1, 4]), span)
    rhs, x, y = (ir.Var(name, row, span) for name in ("rhs", "x", "y"))
    iv = ir.Var("i", ir.ScalarType(index), span)
    empty = ir.MakeTuple([], span)
    definitions = [
        assign(ring, "buffer.alloc_multi", empty, ci(base)),
        assign(rhs, "buffer.alloc", empty, ci(512)),
        assign(mask, "buffer.alloc", empty, ci(1024)),
    ]

    def load(dst):
        offsets = ir.MakeTuple([ci(0), ci(0)], span)
        shape = ir.MakeTuple([ci(1), ci(32)], span)
        return ir.EvalStmt(
            ir.Call(ir.get_op("buffer.load"), [source, offsets, shape, dst], ir.VoidType(), span), span
        )

    selector = iv if direct else ir.FloorMod(iv, ci(slots), index, span)
    body = [assign(x, "buffer.slot", ring, selector)]
    if adjacent:
        following = ir.FloorMod(ir.Add(iv, ci(1), index, span), ci(slots), index, span)
        body.append(assign(y, "buffer.slot", ring, following))
    body.append(load(x))
    cmp = ir.Call(ir.get_op("buffer.cmp"), [x, rhs, mask], {"cmp_type": 0}, ir.VoidType(), span)
    body.append(ir.EvalStmt(cmp, span))
    if adjacent:
        body.append(load(y))
    loop = ir.ForStmt(iv, ci(0), ci(2), ci(1), [], ir.ControlFlowBody(body, [], span), [], span)
    fn = ir.Function(
        "compare_slots",
        [source],
        [],
        ir.SeqStmts([*definitions, load(rhs), loop, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        return passes.realize_sync()(ir.Program([fn], "CompareSlots", span))


@pytest.mark.parametrize("direct", [True, False])
def test_rounded_read_orders_dma_to_adjacent_slot(direct):
    program = _compare_rotating_slots(0, direct=direct, adjacent=True)
    assert program["compare_slots"].attrs[PYPTO_AUTOSYNC_ATTR]
    pto = codegen.PTOCodegen().generate(program)
    # Waiting after TCMP on a flag published before TCMP does not protect the read.
    between = pto.split("pto.tcmp", 1)[1].split("pto.tload", 1)
    assert len(between) == 2
    signal = 'pto.set_flag["PIPE_V", "PIPE_MTE2", "'
    assert signal in between[0]
    event = between[0].split(signal, 1)[1].split('"', 1)[0]
    assert between[0].index(signal) < between[0].index(f'pto.wait_flag["PIPE_V", "PIPE_MTE2", "{event}"]')


@pytest.mark.parametrize("direct", [True, False])
def test_rounded_read_checks_last_possible_slot_at_ub_end(direct):
    capacity = backend.get_backend().get_mem_size(ir.MemorySpace.Vec)
    # The two rows fit at capacity - 256. Only the second repeat exceeds UB.
    overflow = _compare_rotating_slots(capacity - 256, direct=direct, adjacent=False)
    assert not overflow["compare_slots"].attrs[PYPTO_AUTOSYNC_ATTR]
    with pytest.raises(ValueError, match="exceeds UB backing storage capacity"):
        codegen.PTOCodegen().generate(overflow)
    fits = _compare_rotating_slots(capacity - 384, direct=direct, adjacent=False)
    assert fits["compare_slots"].attrs[PYPTO_AUTOSYNC_ATTR]
    assert "pto.tcmp" in codegen.PTOCodegen().generate(fits)


@pytest.mark.parametrize("slots", [2, 3, 16])
def test_bounded_direct_slots_match_modulo_in_emission_and_replay(slots):
    span = ir.Span.unknown()

    def reloaded(selector):
        function = slot_fixture(count=slots, slots=slots, selector=selector)
        return ir.deserialize(ir.serialize(ir.Program([function], "Slots", span)))

    tile = pl.parse_program(f"""
@pl.program
class TileSlots:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, source: pl.Tensor[[{slots}, 32], pl.FP32],
               target: pl.Out[pl.Tensor[[{slots}, 32], pl.FP32]]) -> pl.Tensor[[{slots}, 32], pl.FP32]:
        for row in pl.range({slots}):
            value: pl.Tile[[1, 32], pl.FP32, pl.MemRef("ring", slots={slots})[row], pl.Mem.Vec] = pl.load(
                source, [row, 0], [1, 32])
            target = pl.store(value, [row, 0], target)
        return target
""")
    with passes.PassContext([], enable_buffer_ir=True, enable_pypto_autosync=False):
        tile = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(tile)
    direct, modulo = reloaded("direct"), reloaded("modulo")

    def generate(program):
        return codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)

    assert generate(direct) == generate(modulo)
    assert "pto.multi_tile_get" in generate(tile)
    for program, expected_selector in ((tile, ir.FloorMod), (direct, ir.Var), (modulo, ir.FloorMod)):
        (function,) = program.functions.values()
        assert function.ir_stage == ir.FunctionIRStage.Buffer
        (allocation,) = calls(program, "buffer.alloc_multi")
        (load,) = calls(program, "buffer.load")
        base = allocation.args[1].value
        assert allocation.type.slot_count == slots
        assert tuple(allocation.type.element_type.shape) == (1, 32)
        row = load.args[1].elements[0]
        assert isinstance(row, ir.Var)
        for call in calls(program, "buffer.slot"):
            selector = call.args[1]
            assert isinstance(selector, expected_selector)
            if isinstance(selector, ir.FloorMod):
                assert selector.left.same_as(row) and selector.right.value == slots
            else:
                assert selector.same_as(row)

        replay = ClosedCommands(function, {}, range(8), tensor_bases={0: 0, 1: 4096})
        replay.run()
        loads = [effect for effect in replay.payloads if effect[0][0] == opname("buffer.load")]
        assert len(loads) == slots
        for i, (_, pipe, reads, writes) in enumerate(loads):
            assert pipe == ir.PipeType.MTE2
            assert {offset for _, offset in reads} == set(range(i * 128, (i + 1) * 128))
            start = base + i * 128
            assert writes == {(ir.MemorySpace.Vec, offset) for offset in range(start, start + 128)}


@pytest.mark.parametrize(
    "slots,count,start,step", [(2, 2, 0, 1), (3, 3, 0, 1), (16, 16, 0, 1), (16, 7, 2, 2), (16, 1, 5, 2)]
)
def test_bounded_direct_slot_import_matches_explicit_modulo(slots, count, start, step):
    snapshots = []
    for selector in ("direct", "modulo"):
        original = slot_fixture(count=count, slots=slots, start=start, step=step, selector=selector)
        program = ir.deserialize(ir.serialize(ir.Program([original], "SlotProof", original.span)))
        original = program[original.name]
        description = testing.describe_placed_sync_input(original, True)
        ring_id, ring = next(
            (i, item) for i, item in enumerate(description["storage"]) if item["slot_count"] == slots
        )
        assert (ring["address"], ring["slot_bytes"], ring["bytes"]) == (4096, 128, slots * 128)
        (loop,) = [stmt for stmt in sequence_stmts(original.body) if isinstance(stmt, ir.ForStmt)]
        coordinates = []
        for region in description["regions"]:
            for site in region["sites"]:
                for access, selection, frame in zip(
                    site["accesses"], site["slot_selections"], site["slot_frames"], strict=True
                ):
                    if access[0] == ring_id:
                        first, increment = selection
                        assert frame is None or frame.same_as(loop)
                        assert [(first + i * increment) % slots for i in range(count)] == [
                            start + i * step for i in range(count)
                        ]
                        coordinates.append((selection, frame is not None))
        assert coordinates

        original_replay = ClosedCommands(original, {}, range(8))
        original_replay.run()
        routes = []
        exact_refusal = None
        exhausts_events = slots == count == 16
        for policy in ("exact", "conservative_prefix"):
            with passes.PassContext(
                [], enable_pypto_autosync=True, autosync_policy=policy, autosync_disjoint_gm=True
            ):
                realized = passes.realize_sync()(program)[original.name]
            if policy == "exact" and exhausts_events:
                assert not realized.attrs[PYPTO_AUTOSYNC_ATTR]
                exact_refusal = realized.attrs["autosync_fallback_reason"].splitlines()[0]
                assert "family lane bound exceeds eligible capacity" in exact_refusal
                continue
            assert realized.attrs[PYPTO_AUTOSYNC_ATTR], realized.attrs
            if exhausts_events:
                assert realized.attrs["autosync_analysis_policy"] == "conservative_prefix"
            routes.append(realized)
        with passes.PassContext([], autosync_disjoint_gm=True):
            logical = testing.insert_conservative_prefixes(original, refine=True)
            forced = testing.lower_sync_schedule(logical, eligible_ids=list(range(8)))["function"]
        assert forced.attrs["autosync_analysis_policy"] == "conservative_prefix"
        routes.append(forced)

        trace = []
        for function in routes:
            replay = ClosedCommands(function, {}, range(8))
            order = replay.run()
            assert replay.payloads == original_replay.payloads
            assert_payload_hazards(original_replay.payloads, order)
            trace.append((function.attrs.get("autosync_local_planner"), replay.trace, order))
        snapshots.append((coordinates, exact_refusal, trace))
    assert snapshots[0] == snapshots[1]


def test_direct_slot_empty_frame_and_extra_visit():
    empty = slot_fixture(count=0, slots=2, selector="direct")
    description = testing.describe_placed_sync_input(empty, True)
    assert all(not segment["sites"] or segment["count"] == 0 for segment in description["regions"])
    assert not ClosedCommands(empty, {}, range(8)).run()

    # An extra modulo visit reuses slot zero. The same direct IV escapes the ring.
    too_long = slot_fixture(count=3, slots=2, selector="direct")
    with pytest.raises(ValueError, match="Slot selection"):
        testing.describe_placed_sync_input(too_long, True)
    modulo = slot_fixture(count=3, slots=2, selector="modulo")
    replay = ClosedCommands(modulo, {}, range(8))
    replay.run()
    loads = [writes for signature, _, _, writes in replay.payloads if signature[0] == opname("buffer.load")]
    assert loads[0] == loads[2] and loads[0].isdisjoint(loads[1])


@pytest.mark.parametrize(("slots", "stride", "phase"), [(1, 0, 0), (3, 1, 2), (6, 2, 3), (7, 0, 2)])
@pytest.mark.parametrize(("count", "start", "step"), [(0, 0, 1), (1, 3, 2), (9, 1, 3)])
def test_slot_access_description_matches_original_addresses(slots, stride, phase, count, start, step):
    function = slot_fixture(count, slots, stride, phase, start, step, alias=True)
    result = testing.describe_placed_sync_input(function, True)
    assert "not requested" in result["guarantee"]
    assert len(result["storage"]) == 3, "two handles of the same ring are one physical family"
    ring = result["storage"][2]
    assert (ring["slot_count"], ring["slot_bytes"], ring["bytes"]) == (slots, 128, slots * 128)
    for site in result["regions"][0]["sites"]:
        for access, selection in zip(site["accesses"], site["slot_selections"]):
            if access[0] != 2:
                continue
            for visit in range(count):
                # Original source formula, independent of importer normalization.
                actual = ((start + visit * step) * stride + phase) % slots
                selected = (selection[0] + visit * selection[1]) % slots
                assert ring["address"] + 128 * selected == 128 * actual
    assert not result["analysis_available"]
    assert result["regions"][0]["demands"] is None


@pytest.mark.parametrize("count, slots", [(0, 3), (7, 6), (1000000, 1000003)])
def test_exact_interval_evidence_retains_physical_aliases(count, slots):
    description = testing.describe_placed_sync_input(slot_fixture(count, slots, alias=True), True)
    visits = 0
    for site in description["regions"][0]["sites"]:
        for access, interval in zip(site["accesses"], site["physical_intervals"], strict=True):
            visits += 1
            # All accesses in this original fixture cover 32 contiguous FP32
            # elements. Aliasing handles retain the same family and byte range.
            assert interval == (0, 128)
    assert description["interval_access_visits"] == visits
    assert description["qualified_intervals"] == visits
    assert not description["analysis_available"]


def test_slot_reuse_waits_for_both_readers_and_leaves_the_other_slot_available():
    original = slot_fixture(count=1, slots=2)
    allocation, loop, ret = sequence_stmts(original.body)
    assert isinstance(allocation, ir.AssignStmt) and isinstance(allocation.value, ir.Call)
    assert isinstance(loop, ir.ForStmt)
    select, _, load, vector, store = loop.body.stmts.stmts
    assert isinstance(select, ir.AssignStmt) and isinstance(select.value, ir.Call)
    assert isinstance(load, ir.EvalStmt) and isinstance(load.expr, ir.Call)
    assert isinstance(store, ir.EvalStmt) and isinstance(store.expr, ir.Call)
    group = allocation.var
    span = original.span
    ty = select.var.type

    def ci(x):
        return ir.ConstInt(x, ir.DataType.INDEX, span)

    def payload(template, args):
        return ir.EvalStmt(ir.Call(template.expr.op, args, template.expr.type, span), span)

    slots = [select.var, ir.Var("other", ty, span)]
    definitions = [allocation]
    for i, slot in enumerate(slots):
        definitions.append(ir.AssignStmt(slot, ir.Call(select.value.op, [group, ci(i)], ty, span), span))
    scratch = ir.Var("result", ty, span)
    alloc = ir.Call(ir.get_op("buffer.alloc"), [allocation.value.args[0], ci(256)], ty, span)
    definitions.append(ir.AssignStmt(scratch, alloc, span))
    payloads = [
        payload(load, [*load.expr.args[:-1], slots[0]]),
        payload(vector, [slots[0], scratch]),
        payload(store, [slots[0], *store.expr.args[1:]]),
        payload(load, [*load.expr.args[:-1], slots[1]]),
        payload(load, [*load.expr.args[:-1], slots[0]]),
    ]
    function = ir.Function(
        original.name,
        original.params,
        original.return_types,
        ir.SeqStmts([*definitions, *payloads, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([function], "slot_wrap", span)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        result = passes.realize_sync()(program)[function.name]
    assert result is not None and result.attrs[PYPTO_AUTOSYNC_ATTR]
    commands = ClosedCommands(result, {}, range(8), tensor_bases={0: 0, 1: 4096})
    order = commands.run()
    complete = [("payload", i, "C") for i in (1, 2)]
    assert [item[1] for item in commands.payloads[1:3]] == [ir.PipeType.V, ir.PipeType.MTE3]
    # Both readers touch slot zero. The next issue can use slot one while
    # they run, but wrapping to slot zero must wait for both completions.
    assert all((reader, ("payload", 3, "I")) not in order for reader in complete)
    assert all((reader, ("payload", 4, "I")) in order for reader in complete)

    class DropRelease(ClosedCommands):
        def __init__(self, source):
            super().__init__(result, {}, range(8), tensor_bases={0: 0, 1: 4096})
            self.source = source

        def physical(self, call):
            if call.op.name in (opname("system.set_flag"), opname("system.wait_flag")):
                if (ir.PipeType(call.kwargs["src_pipe"]), ir.PipeType(call.kwargs["dst_pipe"])) == (
                    self.source,
                    ir.PipeType.MTE2,
                ):
                    return
            super().physical(call)

    for source, reader in zip((ir.PipeType.V, ir.PipeType.MTE3), complete, strict=True):
        assert (reader, ("payload", 4, "I")) not in DropRelease(source).run()


def interval_extract_fixture(major, boxed, shape, offset):
    """Ready full Mat fill followed by an original partial operand extraction."""
    span = ir.Span.unknown()
    index, fp = ir.DataType.INDEX, ir.DataType.FP32

    def ci(x):
        return ir.ConstInt(x, index, span)

    def tup(xs):
        return ir.MakeTuple([ci(x) for x in xs], span)

    def call(name, args, ty=None):
        return ir.Call(ir.get_op(name), args, ty or ir.VoidType(), span)

    minor = ir.TileLayout.row_major if boxed else ir.TileLayout.none_box
    source_type = ir.BufferType([32, 32], fp, ir.MemorySpace.Mat, blayout=major, slayout=minor, fractal=512)
    target_type = ir.BufferType(shape, fp, ir.MemorySpace.Left, blayout=major, slayout=minor, fractal=512)
    source, target = ir.Var("source", source_type, span), ir.Var("target", target_type, span)
    arg = ir.Var("arg", ir.TensorType([32, 32], fp), span)
    statements: list[ir.Stmt] = [
        ir.AssignStmt(source, call("buffer.alloc", [tup([]), ci(0)], source_type), span),
        ir.AssignStmt(target, call("buffer.alloc", [tup([]), ci(0)], target_type), span),
        ir.EvalStmt(call("buffer.load", [arg, tup([0, 0]), tup([32, 32]), source]), span),
        ir.EvalStmt(call("buffer.extract", [source, ci(offset[0]), ci(offset[1]), target]), span),
        ir.ReturnStmt([], span),
    ]
    return ir.Function(
        "interval_extract",
        [arg],
        [],
        ir.SeqStmts(statements, span),
        span,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize(
    "major, boxed, shape, offset, expected",
    [
        (ir.TileLayout.row_major, False, [16, 32], [16, 0], (2048, 4096)),
        (ir.TileLayout.col_major, False, [32, 16], [0, 16], (2048, 4096)),
        (ir.TileLayout.row_major, False, [16, 16], [16, 16], None),
        (ir.TileLayout.col_major, False, [16, 16], [16, 16], None),
        (ir.TileLayout.col_major, True, [16, 16], [16, 16], None),
        (ir.TileLayout.col_major, True, [32, 32], [0, 0], (0, 4096)),
    ],
)
def test_partial_intervals_require_exact_layout(major, boxed, shape, offset, expected):
    description = testing.describe_placed_sync_input(
        interval_extract_fixture(major, boxed, shape, offset), True
    )
    source_access = description["regions"][0]["sites"][-1]
    assert source_access["physical_intervals"][0] == expected
    assert source_access["access_precision"][0] == "exact"
    assert source_access["accesses"][0][2:4] == tuple(offset)
    if expected is not None and not boxed:
        # Independent element-address enumeration; no compiler cell partition.
        addresses = set()
        for row in range(offset[0], offset[0] + shape[0]):
            for col in range(offset[1], offset[1] + shape[1]):
                element = row * 32 + col if major == ir.TileLayout.row_major else col * 32 + row
                addresses.update(range(4 * element, 4 * element + 4))
        assert addresses == set(range(*expected))


def test_interval_unavailability_preserves_enclosed_and_moving_effects():
    enclosed = testing.describe_placed_sync_input(indexed_fixture(), True)
    moving = testing.describe_placed_sync_input(staged_fixture(2), True)
    counts = [0, 0]
    for kind, description in enumerate([enclosed, moving]):
        for region in description["regions"]:
            for site in region["sites"]:
                for access, precision, interval in zip(
                    site["accesses"], site["access_precision"], site["physical_intervals"], strict=True
                ):
                    if (kind == 0 and precision == "enclosure") or (kind == 1 and any(access[4:6])):
                        assert interval is None
                        assert access[6] > 0 and access[7] > 0
                        counts[kind] += 1
    assert all(counts)


def matrix_insert_fixture(
    *,
    rotating=False,
    transposed=False,
    overlaps=True,
    inner_count=2,
    stride=16,
    pre_relu=False,
    mat_address=16384,
):
    # Reuse the original staged matmul as a producer so the FIXPIPE source
    # is initialized by M, with no preceding FIXPIPE drain to serialize it.
    seed = staged_fixture(count=1, stages=1, n=32 if rotating else 16)
    span = seed.span
    *definitions, product, _, _ = sequence_stmts(seed.body)
    definition = definitions[-1]
    assert isinstance(definition, ir.AssignStmt)
    acc = definition.var

    def ci(value):
        return ir.ConstInt(value, ir.DataType.INDEX, span)

    def call(name, args, kind=None, **kwargs):
        return ir.Call(ir.get_op(name), args, kwargs, kind or ir.VoidType(), span)

    def payload(name, args, **kwargs):
        return ir.EvalStmt(call(name, args, **kwargs), span)

    def tup(values):
        return ir.MakeTuple([ci(value) for value in values], span)

    def alloc(var, address, name="buffer.alloc"):
        return ir.AssignStmt(var, call(name, [tup([]), ci(address)], var.type), span)

    def loop(iv, start, stop, step, body):
        block = ir.ControlFlowBody(body, [], span)
        return ir.ForStmt(iv, ci(start), ci(stop), ci(step), [], block, [], span)

    mat_dtype = ir.DataType.BF16 if pre_relu else ir.DataType.FP16
    mat = ir.MemorySpace.Mat
    nz = (ir.TileLayout.col_major, ir.TileLayout.row_major)
    storage_shape = (32, 32)
    if rotating:
        storage_shape = (32, 64) if transposed else (64, 32)

    def buffer_type(shape, space, order=nz):
        return ir.BufferType(shape, mat_dtype, space, blayout=order[0], slayout=order[1], fractal=512)

    ty = buffer_type(storage_shape, mat)
    selected = ir.Var("insert_target", ty, span)
    source = ir.Var("initial", ir.TensorType(storage_shape, mat_dtype), span)
    load = payload("buffer.load", [source, tup([0, 0]), tup(storage_shape), selected])
    if rotating:
        outer, inner = [ir.Var(name, ir.ScalarType(ir.DataType.INDEX), span) for name in ("outer", "inner")]
        ring = ir.Var("insert_ring", ir.MultiBufferType(ty, 2), span)
        definitions.append(alloc(ring, 16384, "buffer.alloc_multi"))
        slot = ir.FloorMod(outer, ci(2), ir.DataType.INDEX, span)
        select = ir.AssignStmt(selected, call("buffer.slot", [ring, slot], ty), span)
        dest = selected
        body = [select, load]
        if transposed:
            transposed_type = buffer_type(storage_shape[::-1], mat, nz[::-1])
            dest = ir.Var("transposed_destination", transposed_type, span)
            body.append(ir.AssignStmt(dest, call("buffer.reshape", [selected], transposed_type), span))
        offset = ir.Mul(inner, ci(stride), ir.DataType.INDEX, span)
        insert = payload("buffer.insert", [acc, offset, ci(0), dest])
        inner_loop = loop(inner, 0, inner_count, 1, [insert])
        outer_loop = loop(outer, 1, 10, 3, [*body, inner_loop])
        statements = [product, outer_loop]
    else:
        left = ir.Var("reader", buffer_type((16, 16), ir.MemorySpace.Left), span)
        definitions.extend([alloc(left, 16384), alloc(selected, mat_address)])
        read = payload("buffer.extract", [selected, ci(0), ci(0), left])
        offset = ci(0 if overlaps else 16)
        attrs = {"pre_relu": True} if pre_relu else {}
        insert = payload("buffer.insert", [acc, offset, offset, selected], **attrs)
        statements = [product, load, read, insert]
        outer_loop = inner_loop = None
    function = ir.Function(
        "mat_insert",
        [*seed.params[:2], source],
        [],
        ir.SeqStmts([*definitions, *statements, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return function, insert, outer_loop, inner_loop


@pytest.mark.parametrize("transposed", [False, True])
def test_moving_insert_bytes_respect_rotating_slot_and_transpose(transposed):
    function, insert, outer, inner = matrix_insert_fixture(rotating=True, transposed=transposed)
    description = testing.describe_placed_sync_input(function, True)
    storage, calls = interpret(function)
    check_imported_accesses(description, storage, calls)
    writes = [writes for call, _, _, _, writes in calls if call.same_as(insert.expr)]
    assert len(writes) == 6
    for visit, elements in enumerate(writes):
        outer_visit, inner_visit = divmod(visit, 2)
        base = 16384 + (1 + 3 * outer_visit) % 2 * 4096
        # NZ stores one 16-by-16 FP16 box in 512 bytes. The transpose
        # advances across column blocks while the other case advances rows.
        boxes = (2 * inner_visit, 2 * inner_visit + 1) if transposed else (inner_visit, inner_visit + 4)
        expected_bytes = {base + box * 512 + byte for box in boxes for byte in range(512)}
        actual_bytes = {address + lane for _, address in elements for lane in (0, 1)}
        assert actual_bytes == expected_bytes
    target = next(
        site
        for region in description["regions"]
        for site in region["sites"]
        if site["original"].same_as(insert.expr)
    )
    access = next(i for i, access in enumerate(target["accesses"]) if access[1])
    assert target["access_precision"][access] == "exact"
    assert target["physical_intervals"][access] is None
    assert target["slot_frames"][access].same_as(outer)
    assert target["access_frames"][access].same_as(inner)
    expected = (0, 16, 32, 16) if transposed else (16, 0, 16, 32)
    assert target["accesses"][access][4:8] == expected


@pytest.mark.parametrize("overlaps", [False, True])
def test_exact_insert_orders_only_overlapping_mte1_reader(overlaps):
    function, _, _, _ = matrix_insert_fixture(overlaps=overlaps)
    retained = testing.analyze_placed_sync(function, True)
    physical = retained.realize_physical("a2a3", list(range(6)))
    state, order, _ = run_physical(function, physical["function"], range(6))
    *_, read, write = state.original_calls
    assert (read[2], write[2]) == (ir.PipeType.MTE1, ir.PipeType.FIX)
    assert bool(read[3] & write[4]) == overlaps
    before_insert = ((len(state.original_calls) - 2, True), (len(state.original_calls) - 1, False))
    assert (before_insert in order) == overlaps


def test_insert_singleton_range_preserves_native_stride_check():
    function, _, _, _ = matrix_insert_fixture(rotating=True, inner_count=1, stride=8)
    # Every executed row is zero, but exact admission still requires the
    # inserted coordinate expression to have a native-aligned stride.
    with pytest.raises(ValueError, match="Unaligned boxed insertion"):
        testing.describe_placed_sync_input(function, True)


def test_interval_offsets_preserve_strided_view_gaps():
    description = testing.describe_placed_sync_input(vec_fixture(view="nested"), True)
    # Existing recovery lists the two rows. Qualification must not fill the gap.
    site = description["regions"][0]["sites"][2]
    assert site["physical_intervals"][:2] == [(288, 320), (416, 448)]


def test_recognition_does_not_enumerate_slots_or_trips():
    signatures = []
    for count, slots in [(3, 2), (1000, 7), (1000000, 1000003)]:
        d = testing.describe_placed_sync_input(slot_fixture(count, slots), True)
        signatures.append((len(d["storage"]), len(d["regions"][0]["sites"]), d["coordinate_nodes"]))
    assert len(set(signatures)) == 1


@pytest.mark.parametrize("bad", ["overlap", "modulus", "overflow", "unbounded"])
def test_unproved_slot_geometry_or_selection_refuses(bad):
    class Change(ir.IRMutator):
        def visit_call(self, op):
            if op.op.name != ir.get_op("buffer.slot").name:
                return super().visit_call(op)
            span = op.span
            index = ir.DataType.INDEX
            selection = op.args[1]
            assert isinstance(selection, ir.FloorMod)
            if bad == "modulus":
                selection = ir.FloorMod(selection.left, ir.ConstInt(2, index, span), index, span)
            elif bad == "overflow":
                selection = ir.FloorMod(
                    ir.Mul(selection.left, ir.ConstInt(2**62, index, span), index, span),
                    selection.right,
                    index,
                    span,
                )
            elif bad == "unbounded":
                selection = selection.left
            return ir.Call(op.op, [op.args[0], selection], op.type, span)

        def visit_assign_stmt(self, op):
            if bad == "overlap" and op.var.name_hint == "alias":
                value = op.value
                assert isinstance(value, ir.Call)
                address = ir.ConstInt(128, ir.DataType.INDEX, op.span)
                return ir.AssignStmt(
                    op.var,
                    ir.Call(value.op, [value.args[0], address], value.type, value.span),
                    op.span,
                )
            return super().visit_assign_stmt(op)

    f = Change().visit_function(slot_fixture(alias=True))
    with pytest.raises(ValueError, match="(Overlapping|modulus|nonoverflowing|Slot selection)"):
        testing.describe_placed_sync_input(f, True)


@pytest.mark.parametrize("ordinary_first", [False, True])
@pytest.mark.parametrize("address", [0, 32])
def test_one_slot_ring_never_hides_ordinary_vec_alias(ordinary_first, address):
    # A singleton MultiBuffer is still a family-domain descriptor. Its overlap
    # with the shared byte-domain Vec representation must not become disjoint.
    f = slot_fixture(slots=1)
    span = f.span
    ty = ir.BufferType([1, 32], ir.DataType.FP32, ir.MemorySpace.Vec)
    var = ir.Var("ordinary", ty, span)
    call = ir.Call(
        ir.get_op("buffer.alloc"),
        [ir.MakeTuple([], span), ir.ConstInt(address, ir.DataType.INDEX, span)],
        ty,
        span,
    )
    statements = list(sequence_stmts(f.body))
    statements.insert(0 if ordinary_first else 1, ir.AssignStmt(var, call, span))
    changed = ir.Function(
        f.name,
        list(zip(f.params, f.param_directions)),
        f.return_types,
        ir.SeqStmts(statements, span),
        span,
        f.func_type,
        ir_stage=f.ir_stage,
    )
    with pytest.raises(ValueError, match="Overlapping"):
        testing.describe_placed_sync_input(changed, True)


def test_narrowing_before_modulo_is_not_hidden_by_slot_bound():
    class Narrow(ir.IRMutator):
        def visit_floor_mod(self, op):
            narrow = ir.Cast(op.left, ir.DataType.INT8, op.span)
            wide = ir.Cast(narrow, ir.DataType.INDEX, op.span)
            return ir.FloorMod(wide, op.right, ir.DataType.INDEX, op.span)

    with pytest.raises(ValueError, match="cast may change"):
        testing.describe_placed_sync_input(Narrow().visit_function(slot_fixture(count=200)), True)


def test_partial_slot_view_is_unavailable():
    class Partial(ir.IRMutator):
        def visit_assign_stmt(self, op):
            if op.var.name_hint != "x":
                return super().visit_assign_stmt(op)
            ty = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
            var = ir.Var("partial", ty, op.span)
            offsets = ir.MakeTuple([ir.ConstInt(0, ir.DataType.INDEX, op.span)] * 2, op.span)
            view = ir.Call(ir.get_op("buffer.subview"), [op.var, offsets], ty, op.span)
            return ir.SeqStmts([op, ir.AssignStmt(var, view, op.span)], op.span)

    with pytest.raises(ValueError, match="(storage/view|Nested or data-dependent control)"):
        testing.describe_placed_sync_input(Partial().visit_function(slot_fixture()), True)


def test_native_padding_cannot_change_the_imported_slot_stride():
    span = ir.Span.unknown()
    element = ir.BufferType([1, 4], ir.DataType.FP32, ir.MemorySpace.Vec)
    group_type = ir.MultiBufferType(element, 2)
    group = ir.Var("ring", group_type, span)
    alloc = ir.Call(
        ir.get_op("buffer.alloc_multi"),
        [ir.MakeTuple([], span), ir.ConstInt(0, ir.DataType.INDEX, span)],
        group_type,
        span,
    )
    f = ir.Function(
        "unaligned",
        [],
        [],
        ir.AssignStmt(group, alloc, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    # Native multi-tile stride rounds 16 to 32. Never report a 16-byte physical
    # slot stride as qualified while leaving that padding unrepresented.
    with pytest.raises(ValueError, match="aligned whole-slot"):
        testing.describe_placed_sync_input(f, True)


def test_selection_from_another_occurrence_frame_is_refused():
    f = slot_fixture()
    span = f.span
    original = sequence_stmts(f.body)[-2]
    assert isinstance(original, ir.ForStmt)
    iv = ir.Var("other", ir.ScalarType(ir.DataType.INDEX), span)
    # Deliberately retain a selected handle from the previous loop. Even when
    # its descriptor and modulus agree, it is not a selection in this visit.
    store = original.body.stmts.stmts[-1]
    second = ir.ForStmt(
        iv,
        original.start,
        original.stop,
        original.step,
        [],
        ir.ControlFlowBody([store], [], span),
        [],
        span,
    )
    changed = ir.Function(
        f.name,
        list(zip(f.params, f.param_directions)),
        f.return_types,
        ir.SeqStmts([*sequence_stmts(f.body)[:-1], second, sequence_stmts(f.body)[-1]], span),
        span,
        f.func_type,
        ir_stage=f.ir_stage,
    )
    with pytest.raises(ValueError, match="outside its defining scope"):
        testing.describe_placed_sync_input(changed, True)


def test_different_strides_do_not_supply_a_common_stride_certificate():
    class Mixed(ir.IRMutator):
        def visit_assign_stmt(self, op):
            if op.var.name_hint != "y":
                return super().visit_assign_stmt(op)
            call = op.value
            assert isinstance(call, ir.Call)
            index = ir.DataType.INDEX
            expr = call.args[1]
            assert isinstance(expr, ir.FloorMod)
            selection = ir.FloorMod(
                ir.Mul(expr.left, ir.ConstInt(2, index, op.span), index, op.span),
                expr.right,
                index,
                op.span,
            )
            return ir.AssignStmt(
                op.var, ir.Call(call.op, [call.args[0], selection], call.type, op.span), op.span
            )

    with pytest.raises(ValueError, match="one common stride"):
        testing.describe_placed_sync_input(Mixed().visit_function(slot_fixture()), True)


def nested_slot_fixture(
    outer_count=3,
    inner_count=4,
    *,
    coupled=False,
    escaped=False,
    constant=False,
    bounded=None,
    tensor_rows=None,
    sibling_count=None,
):
    """An ancestor selects a resident slot; the inner counter drives GM rows."""
    span = ir.Span.unknown()
    index, fp = ir.DataType.INDEX, ir.DataType.FP32

    def ci(value):
        return ir.ConstInt(value, index, span)

    def tup(values):
        return ir.MakeTuple([ci(value) for value in values], span)

    def call(name, args, ty=None):
        return ir.Call(ir.get_op(name), args, ty or ir.VoidType(), span)

    ty = ir.BufferType([1, 32], fp, ir.MemorySpace.Vec)
    ring_count = 3 if bounded is None else 6
    group_ty = ir.MultiBufferType(ty, ring_count)
    group = ir.Var("outer_ring", group_ty, span)
    rows = tensor_rows if tensor_rows is not None else max(1, inner_count, sibling_count or 0)
    source = ir.Var("source", ir.TensorType([rows, 32], fp), span)
    output = ir.Var("output", source.type, span)
    outer_iv, inner_iv = [ir.Var(name, ir.ScalarType(index), span) for name in ("outer", "inner")]
    selected = ir.Var("selected", ty, span)
    named_slot = ir.Var("slot_index", ir.ScalarType(index), span)
    numerator = outer_iv
    if bounded is None:
        numerator = ir.Add(ir.Mul(outer_iv, ci(2), index, span), ci(1), index, span)
    if coupled:
        numerator = ir.Add(numerator, inner_iv, index, span)
    selection = ci(1) if constant else ir.FloorMod(numerator, ci(ring_count), index, span)
    if bounded == "direct":
        selection = numerator
    definitions = [
        ir.AssignStmt(named_slot, selection, span),
        ir.AssignStmt(selected, call("buffer.slot", [group, named_slot], ty), span),
    ]

    def payload(row):
        offsets = ir.MakeTuple([row, ci(0)], span)
        return [
            ir.EvalStmt(call("buffer.load", [source, offsets, tup([1, 32]), selected]), span),
            ir.EvalStmt(call("buffer.abs", [selected, selected]), span),
            ir.EvalStmt(call("buffer.store", [selected, offsets, tup([1, 32]), output]), span),
        ]

    inner = ir.ForStmt(
        inner_iv,
        ci(0),
        ci(inner_count),
        ci(1),
        [],
        ir.ControlFlowBody([*(definitions if coupled else []), *payload(inner_iv)], [], span),
        [],
        span,
    )
    body = [*([] if coupled else definitions), inner]
    if sibling_count is not None:
        sibling_iv = ir.Var("sibling", ir.ScalarType(index), span)
        body.append(
            ir.ForStmt(
                sibling_iv,
                ci(0),
                ci(sibling_count),
                ci(1),
                [],
                ir.ControlFlowBody(payload(sibling_iv), [], span),
                [],
                span,
            )
        )
    outer = ir.ForStmt(
        outer_iv,
        ci(1),
        ci(1 + 2 * outer_count),
        ci(2),
        [],
        ir.ControlFlowBody(body, [], span),
        [],
        span,
    )
    statements: list[ir.Stmt] = [
        ir.AssignStmt(group, call("buffer.alloc_multi", [tup([]), ci(0)], group_ty), span),
        outer,
    ]
    if escaped:
        statements.append(ir.EvalStmt(call("buffer.abs", [selected, selected]), span))
    statements.append(ir.ReturnStmt([output], span))
    function = ir.Function(
        "nested_slot_frames",
        [source, (output, ir.ParamDirection.InOut)],
        [output.type],
        ir.SeqStmts(statements, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return function, outer, inner


@pytest.mark.parametrize("sibling_count", [0, 3], ids=["skipped", "joined"])
def test_nested_bounded_slot_keeps_ancestor_phase_across_sibling_loops(sibling_count):
    snapshots = []
    for selector in ("direct", "modulo"):
        function, outer, inner = nested_slot_fixture(2, 5, bounded=selector, sibling_count=sibling_count)
        sibling = outer.body.stmts.stmts[-1]
        assert isinstance(sibling, ir.ForStmt)
        description = testing.describe_placed_sync_input(function, True)
        storage, trace = interpret(function)
        check_imported_accesses(description, storage, trace)
        assert len(trace) == 2 * (5 + sibling_count) * 3
        accessed = []
        for region in description["regions"]:
            for site in region["sites"]:
                for access, coordinates, slot_frame, gm_frame in zip(
                    site["accesses"],
                    site["slot_selections"],
                    site["slot_frames"],
                    site["access_frames"],
                    strict=True,
                ):
                    if description["storage"][access[0]]["slot_count"] == 6:
                        assert coordinates == (1, 2) and slot_frame.same_as(outer)
                        assert gm_frame is None
                    elif access[4] or access[5]:
                        assert slot_frame is None
                        assert gm_frame.same_as(inner) or gm_frame.same_as(sibling)
                    accessed.append((access, coordinates))
        snapshots.append(accessed)
    assert snapshots[0] == snapshots[1]


def test_bounded_ancestor_slot_import_work_is_independent_of_inner_visits():
    costs = []
    for visits in (65, 1025):
        function, _, _ = nested_slot_fixture(2, visits, bounded="direct", tensor_rows=1025)
        exact = testing.describe_placed_sync_input(function, True)
        conservative = testing.analyze_conservative_sync(function, retain_incoming_diagnostics=False)["cost"]
        assert max(region["count"] for region in exact["regions"]) >= visits
        costs.append((exact["interval_access_visits"], conservative["range_footprint_queries"]))
    assert costs[0] == costs[1] and all(costs[0])


@pytest.mark.parametrize("outer_count,inner_count", [(0, 4), (1, 1), (3, 0), (3, 4), (4, 2)])
def test_ancestor_slot_import_preserves_original_frame_and_access_agreement(outer_count, inner_count):
    function, outer, inner = nested_slot_fixture(outer_count, inner_count)
    description = testing.describe_placed_sync_input(function, True)
    storage, calls = interpret(function)
    check_imported_accesses(description, storage, calls)
    assert len(calls) == 3 * outer_count * inner_count
    for region in description["regions"]:
        for site in region["sites"]:
            for access, slot, slot_frame, address_frame in zip(
                site["accesses"],
                site["slot_selections"],
                site["slot_frames"],
                site["access_frames"],
                strict=True,
            ):
                domain = description["storage"][access[0]]
                if domain["slot_count"] > 1:
                    assert slot == (0, 1), "(2*(1+2*visit)+1)%3 uses the original outer ordinal"
                    assert slot_frame.same_as(outer)
                    assert address_frame is None
                elif access[4] or access[5]:
                    assert address_frame.same_as(inner)
                    assert slot_frame is None
    # Injective writes along the inner frame are disjoint if no enclosing
    # frame repeats them. Repeated outer visits still alias the same rows.
    if outer_count <= 1:
        projected = {i for i, domain in enumerate(description["storage"]) if domain["name"] == "output"}
        validate(function, testing.analyze_placed_sync(function, True), unavailable_boundaries=projected)
    else:
        with pytest.raises(
            ValueError, match="Phased moving GM writes need a scoped external ownership certificate"
        ):
            testing.analyze_placed_sync(function, True)


@pytest.mark.parametrize("constant", [False, True])
def test_slot_selection_cannot_escape_its_defining_invocation(constant):
    function, _, _ = nested_slot_fixture(escaped=True, constant=constant)
    # The shared IR verifier rejects this before descriptor recovery, including
    # the constant-selector case. Do not bypass it to test a later check.
    with pytest.raises(ValueError, match="used outside its defining scope"):
        testing.describe_placed_sync_input(function, True)


def test_slot_selection_with_coupled_enclosing_coordinates_stays_unavailable():
    function, _, _ = nested_slot_fixture(coupled=True)
    with pytest.raises(ValueError, match="Coupled slot coordinates require a multidimensional"):
        testing.describe_placed_sync_input(function, True)


@pytest.mark.parametrize("boxed", [False, True])
@pytest.mark.parametrize("start, step", [(0, 1), (1, 3)])
def test_framed_moving_slot_rectangle_is_exact_without_an_interval_export(boxed, start, step):
    original = interval_extract_fixture(ir.TileLayout.row_major, boxed, (32, 16), (0, 0))
    span, index = original.span, ir.DataType.INDEX
    source_alloc, target_alloc, load, extract, result = sequence_stmts(original.body)
    assert isinstance(source_alloc, ir.AssignStmt) and isinstance(source_alloc.value, ir.Call)
    assert isinstance(target_alloc, ir.AssignStmt)
    assert isinstance(load, ir.EvalStmt) and isinstance(load.expr, ir.Call)
    source_type = source_alloc.var.type
    assert isinstance(source_type, ir.BufferType)
    multi = ir.MultiBufferType(source_type, 2)
    group, selected = ir.Var("ring", multi, span), ir.Var("selected", source_type, span)
    outer_iv, inner_iv = [ir.Var(name, ir.ScalarType(index), span) for name in ("outer", "inner")]

    def ci(value):
        return ir.ConstInt(value, index, span)

    def call(name, args, ty=None):
        return ir.Call(ir.get_op(name), args, ty or ir.VoidType(), span)

    allocation = ir.AssignStmt(group, call("buffer.alloc_multi", source_alloc.value.args, multi), span)
    select = ir.AssignStmt(
        selected, call("buffer.slot", [group, ir.FloorMod(outer_iv, ci(2), index, span)], source_type), span
    )
    load = ir.EvalStmt(call("buffer.load", [*load.expr.args[:-1], selected]), span)
    extract = ir.EvalStmt(
        call("buffer.extract", [selected, ci(0), ir.Mul(inner_iv, ci(16), index, span), target_alloc.var]),
        span,
    )
    inner = ir.ForStmt(inner_iv, ci(0), ci(2), ci(1), [], ir.ControlFlowBody([extract], [], span), [], span)
    outer = ir.ForStmt(
        outer_iv,
        ci(start),
        ci(start + 3 * step),
        ci(step),
        [],
        ir.ControlFlowBody([select, load, inner], [], span),
        [],
        span,
    )
    function = ir.Function(
        "framed_rectangles",
        original.params,
        [],
        ir.SeqStmts([allocation, target_alloc, outer, result], span),
        span,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    description = testing.describe_placed_sync_input(function, True)
    storage, calls = interpret(function)
    check_imported_accesses(description, storage, calls)
    extraction = next(
        site
        for region in description["regions"]
        for site in region["sites"]
        if site["original"].same_as(extract.expr)
    )
    assert extraction["access_precision"][0] == "exact"
    assert extraction["physical_intervals"][0] is None
    assert extraction["slot_frames"][0].same_as(outer)
    assert extraction["access_frames"][0].same_as(inner)


@pytest.mark.parametrize("kind", ["equivalent", "different_slot", "extra_payload", "shared_statement"])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_initialization_macro_qualifies_arm_local_slot_definitions(kind, count):
    original = staged_fixture(2, stages=1, accumulators=count)
    span, index = original.span, ir.DataType.INDEX
    statements = sequence_stmts(original.body)
    loop = next(statement for statement in statements if isinstance(statement, ir.ForStmt))
    branch = next(statement for statement in loop.body.stmts.stmts if isinstance(statement, ir.IfStmt))
    initial = branch.then_body.stmts.stmts[0]
    assert isinstance(initial, ir.EvalStmt) and isinstance(initial.expr, ir.Call)
    element = initial.expr.args[0].type
    assert isinstance(element, ir.BufferType)
    multi = ir.MultiBufferType(element, 2)
    group = ir.Var("arm_ring", multi, span)

    def ci(value):
        return ir.ConstInt(value, index, span)

    def call(name, args, ty=None):
        return ir.Call(ir.get_op(name), args, ty or ir.VoidType(), span)

    allocation = ir.AssignStmt(
        group, call("buffer.alloc_multi", [ir.MakeTuple([], span), ci(8192)], multi), span
    )

    def arm(region, name, slot):
        statements = []
        for i, body in enumerate(region.stmts.stmts):
            selected = ir.Var(f"{name}{i}", element, span)
            # Only the last pair changes its physical slot in the negative case.
            index = slot if i == count - 1 else 0
            prefix = ir.AssignStmt(selected, call("buffer.slot", [group, ci(index)], element), span)
            payload = ir.EvalStmt(
                ir.Call(body.expr.op, [selected, *body.expr.args[1:]], body.expr.type, span), span
            )
            statements.extend([prefix, payload])
        if kind == "shared_statement":
            statements.append(payload)
        elif kind == "extra_payload":
            statements.append(
                ir.EvalStmt(ir.Call(payload.expr.op, payload.expr.args, payload.expr.type, span), span)
            )
        return region.with_stmts(statements)

    class Replace(ir.IRMutator):
        def visit_if_stmt(self, op):
            return ir.IfStmt(
                op.condition,
                arm(op.then_body, "first", 0),
                arm(op.else_body, "later", 1 if kind == "different_slot" else 0),
                [],
                span,
            )

    changed = Replace().visit_stmt(original.body)
    function = ir.Function(
        original.name,
        list(zip(original.params, original.param_directions, strict=True)),
        original.return_types,
        ir.SeqStmts([allocation, *sequence_stmts(changed)], span),
        span,
        original.func_type,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    if kind != "equivalent":
        message = {
            "different_slot": "preserve operands",
            "extra_payload": "distinct accumulator storage",
            "shared_statement": "Cannot qualify initialization arm scopes.*SharedStatement",
        }[kind]
        with pytest.raises(ValueError, match=message):
            testing.describe_placed_sync_input(function, True)
        if kind == "shared_statement":
            program = ir.Program([function], "shared_statement", span)
            with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=True):
                audit = testing.audit_ordinary_sync(program, function.name)
            assert any("SharedStatement" in attempt.get("reason", "") for attempt in audit["attempts"])
        return
    description = testing.describe_placed_sync_input(function, True)
    storage, calls = interpret(function)
    check_imported_accesses(description, storage, calls)
    assert any(
        site["continuation"] is not None for region in description["regions"] for site in region["sites"]
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
