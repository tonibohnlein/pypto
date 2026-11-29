# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Production capture at rotating source cuts and independent consuming reuse."""

import pytest
from pypto import ir, passes, testing

from .sync_closed_command_oracle import opname
from .test_tilelang_gemm_sync import (
    LookaheadConfig,
    MultiSlotClosedCommands,
    aic_function,
    build_tilelang_lookahead_buffer_ir,
    check_multislot_closed_commands,
    walk_stmts,
)

pytestmark = pytest.mark.usefixtures("ascend_backend")

OPTIONS = {
    "enable_buffer_ir": True,
    "memory_planner": passes.MemoryPlanner.PYPTO,
    "enable_pypto_autosync": True,
    "autosync_policy": "conservative_prefix",
    "autosync_disjoint_gm": True,
}
BASES = {0: 0, 1: 1 << 20, 2: 2 << 20}


def _capture_cube(*, reverse=False, output_slots=2, input_slots=2, disjoint=True, k_tiles=3, block_size=64):
    program = build_tilelang_lookahead_buffer_ir(
        LookaheadConfig(
            name="rotating_capture_cube",
            m=3 * block_size,
            n=block_size,
            k_total=k_tiles * 64,
            block_m=block_size,
            block_n=block_size,
            k_l1=64,
            block_k=32,
            persistent_cores=1,
            operand_slots=output_slots,
            input_slots=input_slots,
            reverse_extracts=reverse,
        )
    )
    return program, {**OPTIONS, "autosync_disjoint_gm": disjoint}


def _pipeline(program, options):
    with passes.PassContext([], **options):
        inserted = passes.insert_sync()(program)
        realized = passes.realize_sync()(program)
    with passes.PassContext([], **options):
        optimized = passes.optimize_sync()(ir.deserialize(ir.serialize(inserted)))
    with passes.PassContext([], **options):
        lowered = passes.lower_sync()(ir.deserialize(ir.serialize(optimized)))
    return inserted, optimized, lowered, realized


def _reaching_prefix(commands, pipe, consumer):
    reaching = ((i, payload) for i, payload in enumerate(commands.payloads[:consumer]) if payload[1] == pipe)
    return max(
        (
            rank
            for rank, (producer, _) in enumerate(reaching, start=1)
            if (("payload", producer, "C"), ("payload", consumer, "I")) in commands.order
        ),
        default=0,
    )


@pytest.mark.parametrize(
    "reverse,output_slots,input_slots,disjoint",
    [
        (False, 2, 2, True),
        (True, 2, 2, True),
        (False, 1, 2, True),
        (False, 2, 3, True),
        (False, 2, 1, True),
        (False, 2, 2, False),
    ],
    ids=["lookahead", "reverse-extracts", "output-wrap", "three-input-slots", "input-alias", "may-alias"],
)
def test_real_lookahead_uses_reaching_producer_prefix(reverse, output_slots, input_slots, disjoint):
    program, options = _capture_cube(
        reverse=reverse, output_slots=output_slots, input_slots=input_slots, disjoint=disjoint
    )
    original = aic_function(program)
    inserted, optimized, lowered, realized = _pipeline(program, options)
    logical = aic_function(optimized)
    captured = input_slots > 1 and disjoint
    assert ("sync_capture_" in str(aic_function(inserted))) == captured
    for candidate in (aic_function(lowered), aic_function(realized)):
        check_multislot_closed_commands(
            logical, candidate, {}, hardware_source=original, tensor_bases=BASES, block_index=0
        )
    if not captured:
        return

    for function in (logical, aic_function(lowered), aic_function(realized)):
        commands = MultiSlotClosedCommands(function, {}, range(8), BASES, block_index=0)
        commands.run()
        extracts = [
            i for i, (call, *_) in enumerate(commands.calls) if call.op.name == opname("buffer.extract")
        ]
        # A/B of K=0 reach only the two seed loads although both future loads
        # have already issued. K=1 reaches the previous branch's publications.
        # The last K visit has no future publication.
        for visit in range(3):
            first, second = extracts[4 * visit : 4 * visit + 2]
            wanted = (2, 2) if reverse else (1, 2)
            assert tuple(_reaching_prefix(commands, ir.PipeType.MTE2, i) for i in (first, second)) == tuple(
                2 * visit + rank for rank in wanted
            )
        assert _reaching_prefix(commands, ir.PipeType.M, extracts[2]) == (1 if output_slots == 1 else 0)
        assert sum(pipe == ir.PipeType.MTE2 for _, pipe, *_ in commands.payloads) == 3 * 3 * 2


def _rewrite_kernel(program, rewrite):
    function = aic_function(program)
    rewritten = rewrite.visit_function(function)
    return ir.Program([rewritten], program.name, program.span)


class RewriteControl(ir.IRMutator):
    def visit_seq_stmts(self, op):
        return ir.SeqStmts([self.visit_stmt(child) for child in op.stmts], op.span)

    def visit_for_stmt(self, op):
        return ir.ForStmt(
            op.loop_var,
            op.start,
            op.stop,
            op.step,
            op.iter_args,
            self.visit_stmt(op.body),
            op.return_vars,
            op.span,
        )

    def visit_if_stmt(self, op):
        return ir.IfStmt(
            op.condition,
            self.visit_stmt(op.then_body),
            self.visit_stmt(op.else_body) if op.else_body is not None else None,
            op.return_vars,
            op.span,
        )


class ChangeCarryWait(RewriteControl):
    def __init__(self, duplicate):
        super().__init__()
        self.duplicate = duplicate
        self.changed = False

    def visit_if_stmt(self, op):
        body = op.then_body
        if isinstance(body, ir.SeqStmts) and len(body.stmts) == 1:
            body = body.stmts[0]
        if self.changed or not isinstance(body, ir.EvalStmt):
            return super().visit_if_stmt(op)
        call = body.expr
        if call.op.name != opname("sync.wait") or not isinstance(call.args[0], ir.IterArg):
            return super().visit_if_stmt(op)
        self.changed = True
        if not self.duplicate:
            return ir.SeqStmts([], op.span)
        waits = ir.SeqStmts([body, ir.EvalStmt(call, body.span)], op.span)
        return ir.IfStmt(op.condition, waits, op.else_body, op.return_vars, op.span)


def test_carry_fanout_is_refused_and_missing_wait_breaks_raw_order():
    original, options = _capture_cube()
    with passes.PassContext([], **options):
        inserted = passes.insert_sync()(original)
    duplicate = ChangeCarryWait(duplicate=True)
    invalid = _rewrite_kernel(inserted, duplicate)
    assert duplicate.changed
    with passes.PassContext([], **options), pytest.raises(ValueError):
        passes.lower_sync()(invalid)

    remove = ChangeCarryWait(duplicate=False)
    missing = _rewrite_kernel(inserted, remove)
    assert remove.changed
    commands = MultiSlotClosedCommands(aic_function(missing), {}, range(8), BASES, block_index=0)
    commands.run()
    extract = next(
        i for i, (call, *_) in enumerate(commands.calls) if call.op.name == opname("buffer.extract")
    )
    _, _, reads, _ = commands.payloads[extract]
    prior_writers = [i for i, (_, _, _, writes) in enumerate(commands.payloads[:extract]) if reads & writes]
    assert prior_writers == [0]
    assert (("payload", 0, "C"), ("payload", extract, "I")) not in commands.order


def _vector_streams(count):
    """Independent rotating transfers from MTE2 to V without any Cube payload."""
    span = ir.Span.unknown()
    index, fp = ir.DataType.INDEX, ir.DataType.FP32
    local = ir.BufferType([8, 16], fp, ir.MemorySpace.Vec)
    multi = ir.MultiBufferType(local, 2)
    tensor = ir.TensorType([count * 24, 16], fp)
    data = ir.Var("input", tensor, span)
    tile, visit, fragment, following = (
        ir.Var(name, ir.ScalarType(index), span) for name in ("item", "visit", "fragment", "following")
    )
    pools = [ir.Var(f"pool{i}", multi, span) for i in range(count)]
    destinations = [ir.Var(f"destination{i}", local, span) for i in range(count)]

    def number(value):
        return ir.ConstInt(value, index, span)

    def extent(*values):
        return ir.MakeTuple([number(x) if isinstance(x, int) else x for x in values], span)

    def call(name, operands, result):
        return ir.Call(ir.get_op(name), operands, result, span)

    def define(variable, name, operands):
        return ir.AssignStmt(variable, call(name, operands, variable.type), span)

    def issue(name, operands):
        return ir.EvalStmt(call(name, operands, ir.VoidType()), span)

    def body(*statements):
        return ir.SeqStmts([*statements, ir.YieldStmt([], span)], span)

    def repeat(iv, trips, *statements):
        return ir.ForStmt(iv, number(0), number(trips), number(1), [], body(*statements), [], span)

    def slots(prefix, coordinate):
        variables = [ir.Var(f"{prefix}{i}", local, span) for i in range(count)]
        index_in_pool = ir.FloorMod(coordinate, number(2), index, span)
        return variables, [
            define(variable, "buffer.slot", [pool, index_in_pool])
            for variable, pool in zip(variables, pools, strict=True)
        ]

    def loads(variables, coordinate):
        return [
            issue(
                "buffer.load",
                [
                    data,
                    extent(
                        ir.Add(number(i * 24), ir.Mul(number(8), coordinate, index, span), index, span), 0
                    ),
                    extent(8, 16),
                    variable,
                ],
            )
            for i, variable in enumerate(variables)
        ]

    definitions = [
        define(pool, "buffer.alloc_multi", [extent(), number(2048 * i)]) for i, pool in enumerate(pools)
    ] + [
        define(dst, "buffer.alloc", [extent(), number(2048 * (count + i))])
        for i, dst in enumerate(destinations)
    ]
    seed, seed_defs = slots("seed", number(0))
    ready, read_defs = slots("current", visit)
    next_buffers, next_defs = slots("next", following)
    advance = ir.AssignStmt(following, ir.Add(visit, number(1), index, span), span)
    prefetch = ir.IfStmt(
        ir.Lt(following, number(3), ir.DataType.BOOL, span),
        body(*next_defs, *loads(next_buffers, following)),
        None,
        [],
        span,
    )
    readers = [issue("buffer.abs", [src, dst]) for src, dst in zip(ready, destinations, strict=True)]
    work = repeat(visit, 3, advance, prefetch, *read_defs, repeat(fragment, 2, *readers))
    repeated = repeat(tile, 2, *seed_defs, *loads(seed, number(0)), work)
    function = ir.Function(
        "local_streams",
        [data],
        [],
        ir.SeqStmts([*definitions, repeated, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([function], function.name, span)


@pytest.mark.parametrize("streams", [1, 3])
def test_staggered_capture_also_drives_vector_streams(streams):
    original = _vector_streams(streams)
    inserted, optimized, lowered, realized = _pipeline(original, OPTIONS)
    function = next(iter(inserted.functions.values()))
    assert "sync_capture_" in str(function)

    for program in (optimized, lowered, realized):
        function = next(iter(program.functions.values()))
        commands = MultiSlotClosedCommands(function, {}, range(8), BASES)
        commands.run()
        consumers = [i for i, (call, *_) in enumerate(commands.calls) if call.op.name == opname("buffer.abs")]
        for visit in range(3):
            for stream in range(streams):
                issue = consumers[2 * visit * streams + stream]
                assert _reaching_prefix(commands, ir.PipeType.MTE2, issue) == visit * streams + stream + 1

    logical = next(iter(optimized.functions.values()))
    original_function = next(iter(original.functions.values()))
    for program in (lowered, realized):
        physical = next(iter(program.functions.values()))
        check_multislot_closed_commands(
            logical, physical, {}, hardware_source=original_function, tensor_bases=BASES
        )


class ChangePublication(RewriteControl):
    def __init__(self, change):
        super().__init__()
        self.change = change

    def visit_for_stmt(self, op):
        if self.change == "zero-trip" and op.iter_args:
            return ir.ForStmt(
                op.loop_var, op.start, op.start, op.step, op.iter_args, op.body, op.return_vars, op.span
            )
        return super().visit_for_stmt(op)

    def visit_if_stmt(self, op):
        if not op.return_vars or not isinstance(op.return_vars[0].type, ir.SyncTokenType):
            return super().visit_if_stmt(op)
        if self.change == "last-visit-publish":
            return ir.IfStmt(ir.ConstBool(True, op.span), op.then_body, op.else_body, op.return_vars, op.span)
        if self.change == "empty-prefetch":
            return ir.IfStmt(op.condition, ir.SeqStmts([], op.span), op.else_body, op.return_vars, op.span)
        assert isinstance(op.then_body, ir.SeqStmts)
        body = list(op.then_body.stmts)
        reverse_wait = next(
            i
            for i, stmt in enumerate(body)
            if isinstance(stmt, ir.EvalStmt)
            and stmt.expr.op.name == opname("sync.wait")
            and stmt.expr.kwargs["dst_pipe"] == int(ir.PipeType.MTE2)
            and stmt.expr.args[0].type.pipe == ir.PipeType.MTE1
        )
        del body[reverse_wait - 1 : reverse_wait + 1]
        return ir.IfStmt(
            op.condition,
            ir.SeqStmts(body, op.span),
            op.else_body,
            op.return_vars,
            op.span,
        )


@pytest.mark.parametrize("change", ["zero-trip", "last-visit-publish", "no-reverse", "empty-prefetch"])
def test_standalone_refuses_incomplete_rotating_protocols(change):
    program, options = _capture_cube()
    with passes.PassContext([], **options):
        logical = passes.insert_sync()(program)
    invalid = _rewrite_kernel(logical, ChangePublication(change))
    with passes.PassContext([], **options), pytest.raises(ValueError):
        passes.lower_sync()(invalid)


def test_rotating_palette_refusal_and_static_work():
    sizes = []
    for tiles in (3, 128):
        original, options = _capture_cube(k_tiles=tiles)
        with passes.PassContext([], **options):
            logical = passes.optimize_sync()(passes.insert_sync()(original))
            function = aic_function(logical)
            assert (
                sum(isinstance(op, ir.ForStmt) and len(op.iter_args) == 2 for op in walk_stmts(function.body))
                == 1
            )
            with pytest.raises(ValueError, match="Not enough events"):
                testing.lower_sync_schedule(function, eligible_ids=[0])
            result = testing.lower_sync_schedule(function)
        sizes.append((result["set_sites"], result["wait_sites"]))
    assert sizes[0] == sizes[1]


def test_small_accumulator_preserves_same_pipe_completion_at_consumer():
    program, options = _capture_cube(block_size=32)
    original = aic_function(program)
    _, optimized, lowered, _ = _pipeline(program, options)
    logical, physical = aic_function(optimized), aic_function(lowered)
    check_multislot_closed_commands(
        logical, physical, {}, hardware_source=original, tensor_bases=BASES, block_index=0
    )
    oracle = MultiSlotClosedCommands(physical, {}, range(8), BASES, block_index=0)
    oracle.run()
    extracts = [i for i, (call, *_) in enumerate(oracle.calls) if call.op.name == opname("buffer.extract")]
    matmuls = [i for i, (_, _, pipe, *_) in enumerate(oracle.calls) if pipe == ir.PipeType.M]
    assert _reaching_prefix(oracle, ir.PipeType.M, extracts[2]) == 0
    assert (("payload", matmuls[0], "C"), ("payload", matmuls[1], "I")) in oracle.order
