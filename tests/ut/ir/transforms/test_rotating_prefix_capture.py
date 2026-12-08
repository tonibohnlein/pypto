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
from pypto.pypto_core import ir as core_ir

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


def _capture_cube(
    *, reverse=False, output_slots=2, input_slots=2, disjoint=True, k_tiles=3, block_size=64, fragments=2
):
    program = build_tilelang_lookahead_buffer_ir(
        LookaheadConfig(
            name="rotating_capture_cube",
            m=3 * block_size,
            n=block_size,
            k_total=k_tiles * fragments * 32,
            block_m=block_size,
            block_n=block_size,
            k_l1=fragments * 32,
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


@pytest.mark.parametrize(
    "fragments,reverse,expected",
    [
        (4, False, [(4, 1), (6, 2), (8, 3), (10, 4)]),
        (4, True, [(4, 1), (6, 2), (8, 3), (10, 4)]),
        (3, False, [(4, 1), (6, 3), (8, 3), (10, 4)]),
        (6, False, [(4, 1), (8, 3), (12, 5), (14, 6)]),
    ],
)
def test_slot_release_captures_the_last_reader_across_k(fragments, reverse, expected):
    program, options = _capture_cube(reverse=reverse, fragments=fragments)
    original = aic_function(program)
    _, optimized, lowered, realized = _pipeline(program, options)
    logical = aic_function(optimized)
    for candidate in (aic_function(lowered), aic_function(realized)):
        check_multislot_closed_commands(
            logical, candidate, {}, hardware_source=original, tensor_bases=BASES, block_index=0
        )
    for function in (logical, aic_function(lowered), aic_function(realized)):
        commands = MultiSlotClosedCommands(function, {}, range(8), BASES, block_index=0)
        commands.run()
        extracts = [
            i for i, (call, *_) in enumerate(commands.calls) if call.op.name == opname("buffer.extract")
        ]
        # Fragment 2 overwrites the slots read by the first matmul. On the
        # next K, the order can change with the trip count. With three
        # fragments, reader 3 already completes both incoming slot debts.
        for extract, reader in expected:
            assert tuple(
                _reaching_prefix(commands, ir.PipeType.M, position)
                for position in extracts[extract : extract + 2]
            ) == (reader, reader)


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
            self.visit_control_flow_body(op.body),
            op.return_vars,
            op.span,
        )

    def visit_if_stmt(self, op):
        return ir.IfStmt(
            op.condition,
            self.visit_control_flow_body(op.then_body),
            self.visit_control_flow_body(op.else_body),
            op.return_vars,
            op.span,
        )


class RepeatReader(RewriteControl):
    def __init__(self, readers, skip_phase=None):
        super().__init__()
        self.readers = readers
        self.skip_phase = skip_phase
        self.phase = None

    def visit_for_stmt(self, op):
        parent = self.phase
        self.phase = op.loop_var
        lowered = super().visit_for_stmt(op)
        self.phase = parent
        return lowered

    def visit_eval_stmt(self, stmt):
        call = stmt.expr
        if not isinstance(call, ir.Call) or call.op.name not in (
            opname("buffer.matmul"),
            opname("buffer.matmul_acc"),
        ):
            return super().visit_eval_stmt(stmt)
        repeats = [
            ir.EvalStmt(
                core_ir._create_internal_op_call("buffer.matmul_acc", call.args, {}, stmt.span), stmt.span
            )
            for _ in range(self.readers - 1)
        ]
        if self.skip_phase is not None:
            assert self.phase is not None
            skip = ir.ConstInt(self.skip_phase, ir.DataType.INDEX, stmt.span)
            guard = ir.Ne(self.phase, skip, ir.DataType.BOOL, stmt.span)
            repeats = [
                ir.IfStmt(
                    guard,
                    ir.ControlFlowBody(repeats, [], stmt.span),
                    ir.ControlFlowBody(stmt.span),
                    [],
                    stmt.span,
                )
            ]
        return ir.SeqStmts([stmt, *repeats], stmt.span)


@pytest.mark.parametrize("readers", [2, 3])
def test_rotating_release_covers_every_reader_of_the_overwritten_slots(readers):
    program, options = _capture_cube(fragments=4)
    program = _rewrite_kernel(program, RepeatReader(readers))
    original = aic_function(program)
    _, optimized, lowered, realized = _pipeline(program, options)
    logical = aic_function(optimized)
    for candidate in (aic_function(lowered), aic_function(realized)):
        check_multislot_closed_commands(
            logical, candidate, {}, hardware_source=original, tensor_bases=BASES, block_index=0
        )

    for function in (logical, aic_function(lowered), aic_function(realized)):
        commands = MultiSlotClosedCommands(function, {}, range(8), BASES, block_index=0)
        commands.run()
        extracts = [
            i for i, (call, *_) in enumerate(commands.calls) if call.op.name == opname("buffer.extract")
        ]
        for extract, phase in [(4, 1), (6, 2), (8, 3), (10, 4)]:
            ranks = tuple(
                _reaching_prefix(commands, ir.PipeType.M, cut) for cut in extracts[extract : extract + 2]
            )
            assert ranks == (readers * phase, readers * phase)


def test_rotating_release_keeps_fallback_when_a_later_reader_can_skip():
    program, options = _capture_cube(fragments=4)
    program = _rewrite_kernel(program, RepeatReader(2, skip_phase=3))
    _check_reader_release_fallback(program, options)


class OverwriteOutsidePhaseSlots(RewriteControl):
    def __init__(self, partial):
        super().__init__()
        self.partial = partial
        self.pools = {}

    @staticmethod
    def slot(pool, name, span):
        variable = ir.Var(name, pool.type.element_type, span)
        slot = core_ir._create_internal_op_call(
            "buffer.slot", [pool, ir.ConstInt(0, ir.DataType.INDEX, span)], {}, variable.type, span
        )
        return variable, ir.AssignStmt(variable, slot, span)

    def visit_assign_stmt(self, stmt):
        variable = stmt.var
        if variable.name_hint not in ("a_l0_pool", "a_l1_pool"):
            return stmt
        self.pools[variable.name_hint] = variable
        if not self.partial or variable.name_hint != "a_l0_pool":
            return stmt
        full = variable.type.element_type
        shape = [32, 32]
        narrow = ir.BufferType(
            shape,
            full.dtype,
            full.memory_space,
            blayout=full.blayout,
            slayout=full.slayout,
            fractal=full.fractal,
        )
        self.pools["partial_left"] = ir.Var("partial_left", narrow, stmt.span)
        allocation = core_ir._create_internal_op_call("buffer.alloc", stmt.value.args, {}, narrow, stmt.span)
        assign = ir.AssignStmt(self.pools["partial_left"], allocation, stmt.span)
        return ir.SeqStmts([stmt, assign], stmt.span)

    def visit_eval_stmt(self, stmt):
        call = stmt.expr
        if not isinstance(call, ir.Call):
            return stmt
        if (
            self.partial
            and call.op.name == opname("buffer.extract")
            and call.args[3].type.memory_space == ir.MemorySpace.Left
        ):
            extra = core_ir._create_internal_op_call(
                "buffer.extract", [*call.args[:3], self.pools["partial_left"]], {}, stmt.span
            )
            return ir.SeqStmts([stmt, ir.EvalStmt(extra, stmt.span)], stmt.span)
        if self.partial or call.op.name != opname("buffer.store"):
            return stmt
        # This actual output epilogue overwrites operand slot 0 after the
        # repeated region. Its last reader must still complete.
        span = stmt.span
        mat, mat_slot = self.slot(self.pools["a_l1_pool"], "epilogue_input", span)
        left, left_slot = self.slot(self.pools["a_l0_pool"], "epilogue_left", span)
        zero = ir.ConstInt(0, ir.DataType.INDEX, span)
        extract = core_ir._create_internal_op_call("buffer.extract", [mat, zero, zero, left], {}, span)
        return ir.SeqStmts([mat_slot, left_slot, ir.EvalStmt(extract, span), stmt], span)


@pytest.mark.parametrize("partial", [True, False], ids=["partial-overlap", "epilogue-overwrite"])
def test_rotating_release_checks_additional_overwrites_of_reader_slots(partial):
    program, options = _capture_cube(fragments=4)
    program = _rewrite_kernel(program, RepeatReader(2))
    program = _rewrite_kernel(program, OverwriteOutsidePhaseSlots(partial))
    _check_reader_release_fallback(program, options)


class ChangeCarryWait(RewriteControl):
    def __init__(self, duplicate, source=ir.PipeType.MTE2, redirect_phase=False):
        super().__init__()
        self.duplicate = duplicate
        self.source = source
        self.redirect_phase = redirect_phase
        self.changed = False

    def visit_if_stmt(self, op):
        body = op.then_body.stmts
        if isinstance(body, ir.SeqStmts) and len(body.stmts) == 1:
            body = body.stmts[0]
        if self.changed or not isinstance(body, ir.EvalStmt):
            return super().visit_if_stmt(op)
        call = body.expr
        if (
            call.op.name != opname("sync.wait")
            or not isinstance(call.args[0], ir.IterArg)
            or call.args[0].type.pipe != self.source
        ):
            return super().visit_if_stmt(op)
        self.changed = True
        if self.redirect_phase:
            # Move the first backedge consumer to the following fragment,
            # where the other live slot already has its own consuming wait.
            assert isinstance(op.condition, ir.And) and isinstance(op.condition.left, ir.Eq)
            phase = ir.ConstInt(1, ir.DataType.INDEX, op.span)
            at_phase = ir.Eq(op.condition.left.left, phase, ir.DataType.BOOL, op.span)
            condition = ir.And(at_phase, op.condition.right, ir.DataType.BOOL, op.span)
            return ir.IfStmt(condition, op.then_body, op.else_body, op.return_vars, op.span)
        if not self.duplicate:
            return ir.SeqStmts([], op.span)
        waits = ir.SeqStmts([body, ir.EvalStmt(call, body.span)], op.span)
        return ir.IfStmt(
            op.condition, ir.ControlFlowBody([waits], [], op.span), op.else_body, op.return_vars, op.span
        )


def test_carry_fanout_is_refused_and_missing_wait_breaks_raw_order():
    original, options = _capture_cube()
    with passes.PassContext([], **options):
        inserted = passes.insert_sync()(original)
    duplicate = ChangeCarryWait(duplicate=True)
    invalid = _rewrite_kernel(inserted, duplicate)
    assert duplicate.changed
    with passes.PassContext([], **options), pytest.raises(ValueError):
        passes.lower_sync()(invalid)
    with passes.PassContext([], **options), pytest.raises(ValueError):
        passes.lower_sync()(passes.optimize_sync()(invalid))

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


@pytest.mark.parametrize("change_mode", ["remove", "duplicate", "wrong-phase"])
def test_slot_release_requires_its_unique_consuming_wait(change_mode):
    original, options = _capture_cube(fragments=4)
    with passes.PassContext([], **options):
        inserted = passes.insert_sync()(original)
    change = ChangeCarryWait(
        duplicate=change_mode == "duplicate",
        source=ir.PipeType.M,
        redirect_phase=change_mode == "wrong-phase",
    )
    invalid = _rewrite_kernel(inserted, change)
    assert change.changed
    with passes.PassContext([], **options), pytest.raises(ValueError):
        passes.lower_sync()(ir.deserialize(ir.serialize(invalid)))


def test_alternating_matrix_readiness_requires_the_reverse_release():
    class WithoutRelease(MultiSlotClosedCommands):
        def physical(self, call):
            if call.op.name in (opname("system.set_flag"), opname("system.wait_flag")) and (
                call.kwargs["src_pipe"],
                call.kwargs["dst_pipe"],
            ) == (int(ir.PipeType.M), int(ir.PipeType.MTE1)):
                return
            super().physical(call)

    original, options = _capture_cube(fragments=4)
    with passes.PassContext([], **options):
        lowered = aic_function(passes.realize_sync()(original))
    oracle = MultiSlotClosedCommands(lowered, {}, range(8), BASES, block_index=0)
    oracle.run()
    assert len(oracle.ids[ir.PipeType.MTE1, ir.PipeType.M]) == 2
    with pytest.raises(AssertionError, match="consumption does not precede republication"):
        WithoutRelease(lowered, {}, range(8), BASES, block_index=0).run()


@pytest.mark.parametrize(
    "settings",
    [
        {"fragments": 4, "k_tiles": 1},
        {"fragments": 1},
        {"fragments": 4, "input_slots": 1},
        {"fragments": 4, "output_slots": 1},
    ],
    ids=["one-enclosing-visit", "one-fragment", "aliased-input-slot", "unrotated-overwrite-slot"],
)
def test_reader_release_leaves_unqualified_loops_on_the_existing_path(settings):
    program, options = _capture_cube(**settings)
    _check_reader_release_fallback(program, options, expect_refusal=settings.get("k_tiles") == 1)


def _check_reader_release_fallback(program, options, *, expect_refusal=False):
    if expect_refusal:
        owner = aic_function(program)
        with passes.PassContext([], **options):
            inserted = passes.insert_sync()(program)
            first = passes.optimize_sync()(ir.deserialize(ir.serialize(inserted)))
            with pytest.raises(
                ValueError, match="Closed child readonly projection policy is no longer valid"
            ):
                passes.lower_sync()(first)
            audit = testing.audit_ordinary_sync(program, owner.name, bind_physical=True)
            winner = audit["attempts"][-1]
            assert winner["stage"] == "ready" and winner["logical"] is not None
            functions = [winner["logical"] if f.name == owner.name else f for f in program.functions.values()]
            replay = ir.Program(functions, program.name, program.span)
            optimized = passes.optimize_sync()(ir.deserialize(ir.serialize(replay)))
            lowered = passes.lower_sync()(optimized)
    else:
        _, optimized, lowered, _ = _pipeline(program, options)
    logical = aic_function(optimized)
    assert not any(
        isinstance(op, ir.ForStmt)
        and any(
            isinstance(arg.type, ir.SyncTokenType) and arg.type.pipe == ir.PipeType.M for arg in op.iter_args
        )
        for op in walk_stmts(logical.body)
    )
    check_multislot_closed_commands(
        logical,
        aic_function(lowered),
        {},
        hardware_source=aic_function(program),
        tensor_bases=BASES,
        block_index=0,
    )


def test_optional_reader_arm_keeps_the_conservative_service():
    class SkipContinuation(RewriteControl):
        changed = False

        def visit_if_stmt(self, op):
            if op.has_else() and any(
                isinstance(stmt, ir.EvalStmt)
                and isinstance(stmt.expr, ir.Call)
                and stmt.expr.op.name == opname("buffer.matmul_acc")
                for stmt in walk_stmts(op.else_body.stmts)
            ):
                self.changed = True
                return ir.IfStmt(
                    op.condition, op.then_body, ir.ControlFlowBody(op.span), op.return_vars, op.span
                )
            return super().visit_if_stmt(op)

    program, options = _capture_cube(fragments=4)
    skip = SkipContinuation()
    optional_reader = _rewrite_kernel(program, skip)
    assert skip.changed
    _check_reader_release_fallback(optional_reader, options)


def _vector_streams(count, *, retained_sibling=False, share_child_storage=False):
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
        return ir.SeqStmts([*statements], span)

    def repeat(iv, trips, *statements):
        return ir.ForStmt(
            iv,
            number(0),
            number(trips),
            number(1),
            [],
            ir.ControlFlowBody([body(*statements)], [], span),
            [],
            span,
        )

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
        ir.ControlFlowBody([body(*next_defs, *loads(next_buffers, following))], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    readers = [issue("buffer.abs", [src, dst]) for src, dst in zip(ready, destinations, strict=True)]
    work = repeat(visit, 3, advance, prefetch, *read_defs, repeat(fragment, 2, *readers))
    repeated = repeat(tile, 2, *seed_defs, *loads(seed, number(0)), work)
    if retained_sibling:
        child_iv = ir.Var("child_visit", ir.ScalarType(index), span)
        a, b = [ir.Var(name, local, span) for name in ("child_src", "child_dst")]
        for i, v in enumerate((a, b)):
            address = 0 if share_child_storage and i == 0 else 2048 * (2 * count + i)
            definitions.append(define(v, "buffer.alloc", [extent(), number(address)]))
        sibling = repeat(child_iv, 2, *loads([a], number(0)), issue("buffer.abs", [a, b]))
        group = ir.Var("group", ir.ScalarType(index), span)
        repeated = repeat(group, 2, repeated, sibling)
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
        if (
            not op.return_vars
            or not isinstance(op.return_vars[0].type, ir.SyncTokenType)
            or op.return_vars[0].type.pipe != ir.PipeType.MTE2
        ):
            return super().visit_if_stmt(op)
        if self.change == "last-visit-publish":
            return ir.IfStmt(ir.ConstBool(True, op.span), op.then_body, op.else_body, op.return_vars, op.span)
        if self.change == "empty-prefetch":
            # Leave a type-correct completed token in each lane while removing the prefetch.
            completed, _ = core_ir.deep_clone(op.else_body)
            return ir.IfStmt(op.condition, completed, op.else_body, op.return_vars, op.span)
        body = list(op.then_body.stmts.stmts)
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
            op.then_body.with_stmts(body),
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


@pytest.mark.parametrize("fragments", [2, 4])
def test_rotating_palette_refusal_and_static_work(fragments):
    sizes = []
    for tiles in (3, 128):
        original, options = _capture_cube(k_tiles=tiles, fragments=fragments)
        with passes.PassContext([], **options):
            logical = passes.optimize_sync()(passes.insert_sync()(original))
            function = aic_function(logical)
            assert (
                sum(
                    isinstance(op, ir.ForStmt)
                    and sum(arg.type.pipe == ir.PipeType.MTE2 for arg in op.iter_args) == 2
                    for op in walk_stmts(function.body)
                )
                == 1
            )
            with pytest.raises(ValueError, match="Not enough events"):
                testing.lower_sync_schedule(function, eligible_ids=[0])
            result = testing.lower_sync_schedule(function)
        sizes.append((result["set_sites"], result["wait_sites"]))
    assert sizes[0] == sizes[1]


@pytest.mark.parametrize("fragments", [2, 4])
def test_small_accumulator_preserves_same_pipe_completion_at_consumer(fragments):
    program, options = _capture_cube(block_size=32, fragments=fragments)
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


@pytest.mark.parametrize("block_size,accumulator_requires_wait", [(32, True), (64, False)])
def test_lookahead_local_completion_matches_slots_and_native_accumulator(
    block_size, accumulator_requires_wait
):
    program, options = _capture_cube(block_size=block_size, fragments=4)
    original = aic_function(program)
    _, optimized, lowered, realized = _pipeline(program, options)
    for physical in (aic_function(lowered), aic_function(realized)):
        check_multislot_closed_commands(
            aic_function(optimized), physical, {}, hardware_source=original, tensor_bases=BASES, block_index=0
        )
        oracle = MultiSlotClosedCommands(physical, {}, range(8), BASES, block_index=0)
        oracle.run()
        loads = [index for index, (_, _, pipe, *_) in enumerate(oracle.calls) if pipe == ir.PipeType.MTE2]
        matrix = [index for index, (_, _, pipe, *_) in enumerate(oracle.calls) if pipe == ir.PipeType.M]
        # Two seeds may still be in flight when the first different-slot
        # prefetch issues. Each remains protected at its actual first extract.
        assert _reaching_prefix(oracle, ir.PipeType.MTE2, loads[2]) == 0
        continuation_order = (("payload", matrix[0], "C"), ("payload", matrix[1], "I"))
        assert (continuation_order in oracle.order) == accumulator_requires_wait


def test_unused_same_slot_prefetch_is_ordered_before_readback():
    program, options = _capture_cube()
    function = aic_function(program)
    definitions = {
        stmt.var.name_hint: stmt.var for stmt in walk_stmts(function.body) if isinstance(stmt, ir.AssignStmt)
    }
    span = function.span
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)

    class UnusedStream(RewriteControl):
        def visit_assign_stmt(self, stmt):
            if stmt.var.name_hint != "a_next":
                return stmt
            slot = core_ir._create_internal_op_call(
                "buffer.slot", [stmt.value.args[0], zero], {}, stmt.var.type, span
            )
            return ir.AssignStmt(stmt.var, slot, span)

        def visit_eval_stmt(self, stmt):
            call = stmt.expr
            if not isinstance(call, ir.Call):
                return stmt
            if call.op.name == opname("buffer.extract") and call.args[0].same_as(definitions["a_cur"]):
                extract = core_ir._create_internal_op_call(
                    "buffer.extract", [definitions["b_cur"], *call.args[1:]], {}, span
                )
                return ir.EvalStmt(extract, span)
            if call.op.name == opname("buffer.store"):
                left, slot = OverwriteOutsidePhaseSlots.slot(definitions["a_l0_pool"], "readback_left", span)
                extract = core_ir._create_internal_op_call(
                    "buffer.extract", [definitions["a_first"], zero, zero, left], {}, span
                )
                return ir.SeqStmts([slot, ir.EvalStmt(extract, span), stmt], span)
            return stmt

    program = _rewrite_kernel(program, UnusedStream())
    original = aic_function(program)
    _, optimized, lowered, realized = _pipeline(program, options)
    for physical in (aic_function(lowered), aic_function(realized)):
        check_multislot_closed_commands(
            aic_function(optimized), physical, {}, hardware_source=original, tensor_bases=BASES, block_index=0
        )
        oracle = MultiSlotClosedCommands(physical, {}, range(8), BASES, block_index=0)
        order = oracle.run()
        loads = [i for i, (_, pipe, *_) in enumerate(oracle.payloads) if pipe == ir.PipeType.MTE2]
        seed, first, last = (loads[i] for i in (0, 2, 4))
        pending_slot = oracle.payloads[seed][3]
        assert pending_slot == oracle.payloads[first][3] == oracle.payloads[last][3]
        readback = next(
            index
            for index, (_, pipe, reads, _) in enumerate(oracle.payloads)
            if pipe == ir.PipeType.MTE1 and reads & pending_slot
        )
        # The first stream's writes overlap even though the inner loop only
        # reads the second stream. The epilogue must observe the last write.
        assert (("payload", seed, "C"), ("payload", first, "I")) in order
        assert (("payload", last, "C"), ("payload", readback, "I")) in order


@pytest.mark.parametrize("interference", ["changed-binding", "fix-read"])
def test_lookahead_accumulator_interference_preserves_order(interference):
    program, options = _capture_cube()
    function = aic_function(program)
    span = function.span
    statements = list(walk_stmts(function.body))
    store = next(
        stmt
        for stmt in statements
        if isinstance(stmt, ir.EvalStmt)
        and isinstance(stmt.expr, ir.Call)
        and stmt.expr.op.name == opname("buffer.store")
    )
    acc = store.expr.args[0]
    alternate = ir.Var("other_acc", acc.type, span)

    class AddInterference(RewriteControl):
        def visit_assign_stmt(self, stmt):
            if interference != "changed-binding" or not stmt.var.same_as(acc):
                return stmt
            address = ir.ConstInt(16 * 1024, ir.DataType.INDEX, span)
            allocation = core_ir._create_internal_op_call(
                "buffer.alloc", [stmt.value.args[0], address], {}, alternate.type, span
            )
            return ir.SeqStmts([stmt, ir.AssignStmt(alternate, allocation, span)], span)

        def visit_eval_stmt(self, stmt):
            call = stmt.expr
            if not isinstance(call, ir.Call) or call.op.name != opname("buffer.matmul"):
                return stmt
            if interference == "fix-read":
                writeback = core_ir._create_internal_op_call("buffer.store", store.expr.args, {}, span)
                access = ir.EvalStmt(writeback, span)
            else:
                unrelated = core_ir._create_internal_op_call(
                    "buffer.matmul", [*call.args[:2], alternate], {}, span
                )
                access = ir.EvalStmt(unrelated, span)
            return ir.SeqStmts([stmt, access], span)

    program = _rewrite_kernel(program, AddInterference())
    original = aic_function(program)
    _, optimized, lowered, realized = _pipeline(program, options)
    for physical in (aic_function(lowered), aic_function(realized)):
        check_multislot_closed_commands(
            aic_function(optimized), physical, {}, hardware_source=original, tensor_bases=BASES, block_index=0
        )
        oracle = MultiSlotClosedCommands(physical, {}, range(8), BASES, block_index=0)
        order = oracle.run()
        first = next(
            i for i, (call, *_) in enumerate(oracle.calls) if call.op.name == opname("buffer.matmul")
        )
        continuation = next(
            i for i, (call, *_) in enumerate(oracle.calls) if call.op.name == opname("buffer.matmul_acc")
        )
        assert (("payload", first, "C"), ("payload", continuation, "I")) in order
        if interference == "fix-read":
            assert (("payload", first + 1, "C"), ("payload", continuation, "I")) in order
