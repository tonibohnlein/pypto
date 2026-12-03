# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Caller evidence is re-established from the actual serialized token program."""

from typing import cast

import pytest
from pypto import codegen, ir, passes, testing
from pypto.backend.pto_backend import _run_ptoas

from .sync_logical_oracle import CommandExecution, same_payload
from .sync_matmul_cases import capture
from .sync_matmul_oracle import hardware_reference, validate
from .sync_physical_oracle import PhysicalExecution, checked_payload_calls
from .sync_prefill_cases import capture_prefill
from .test_autosync_switch import clone
from .test_nested_sync_repetition import BOUNDS, caller_program, nested_fixture, resident_pipeline_tree
from .test_scoped_logical_sync import dynamic_collective
from .test_scoped_token_families import Uses
from .test_token_sync_lowering import _apply, _project
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def apply(factory, program):
    with passes.PassContext([], enable_pypto_autosync=True, autosync_disjoint_gm=True):
        return factory()(program)


def worker(program, name):
    return next(f for f in program.functions.values() if f.name == name)


def check(original, logical, physical, parameters, *, block=None, minimum_protocol=True):
    calls, emitted_calls = checked_payload_calls(original, physical, parameters, block_index=block)
    reference = hardware_reference(original, calls)
    tokens = Uses(calls, reference[0])
    flags = PhysicalExecution(emitted_calls, reference[0], range(6))
    for function, state in [(logical, tokens), (physical, flags)]:
        environment = {function.params[i]: v for i, v in parameters.items()}
        if block is not None:
            environment["__block_index__"] = block
        state.execute(function.body, environment)
    _, expected = _project(tokens.vertices, tokens.edges, reference[0])
    graph, actual = _project(flags.vertices, flags.edges, reference[0])
    assert actual == expected
    assert reference[2] <= actual
    assert tokens.payload_count == flags.payload_count == len(calls)
    assert not flags.live and not any(flags.pending.values())
    # Same-pipe logical uses lower to a qualified barrier, not a flag pair.
    cross_pipe_uses = sum(n for (a, b), n in tokens.uses.items() if calls[a][2] != calls[b][2])
    assert len(flags.records) == len(flags.waits) == cross_pipe_uses
    assert all(pair in graph for pair in flags.reuses)
    assert all(ids <= set(range(6)) for ids in flags.ids.values())
    # Reuse this independently constructed concrete reference; recomputing its
    # byte conflicts and covers through run_physical would only duplicate work.
    if minimum_protocol:
        assert actual == reference[2]
        expected_pairs = {(a, b) for a, b in reference[3] if calls[a][2] != calls[b][2]}
        assert flags.matched == expected_pairs
        assert len(flags.waits) == len(expected_pairs)
    descriptors = CommandExecution(calls, reference[0])
    environment = {original.params[i]: v for i, v in parameters.items()}
    if block is not None:
        environment["__block_index__"] = block
    descriptors.execute(original.body, environment)
    for before, after in zip(descriptors.actual_allocations, flags.actual_allocations, strict=True):
        same_payload(before, after)
    for (before, selected), (after, actual_slot) in zip(
        descriptors.actual_slots, flags.actual_slots, strict=True
    ):
        same_payload(before.value.args[0], after.value.args[0])
        ir.assert_structural_equal(before.var.type, after.var.type)
        assert selected == actual_slot


def callers(function, starts=(0, 8), *, unknown=False, blocks=None):
    span = function.span

    def ci(n):
        return ir.ConstInt(n, ir.DataType.INDEX, span)

    params = [ir.Var(p.name_hint + "_argument", p.type, span) for p in function.params[:-1]]
    unresolved = ir.Var("unresolved", function.params[-1].type, span)
    calls = [
        ir.EvalStmt(
            ir.Call(ir.GlobalVar(function.name), [*params, ci(n)], function.return_types[0], span), span
        )
        for n in starts
    ]
    if unknown:
        calls.append(
            ir.EvalStmt(
                ir.Call(ir.GlobalVar(function.name), [*params, unresolved], function.return_types[0], span),
                span,
            )
        )
    caller = ir.Function(
        "main",
        [*params, *([unresolved] if unknown else [])],
        [],
        ir.SeqStmts([*calls, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.Orchestration,
    )
    functions = [function, caller]
    if blocks is not None:
        wrapper = ir.Function(
            "launch",
            list(zip(function.params, function.param_directions)),
            function.return_types,
            ir.EvalStmt(
                ir.Call(ir.GlobalVar(function.name), function.params, function.return_types[0], span), span
            ),
            span,
            ir.FunctionType.Spmd,
            attrs={"core_num": ci(blocks)},
        )

        class Redirect(ir.IRMutator):
            def visit_call(self, op):
                if isinstance(op.op, ir.GlobalVar) and op.op.name == function.name:
                    return ir.Call(ir.GlobalVar(wrapper.name), op.args, op.type, op.span)
                return super().visit_call(op)

        functions = [function, wrapper, Redirect().visit_function(caller)]
    return ir.Program(functions, "CallerEvidence", span)


@pytest.mark.parametrize("name", ["matmul", "gemm"])
def test_original_pypto_lib_token_pipeline(name, tmp_path):
    program = capture_prefill(name)
    original = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC)
    inserted = apply(passes.insert_sync, program)
    path = tmp_path / "logical.msgpack"
    ir.serialize_to_file(inserted, str(path))
    restored = ir.deserialize_from_file(str(path))
    assert isinstance(restored, ir.Program)
    logical = apply(passes.optimize_sync, restored)
    physical = apply(passes.lower_sync, logical)
    bounds = testing.sync_parameter_bounds(program)[original.name]
    retained = testing.analyze_placed_sync(original, True, parameter_bounds=bounds)
    for row, col in [(0, 0), (64, 128), (192, 192)]:
        validate(original, retained, parameters={1: row, 3: col})
        check(original, worker(logical, original.name), worker(physical, original.name), {1: row, 3: col})
    source = tmp_path / "kernel.pto"
    source.write_text(
        codegen.PTOCodegen().generate(
            ir.Program([worker(physical, original.name)], "Physical", original.span)
        )
    )
    _run_ptoas(
        str(source),
        str(tmp_path / "kernel.cpp"),
        ["--pto-level=level3", "--pto-arch=a2", "--enable-insert-sync=true"],
    )
    assert (tmp_path / "kernel.cpp").stat().st_size > 0
    # Removing callers must remove their authority, even after successful insertion.
    alone = ir.Program([worker(logical, original.name)], "Alone", original.span)
    with pytest.raises(ValueError, match="established caller range"):
        apply(passes.lower_sync, alone)


@pytest.mark.parametrize("starts", [(0, 8), (9, 12)])
@pytest.mark.parametrize("blocks", [None, 20])
def test_original_dynamic_zero_or_singleton_frame(starts, blocks):
    original = dynamic_collective()
    program = callers(original, starts, blocks=blocks)
    logical = apply(passes.insert_sync, program)
    physical = apply(passes.lower_sync, logical)
    for start in range(starts[0], starts[-1] + 1):
        check(
            original,
            worker(logical, original.name),
            worker(physical, original.name),
            {2: start},
            block=7 if blocks else None,
        )
    # No numerical-zero placeholder may replace the original dynamic start.
    for result in [logical, physical]:
        text = ir.python_print(worker(result, original.name), format=False)
        assert "range(start, 9, 10" in text


@pytest.mark.parametrize("unknown,starts", [(True, (0, 8)), (False, (0, 9))])
def test_changed_caller_contract_refuses_atomically(unknown, starts):
    original = dynamic_collective()
    logical = apply(passes.insert_sync, callers(original))
    program = callers(worker(logical, original.name), starts, unknown=unknown)
    snapshot = ir.serialize(program)
    with pytest.raises(ValueError, match="established caller range|guarded regional activation"):
        apply(passes.lower_sync, program)
    assert ir.serialize(program) == snapshot


def test_actual_duplicate_uses_survive_caller_transport():
    original = dynamic_collective()
    logical = apply(passes.insert_sync, callers(original))

    class Duplicate(ir.IRMutator):
        def visit_eval_stmt(self, op):
            if isinstance(op.expr, ir.Call) and op.expr.op.name == ir.get_op("sync.wait").name:
                return ir.SeqStmts([op, op], op.span)
            return op

    edited = Duplicate().visit_function(worker(logical, original.name))
    modified = callers(edited)
    lowered = apply(passes.lower_sync, modified)
    for start in (0, 4, 8):
        check(original, edited, worker(lowered, original.name), {2: start}, minimum_protocol=False)


def test_dynamic_coordinate_guard_does_not_use_placeholder_zero():
    original = dynamic_collective()
    logical = worker(apply(passes.insert_sync, callers(original)), original.name)
    assert isinstance(logical.body, ir.SeqStmts)
    outer = cast(ir.SeqStmts, logical.body).stmts[-2]
    assert isinstance(outer, ir.ForStmt)

    class Guard(ir.IRMutator):
        def visit_eval_stmt(self, op):
            if isinstance(op.expr, ir.Call) and op.expr.op.name == ir.get_op("sync.wait").name:
                condition = ir.Eq(
                    outer.loop_var, ir.ConstInt(0, ir.DataType.INDEX, op.span), ir.DataType.BOOL, op.span
                )
                return ir.IfStmt(condition, op, None, [], op.span)
            return op

    modified = callers(Guard().visit_function(logical))
    with pytest.raises(ValueError, match="symbolic guard requires its original start"):
        apply(passes.lower_sync, modified)


def block_resident(blocks=10, stop=9, step=10, start_offset=0):
    original = resident_pipeline_tree(2, 2, 1)
    span = original.span
    parameter = ir.Var("unused_start", ir.ScalarType(ir.DataType.INDEX), span)
    block_var = ir.Var("block", parameter.type, span)
    start_var = ir.Var("start", parameter.type, span) if start_offset else block_var
    assert isinstance(original.body, ir.SeqStmts)
    outer = cast(ir.SeqStmts, original.body).stmts[-2]
    assert isinstance(outer, ir.ForStmt)
    dynamic = ir.ForStmt(
        outer.loop_var,
        start_var,
        ir.ConstInt(stop, ir.DataType.INDEX, span),
        ir.ConstInt(step, ir.DataType.INDEX, span),
        [],
        outer.body,
        [],
        span,
    )
    definition = ir.AssignStmt(
        block_var, ir.Call(ir.get_op("buffer.get_block_idx"), [], block_var.type, span), span
    )
    definitions = [definition]
    if start_offset:
        shifted = ir.Add(
            block_var, ir.ConstInt(start_offset, ir.DataType.INDEX, span), ir.DataType.INDEX, span
        )
        definitions.append(ir.AssignStmt(start_var, shifted, span))
    function = ir.Function(
        original.name,
        [*zip(original.params, original.param_directions), parameter],
        original.return_types,
        ir.SeqStmts(
            [
                *definitions,
                *cast(ir.SeqStmts, original.body).stmts[:-2],
                dynamic,
                cast(ir.SeqStmts, original.body).stmts[-1],
            ],
            span,
        ),
        span,
        original.func_type,
        ir_stage=original.ir_stage,
    )
    # The unused scalar parameter remains qualified; the block start now needs
    # its own explicit launch range. Eight blocks are all active; ten straddle.
    return function, callers(function, blocks=blocks)


@pytest.mark.parametrize("blocks", [8, 10])
def test_block_dependent_start_requires_uniform_activation(blocks):
    function, program = block_resident(blocks)
    if blocks == 10:
        # Activation case transport is now explicit: both the active and
        # empty intervals must lower from the same actual token program.
        logical = apply(passes.insert_sync, program)
        physical = apply(passes.lower_sync, logical)
        for block in (0, 8, 9):
            check(
                function,
                worker(logical, function.name),
                worker(physical, function.name),
                {len(function.params) - 1: 0},
                block=block,
            )
    else:
        logical = apply(passes.insert_sync, program)
        physical = apply(passes.lower_sync, logical)
        for block in (0, 4, 7):
            check(
                function,
                worker(logical, function.name),
                worker(physical, function.name),
                {len(function.params) - 1: 0},
                block=block,
            )


@pytest.mark.parametrize("offset", [0, 2**63 - 25], ids=["block-coordinate", "near-index-limit"])
def test_block_phase_guards_keep_zero_or_one_visit(offset):
    function, program = block_resident(13, offset + 11, 13, start_offset=offset)
    logical = apply(passes.insert_sync, program)
    physical = apply(passes.lower_sync, logical)
    worker_body = worker(physical, function.name)
    assert not worker_body.attrs.get("autosync_fallback_reason")
    for block in range(13):
        check(
            function,
            worker(logical, function.name),
            worker_body,
            {len(function.params) - 1: 0},
            block=block,
        )


def test_block_phase_guards_leave_unsupported_strides_to_original_route():
    _, program = block_resident(13, 11, 3)
    # This start domain spans several strides, beyond the launch partition
    # proof used by phase sharing. The explicit insertion route still refuses.
    with pytest.raises(ValueError, match="start range narrower than one loop stride"):
        apply(passes.insert_sync, program)


def test_parameterized_gemm_token_size_is_trip_compact():
    counts = []
    for trips in (4, 8, 64, 1000000):
        program = capture_prefill("gemm", trips)
        logical = apply(passes.insert_sync, program)
        physical = apply(passes.lower_sync, logical)
        summary = []

        class Count(ir.IRVisitor):
            def visit_call(self, op):
                if op.op.name in {
                    ir.get_op(n).name
                    for n in ("sync.record", "sync.wait", "system.set_flag", "system.wait_flag")
                }:
                    summary.append(op.op.name)
                super().visit_call(op)

        for result in (logical, physical):
            for function in result.functions.values():
                if function.func_type == ir.FunctionType.AIC:
                    Count().visit_function(function)
        counts.append(sorted(summary))
    assert all(count == counts[0] for count in counts)


def test_multifunction_refusal_preserves_whole_program():
    finite = _apply(passes.insert_sync, capture("matmul_64"))
    original = dynamic_collective()
    qualified = apply(passes.insert_sync, callers(original))
    unqualified = callers(worker(qualified, original.name), unknown=True)
    program = ir.Program([finite, *unqualified.functions.values()], "AtomicLowering", original.span)
    snapshot = ir.serialize(program)
    with pytest.raises(ValueError, match="established caller range"):
        apply(passes.lower_sync, program)
    assert ir.serialize(program) == snapshot


def test_caller_reactivation_does_not_regenerate_missing_tokens():
    original = dynamic_collective()
    absent = apply(passes.insert_sync, callers(original, (9, 12)))
    supplied = worker(absent, original.name)
    # Editing callers can invalidate demand coverage of already inserted IR.
    # LowerSync is a token interpreter, not a fresh dependence analysis.
    active = callers(supplied, (0, 8))
    with pytest.raises(ValueError, match="established caller range"):
        apply(passes.lower_sync, active)
    apply(passes.lower_sync, callers(supplied, (10, 11)))


@pytest.mark.parametrize("counts", [(0, 2), (2, 0), (1, 1), (2, 3), (2, 1, 3)])
@pytest.mark.parametrize("repeats", [1, 2])
def test_perfect_nested_frames_use_scoped_token_transport(counts, repeats):
    original = nested_fixture(counts, repeats=repeats)
    parameters = {1: 16, 3: 128}
    # Check the production representation against original byte effects, actual
    # covers, all four queries and storage boundaries.
    scoped = testing.analyze_placed_sync(original, True, parameter_bounds=BOUNDS)
    validate(original, scoped, parameters=parameters)
    program = caller_program(original)
    logical = apply(passes.insert_sync, program)
    physical = apply(passes.lower_sync, logical)
    production = apply(passes.realize_sync, program)
    ir.assert_structural_equal(physical, production)
    check(original, worker(logical, original.name), worker(physical, original.name), parameters)


def test_perfect_nested_token_transport_size_does_not_unfold_counts():
    inventories = []
    for counts in [(2, 3), (2, 1000), (1000, 3), (1000000, 1000000)]:
        original = nested_fixture(counts)
        logical = apply(passes.insert_sync, caller_program(original))
        selected = worker(logical, original.name)
        info = testing.inspect_scoped_token_families(selected, parameter_bounds=BOUNDS)
        physical = apply(passes.lower_sync, logical)
        assert dict(worker(physical, original.name).attrs)["pypto_autosync"]
        inventories.append((len(info["families"]), sum(len(f["axes"]) for f in info["families"])))
    # A singleton carry interval elides its axis at the smallest count. The
    # retained family bound remains fixed; growing visits add no occurrences.
    assert all(families == 7 and axes <= 5 for families, axes in inventories)
    assert inventories[-1] == inventories[-2]


def launch_vec(stop=68, blocks=24, moving_output=False):
    """Launch-strided disjoint GM tiles with reused local Vec storage."""
    original = vec_fixture(1)
    span = original.span
    index = ir.DataType.INDEX

    def ci(n):
        return ir.ConstInt(n, index, span)

    block = ir.Var("block", ir.ScalarType(index), span)
    unused = ir.Var("unused", ir.ScalarType(index), span)
    old_loop = cast(ir.SeqStmts, original.body).stmts[-2]
    assert isinstance(old_loop, ir.ForStmt)
    tensor_type = ir.TensorType([max(stop, 1) * 2, 8], ir.DataType.FP32)
    params = [ir.Var(p.name_hint, tensor_type, span) for p in original.params]
    replacement = dict(zip(original.params, params))

    class Accesses(ir.IRMutator):
        def visit_call(self, op):
            if op.op.name in {ir.get_op("buffer.load").name, ir.get_op("buffer.store").name}:
                args = [replacement.get(a, a) if isinstance(a, ir.Var) else a for a in op.args]
                if op.op.name == ir.get_op("buffer.load").name or moving_output:
                    args[1] = ir.MakeTuple([ir.Mul(old_loop.loop_var, ci(2), index, span), ci(0)], span)
                return ir.Call(op.op, args, op.type, op.span)
            return super().visit_call(op)

    loop = ir.ForStmt(
        old_loop.loop_var,
        block,
        ci(stop),
        ci(blocks),
        [],
        Accesses().visit_stmt(old_loop.body),
        [],
        span,
    )
    definition = ir.AssignStmt(block, ir.Call(ir.get_op("buffer.get_block_idx"), [], block.type, span), span)
    function = ir.Function(
        "launch_vec",
        [*zip(params, original.param_directions), unused],
        [tensor_type],
        ir.SeqStmts(
            [
                definition,
                *cast(ir.SeqStmts, original.body).stmts[:-2],
                loop,
                ir.ReturnStmt([params[-1]], span),
            ],
            span,
        ),
        span,
        original.func_type,
        ir_stage=original.ir_stage,
    )
    return function, callers(function, starts=(0,), blocks=blocks)


@pytest.mark.parametrize("stop", [0, 1, 20, 24, 25, 48, 68])
@pytest.mark.parametrize("moving_output", [False, True])
def test_launch_strided_frames_roundtrip_and_reuse(stop, moving_output, tmp_path):
    """One symbolic recipe covers every worker, including empty tail visits."""
    function, program = launch_vec(stop, moving_output=moving_output)
    logical = apply(passes.insert_sync, program)
    path = tmp_path / "launch.msgpack"
    ir.serialize_to_file(logical, str(path))
    logical = ir.deserialize_from_file(str(path))
    physical = apply(passes.lower_sync, apply(passes.optimize_sync, logical))
    for block in range(24):
        check(
            function,
            worker(logical, function.name),
            worker(physical, function.name),
            {len(function.params) - 1: 0},
            block=block,
        )


def test_launch_strided_multi_threshold_remains_unavailable():
    _, program = block_resident(49, stop=68, step=24)
    snapshot = ir.serialize(program)
    with pytest.raises(ValueError, match="narrower than one loop stride"):
        apply(passes.insert_sync, program)
    assert ir.serialize(program) == snapshot


@pytest.mark.parametrize("moving_output", [False, True])
def test_launch_strided_token_and_flag_size_is_trip_compact(moving_output):
    inventories = []
    for count in (10, 1000, 1000000):
        function, program = launch_vec(24 * count - 4, moving_output=moving_output)
        logical = apply(passes.insert_sync, program)
        physical = apply(passes.lower_sync, logical)
        inventory = []
        for result in (logical, physical):
            names = []

            class Commands(ir.IRVisitor):
                def visit_call(self, op):
                    if op.op.name in {
                        ir.get_op(n).name
                        for n in ("sync.record", "sync.wait", "system.set_flag", "system.wait_flag")
                    }:
                        names.append(op.op.name)
                    super().visit_call(op)

            Commands().visit_function(worker(result, function.name))
            inventory.append(sorted(names))
        inventories.append(inventory)
    assert inventories[0] == inventories[1] == inventories[2]


@pytest.mark.parametrize("moving_output", [False, True])
def test_launch_strided_retained_covers_queries_and_selectors(moving_output):
    function, _ = launch_vec(moving_output=moving_output)
    for bounds in ((0, 19), (20, 23)):
        retained = testing.analyze_placed_sync(
            function, True, parameter_bounds={3: (0, 0)}, block_bounds=bounds
        )
        for block in (bounds[0], bounds[1]):
            validate(function, retained, parameters={3: 0}, block_index=block)
        if moving_output and bounds[0] == 0:
            # Visit 0 writes rows 0/1; visit 1 starts at row48. A missing
            # bridge-cell entry must not turn point export into unavailable.
            output = next(
                i
                for i, domain in enumerate(retained.describe()["storage"])
                if domain["name"] == function.params[2].name_hint
            )
            absent = retained.boundary(output, 2, 0, {3: 0}, 0)
            assert absent is not None
            assert absent["first_writer"] is absent["last_writer"] is None
            assert not any(absent["first_readers"]) and not any(absent["last_readers"])


@pytest.mark.parametrize("kind", ["replay", "stationary_read", "overlap", "outside_read", "two_owners"])
def test_visit_owned_launch_output_keeps_scope_and_separation_refusals(kind):
    function, _ = launch_vec(
        stop=3 if kind == "overlap" else 68, blocks=1 if kind == "overlap" else 24, moving_output=True
    )
    span = function.span

    def ci(n):
        return ir.ConstInt(n, ir.DataType.INDEX, span)

    original_loop = cast(ir.SeqStmts, function.body).stmts[-2]
    assert isinstance(original_loop, ir.ForStmt)

    class Invalid(ir.IRMutator):
        def visit_call(self, op):
            args = list(op.args)
            if kind == "stationary_read":
                if op.op.name == ir.get_op("buffer.store").name:
                    args[-1] = function.params[0]
                elif op.op.name == ir.get_op("buffer.load").name and args[0].same_as(function.params[0]):
                    args[1] = ir.MakeTuple(
                        [
                            ir.Mul(
                                cast(ir.AssignStmt, cast(ir.SeqStmts, function.body).stmts[0]).var,
                                ci(2),
                                ir.DataType.INDEX,
                                span,
                            ),
                            ci(0),
                        ],
                        span,
                    )
            if kind == "overlap" and op.op.name in {
                ir.get_op("buffer.load").name,
                ir.get_op("buffer.store").name,
            }:
                args[1] = ir.MakeTuple([original_loop.loop_var, ci(0)], span)
            return ir.Call(op.op, args, op.type, op.span)

    if kind == "replay":
        loop = ir.ForStmt(
            ir.Var("replay", ir.ScalarType(ir.DataType.INDEX), span),
            ci(0),
            ci(1),
            ci(1),
            [],
            ir.SeqStmts([original_loop, ir.YieldStmt([], span)], span),
            [],
            span,
        )
        body = ir.SeqStmts(
            [*cast(ir.SeqStmts, function.body).stmts[:-2], loop, cast(ir.SeqStmts, function.body).stmts[-1]],
            span,
        )
    elif kind in {"outside_read", "two_owners"}:
        first_load = cast(ir.EvalStmt, cast(ir.SeqStmts, original_loop.body).stmts[0]).expr
        assert isinstance(first_load, ir.Call)
        args = list(first_load.args)
        args[0] = function.params[2]
        args[1] = ir.MakeTuple(
            [
                ir.Mul(
                    cast(ir.AssignStmt, cast(ir.SeqStmts, function.body).stmts[0]).var,
                    ci(2),
                    ir.DataType.INDEX,
                    span,
                ),
                ci(0),
            ],
            span,
        )
        extra = ir.EvalStmt(ir.Call(first_load.op, args, first_load.type, span), span)
        if kind == "two_owners":
            # A second translated write interval is another owner even if its
            # counter starts at the same value and reuses the same local tile.
            iv = ir.Var("second_visit", original_loop.loop_var.type, span)
            store = cast(ir.EvalStmt, cast(ir.SeqStmts, original_loop.body).stmts[-2]).expr
            assert isinstance(store, ir.Call)
            args = list(store.args)
            args[1] = ir.MakeTuple([ir.Mul(iv, ci(2), ir.DataType.INDEX, span), ci(0)], span)
            extra = ir.ForStmt(
                iv,
                original_loop.start,
                original_loop.stop,
                original_loop.step,
                [],
                ir.SeqStmts(
                    [ir.EvalStmt(ir.Call(store.op, args, store.type, span), span), ir.YieldStmt([], span)],
                    span,
                ),
                [],
                span,
            )
        body = ir.SeqStmts(
            [*cast(ir.SeqStmts, function.body).stmts[:-1], extra, cast(ir.SeqStmts, function.body).stmts[-1]],
            span,
        )
    else:
        body = Invalid().visit_stmt(function.body)
    edited = ir.Function(
        function.name,
        list(zip(function.params, function.param_directions)),
        function.return_types,
        body,
        span,
        function.func_type,
        ir_stage=function.ir_stage,
    )
    program = callers(edited, starts=(0,), blocks=1 if kind == "overlap" else 24)
    snapshot = ir.serialize(program)
    with pytest.raises(ValueError, match="Visit-owned|visit-owned"):
        apply(passes.insert_sync, program)
    assert ir.serialize(program) == snapshot


@pytest.mark.parametrize("blocks", [8, 10])
@pytest.mark.parametrize("via_graph", [False, True], ids=["direct", "graph"])
def test_launch_count_stride_uses_all_caller_evidence(blocks, via_graph):
    original, _ = block_resident(blocks=blocks, stop=blocks - 1, step=blocks)

    class RuntimeStep(ir.IRMutator):
        def visit_for_stmt(self, op):
            if isinstance(op.start, ir.Var) and op.start.name_hint == "block":
                return ir.ForStmt(
                    op.loop_var,
                    op.start,
                    op.stop,
                    ir.Call(ir.get_op("buffer.get_block_num"), [], op.step.type, op.span),
                    op.iter_args,
                    op.body,
                    op.return_vars,
                    op.span,
                )
            return super().visit_for_stmt(op)

    dynamic = RuntimeStep().visit_function(original)
    program = callers(dynamic, blocks=blocks)
    if via_graph:
        graph = clone(program["main"], name="graph", kind=ir.FunctionType.Graph)
        program = ir.Program([dynamic, program["launch"], graph], "GraphLaunch", dynamic.span)
    snapshot = ir.serialize(program)
    logical = apply(passes.insert_sync, program)
    physical = apply(passes.lower_sync, logical)
    assert ir.serialize(program) == snapshot
    # Independent byte conflicts, matching and reuse against the equivalent
    # literal-step reference, including a worker with an empty invocation.
    for block in (0, blocks - 1):
        check(
            original,
            worker(logical, original.name),
            worker(physical, original.name),
            {len(original.params) - 1: 0},
            block=block,
        )
    archived = ir.deserialize(ir.serialize(worker(logical, original.name)))
    # Narrower block indices fit the old hull, but get_block_num was folded
    # into the loop step. This requires equality of the launch counts.
    with pytest.raises(ValueError, match="launch count"):
        apply(passes.lower_sync, callers(archived, blocks=blocks - 1))
    if via_graph:
        class ChangeWidth(ir.IRMutator):
            def visit_call(self, op):
                if op.op.name == "launch":
                    width = ir.ConstInt(blocks + 1, ir.DataType.INDEX, op.span)
                    return ir.set_call_attrs(op, {"core_num": width})
                return super().visit_call(op)

        other = clone(ChangeWidth().visit_function(graph), name="other_caller")
        conflicting = ir.Program(
            [dynamic, program["launch"], graph, other], "ConflictingWidths", dynamic.span
        )
        evidence = testing.sync_invocation_evidence(conflicting)
        assert evidence["block_counts"][dynamic.name] == (blocks, blocks + 1)
        rebound = ir.Program([archived, program["launch"], graph, other], "ReboundWidths", dynamic.span)
        with pytest.raises(ValueError, match="launch count"):
            apply(passes.lower_sync, rebound)
    unbound = ir.Program([dynamic], "NoCaller", dynamic.span)
    with pytest.raises(ValueError, match="caller range|constant|step|loop"):
        apply(passes.insert_sync, unbound)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
