# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the same composed Buffer region in standalone and authored mixed compilation units."""

from itertools import product

import pytest
from pypto import codegen, ir, passes
from pypto._function_attrs import AUTOSYNC_LOCAL_PLANNER_ATTR
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas

from .qualify_captured_child_commands import EventOrder
from .sync_closed_command_oracle import opname
from .test_autosync_switch import clone
from .test_region_sequence import _repeated_guarded_tail, _required_order, sequence_store_fixture
from .test_regional_reader_boundary import FlagCuts, _mixed_reader_program

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _replace_endpoint(program, replacement):
    return ir.Program(
        [replacement if f.name == replacement.name else f for f in program.functions.values()],
        program.name,
        program.span,
    )


def _realize(program, policy="exact"):
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy=policy,
    ):
        return passes.realize_sync()(program)


def _programs(repeated):
    original = sequence_store_fixture().get_function("worker")
    mixed = _mixed_reader_program(original, tensor_indices=(4,))
    vec = mixed.get_function("vec")
    span = vec.span
    if repeated:
        # Change the loop tree while retaining the same registered operations.
        # The compact producer still has 65 visits. The guarded consumer now
        # occurs inside a second loop with a nonzero origin and stride.
        *prefix, guard, terminal = vec.body.stmts

        def number(n):
            return ir.ConstInt(n, ir.DataType.INDEX, span)

        row = ir.Var("row", ir.ScalarType(ir.DataType.INDEX), span)
        (guarded_store,) = guard.then_body.stmts.stmts
        call = guarded_store.expr
        tile, _, extent, output = call.args
        store = ir.EvalStmt(
            ir.Call(call.op, [tile, ir.MakeTuple([row, number(0)], span), extent, output], call.type, span),
            span,
        )
        guard = ir.IfStmt(
            guard.condition, ir.ControlFlowBody([store], [], span), ir.ControlFlowBody(span), [], span
        )
        tail = ir.ForStmt(
            row,
            number(3),
            number(9),
            number(3),
            [],
            ir.ControlFlowBody([guard], [], span),
            [],
            span,
        )
        vec = clone(vec, body=ir.SeqStmts([*prefix, tail, terminal], span))
        mixed = _replace_endpoint(mixed, vec)
    # Use the actual output and scalar ABI of the mixed endpoint in both
    # compilations, including the shape and direction of the GM output.
    body = [
        s
        for s in vec.body.stmts[:-1]
        if not (
            isinstance(s, ir.EvalStmt)
            and s.expr.op.name in (opname("system.set_ffts"), opname("system.sync_wait"))
        )
    ]
    standalone = ir.Function(
        "worker",
        [(vec.params[i], vec.param_directions[i]) for i in (4, 5)],
        [],
        ir.SeqStmts([*body, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([standalone], "Standalone", span), mixed


def _trace(function, enabled, *, scalar_memory=None):
    output, control = len(function.params) - 2, len(function.params) - 1
    trace = FlagCuts(function, {control: enabled}, {output: 1048576}, scalar_memory=scalar_memory)
    trace.max_loop_visits = 65
    trace.execute(function.body, dict(trace.env))
    assert not trace.live
    order = EventOrder(trace.vertices, trace.edges)
    assert all(edge in order for edge in trace.reuses)
    return trace, order


def _check_plan(original, candidate, enabled, *, exact=False, scalar_memory=None):
    before, _ = _trace(original, enabled, scalar_memory=scalar_memory)
    after, order = _trace(candidate, enabled, scalar_memory=scalar_memory)
    assert before.descriptors == after.descriptors
    assert before.payloads == after.payloads
    for (a, cut_a), (b, cut_b) in zip(before.authored, after.authored, strict=True):
        assert a.same_as(b) and cut_a == cut_b
    required = _required_order(before)
    vertices = [v for v in before.vertices if v[0] == "payload"]
    for pair in product(vertices, repeat=2):
        if pair in required:
            assert pair in order, pair
        elif exact:
            assert pair not in order, pair
    return after


@pytest.mark.parametrize("repeated", [False, True], ids=["guarded-store", "repeat-with-inner-guard"])
def test_standalone_and_mixed_sequence_preserve_all_original_relations(repeated, tmp_path):
    standalone, mixed = _programs(repeated)
    plain = _realize(standalone).get_function("worker")
    unit = _realize(mixed)
    endpoint = unit.get_function("vec")
    for leaf in (plain, endpoint):
        assert leaf.attrs.get("autosync_region_providers") == "compact,finite_vec", leaf.attrs
        assert leaf.attrs["pypto_autosync"]
    assert all(unit.get_function(name).attrs["autosync_whole_module"] for name in ("cube", "vec"))
    assert endpoint.attrs["autosync_access_precision"] == "exact_local_demands"
    for enabled in (0, 1):
        ordinary = _check_plan(standalone.get_function("worker"), plain, enabled, exact=True)
        peer = _check_plan(mixed.get_function("vec"), endpoint, enabled, exact=True)
        assert peer.payloads == ordinary.payloads and peer.descriptors == ordinary.descriptors
        # Attaching the authored FFTS operations preserves the local captures,
        # consuming waits and their literal bank assignments on each visit.
        assert peer.flag_cuts == ordinary.flag_cuts
        assert len(peer.payloads) == 65 + enabled * (2 if repeated else 1)
        assert [cut for _, cut in peer.authored] == [0, 0]

    if find_ptoas_binary() is not None:
        leaves = [unit.get_function(name) for name in ("cube", "vec")]
        pto = codegen.PTOCodegen().generate(
            ir.Program(leaves, "unit", unit.span), emit_tile_addr=True, emit_source_loc=False
        )
        assert pto.count("pto.set_ffts") == 2 and pto.count("pto.sync.set") == pto.count("pto.sync.wait") == 1
        source, cpp = tmp_path / "unit.pto", tmp_path / "unit.cpp"
        source.write_text(pto)
        _run_ptoas(
            str(source), str(cpp), ["--enable-insert-sync=false", "--pto-level=level3", "--pto-arch=a2"]
        )
        native = cpp.read_text()
        assert "TEXPANDS(" in native and "wait_flag(PIPE_V, PIPE_MTE3," in native and "TSTORE(" in native


def test_adjacent_compact_regions_keep_the_same_order_in_a_mixed_endpoint():
    original = sequence_store_fixture().get_function("worker")
    span = original.span
    *allocations, loop, guard, terminal = original.body.stmts
    side = allocations[-1].var
    fill = loop.body.stmts.stmts[0].expr
    write_side = ir.EvalStmt(ir.Call(fill.op, [fill.args[0], side], fill.type, span), span)
    sibling = ir.ForStmt(
        ir.Var("warmup_row", loop.loop_var.type, span),
        loop.start,
        ir.ConstInt(5, ir.DataType.INDEX, span),
        loop.step,
        [],
        ir.ControlFlowBody([write_side], [], span),
        [],
        span,
    )
    worker = clone(original, body=ir.SeqStmts([*allocations, sibling, loop, guard, terminal], span))
    # The first loop's Vec writes occupy a disjoint allocation. The second
    # loop writes the bytes that the final conditional GM store may read.
    mixed = _mixed_reader_program(worker, tensor_indices=(4,))
    standalone = _realize(ir.Program([worker], "AdjacentRegions", span)).get_function("worker")
    endpoint = _realize(mixed).get_function("vec")
    for candidate in (standalone, endpoint):
        assert candidate.attrs["autosync_analysis_policy"] == "regional_sequence", candidate.attrs
    for enabled in (0, 1):
        ordinary = _check_plan(worker, standalone, enabled, exact=True)
        peer = _check_plan(mixed.get_function("vec"), endpoint, enabled, exact=True)
        assert ordinary.flag_cuts == peer.flag_cuts
        assert len(peer.payloads) == 70 + enabled
        assert [cut for _, cut in peer.authored] == [0, 0]


def test_composed_endpoint_rolls_back_with_unqualified_mate():
    _, mixed = _programs(True)

    class RemoveSetup(ir.IRMutator):
        def visit_eval_stmt(self, stmt):
            if stmt.expr.op.name == opname("system.set_ffts"):
                return ir.SeqStmts([], stmt.span)
            return super().visit_eval_stmt(stmt)

    cube = mixed.get_function("cube")
    changed = clone(cube, body=RemoveSetup().visit_stmt(cube.body))
    invalid = _replace_endpoint(mixed, changed)
    result = _realize(invalid, "conservative_prefix")
    for name in ("cube", "vec"):
        candidate = result.get_function(name)
        assert not candidate.attrs["pypto_autosync"]
        assert "setup must precede" in candidate.attrs["autosync_fallback_reason"]
        ir.assert_structural_equal(candidate.body, invalid.get_function(name).body)


@pytest.mark.parametrize("policy", ["exact", "conservative_prefix"])
def test_exact_endpoint_with_a_mate_that_needs_an_imported_protocol_cut(policy):
    _, mixed = _programs(True)
    cube = mixed.get_function("cube")
    statements = list(cube.body.stmts)
    setup_index = next(
        i
        for i, s in enumerate(statements)
        if isinstance(s, ir.EvalStmt) and s.expr.op.name == opname("system.set_ffts")
    )
    setup = statements.pop(setup_index)
    # A load precedes FFTS setup. The native publication still follows setup
    # and the output store. This interior cut needs the protocol-aware plan.
    load_index = next(
        i
        for i, s in enumerate(statements)
        if isinstance(s, ir.EvalStmt) and s.expr.op.name == opname("buffer.load")
    )
    statements.insert(load_index + 1, setup)
    changed = clone(cube, body=ir.SeqStmts(statements, cube.span))
    program = _replace_endpoint(mixed, changed)
    result = _realize(program, policy)
    endpoints = [result.get_function(name) for name in ("cube", "vec")]
    if policy == "exact":
        assert AUTOSYNC_LOCAL_PLANNER_ATTR not in endpoints[0].attrs
        assert endpoints[1].attrs[AUTOSYNC_LOCAL_PLANNER_ATTR] == "regional sequence"
        for fn in endpoints:
            assert not fn.attrs["pypto_autosync"]
            ir.assert_structural_equal(fn.body, program.get_function(fn.name).body)
        return
    assert all(fn.attrs["autosync_whole_module"] for fn in endpoints), [fn.attrs for fn in endpoints]
    assert endpoints[0].attrs["autosync_access_precision"] != "exact_local_demands"
    assert endpoints[1].attrs["autosync_region_providers"] == "compact,finite_vec"
    assert endpoints[1].attrs["autosync_access_precision"] == "exact_local_demands"
    _check_plan(changed, endpoints[0], 1)
    _check_plan(mixed.get_function("vec"), endpoints[1], 1, exact=True)


@pytest.mark.parametrize("policy", ["exact", "conservative_prefix"])
def test_unbound_exact_sequence_preserves_the_unit_policy(policy):
    # The exact crossing relation is known. Binding its recurring return ACK
    # would additionally order an independent low-half read and side fill.
    program, _, _, _ = _repeated_guarded_tail(False, independent=True)
    mixed = _mixed_reader_program(program.get_function("worker"), tensor_indices=(3,))
    realized = _realize(mixed, policy)
    cube, vec = (realized.get_function(n) for n in ("cube", "vec"))
    if policy == "exact":
        for endpoint in (cube, vec):
            assert not endpoint.attrs["pypto_autosync"]
            assert "consuming reuse could add ordering" in endpoint.attrs["autosync_fallback_reason"]
            ir.assert_structural_equal(endpoint.body, mixed.get_function(endpoint.name).body)
    else:
        assert cube.attrs["autosync_whole_module"] and vec.attrs["autosync_whole_module"], vec.attrs
        assert cube.attrs["autosync_access_precision"] == "exact_local_demands"
        assert vec.attrs["autosync_access_precision"] != "exact_local_demands"
        # Formal 3 supplies the 16 FP32 elements loaded on each compact visit.
        memory = {("gm", 3 * 4096 + byte): float(byte // 4) for byte in range(64)}
        for enabled in (0, 1):
            _check_plan(mixed.get_function("vec"), vec, enabled, scalar_memory=memory)
