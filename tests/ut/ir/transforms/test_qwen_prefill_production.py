# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Original Qwen bodies through the ordinary opt-in whole-program pass."""

import ast
import inspect
from itertools import combinations

import pytest
from pypto import codegen, ir, passes, testing
from pypto import language as pl
from pypto._function_attrs import AUTOSYNC_FALLBACK_REASON_ATTR, PYPTO_AUTOSYNC_ATTR
from pypto.backend import BackendType
from pypto.runtime import RunConfig

from .sync_closed_command_oracle import ClosedCommands
from .sync_matmul_cases import staged_fixture
from .sync_matmul_oracle import protected_accumulator_pairs, sequence_stmts
from .sync_physical_oracle import PhysicalExecution, checked_payload_calls, run_physical
from .sync_qwen_prefill_cases import FIXTURES, capture_qwen_projection, control_calls, source_body_ast
from .test_token_sync_lowering import _project

pytestmark = pytest.mark.usefixtures("ascend_backend")


def sync_context(disjoint, policy="exact"):
    return passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_disjoint_gm=disjoint,
        autosync_policy=policy,
    )


def realize(program, disjoint=True, policy="exact"):
    with sync_context(disjoint, policy):
        return passes.realize_sync()(program)


MLP_M_TILE, MLP_BAND_WIDTH, SILU_OUT_CHUNK, SILU_SPMD_BLOCKS = 128, 4352, 64, 24


@pl.jit(auto_scope=False)
def silu_prefill(
    gate_up_acc_b: pl.Tensor[[2 * MLP_M_TILE, MLP_BAND_WIDTH], pl.FP32],
    mlp_silu_b: pl.Out[pl.Tensor[[MLP_M_TILE, MLP_BAND_WIDTH], pl.BF16]],
) -> pl.Tensor[[MLP_M_TILE, MLP_BAND_WIDTH], pl.BF16]:
    silu_band_blocks = MLP_BAND_WIDTH // SILU_OUT_CHUNK
    with pl.manual_scope():
        with pl.spmd(SILU_SPMD_BLOCKS, name_hint="silu_spmd"):
            silu_core = pl.tile.get_block_idx()
            for rel_sb in pl.range(silu_core, silu_band_blocks, SILU_SPMD_BLOCKS):
                so0 = rel_sb * SILU_OUT_CHUNK
                silu_gate = pl.slice(gate_up_acc_b, [MLP_M_TILE, SILU_OUT_CHUNK], [0, so0])
                silu_up = pl.slice(gate_up_acc_b, [MLP_M_TILE, SILU_OUT_CHUNK], [MLP_M_TILE, so0])
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(silu_gate)), 1.0))
                mlp_chunk = pl.mul(pl.mul(silu_gate, sigmoid), silu_up)
                mlp_silu_b = pl.assemble(mlp_silu_b, pl.cast(mlp_chunk, target_type=pl.BF16), [0, so0])
    return mlp_silu_b


@pytest.mark.parametrize("stop", [68, 44])
def test_silu_prefill_uses_original_loop_boundaries(stop):
    def launch_body(source):
        return next(
            source_body_ast(ast.Module(body=node.body, type_ignores=[]))
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.With)
            for item in node.items
            if isinstance(item.context_expr, ast.Call)
            for keyword in item.context_expr.keywords
            if keyword.arg == "name_hint"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value == "silu_spmd"
        )

    assert launch_body(inspect.getsource(silu_prefill._func)) == launch_body(
        (FIXTURES / "prefill_fwd.py.source").read_text()
    )
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO):
        original = silu_prefill.lower(config=RunConfig(arch=BackendType.Ascend910))

    class LimitVisits(ir.IRMutator):
        def visit_for_stmt(self, op):
            # The standalone launch has one loop. A stop of 44 retains the
            # placed payload but gives the last four workers a single visit.
            assert isinstance(op.stop, ir.ConstInt) and op.stop.value == 68
            return ir.ForStmt(
                op.loop_var,
                op.start,
                ir.ConstInt(stop, ir.DataType.INDEX, op.span),
                op.step,
                op.iter_args,
                op.body,
                op.return_vars,
                op.span,
                op.kind,
                op.attrs,
                op.hardware_loop_policy,
            )

    if stop != 68:
        original = LimitVisits().visit_program(original)
    original_worker = next(f for f in original.functions.values() if f.func_type == ir.FunctionType.AIV)
    physical = realize(original, policy="conservative_prefix")
    worker = next(f for f in physical.functions.values() if f.func_type == ir.FunctionType.AIV)
    assert dict(worker.attrs)[PYPTO_AUTOSYNC_ATTR], dict(worker.attrs)
    pto = codegen.PTOCodegen().generate(ir.Program([worker], "SiLU", worker.span), emit_tile_addr=True)
    assert pto.count("scf.if") == 3
    assert "arith.cmpi ne," in pto and "arith.cmpi slt," in pto
    assert "arith.floordivsi" not in pto

    def flag(kind, source, target, event=0):
        return (ir.get_op(f"system.{kind}_flag").name, int(source), int(target), event)

    barrier = ir.get_op("system.bar_v").name
    load, neg, exp, adds, recip, mul, cast, store = (
        ir.get_op(f"buffer.{name}").name
        for name in ("load", "neg", "exp", "adds", "recip", "mul", "cast", "store")
    )
    v, mte2, mte3 = ir.PipeType.V, ir.PipeType.MTE2, ir.PipeType.MTE3
    for block in range(SILU_SPMD_BLOCKS):
        expected, expected_guards = [], []
        for i in range(block, stop, SILU_SPMD_BLOCKS):
            expected_guards.append((len(expected), i != block))
            if i != block:
                expected.append(flag("wait", v, mte2))
            expected += [load, flag("set", mte2, v)]
            if i != block:
                expected.append(flag("wait", mte3, mte2))
            expected += [
                load,
                flag("set", mte2, v, 1),
                flag("wait", mte2, v),
                neg,
                barrier,
                exp,
                barrier,
                adds,
                barrier,
                recip,
                barrier,
                mul,
                barrier,
                flag("wait", mte2, v, 1),
                mul,
                barrier,
                cast,
            ]
            has_next = i + SILU_SPMD_BLOCKS < stop
            expected_guards.append((len(expected), has_next))
            if has_next:
                expected.append(flag("set", v, mte2))
            expected += [flag("set", v, mte3), flag("wait", v, mte3), store]
            expected_guards.append((len(expected), has_next))
            if has_next:
                expected.append(flag("set", mte3, mte2))
        expected.append(ir.get_op("system.bar_all").name)
        guards = []
        actual = [
            (call.op.name, *(call.kwargs[key] for key in ("src_pipe", "dst_pipe", "event_id")))
            if "event_id" in call.kwargs
            else call.op.name
            for call, _ in control_calls(worker, block, guard_trace=guards)
        ]
        assert actual == expected
        assert guards == expected_guards
        calls, emitted_calls = checked_payload_calls(
            original_worker, worker, block_index=block, enumerate_effects=False
        )
        vertices = [(i, completion) for i in range(len(calls)) for completion in (False, True)]
        state = PhysicalExecution(emitted_calls, vertices, range(8))
        state.execute(worker.body, {"__block_index__": block})
        order, _ = _project(state.vertices, state.edges, vertices)
        assert state.payload_count == len(calls)
        assert not state.live and not any(state.pending.values())
        assert all(pair in order for pair in state.reuses)


@pytest.mark.parametrize("name,band", [("output", 3), *(("gate_up", band) for band in range(4))])
def test_full_original_qwen_production_selects_pypto(name, band):
    original = capture_qwen_projection(name, layers=2, band=band)
    result = realize(original)
    workers = [f for f in result.functions.values() if f.func_type == ir.FunctionType.AIC]
    assert len(workers) == 1
    assert dict(workers[0].attrs)[PYPTO_AUTOSYNC_ATTR]
    assert AUTOSYNC_FALLBACK_REASON_ATTR not in dict(workers[0].attrs)


@pytest.mark.parametrize("name,blocks", [("output", [0, 2, 19]), ("gate_up", [0, 6, 13, 23])])
def test_bounded_original_production_commands_preserve_order(name, blocks):
    original = capture_qwen_projection(name, layers=2, band=3, hidden=512)
    worker = next(f for f in original.functions.values() if f.func_type == ir.FunctionType.AIC)
    result = realize(original)
    emitted = next(f for f in result.functions.values() if f.func_type == ir.FunctionType.AIC)
    assert dict(emitted.attrs)[PYPTO_AUTOSYNC_ATTR]
    for i, block in enumerate(blocks):
        run_physical(worker, emitted, range(6), {3: (i % 2) * 512}, block_index=block)


@pytest.mark.parametrize("name", ["output", "gate_up"])
def test_projection_uses_caller_bounds_without_requiring_disjoint_gm(name):
    configured = capture_qwen_projection(name, layers=2, band=3)
    worker = next(f for f in configured.functions.values() if f.func_type == ir.FunctionType.AIC)
    evidence = testing.sync_invocation_evidence(configured)
    assert evidence["parameters"][worker.name][3] == (0, 5120)
    assert evidence["block_indices"][worker.name] == (0, 19 if name == "output" else 23)
    emitted = realize(configured, disjoint=False).get_function(worker.name)
    assert emitted.attrs[PYPTO_AUTOSYNC_ATTR]
    assert AUTOSYNC_FALLBACK_REASON_ATTR not in emitted.attrs
    detached = ir.Program([worker], "NoCaller", worker.span)
    assert worker.name not in testing.sync_invocation_evidence(detached)["block_indices"]
    for disjoint in (False, True):
        fallback = realize(detached, disjoint=disjoint).get_function(worker.name)
        assert not fallback.attrs[PYPTO_AUTOSYNC_ATTR]
        assert (
            "Launch coordinate has no established caller range"
            in fallback.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        )
        ir.assert_structural_equal(worker.body, fallback.body)

    withheld = withhold_layer_bound(configured, worker)
    partial = testing.sync_invocation_evidence(withheld)
    assert partial["block_indices"][worker.name] == evidence["block_indices"][worker.name]
    assert 3 not in partial["parameters"].get(worker.name, {})
    if name == "output":
        with sync_context(disjoint=False):
            report = testing.audit_ordinary_sync(withheld, worker.name, bind_physical=True)
        assert report["function"].attrs[PYPTO_AUTOSYNC_ATTR]
        geometry, projection = report["attempts"]
        assert geometry["candidate"] == "exact geometry" and geometry["stage"] == "analysis"
        assert "Invocation coordinate has no established caller range" in geometry["reason"]
        assert projection["candidate"] == "exact terminal GM projection" and projection["stage"] == "ready"
    else:
        fallback = realize(withheld, disjoint=False).get_function(worker.name)
        assert not fallback.attrs[PYPTO_AUTOSYNC_ATTR]
        assert (
            "Invocation coordinate has no established caller range"
            in fallback.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        )
        ir.assert_structural_equal(worker.body, fallback.body)


def withhold_layer_bound(configured, worker):
    root = next(f for f in configured.functions.values() if f.func_type == ir.FunctionType.Orchestration)
    launch = next(f for f in configured.functions.values() if f.func_type == ir.FunctionType.Spmd)
    external_layer = ir.Var("external_layer", worker.params[3].type, root.span)

    class WithholdLayerBound(ir.IRMutator):
        def visit_call(self, op):
            if not isinstance(op.op, ir.GlobalVar) or op.op.name != launch.name:
                return super().visit_call(op)
            args = list(op.args)
            args[3] = external_layer
            return ir.Call(op.op, args, op.kwargs, op.attrs, op.type, op.span)

    rewritten = WithholdLayerBound().visit_function(root)
    entry = ir.Function(
        root.name,
        [*zip(rewritten.params, rewritten.param_directions, strict=True), external_layer],
        rewritten.return_types,
        rewritten.body,
        root.span,
        root.func_type,
        attrs=root.attrs,
        ir_stage=root.ir_stage,
    )
    return ir.Program(
        [entry if f.name == root.name else f for f in configured.functions.values()],
        configured.name,
        configured.span,
    )


@pytest.mark.parametrize("name", ["output", "gate_up"])
def test_qwen_configured_may_alias_plan_orders_overlapping_gm_bytes(name):
    configured = capture_qwen_projection(name, layers=2, band=3, hidden=512)
    worker = next(f for f in configured.functions.values() if f.func_type == ir.FunctionType.AIC)
    physical = realize(configured, disjoint=False).get_function(worker.name)
    assert physical.attrs[PYPTO_AUTOSYNC_ATTR]
    stride = 1 << 30
    bases = {i: (i + 1) * stride for i, p in enumerate(worker.params) if isinstance(p.type, ir.TensorType)}
    inputs = {3: 0}
    separate = ClosedCommands(worker, inputs, range(8), tensor_bases=bases, block_index=0)
    separate.run()
    first_gm_read = next(
        min(byte for space, byte in reads if space == "gm")
        for _, _, reads, _ in separate.payloads
        if any(space == "gm" for space, _ in reads)
    )
    first_gm_write = next(
        min(byte for space, byte in writes if space == "gm")
        for _, _, _, writes in separate.payloads
        if any(space == "gm" for space, _ in writes)
    )
    reader_formal, read_offset = divmod(first_gm_read, stride)
    assert first_gm_write // stride == 1 and reader_formal > 1
    overlapping = {**bases, reader_formal - 1: first_gm_write - read_offset}
    original = ClosedCommands(worker, inputs, range(8), tensor_bases=overlapping, block_index=0)
    lowered = ClosedCommands(physical, inputs, range(8), tensor_bases=overlapping, block_index=0)
    original.run()
    graph = lowered.run()
    assert original.payloads == lowered.payloads
    assert original.descriptors == lowered.descriptors
    exemptions = protected_accumulator_pairs(worker, original.calls)
    overlapping_gm = False
    for i, j in combinations(range(len(original.payloads)), 2):
        _, _, ar, aw = original.payloads[i]
        _, _, br, bw = original.payloads[j]
        conflicts = (aw & (br | bw)) | (ar & bw)
        if conflicts and (i, j) not in exemptions:
            overlapping_gm |= any(space == "gm" for space, _ in conflicts)
            assert (("payload", i, "C"), ("payload", j, "I")) in graph, (i, j)
    assert overlapping_gm


@pytest.mark.parametrize("symbolic_start", [False, True])
def test_unused_launch_evidence_preserves_uniform_scalar_loop(symbolic_start):
    original = staged_fixture(2, stages=1, m=64, n=64)
    span, index = original.span, ir.DataType.INDEX

    def ci(value):
        return ir.ConstInt(value, index, span)

    parameter = ir.Var("start", ir.ScalarType(index), span)
    body = []
    for statement in sequence_stmts(original.body):
        if isinstance(statement, ir.ForStmt):
            # Exactly one visit under the caller domain. It initializes its own
            # accumulator irrespective of its original starting coordinate.
            payloads = [
                s.then_body.stmts if isinstance(s, ir.IfStmt) else s for s in sequence_stmts(statement.body)
            ]
            statement = ir.ForStmt(
                statement.loop_var,
                parameter if symbolic_start else ci(0),
                ci(2),
                ci(2),
                [],
                ir.ControlFlowBody(payloads, [], span),
                [],
                span,
            )
        body.append(statement)
    worker = ir.Function(
        original.name,
        [*zip(original.params, original.param_directions), parameter],
        original.return_types,
        ir.SeqStmts(body, span),
        span,
        original.func_type,
        ir_stage=original.ir_stage,
    )
    params = [ir.Var(p.name_hint + "_forward", p.type, span) for p in worker.params]
    wrapper = ir.Function(
        "launch_wrapper",
        list(zip(params, worker.param_directions)),
        worker.return_types,
        ir.EvalStmt(ir.Call(ir.GlobalVar(worker.name), params, worker.return_types[0], span), span),
        span,
        ir.FunctionType.Spmd,
        attrs={"core_num": ci(20)},
    )
    roots = [ir.Var(p.name_hint + "_input", p.type, span) for p in original.params]
    calls = [
        ir.EvalStmt(
            ir.Call(ir.GlobalVar(wrapper.name), [*roots, ci(start)], worker.return_types[0], span), span
        )
        for start in [0, 1]
    ]
    caller = ir.Function(
        "main",
        roots,
        [],
        ir.SeqStmts([*calls, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.Orchestration,
    )
    program = ir.Program([worker, wrapper, caller], "UniformScalarLaunch", span)
    evidence = testing.sync_invocation_evidence(program)
    assert evidence["block_indices"][worker.name] == (0, 19)
    assert evidence["parameters"][worker.name][3] == (0, 1)
    result = realize(program)
    actual = next(f for f in result.functions.values() if f.name == worker.name)
    assert dict(actual.attrs)[PYPTO_AUTOSYNC_ATTR]
    for start in [0, 1]:
        run_physical(worker, actual, range(6), {3: start}, block_index=7)
