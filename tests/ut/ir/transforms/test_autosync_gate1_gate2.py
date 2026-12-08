# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Gate 1 & Gate 2 acceptance controls: shared activation guards and consolidated command emission."""

import pytest
from pypto import ir, passes, testing

from .sync_control_metrics import trace_control
from .sync_physical_oracle import checked_payload_calls
from .test_compact_sync_analysis import placed_tile
from .test_exact_finite_vec_sync import (
    block_column_worker,
    finite_vec,
    launch_block_column_worker,
    loop_event_fixture,
)

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _assert_balanced_events(trace):
    """Verify every (src_pipe, dst_pipe, event_id) is balanced with no double-set or leak."""
    pending = set()
    for step in trace:
        op = step[0]
        if op == "system.set_flag":
            kw = dict(step[1])
            key = (kw["src_pipe"], kw["dst_pipe"], kw["event_id"])
            assert key not in pending, f"Double set_flag for {key} in trace"
            pending.add(key)
        elif op == "system.wait_flag":
            kw = dict(step[1])
            key = (kw["src_pipe"], kw["dst_pipe"], kw["event_id"])
            assert key in pending, f"wait_flag without matching set_flag for {key} in trace"
            pending.remove(key)
    assert not pending, f"Unconsumed live events at function exit: {pending}"


def test_gate1_zero_one_repeated_and_skipped_visits():
    """Identical logical behavior and physical command tapes on zero, one, repeated, and skipped visits."""
    # 1. Zero, one, and repeated visits with masked inner payload (finite_vec).
    for independent_mask in (False, True):
        program = finite_vec(separate_output=False, independent_mask=independent_mask)
        with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
            audit = testing.audit_ordinary_sync(
                program,
                "worker",
                bind_physical=True,
                schedule_policy=testing.SyncSchedulePolicy("guarded", boundary_motion=False),
            )
            logical = audit["attempts"][-1]["logical"]
            lowered_guarded = testing.lower_sync_schedule(
                logical,
                schedule_policy=testing.SyncSchedulePolicy("guarded", boundary_motion=False),
            )
            lowered_auto = testing.lower_sync_schedule(
                logical,
                schedule_policy=testing.SyncSchedulePolicy("auto_boundary", boundary_motion=False),
            )
        assert audit["attempts"][-1]["candidate"] == "exact finite Vec", audit["attempts"]
        assert audit["attempts"][-1]["stage"] == "ready", audit["attempts"]
        assert audit["function"].attrs["pypto_autosync"], audit["attempts"]

        for rows in (0, 1, 4):
            for selection in (0, 1):
                args = {3: rows, 4: selection} if independent_mask else {3: rows}
                before = trace_control(program.get_function("worker"), args)
                audit_trace = trace_control(audit["function"], args)
                guarded_trace = trace_control(lowered_guarded["function"], args)
                auto_trace = trace_control(lowered_auto["function"], args)
                _assert_balanced_events(audit_trace.trace)
                _assert_balanced_events(guarded_trace.trace)
                _assert_balanced_events(auto_trace.trace)
                assert guarded_trace.trace == auto_trace.trace
                payloads = [edge[0] for edge in audit_trace.trace if not edge[0].startswith("system.")]
                assert payloads == [edge[0] for edge in before.trace]

    # 2. Skipped visits (empty launches where worker >= stop) and single-visit launches.
    program = launch_block_column_worker(block_column_worker(use_block_column=False, worker_loop=(4, 2)), 6)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        trial = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("experimental_worker_visit", boundary_motion=False),
        )
        rolled = testing.lower_sync_schedule(
            trial["attempts"][-1]["logical"],
            block_bounds=(0, 5),
            launch_count=6,
            schedule_policy=testing.SyncSchedulePolicy("guarded", boundary_motion=False),
        )
    assert trial["attempts"][-1]["candidate"] == "exact finite Vec", trial["attempts"]
    assert trial["function"].attrs["pypto_autosync"]
    for worker in range(6):
        for enabled in (0, 1):
            before = trace_control(program.get_function("worker"), {1: enabled}, worker)
            after = trace_control(trial["function"], {1: enabled}, worker)
            local = trace_control(rolled["function"], {1: enabled}, worker)
            _assert_balanced_events(after.trace)
            _assert_balanced_events(local.trace)
            assert after.trace == [*local.trace, ("system.bar_all", local.payload_count)]
            payloads = [edge[0] for edge in after.trace if not edge[0].startswith("system.")]
            assert payloads == [edge[0] for edge in before.trace]
            checked_payload_calls(
                program.get_function("worker"), trial["function"], {1: enabled}, block_index=worker
            )
            if worker >= 4:
                assert after.trace == [("system.bar_all", 0)]


def test_gate1_two_workers_same_inner_ordinal_different_meanings():
    """Two workers where the same inner ordinal (ordinal 1) is middle for worker 0 and last for worker 1."""
    # Worker 0: range(0, 5, 2) -> visits [0, 2, 4] (3 visits; ordinal 1 is middle, ordinal 2 is last).
    # Worker 1: range(1, 5, 2) -> visits [1, 3]    (2 visits; ordinal 1 is last).
    program = launch_block_column_worker(block_column_worker(use_block_column=False, worker_loop=(5, 2)), 2)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        relative = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("experimental_worker_visit", boundary_motion=False),
        )
        guarded = testing.lower_sync_schedule(
            relative["attempts"][-1]["logical"],
            block_bounds=(0, 1),
            launch_count=2,
            schedule_policy=testing.SyncSchedulePolicy("guarded", boundary_motion=False),
        )
    assert relative["attempts"][-1]["candidate"] == "exact finite Vec", relative["attempts"]
    assert relative["function"].attrs["pypto_autosync"]
    assert any(
        row["mode"] == "experimental_worker_visit" and row["selected"] for row in relative["schedule"]["choices"]
    )
    for worker in (0, 1):
        for enabled in (0, 1):
            before = trace_control(program.get_function("worker"), {1: enabled}, worker)
            g_trace = trace_control(guarded["function"], {1: enabled}, worker)
            r_trace = trace_control(relative["function"], {1: enabled}, worker)
            _assert_balanced_events(g_trace.trace)
            _assert_balanced_events(r_trace.trace)
            # Identical fixed command tapes on every (worker, enabled) activation.
            assert r_trace.trace == [*g_trace.trace, ("system.bar_all", g_trace.payload_count)]
            payloads = [edge[0] for edge in r_trace.trace if not edge[0].startswith("system.")]
            assert payloads == [edge[0] for edge in before.trace]
            checked_payload_calls(
                program.get_function("worker"), relative["function"], {1: enabled}, block_index=worker
            )
            assert r_trace.counts["loop_iterations"] == (3 if worker == 0 else 2)


def _trace_with_visit_scalars(fn, scalar_values):
    """Execute a simple single-loop AIV function with per-visit buffer.read results."""
    trace = []
    env = {}
    read_index = 0

    def eval_expr(expr):
        if isinstance(expr, ir.ConstInt):
            return expr.value
        if isinstance(expr, ir.ConstFloat):
            return expr.value
        if isinstance(expr, ir.ConstBool):
            return expr.value
        if isinstance(expr, ir.Var):
            assert expr in env, f"Use of variable {expr} before definition in dynamic trace"
            return env[expr]
        if isinstance(expr, ir.Gt):
            return eval_expr(expr.left) > eval_expr(expr.right)
        if isinstance(expr, ir.Ge):
            return eval_expr(expr.left) >= eval_expr(expr.right)
        if isinstance(expr, ir.Lt):
            return eval_expr(expr.left) < eval_expr(expr.right)
        if isinstance(expr, ir.Le):
            return eval_expr(expr.left) <= eval_expr(expr.right)
        if isinstance(expr, ir.Eq):
            return eval_expr(expr.left) == eval_expr(expr.right)
        if isinstance(expr, ir.Ne):
            return eval_expr(expr.left) != eval_expr(expr.right)
        if isinstance(expr, ir.Not):
            return not eval_expr(expr.operand)
        if isinstance(expr, ir.And):
            return eval_expr(expr.left) and eval_expr(expr.right)
        if isinstance(expr, ir.Or):
            return eval_expr(expr.left) or eval_expr(expr.right)
        raise AssertionError(f"Unsupported expr in trace: {type(expr)}")

    def run_stmt(stmt):
        nonlocal read_index
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                run_stmt(child)
        elif isinstance(stmt, ir.AssignStmt):
            if isinstance(stmt.value, ir.Call) and stmt.value.op.name == "buffer.read":
                val = scalar_values[read_index]
                read_index += 1
                env[stmt.var] = val
                trace.append(("buffer.read", (read_index - 1, val)))
            elif isinstance(stmt.value, ir.Call) and stmt.value.op.name == "buffer.alloc":
                pass
            else:
                env[stmt.var] = eval_expr(stmt.value)
        elif isinstance(stmt, ir.EvalStmt):
            call = stmt.expr
            name = call.op.name
            if name in ("system.set_flag", "system.wait_flag"):
                kw = {k: getattr(v, "value", v) for k, v in call.kwargs.items()}
                trace.append((name, sorted(kw.items())))
            elif name == "system.barrier":
                trace.append((name, []))
            else:
                trace.append((name, []))
        elif isinstance(stmt, ir.ForStmt):
            start = eval_expr(stmt.start)
            stop = eval_expr(stmt.stop)
            step = eval_expr(stmt.step)
            for v in range(start, stop, step):
                env[stmt.loop_var] = v
                run_stmt(stmt.body.stmts)
        elif isinstance(stmt, ir.IfStmt):
            if eval_expr(stmt.condition):
                run_stmt(stmt.then_body.stmts)
            elif stmt.has_else():
                run_stmt(stmt.else_body.stmts)
        elif isinstance(stmt, ir.ReturnStmt):
            pass
        else:
            raise AssertionError(f"Unsupported stmt in trace: {type(stmt)}")

    run_stmt(fn.body)
    return trace


def test_gate1_cut_local_predicate_defined_inside_loop():
    """A predicate defined inside the loop stays PinnedToCut, respects scope, and guards only selected visits."""
    span = ir.Span.unknown()
    index, fp32 = ir.DataType.INDEX, ir.DataType.FP32
    zero, one, three, eight = [ir.ConstInt(n, index, span) for n in (0, 1, 3, 8)]
    source = ir.Var("source", ir.TensorType([3, 8], fp32), span)
    dst = ir.Var("dst", ir.TensorType([3, 8], fp32), span)
    tile_type = ir.BufferType([1, 8], fp32, ir.MemorySpace.Vec)
    scalar_tile, alloc_scalar = placed_tile("scalar_tile", tile_type, 0, span)
    work_tile, alloc_work = placed_tile("work_tile", tile_type, 32, span)
    scalar = ir.Var("scalar", ir.ScalarType(fp32), span)
    visit = ir.Var("visit", ir.ScalarType(index), span)
    row_off = ir.MakeTuple([visit, zero], span)
    zero_off = ir.MakeTuple([zero, zero], span)
    size = ir.MakeTuple([one, eight], span)

    def payload(name, args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), span), span)

    load_scalar = payload("buffer.load", [source, row_off, size, scalar_tile])
    read = ir.AssignStmt(
        scalar, ir.Call(ir.get_op("buffer.read"), [scalar_tile, zero_off], scalar.type, span), span
    )
    fill = payload("buffer.full", [ir.ConstFloat(1.0, fp32, span), work_tile])
    condition = ir.Gt(scalar, ir.ConstFloat(0.0, fp32, span), ir.DataType.BOOL, span)
    branch = ir.IfStmt(
        condition,
        ir.ControlFlowBody([payload("buffer.store", [work_tile, row_off, size, dst])], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    loop = ir.ForStmt(
        visit, zero, three, one, [], ir.ControlFlowBody([load_scalar, read, fill, branch], [], span), [], span
    )
    body = ir.SeqStmts([alloc_scalar, alloc_work, loop, ir.ReturnStmt([], span)], span)
    worker = ir.Function(
        "worker",
        [(source, ir.ParamDirection.In), (dst, ir.ParamDirection.Out)],
        [],
        body,
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([worker], "CutLocalPredicate", span)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.UseAfterDef)

    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        inserted = passes.insert_sync()(program)
        audit_guarded = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("guarded", boundary_motion=False),
        )
        audit_auto = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("auto_boundary", boundary_motion=True),
        )
    assert not passes.PropertyVerifierRegistry.verify(properties, inserted)
    assert not passes.PropertyVerifierRegistry.verify(
        properties, ir.Program([audit_guarded["function"]], "GuardedCutLocal", span)
    )
    assert not passes.PropertyVerifierRegistry.verify(
        properties, ir.Program([audit_auto["function"]], "AutoCutLocal", span)
    )
    assert audit_guarded["function"].attrs["pypto_autosync"]
    assert audit_auto["function"].attrs["pypto_autosync"]
    # Explicitly assert which provider ran: finite-Vec declines scalar-dependent loop-local payloads
    # and conservative regional prefixes owns both schedules.
    assert audit_guarded["attempts"][-1]["candidate"] == "regional prefixes", audit_guarded["attempts"]
    assert audit_auto["attempts"][-1]["candidate"] == "regional prefixes", audit_auto["attempts"]
    assert any(
        a["candidate"] == "exact finite Vec" and a["stage"] != "ready" for a in audit_guarded["attempts"]
    ), audit_guarded["attempts"]

    # Vary the loop-local predicate across visits and verify guarded commands execute
    # only after their defining buffer.read and only on selected visits.
    for fn in (audit_guarded["function"], audit_auto["function"]):
        for pattern in ([-1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]):
            trace = _trace_with_visit_scalars(fn, pattern)
            _assert_balanced_events(trace)
            # Split trace into per-visit segments delimited by buffer.read.
            read_positions = [idx for idx, step in enumerate(trace) if step[0] == "buffer.read"]
            assert len(read_positions) == 3
            # No buffer.store may occur before the first buffer.read.
            assert all(step[0] != "buffer.store" for step in trace[: read_positions[0]])
            for v_idx, val in enumerate(pattern):
                seg_start = read_positions[v_idx] + 1
                seg_end = read_positions[v_idx + 1] if v_idx + 1 < 3 else len(trace)
                seg = trace[seg_start:seg_end]
                has_store = any(step[0] == "buffer.store" for step in seg)
                assert has_store == (val > 0.0), f"visit {v_idx} val={val} seg={seg}"
                if val > 0.0:
                    store_pos = next(i for i, step in enumerate(seg) if step[0] == "buffer.store")
                    assert any(
                        step[0] == "system.wait_flag" and dict(step[1]).get("dst_pipe") == ir.PipeType.MTE3
                        for step in seg[:store_pos]
                    )


def test_gate2_equal_fixed_command_tapes_and_balanced_events():
    """Consolidated ControlForest emission preserves fixed command tapes and balanced events."""
    # 1. Multi-worker uneven visits: guarded vs experimental_worker_visit produce equal fixed tapes.
    program = launch_block_column_worker(block_column_worker(use_block_column=False, worker_loop=(8, 3)), 10)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        relative = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("experimental_worker_visit", boundary_motion=False),
        )
        logical = relative["attempts"][-1]["logical"]
        guarded = testing.lower_sync_schedule(
            logical,
            block_bounds=(0, 9),
            launch_count=10,
            schedule_policy=testing.SyncSchedulePolicy("guarded", boundary_motion=False),
        )
        auto = testing.lower_sync_schedule(
            logical,
            block_bounds=(0, 9),
            launch_count=10,
            schedule_policy=testing.SyncSchedulePolicy("auto_boundary", boundary_motion=True),
        )
    for worker in range(10):
        for enabled in (0, 1):
            g_trace = trace_control(guarded["function"], {1: enabled}, worker)
            a_trace = trace_control(auto["function"], {1: enabled}, worker)
            r_trace = trace_control(relative["function"], {1: enabled}, worker)
            _assert_balanced_events(g_trace.trace)
            _assert_balanced_events(a_trace.trace)
            _assert_balanced_events(r_trace.trace)
            assert r_trace.trace == [*g_trace.trace, ("system.bar_all", g_trace.payload_count)]
            assert a_trace.trace == g_trace.trace

    # 2. Scalar-scan loop with typed mask (INT32 vs INDEX): equal fixed tapes and balanced events.
    policy = testing.SyncSchedulePolicy("guarded", boundary_motion=False)
    index_fn = testing.lower_sync_schedule(
        loop_event_fixture(enable_dtype=ir.DataType.INDEX), eligible_ids=[1, 2], schedule_policy=policy
    )["function"]
    int32_fn = testing.lower_sync_schedule(
        loop_event_fixture(enable_dtype=ir.DataType.INT32), eligible_ids=[1, 2], schedule_policy=policy
    )["function"]
    for enabled in (-1, 0, 1):
        t_idx = trace_control(index_fn, {1: enabled})
        t_i32 = trace_control(int32_fn, {1: enabled})
        _assert_balanced_events(t_idx.trace)
        _assert_balanced_events(t_i32.trace)
        assert t_idx.trace == t_i32.trace


def test_gate2_worker_strided_loop_preserves_cut_command_order():
    """Worker-strided loop (mlp_out_cast shape) preserves exact allocated command order at every cut."""
    span = ir.Span.unknown()
    idx, fp32, bf16 = ir.DataType.INDEX, ir.DataType.FP32, ir.DataType.BF16
    zero, one, eight, n128, n20, n40 = [ir.ConstInt(n, idx, span) for n in (0, 1, 8, 128, 20, 40)]
    src = ir.Var("src", ir.TensorType([128, 5120], fp32), span)
    dst = ir.Var("dst", ir.TensorType([2048, 5120], bf16), span)
    done = ir.Var("done", ir.TensorType([1, 8], fp32), span)
    valid = ir.Var("valid", ir.ScalarType(idx), span)
    bidx = ir.Var("bidx", ir.ScalarType(idx), span)
    get_bidx = ir.AssignStmt(bidx, ir.Call(ir.get_op("buffer.get_block_idx"), [], ir.ScalarType(idx), span), span)
    iv = ir.Var("iv", ir.ScalarType(idx), span)
    t_acc, a_acc = placed_tile("t_acc", ir.BufferType([128, 128], fp32, ir.MemorySpace.Vec), 0, span)
    t_out, a_out = placed_tile("t_out", ir.BufferType([128, 128], bf16, ir.MemorySpace.Vec), 65536, span)
    t_done, a_done = placed_tile("t_done", ir.BufferType([1, 8], fp32, ir.MemorySpace.Vec), 0, span)

    def call(op, args):
        return ir.EvalStmt(ir.Call(ir.get_op(op), args, ir.VoidType(), span), span)

    off0 = ir.MakeTuple([zero, zero], span)
    sz128 = ir.MakeTuple([n128, n128], span)
    sz18 = ir.MakeTuple([one, eight], span)
    loop = ir.ForStmt(
        iv,
        bidx,
        n40,
        n20,
        [],
        ir.ControlFlowBody(
            [
                call("buffer.load", [src, off0, sz128, t_acc]),
                ir.IfStmt(
                    ir.Eq(iv, zero, ir.DataType.BOOL, span),
                    ir.ControlFlowBody([call("buffer.store", [t_done, off0, sz18, done])], [], span),
                    ir.ControlFlowBody(span),
                    [],
                    span,
                ),
                call("buffer.cast", [t_acc, t_out]),
                ir.IfStmt(
                    ir.Gt(valid, zero, ir.DataType.BOOL, span),
                    ir.ControlFlowBody([call("buffer.store", [t_out, off0, sz128, dst])], [], span),
                    ir.ControlFlowBody(span),
                    [],
                    span,
                ),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    worker = ir.Function(
        "mlp_out_cast_0",
        [(dst, ir.ParamDirection.Out), (done, ir.ParamDirection.Out), (src, ir.ParamDirection.In), valid],
        [],
        ir.SeqStmts([a_acc, a_out, a_done, get_bidx, loop, ir.ReturnStmt([], span)], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    w_dst, w_done, w_src, w_valid = [
        ir.Var(n, p.type, span) for n, p in (("dst", dst), ("done", done), ("src", src), ("valid", valid))
    ]
    wrapper = ir.Function(
        "wrapper",
        [(w_dst, ir.ParamDirection.Out), (w_done, ir.ParamDirection.Out), (w_src, ir.ParamDirection.In), w_valid],
        [],
        ir.SeqStmts(
            [
                ir.EvalStmt(ir.Call(ir.GlobalVar("mlp_out_cast_0"), [w_dst, w_done, w_src, w_valid], ir.VoidType(), span), span),
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        ir.FunctionType.Spmd,
        attrs={"core_num": ir.ConstInt(20, idx, span)},
    )
    main = ir.Function(
        "main",
        [(w_dst, ir.ParamDirection.Out), (w_done, ir.ParamDirection.Out), (w_src, ir.ParamDirection.In), w_valid],
        [],
        ir.SeqStmts(
            [
                ir.EvalStmt(ir.Call(ir.GlobalVar("wrapper"), [w_dst, w_done, w_src, w_valid], ir.VoidType(), span), span),
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        ir.FunctionType.Orchestration,
    )
    program = ir.Program([worker, wrapper, main], "MlpOutCastStrided", span)

    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact", autosync_disjoint_gm=True):
        guarded = testing.audit_ordinary_sync(
            program,
            "mlp_out_cast_0",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("guarded", boundary_motion=False),
        )
        auto = testing.audit_ordinary_sync(
            program,
            "mlp_out_cast_0",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("auto_boundary", boundary_motion=True),
        )
        relative = testing.audit_ordinary_sync(
            program,
            "mlp_out_cast_0",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("experimental_worker_visit", boundary_motion=False),
        )
    for res in (guarded, auto, relative):
        assert res["attempts"][-1]["stage"] == "ready", res["attempts"]
        assert res["function"].attrs["pypto_autosync"]

    for worker_idx in (0, 1, 19):
        for valid_val in (0, 1):
            before = trace_control(program.get_function("mlp_out_cast_0"), {3: valid_val}, worker_idx)
            g_trace = trace_control(guarded["function"], {3: valid_val}, worker_idx)
            a_trace = trace_control(auto["function"], {3: valid_val}, worker_idx)
            r_trace = trace_control(relative["function"], {3: valid_val}, worker_idx)
            _assert_balanced_events(g_trace.trace)
            _assert_balanced_events(a_trace.trace)
            _assert_balanced_events(r_trace.trace)
            assert g_trace.trace == a_trace.trace
            assert g_trace.trace == r_trace.trace
            payloads = [edge[0] for edge in g_trace.trace if not edge[0].startswith("system.")]
            assert payloads == [edge[0] for edge in before.trace]
