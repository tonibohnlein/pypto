# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Exact synchronization for subsequences of complete original Vec work visits."""

import pytest
from pypto import ir, passes, testing

from .sync_control_metrics import statements, trace_control
from .sync_matmul_oracle import hardware_reference
from .sync_physical_oracle import PhysicalExecution, checked_payload_calls
from .test_compact_sync_analysis import placed_tile
from .test_finite_sync_analysis import closure

pytestmark = pytest.mark.usefixtures("ascend_backend")


def repeated_worker(*, overlap=False, changing_mode=False, busy_relay=False, scratch_collision=False):
    span = ir.Span.unknown()
    index, boolean, fp32 = ir.DataType.INDEX, ir.DataType.BOOL, ir.DataType.FP32
    scalar = ir.ScalarType(index)

    def num(n):
        return ir.ConstInt(n, index, span)

    def indices(*parts):
        return ir.MakeTuple([num(i) if isinstance(i, int) else i for i in parts], span)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span)

    def body(*items):
        return ir.ControlFlowBody(list(items), [], span)

    gm = ir.Var("gm", ir.TensorType([128, 24], fp32), span)
    limit, first, second, mode, block, work, alias, row = [
        ir.Var(name, scalar, span)
        for name in ("limit", "first", "second", "mode", "block", "work", "alias", "row")
    ]
    vec = ir.BufferType([8, 8], fp32, ir.MemorySpace.Vec)
    tile, alloc = placed_tile("tile", vec, 0, span)
    other, alloc_other = placed_tile("other", vec, 256, span)
    allocations = [alloc, alloc_other]
    # Permute the low two work bits to exercise a mixed-radix row proof.
    outer = ir.Mul(ir.FloorDiv(work, num(4), index, span), num(4), index, span)
    fast = ir.Mul(ir.FloorMod(work, num(2), index, span), num(2), index, span)
    slow = ir.FloorDiv(ir.FloorMod(work, num(4), index, span), num(2), index, span)
    band = ir.Add(outer, ir.Add(fast, slow, index, span), index, span)
    row_def = ir.AssignStmt(row, ir.Mul(band, num(0 if overlap else 8), index, span), span)
    load = payload("buffer.load", gm, indices(row, 0), indices(8, 8), tile)

    def store():
        return payload("buffer.store", tile, indices(row, 0), indices(8, 8), gm)

    def add():
        return payload("buffer.add", tile, tile, tile)

    fill = payload("buffer.full", ir.ConstFloat(1.0, fp32, span), other)
    extra, prepare = [], []
    if busy_relay:
        prefetch, alloc_prefetch = placed_tile("prefetch", vec, 512, span)
        independent, alloc_independent = placed_tile("independent", vec, 768, span)
        allocations.extend((alloc_prefetch, alloc_independent))
        prepare.append(payload("buffer.full", ir.ConstFloat(1.0, fp32, span), independent))
        extra.extend(
            (
                payload("buffer.load", gm, indices(row, 8), indices(8, 8), prefetch),
                payload("buffer.store", independent, indices(row, 16), indices(8, 8), gm),
            )
        )
    if scratch_collision:
        column_type = ir.BufferType([8, 1], fp32, ir.MemorySpace.Vec, blayout=ir.TileLayout.col_major)
        scratch_type = ir.BufferType([1, 64], fp32, ir.MemorySpace.Vec)
        column, alloc_column = placed_tile("column", column_type, 1024, span)
        scratch, alloc_scratch = placed_tile("scratch", scratch_type, 0, span)
        allocations.extend((alloc_column, alloc_scratch))
        extra.append(payload("buffer.row_expand_mul_workspace", tile, column, scratch, tile))
    choose_mode = ir.IfStmt(
        ir.Eq(alias, num(0), boolean, span),
        body(store()),
        body(*prepare, add(), fill, *extra, add(), store()),
        [],
        span,
    )
    select = ir.Or(ir.Eq(work, first, boolean, span), ir.Eq(work, second, boolean, span), boolean, span)
    inner = ir.IfStmt(select, body(row_def, load, choose_mode), body(), [], span)
    outer = ir.IfStmt(
        ir.Lt(work, limit, boolean, span),
        body(ir.AssignStmt(alias, work if changing_mode else mode, span), inner),
        body(),
        [],
        span,
    )
    visits = ir.ForStmt(work, block, num(14), num(2), [], body(outer), [], span)
    params = [(gm, ir.ParamDirection.InOut), limit, first, second, mode]
    worker = ir.Function(
        "worker",
        params,
        [],
        ir.SeqStmts(
            [
                *allocations,
                ir.AssignStmt(block, ir.Call(ir.get_op("buffer.get_block_idx"), [], scalar, span), span),
                visits,
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )

    def forward(name, target, kind, attrs):
        args = [ir.Var(f"arg{i}", p.type, span) for i, p in enumerate(worker.params)]
        params = [(args[0], ir.ParamDirection.InOut), *args[1:]]
        call = ir.EvalStmt(ir.Call(ir.GlobalVar(target), args, ir.VoidType(), span), span)
        return ir.Function(
            name, params, [], ir.SeqStmts([call, ir.ReturnStmt([], span)], span), span, kind, attrs=attrs
        )

    wrapper = forward("wrapper", worker.name, ir.FunctionType.Spmd, {"core_num": num(2)})
    main = forward("main", wrapper.name, ir.FunctionType.Orchestration, {})
    return ir.Program([worker, wrapper, main], "RepeatedVec", span)


def exact_attempt(audit):
    return next(a for a in audit["attempts"] if a["candidate"] == "exact finite Vec")


def check_payload_order(original, emitted, params):
    calls, current = checked_payload_calls(original, emitted, params, block_index=0)
    vertices, _, expected, _ = hardware_reference(original, calls)
    state = PhysicalExecution(current, vertices, range(8))
    env = {emitted.params[i]: n for i, n in params.items()}
    state.execute(emitted.body, {**env, "__block_index__": 0})
    assert not state.live
    actual = closure(state.vertices, state.edges)
    assert all(reuse in actual for reuse in state.reuses)
    public = set(vertices)
    assert {(a, b) for a, b in actual if a in public and b in public} == expected


@pytest.mark.parametrize("mode", [0, 1])
def test_commands_and_exact_order_follow_active_visits_through_skipped_positions(mode):
    program = repeated_worker()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        audit = testing.audit_ordinary_sync(program, "worker", bind_physical=True)
    attempt = exact_attempt(audit)
    assert attempt["stage"] == "ready", audit["attempts"]
    assert [case["payloads"] for case in attempt["mathematics"]["cases"]] == [35, 14]
    original, emitted = program.get_function("worker"), audit["function"]
    assert sum(isinstance(s, ir.ForStmt) for s in statements(emitted.body)) == 1

    traces = []
    for first, second in ((2, 10), (4, 8), (0, 12)):
        params = {1: 14, 2: first, 3: second, 4: mode}
        check_payload_order(original, emitted, params)
        traces.append(trace_control(emitted, params, block=0).trace)
    assert traces[0] == traces[1] == traces[2]
    if mode == 1:
        directions = {
            (dict(command[1])["src_pipe"], dict(command[1])["dst_pipe"])
            for command in traces[0]
            if command[0] == "system.set_flag"
        }
        assert (int(ir.PipeType.V), int(ir.PipeType.MTE2)) in directions
        assert (int(ir.PipeType.MTE2), int(ir.PipeType.V)) in directions
    for empty in ({1: 0, 2: 2, 3: 10, 4: mode}, {1: 14, 2: -1, 3: -1, 4: mode}):
        check_payload_order(original, emitted, empty)
        assert trace_control(emitted, empty, block=0).trace == [("system.bar_all", 0)]


def test_shared_finite_scripts_replay_sparse_visits_and_exit_drains():
    program = repeated_worker()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        incumbent = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("guarded"),
        )["function"]
        trial = testing.audit_ordinary_sync(
            program,
            "worker",
            bind_physical=True,
            schedule_policy=testing.SyncSchedulePolicy("experimental_loop_phase", no_clone=False),
        )
    assert any(
        row["selected"] and row["reason"] == "shared finite visit and exit scripts"
        for row in trial["schedule"]["choices"]
    ), trial["schedule"]
    for worker in (0, 1):
        for extent, first, second in ((0, 2, 10), (14, 2 + worker, 10 + worker), (14, 0, 1)):
            for mode in (0, 1):
                params = {1: extent, 2: first, 3: second, 4: mode}
                assert (
                    trace_control(incumbent, params, worker).trace
                    == trace_control(trial["function"], params, worker).trace
                )


@pytest.mark.parametrize(
    ("variant", "diagnostic"),
    [
        ("overlap", "overlapping GM rows"),
        ("changing_mode", "changes across original visits"),
        ("scratch_collision", "requires disjoint placed source and destination ranges"),
    ],
)
def test_proof_refuses_unqualified_geometry_control_or_workspace(variant, diagnostic):
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        report = testing.audit_ordinary_sync(repeated_worker(**{variant: True}), "worker")
    attempt = exact_attempt(report)
    assert attempt["stage"] == "analysis"
    assert diagnostic in attempt["reason"]


def test_exact_binding_refuses_a_relay_with_independent_outstanding_work_on_both_queues():
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        report = testing.audit_ordinary_sync(repeated_worker(busy_relay=True), "worker", bind_physical=True)
    attempt = exact_attempt(report)
    assert attempt["stage"] == "physical binding", report["attempts"]
    assert "exact captured completion frontier" in attempt["reason"]


@pytest.mark.parametrize("edit", ["extra_wait", "swap_tokens"])
def test_staged_repeated_plan_refuses_changed_skipped_token_transport(edit):
    class ChangeSkippedArm(ir.IRMutator):
        def visit_for_stmt(self, loop):
            return ir.ForStmt(
                loop.loop_var,
                loop.start,
                loop.stop,
                loop.step,
                loop.iter_args,
                loop.body.with_stmts(self.rewrite(loop.body.stmts)),
                loop.return_vars,
                loop.span,
            )

        def rewrite(self, statement):
            if isinstance(statement, ir.SeqStmts):
                return ir.SeqStmts([self.rewrite(s) for s in statement.stmts], statement.span)
            if not isinstance(statement, ir.IfStmt):
                return statement
            if not isinstance(statement.condition, ir.Or):
                return ir.IfStmt(
                    statement.condition,
                    statement.then_body.with_stmts(self.rewrite(statement.then_body.stmts)),
                    statement.else_body,
                    statement.return_vars,
                    statement.span,
                )
            branch = statement
            span = branch.span
            inactive = branch.else_body
            assert not inactive.stmts.stmts and inactive.yield_values
            if edit == "extra_wait":
                pipe = ir.PipeType.V
                completed = ir.Call(
                    ir.get_op("sync.completed"), [], {"pipe": int(pipe)}, ir.SyncTokenType(pipe), span
                )
                wait = ir.EvalStmt(
                    ir.Call(
                        ir.get_op("sync.wait"), [completed], {"dst_pipe": int(pipe)}, ir.VoidType(), span
                    ),
                    span,
                )
                alternate = inactive.append_stmt(wait)
            else:
                tokens = list(inactive.yield_values)
                a, b = next(
                    (i, j)
                    for i, x in enumerate(tokens)
                    for j, y in enumerate(tokens)
                    if i < j and x.type.pipe == y.type.pipe == ir.PipeType.MTE3 and x.name_hint != y.name_hint
                )
                tokens[a], tokens[b] = tokens[b], tokens[a]
                alternate = inactive.with_yield_values(tokens)
            return ir.IfStmt(branch.condition, branch.then_body, alternate, branch.return_vars, span)

    program = repeated_worker()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="exact"):
        staged = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
        original = staged.get_function("worker")
        assert passes.lower_sync()(staged).get_function("worker").attrs["pypto_autosync"]
        changed = ChangeSkippedArm().visit_function(original)
        assert not ir.structural_equal(changed, original)
        revised = ir.Program(
            [changed if owner.name == "worker" else owner for owner in staged.functions.values()],
            staged.name,
            staged.span,
        )
        failure = (
            "original repeated mask region" if edit == "extra_wait" else "preserve each incoming loop token"
        )
        with pytest.raises(ValueError, match=failure):
            passes.lower_sync()(revised)
