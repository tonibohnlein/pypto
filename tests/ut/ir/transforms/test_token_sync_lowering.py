# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Lower actual finite completion-token semantics, independently of demand reduction.

The original access interpreter supplies payload identities and concrete hazards.
The command interpreters supply order from the actual tokens and actual flags.
In particular, manually strengthened token programs are compared to their token
order, not silently replaced by minimum demands for the underlying accesses.
"""

import pytest
from pypto import codegen, ir, passes, testing
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.ir.op import sync

from .sync_closed_command_oracle import ClosedCommands
from .sync_logical_oracle import CommandExecution, Token, value
from .sync_matmul_cases import capture, staged_fixture
from .sync_matmul_oracle import hardware_reference
from .sync_physical_oracle import PhysicalExecution, checked_payload_calls, directional_widths
from .test_autosync_switch import apply_hybrid, clone
from .test_finite_sync_analysis import closure
from .test_logical_sync_realization import verify
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


class FiniteTokenExecution(CommandExecution):
    """Extend the independent oracle to non-consuming joins and empty facts."""

    def assign(self, stmt, env):
        call = stmt.value
        if isinstance(call, ir.Call) and call.op.name == ir.get_op("sync.join").name:
            members = []
            for argument in call.args:
                fact = value(argument, env)
                members.extend(fact if isinstance(fact, tuple) else (fact,))
            env[stmt.var] = tuple(members)
        else:
            super().assign(stmt, env)

    def wait(self, call, env):
        fact = value(call.args[0], env)
        members = fact if isinstance(fact, tuple) else (fact,)
        for member in members:
            assert isinstance(member, Token)
            if member.node is None:
                continue
            local = dict(env)
            local[call.args[0]] = member
            super().wait(call, local)


def _apply(factory, function):
    program = ir.Program([function], "TokenPipeline", function.span)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_disjoint_gm=True):
        result = factory()(program)
    return next(iter(result.functions.values()))


def _project(vertices, edges, payload_vertices):
    order = closure(vertices, edges)
    assert not any(a == b for a, b in order), "cyclic emitted command graph"
    payloads = set(payload_vertices)
    return order, {(a, b) for a, b in order if a in payloads and b in payloads}


def _check_actual_tokens(original, logical, physical, *, check_codegen=True, require_access_coverage=True):
    """Check all token-induced order, matching and reuse without compiler families."""
    calls, emitted_calls = checked_payload_calls(original, physical)
    reference = hardware_reference(original, calls)
    token_state = FiniteTokenExecution(calls, reference[0])
    token_state.execute(logical.body, {})
    _, expected = _project(token_state.vertices, token_state.edges, reference[0])
    flag_state = PhysicalExecution(emitted_calls, reference[0], range(6))
    flag_state.execute(physical.body, {})
    order, actual = _project(flag_state.vertices, flag_state.edges, reference[0])
    assert token_state.payload_count == flag_state.payload_count == len(calls)
    assert not flag_state.live, "unconsumed physical notification at invocation exit"
    assert len(flag_state.records) == len(flag_state.waits)
    assert all(pair in order for pair in flag_state.reuses), "unsafe physical flag reuse"
    assert actual == expected, ("token lowering changed payload order", actual - expected, expected - actual)
    if require_access_coverage:
        assert reference[2] <= actual, ("missing modeled access coverage", reference[2] - actual)
    assert not any(flag_state.pending.values()), "physical wait lacks its intended payload consumer"
    assert all(ids <= set(range(6)) for ids in flag_state.ids.values())
    # The fixed graph is acyclic and matched, so the directional chain-width
    # theorem applies. This is not minimum over alternative token protocols.
    assert directional_widths(flag_state, order) == {
        direction: len(ids) for direction, ids in flag_state.ids.items()
    }
    assert len(token_state.actual_allocations) == len(flag_state.actual_allocations)
    program = verify(physical)
    if check_codegen:
        text = codegen.PTOCodegen().generate(program)
        assert "sync.record" not in text and "!pto.sync_token" not in text
    return actual, reference[2], flag_state


@pytest.mark.parametrize("name", ["matmul_64", "matmul_acc_64"])
def test_public_finite_matmul_pipeline(name):
    original = capture(name)
    logical = _apply(passes.insert_sync, original)
    verify(logical)
    optimized = _apply(passes.optimize_sync, logical)
    ir.assert_structural_equal(logical, optimized)
    physical = _apply(passes.lower_sync, optimized)
    actual, required, state = _check_actual_tokens(original, logical, physical)
    assert actual == required
    assert state.records


@pytest.mark.parametrize("view", ["dense", "overlap", "nested", "reshape", "byte_root"])
def test_public_finite_vec_pipeline(view):
    original = vec_fixture(view=view)
    logical = _apply(passes.insert_sync, original)
    physical = _apply(passes.lower_sync, logical)
    _check_actual_tokens(original, logical, physical)


def _two_streams(*, imported_prefix=False, strengthen=False, repeated_wait=False, joined=False):
    """Two disjoint streams with explicit tokens and no demand-analysis sidecar.

    The imported-prefix variant records MTE2 immediately after importing the
    vector completion. There is no intervening MTE2 payload: associating that
    record only with its latest load would drop the required abs->store edge.
    """
    span = ir.Span.unknown()
    fp, index = ir.DataType.FP32, ir.DataType.INDEX

    def ci(number):
        return ir.ConstInt(number, index, span)

    def tup(numbers):
        return ir.MakeTuple([ci(number) for number in numbers], span)

    def payload(name, args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), span), span)

    def token(name, pipe):
        return ir.Var(name, ir.SyncTokenType(pipe), span)

    def record(var):
        return ir.AssignStmt(var, sync.record(var.type.pipe), span)

    def wait(var, pipe):
        return ir.EvalStmt(sync.wait(var, pipe), span)

    tensor_type = ir.TensorType([2, 8], fp)
    a, b, out_x, out_y = [ir.Var(name, tensor_type, span) for name in ["a", "b", "out_x", "out_y"]]
    buffer_type = ir.BufferType([2, 8], fp, ir.MemorySpace.Vec)
    x, y = [ir.Var(name, buffer_type, span) for name in ["x", "y"]]
    allocations = [
        ir.AssignStmt(
            var, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(address)], buffer_type, span), span
        )
        for var, address in [(x, 0), (y, 1024)]
    ]
    load_x = payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x])
    compute_x = payload("buffer.abs", [x, x])
    store_x = payload("buffer.store", [x, tup([0, 0]), tup([2, 8]), out_x])
    load_y = payload("buffer.load", [b, tup([0, 0]), tup([2, 8]), y])
    store_y = payload("buffer.store", [y, tup([0, 0]), tup([2, 8]), out_y])
    finish = ir.ReturnStmt([out_x, out_y], span)
    original = ir.Function(
        "two_streams",
        [a, b, (out_x, ir.ParamDirection.InOut), (out_y, ir.ParamDirection.InOut)],
        [tensor_type, tensor_type],
        ir.SeqStmts([*allocations, load_x, compute_x, store_x, load_y, store_y, finish], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    loaded_x = token("loaded_x", ir.PipeType.MTE2)
    computed_x = token("computed_x", ir.PipeType.V)
    loaded_y = token("loaded_y", ir.PipeType.MTE2)
    body: list[ir.Stmt] = [*allocations, load_x, record(loaded_x)]
    input_token = loaded_x
    if joined:
        empty = token("empty", ir.PipeType.MTE2)
        combined = token("combined", ir.PipeType.MTE2)
        body.extend(
            [
                ir.AssignStmt(empty, sync.completed(ir.PipeType.MTE2), span),
                wait(empty, ir.PipeType.V),
                ir.AssignStmt(combined, sync.join(loaded_x, empty), span),
            ]
        )
        input_token = combined
    body.append(wait(input_token, ir.PipeType.V))
    if repeated_wait:
        body.append(wait(input_token, ir.PipeType.V))
    body.extend([compute_x, record(computed_x)])
    if imported_prefix:
        imported = token("imported", ir.PipeType.MTE2)
        body.extend([wait(computed_x, ir.PipeType.MTE2), record(imported), wait(imported, ir.PipeType.MTE3)])
    else:
        body.append(wait(computed_x, ir.PipeType.MTE3))
    # Fanout of the earlier immutable token is legal even after its first wait.
    if repeated_wait:
        body.append(wait(input_token, ir.PipeType.MTE3))
    body.append(store_x)
    if strengthen:
        stored_x = token("stored_x", ir.PipeType.MTE3)
        body.extend([record(stored_x), wait(stored_x, ir.PipeType.MTE2)])
    body.extend([load_y, record(loaded_y)])
    output_token = loaded_y
    if joined:
        both_loads = token("both_loads", ir.PipeType.MTE2)
        body.append(ir.AssignStmt(both_loads, sync.join(loaded_x, loaded_y), span))
        output_token = both_loads
    body.extend([wait(output_token, ir.PipeType.MTE3), store_y, finish])
    return original, clone(original, body=ir.SeqStmts(body, span))


@pytest.mark.parametrize("repeated_wait", [False, True])
@pytest.mark.parametrize("joined", [False, True])
def test_handwritten_completed_join_fanout_and_repeated_waits(repeated_wait, joined):
    original, logical = _two_streams(repeated_wait=repeated_wait, joined=joined)
    verify(logical)
    physical = _apply(passes.lower_sync, logical)
    _check_actual_tokens(original, logical, physical)


def test_record_captures_imported_wait_without_an_intervening_payload():
    original, logical = _two_streams(imported_prefix=True)
    physical = _apply(passes.lower_sync, logical)
    actual, _, _ = _check_actual_tokens(original, logical, physical)
    assert ((1, True), (2, False)) in actual


def test_manual_additional_prerequisite_is_not_reduced_to_access_demands():
    original, logical = _two_streams(strengthen=True)
    physical = _apply(passes.lower_sync, logical)
    actual, required, _ = _check_actual_tokens(original, logical, physical)
    # Separate buffers do not require this order. The user explicitly requested
    # it through tokens, so LowerSync must preserve it even though InsertSync
    # would not generate it from the original access model.
    prerequisite = ((2, True), (3, False))
    assert prerequisite in actual and prerequisite not in required


def test_serialized_tokens_lower_without_retained_analysis(tmp_path):
    original, logical = _two_streams(imported_prefix=True, repeated_wait=True, joined=True)
    path = tmp_path / "token-input.msgpack"
    ir.serialize_to_file(logical, str(path))
    restored = ir.deserialize_from_file(str(path))
    assert isinstance(restored, ir.Function)
    physical = _apply(passes.lower_sync, restored)
    _check_actual_tokens(original, restored, physical)


def test_insert_sync_rejects_already_logical_input():
    _, logical = _two_streams()
    with pytest.raises(ValueError, match="[Ll]ogical|[Tt]oken|[Ss]ynchronization"):
        _apply(passes.insert_sync, logical)


def test_inequivalent_structured_guard_refuses_without_mutation():
    original = staged_fixture(2)
    logical = _apply(passes.insert_sync, original)

    class ChangeGuard(ir.IRMutator):
        def visit_gt(self, op):
            return ir.Ge(op.left, op.right, ir.DataType.BOOL, op.span)

    logical = ChangeGuard().visit_function(logical)
    before = str(logical)
    with pytest.raises(ValueError, match="Unsupported token activation.*exact current/previous visit guard"):
        _apply(passes.lower_sync, logical)
    assert str(logical) == before


def test_same_pipe_wait_on_earlier_record_completes_intervening_work():
    _, logical = _two_streams()
    assert isinstance(logical.body, ir.SeqStmts)
    statements = list(logical.body.stmts)
    computed = next(
        statement.var
        for statement in statements
        if isinstance(statement, ir.AssignStmt) and statement.var.name_hint == "computed_x"
    )
    store_index = next(
        index
        for index, statement in enumerate(statements)
        if isinstance(statement, ir.EvalStmt)
        and isinstance(statement.expr, ir.Call)
        and statement.expr.op.name == ir.get_op("buffer.store").name
    )
    store = statements[store_index]
    assert isinstance(store, ir.EvalStmt) and isinstance(store.expr, ir.Call)
    stored_buffer = store.expr.args[0]
    span = logical.span
    later_work = ir.EvalStmt(
        ir.Call(ir.get_op("buffer.abs"), [stored_buffer, stored_buffer], ir.VoidType(), span), span
    )
    stale_wait = ir.EvalStmt(sync.wait(computed, ir.PipeType.V), span)
    following_work = ir.EvalStmt(
        ir.Call(ir.get_op("buffer.abs"), [stored_buffer, stored_buffer], ir.VoidType(), span), span
    )
    statements[store_index:store_index] = [later_work, stale_wait, following_work]
    logical = clone(logical, body=ir.SeqStmts(statements, span))
    verify(logical)
    physical = _apply(passes.lower_sync, logical)
    state = ClosedCommands(physical, {}, range(8))
    order = state.run()
    a, b, c = [i for i, (_, pipe, _, _) in enumerate(state.payloads) if pipe == ir.PipeType.V]
    assert (("payload", a, "C"), ("payload", c, "I")) in order
    assert (("payload", b, "C"), ("payload", c, "I")) in order
    assert (("payload", a, "C"), ("payload", b, "I")) not in order


@pytest.mark.parametrize(
    "kind", [ir.FunctionType.InCore, ir.FunctionType.Orchestration, ir.FunctionType.SIMT]
)
def test_lower_sync_rejects_tokens_outside_specialized_leaf_scope(kind):
    _, logical = _two_streams()
    body = logical.body
    returns = logical.return_types
    if kind == ir.FunctionType.SIMT:
        assert isinstance(body, ir.SeqStmts)
        body = ir.SeqStmts([*body.stmts[:-1], ir.ReturnStmt([], logical.span)], logical.span)
        returns = []
    invalid = ir.Function(
        logical.name,
        list(zip(logical.params, logical.param_directions)),
        returns,
        body,
        logical.span,
        type=kind,
        ir_stage=logical.ir_stage,
    )
    before = str(invalid)
    with pytest.raises((ValueError, RuntimeError), match="[Ss]ync|[Tt]oken|AIC|AIV|[Cc]ore"):
        _apply(passes.lower_sync, invalid)
    assert str(invalid) == before


def test_shared_join_dag_is_not_expanded():
    original, logical = _two_streams()

    class SharedJoin(ir.IRMutator):
        def visit_eval_stmt(self, op):
            if isinstance(op.expr, ir.Call) and op.expr.op.name == ir.get_op("sync.wait").name:
                token = op.expr.args[0]
                # Linear DAG, exponentially many paths. Token interpretation and
                # preflight scans must visit distinct nodes, not expand paths.
                for _ in range(28):
                    token = sync.join(token, token)
                return ir.EvalStmt(sync.wait(token, ir.PipeType(op.expr.kwargs["dst_pipe"])), op.span)
            return op

    dag = SharedJoin().visit_function(logical)
    physical = _apply(passes.lower_sync, dag)
    # Compare to the unduplicated token graph; the bounded oracle deliberately
    # does not expand the exponential paths in the shared synthetic join DAG.
    _check_actual_tokens(original, logical, physical)


def test_unreachable_token_cuts_refuse_without_mutation():
    original, logical = _two_streams()
    assert isinstance(logical.body, ir.SeqStmts)
    body = list(logical.body.stmts)
    body.append(
        next(
            statement
            for statement in reversed(body)
            if isinstance(statement, ir.EvalStmt)
            and isinstance(statement.expr, ir.Call)
            and statement.expr.op.name == ir.get_op("sync.wait").name
        )
    )
    invalid = clone(logical, body=ir.SeqStmts(body, logical.span))
    before = str(invalid)
    with pytest.raises(ValueError, match="terminal return|unreachable"):
        _apply(passes.lower_sync, invalid)
    assert str(invalid) == before


def test_empty_record_is_satisfied_without_a_physical_publication():
    original = vec_fixture()
    empty = ir.Var("empty_prefix", ir.SyncTokenType(ir.PipeType.MTE2), original.span)
    logical = clone(
        original,
        body=ir.SeqStmts(
            [
                ir.AssignStmt(empty, sync.record(ir.PipeType.MTE2), original.span),
                ir.EvalStmt(sync.wait(empty, ir.PipeType.V), original.span),
                original.body,
            ],
            original.span,
        ),
    )
    physical = _apply(passes.lower_sync, logical)
    # Lowering does not fill in absent storage dependencies on behalf of a
    # manual program. This test only establishes empty-token erasure.
    ir.assert_structural_equal(original.body, physical.body)


def test_single_statement_completed_wait_root_lowers():
    span = ir.Span.unknown()
    function = ir.Function(
        "empty_wait",
        [],
        [],
        ir.EvalStmt(sync.wait(sync.completed(ir.PipeType.MTE2), ir.PipeType.V), span),
        span,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    physical = _apply(passes.lower_sync, function)
    assert isinstance(physical.body, ir.SeqStmts) and not physical.body.stmts


@pytest.mark.parametrize("depth", [1, 16, 128])
def test_nested_statement_sequences_preserve_token_order(depth):
    original, logical = _two_streams(imported_prefix=True)
    body = logical.body
    for index in range(depth):
        token = ir.Var(f"unused_completed_{index}", ir.SyncTokenType(ir.PipeType.V), logical.span)
        body = ir.SeqStmts(
            [ir.AssignStmt(token, sync.completed(ir.PipeType.V), logical.span), body], logical.span
        )
    nested = clone(logical, body=body)
    physical = _apply(passes.lower_sync, nested)
    _check_actual_tokens(original, logical, physical)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("name", ["matmul_64", "matmul_acc_64", "finite_vec"])
def test_token_pipeline_generates_cpp(name, tmp_path):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    original = vec_fixture() if name == "finite_vec" else capture(name)
    logical = _apply(passes.insert_sync, original)
    physical = _apply(passes.lower_sync, logical)
    _, _, state = _check_actual_tokens(original, logical, physical)
    source, output = tmp_path / "tokens.pto", tmp_path / "tokens.cpp"
    source.write_text(
        codegen.PTOCodegen().generate(
            ir.Program([physical], "Tokens", physical.span), emit_tile_addr=True, emit_source_loc=False
        )
    )
    _run_ptoas(
        str(source),
        str(output),
        ["--pto-level=level3", "--pto-arch=a2", "--enable-insert-sync=true"],
    )
    kernel_body = output.read_text().split("AICORE void ", 1)[1]
    assert "ptoas_auto_sync_tail(" not in kernel_body
    # Ownership replaces the skipped PTOAS tail with an explicit terminal
    # completion, not with notification closure alone.
    assert "pipe_barrier(PIPE_ALL)" in kernel_body
    assert state.exits and all(
        ((payload, True), exit_node) in closure(state.vertices, state.edges)
        for payload in range(state.payload_count)
        for exit_node in state.exits
    )
    assert kernel_body.count("set_flag(") == len(state.records)
    assert kernel_body.count("wait_flag(") == len(state.waits)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("producer", ["strict", "optional"])
@pytest.mark.parametrize("count", [None, 1, 3])
def test_public_ownership_completes_final_store_before_return(producer, count):
    original = vec_fixture(count=count)
    logical = _apply(passes.insert_sync, original)
    physical = (
        _apply(passes.lower_sync, logical)
        if producer == "strict"
        else apply_hybrid([original])[original.name]
    )
    _, _, state = _check_actual_tokens(original, logical, physical)
    order = closure(state.vertices, state.edges)
    assert len(state.exits) == 1
    assert all(((p, True), state.exits[0]) in order for p in range(state.payload_count))
    assert sum(node[0] == "all_completion" for node in state.barriers) == 1

    # A dependent task or immediate local-storage reuse can start after this
    # return: all prior payloads reach that boundary under the ALL contract.
    # Remove precisely the drain to demonstrate that closed flags alone do not
    # prove the same obligation, without weakening any internal coverage check.
    class RemoveDrain(ir.IRMutator):
        def visit_eval_stmt(self, op):
            if isinstance(op.expr, ir.Call) and op.expr.op.name == ir.get_op("system.bar_all").name:
                return ir.SeqStmts([], op.span)
            return op

    without = RemoveDrain().visit_function(physical)
    _, _, pending = _check_actual_tokens(original, logical, without)
    assert not pending.live
    assert ((pending.payload_count - 1, True), pending.exits[0]) not in closure(
        pending.vertices, pending.edges
    )
    # Lowering an already lowered function is a no-op; optional insertion
    # rejects existing ownership. Neither route appends a second drain.
    before = ir.python_print(physical)
    assert ir.python_print(_apply(passes.lower_sync, physical)) == before
    with pytest.raises(ValueError):
        apply_hybrid([physical])
    assert ir.python_print(physical) == before


def test_optimize_sync_iter_arg_carried_alias_and_wait_bundle():
    span = ir.Span.unknown()
    idx = ir.DataType.INDEX

    def ci(v):
        return ir.ConstInt(v, idx, span)

    k = ir.Var("k", ir.ScalarType(idx), span)

    t_init = ir.Var("t_init", ir.SyncTokenType(ir.PipeType.MTE2), span)
    t_iter = ir.IterArg("t_iter", ir.SyncTokenType(ir.PipeType.MTE2), t_init, span)
    t_alias = ir.Var("t_alias", ir.SyncTokenType(ir.PipeType.MTE2), span)
    t_join = ir.Var("t_join", ir.SyncTokenType(ir.PipeType.MTE2), span)
    t_out = ir.Var("t_out", ir.SyncTokenType(ir.PipeType.MTE2), span)

    loop = ir.ForStmt(
        k,
        ci(0),
        ci(2),
        ci(1),
        [t_iter],
        ir.ControlFlowBody(
            [
                ir.AssignStmt(t_alias, t_iter, span),
                ir.EvalStmt(sync.wait(t_alias, ir.PipeType.V), span),
                ir.EvalStmt(sync.wait(t_iter, ir.PipeType.V), span),
                ir.AssignStmt(t_join, sync.join(t_iter, t_iter), span),
            ],
            [t_join],
            span,
        ),
        [t_out],
        span,
    )

    bundle_recs = []
    bundle_waits = []
    for i in range(25):
        ti = ir.Var(f"tb_{i}", ir.SyncTokenType(ir.PipeType.MTE2), span)
        bundle_recs.append(ir.AssignStmt(ti, sync.record(ir.PipeType.MTE2), span))
        bundle_waits.append(ir.EvalStmt(sync.wait(ti, ir.PipeType.V), span))

    fn = ir.Function(
        "opt_iter_arg_and_bundle",
        [],
        [],
        ir.SeqStmts(
            [
                ir.AssignStmt(t_init, sync.record(ir.PipeType.MTE2), span),
                loop,
                ir.EvalStmt(sync.wait(t_out, ir.PipeType.V), span),
                *bundle_recs,
                *bundle_waits,
                ir.ReturnStmt([], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )

    optimized = _apply(passes.optimize_sync, fn)
    text = str(optimized)
    # IterArg initial token must stay live; dead IterArg alias & duplicate wait are removed.
    assert "t_init" in text
    assert "t_alias" not in text
    # Inside the loop only one sync.wait(t_iter, ...) remains, plus wait(t_out) and 1 surviving bundle wait.
    assert text.count("sync.wait") == 3
    assert "sync.join" not in text


@pytest.mark.parametrize("stale", [False, True], ids=["current", "stale"])
def test_flat_aiv_dma_barrier_requires_the_captured_prefix(stale):
    original, _ = _two_streams()
    alloc_x, alloc_y, load_x, _, _, load_y, _, finish = original.body.stmts
    span = original.span
    pipe = ir.PipeType.MTE2
    token = ir.Var("first_load", ir.SyncTokenType(pipe), span)
    record = ir.AssignStmt(token, sync.record(pipe), span)
    wait = ir.EvalStmt(sync.wait(token, pipe), span)
    cuts = [load_y, wait] if stale else [wait, load_y]
    owner = clone(original, body=ir.SeqStmts([alloc_x, alloc_y, load_x, record, *cuts, finish], span))
    if stale:
        # A barrier would additionally capture the second independent load.
        with pytest.raises(ValueError, match="same-pipe barrier mechanism"):
            testing.freeze_finite_sync_plan(owner)
        return
    plan = testing.freeze_finite_sync_plan(owner)
    emitted = testing.emit_finite_sync_plan(owner, plan)
    replay = ClosedCommands(emitted, {}, range(8))
    assert (("payload", 0, "C"), ("payload", 1, "I")) in replay.run()
    assert replay.barriers == 1


def test_empty_finite_plan_rebind_checks_selected_backend():
    original, _ = _two_streams()
    # A single load needs no flag or barrier. The allocator must still validate
    # the selected backend, even if there is no command to query a pool for.
    stmts = original.body.stmts
    owner = clone(original, body=ir.SeqStmts([*stmts[:3], stmts[-1]], original.span))
    plan = testing.freeze_finite_sync_plan(owner)
    saved = ir.deserialize(plan)
    assert isinstance(saved, ir.Function)
    assert not saved.attrs["pypto.flat_sync_plan_handoffs"]
    assert not saved.attrs["pypto.flat_sync_plan_barriers"]
    with pytest.raises(ValueError, match="target differs"):
        testing.emit_finite_sync_plan(owner, plan, "a5")
    unsupported = "unregistered_target"
    retargeted = clone(saved, attrs={**saved.attrs, "pypto.flat_sync_plan_target": unsupported})
    with pytest.raises(ValueError, match="Unsupported physical target 'unregistered_target'"):
        testing.emit_finite_sync_plan(owner, ir.serialize(retargeted), unsupported)
    a5_plan = testing.freeze_finite_sync_plan(owner, "a5")
    ir.assert_structural_equal(testing.emit_finite_sync_plan(owner, a5_plan, "a5").body, owner.body)
    ir.assert_structural_equal(testing.emit_finite_sync_plan(owner, plan, "a2a3").body, owner.body)


def test_finite_physical_plan_rebinds_original_cuts_and_emits_same_order():
    original, logical = _two_streams(imported_prefix=True, repeated_wait=True, joined=True)
    plan = testing.freeze_finite_sync_plan(logical)
    independent_owner = ir.deserialize(ir.serialize(logical))
    assert isinstance(independent_owner, ir.Function)
    assert testing.freeze_finite_sync_plan(independent_owner) == plan
    physical = testing.emit_finite_sync_plan(independent_owner, plan)
    staged = testing.lower_sync_schedule(logical)["function"]
    ir.assert_structural_equal(staged, physical)
    _check_actual_tokens(original, logical, physical)


@pytest.mark.parametrize("with_existing_flags", [False, True])
def test_optimized_away_logical_wait_does_not_claim_ownership(with_existing_flags):
    original, logical = _two_streams()
    before = testing.lower_sync_schedule(logical)["function"] if with_existing_flags else original
    span = before.span
    token = ir.Var("completed", ir.SyncTokenType(ir.PipeType.V), span)
    assert isinstance(before.body, ir.SeqStmts)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(token, sync.completed(ir.PipeType.V), span),
            ir.EvalStmt(sync.wait(token, ir.PipeType.MTE3), span),
            *before.body.stmts,
        ],
        span,
    )
    augmented = ir.Function(
        before.name,
        list(zip(before.params, before.param_directions, strict=True)),
        before.return_types,
        body,
        span,
        before.func_type,
        attrs=before.attrs,
        ir_stage=before.ir_stage,
    )
    optimized = _apply(passes.optimize_sync, augmented)
    ir.assert_structural_equal(optimized, before)
    lowered = _apply(passes.lower_sync, optimized)
    ir.assert_structural_equal(lowered, before)
    assert not lowered.attrs.get("pypto_autosync")
    reported = testing.lower_sync_schedule(lowered)
    assert bool(reported["set_sites"] and reported["wait_sites"]) == with_existing_flags


@pytest.mark.parametrize("change", ["target", "payload", "use"])
def test_finite_physical_plan_rejects_foreign_original(change):
    _, logical = _two_streams(joined=True)
    plan = testing.freeze_finite_sync_plan(logical)
    if change == "target":
        with pytest.raises(ValueError, match="target differs"):
            testing.emit_finite_sync_plan(logical, plan, "a5")
        return

    class ChangeOriginal(ir.IRMutator):
        def visit_eval_stmt(self, stmt):
            call = stmt.expr
            if change == "payload" and call.op.name == ir.get_op("buffer.abs").name:
                other = ir.Call(ir.get_op("buffer.relu"), call.args, call.type, stmt.span)
                return ir.EvalStmt(other, stmt.span)
            if change == "use" and call.op.name == ir.get_op("sync.wait").name:
                wait = sync.wait(call.args[0], ir.PipeType.MTE3)
                return ir.EvalStmt(wait, stmt.span)
            return stmt

    foreign = ChangeOriginal().visit_function(logical)
    with pytest.raises(ValueError, match="different original function"):
        testing.emit_finite_sync_plan(foreign, plan)


@pytest.mark.parametrize("mutation", ["remove_barrier", "reuse_unconsumed", "native_id"])
def test_finite_physical_plan_rejects_corrupt_command_inventory(mutation):
    original, _ = _two_streams()
    assert isinstance(original.body, ir.SeqStmts)
    definitions = original.body.stmts[:2]
    load, compute = original.body.stmts[2:4]
    span = original.span
    pipe = ir.PipeType.MTE2 if mutation == "reuse_unconsumed" else ir.PipeType.V
    token = ir.Var("tracked_prefix", ir.SyncTokenType(pipe), span)
    record = ir.AssignStmt(token, sync.record(pipe), span)

    def wait(destination):
        return ir.EvalStmt(sync.wait(token, destination), span)

    if mutation == "reuse_unconsumed":
        body = [*definitions, load, record, wait(ir.PipeType.V), wait(ir.PipeType.V), compute]
        message = "before consumption"
    elif mutation == "remove_barrier":
        duplicate = ir.Call(compute.expr.op, compute.expr.args, ir.VoidType(), span)
        repeated = ir.EvalStmt(duplicate, span)
        body = [*definitions, compute, record, wait(ir.PipeType.V), repeated]
        message = "omits or adds an original wait or barrier"
    else:
        x, y = [stmt.var for stmt in definitions]
        index = ir.ConstInt(0, ir.DataType.INDEX, span)
        extract = ir.Call(ir.get_op("buffer.extract"), [x, index, index, y], ir.VoidType(), span)
        body = [*definitions, ir.EvalStmt(extract, span), record, wait(ir.PipeType.S)]
        message = "unavailable or native-reserved ID"
    logical = clone(original, body=ir.SeqStmts([*body, original.body.stmts[-1]], span))
    plan = testing.freeze_finite_sync_plan(logical)
    corrupt = testing.corrupt_finite_sync_plan(logical, plan, mutation)
    with pytest.raises(ValueError, match=message):
        testing.emit_finite_sync_plan(logical, corrupt)
