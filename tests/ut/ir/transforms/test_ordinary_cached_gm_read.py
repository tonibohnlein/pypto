# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ordinary ownership depends on the launch's aliases for cached scalar reads."""

import struct
from textwrap import dedent, indent

import pytest
from pypto import codegen, ir, passes, testing
from pypto import language as pl
from pypto._function_attrs import (
    AUTOSYNC_FALLBACK_REASON_ATTR,
    AUTOSYNC_WHOLE_MODULE_ATTR,
    PYPTO_AUTOSYNC_ATTR,
)
from pypto.ir.compile import compile as compile_ir
from pypto.ir.op.distributed import tensor_ops
from pypto.ir.pass_manager import PassManager

from .buffer_test_utils import calls
from .sync_matmul_cases import staged_fixture
from .test_autosync_switch import clone
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _owner(vector=False, *, packed_table=False):
    original = vec_fixture() if vector else staged_fixture(count=2, stages=1)
    assert isinstance(original.body, ir.SeqStmts)
    span = original.span
    fp = ir.DataType.FP32
    table_type = original.params[-1].type
    if packed_table:
        view = ir.TensorView([table_type.shape[1], 1], ir.TensorLayout.ND)
        table_type = ir.TensorType(table_type.shape, table_type.dtype, tensor_view=view)
    table = ir.Var("table", table_type, span)
    scalar = ir.Var("loaded_scalar", ir.ScalarType(fp), span)
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    point = ir.MakeTuple([zero, zero], span)
    read = ir.Call(ir.get_op("buffer.gm_read"), [table, point], scalar.type, span)
    *work, store, result = original.body.stmts
    # The loaded scalar is used by local control. The conditional write tests
    # the same storage exclusion as an unconditional write at invocation scope.
    condition = ir.Gt(scalar, ir.ConstFloat(0.0, fp, span), ir.DataType.BOOL, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(scalar, read, span),
            *work,
            ir.IfStmt(condition, ir.ControlFlowBody([store], [], span), ir.ControlFlowBody(span), [], span),
            result,
        ],
        span,
    )
    return ir.Function(
        original.name,
        [*zip(original.params, original.param_directions, strict=True), table],
        original.return_types,
        body,
        span,
        original.func_type,
        ir_stage=original.ir_stage,
    )


def _caller(cube, storage, *, guard=False):
    span = cube.span
    a, b, out, table, *other = [ir.Var(param.name_hint, param.type, span) for param in cube.params]
    params = [a, b, table]
    body = []
    if storage == "fresh":
        shape = ir.MakeTuple(list(out.type.shape), span)
        create = ir.Call(ir.get_op("tensor.create"), [shape], out.type, span)
        body.append(ir.AssignStmt(out, create, span))
    elif storage == "same-root":
        out = table
    else:
        params.append((out, ir.ParamDirection.InOut))
    result = ir.Var("result", out.type, span)
    if guard:
        params.extend(other)
    launch = ir.Call(ir.GlobalVar(cube.name), [a, b, out, table, *other], out.type, span)
    body.extend([ir.AssignStmt(result, launch, span), ir.ReturnStmt([result], span)])
    return ir.Function(
        "main", params, cube.return_types, ir.SeqStmts(body, span), span, ir.FunctionType.Orchestration
    )


def _program(cube, storage):
    return ir.Program([cube, _caller(cube, storage)], "CachedRead", cube.span)


def _context(disjoint, *, runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
    return passes.PassContext(
        [],
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=disjoint,
        runtime=runtime,
    )


def _check_physical(program, name, *, whole_module=True):
    cube = program.get_function(name)
    assert cube is not None
    assert cube.attrs[PYPTO_AUTOSYNC_ATTR]
    assert bool(cube.attrs.get(AUTOSYNC_WHOLE_MODULE_ATTR)) is whole_module

    class Calls(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.names = []

        def visit_call(self, call):
            self.names.append(call.op.name)
            super().visit_call(call)

    calls = Calls()
    calls.visit_function(cube)
    assert calls.names.count(ir.get_op("buffer.gm_read").name) == 1
    assert ir.get_op("system.set_flag").name in calls.names
    assert ir.get_op("system.wait_flag").name in calls.names
    assert calls.names[-1] == ir.get_op("system.bar_all").name
    assert not any(name.startswith("sync.") for name in calls.names)


@pytest.mark.parametrize("vector", [False, True], ids=["aic", "aiv"])
@pytest.mark.parametrize(("storage", "disjoint"), [("formals", True), ("fresh", False)])
def test_cached_read_accepts_disjoint_or_fresh_storage(vector, storage, disjoint):
    cube = _owner(vector)
    with _context(disjoint):
        physical = passes.realize_sync(require_whole_module=True)(_program(cube, storage))
    _check_physical(physical, cube.name)


@pytest.mark.parametrize("vector", [False, True], ids=["aic", "aiv"])
@pytest.mark.parametrize(("storage", "disjoint"), [("same-root", True), ("formals", False)])
@pytest.mark.parametrize("packed_table", [False, True])
def test_cached_read_refuses_aliased_or_unproved_storage(vector, storage, disjoint, packed_table):
    cube = _owner(vector, packed_table=packed_table)
    with _context(disjoint), pytest.raises(ValueError, match="invocation-wide read-only alias evidence"):
        passes.realize_sync(require_whole_module=True)(_program(cube, storage))


@pytest.mark.parametrize("packed_table", [False, True])
def test_selective_root_pair_qualifies_cached_read_without_global_separation(packed_table):
    owner = _owner(vector=True, packed_table=packed_table)
    root = _caller(owner, "formals")
    # Root positions 2 (table) and 3 (output) are separate. The other
    # tensor formals still may alias both, so neither gets an isolated domain.
    root = clone(root, attrs={"gm_disjoint_pairs": [3, 2]})
    program = ir.Program([owner, root], "SelectiveCachedRead", owner.span)
    with _context(False):
        logical = passes.insert_sync()(program)
        assert logical[owner.name].attrs["autosync_required_readonly_gm_formals"] == [3]
        assert "autosync_required_isolated_gm_formals" not in logical[owner.name].attrs
        rebuilt = ir.deserialize(ir.serialize(logical))
        assert rebuilt[root.name].attrs["gm_disjoint_pairs"] == [3, 2]
        lower = passes.lower_sync(require_whole_module=True)
        _check_physical(lower(rebuilt), owner.name)
        uncontracted = clone(root, name="another_entry", attrs={})
        rebound = ir.Program(
            [rebuilt[owner.name], rebuilt[root.name], uncontracted], program.name, owner.span
        )
        with pytest.raises(ValueError, match="read-only alias evidence"):
            lower(rebound)


@pytest.mark.parametrize("count", [1, 8, 32])
@pytest.mark.parametrize("overlap", ["none", "formal-base", "launch-actual"])
def test_cached_read_many_formals_matches_exhaustive_alias_check(count, overlap):
    fixture = vec_fixture()
    assert isinstance(fixture.body, ir.SeqStmts)
    span = fixture.span
    *payload, store, ret = fixture.body.stmts
    assert isinstance(store, ir.EvalStmt) and isinstance(store.expr, ir.Call)
    tensor = fixture.params[-1].type
    shared = ir.MemRef("shared", 0, 64, span)
    shared_type = ir.TensorType(tensor.shape, tensor.dtype, memref=shared)
    scalar_type = ir.ScalarType(tensor.dtype)
    point = ir.MakeTuple([ir.ConstInt(0, ir.DataType.INDEX, span)] * 2, span)
    reads, writes, read_stmts, write_stmts = [], [], [], []
    for i in range(count):
        read = ir.Var(f"read{i}", shared_type if overlap == "formal-base" and i == 0 else tensor, span)
        write = ir.Var(
            f"write{i}", shared_type if overlap == "formal-base" and i == count - 1 else tensor, span
        )
        reads.append(read)
        writes.append(write)
        sample = ir.Var(f"value{i}", scalar_type, span)
        load = ir.Call(ir.get_op("buffer.gm_read"), [read, point], scalar_type, span)
        read_stmts.append(ir.AssignStmt(sample, load, span))
        write_stmts.append(
            ir.EvalStmt(ir.Call(store.expr.op, [*store.expr.args[:-1], write], ir.VoidType(), span), span)
        )
    kernel = ir.Function(
        fixture.name,
        [
            *zip(fixture.params, fixture.param_directions, strict=True),
            *reads,
            *((write, ir.ParamDirection.Out) for write in writes),
        ],
        fixture.return_types,
        ir.SeqStmts([*read_stmts, *payload, store, *write_stmts, ret], span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    root_formals = [ir.Var(var.name_hint, tensor, span) for var in kernel.params]
    actuals = root_formals.copy()
    if overlap == "launch-actual":
        actuals[-1] = actuals[len(fixture.params)]
    result = ir.Var("output", tensor, span)
    invoke = ir.Call(ir.GlobalVar(kernel.name), actuals, tensor, span)
    root = ir.Function(
        "main",
        list(zip(root_formals, kernel.param_directions, strict=True)),
        [tensor],
        ir.SeqStmts([ir.AssignStmt(result, invoke, span), ir.ReturnStmt([result], span)], span),
        span,
        ir.FunctionType.Orchestration,
    )
    program = ir.Program([kernel, root], "ManyCachedReads", span)

    def shares_base(left, right):
        left_ref, right_ref = left.type.memref, right.type.memref
        return left_ref is not None and right_ref is not None and left_ref.base_.same_as(right_ref.base_)

    # Exhaustive reference across leaf declarations and launch actuals.
    # The disjoint-GM contract separates all other launch arguments.
    first_read, first_write = len(fixture.params), len(fixture.params) + count
    alias_pairs = [
        (r, w)
        for r in range(first_read, first_write)
        for w in range(first_write, len(actuals))
        if shares_base(kernel.params[r], kernel.params[w]) or actuals[r].same_as(actuals[w])
    ]
    with _context(True):
        outcome = passes.realize_sync()(program)[kernel.name]
        assert outcome.attrs[PYPTO_AUTOSYNC_ATTR] is (not alias_pairs), outcome.attrs
        if not alias_pairs:
            logical = passes.insert_sync()(program)[kernel.name]
            assert logical.attrs["autosync_required_readonly_gm_formals"] == list(
                range(first_read, first_write)
            )


@pytest.mark.parametrize("bad_call", ["missing-source", "global-spelling"])
def test_malformed_or_global_cached_read_spelling_cannot_supply_native_evidence(bad_call):
    owner = _owner(vector=True)
    assert isinstance(owner.body, ir.SeqStmts)
    original, *body = owner.body.stmts
    assert isinstance(original, ir.AssignStmt) and isinstance(original.value, ir.Call)
    span = owner.span
    if bad_call == "global-spelling":
        call = ir.Call(ir.GlobalVar(original.value.op.name), original.value.args, original.var.type, span)
    else:
        call = ir.Call(original.value.op, [], original.var.type, span)
    owner = clone(owner, body=ir.SeqStmts([ir.AssignStmt(original.var, call, span), *body], span))
    program = _program(owner, "fresh")
    with _context(False):
        rows = testing.audit_cached_gm_reads(program, {owner.name})
        rejected = passes.realize_sync()(program)[owner.name]
    assert any(row["kind"] == "incomplete" for row in rows)
    assert not any(row["kind"] == "cached_load" for row in rows)
    assert not rejected.attrs[PYPTO_AUTOSYNC_ATTR]


def test_selective_root_pairs_can_isolate_one_formal():
    owner = _owner(vector=True)
    root = clone(_caller(owner, "formals"), attrs={"gm_disjoint_pairs": [2, 0, 1, 2, 2, 3]})
    with _context(False):
        logical = passes.insert_sync()(ir.Program([owner, root], "OneIsolatedFormal", owner.span))
        assert logical[owner.name].attrs["autosync_required_isolated_gm_formals"] == [3]


@pytest.mark.parametrize(
    "pairs,storage,expected",
    [
        ([0, 1], "formals", "may alias a GM write"),
        ([2, 0, 0, 3], "formals", "may alias a GM write"),
        ([0, 2], "same-root", "aliases a GM write"),
    ],
)
def test_unrelated_root_pairs_do_not_prove_cached_reads(pairs, storage, expected):
    owner = _owner(vector=True)
    root = clone(_caller(owner, storage), attrs={"gm_disjoint_pairs": pairs})
    with _context(False), pytest.raises(ValueError, match=expected):
        passes.realize_sync(require_whole_module=True)(
            ir.Program([owner, root], "UnprovedSelectiveCachedRead", owner.span)
        )


@pytest.mark.parametrize(
    "pairs,expected",
    [
        (True, "integer list"),
        ([0], "consecutive formal pairs"),
        ([-1, 2], "out-of-range formal"),
        ([0, 4], "out-of-range formal"),
        ([2, 2], "distinct plain GM tensor formals"),
        ([0, 1, 1, 0], "repeats pair"),
    ],
)
def test_selective_root_contract_rejects_malformed_pairs(pairs, expected):
    owner = _owner()
    root = clone(_caller(owner, "formals"), attrs={"gm_disjoint_pairs": pairs})
    with _context(False), pytest.raises(ValueError, match=f"gm_disjoint_pairs.*{expected}"):
        passes.realize_sync()(ir.Program([owner, root], "InvalidGmContract", owner.span))


def test_selective_root_contract_cannot_be_asserted_on_a_leaf_or_callee():
    owner = _owner()
    attrs = {"gm_disjoint_pairs": [0, 1]}
    root = _caller(owner, "formals")
    with _context(False), pytest.raises(ValueError, match="requires an external orchestration entry"):
        passes.realize_sync()(ir.Program([clone(owner, attrs=attrs), root], "LeafContract", owner.span))

    call = ir.Call(ir.GlobalVar(root.name), root.params, root.return_types[0], root.span)
    outer = clone(root, name="outer", body=ir.ReturnStmt([call], root.span))
    nested = ir.Program([owner, clone(root, attrs=attrs), outer], "NestedContract", root.span)
    with _context(False), pytest.raises(ValueError, match="requires an external orchestration entry"):
        passes.realize_sync()(nested)


def test_staged_binding_revalidates_the_rebuilt_caller():
    cube = _owner()
    with _context(False):
        logical = passes.optimize_sync()(passes.insert_sync()(_program(cube, "fresh")))
    rebuilt = ir.deserialize(ir.serialize(logical))
    assert isinstance(rebuilt, ir.Program)
    logical_cube = rebuilt.get_function(cube.name)
    assert logical_cube is not None
    lower = passes.lower_sync(require_whole_module=True)
    with _context(False):
        _check_physical(lower(_program(logical_cube, "fresh")), cube.name)
    # The same logical leaf now receives an aliased output. The insertion
    # proof cannot authorize that launch even with a disjoint GM contract.
    with _context(True), pytest.raises(ValueError, match="caller-proved GM separation"):
        lower(_program(logical_cube, "same-root"))


def test_staged_cached_read_proof_is_independent_of_formal_isolation():
    owner = _owner(vector=True)
    span = owner.span
    tensor = owner.params[-1].type
    view = ir.TensorView(stride=[32, 1], layout=ir.TensorLayout.ND)
    view_type = ir.TensorType(tensor.shape, tensor.dtype, tensor_view=view)
    unused = ir.Var("unused_input", tensor, span)
    qualified = ir.Function(
        owner.name,
        [*zip(owner.params, owner.param_directions, strict=True), unused],
        owner.return_types,
        owner.body,
        span,
        owner.func_type,
        ir_stage=owner.ir_stage,
    )

    def with_view_argument(storage, worker):
        root = _caller(owner, storage)
        actual = ir.Var("root_unused_view", view_type, span)

        class AppendActual(ir.IRMutator):
            def visit_call(self, call):
                if call.op.name == owner.name:
                    return ir.Call(call.op, [*call.args, actual], call.type, call.span)
                return super().visit_call(call)

        caller = ir.Function(
            root.name,
            [*zip(root.params, root.param_directions, strict=True), actual],
            root.return_types,
            AppendActual().visit_stmt(root.body),
            span,
            root.func_type,
        )
        return ir.Program([worker, caller], "CachedReadWithUnknownActual", span)

    with _context(False):
        logical = passes.insert_sync()(with_view_argument("fresh", qualified))
        archived = ir.deserialize(ir.serialize(logical))
        kept = archived[owner.name]
        assert kept.attrs["autosync_required_readonly_gm_formals"] == [3]
        assert "autosync_required_isolated_gm_formals" not in kept.attrs
        _check_physical(passes.lower_sync(require_whole_module=True)(archived), owner.name)
    with _context(True), pytest.raises(ValueError, match="read-only alias evidence"):
        passes.lower_sync()(with_view_argument("same-root", kept))


def _forward(callee, name, *, guarded=False, alias=False, kind=ir.FunctionType.Graph):
    span = callee.span
    args = [ir.Var("forward_" + p.name_hint, p.type, span) for p in callee.params]
    params = list(zip(args, callee.param_directions, strict=True))
    result = ir.Var("launch_result", callee.return_types[0], span)
    statements = []
    if guarded:
        condition = ir.Var("choose_original_output", ir.ScalarType(ir.DataType.BOOL), span)
        params.append((condition, ir.ParamDirection.In))
        output, table = args[2:4]
        selected = ir.Var("selected", output.type, span)
        shape = ir.MakeTuple(list(output.type.shape), span)
        fresh = ir.Var("branch_local_output", output.type, span)
        create = ir.AssignStmt(fresh, ir.Call(ir.get_op("tensor.create"), [shape], output.type, span), span)
        other = ir.ControlFlowBody([create], [table if alias else fresh], span)
        statements.append(
            ir.IfStmt(
                condition,
                ir.ControlFlowBody([], [output], span),
                other,
                [selected],
                span,
            )
        )
        args[2] = selected
    invoke = ir.Call(ir.GlobalVar(callee.name), args, result.type, span)
    body = ir.SeqStmts(
        [*statements, ir.AssignStmt(result, invoke, span), ir.ReturnStmt([result], span)], span
    )
    return ir.Function(name, params, callee.return_types, body, span, kind)


@pytest.mark.parametrize("alias", [False, True])
def test_selective_root_pair_follows_guarded_graph_actuals(alias):
    owner = _owner(vector=True)
    graph = _forward(owner, "guarded", guarded=True, alias=alias)
    root = clone(_caller(graph, "formals", guard=True), attrs={"gm_disjoint_pairs": [2, 3]})
    program = ir.Program([owner, graph, root], "SelectiveGraphOrigins", owner.span)
    with _context(False):
        physical = passes.realize_sync()(program)
    if alias:
        assert not physical[owner.name].attrs[PYPTO_AUTOSYNC_ATTR]
        assert "aliases a GM write" in physical[owner.name].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
    else:
        _check_physical(physical, owner.name, whole_module=False)


@pytest.mark.parametrize("vector", [False, True], ids=["aic", "aiv"])
@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("alias", [False, True])
def test_fresh_graph_origins_require_every_caller(vector, depth, alias):
    owner = _owner(vector)
    chain = [owner]
    for i in range(depth):
        chain.append(_forward(chain[-1], "forward_" + str(i)))
    good = clone(_caller(chain[-1], "fresh"), name="first", kind=ir.FunctionType.Graph)
    second = clone(_caller(chain[-1], "same-root" if alias else "fresh"), name="second")
    with _context(alias):
        physical = passes.realize_sync()(ir.Program([*chain, good, second], "GraphOrigins", owner.span))
    if alias:
        assert not physical[owner.name].attrs[PYPTO_AUTOSYNC_ATTR]
    else:
        _check_physical(physical, owner.name, whole_module=False)


@pytest.mark.parametrize("vector", [False, True], ids=["aic", "aiv"])
def test_guarded_graph_origin_alternatives_and_rebinding(vector):
    owner = _owner(vector)
    good = _forward(owner, "guarded", guarded=True)
    bad = _forward(owner, "guarded", guarded=True, alias=True)
    main = _caller(good, "fresh", guard=True)
    program = ir.Program([owner, good, main], "GuardedGraph", owner.span)
    with _context(False):
        staged = passes.optimize_sync()(passes.insert_sync()(program))
        archived = ir.deserialize(ir.serialize(staged))
        _check_physical(passes.lower_sync(require_whole_module=True)(archived), owner.name)
    with _context(True):
        rebound = ir.Program([archived[owner.name], bad, main], "ReboundGraph", owner.span)
        with pytest.raises(ValueError, match="GM separation|read-only alias evidence"):
            passes.lower_sync()(rebound)
        aliased = ir.Program([owner, bad, main], "AliasedGraph", owner.span)
        assert not passes.realize_sync()(aliased)[owner.name].attrs[PYPTO_AUTOSYNC_ATTR]


@pytest.mark.parametrize("result", ["tuple", "flat", "submit"])
@pytest.mark.parametrize(
    "case", ["reordered", "alias", "unresolved-sibling", "conflicting-exit", "same-exits"]
)
def test_callee_result_origins_require_complete_writeback_map(result, case):
    owner = _owner()
    template = _caller(owner, "fresh")
    span = template.span
    lhs, rhs, table = template.params
    create, invoke, ret = template.body.stmts
    read, fresh = (ir.Var(name, table.type, span) for name in ("read", "fresh"))
    cond = ir.Var("choose", ir.ScalarType(ir.DataType.BOOL), span)
    fields = [table.type, table.type]

    def returns(first, second):
        values = [first, second]
        return ir.ReturnStmt([ir.MakeTuple(values, span)] if result == "tuple" else values, span)

    statements = []
    second = read
    if case in ("conflicting-exit", "same-exits"):
        early = ir.ControlFlowBody([returns(fresh, read)], [], span)
        statements.append(ir.IfStmt(cond, early, ir.ControlFlowBody(span), [], span))
    if case == "unresolved-sibling":
        # Only field 0 is consumed. If field 1 is ambiguous the emitter
        # switches the entire tuple to positional binding, including field 0.
        second = ir.Var("merged", table.type, span)
        arms = [ir.ControlFlowBody([], [value], span) for value in (fresh, read)]
        statements.append(ir.IfStmt(cond, *arms, [second], span))
    first = read if case in ("alias", "conflicting-exit") else fresh
    statements.append(returns(first, second))
    helper = ir.Function(
        "pair",
        [read, fresh, cond],
        [ir.TupleType(fields)] if result == "tuple" else fields,
        ir.SeqStmts(statements, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=owner.ir_stage,
    )
    flag = ir.Var("flag", cond.type, span)
    args = [table, create.var, flag]
    callee = ir.GlobalVar(helper.name)
    if result == "submit":
        result_type = ir.TupleType([*fields, ir.ScalarType(ir.DataType.TASK_ID)])
        dispatch = ir.Submit(callee, args, [], result_type, span)
    else:
        dispatch = ir.Call(callee, args, ir.TupleType(fields), span)
    pair = ir.Var("pair_result", dispatch.type, span)
    output = ir.Var("output", table.type, span)
    use = ir.Call(ir.GlobalVar(owner.name), [lhs, rhs, output, table], invoke.value.type, span)
    body = ir.SeqStmts(
        [
            create,
            ir.AssignStmt(pair, dispatch, span),
            ir.AssignStmt(output, ir.TupleGetItemExpr(pair, 0, span), span),
            ir.AssignStmt(invoke.var, use, span),
            ret,
        ],
        span,
    )
    main = ir.Function(
        "main", [*template.params, flag], template.return_types, body, span, ir.FunctionType.Orchestration
    )
    program = ir.Program([owner, helper, main], "ReturnedPair", span)
    with _context(False):
        physical = passes.realize_sync()(program)
        if case in ("reordered", "alias"):
            normalized = passes.normalize_return_order()(physical)
            lowered = passes.materialize_runtime_scopes()(passes.derive_call_directions()(normalized))
            code = codegen.generate_orchestration(lowered, lowered["main"]).code
            destination = "out" if case == "reordered" else "ext_table"
            assert f"params_t1.add_inout({destination});" in code
            assert "params_t1.add_input(ext_table);" in code
        if case in ("reordered", "same-exits"):
            _check_physical(physical, owner.name, whole_module=False)
        else:
            attrs = physical[owner.name].attrs
            assert not attrs[PYPTO_AUTOSYNC_ATTR]
            assert "a GM write in the dispatch" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


def _tuple_caller(owner, case):
    template = _caller(owner, "fresh")
    span = template.span
    lhs, rhs, table = template.params
    create, invoke, ret = template.body.stmts
    condition = ir.Var("choose_output", ir.ScalarType(ir.DataType.BOOL), span)
    aliased = ir.MakeTuple([table, table], span)
    fresh = ir.MakeTuple([create.var, table], span)
    pair = ir.Var("pair", fresh.type, span)
    if case == "reassigned":
        definitions = [
            ir.AssignStmt(pair, aliased, span),
            ir.IfStmt(
                condition,
                ir.ControlFlowBody([ir.AssignStmt(pair, fresh, span)], [], span),
                ir.ControlFlowBody(span),
                [],
                span,
            ),
        ]
    else:
        alternate = ir.ControlFlowBody([], [aliased], span)
        if case == "fresh-join":
            other = ir.Var("other_allocation", table.type, span)
            alternate = ir.ControlFlowBody(
                [
                    ir.AssignStmt(other, create.value, span),
                ],
                [ir.MakeTuple([other, table], span)],
                span,
            )
        definitions = [ir.IfStmt(condition, ir.ControlFlowBody([], [fresh], span), alternate, [pair], span)]
    output, read = (ir.Var(name, table.type, span) for name in ("output", "read"))
    call = ir.Call(ir.GlobalVar(owner.name), [lhs, rhs, output, read], invoke.value.type, span)
    body = ir.SeqStmts(
        [
            create,
            *definitions,
            ir.AssignStmt(output, ir.TupleGetItemExpr(pair, 0, span), span),
            ir.AssignStmt(read, ir.TupleGetItemExpr(pair, 1, span), span),
            ir.AssignStmt(invoke.var, call, span),
            ret,
        ],
        span,
    )
    caller = ir.Function(
        "main",
        [*template.params, condition],
        template.return_types,
        body,
        span,
        ir.FunctionType.Orchestration,
    )
    return ir.Program([owner, caller], "TupleCaller", span)


@pytest.mark.parametrize("case", ["fresh-join", "aliased-join", "reassigned"])
def test_tuple_origins_follow_reaching_definitions(case):
    owner = _owner()
    program = _tuple_caller(owner, case)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.SSAForm)
    assert bool(passes.PropertyVerifierRegistry.verify(properties, program)) is (case == "reassigned")
    with _context(False):
        realized = passes.realize_sync()(program)
        if case == "fresh-join":
            _check_physical(realized, owner.name, whole_module=False)
            logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
            _check_physical(passes.lower_sync(require_whole_module=True)(logical), owner.name)
            with pytest.raises(ValueError, match="caller-proved GM separation|read-only alias evidence"):
                passes.lower_sync()(_tuple_caller(logical[owner.name], "aliased-join"))
        else:
            out = realized[owner.name]
            assert not out.attrs[PYPTO_AUTOSYNC_ATTR]
            assert "invocation-wide read-only alias evidence" in out.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("output", ["fresh", "same-root", "event"])
def test_transfer_destination_origin_does_not_certify_a_cached_read(output):
    owner = _owner()
    root = _caller(owner, "same-root" if output == "same-root" else "fresh")
    span = root.span
    table = root.params[-1]
    remote = ir.Var("window", ir.DistributedTensorType(table.type.shape, table.type.dtype), span)
    transfer = tensor_ops.get_async_event(table, 0, remote)
    pair = ir.Var("transfer_result", transfer.type, span)
    # An explicitly constructed invocation can supply the event to a tensor
    # formal. The staged proof must refuse this mismatched ABI.
    projected = ir.TupleGetItemExpr(pair, int(output == "event"), span)
    read = ir.Var("read_actual", projected.type, span)
    *setup, invoke, ret = root.body.stmts
    args = [*invoke.value.args[:-1], read]
    body = [
        *setup,
        ir.AssignStmt(pair, transfer, span),
        ir.AssignStmt(read, projected, span),
        ir.AssignStmt(invoke.var, ir.Call(invoke.value.op, args, invoke.value.type, span), span),
        ret,
    ]
    caller = ir.Function(
        root.name, [*root.params, remote], root.return_types, ir.SeqStmts(body, span), span, root.func_type
    )
    with _context(False):
        attrs = passes.realize_sync()(ir.Program([owner, caller], "CachedTransfer", span))[owner.name].attrs
    assert not attrs[PYPTO_AUTOSYNC_ATTR]
    reason = attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
    expected = {
        "event": "unknown actual",
        "same-root": "aliases a GM write in the dispatch",
        "fresh": "unknown write reach from caller operation pld.tensor.get_async_event",
    }
    assert expected[output] in reason, reason


def _opaque_actual_caller(owner, helper, order):
    template = _caller(owner, "fresh")
    span = template.span
    lhs, rhs, table = template.params
    create, invoke, ret = template.body.stmts
    opaque = ir.Var("opaque", table.type, span)
    argument = table if order == "before-allocation" else create.var
    call_opaque = ir.Call(ir.GlobalVar(helper.name), [argument], opaque.type, span)
    bind_opaque = ir.AssignStmt(opaque, call_opaque, span)
    prefix = [bind_opaque, create] if order == "before-allocation" else [create, bind_opaque]
    output = create.var
    if order == "alias-of-earlier-allocation":
        output = ir.Var("output_alias", output.type, span)
        prefix.append(ir.AssignStmt(output, create.var, span))
    launch = ir.Call(ir.GlobalVar(owner.name), [lhs, rhs, output, table, opaque], invoke.value.type, span)
    body = ir.SeqStmts([*prefix, ir.AssignStmt(invoke.var, launch, span), ret], span)
    return ir.Program([owner, helper, clone(template, body=body)], "PartialOrigins", span)


def test_opaque_actual_preserves_only_the_later_fresh_allocation_fact():
    base = _owner(vector=True)
    span = base.span
    tensor = base.params[-1].type
    unused = ir.Var("unused_input", tensor, span)
    owner = ir.Function(
        base.name,
        [*zip(base.params, base.param_directions, strict=True), unused],
        base.return_types,
        base.body,
        span,
        base.func_type,
        ir_stage=base.ir_stage,
    )
    argument = ir.Var("arg", tensor, span)
    helper = ir.Function("opaque_forward", [argument], [tensor], ir.ReturnStmt([argument], span), span)
    with _context(True):
        early = passes.insert_sync()(_opaque_actual_caller(owner, helper, "before-allocation"))
        assert early[owner.name].attrs["autosync_required_isolated_gm_formals"] == [2]
        _check_physical(passes.lower_sync()(early), owner.name, whole_module=False)
        for order in ("after-allocation", "alias-of-earlier-allocation"):
            late = passes.insert_sync()(_opaque_actual_caller(owner, helper, order))
            assert "autosync_required_isolated_gm_formals" not in late[owner.name].attrs
            with pytest.raises(ValueError, match="caller-proved GM separation"):
                passes.lower_sync()(_opaque_actual_caller(early[owner.name], helper, order))


@pytest.mark.parametrize("uncertainty", ["opaque", "cycle", "guarded_spmd"])
def test_graph_does_not_supply_opaque_or_unqualified_dispatch_evidence(uncertainty):
    owner = _owner(vector=True)
    if uncertainty == "guarded_spmd":
        span = owner.span
        condition = ir.Var("invoke", ir.ScalarType(ir.DataType.BOOL), span)
        owner = ir.Function(
            owner.name,
            [*zip(owner.params, owner.param_directions, strict=True), condition],
            owner.return_types,
            owner.body,
            span,
            owner.func_type,
            ir_stage=owner.ir_stage,
        )
        wrapper = _forward(owner, "guarded", kind=ir.FunctionType.Spmd)
        invoke = wrapper.body.stmts[0].value
        guard = ir.IfStmt(
            wrapper.params[-1],
            ir.ControlFlowBody([ir.EvalStmt(invoke, span)], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )
        body = ir.SeqStmts([guard, ir.ReturnStmt([wrapper.params[2]], span)], span)
        wrapper = clone(wrapper, body=body)
        functions = [owner, wrapper, _caller(wrapper, "fresh", guard=True)]
    else:
        wrapper = _forward(owner, "wrapper")
        span = owner.span
        helper = (
            wrapper if uncertainty == "cycle" else clone(wrapper, name="unknown", kind=ir.FunctionType.Opaque)
        )
        effect = ir.Call(ir.GlobalVar(helper.name), wrapper.params, owner.return_types[0], span)
        body = ir.SeqStmts([ir.EvalStmt(effect, span), *wrapper.body.stmts], span)
        functions = [owner, clone(wrapper, body=body), _caller(wrapper, "fresh")]
        if uncertainty == "opaque":
            functions.append(helper)
    with _context(True):
        result = passes.realize_sync()(ir.Program(functions, "UnqualifiedGraph", owner.span))
    rejected = result[owner.name]
    assert not rejected.attrs[PYPTO_AUTOSYNC_ATTR]
    assert "invocation-wide read-only alias evidence" in rejected.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


def _dsl_program(vector, caller, *, via_graph=False, distributed=False):
    core, inputs = ("AIV", "FP32") if vector else ("AIC", "FP16")
    work = (
        "x = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Vec)\n"
        "y = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Vec)\n"
        "value = pl.add(x, y)"
        if vector
        else "x = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)\n"
        "y = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)\n"
        "left = pl.move(x, target_memory=pl.Mem.Left)\n"
        "right = pl.move(y, target_memory=pl.Mem.Right)\n"
        "value = pl.matmul(left, right)"
    )
    source = f"pl.Tensor[[16, 16], pl.{inputs}]"
    tensor = "pl.Tensor[[16, 16], pl.FP32]"
    work = indent(work, "        ")
    root = ""
    if via_graph or distributed:
        root = f"""
    @pl.function(type=pl.FunctionType.Graph)
    def graph(self, a: {source}, b: {source}, table: {tensor}, out: pl.InOut[{tensor}]) -> {tensor}:
        result = self.kernel(a, b, table, out)
        return result
"""
    if distributed:
        out = "table" if caller == "same-root" else "out"
        root += f"""
    @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def chip(self, a: {source}, b: {source}, table: {tensor}, out: pl.InOut[{tensor}]) -> {tensor}:
        result = self.graph(a, b, table, out)
        return result

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def main(
        self, a: {source}, b: {source}, table: pl.InOut[{tensor}], out: pl.InOut[{tensor}]
    ) -> tuple[{tensor}, {tensor}]:
        result = self.chip(a, b, table, {out}, worker=0)
        return {"result, out" if caller == "same-root" else "table, result"}
"""
    elif via_graph:
        out = "table" if caller == "same-root" else "pl.create_tensor([16, 16], pl.FP32)"
        root += f"""
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: {source}, b: {source}, table: pl.InOut[{tensor}]) -> {tensor}:
        out = {out}
        result = self.graph(a, b, table, out)
        return result
"""
    elif caller is not None:
        out = "table" if caller == "same-root" else "out"
        root = f"""
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, a: {source}, b: {source}, table: pl.InOut[{tensor}], out: pl.InOut[{tensor}]
    ) -> tuple[{tensor}, {tensor}]:
        result = self.kernel(a, b, table, {out})
        return {"result, out" if caller == "same-root" else "table, result"}
"""
    return pl.parse_program(f"""
@pl.program
class CachedGMRead:
    @pl.function(type=pl.FunctionType.{core})
    def kernel(self, a: {source}, b: {source}, table: {tensor}, out: pl.InOut[{tensor}]) -> {tensor}:
        sample = pl.tensor.read(table, [0, 0])
{work}
        if sample > 0.0:
            pl.store(value, [0, 0], out)
        return out
{root}
""")


@pytest.mark.parametrize("vector", [False, True], ids=["aic", "aiv"])
@pytest.mark.parametrize(
    ("caller", "disjoint", "owned"),
    [("distinct", True, True), ("same-root", True, False), ("distinct", False, False), (None, True, False)],
    ids=["disjoint", "same-root", "external-may-alias", "no-caller"],
)
def test_default_pipeline_admits_cached_read_but_qualifies_ownership(vector, caller, disjoint, owned):
    program = _dsl_program(vector, caller)
    with _context(disjoint):
        physical = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(program)
    kernel = physical.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    assert len(calls(physical, "buffer.gm_read")) == 1
    assert not calls(physical, "buffer.read")
    if owned:
        _check_physical(physical, "kernel", whole_module=False)
    else:
        assert not kernel.attrs[PYPTO_AUTOSYNC_ATTR]
        assert "invocation-wide read-only alias evidence" in kernel.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("autosync", [False, True])
@pytest.mark.parametrize("dma", [False, True])
@pytest.mark.parametrize("alias", [False, True], ids=["may-alias", "same-root"])
def test_scalar_gm_pipeline_records_selected_access_and_ownership(autosync, dma, alias):
    program = _dsl_program(True, "same-root" if alias else "distinct")
    stages = {}

    def capture(transform, current):
        stages[transform.get_name()] = current

    with passes.PassContext(
        [passes.CallbackInstrument(after_pass=capture)],
        enable_buffer_ir=True,
        enable_pypto_autosync=autosync,
        autosync_policy="conservative_prefix",
        enable_scalar_gm_dma=dma,
    ):
        result = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(program)

    for name in ("SelectBufferIRFunctions", "InsertCommFence"):
        kernel = stages[name]["kernel"]
        assert kernel.attrs["buffer_ir_selected"]
        assert len(calls(stages[name], "tile.read")) == int(dma)
        assert len(calls(stages[name], "tensor.read")) == int(not dma)
        assert not calls(stages[name], "buffer.gm_read")

    lowered = stages["LowerTileToBuffer"]
    kernel = lowered["kernel"]
    assert kernel.ir_stage == ir.FunctionIRStage.Buffer
    table = kernel.params[2]
    native = codegen.PTOCodegen().generate(ir.Program([kernel], "ScalarLeaf", kernel.span))
    if dma:
        (local_read,) = calls(lowered, "buffer.read")
        (load,) = [call for call in calls(lowered, "buffer.load") if call.args[0].same_as(table)]
        assert load.args[3].same_as(local_read.args[0])
        assert [component.value for component in load.args[2].elements] == [1, 1]
        assert "pto.tload" in native and "pto.tgetval" in native
        assert not calls(lowered, "buffer.gm_read")
    else:
        (read,) = calls(lowered, "buffer.gm_read")
        assert read.args[0].same_as(table)
        assert "pto.load " in native
        assert not calls(lowered, "buffer.read")
    assert not calls(lowered, "buffer.gm_read_bypass")
    with _context(False):
        audit = testing.audit_cached_gm_reads(lowered, {"kernel"})
    loads = [row for row in audit if row["kind"] == "cached_load"]
    assert {row["input"] for row in loads} == (set() if dma else {"2"})

    attrs = result["kernel"].attrs
    assert bool(attrs.get(PYPTO_AUTOSYNC_ATTR)) is (autosync and dma), attrs
    if autosync and dma:
        assert any(
            (call.kwargs["src_pipe"], call.kwargs["dst_pipe"]) == (int(ir.PipeType.MTE2), int(ir.PipeType.S))
            for call in calls(result, "system.wait_flag")
        )
    if autosync and not dma:
        assert "invocation-wide read-only alias evidence" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("alias", [False, True])
def test_direct_buffer_cached_read_requires_same_proof_in_inventory_and_staged_lowering(alias):
    # This leaf is built directly in Buffer IR, skipping the Functional cache
    # history checker. InsertSync, its serialized proof, the invocation audit
    # and RealizeSync must agree about the same scalar source formal.
    owner = _owner(vector=True)
    program = _program(owner, "same-root" if alias else "fresh")
    with _context(False):
        rows = testing.audit_cached_gm_reads(program, {owner.name})
        realized = passes.realize_sync()(program)
        if alias:
            assert not realized[owner.name].attrs[PYPTO_AUTOSYNC_ATTR]
            assert (
                "invocation-wide read-only alias evidence"
                in (realized[owner.name].attrs[AUTOSYNC_FALLBACK_REASON_ATTR])
            )
            with pytest.raises(ValueError, match="invocation-wide read-only alias evidence"):
                passes.insert_sync()(program)
        else:
            _check_physical(realized, owner.name, whole_module=False)
            logical = ir.deserialize(ir.serialize(passes.insert_sync()(program)))
            assert logical[owner.name].attrs["autosync_required_readonly_gm_formals"] == [3]
            _check_physical(passes.lower_sync()(logical), owner.name, whole_module=False)
    (witness,) = [row for row in rows if row["kind"] == "witness"]
    assert witness["direction"] == "same_dispatch"
    assert witness["status"] == ("unresolved_semantics" if alias else "proved_disjoint")


@pytest.mark.parametrize("alias", [False, True])
def test_default_pipeline_forwards_fresh_output_through_source_graph(alias):
    program = _dsl_program(True, "same-root" if alias else "fresh", via_graph=True)
    with _context(alias, runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        physical = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(program)
    assert physical["graph"].func_type == ir.FunctionType.Graph
    if alias:
        assert not physical["kernel"].attrs[PYPTO_AUTOSYNC_ATTR]
    else:
        _check_physical(physical, "kernel", whole_module=False)


@pytest.mark.parametrize("alias", [False, True])
def test_public_distributed_entry_transfers_plain_tensor_gm_evidence(tmp_path, alias):
    program = _dsl_program(True, "same-root" if alias else "distinct", distributed=True)
    runtime = passes.RuntimeKind.HOST_BUILD_GRAPH
    with _context(True, runtime=runtime):
        compiled = compile_ir(program, output_dir=str(tmp_path), dump_passes=False, skip_ptoas=True)
    source = tmp_path / "orchestration" / "host_orch.py"
    assert "_submit_chip(" in source.read_text()
    kernel = compiled.program.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    assert kernel.attrs[PYPTO_AUTOSYNC_ATTR] is not alias


@pytest.mark.parametrize("method", ["realize", "staged"])
@pytest.mark.parametrize("alias", [False, True])
def test_strict_passes_recognize_public_host_dispatch(method, alias):
    runtime = passes.RuntimeKind.HOST_BUILD_GRAPH
    source = _dsl_program(True, "same-root" if alias else "distinct", distributed=True)
    with passes.PassContext([], enable_buffer_ir=True, enable_pypto_autosync=False, runtime=runtime):
        placed = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(source)

    with _context(True, runtime=runtime):
        if method == "realize":
            if alias:
                with pytest.raises(ValueError, match="invocation-wide read-only alias evidence"):
                    passes.realize_sync(require_whole_module=True)(placed)
                return
            result = passes.realize_sync(require_whole_module=True)(placed)
        else:
            if alias:
                # Binding a previously qualified token program must recheck
                # the HOST actuals as well as the direct CHIP forwarding sites.
                positive = _dsl_program(True, "distinct", distributed=True)
                with passes.PassContext(
                    [], enable_buffer_ir=True, enable_pypto_autosync=False, runtime=runtime
                ):
                    good = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(positive)
                logical = passes.insert_sync()(good)
                rebound = ir.Program(
                    [logical["kernel"], *[fn for fn in placed.functions.values() if fn.name != "kernel"]],
                    placed.name,
                    placed.span,
                )
                with pytest.raises(ValueError, match="caller-proved GM separation|read-only alias evidence"):
                    passes.lower_sync(require_whole_module=True)(rebound)
                return
            logical = passes.insert_sync()(placed)
            result = passes.lower_sync(require_whole_module=True)(ir.deserialize(ir.serialize(logical)))
    _check_physical(result, "kernel")
    for name in ("main", "chip", "graph"):
        assert AUTOSYNC_WHOLE_MODULE_ATTR not in result[name].attrs
        ir.assert_structural_equal(placed[name].body, result[name].body, enable_auto_mapping=True)


def _placed_manual_submits(
    case,
    *,
    manual=True,
    writer_manual=None,
    manual_op="",
    mixed=False,
    repeated=False,
    body=None,
):
    tensor = "pl.Tensor[[16, 16], pl.FP32]"
    setup = ""
    if case == "fresh" or manual_op == "bounded":
        setup = "spare = pl.create_tensor([16, 16], pl.FP32)"
    if case == "tensor-opt-out":
        setup = "table = pl.create_tensor([16, 16], pl.FP32, manual_dep=True)"
    if case == "reshape":
        setup = (
            "spare = pl.create_tensor([8, 32], pl.FP32)\n        view = pl.tensor.reshape(spare, [16, 16])"
        )
    targets = {"fresh": "spare", "reshape": "view", "unknown": "other", "write-opt-out": "pl.no_dep(table)"}
    target = targets.get(case, "table")
    table = "pl.no_dep(table)" if case == "read-opt-out" else "table"
    scope = "manual_scope" if manual else "scope"
    writer_after = case in {"write-after-read", "unordered-after-read"}
    read_deps = "[write_id]" if case == "write-before-read" else "[]"
    write_deps = "[read_id]" if case == "write-after-read" else "[]"
    # The permuted wrapper sends its first actual to a different Group
    # position, which is again permuted when invoking the writing endpoint.
    wrappers = ""
    writer_call = f"self.writer, a, {target}"
    if mixed:
        cube_actual = target if case == "duplicate" else "b"
        writer_call = f"self.grid, {cube_actual}, a, {target}"
        wrappers = f"""
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, src: {tensor}):
        pl.system.barrier(pipe=pl.PipeType.M)

    @pl.function(type=pl.FunctionType.Group)
    def pair(self, src: {tensor}, spare: {tensor}, target: pl.InOut[{tensor}]) -> {tensor}:
        self.cube(spare)
        return self.writer(src, target)

    @pl.function(type=pl.FunctionType.Spmd)
    def grid(self, cube_input: {tensor}, mat_input: {tensor}, target: pl.InOut[{tensor}]) -> {tensor}:
        return self.pair(mat_input, cube_input, target)
"""
    writer = f"written, write_id = pl.submit({writer_call}, deps={write_deps})"
    reader = f"result, read_id = pl.submit(self.reader, a, b, {table}, out, deps={read_deps})"
    ordered = [reader, writer] if writer_after else [writer, reader]
    scalar_op = {
        "read-only": "sample = pl.tensor.read(table, [0, 0])",
        "bounded": "pl.tensor.write(spare, [0, 0], 1.0)",
        "aliased": "pl.tensor.write(table, [0, 0], 1.0)",
        "relay": "relay = pl.system.task_dummy(deps=[])",
    }.get(manual_op)
    if scalar_op:
        ordered.insert(1, scalar_op)
    if repeated:
        ordered = ["for visit in pl.range(2):", *["    " + stmt for stmt in ordered]]
    if body is not None:
        submits = indent(dedent(body).strip(), " " * 8)
    elif writer_manual is None:
        submits = f"        with pl.{scope}():\n" + indent("\n".join(ordered), " " * 12)
    else:
        # Independent scopes exercise both asymmetric pairs without authored
        # dependencies or runtime-created producer outputs.
        writer_scope = "manual_scope" if writer_manual else "scope"
        submits = (
            f"        with pl.{writer_scope}():\n            {writer}\n"
            f"        with pl.{scope}():\n            {reader}"
        )
    controls = ", trips: pl.Scalar[pl.INDEX], use_writer: pl.Scalar[pl.BOOL]" if body is not None else ""
    source = pl.parse_program(f"""
@pl.program
class ManualCachedRead:
    @pl.function(type=pl.FunctionType.AIV)
    def writer(self, a: {tensor}, target: pl.InOut[{tensor}]) -> {tensor}:
        return pl.store(pl.load(a, [0, 0], [16, 16]), [0, 0], target)

    @pl.function(type=pl.FunctionType.AIV)
    def reader(self, a: {tensor}, b: {tensor}, table: {tensor}, out: pl.Out[{tensor}]) -> {tensor}:
        sample = pl.tensor.read(table, [0, 0])
        x = pl.load(a, [0, 0], [16, 16])
        y = pl.load(b, [0, 0], [16, 16])
        value = pl.add(x, y)
        if sample > 0.0:
            pl.store(value, [0, 0], out)
        return out

{wrappers}
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope={manual and writer_manual is None})
    def main(
        self, a: {tensor}, b: {tensor}, table: pl.InOut[{tensor}], other: pl.InOut[{tensor}]{controls}
    ) -> tuple[{tensor}, {tensor}]:
        out = pl.create_tensor([16, 16], pl.FP32)
        {setup}
{submits}
        return table, {"out" if repeated or body is not None else "result"}
""")
    with passes.PassContext([], enable_buffer_ir=True, enable_pypto_autosync=False):
        return PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(source)


@pytest.mark.parametrize(
    ("case", "owned"),
    [
        ("write-before-read", True),
        ("write-after-read", True),
        ("unordered-alias", False),
        ("fresh", True),
        ("unknown", False),
    ],
)
def test_manual_submit_cached_read_uses_dispatch_lifetime(case, owned):
    placed = _placed_manual_submits(case)
    # The reader's own output is fresh for every case. Any refusal is about
    # the sibling writer, whose target may be the same or an unknown external.
    with _context(False):
        result = passes.realize_sync()(placed)
    assert result["reader"].attrs[PYPTO_AUTOSYNC_ATTR] is owned
    if owned:
        _check_physical(result, "reader", whole_module=False)
    else:
        reason = result["reader"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        assert "invocation-wide read-only alias evidence" in reason
        assert "Reader actual table" in reason
        writer = "table" if case == "unordered-alias" else "other"
        assert f"Writer actual {writer}" in reason
        relationship = (
            "Potentially shared storage origin"
            if case == "unordered-alias"
            else "Storage separation unproved"
        )
        assert relationship in reason
    ir.assert_structural_equal(placed["main"].body, result["main"].body, enable_auto_mapping=True)


def test_staged_manual_submit_read_revalidates_the_dependency():
    ordered = _placed_manual_submits("write-before-read")
    unordered = _placed_manual_submits("unordered-alias")
    with _context(False):
        logical = ir.deserialize(ir.serialize(passes.insert_sync()(ordered)))
        assert "autosync_required_readonly_gm_formals" in logical["reader"].attrs
        lowered = passes.lower_sync()(logical)
        _check_physical(lowered, "reader", whole_module=False)
        ir.assert_structural_equal(ordered["main"].body, lowered["main"].body, enable_auto_mapping=True)
        no_edge = ir.Program(
            [logical["reader"], logical["writer"], unordered["main"]], ordered.name, ordered.span
        )
        with pytest.raises(ValueError, match="read-only alias evidence"):
            passes.lower_sync()(no_edge)


@pytest.mark.parametrize("missing", ["publication", "pickup", "retirement"])
def test_staged_cached_reader_rechecks_each_edge_between_two_writers(missing):
    def program(drop=None):
        early = ", allow_early_resolve=True" if drop == "publication" else ""
        pickup = "[]" if drop == "pickup" else "[published]"
        retirement = "[]" if drop == "retirement" else "[consumed]"
        return _placed_manual_submits(
            "unordered-alias",
            body=f"""
            with pl.manual_scope():
                before, published = pl.submit(self.writer, a, table{early})
                result, consumed = pl.submit(self.reader, a, b, table, out, deps={pickup})
                after, overwritten = pl.submit(self.writer, b, table, deps={retirement})
            """,
        )

    ordered = program()
    changed = program(missing)
    with _context(False):
        logical = ir.deserialize(ir.serialize(passes.insert_sync()(ordered)))
        assert logical["reader"].attrs["autosync_required_readonly_gm_formals"] == [2]
        lower = passes.lower_sync()
        _check_physical(lower(logical), "reader", whole_module=False)
        rejected = passes.realize_sync()(changed)["reader"]
        assert not rejected.attrs[PYPTO_AUTOSYNC_ATTR]
        obligation = (
            "reader completion before overwrite"
            if missing == "retirement"
            else "publication before cached reader pickup"
        )
        assert obligation in rejected.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        rebound = ir.Program(
            [logical["reader"], logical["writer"], changed["main"]], changed.name, changed.span
        )
        with pytest.raises(ValueError, match="read-only alias evidence"):
            lower(rebound)


@pytest.mark.parametrize(
    ("manual", "wrong_direction", "case", "owned"),
    [
        (False, False, "unordered-alias", True),
        (False, False, "unordered-after-read", False),
        (False, False, "read-opt-out", False),
        (False, False, "write-opt-out", False),
        (False, True, "unordered-alias", False),
        (True, True, "unordered-alias", False),
    ],
)
def test_cached_read_lifetime_uses_actual_writes_and_tracking(manual, wrong_direction, case, owned):
    placed = _placed_manual_submits(case, manual=manual)
    if wrong_direction:
        # Use a valid source signature, then exercise the standalone placed-IR entry point
        # with an actual Buffer store and missing runtime write tracking.
        writer = placed["writer"]
        assert writer.param_directions[-1] in (ir.ParamDirection.InOut, ir.ParamDirection.Out)
        writer = ir.Function(
            writer.name,
            writer.params,
            writer.return_types,
            writer.body,
            writer.span,
            writer.func_type,
            attrs=writer.attrs,
            ir_stage=writer.ir_stage,
        )

        class DropWriteDirection(ir.IRMutator):
            def visit_submit(self, submit: ir.Submit) -> ir.Expr:
                if submit.op.name != writer.name:
                    return super().visit_submit(submit)
                assert submit.arg_directions[-1] is ir.ArgDirection.InOut
                attrs = dict(submit.attrs)
                attrs["arg_directions"] = [ir.ArgDirection.Input] * len(submit.args)
                return ir.Submit(
                    submit.op, submit.args, submit.deps, submit.kwargs, attrs, submit.type, submit.span
                )

        root = placed["main"]
        placed = ir.Program(
            [writer, placed["reader"], clone(root, body=DropWriteDirection().visit_stmt(root.body))],
            placed.name,
            placed.span,
        )
    with _context(False):
        result = passes.realize_sync()(placed)
    assert result["reader"].attrs[PYPTO_AUTOSYNC_ATTR] is owned
    ir.assert_structural_equal(placed["main"].body, result["main"].body, enable_auto_mapping=True)


@pytest.mark.parametrize("reader_manual", [False, True], ids=["reader-auto", "reader-manual"])
@pytest.mark.parametrize("writer_manual", [False, True], ids=["writer-auto", "writer-manual"])
@pytest.mark.parametrize("case", ["unordered-alias", "tensor-opt-out", "fresh"])
def test_cached_read_requires_tracking_at_both_occurrences(case, reader_manual, writer_manual):
    placed = _placed_manual_submits(case, manual=reader_manual, writer_manual=writer_manual)
    with _context(False):
        result = passes.realize_sync()(placed)
    owned = case == "fresh" or (case == "unordered-alias" and not reader_manual and not writer_manual)
    assert result["reader"].attrs[PYPTO_AUTOSYNC_ATTR] is owned
    if not owned:
        reason = result["reader"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        assert "enclosing call in main" in reason and "writer formal" in reason
    ir.assert_structural_equal(placed["main"].body, result["main"].body, enable_auto_mapping=True)


@pytest.mark.parametrize("manual_op", ["read-only", "bounded", "aliased", "unbounded", "relay"])
def test_cached_read_uses_each_manual_operations_write_reach(manual_op):
    placed = _placed_manual_submits("fresh", manual_op=manual_op)
    if manual_op == "unbounded":
        # Preserve the manual scope while adding an effect with no declared
        # storage operands. A tensor-argument filter would miss this effect.
        def add_opaque_effect(stmt):
            if isinstance(stmt, ir.RuntimeScopeStmt):
                body = add_opaque_effect(stmt.body)
                if stmt.manual:
                    body = ir.SeqStmts(
                        [*body.stmts, ir.InlineStmt("hidden_write()", ir.InlineLanguage.Python, stmt.span)],
                        stmt.span,
                    )
                return ir.RuntimeScopeStmt(manual=stmt.manual, body=body, span=stmt.span)
            if isinstance(stmt, ir.SeqStmts):
                return ir.SeqStmts([add_opaque_effect(child) for child in stmt.stmts], stmt.span)
            return stmt

        main = placed["main"]
        placed = ir.Program(
            [placed["writer"], placed["reader"], clone(main, body=add_opaque_effect(main.body))],
            placed.name,
            placed.span,
        )
        assert "hidden_write()" in ir.python_print(placed["main"])
    with _context(False):
        result = passes.realize_sync()(placed)
    assert result["reader"].attrs[PYPTO_AUTOSYNC_ATTR] is (manual_op not in {"aliased", "unbounded"})
    if manual_op == "unbounded":
        reason = result["reader"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        assert "unknown write reach from manual operation inline statement" in reason
    if manual_op == "aliased":
        reason = result["reader"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        assert "manual operation tensor.write may write the cached storage" in reason


@pytest.mark.parametrize("case", ["reshape", "unordered-alias"])
@pytest.mark.parametrize("mixed", [False, True], ids=["direct", "permuted-mixed"])
def test_cached_read_checks_the_substituted_native_write(case, mixed):
    placed = _placed_manual_submits(case, mixed=mixed)
    with _context(False):
        result = passes.realize_sync()(placed)
    assert result["reader"].attrs[PYPTO_AUTOSYNC_ATTR] is (case == "reshape"), result["reader"].attrs
    if case == "unordered-alias":
        reason = result["reader"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        assert f"potential unordered write from {'grid' if mixed else 'writer'} formal" in reason
        assert "writer operation buffer.store" in reason


def test_unqualified_credit_does_not_discharge_a_dispatch_write():
    placed = _placed_manual_submits("fresh")
    writer = placed["writer"]
    slot = ir.ConstInt(0, ir.DataType.INDEX, writer.span)
    credit = ir.create_op_call("system.rls_buf", [slot], {"pipe": int(ir.PipeType.V)}, writer.span)
    body = ir.SeqStmts([ir.EvalStmt(credit, writer.span), *writer.body.stmts], writer.span)
    changed_writer = clone(writer, body=body)
    changed = ir.Program(
        [changed_writer if fn.name == writer.name else fn for fn in placed.functions.values()],
        placed.name,
        placed.span,
    )
    with _context(False):
        assert passes.realize_sync()(placed)["reader"].attrs[PYPTO_AUTOSYNC_ATTR]
        reader = passes.realize_sync()(changed)["reader"]
    assert not reader.attrs[PYPTO_AUTOSYNC_ATTR]
    assert "unknown write reach" in reader.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("manual", [False, True])
def test_hidden_native_write_cannot_be_bounded_by_the_dispatch_abi(mixed, manual):
    placed = _placed_manual_submits("fresh", mixed=mixed, manual=manual)
    writer = placed["writer"]
    assert isinstance(writer.body, ir.SeqStmts)
    inline = ir.InlineStmt("hidden_write()", ir.InlineLanguage.Python, writer.span)
    hidden = clone(writer, body=ir.SeqStmts([inline, *writer.body.stmts], writer.span))
    changed = ir.Program(
        [hidden if fn.name == writer.name else fn for fn in placed.functions.values()],
        placed.name,
        placed.span,
    )
    with _context(False):
        result = passes.realize_sync()(changed)
    reason = result["reader"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
    assert not result["reader"].attrs[PYPTO_AUTOSYNC_ATTR]
    assert f"unknown write reach from {'grid' if mixed else 'writer'}" in reason
    assert "writer operation inline statement" in reason


@pytest.mark.parametrize("case", ["fresh", "unordered-alias"])
def test_repeated_dispatches_require_separation_across_visits(case):
    # The two first-iteration sites are lexically ordered. In later visits a
    # writer can overtake an earlier INPUT reader unless their roots separate.
    placed = _placed_manual_submits(case, manual=False, repeated=True)
    with _context(False):
        result = passes.realize_sync()(placed)
    assert result["reader"].attrs[PYPTO_AUTOSYNC_ATTR] is (case == "fresh"), result["reader"].attrs


def test_duplicate_wrapper_actuals_keep_the_written_root():
    placed = _placed_manual_submits("duplicate", mixed=True)
    with _context(False):
        result = passes.realize_sync()(placed)
    reason = result["reader"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
    assert not result["reader"].attrs[PYPTO_AUTOSYNC_ATTR]
    assert "potential unordered write from grid formal" in reason
    assert "writer operation buffer.store" in reason


@pytest.mark.parametrize("case", ["fresh", "unordered-alias"])
def test_buffer_store_through_a_leaf_reshape_keeps_its_declaration_root(case):
    placed = _placed_manual_submits(case, mixed=True)
    writer = placed["writer"]
    span = writer.span
    dest = writer.params[-1]
    shape = ir.MakeTuple([ir.ConstInt(n, ir.DataType.INDEX, span) for n in (8, 32)], span)
    packed_type = ir.TensorType(shape.elements, dest.type.dtype)
    packed = ir.Var("packed_view", packed_type, span)
    restored = ir.Var("restored_view", dest.type, span)
    reshape = ir.get_op("tensor.reshape")
    build_views = [
        ir.AssignStmt(packed, ir.Call(reshape, [dest, shape], packed_type, span), span),
        ir.AssignStmt(
            restored, ir.Call(reshape, [packed, ir.MakeTuple(dest.type.shape, span)], dest.type, span), span
        ),
    ]

    class StoreThroughView(ir.IRMutator):
        def visit_call(self, call):
            if call.op.name == "buffer.store":
                assert call.args[-1].name_hint == dest.name_hint
                return ir.Call(
                    call.op, [*call.args[:-1], restored], call.kwargs, call.attrs, call.type, call.span
                )
            return super().visit_call(call)

    # Test launch evidence at the public placed-Buffer pass boundary, where
    # the two shape descriptors have not been folded into the writer ABI.
    assert isinstance(writer.body, ir.SeqStmts)
    rewritten = StoreThroughView().visit_stmt(writer.body)
    through_view = clone(writer, body=ir.SeqStmts([*build_views, *rewritten.stmts], span))
    program = ir.Program(
        [
            through_view if function.name == writer.name else function
            for function in placed.functions.values()
        ],
        placed.name,
        placed.span,
    )
    with _context(False):
        result = passes.realize_sync()(program)
    assert result["reader"].attrs[PYPTO_AUTOSYNC_ATTR] is (case == "fresh"), result["reader"].attrs
    if case == "unordered-alias":
        reason = result["reader"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        assert "potential unordered write from grid formal" in reason
        assert "writer operation buffer.store" in reason


def _occurrence_result(
    body, *, runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, check_codegen=False, manual=True
):
    placed = _placed_manual_submits("unordered-alias", body=body, manual=manual)
    with _context(False, runtime=runtime):
        result = passes.realize_sync()(placed)
    ir.assert_structural_equal(placed["main"].body, result["main"].body, enable_auto_mapping=True)
    if check_codegen:
        assert ".set_dependencies(" in codegen.generate_orchestration(result, result["main"]).code
    return result["reader"].attrs


@pytest.mark.parametrize("overwrite", [False, True], ids=["read", "overwrite"])
@pytest.mark.parametrize("flatten", [False, True], ids=["standalone", "flattened"])
def test_task_array_effect_inside_yield(overwrite, flatten):
    program = _placed_manual_submits(
        "unordered-alias",
        body="""
        slots = pl.array.create(1, pl.TASK_ID)
        with pl.manual_scope():
            written, writer_id = pl.submit(self.writer, a, table)
            slots[0] = writer_id
            depends = slots[0]
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[depends])
    """,
    )
    main = program["main"]

    class InjectYield(ir.IRMutator):
        inserted = False

        def visit_assign_stmt(self, stmt):
            read = stmt.value
            if not isinstance(read, ir.Call) or read.op.name != ir.get_op("array.get_element").name:
                return super().visit_assign_stmt(stmt)
            self.inserted = True
            span = stmt.span
            value = read
            if overwrite:
                invalid = ir.create_op_call("system.task_invalid", [], {}, span)
                value = ir.create_op_call("array.update_element", [*read.args, invalid], {}, span)
            # The first element executes even though the projection returns only the index.
            zero = ir.ConstInt(0, ir.DataType.INDEX, span)
            projected = ir.TupleGetItemExpr(ir.MakeTuple([value, zero], span), 1, span)
            branch = ir.IfStmt(
                main.params[-1],
                ir.ControlFlowBody([], [projected], span),
                ir.ControlFlowBody([], [zero], span),
                [ir.Var("marker", zero.type, span)],
                span,
            )
            return ir.SeqStmts([branch, stmt], span)

    inject = InjectYield()
    changed = clone(main, body=inject.visit_stmt(main.body))
    assert inject.inserted
    program = ir.Program([program["reader"], program["writer"], changed], program.name, program.span)
    if flatten:
        program = passes.flatten_call_expr()(program)
    with _context(False):
        attrs = passes.realize_sync()(program)["reader"].attrs
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (not overwrite), attrs
    if overwrite:
        reason = "no authored dependency" if flatten else "unmodeled expression in task occurrence yield"
        assert reason in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("relay", [False, True], ids=["direct", "relay"])
@pytest.mark.parametrize("early", [False, True], ids=["ready", "early"])
def test_cached_task_predecessor_requires_pickup_after_writeback(relay, early):
    attr = ", allow_early_resolve=True" if early else ""
    dep = "barrier" if relay else "writer_id"
    relay_stmt = "barrier = pl.system.task_dummy(deps=[writer_id])" if relay else "pass"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            written, writer_id = pl.submit(self.writer, a, table{attr})
            {relay_stmt}
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[{dep}])
    """)
    # The runtime dummy has no early dispatch to a core and cannot complete
    # before its own fanin. The final read is therefore safe after that relay.
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (relay or not early), attrs
    if early and not relay:
        reason = attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        assert "GM publication before cached reader pickup" in reason
        assert "PIPE_S cache visibility" in reason
        assert "Writer allows early resolve" in reason


@pytest.mark.parametrize("early_writer", [False, True])
@pytest.mark.parametrize("early_relay", [False, True])
def test_transitive_execution_order_alone_does_not_prove_cache_visibility(early_writer, early_relay):
    source_hint = ", allow_early_resolve=True" if early_writer else ""
    early = ", allow_early_resolve=True" if early_relay else ""
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            spare = pl.create_tensor([16, 16], pl.FP32)
            written, writer_id = pl.submit(self.writer, a, table{source_hint})
            relayed, relay_id = pl.submit(self.writer, a, spare, deps=[writer_id]{early})
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[relay_id])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (not (early_writer and early_relay)), attrs
    if early_writer and early_relay:
        assert "PIPE_S cache visibility" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("relay_edge", [False, True])
@pytest.mark.parametrize("writes_first", [False, True])
def test_cached_task_transitive_order_in_both_directions(relay_edge, writes_first):
    write = "written, writer_id = pl.submit(self.writer, a, table"
    read = "result, reader_id = pl.submit(self.reader, a, b, table, out"
    source, sink = (write, read) if writes_first else (read, write)
    source_id = "writer_id" if writes_first else "reader_id"
    deps = f"[{source_id}]" if relay_edge else "[]"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            {source})
            barrier = pl.system.task_dummy(deps={deps})
            {sink}, deps=[barrier])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is relay_edge, attrs
    if not relay_edge:
        obligation = (
            "GM publication before cached reader pickup"
            if writes_first
            else "cached reader completion before overwrite"
        )
        assert obligation in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize(
    ("mutation", "owned"),
    [
        ("", True),
        ("slots[0] = pl.system.task_invalid()", False),
        ("slots[0] = unrelated_id", False),
        ("slots[1] = pl.system.task_invalid()", True),
        ("slots[trips] = pl.system.task_invalid()", False),
    ],
)
def test_scoped_task_array_overwrite_kills_old_wait_evidence(mutation, owned):
    body = f"""
        slots = pl.array.create(2, pl.TASK_ID)
        with pl.manual_scope():
            written, writer_id = pl.submit(self.writer, a, table)
            slots[0] = writer_id
        with pl.manual_scope():
            unrelated_id = pl.system.task_dummy(deps=[])
            {mutation or "pass"}
            depends = slots[0]
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[depends])
    """
    attrs = _occurrence_result(body, check_codegen=owned)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is owned, attrs


@pytest.mark.parametrize("drop_wait", [False, True])
def test_cached_read_meets_task_id_bindings_at_branch_join(drop_wait):
    other = "pl.system.task_invalid()" if drop_wait else "writer_id"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            slots = pl.array.create(1, pl.TASK_ID)
            written, writer_id = pl.submit(self.writer, a, table)
            if use_writer:
                slots[0] = writer_id
            else:
                slots[0] = {other}
            depends = slots[0]
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[depends])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (not drop_wait), attrs


@pytest.mark.parametrize("trips", ["1", "2", "trips"], ids=["one", "finite", "symbolic"])
@pytest.mark.parametrize("backedge", [False, True], ids=["broken", "ordered"])
def test_cached_read_checks_first_recurring_and_skipped_loop_visits(trips, backedge):
    writer_deps = "[prior]" if backedge else "[]"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            seed = pl.system.task_invalid()
            for i, (prior,) in pl.range({trips}, init_values=(seed,)):
                written, writer_id = pl.submit(self.writer, a, table, deps={writer_deps})
                result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[writer_id])
                last = pl.yield_(reader_id)
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (backedge or trips == "1"), attrs


@pytest.mark.parametrize("skip", [False, True])
def test_cached_read_checks_producer_bypassed_before_loop_exit(skip):
    store = "if use_writer:\n                    slots[0] = writer_id" if skip else "slots[0] = writer_id"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            slots = pl.array.create(1, pl.TASK_ID)
            for i in pl.range(1):
                written, writer_id = pl.submit(self.writer, a, table)
                {store}
            depends = slots[0]
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[depends])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (not skip), attrs


def test_exit_reader_accepts_a_skipped_writer_when_no_write_occurred():
    attrs = _occurrence_result("""
        with pl.manual_scope():
            slots = pl.array.create(1, pl.TASK_ID)
            for i in pl.range(1):
                if use_writer:
                    written, writer_id = pl.submit(self.writer, a, table)
                    slots[0] = writer_id
            depends = slots[0]
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[depends])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR], attrs


@pytest.mark.parametrize("in_loop", [False, True])
def test_fresh_allocation_each_visit_removes_only_cross_visit_conflicts(in_loop):
    setup = "table_local = pl.create_tensor([16, 16], pl.FP32)"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            {setup if not in_loop else "pass"}
            for i in pl.range(2):
                {setup if in_loop else "pass"}
                written, writer_id = pl.submit(self.writer, a, table_local)
                result, reader_id = pl.submit(self.reader, a, b, table_local, out, deps=[writer_id])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is in_loop, attrs


@pytest.mark.parametrize(
    ("bounds", "owned"),
    [("0", True), ("1", False), ("-9223372036854775807, 9223372036854775805, 7", False)],
    ids=["zero", "one", "full-width-ceil"],
)
def test_writer_in_empty_loop_never_conflicts_with_exit_reader(bounds, owned):
    # The full-width ceil overflows in (span + step - 1) / step. It must
    # retain the writer, just as the regular one-visit loop does.
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            for i in pl.range({bounds}):
                written, writer_id = pl.submit(self.writer, a, table)
            result, reader_id = pl.submit(self.reader, a, b, table, out)
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is owned, attrs


@pytest.mark.parametrize("backedge", [False, True])
def test_exit_reader_uses_final_loop_carried_task_id(backedge):
    deps = "[prior]" if backedge else "[]"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            seed = pl.system.task_invalid()
            for i, (prior,) in pl.range(trips, init_values=(seed,)):
                written, writer_id = pl.submit(self.writer, a, table, deps={deps})
                last = pl.yield_(writer_id)
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[last])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is backedge, attrs


@pytest.mark.parametrize("other_arm", [False, True])
def test_synchronous_gm_writer_can_only_conflict_on_coexecuting_arm(other_arm):
    scalar_write = "pl.tensor.write(table, [0, 0], 1.0)"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            if use_writer:
                {scalar_write if not other_arm else "pass"}
                result, reader_id = pl.submit(self.reader, a, b, table, out)
            else:
                {scalar_write if other_arm else "pass"}
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is other_arm, attrs


def test_cached_read_meets_task_order_across_conflicting_callers():
    ordered = _placed_manual_submits("write-before-read")
    unordered = _placed_manual_submits("unordered-alias")
    other = unordered["main"]
    second = clone(other, name="other_main")
    placed = ir.Program(
        [ordered["writer"], ordered["reader"], ordered["main"], second], ordered.name, ordered.span
    )
    with _context(False):
        result = passes.realize_sync()(placed)
    attrs = result["reader"].attrs
    assert not attrs[PYPTO_AUTOSYNC_ATTR]
    assert "other_main" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


def test_authored_predecessor_needs_selected_runtime_cache_contract():
    attrs = _occurrence_result(
        """
        with pl.manual_scope():
            written, writer_id = pl.submit(self.writer, a, table)
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[writer_id])
        """,
        runtime=passes.RuntimeKind.HOST_BUILD_GRAPH,
    )
    assert not attrs[PYPTO_AUTOSYNC_ATTR]
    assert "earlier writer" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


def test_task_id_read_snapshots_the_slot_before_a_later_store():
    attrs = _occurrence_result("""
        with pl.manual_scope():
            slots = pl.array.create(1, pl.TASK_ID)
            written, writer_id = pl.submit(self.writer, a, table)
            slots[0] = writer_id
            saved = slots[0]
            slots[0] = pl.system.task_invalid()
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[saved])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR], attrs


@pytest.mark.parametrize("loop", ["range", "parallel"])
@pytest.mark.parametrize("carry", [False, True], ids=["outer-array", "array-iter-arg"])
def test_task_array_carries_prove_indexed_cross_visit_edges(loop, carry):
    iteration = f"i, (slot_ids,) in pl.{loop}(2, init_values=(slots,))" if carry else f"i in pl.{loop}(2)"
    array = "slot_ids" if carry else "slots"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            slots = pl.array.create(2, pl.TASK_ID)
            for {iteration}:
                previous = {array}[1 - i]
                written, writer_id = pl.submit(self.writer, a, table, deps=[previous])
                result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[writer_id])
                {"slot_ids[i] = reader_id" if carry else "pl.array.update_element(slots, i, reader_id)"}
                {"last = pl.yield_(slot_ids)" if carry else "pass"}
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (loop == "range"), attrs
    if loop == "parallel":
        assert (
            "no authored dependency from the earlier task occurrence" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        )


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("all-slots", True),
        ("whole-array", True),
        ("missing-slot", False),
        ("skipped-write", False),
        ("slot-collision", False),
        ("scalar-carry", False),
        ("nested-parallel", False),
        ("pre-loop-reader", True),
    ],
)
def test_parallel_task_array_collection_proves_overlapping_writer_order(mode, expected):
    if mode == "pre-loop-reader":
        body = """
        with pl.manual_scope():
            slots = pl.array.create(2, pl.TASK_ID)
            result, reader_id = pl.submit(self.reader, a, b, table, out)
            for i in pl.parallel(2):
                relay = pl.system.task_dummy(deps=[reader_id])
                pl.array.update_element(slots, i, relay)
            written, writer_id = pl.submit(self.writer, a, table, deps=[slots[0], slots[1]])
        """
    elif mode == "scalar-carry":
        body = """
        with pl.manual_scope():
            slots = pl.array.create(2, pl.TASK_ID)
            for i, (phase,) in pl.parallel(2, init_values=(0,)):
                if phase == 0:
                    result, reader_id = pl.submit(self.reader, a, b, table, out)
                    pl.array.update_element(slots, 0, reader_id)
                else:
                    unrelated = pl.system.task_dummy(deps=[])
                    pl.array.update_element(slots, 0, unrelated)
                _next = pl.yield_(phase + 1)
            written, writer_id = pl.submit(self.writer, a, table, deps=[slots[0]])
        """
    elif mode == "nested-parallel":
        body = """
        with pl.manual_scope():
            slots = pl.array.create(2, pl.TASK_ID)
            for i in pl.parallel(1):
                for j in pl.parallel(2):
                    if j == 0:
                        unrelated = pl.system.task_dummy(deps=[])
                        pl.array.update_element(slots, 0, unrelated)
                    else:
                        result, reader_id = pl.submit(self.reader, a, b, table, out)
                        pl.array.update_element(slots, 0, reader_id)
            written, writer_id = pl.submit(self.writer, a, table, deps=[slots[0]])
        """
    else:
        index = "0" if mode == "slot-collision" else "i"
        update = (
            f"if i == 0:\n                    pl.array.update_element(slots, {index}, reader_id)"
            if mode == "skipped-write"
            else f"pl.array.update_element(slots, {index}, reader_id)"
        )
        writer_deps = (
            "[slots]"
            if mode == "whole-array"
            else "[slots[0]]"
            if mode == "missing-slot"
            else "[slots[0], slots[1]]"
        )
        body = f"""
        with pl.manual_scope():
            slots = pl.array.create(2, pl.TASK_ID)
            for i in pl.parallel(2):
                result, reader_id = pl.submit(self.reader, a, b, table, out)
                {update}
            written, writer_id = pl.submit(self.writer, a, table, deps={writer_deps})
        """
    attrs = _occurrence_result(body)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is expected, attrs
    if not expected:
        if mode in ("scalar-carry", "nested-parallel"):
            assert "unsupported parallel task-ID array update" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        else:
            assert "cached reader completion before overwrite" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize(("rebind", "expected"), [(False, True), (True, False)])
def test_parallel_nested_loop_task_array_rebind_invalidates_parallel_write(rebind, expected):
    yielded = "empty_slots" if rebind else "carry"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            slots = pl.array.create(2, pl.TASK_ID)
            empty_slots = pl.array.create(2, pl.TASK_ID)
            for i in pl.parallel(1):
                result, reader_id = pl.submit(self.reader, a, b, table, out)
                pl.array.update_element(slots, 0, reader_id)
                for j, (carry,) in pl.range(2, init_values=(slots,)):
                    _touch = pl.system.task_dummy(deps=[])
                    _next = pl.yield_({yielded})
                _keep = pl.system.task_dummy(deps=[_next[0]])
            written, writer_id = pl.submit(self.writer, a, table, deps=[slots[0]])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is expected, attrs
    if not expected:
        assert "cached reader completion before overwrite" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("builtin", ["read", "tensor-write", "implicit-write"])
def test_automatic_scope_inventory_requires_a_known_builtin_effect(builtin):
    placed = _placed_manual_submits("fresh", manual=False, manual_op="read-only")
    if builtin != "read":
        main = placed["main"]
        operand = [main.params[2]] if builtin == "tensor-write" else []
        call = ir.Call(
            ir.Op("system.unqualified_effect"), operand, ir.ScalarType(ir.DataType.INT32), main.span
        )
        body = ir.RuntimeScopeStmt(
            manual=False,
            body=ir.SeqStmts([ir.EvalStmt(call, main.span), main.body], main.span),
            span=main.span,
        )
        placed = ir.Program(
            [placed["writer"], placed["reader"], clone(main, body=body)], placed.name, placed.span
        )
    with _context(False):
        result = passes.realize_sync()(placed)
    attrs = result["reader"].attrs
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (builtin == "read"), attrs
    if builtin != "read":
        assert (
            "unknown write reach from caller operation system.unqualified_effect"
            in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        )


@pytest.mark.parametrize(
    ("case", "direction", "status"),
    [
        ("write-before-read", "publication_before_pickup", "already_ordered"),
        ("write-after-read", "reader_completion_before_overwrite", "already_ordered"),
        ("unordered-alias", "publication_before_pickup", "proof_limitation"),
        ("fresh", "publication_before_pickup", "proved_disjoint"),
    ],
)
def test_cached_gm_inventory_uses_real_task_edges(case, direction, status):
    program = _placed_manual_submits(case)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
    ):
        before = passes.realize_sync()(program)
        rows = testing.audit_cached_gm_reads(program, {"reader", "absent"})
        after = passes.realize_sync()(program)
    ir.assert_structural_equal(before, after, enable_auto_mapping=True)
    sites = {r["id"]: r for r in rows if r["kind"] == "submission"}
    pairs = [r for r in rows if r["kind"] == "witness"]
    (sibling,) = [r for r in pairs if sites[r["writer"]]["callee"] == "writer"]
    assert (sibling["direction"], sibling["status"]) == (direction, status)
    assert bool(sibling["first_unproved_step"]) == (status == "proof_limitation")
    assert sibling["budget_limited"] == "false"
    assert any(r["direction"] == "same_dispatch" for r in pairs)
    assert any(r["kind"] == "incomplete" and r["reader"] == "absent" for r in rows)
    assert any(r.get("descriptor_byte_enclosure") == "[0,1024)" for r in rows)


def test_cached_gm_inventory_distinguishes_same_dispatch_and_repeated_visits():
    with passes.PassContext(
        [], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO, enable_pypto_autosync=True
    ):
        cube = _owner()
        single = testing.audit_cached_gm_reads(_program(cube, "same-root"), {cube.name})
        repeated = testing.audit_cached_gm_reads(
            _placed_manual_submits("unordered-alias", repeated=True), {"reader"}
        )
    (pair,) = [r for r in single if r["kind"] == "witness"]
    assert (pair["direction"], pair["storage"], pair["status"]) == (
        "same_dispatch",
        "shared",
        "unresolved_semantics",
    )
    (writer_id,) = [r["id"] for r in repeated if r.get("callee") == "writer"]
    assert {r["direction"] for r in repeated if r.get("writer") == writer_id} == {
        "publication_before_pickup",
        "reader_completion_before_overwrite",
    }


@pytest.mark.parametrize("blanket", [False, True])
def test_cached_gm_inventory_requires_uncontracted_entry(blanket):
    owner = _owner(vector=True)
    root = _caller(owner, "formals")
    if not blanket:
        root = clone(root, attrs={"gm_disjoint_pairs": [3, 2]})
    with (
        passes.PassContext(
            [],
            enable_buffer_ir=True,
            memory_planner=passes.MemoryPlanner.PYPTO,
            enable_pypto_autosync=True,
            autosync_disjoint_gm=blanket,
        ),
        pytest.raises(ValueError, match="uncontracted entry formals"),
    ):
        testing.audit_cached_gm_reads(ir.Program([owner, root], "Inventory", owner.span), {owner.name})


def test_qwen_metadata_overlap_value_reference():
    # Two valid pages and lengths. Different metadata values change the selected
    # physical page and the last live KV row even when every access is in bounds.
    pages = ((11, 12), (21, 22))

    def attention_probe(storage):
        page, length = struct.unpack_from("<ii", storage)
        return pages[page][length - 1]

    for byte_offset, expected in [(0, 21), (4, 12), (8, 11)]:
        storage = bytearray(struct.pack("<iii", 0, 1, 0))
        entry_snapshot = storage[:8]
        assert attention_probe(storage) == 11
        # The writer shares exactly four bytes of a real backing allocation,
        # or writes the adjacent word for the disjoint control.
        writer = memoryview(storage)[byte_offset : byte_offset + 4]
        struct.pack_into("<i", writer, 0, 2 if byte_offset == 4 else 1)
        assert attention_probe(storage) == expected
        assert attention_probe(entry_snapshot) == 11


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("control", ["tracked", "opt-out", "drop-dependency", "manual"])
def test_private_modifier_relay_orders_cached_reader_before_overwrite(control):
    scope = "manual_scope" if control == "manual" else "scope"
    relay_input = "pl.no_dep(out)" if control == "opt-out" else "out"
    deps = "[]" if control == "drop-dependency" else "[relay_id]"
    attrs = _occurrence_result(
        f"""
        with pl.{scope}():
            spare = pl.create_tensor([16, 16], pl.FP32)
            result, reader_id = pl.submit(self.reader, a, b, table, out)
            tmp, relay_id = pl.submit(self.writer, {relay_input}, spare)
            written, writer_id = pl.submit(self.writer, a, table, deps={deps})
    """,
        manual=False,
    )
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (control == "tracked"), attrs


@pytest.mark.parametrize("early_relay", [False, True])
def test_automatic_modifier_relay_preserves_pickup_strength(early_relay):
    attrs = _occurrence_result(
        f"""
        with pl.scope():
            spare = pl.create_tensor([16, 16], pl.FP32)
            written, writer_id = pl.submit(self.writer, a, table, allow_early_resolve=True)
            tmp, relay_id = pl.submit(
                self.writer, a, spare, deps=[writer_id], allow_early_resolve={early_relay}
            )
            result, reader_id = pl.submit(self.reader, spare, b, pl.no_dep(table), out)
    """,
        manual=False,
    )
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (not early_relay), attrs


@pytest.mark.parametrize("condition", ["use_writer", "visit == 0"])
def test_opposite_arms_across_zero_one_or_many_visits(condition):
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            for visit in pl.range(trips):
                if {condition}:
                    result, reader_id = pl.submit(self.reader, a, b, table, out)
                else:
                    written, writer_id = pl.submit(self.writer, a, table)
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (condition == "use_writer"), attrs


@pytest.mark.parametrize("drop_last", [False, True])
def test_skipped_or_repeated_reader_must_reach_last_join(drop_last):
    join = "[prior]" if drop_last else "[prior, reader_id]"
    attrs = _occurrence_result(f"""
        with pl.manual_scope():
            seed = pl.system.task_invalid()
            for i, (prior,) in pl.range(trips, init_values=(seed,)):
                if use_writer:
                    result, reader_id = pl.submit(self.reader, a, b, table, out)
                    joined = pl.system.task_dummy(deps={join})
                else:
                    joined = prior
                last = pl.yield_(joined)
            written, writer_id = pl.submit(self.writer, a, table, deps=[last])
    """)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (not drop_last), attrs


@pytest.mark.parametrize(
    ("stop", "before", "during", "early", "owned"),
    [
        (7, "writer_id", "invalid", False, True),
        (7, "invalid", "writer_id", False, False),
        (12, "invalid", "writer_id", False, True),
        (12, "writer_id", "invalid", False, False),
        (12, "invalid", "writer_id", True, False),
        ("trips", "invalid", "writer_id", False, False),
    ],
)
def test_parallel_task_array_carry_preserves_pickup(stop, before, during, early, owned):
    attrs = _occurrence_result(
        f"""
        with pl.manual_scope():
            slots = pl.array.create(1, pl.TASK_ID)
            invalid = pl.system.task_invalid()
            written, writer_id = pl.submit(self.writer, a, table, allow_early_resolve={early})
            slots[0] = {before}
            for i, (carry,) in pl.parallel(7, {stop}, 16, init_values=(slots,)):
                carry[i - 7] = {during}
                result_slots = pl.yield_(carry)
            result, reader_id = pl.submit(self.reader, a, b, table, out, deps=[result_slots[0]])
    """,
        check_codegen=owned,
    )
    assert attrs[PYPTO_AUTOSYNC_ATTR] is owned, attrs
    if early:
        assert "PIPE_S cache visibility" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("mode", ["all", "missing", "collision", "rebind", "skip", "compiler-collection"])
def test_parallel_task_array_carry_requires_each_reader(mode):
    slot = "0" if mode == "collision" else "i"
    yielded = "spare" if mode == "rebind" else "carry"
    update = f"carry[{slot}] = reader_id"
    if mode == "skip":
        update = (
            "if use_writer:\n                    waited = reader_id\n"
            "                else:\n                    waited = pl.system.task_invalid()\n"
            "                carry[i] = waited"
        )
    deps = "result_slots[0]" if mode == "missing" else "result_slots"
    attrs_arg = (
        ', attrs={"compiler_manual_dep_edges": [result_slots]}' if mode == "compiler-collection" else ""
    )
    attrs = _occurrence_result(
        f"""
        with pl.manual_scope():
            slots = pl.array.create(26, pl.TASK_ID)
            spare = pl.array.create(26, pl.TASK_ID)
            for i, (carry,) in pl.parallel(26, init_values=(slots,)):
                result, reader_id = pl.submit(self.reader, a, b, table, out)
                {update}
                result_slots = pl.yield_({yielded})
            written, writer_id = pl.submit(self.writer, a, table, deps=[{deps}]{attrs_arg})
    """,
        check_codegen=(mode == "all"),
    )
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (mode == "all"), attrs
    if mode == "compiler-collection":
        assert "compiler-derived task-ID collection" in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("last_column", [16, 15])
def test_parallel_carry_with_sequential_row_fills(last_column):
    attrs = _occurrence_result(
        f"""
        with pl.manual_scope():
            slots = pl.array.create(85, pl.TASK_ID)
            result, reader_id = pl.submit(self.reader, a, b, table, out)
            for row, (rows,) in pl.parallel(5, init_values=(slots,)):
                for col, (cells,) in pl.range({last_column + 1}, init_values=(rows,)):
                    cells[row * 17 + col] = reader_id
                    filled = pl.yield_(cells)
                joined = pl.yield_(filled)
            written, writer_id = pl.submit(self.writer, a, table, deps=[joined[84]])
    """,
        check_codegen=(last_column == 16),
    )
    assert attrs[PYPTO_AUTOSYNC_ATTR] is (last_column == 16), attrs


@pytest.mark.parametrize("write_first", [True, False])
def test_synchronous_private_initializer_must_precede_all_reader_pickups(write_first):
    initialize = """
        for index in pl.range(16):
            pl.tensor.write(private, [index, 0], 1.0)
    """
    read = """
        for visit in pl.range(2):
            with pl.manual_scope():
                result, reader_id = pl.submit(self.reader, a, b, private, out)
    """
    first, second = (initialize, read) if write_first else (read, initialize)
    attrs = _occurrence_result("        private = pl.create_tensor([16, 16], pl.FP32)\n" + first + second)
    assert attrs[PYPTO_AUTOSYNC_ATTR] is write_first, attrs
