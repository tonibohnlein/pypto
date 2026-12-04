# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ordinary ownership depends on the launch's aliases for cached scalar reads."""

from textwrap import indent

import pytest
from pypto import ir, passes
from pypto import language as pl
from pypto._function_attrs import (
    AUTOSYNC_FALLBACK_REASON_ATTR,
    AUTOSYNC_WHOLE_MODULE_ATTR,
    PYPTO_AUTOSYNC_ATTR,
)
from pypto.ir.compile import compile as compile_ir
from pypto.ir.pass_manager import PassManager

from .sync_matmul_cases import staged_fixture
from .test_autosync_switch import clone
from .test_scalar_tile_buffer_bridge import calls
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _owner(vector=False):
    original = vec_fixture() if vector else staged_fixture(count=2, stages=1)
    assert isinstance(original.body, ir.SeqStmts)
    span = original.span
    fp = ir.DataType.FP32
    table = ir.Var("table", original.params[-1].type, span)
    scalar = ir.Var("loaded_scalar", ir.ScalarType(fp), span)
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    point = ir.MakeTuple([zero, zero], span)
    read = ir.Call(ir.get_op("buffer.gm_read"), [table, point], scalar.type, span)
    *work, store, result = original.body.stmts
    # The loaded scalar is used by local control. The conditional write tests
    # the same storage exclusion as an unconditional write at invocation scope.
    condition = ir.Gt(scalar, ir.ConstFloat(0.0, fp, span), ir.DataType.BOOL, span)
    body = ir.SeqStmts(
        [ir.AssignStmt(scalar, read, span), *work, ir.IfStmt(condition, store, None, [], span), result],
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
def test_cached_read_refuses_aliased_or_unproved_storage(vector, storage, disjoint):
    cube = _owner(vector)
    with _context(disjoint), pytest.raises(ValueError, match="invocation-wide read-only alias evidence"):
        passes.realize_sync(require_whole_module=True)(_program(cube, storage))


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
        other = ir.YieldStmt([table if alias else fresh], span)
        statements.append(
            ir.IfStmt(
                condition,
                ir.YieldStmt([output], span),
                ir.SeqStmts([create, other], span),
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
            ir.IfStmt(condition, ir.AssignStmt(pair, fresh, span), None, [], span),
        ]
    else:
        alternate = ir.YieldStmt([aliased], span)
        if case == "fresh-join":
            other = ir.Var("other_allocation", table.type, span)
            alternate = ir.SeqStmts(
                [
                    ir.AssignStmt(other, create.value, span),
                    ir.YieldStmt([ir.MakeTuple([other, table], span)], span),
                ],
                span,
            )
        definitions = [ir.IfStmt(condition, ir.YieldStmt([fresh], span), alternate, [pair], span)]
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
        guard = ir.IfStmt(wrapper.params[-1], ir.EvalStmt(invoke, span), None, [], span)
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
    def main(self, a: {source}, b: {source}, table: pl.InOut[{tensor}], out: pl.InOut[{tensor}]) -> {tensor}:
        result = self.chip(a, b, table, {out}, worker=0)
        return result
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
    def main(self, a: {source}, b: {source}, table: pl.InOut[{tensor}], out: pl.InOut[{tensor}]) -> {tensor}:
        result = self.kernel(a, b, table, {out})
        return result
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


def _placed_manual_submits(case, *, manual=True, wrong_direction=False):
    tensor = "pl.Tensor[[16, 16], pl.FP32]"
    setup = "spare = pl.create_tensor([16, 16], pl.FP32)" if case == "fresh" else ""
    target = {"fresh": "spare", "unknown": "other", "write-opt-out": "pl.no_dep(table)"}.get(case, "table")
    table = "pl.no_dep(table)" if case == "read-opt-out" else "table"
    scope = "manual_scope" if manual else "scope"
    writer_type = tensor if wrong_direction else f"pl.InOut[{tensor}]"
    writer_after = case == "write-after-read"
    read_deps = "[write_id]" if case == "write-before-read" else "[]"
    write_deps = "[read_id]" if writer_after else "[]"
    writer = f"written, write_id = pl.submit(self.writer, a, {target}, deps={write_deps})"
    reader = f"result, read_id = pl.submit(self.reader, a, b, {table}, out, deps={read_deps})"
    submits = indent("\n".join([reader, writer] if writer_after else [writer, reader]), " " * 12)
    source = pl.parse_program(f"""
@pl.program
class ManualCachedRead:
    @pl.function(type=pl.FunctionType.AIV)
    def writer(self, a: {tensor}, target: {writer_type}) -> {tensor}:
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

    @pl.function(type=pl.FunctionType.Orchestration, auto_scope={manual})
    def main(
        self, a: {tensor}, b: {tensor}, table: pl.InOut[{tensor}], other: pl.InOut[{tensor}]
    ) -> {tensor}:
        out = pl.create_tensor([16, 16], pl.FP32)
        {setup}
        with pl.{scope}():
{submits}
        return result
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


@pytest.mark.parametrize(
    ("manual", "wrong_direction", "case", "owned"),
    [
        (False, False, "unordered-alias", True),
        (False, False, "read-opt-out", False),
        (False, False, "write-opt-out", False),
        (False, True, "unordered-alias", False),
        (True, True, "unordered-alias", False),
    ],
)
def test_cached_read_lifetime_uses_actual_writes_and_tracking(manual, wrong_direction, case, owned):
    placed = _placed_manual_submits(case, manual=manual, wrong_direction=wrong_direction)
    if wrong_direction:
        # The default pipeline repairs the source declaration. Bypass that
        # normalization to exercise the standalone placed-IR entry point
        # with an actual Buffer store and missing runtime write tracking.
        writer = placed["writer"]
        assert writer.param_directions[-1] is ir.ParamDirection.Out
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
