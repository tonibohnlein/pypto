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
from pypto.ir.pass_manager import PassManager

from .sync_matmul_cases import staged_fixture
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


def _caller(cube, storage):
    span = cube.span
    a, b, out, table = [ir.Var(param.name_hint, param.type, span) for param in cube.params]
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
    launch = ir.Call(ir.GlobalVar(cube.name), [a, b, out, table], out.type, span)
    body.extend([ir.AssignStmt(result, launch, span), ir.ReturnStmt([result], span)])
    return ir.Function(
        "main", params, cube.return_types, ir.SeqStmts(body, span), span, ir.FunctionType.Orchestration
    )


def _program(cube, storage):
    return ir.Program([cube, _caller(cube, storage)], "CachedRead", cube.span)


def _context(disjoint):
    return passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=disjoint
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
    with _context(True), pytest.raises(ValueError, match="invocation-wide read-only alias evidence"):
        lower(_program(logical_cube, "same-root"))


def _dsl_program(vector, caller):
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
    if caller is not None:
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
