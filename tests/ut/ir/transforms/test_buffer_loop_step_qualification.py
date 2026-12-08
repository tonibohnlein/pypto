# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Buffer loop admission must prove positivity in the original scalar width."""

import pytest
from pypto import DataType, ir, passes
from pypto import language as pl
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import codegen

from tests.ut.ir.transforms.test_select_buffer_ir_functions import _control_flow_program, _kernel, _lower

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _step_case(kind, span, buffer):
    def literal(value, dtype=DataType.INDEX):
        return ir.ConstInt(value, dtype, span)

    name = "buffer.get_block_num" if buffer else "tile.get_block_num"
    query = ir.Call(ir.get_op(name), [], ir.ScalarType(DataType.INDEX), span)
    count = ir.Var("native_launch_count", ir.ScalarType(DataType.INDEX), span)
    definitions = [ir.AssignStmt(count, query, span)]
    if kind == "launch":
        return definitions, count
    if kind == "aliases":
        first = ir.Var("launch_count", ir.ScalarType(DataType.INDEX), span)
        second = ir.Var("launch_stride", first.type, span)
        return [*definitions, ir.AssignStmt(first, count, span), ir.AssignStmt(second, first, span)], second
    if kind == "constant":
        return definitions, ir.Neg(literal(-2), DataType.INDEX, span)
    if kind == "constant_narrow_wrap":
        return definitions, ir.Cast(literal(128), DataType.INT8, span)
    if kind == "unproved_dynamic_add":
        return definitions, ir.Add(count, literal(1), DataType.INDEX, span)
    parity = ir.FloorMod(count, literal(2), DataType.INDEX, span)
    narrowed = ir.Cast(parity, DataType.INT32, span)
    # Mathematical bounds are [INT32_MAX, INT32_MAX+1], but the original
    # i32 addition is negative on an odd launch count. A later cast to INDEX
    # does not undo that wrap, nor does a positive final expression prove that
    # all preceding operations satisfied the admitted arithmetic contract.
    wrapped = ir.Add(narrowed, literal(2**31 - 1, DataType.INT32), DataType.INT32, span)
    if kind == "narrow_add_wrap":
        return definitions, wrapped
    if kind == "wrap_then_widen":
        return definitions, ir.Cast(wrapped, DataType.INDEX, span)
    if kind == "intermediate_wrap":
        positive = ir.Add(
            ir.Mul(wrapped, literal(0, DataType.INT32), DataType.INT32, span),
            literal(1, DataType.INT32),
            DataType.INT32,
            span,
        )
        return definitions, positive
    raise AssertionError(kind)


def _replace_step(program, kind, buffer):
    class ReplaceStep(ir.IRMutator):
        def visit_for_stmt(self, op):
            definitions, step = _step_case(kind, op.span, buffer)
            loop = ir.ForStmt(
                op.loop_var, op.start, op.stop, step, op.iter_args, op.body, op.return_vars, op.span
            )
            return ir.SeqStmts([*definitions, loop], op.span) if definitions else loop

    return ReplaceStep().visit_program(program)


@pytest.mark.parametrize(
    "kind,accepted",
    [
        ("launch", True),
        ("aliases", True),
        ("constant", True),
        ("constant_narrow_wrap", False),
        ("unproved_dynamic_add", False),
        ("narrow_add_wrap", False),
        ("wrap_then_widen", False),
        ("intermediate_wrap", False),
    ],
)
def test_selection_and_emission_share_machine_step_qualification(kind, accepted):
    # Inject at the actual selection boundary: earlier constant folding must
    # not hide an unsafe intermediate or turn this into a Simplify-only test.
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        manager = PassManager(OptimizationStrategy.Default)
        boundary = manager.get_pass_names().index("SelectBufferIRFunctions")
        program = _control_flow_program("for")
        for transform in manager.passes[:boundary]:
            program = transform(program)
        program = _replace_step(program, kind, False)
        selected = passes.select_buffer_ir_functions()(program)
        assert _kernel(selected).attrs["buffer_ir_selected"] is accepted

        # Also exercise the independent Buffer emitter entry point; selection
        # alone cannot protect callers supplying Buffer IR directly.
        placed = _lower(_control_flow_program("for"), passes.MemoryPlanner.PYPTO)
        placed = _replace_step(placed, kind, True)
        if accepted:
            assert "scf.for" in codegen.PTOCodegen().generate(placed, emit_tile_addr=True)
        else:
            with pytest.raises(ValueError, match="requires a provably positive for-loop step"):
                codegen.PTOCodegen().generate(placed, emit_tile_addr=True)


@pytest.mark.parametrize("caller,accepted", [("same", True), ("unrelated", False), ("second", False)])
def test_effective_spmd_launch_proves_only_its_stride(caller, accepted):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        manager = PassManager(OptimizationStrategy.Default)
        boundary = manager.get_pass_names().index("SelectBufferIRFunctions")
        program = _control_flow_program("for", step="step")
        for transform in manager.passes[:boundary]:
            program = transform(program)
        kernel = _kernel(program)
        span = kernel.span

        def formals(prefix):
            return [ir.Var(f"{prefix}{i}", p.type, span) for i, p in enumerate(kernel.params)]

        def call(name, arguments, attrs=None):
            result_type = ir.TupleType(kernel.return_types)
            return ir.EvalStmt(
                ir.Call(ir.GlobalVar(name), arguments, {}, attrs or {}, result_type, span), span
            )

        worker_args = formals("wrapper_arg")
        wrapper = ir.Function(
            "launch",
            worker_args,
            kernel.return_types,
            call("kernel", worker_args),
            span,
            ir.FunctionType.Spmd,
        )
        outer_args = formals("outer_arg")
        count_type = ir.ScalarType(DataType.INT32)
        count = ir.Var("count", count_type, span)
        get_capacity = ir.Call(ir.get_op("system.available_cluster_count"), [], count_type, span)
        count_assignment = ir.AssignStmt(count, get_capacity, span)
        stride_index = next(i for i, param in enumerate(kernel.params) if param.name_hint.startswith("step"))
        other_index = next(i for i, param in enumerate(kernel.params) if param.name_hint.startswith("count"))
        # Another positive scalar reaches the kernel but does not supply any step.
        invocation_args: list[ir.Expr] = list(outer_args)
        invocation_args[other_index] = ir.ConstInt(4, DataType.INT64, span)
        invocation_args[stride_index] = (
            ir.Cast(count, DataType.INT64, span)
            if caller != "unrelated"
            else ir.Cast(get_capacity, DataType.INT64, span)
        )
        # Share the same typed SSA value between sizing and forwarding.
        launch_size = ir.Var("launch_size", invocation_args[stride_index].type, span)
        statements: list[ir.Stmt] = [
            count_assignment,
            ir.AssignStmt(launch_size, ir.Cast(count, DataType.INT64, span), span),
        ]
        if caller != "unrelated":
            invocation_args[stride_index] = launch_size
        statements.append(call("launch", invocation_args, {"core_num": launch_size}))
        if caller == "second":
            statements.append(call("launch", outer_args, {"core_num": launch_size}))
        outer = ir.Function(
            "main", outer_args, [], ir.SeqStmts(statements, span), span, ir.FunctionType.Orchestration
        )
        selected = passes.select_buffer_ir_functions()(
            ir.Program([kernel, wrapper, outer], "CallerStep", span)
        )
    actual = _kernel(selected)
    assert actual.attrs["buffer_ir_selected"] is accepted
    assert actual.attrs.get("buffer_positive_step_parameters", []) == ([stride_index] if accepted else [])


def test_positive_buffer_step_parameter_survives_text_round_trip():
    source = """
@pl.program
class Step:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, step: pl.Scalar[pl.INT64]):
        pl._dump.buffer_ir()
        pl.func_attr({"buffer_positive_step_parameters": [0]})
        for i in pl.range(0, 16, step):
            pass
        return
"""
    original = pl.parse_program(source)
    restored = pl.parse_program(original.as_python(format=False))
    ir.assert_structural_equal(restored, original, enable_auto_mapping=True)
    assert restored.get_function("kernel").attrs["buffer_positive_step_parameters"] == [0]

    pto = codegen.PTOCodegen().generate(restored, emit_tile_addr=True, emit_source_loc=False)
    assert "scf.for" in pto

    # The emitter still needs a recorded positive formal for this dynamic step.
    unproved = pl.parse_program(source.replace('pl.func_attr({"buffer_positive_step_parameters": [0]})', ""))
    with pytest.raises(ValueError, match="requires a provably positive for-loop step"):
        codegen.PTOCodegen().generate(unproved, emit_tile_addr=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
