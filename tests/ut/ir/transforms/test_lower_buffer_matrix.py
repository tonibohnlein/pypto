# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Cube tiles cross the Buffer boundary as explicit Mat/Left/Right/Acc storage and writes."""

import re
from collections import Counter
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from buffer_pipeline_utils import buffer_recipe_pipeline
from pypto import DataType, ir, passes, testing
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.debug import torch_codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.diagnostics import InvalidOperationError
from pypto.pypto_core import codegen

from .buffer_test_utils import statements
from .test_conservative_sync_storage import _compile_matrix_fixture, _replay_matrix_commands
from .test_slot_sync_import import matrix_insert_fixture

_PLANNERS = (passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS)
_BACKENDS = [BackendType.Ascend910, BackendType.Ascend950]
pytestmark = pytest.mark.usefixtures("ascend_backend")


def _lower(program: ir.Program, planner: passes.MemoryPlanner) -> ir.Program:
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=True):
        lowered = buffer_recipe_pipeline().run(program)
    restored = ir.deserialize(ir.serialize(lowered))
    assert isinstance(restored, ir.Program)
    ir.assert_structural_equal(lowered, restored, enable_auto_mapping=True)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.BufferIR)
    assert passes.PropertyVerifierRegistry.verify(properties, restored) == []
    return restored


def _call_names(program: ir.Program) -> Counter[str]:
    names: Counter[str] = Counter()
    for statement in statements(program):
        expr = statement.value if isinstance(statement, ir.AssignStmt) else getattr(statement, "expr", None)
        if isinstance(expr, ir.Call):
            names[expr.op.name] += 1
    return names


def _allocations(program: ir.Program) -> list[tuple[ir.BufferType, ir.Call]]:
    """(descriptor, allocation call) for every buffer.alloc, in source order."""
    result = []
    for statement in statements(program):
        if isinstance(statement, ir.AssignStmt) and isinstance(statement.value, ir.Call):
            if statement.value.op.name == ir.get_op("buffer.alloc").name:
                assert isinstance(statement.var.type, ir.BufferType)
                result.append((statement.var.type, statement.value))
    return result


def _compile_native(tmp_path: Path, program: ir.Program, backend: BackendType, addressed: bool) -> str:
    # PTOCodegen accepts device functions only; pl.at outlining leaves an orchestration parent.
    device = [function for function in program.functions.values() if ir.is_incore_type(function.func_type)]
    program = ir.Program(device, program.name, program.span)
    text = codegen.PTOCodegen().generate(program, emit_tile_addr=False, emit_source_loc=False)
    text = text if isinstance(text, str) else "".join(text.values())
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    source, output = tmp_path / "matrix.pto", tmp_path / "matrix.cpp"
    source.write_text(text)
    arch = "a2" if backend == BackendType.Ascend910 else "a5"
    _run_ptoas(
        str(source), str(output), [f"--pto-arch={arch}", f"--pto-level={'level3' if addressed else 'level2'}"]
    )
    return text


def _explicit_matmul(operand: str, accumulator: str) -> ir.Program:
    return pl.parse_program(f"""
@pl.program
class ExplicitMatmul:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[64, 64], pl.{operand}], b: pl.Tensor[[64, 64], pl.{operand}],
               c: pl.Out[pl.Tensor[[64, 64], pl.{accumulator}]]) -> pl.Tensor[[64, 64], pl.{accumulator}]:
        a_mat = pl.load(a, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat)
        b_mat = pl.load(b, [0, 0], [64, 64], target_memory=pl.MemorySpace.Mat)
        a_left = pl.move(a_mat, target_memory=pl.MemorySpace.Left)
        b_right = pl.move(b_mat, target_memory=pl.MemorySpace.Right)
        product = pl.matmul(a_left, b_right)
        total = pl.matmul_acc(product, a_left, b_right)
        result = pl.store(total, [0, 0], c)
        return result
""")


@pytest.mark.parametrize("size,operand", [(448, "FP32"), (320, "FP32"), (512, "BF16")])
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_single_c_mn_grid_keeps_accumulator_declarations_local(
    tmp_path: Path, size: int, operand: str, enable_buffer_ir: bool
) -> None:
    # These three geometries fit with a single, sequentially drained L0C tile.
    # Prologue declarations incorrectly extend the independent stage lifetimes
    # across the loop backedge and make native PTOAS request 160--256 KiB.
    program = pl.parse_program(f"""
@pl.program
class SingleCGrid:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[{size}, 64], pl.{operand}],
               b: pl.Tensor[[64, {size}], pl.{operand}],
               out: pl.Out[pl.Tensor[[{size}, {size}], pl.FP32]]
    ) -> pl.Tensor[[{size}, {size}], pl.FP32]:
        lhs = pl.load(a, [0, 0], [{size}, 64], target_memory=pl.MemorySpace.Mat)
        rhs = pl.load(b, [0, 0], [64, {size}], target_memory=pl.MemorySpace.Mat)
        return pl.store(pl.matmul(lhs, rhs), [0, 0], out)
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS, enable_buffer_ir=enable_buffer_ir):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
    if enable_buffer_ir:
        kernel = lowered.get_function("kernel")
        assert kernel is not None and isinstance(kernel.body, ir.SeqStmts)
        # Loop-local MAD destinations must be declared in their loop. Unrolled
        # boundary MADs legitimately keep function-scope declarations.
        loops = [stmt for stmt in statements(lowered) if isinstance(stmt, ir.ForStmt)]
        assert loops
        for loop in loops:
            assert isinstance(loop.body.stmts, ir.SeqStmts)
            local_accumulators = {
                stmt.var.name_hint
                for stmt in loop.body.stmts
                if isinstance(stmt, ir.AssignStmt)
                and isinstance(stmt.var.type, ir.BufferType)
                and stmt.var.type.memory_space == ir.MemorySpace.Acc
            }
            for stmt in loop.body.stmts:
                if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call):
                    if stmt.expr.op.name == ir.get_op("buffer.matmul").name:
                        destination = stmt.expr.args[-1]
                        assert isinstance(destination, ir.Var)
                        assert destination.name_hint in local_accumulators
        assert any(d.memory_space == ir.MemorySpace.Acc for d, _ in _allocations(lowered))
    _compile_native(tmp_path, lowered, BackendType.Ascend910, addressed=False)


@pytest.mark.parametrize(
    "ascend_backend",
    [
        BackendType.Ascend910,
        pytest.param(
            BackendType.Ascend950,
            marks=pytest.mark.xfail(
                strict=True,
                raises=RuntimeError,
                reason="Pre-existing PTOAS A5 packing: a 64-KiB Left buffer followed by two 32-KiB buffers",
            ),
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_ptoas_chained_matmul_retains_native_compilation(
    tmp_path: Path, ascend_backend: BackendType, enable_buffer_ir: bool
) -> None:
    # This is the original system-test geometry, not an allocator workaround.
    # Forcing PTOAS to single-C made its native greedy allocator request 96 KiB
    # of Left storage against 64 KiB on A2/A3. Preserve its pre-policy chooser
    # behavior and compile the complete, unchanged chain through both IR routes.
    # A5 already fails on the pre-policy base: its native whole-buffer reuse
    # cannot subdivide the dead producer buffer for the two consumer buffers.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[256, 256], pl.BF16],
            b: pl.Tensor[[256, 256], pl.BF16],
            e: pl.Tensor[[256, 64], pl.BF16],
            out: pl.Out[pl.Tensor[[256, 64], pl.FP32]],
        ) -> pl.Tensor[[256, 64], pl.FP32]:
            tile_a = pl.load(a, [0, 0], [256, 256], target_memory=pl.MemorySpace.Mat)
            tile_b = pl.load(b, [0, 0], [256, 256], target_memory=pl.MemorySpace.Mat)
            c = pl.matmul(tile_a, tile_b, out_dtype=pl.FP32)
            cb = pl.cast(c, pl.BF16, mode="rint")
            tile_e = pl.load(e, [0, 0], [256, 64], target_memory=pl.MemorySpace.Mat)
            d = pl.matmul(cb, tile_e, out_dtype=pl.FP32)
            out = pl.store(d, [0, 0], out)
            return out

    try:
        with passes.PassContext(
            [], memory_planner=passes.MemoryPlanner.PTOAS, enable_buffer_ir=enable_buffer_ir
        ):
            lowered = PassManager(OptimizationStrategy.Default).run_passes(Before)
        _compile_native(tmp_path, lowered, ascend_backend, addressed=False)
    except RuntimeError as error:
        if ascend_backend == BackendType.Ascend950:
            # Only this diagnosed native overflow is an expected failure; a
            # different backend error must fail, and native success must XPASS.
            assert "left overflow, requires 786432 bits while 524288 bits available" in str(error)
        raise


@pytest.mark.parametrize("ascend_backend", _BACKENDS, indirect=True)
@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize(
    "operand,accumulator", [("FP16", "FP32"), ("BF16", "FP32"), ("FP32", "FP32"), ("INT8", "INT32")]
)
def test_cube_pipeline_lowers_to_explicit_matrix_storage_and_writes(
    tmp_path: Path, ascend_backend: BackendType, planner: passes.MemoryPlanner, operand: str, accumulator: str
) -> None:
    lowered = _lower(_explicit_matmul(operand, accumulator), planner)
    names = _call_names(lowered)
    assert names["buffer.load"] == 2 and names["buffer.copy"] == 2 and names["buffer.store"] == 1
    assert names["buffer.matmul"] == 1 and names["buffer.matmul_acc"] == 1
    assert not any(name.startswith("tile.") for name in names)
    spaces = Counter(descriptor.memory_space for descriptor, _ in _allocations(lowered))
    assert spaces == Counter(
        {ir.MemorySpace.Mat: 2, ir.MemorySpace.Left: 1, ir.MemorySpace.Right: 1, ir.MemorySpace.Acc: 1}
    )
    addressed = planner != passes.MemoryPlanner.PTOAS
    assert all((len(call.args) == 2) == addressed for _, call in _allocations(lowered))
    text = _compile_native(tmp_path, lowered, ascend_backend, addressed)
    assert text.count("pto.tmatmul ins(") == 1 and text.count("pto.tmatmul.acc ins(") == 1
    assert text.count("pto.tmov ins(") == 2 and "loc=acc" in text and "fractal=1024" in text


def _conditional_accumulation(init_cond: str) -> ir.Program:
    return pl.parse_program(f"""
@pl.program
class ConditionalAccumulation:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, lhs: pl.Tensor[[16, 64], pl.FP32], rhs: pl.Tensor[[64, 16], pl.FP32],
               output: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        acc: pl.Tile[[16, 16], pl.FP32, pl.MemorySpace.Acc] = pl.tile.create(
            [16, 16], pl.FP32, target_memory=pl.MemorySpace.Acc)
        for k0 in pl.range(0, 64, 16):
            a: pl.Tile[[16, 16], pl.FP32] = pl.load(lhs, [0, k0], [16, 16], target_memory=pl.MemorySpace.Mat)
            b: pl.Tile[[16, 16], pl.FP32] = pl.load(rhs, [k0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
            acc = pl.matmul_acc(acc, a, b, init_cond={init_cond})
        return pl.store(acc, [0, 0], output)
""")


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize(
    "init_cond,initializing,accumulating,branches",
    [("True", 1, 0, 0), ("False", 0, 1, 0), ("(k0 == 0)", 1, 1, 1)],
)
def test_init_cond_selects_explicit_initializing_and_accumulating_writes(
    tmp_path: Path,
    planner: passes.MemoryPlanner,
    init_cond: str,
    initializing: int,
    accumulating: int,
    branches: int,
) -> None:
    lowered = _lower(_conditional_accumulation(init_cond), planner)
    if planner == passes.MemoryPlanner.PTOAS:
        kernel = lowered.get_function("kernel")
        assert kernel is not None and isinstance(kernel.body, ir.SeqStmts)
        # The seed, carry and final store share storage across region boundaries.
        # Unlike local temporaries, this declaration must continue to dominate
        # the loop and both arms of a runtime initialization predicate.
        assert (
            sum(
                isinstance(stmt, ir.AssignStmt)
                and isinstance(stmt.var.type, ir.BufferType)
                and stmt.var.type.memory_space == ir.MemorySpace.Acc
                for stmt in kernel.body.stmts
            )
            == 1
        )
    names = _call_names(lowered)
    assert (names["buffer.matmul"], names["buffer.matmul_acc"]) == (initializing, accumulating)
    conditionals = [statement for statement in statements(lowered) if isinstance(statement, ir.IfStmt)]
    assert len(conditionals) == branches
    for branch in conditionals:
        assert branch.has_else() and not branch.return_vars
    text = _compile_native(tmp_path, lowered, BackendType.Ascend910, planner != passes.MemoryPlanner.PTOAS)
    assert text.count("scf.if") == branches


def _wider_accumulator(init_cond: str, valid_columns: int = 24) -> ir.Program:
    return pl.parse_program(f"""
@pl.program
class WiderAccumulator:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, lhs: pl.Tensor[[16, 16], pl.FP16], seed: pl.Tensor[[16, 32], pl.FP16],
               partial: pl.Tensor[[16, 32], pl.FP16], flag: pl.Scalar[pl.INDEX],
               output: pl.Out[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
        lhs_mat: pl.Tile[[16, 16], pl.FP16, pl.MemorySpace.Mat] = pl.load(
            lhs, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
        seed_mat: pl.Tile[[16, 32], pl.FP16, pl.MemorySpace.Mat] = pl.load(
            seed, [0, 0], [16, 32], target_memory=pl.MemorySpace.Mat)
        partial_mat: pl.Tile[
            [16, 32], pl.FP16, pl.MemorySpace.Mat, pl.TileView(valid_shape=[16, {valid_columns}])
        ] = pl.load(partial, [0, 0], [16, 32], valid_shape=[16, {valid_columns}],
                    target_memory=pl.MemorySpace.Mat)
        lhs_left = pl.move(lhs_mat, target_memory=pl.MemorySpace.Left)
        seed_right = pl.move(seed_mat, target_memory=pl.MemorySpace.Right)
        partial_right = pl.move(partial_mat, target_memory=pl.MemorySpace.Right)
        acc = pl.matmul(lhs_left, seed_right)
        result = pl.matmul_acc(acc, lhs_left, partial_right{init_cond})
        return pl.store(result, [0, 0], output)
""")


@pytest.mark.parametrize("ascend_backend", _BACKENDS, indirect=True)
@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize(
    "init_cond,initializing,accumulating",
    [("", 1, 1), (", init_cond=True", 2, 0), (", init_cond=False", 1, 1), (", init_cond=(flag == 0)", 2, 1)],
)
def test_wider_accumulator_is_written_through_a_product_shaped_view(
    tmp_path: Path,
    ascend_backend: BackendType,
    planner: passes.MemoryPlanner,
    init_cond: str,
    initializing: int,
    accumulating: int,
) -> None:
    # Accumulator valid [16, 32], product [16, 24]: legal for tile.matmul_acc in
    # every form. PTOAS requires tmatmul[.acc] destinations to match the
    # product, so the write goes through a same-storage [16, 24] view.
    lowered = _lower(_wider_accumulator(init_cond), planner)
    names = _call_names(lowered)
    assert (names["buffer.matmul"], names["buffer.matmul_acc"]) == (initializing, accumulating)
    addressed = planner != passes.MemoryPlanner.PTOAS
    accumulators = [(d, call) for d, call in _allocations(lowered) if d.memory_space == ir.MemorySpace.Acc]
    assert sorted(list(d.valid_shape) for d, _ in accumulators) == (
        [[16, 24], [16, 32]] if addressed else [[16, 32]]
    )
    if addressed:
        assert len({str(call.args[1]) for _, call in accumulators}) == 1
    assert names["buffer.reshape"] == (0 if addressed else 1)
    text = _compile_native(tmp_path, lowered, ascend_backend, addressed)
    for line in text.splitlines():
        if "pto.tmatmul" in line:
            inputs, output = line.split("outs(", 1)
            # Every native destination matches its product: rhs is the last input.
            assert re.findall(r"v_col=(\d+)", inputs)[-1] == re.findall(r"v_col=(\d+)", output)[0], line


@pl.program
class AutoTiledMatmul:
    @pl.function
    def kernel(
        self,
        a: pl.Tensor[[128, 512], pl.BF16],
        b: pl.Tensor[[512, 128], pl.BF16],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="tiled"):
            out[:, :] = pl.matmul(a[:, :], b[:, :], out_dtype=pl.FP32)
        return out


@pytest.mark.parametrize("ascend_backend", _BACKENDS, indirect=True)
@pytest.mark.parametrize("planner", _PLANNERS)
def test_auto_tiled_matmul_extracts_l0_windows_from_mat(
    tmp_path: Path, ascend_backend: BackendType, planner: passes.MemoryPlanner
) -> None:
    lowered = _lower(AutoTiledMatmul, planner)
    names = _call_names(lowered)
    assert names["buffer.extract"] >= 2 and names["buffer.matmul"] + names["buffer.matmul_acc"] >= 2
    text = _compile_native(tmp_path, lowered, ascend_backend, planner != passes.MemoryPlanner.PTOAS)
    assert "pto.textract ins(" in text


@pl.program
class TransposedOperand:
    @pl.function
    def kernel(
        self,
        q: pl.Tensor[[16, 128], pl.BF16],
        k: pl.Tensor[[128, 128], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 128], pl.FP32]],
    ) -> pl.Tensor[[16, 128], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="qk"):
            out[:, :] = pl.matmul(q[:, :], k[:, :], b_trans=True, out_dtype=pl.FP32)
        return out


@pytest.mark.parametrize("planner", _PLANNERS)
def test_transposed_operand_relabels_its_mat_window_without_a_copy(
    tmp_path: Path, planner: passes.MemoryPlanner
) -> None:
    lowered = _lower(TransposedOperand, planner)
    addressed = planner != passes.MemoryPlanner.PTOAS
    mats = [(d, call) for d, call in _allocations(lowered) if d.memory_space == ir.MemorySpace.Mat]
    names = _call_names(lowered)
    if addressed:
        # The planner placed both descriptors: one allocation each, same address.
        address_args = [call.args[1] for _, call in mats]
        assert all(isinstance(arg, ir.ConstInt) for arg in address_args)
        addresses = {arg.value for arg in address_args if isinstance(arg, ir.ConstInt)}
        layouts = {(d.blayout, d.slayout) for d, _ in mats}
        assert len(mats) == 3 and len(layouts) == 2 and names["buffer.reshape"] == 0
        assert len(addresses) == 2
    else:
        assert len(mats) == 2 and names["buffer.reshape"] == 1
    text = _compile_native(tmp_path, lowered, BackendType.Ascend910, addressed)
    assert text.count("pto.treshape") == (0 if addressed else 1)


def test_fixpipe_quantized_store_is_rejected_until_its_transfer_recipe_exists():
    program = pl.parse_program("""
@pl.program
class QuantizedStore:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, 16], pl.INT8], b: pl.Tensor[[16, 16], pl.INT8],
               c: pl.Out[pl.Tensor[[16, 16], pl.FP16]]) -> pl.Tensor[[16, 16], pl.FP16]:
        a_mat = pl.load(a, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
        b_mat = pl.load(b, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
        product = pl.matmul(pl.move(a_mat, target_memory=pl.MemorySpace.Left),
                            pl.move(b_mat, target_memory=pl.MemorySpace.Right))
        result = pl.tile.store(product, [0, 0], c, pre_quant=0.5)
        return result
""")
    with pytest.raises(ValueError, match="pre_quant/pre_relu stores require a Buffer transfer recipe"):
        _lower(program, passes.MemoryPlanner.PYPTO)


_SPAN = ir.Span.unknown()


def _index(value: int) -> ir.ConstInt:
    return ir.ConstInt(value, DataType.INDEX, _SPAN)


class _PlannedMatrixKernel:
    """Hand-placed post-planning IR, for layouts the DSL pipeline never produces."""

    def __init__(self) -> None:
        self.output = ir.Var("output", ir.TensorType([16, 32], DataType.FP32), _SPAN)
        self.body: list[ir.Stmt] = []

    def allocation(self, name: str, space: ir.MemorySpace, capacity: int) -> ir.Var:
        base = ir.Var(name, ir.PtrType(), _SPAN)
        call = ir.Call(ir.get_op("tile.alloc"), [_index(space.value), _index(capacity)], base.type, _SPAN)
        self.body.append(ir.AssignStmt(base, call, _SPAN))
        return base

    def tile(
        self,
        name: str,
        base: ir.Var,
        offset: int,
        shape: tuple[int, int],
        dtype: DataType,
        space: ir.MemorySpace,
    ) -> ir.Var:
        size = shape[0] * shape[1] * dtype.get_bit() // 8
        memory = ir.MemRef(base, offset, size, _SPAN, is_pinned=False)
        var = ir.Var(name, ir.TileType([_index(d) for d in shape], dtype, memory, None, space), _SPAN)
        created = ir.Call(
            ir.get_op("tile.create"),
            [ir.MakeTuple([_index(d) for d in shape], _SPAN)],
            {"dtype": dtype, "target_memory": space},
            var.type,
            _SPAN,
        )
        self.body.append(ir.AssignStmt(var, created, _SPAN))
        return var

    def program(self, core=ir.FunctionType.InCore) -> ir.Program:
        body = [*self.body, ir.ReturnStmt([self.output], _SPAN)]
        function = ir.Function(
            "kernel",
            [(self.output, ir.ParamDirection.Out)],
            [self.output.type],
            ir.SeqStmts(body, _SPAN),
            _SPAN,
            type=core,
        )
        return ir.Program([function], "PlannedMatrix", _SPAN)


def _lower_planned(program: ir.Program, planner: passes.MemoryPlanner) -> ir.Program:
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=True):
        return passes.lower_tile_to_buffer()(program)


def test_addressless_matrix_root_rejects_a_second_window_at_another_offset():
    # The first member visited sits at offset 4096; an equal-size member at 0
    # is a different window and must not become a reshape of the first.
    kernel = _PlannedMatrixKernel()
    base = kernel.allocation("mat", ir.MemorySpace.Mat, 8192)
    kernel.tile("upper", base, 4096, (32, 64), DataType.FP16, ir.MemorySpace.Mat)
    kernel.tile("lower", base, 0, (32, 64), DataType.FP16, ir.MemorySpace.Mat)
    with pytest.raises(ValueError, match="can hold only one window"):
        _lower_planned(kernel.program(), passes.MemoryPlanner.PTOAS)


def test_matmul_kwargs_are_rejected_rather_than_dropped():
    kernel = _PlannedMatrixKernel()
    lhs = kernel.tile(
        "lhs",
        kernel.allocation("left", ir.MemorySpace.Left, 2048),
        0,
        (16, 64),
        DataType.FP16,
        ir.MemorySpace.Left,
    )
    rhs = kernel.tile(
        "rhs",
        kernel.allocation("right", ir.MemorySpace.Right, 4096),
        0,
        (64, 32),
        DataType.FP16,
        ir.MemorySpace.Right,
    )
    acc_base = kernel.allocation("acc", ir.MemorySpace.Acc, 2048)
    product = ir.Var(
        "product",
        ir.TileType(
            [_index(16), _index(32)],
            DataType.FP32,
            ir.MemRef(acc_base, 0, 2048, _SPAN, is_pinned=False),
            None,
            ir.MemorySpace.Acc,
        ),
        _SPAN,
    )
    call = ir.Call(ir.get_op("tile.matmul"), [lhs, rhs], {"unmodelled": 1}, product.type, _SPAN)
    kernel.body.append(ir.AssignStmt(product, call, _SPAN))
    with pytest.raises(ValueError, match="unmodelled"):
        _lower_planned(kernel.program(), passes.MemoryPlanner.PTOAS)


# Phase rejection is independent of rounding. Test all phases without TF32,
# and both supported rounding modes on the accepted default-phase path.
@pytest.mark.parametrize(
    "phase, tf32_mode",
    [(phase, None) for phase in pl.AccPhase]
    + [(pl.AccPhase.Unspecified, mode) for mode in ("round_even", "round_away")],
)
@pytest.mark.parametrize("accumulate", [False, True], ids=["base", "acc"])
def test_explicit_matrix_lowering_rejects_phases_it_cannot_preserve(phase, accumulate, tf32_mode):
    """The direct lowering API must reject synchronization absent from BufferIR."""
    kernel = _PlannedMatrixKernel()
    input_dtype = DataType.FP16 if tf32_mode is None else DataType.FP32
    input_bytes = 2 if tf32_mode is None else 4
    lhs = kernel.tile(
        "lhs",
        kernel.allocation("left", ir.MemorySpace.Left, 16 * 64 * input_bytes),
        0,
        (16, 64),
        input_dtype,
        ir.MemorySpace.Left,
    )
    rhs = kernel.tile(
        "rhs",
        kernel.allocation("right", ir.MemorySpace.Right, 64 * 32 * input_bytes),
        0,
        (64, 32),
        input_dtype,
        ir.MemorySpace.Right,
    )
    acc = kernel.tile(
        "acc",
        kernel.allocation("acc_mem", ir.MemorySpace.Acc, 2048),
        0,
        (16, 32),
        DataType.FP32,
        ir.MemorySpace.Acc,
    )
    product = ir.Var("product", acc.type, _SPAN)
    op_name = "tile.matmul_acc" if accumulate else "tile.matmul"
    args = [acc, lhs, rhs] if accumulate else [lhs, rhs]
    # Construct explicit Unspecified metadata too: it must stay a legal no-op
    # even though the Python wrapper normally omits this default attribute.
    kwargs: dict[str, int | str] = {"acc_phase": int(phase)}
    if tf32_mode is not None:
        kwargs["tf32_mode"] = tf32_mode
    call = ir.Call(ir.get_op(op_name), args, kwargs, product.type, _SPAN)
    kernel.body.append(ir.AssignStmt(product, call, _SPAN))
    if phase == pl.AccPhase.Unspecified:
        lowered = _lower_planned(kernel.program(), passes.MemoryPlanner.PTOAS)
        expected = "buffer.matmul_acc" if accumulate else "buffer.matmul"
        (product_call,) = [
            stmt.expr
            for stmt in statements(lowered)
            if isinstance(stmt, ir.EvalStmt)
            and isinstance(stmt.expr, ir.Call)
            and stmt.expr.op.name == expected
        ]
        assert product_call.kwargs.get("tf32_mode") == tf32_mode
        assert "acc_phase" not in product_call.kwargs
    else:
        with pytest.raises(ValueError, match="nondefault acc_phase is not supported by BufferIR"):
            _lower_planned(kernel.program(), passes.MemoryPlanner.PTOAS)


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("phase", [pl.AccPhase.Unspecified, pl.AccPhase.Partial, pl.AccPhase.Final])
@pytest.mark.parametrize("accumulate", [False, True], ids=["base", "acc"])
def test_default_matrix_selection_preserves_explicit_phases_on_tile_ir(planner, phase, accumulate):
    """Partial must keep TileIR even without the independent final-store guard."""
    expression = (
        f"pl.tile.matmul_acc(seed, lhs, rhs, init_cond=True, acc_phase=pl.AccPhase.{phase.name})"
        if accumulate
        else f"pl.tile.matmul(lhs, rhs, acc_phase=pl.AccPhase.{phase.name})"
    )
    store_phase = "Final" if phase == pl.AccPhase.Final else "Unspecified"
    program = pl.parse_program(f"""
@pl.program
class PhasedMatrix:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, 64], pl.FP16], b: pl.Tensor[[64, 32], pl.FP16],
               out: pl.Out[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
        a_mat = pl.load(a, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
        b_mat = pl.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        lhs = pl.move(a_mat, target_memory=pl.Mem.Left)
        rhs = pl.move(b_mat, target_memory=pl.Mem.Right)
        seed = pl.tile.create([16, 32], pl.FP32, target_memory=pl.Mem.Acc)
        result = {expression}
        return pl.store(result, [0, 0], out, st_phase=pl.STPhase.{store_phase})
""")
    with passes.PassContext([], memory_planner=planner):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
    kernel = lowered.get_function("kernel")
    assert kernel is not None
    if phase == pl.AccPhase.Unspecified:
        assert kernel.ir_stage == ir.FunctionIRStage.Buffer
    else:
        assert kernel.ir_stage == ir.FunctionIRStage.Functional
        text = codegen.PTOCodegen().generate(lowered, emit_tile_addr=False, emit_source_loc=False)
        assert f"#pto<acc_phase {phase.name.lower()}>" in text


def _default_matrix(program, planner, enabled=None):
    options = {} if enabled is None else {"enable_buffer_ir": enabled}
    with passes.PassContext([], memory_planner=planner, **options):
        result = PassManager(OptimizationStrategy.Default).run_passes(program)
    kernels = [f for f in result.functions.values() if ir.is_incore_type(f.func_type)]
    assert kernels and all(
        f.ir_stage == (ir.FunctionIRStage.Functional if enabled is False else ir.FunctionIRStage.Buffer)
        for f in kernels
    )
    namespace = {}
    if enabled is not False:
        restored = ir.deserialize(ir.serialize(result))
        assert isinstance(restored, ir.Program)
        ir.assert_structural_equal(result, restored, enable_auto_mapping=True)
        exec(torch_codegen(restored), namespace)  # noqa: S102
    return namespace


def _matrix_data(rows, cols, dtype, modulus=7):
    values = torch.arange(rows * cols).reshape(rows, cols).remainder(modulus) - modulus // 2
    return values.to(dtype) if dtype == torch.int8 else values.to(dtype) / 4


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("enabled", [None, True, False])
@pytest.mark.parametrize(
    "operand,dtype",
    [("FP16", torch.float16), ("BF16", torch.bfloat16), ("FP32", torch.float32), ("INT8", torch.int8)],
)
def test_default_cube_debug_uses_explicit_writes(planner, enabled, operand, dtype):
    accumulator = "INT32" if dtype == torch.int8 else "FP32"
    namespace = _default_matrix(_explicit_matmul(operand, accumulator), planner, enabled)
    if enabled is False:
        return
    a, b = _matrix_data(64, 64, dtype), _matrix_data(64, 64, dtype, 5)
    acc_dtype = torch.int32 if dtype == torch.int8 else torch.float32
    output = torch.full((64, 64), -777, dtype=acc_dtype)
    namespace["kernel"](a, b, output)
    torch.testing.assert_close(output, 2 * (a.to(acc_dtype) @ b.to(acc_dtype)), rtol=0, atol=0)


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize("transpose", [False, True])
def test_default_cube_debug_extracts_and_relabels_shared_storage(planner, transpose):
    namespace = _default_matrix(TransposedOperand if transpose else AutoTiledMatmul, planner)
    a = _matrix_data(16 if transpose else 128, 128 if transpose else 512, torch.bfloat16)
    b = _matrix_data(128 if transpose else 512, 128, torch.bfloat16, 5)
    output = torch.full((a.shape[0], 128), -777.0)
    namespace["kernel"](a, b, output)
    torch.testing.assert_close(output, a.float() @ (b.float().T if transpose else b.float()), rtol=0, atol=0)


@pytest.mark.parametrize("planner", _PLANNERS)
@pytest.mark.parametrize(
    "init_cond", ["", ", init_cond=True", ", init_cond=False", ", init_cond=(flag == 0)"]
)
@pytest.mark.parametrize("valid_columns", [16, 24])
def test_default_cube_debug_product_view_preserves_untouched_boxes(planner, init_cond, valid_columns):
    # The device writes whole Acc boxes: only complete untouched boxes are asserted.
    original = _wider_accumulator(init_cond, valid_columns)
    namespace = _default_matrix(original, planner)
    lhs = _matrix_data(16, 16, torch.float16)
    seed = _matrix_data(16, 32, torch.float16, 5)
    partial = _matrix_data(16, 32, torch.float16, 3)
    first = lhs.float() @ seed.float()
    second = lhs.float() @ partial[:, :valid_columns].float()
    for flag in (0, 1):
        overwrite = init_cond == ", init_cond=True" or (init_cond.endswith("(flag == 0)") and flag == 0)
        output = torch.full((16, 32), -777.0)
        namespace["kernel"](lhs, seed, partial, flag, output)
        torch.testing.assert_close(
            output[:, :valid_columns],
            second if overwrite else first[:, :valid_columns] + second,
            rtol=0,
            atol=0,
        )

        if valid_columns == 16:
            torch.testing.assert_close(output[:, 16:], first[:, 16:], rtol=0, atol=0)


@pytest.mark.parametrize("planner", _PLANNERS)
def test_default_cube_debug_runtime_initialization(planner):
    namespace = _default_matrix(_conditional_accumulation("(k0 == 0)"), planner)
    a, b = _matrix_data(16, 64, torch.float32), _matrix_data(64, 16, torch.float32, 5)
    output = torch.full((16, 16), -777.0)
    namespace["kernel"](a, b, output)
    torch.testing.assert_close(output, a @ b, rtol=0, atol=0)


@pytest.mark.parametrize("planner", _PLANNERS)
def test_default_matrix_carry_rejects_storage_swaps_before_planning(planner):
    original = pl.parse_program("""
@pl.program
class MatrixSwap:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, 16], pl.FP16], b: pl.Tensor[[16, 16], pl.FP16],
               out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        lhs = pl.load(a, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
        rhs = pl.load(b, [0, 0], [16, 16], target_memory=pl.MemorySpace.Mat)
        first = pl.matmul(lhs, rhs)
        second = pl.matmul(lhs, rhs)
        for i, (left, right) in pl.range(3, init_values=(first, second)):
            final_left, final_right = pl.yield_(right, left)
        return pl.store(final_left, [0, 0], out)
""")
    with passes.PassContext([], memory_planner=planner):
        manager = PassManager(OptimizationStrategy.Default)
        boundary = manager.get_pass_names().index("SelectBufferIRFunctions")
        for transform in manager.passes[: boundary + 1]:
            original = transform(original)
    kernel = original.get_function("kernel")
    assert kernel is not None and kernel.attrs["buffer_ir_selected"] is False


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("split_k", [False, True])
def test_acc_to_mat_assemble_lowers_inserts_executes_and_owns_autosync(planner, split_k):
    # Chained-matmul pattern: Acc (FP32) assembled into on-chip Mat (BF16) then consumed by matmul.
    if split_k:
        source = """
@pl.program
class ChainedSplitK:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, a: pl.Tensor[[16, 64], pl.BF16], b: pl.Tensor[[64, 32], pl.BF16],
               c: pl.Tensor[[32, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
               ) -> pl.Tensor[[16, 16], pl.FP32]:
        acc_mat = pl.tile.create([16, 32], pl.BF16, target_memory=pl.MemorySpace.Mat)
        for n0 in pl.range(0, 32, 16):
            tile_acc = pl.tile.create([16, 16], pl.FP32, target_memory=pl.MemorySpace.Acc)
            for k0 in pl.range(0, 64, 32):
                la = pl.load(a, [0, k0], [16, 32], target_memory=pl.MemorySpace.Mat)
                rb = pl.load(b, [k0, n0], [32, 16], target_memory=pl.MemorySpace.Mat)
                tile_acc = pl.matmul_acc(tile_acc, la, rb, init_cond=(k0 == 0))
            acc_mat = pl.tile.assemble(acc_mat, tile_acc, [0, n0])
        c_mat = pl.load(c, [0, 0], [32, 16], target_memory=pl.MemorySpace.Mat)
        out_acc = pl.matmul(acc_mat, c_mat)
        return pl.store(out_acc, [0, 0], out)
"""
    else:
        source = """
@pl.program
class ChainedFullK:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, a: pl.Tensor[[16, 64], pl.BF16], b: pl.Tensor[[64, 32], pl.BF16],
               c: pl.Tensor[[32, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
               ) -> pl.Tensor[[16, 16], pl.FP32]:
        la = pl.load(a, [0, 0], [16, 64], target_memory=pl.MemorySpace.Mat)
        rb = pl.load(b, [0, 0], [64, 32], target_memory=pl.MemorySpace.Mat)
        ab_acc = pl.matmul(la, rb)
        acc_mat = pl.tile.create([16, 32], pl.BF16, target_memory=pl.MemorySpace.Mat)
        acc_mat = pl.tile.assemble(acc_mat, ab_acc, [0, 0])
        c_mat = pl.load(c, [0, 0], [32, 16], target_memory=pl.MemorySpace.Mat)
        out_acc = pl.matmul(acc_mat, c_mat)
        return pl.store(out_acc, [0, 0], out)
"""
    program = pl.parse_program(source)
    lowered = _lower(program, planner)
    kernel = lowered.get_function("kernel")
    assert kernel is not None and kernel.ir_stage == ir.FunctionIRStage.Buffer
    assert "buffer.insert" in str(lowered)
    mlir_text = codegen.PTOCodegen().generate(lowered, emit_tile_addr=True)
    assert "pto.tinsert ins(" in mlir_text

    namespace = {}
    exec(torch_codegen(lowered), namespace)  # noqa: S102
    a = _matrix_data(16, 64, torch.bfloat16)
    b = _matrix_data(64, 32, torch.bfloat16, 5)
    c = _matrix_data(32, 16, torch.bfloat16, 3)
    output = torch.full((16, 16), -777.0)
    namespace["kernel"](a, b, c, output)
    expected = ((a.float() @ b.float()).bfloat16().float()) @ c.float()
    torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)

    with passes.PassContext(
        [],
        memory_planner=planner,
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
    ):
        synced = PassManager(OptimizationStrategy.Default).run_passes(program)
    synced_fn = synced.get_function("kernel")
    assert synced_fn is not None
    assert synced_fn.attrs.get("buffer_ir_selected") is True
    assert synced_fn.attrs.get("pypto_autosync") is True
    buf_props = passes.IRPropertySet()
    buf_props.insert(passes.IRProperty.BufferIR)
    assert passes.PropertyVerifierRegistry.verify(buf_props, synced) == []
    assert "pto.tinsert ins(" in codegen.PTOCodegen().generate(synced, emit_tile_addr=True)


def _relu_matrix_insert(column, columns, *, valid_rows=None, dtype="BF16"):
    source = "acc" if valid_rows is None else "active"
    valid = "" if valid_rows is None else f"active = pl.tile.set_validshape(acc, {valid_rows}, 16)"
    return pl.parse_program(f"""
@pl.program
class InsertRelu:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, a: pl.Tensor[[16, 16], pl.{dtype}], b: pl.Tensor[[16, 16], pl.{dtype}],
               base: pl.Tensor[[16, {columns}], pl.{dtype}], probe: pl.Tensor[[{columns}, 16], pl.{dtype}],
               out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        la = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        rb = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        acc = pl.matmul(la, rb)
        dst = pl.load(base, [0, 0], [16, {columns}], target_memory=pl.Mem.Mat)
        {valid}
        result = pl.tile.assemble(dst, {source}, [0, {column}], pre_relu=True)
        rhs = pl.load(probe, [0, 0], [{columns}, 16], target_memory=pl.Mem.Mat)
        product = pl.matmul(result, rhs)
        return pl.store(product, [0, 0], out)
""")


@pytest.mark.parametrize(("column", "columns"), [(0, 16), (16, 32)])
def test_fixpipe_relu_insert_preserves_other_fractals(tmp_path, column, columns):
    original, exact = _compile_matrix_fixture(
        _relu_matrix_insert(column, columns), disjoint_gm=True, policy="exact"
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        logical = testing.insert_conservative_prefixes(original)
        conservative = testing.lower_sync_schedule(logical, eligible_ids=list(range(8)))["function"]
    for physical in (exact, conservative):
        calls, _ = _replay_matrix_commands(original, physical)
        [(op, _, pipe, reads, writes)] = [entry for entry in calls if entry[0].op.name == "buffer.insert"]
        assert op.kwargs.get("pre_relu") is True and pipe == ir.PipeType.FIX
        assert len(reads) == len(writes) == 16 * 16
        program = ir.Program([physical], "InsertRelu", physical.span)
        pto = codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
        if find_ptoas_binary() is None:
            pytest.skip("PTOAS is not available")
        source, cpp = tmp_path / "relu.pto", tmp_path / "relu.cpp"
        source.write_text(pto)
        _run_ptoas(
            str(source), str(cpp), ["--pto-arch=a2", "--pto-level=level3", "--enable-insert-sync=false"]
        )
        assert re.search(r"TINSERT<[^;]*Relu", cpp.read_text())

    namespace = {}
    exec(torch_codegen(ir.Program([original], "InsertRelu", original.span)), namespace)  # noqa: S102
    eye = torch.eye(16, dtype=torch.bfloat16)
    a = eye.clone()
    a[0, 1] = 1 / 256
    b = _matrix_data(16, 16, torch.bfloat16)
    # Midpoints above consecutive BF16 values exercise opposite round-to-even outcomes.
    b[0, :3] = torch.tensor([1, 1 + 1 / 128, -1], dtype=b.dtype)
    b[1, :3] = 1
    base = torch.full((16, columns), -3.0, dtype=torch.bfloat16)
    # The repeated identity exposes the inserted fractal and every preserved column.
    probe = eye.repeat(columns // 16, 1)
    out = torch.full((16, 16), -999.0)
    namespace["kernel"](a, b, base, probe, out)
    expected = base.float().clone()
    activated = (a.float() @ b.float()).relu().bfloat16().float()
    assert activated[0, :3].tolist() == [1, 1 + 2 / 128, 0]
    expected[:, column : column + 16] = activated
    torch.testing.assert_close(out, expected @ probe.float(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("column", "dtype", "valid_rows"), [(1, "BF16", None), (16, "FP16", None), (0, "BF16", 0)]
)
def test_fixpipe_relu_insert_refuses_unqualified_geometry(column, dtype, valid_rows):
    original = _relu_matrix_insert(column, 32, dtype=dtype, valid_rows=valid_rows)
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO):
        manager = PassManager(OptimizationStrategy.Default)
        boundary = manager.get_pass_names().index("SelectBufferIRFunctions")
        for transform in manager.passes[: boundary + 1]:
            original = transform(original)
    assert original.get_function("kernel").attrs["buffer_ir_selected"] is False


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_fixpipe_relu_buffer_form_requires_a_qualified_target(ascend_backend):
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO):
        program = PassManager(OptimizationStrategy.Default).run_passes(_relu_matrix_insert(0, 16))
    assert program.get_function("kernel").attrs["buffer_ir_selected"] is False


@pytest.mark.parametrize("columns", [16, 32])
def test_fixpipe_relu_distinct_result_requires_a_complete_overwrite(columns):
    kernel = _PlannedMatrixKernel()
    acc, mat = ir.MemorySpace.Acc, ir.MemorySpace.Mat
    src = kernel.tile("acc", kernel.allocation("acc_base", acc, 1024), 0, (16, 16), DataType.FP32, acc)
    backing = kernel.allocation("mat_base", mat, 2048)
    target = kernel.tile("target", backing, 0, (16, columns), DataType.BF16, mat)
    destination = ir.Var(
        "result",
        ir.TileType([16, columns], DataType.BF16, ir.MemRef(backing, 1024, columns * 32, _SPAN), None, mat),
        _SPAN,
    )
    position = ir.MakeTuple([_index(0), _index(0)], _SPAN)
    insert = ir.Call(
        ir.get_op("tile.assemble"), [target, src, position], {"pre_relu": True}, destination.type, _SPAN
    )
    kernel.body.append(ir.AssignStmt(destination, insert, _SPAN))
    program = kernel.program(ir.FunctionType.AIC)
    if columns == 32:
        with pytest.raises(ValueError, match="partial.*in place"):
            _lower_planned(program, passes.MemoryPlanner.PYPTO)
    else:
        lowered = _lower_planned(program, passes.MemoryPlanner.PYPTO)
        assert _call_names(lowered)["buffer.insert"] == 1
        assert _call_names(lowered)["buffer.copy"] == 0


def test_fixpipe_relu_codegen_rejects_misaligned_placed_mat():
    function, _, _, _ = matrix_insert_fixture(pre_relu=True, mat_address=16386)
    with pytest.raises(ValueError, match="aligned"):
        codegen.PTOCodegen().generate(
            ir.Program([function], "MisalignedRelu", function.span), emit_tile_addr=True
        )


def _blocked_fixpipe_case(c0_offset=0, c0_size=16):
    return pl.parse_program(f"""
@pl.program
class Store:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 32], pl.INT8], b: pl.Tensor[[32, 32], pl.INT8],
               out: pl.InOut[pl.Tensor[[1, 4, 3, 16, 16], pl.FP16, pl.NC1HWC0]]):
        lhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(lhs, rhs)
        return pl.tile.store(acc, [0, 1, 1, 0, {c0_offset}], out,
                             shapes=[1, 2, 2, 16, {c0_size}], pre_quant=0.5)
""")


def test_scaled_acc_to_blocked_offset_store_reaches_owned_native_code(tmp_path):
    program = _blocked_fixpipe_case()
    for buffer in (False, True):
        with passes.PassContext(
            [],
            memory_planner=passes.MemoryPlanner.PYPTO,
            enable_buffer_ir=buffer,
            enable_pypto_autosync=buffer,
            autosync_policy="conservative_prefix",
        ):
            placed = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        restored = ir.deserialize(ir.serialize(placed))
        ir.assert_structural_equal(placed, restored, enable_auto_mapping=True)
        worker = restored.get_function("kernel")
        if buffer:
            assert worker.attrs["buffer_ir_selected"] and worker.attrs["pypto_autosync"], worker.attrs
            writes = [
                stmt.expr
                for stmt in statements(restored)
                if isinstance(stmt, ir.EvalStmt)
                and isinstance(stmt.expr, ir.Call)
                and stmt.expr.op.name == ir.get_op("buffer.store").name
            ]
            assert len(writes) == 1
            store = writes[0]
            assert [e.value for e in store.args[1].elements] == [0, 1, 1, 0, 0]
            assert [e.value for e in store.args[2].elements] == [1, 2, 2, 16, 16]
            assert tuple(store.args[0].type.shape) == (32, 32)
            props = passes.IRPropertySet()
            props.insert(passes.IRProperty.BufferIR)
            assert passes.PropertyVerifierRegistry.verify(props, restored) == []
        text = codegen.PTOCodegen().generate(restored, emit_tile_addr=True, emit_source_loc=False)
        assert "arith.constant 1056964608 : i64" in text  # float32 bits for 0.5
        native_store = next(line for line in text.splitlines() if "pto.tstore " in line)
        assert "!pto.partition_tensor_view<1x2x2x16x16xf16>" in native_store
        if find_ptoas_binary() is not None:
            pto = tmp_path / f"blocked-{buffer}.pto"
            pto.write_text(text)
            cpp = pto.with_suffix(".cpp")
            _run_ptoas(
                str(pto),
                str(cpp),
                ["--pto-arch=a2", "--pto-level=level3", f"--enable-insert-sync={str(not buffer).lower()}"],
            )
            native = next(line for line in cpp.read_text().splitlines() if "TSTORE<" in line)
            assert "Layout::NC1HWC0" in native and "int32_t" in native and "half" in native


def test_blocked_offset_store_requires_a_complete_channel_block():
    with pytest.raises(InvalidOperationError, match="complete channel blocks"):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(_blocked_fixpipe_case(1, 15))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
