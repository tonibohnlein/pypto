# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for PassManager and Pass classes."""

import os
from typing import cast

import pypto.language as pl
import pytest
from pypto import DataType, codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.pypto_core.backend import Backend

TENSOR_ONLY_PASSES = [
    "OutlineHierarchyScopes",
    "OutlineGraphScopes",
    "OutlineIncoreScopes",
    "OutlineClusterScopes",
    "DeduplicateOutlinedKernels",
    "ConvertTensorToTileOps",
    "OptimizeOrchTensors",
]

TENSOR_OPTIMIZATION_PASSES = [
    "LowerGraphForRuntime",
    "OutlineSimtScopes",
    "OutlineRegScopes",
    "InlineFunctions",
    "UnrollLoops",
    "CtrlFlowTransform",
    "ConvertToSSA",
    "Simplify",
    "NormalizeStmtStructure",
    "FlattenCallExpr",
    *TENSOR_ONLY_PASSES,
    "LowerCompositeOps",
    "FlattenTileNdTo2D",
    "BlockNzTensorViews",
    "LegalizeMxScaleTensorViews",
    "LegalizeTileCast",
    "AutoTileMatmulL0",
    "NormalizeColumnBroadcasts",
    "CanonicalizeTileSlice",
    "InferTileMemorySpace",
    "NormalizeCubeToVecReceipts",
    "LowerConfiguredPointwise",
    "LowerOrderedColumnBroadcasts",
    "InsertMxScaleAddr",
    "ResolveBackendOpLayouts",
    "LowerAutoVectorSplit",
    "ExpandMixedKernel",
    "InjectGMPipeBuffer",
    "SplitVectorKernel",
    "StampTfreeSplit",
    "NormalizeReturnOrder",
    "SkewCrossCorePipeline",
    "LowerPipelineToSlots",
    "LowerPipelineLoops",
    "CanonicalizeIOOrder",
    "MaterializeTensorStrides",
    "MaterializeSimtOutputs",
    "SpecializeSimtHelpers",
    "InitMemRef",
    "SelectBufferIRFunctions",
    "MaterializeSemanticAliases",
    "IRVerifier",
    "MemoryReuse",
    "VerifyTileStorage",
    "AllocateMemoryAddr",
    "VerifyTileStorageAllocated",
    "FoldNoOpReshape",
    "FuseCreateAssembleToSlice",
    "LowerL2TensorCollectives",
    "LegalizeSpmdLaunches",
    "DeriveCallDirections",
    "AutoDeriveTaskDependencies",
    "ExpandManualPhaseFence",
    "SynthesizeAllReduceSignals",
    "MaterializeCommDomainScopes",
    "MaterializeAsyncSessions",
    "LowerHostTensorCollectives",
    "MaterializeDistTensorCtx",
    "Simplify",
    "LegalizeGraphBoundary",
    "MaterializeRuntimeScopes",
    "ClassifyIterArgCarry",
    "InsertCommFence",
    "MaterializeValidShapeSymbols",
    "IRVerifier",
    "LowerTileToBuffer",
]


class TestOptimizationStrategy:
    """Test OptimizationStrategy enum."""

    def test_optimization_strategy_values(self):
        """Test that all optimization strategies exist."""
        assert ir.OptimizationStrategy.Default is not None


class TestPassManagerBasics:
    """Test basic PassManager functionality."""

    def test_pass_manager_get_strategy_default(self):
        """Test getting Default strategy PassManager."""
        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        assert pm is not None
        assert pm.strategy == ir.OptimizationStrategy.Default
        assert pm.pass_names == TENSOR_OPTIMIZATION_PASSES

    def test_auto_layout_strategy_inserts_only_auto_layout(self):
        default = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        enabled = ir.PassManager.get_strategy(ir.OptimizationStrategy.AutoLayout)
        pos = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
        assert "AutoLayout" not in default.pass_names
        assert enabled.pass_names == [*default.pass_names[:pos], "AutoLayout", *default.pass_names[pos:]]
        assert enabled.pass_names[pos + 1] == "LowerConfiguredPointwise"
        assert passes.auto_layout().get_name() == "AutoLayout"

    def test_pass_manager_rejects_unknown_strategy(self):
        """An unsupported strategy value raises instead of silently running Default."""
        with pytest.raises(ValueError, match="Unsupported optimization strategy"):
            # Deliberately ill-typed: the guard exists for values the type system
            # rules out, so exercising it requires stepping outside the annotation.
            ir.PassManager.get_strategy("NotAStrategy")  # type: ignore[arg-type]

    def test_explicit_backend_owns_lowering_and_receives_options(self):
        captured = []

        class CustomBackend:
            def populate_lowering_passes(self, pipeline, options):
                captured.append(options.analyze_auto_scopes_for_deps)
                pipeline.add_pass(passes.simplify())

        custom = cast(Backend, CustomBackend())
        for analyze in (False, True):
            pm = ir.PassManager.get_strategy(backend=custom, analyze_auto_scopes_for_deps=analyze)
            assert pm.pass_names == [*TENSOR_OPTIMIZATION_PASSES[:17], "Simplify"]
        assert captured == [False, True]

    def test_pipeline_is_single_source_of_passes_and_names(self):
        """PassManager views follow the C++ pipeline and cannot drift independently."""
        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        original_names = pm.pass_names

        names_snapshot = pm.pass_names
        names_snapshot.pop()
        assert pm.pass_names == original_names

        shortened_pipeline = passes.PassPipeline()
        for pass_obj in pm.passes[:2]:
            shortened_pipeline.add_pass(pass_obj)
        pm._pipeline = shortened_pipeline

        assert pm.pass_names == original_names[:2]
        assert [pass_obj.get_name() for pass_obj in pm.passes] == original_names[:2]
        with pytest.raises(AttributeError):
            setattr(pm, "pass_names", original_names)
        with pytest.raises(AttributeError):
            setattr(pm, "passes", ())


class TestPassManagerExecution:
    """Test PassManager execution functionality."""

    def test_run_with_implicit_default_strategy(self):
        """Test running PassManager with implicit Default strategy."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(z, x, span)
        func = ir.Function("test_func", [x], [], assign, span)
        pm = ir.PassManager.get_strategy()
        program = ir.Program([func], "test_run_with_implicit_default_strategy", ir.Span.unknown())
        result = pm.run_passes(program)
        func = list(result.functions.values())[0]
        assert pm.strategy == ir.OptimizationStrategy.Default
        assert result is not program
        assert func.name == "test_func"


class TestPassManagerMultipleInstances:
    """Test that multiple PassManager instances work independently."""

    def test_multiple_instances_same_strategy(self):
        """Test creating multiple instances of the same strategy."""
        pm1 = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        pm2 = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)

        # Should be different instances
        assert pm1 is not pm2

        # But should have the same strategy
        assert pm1.strategy == pm2.strategy

        # And same pass names
        assert pm1.get_pass_names() == pm2.get_pass_names()


class TestPassManagerWithProgram:
    """Test PassManager execution with Program input."""

    def test_run_passes_on_program_with_default_strategy(self):
        """Test running PassManager with Default strategy on a Program."""
        span = ir.Span.unknown()
        dtype = DataType.INT64

        # Create first function
        x1 = ir.Var("x", ir.ScalarType(dtype), span)
        z1 = ir.Var("z", ir.ScalarType(dtype), span)
        assign1 = ir.AssignStmt(z1, x1, span)
        func1 = ir.Function("func1", [x1], [], assign1, span)

        # Create second function
        x2 = ir.Var("x", ir.ScalarType(dtype), span)
        z2 = ir.Var("z", ir.ScalarType(dtype), span)
        assign2 = ir.AssignStmt(z2, x2, span)
        func2 = ir.Function("func2", [x2], [], assign2, span)

        # Create program with both functions
        program = ir.Program([func1, func2], "test_program", span)

        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        result = pm.run_passes(program)

        # Default strategy runs all registered passes; function names unchanged
        assert isinstance(result, ir.Program)
        assert result.name == "test_program"
        assert len(result.functions) == 2

        func_names = [func.name for func in result.functions.values()]
        assert "func1" in func_names
        assert "func2" in func_names

    def test_auto_layout_keeps_program_without_tile_choices(self):
        span = ir.Span.unknown()
        dtype = ir.ScalarType(DataType.INT64)
        x = ir.Var("x", dtype, span)
        z = ir.Var("z", dtype, span)
        func = ir.Function("no_layout_choices", [x], [], ir.AssignStmt(z, x, span), span)
        program = ir.Program([func], "auto_layout_fallback", span)
        default = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        enabled = ir.PassManager.get_strategy(ir.OptimizationStrategy.AutoLayout)
        ir.assert_structural_equal(enabled.run_passes(program), default.run_passes(program))

    def test_run_passes_on_single_function_program(self):
        """Test running PassManager on a Program with a single function."""
        span = ir.Span.unknown()
        dtype = DataType.INT64

        # Create a single function
        x = ir.Var("x", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(z, x, span)
        func = ir.Function("single_func", [x], [], assign, span)

        # Create program with single function
        program = ir.Program([func], "single_func_program", span)

        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        result = pm.run_passes(program)

        assert isinstance(result, ir.Program)
        assert result.name == "single_func_program"
        assert len(result.functions) == 1

        func_names = [func.name for func in result.functions.values()]
        assert "single_func" in func_names


class TestPassManagerPlannerGate:
    """Keep the construction-time pass list consistent with execution-time planning.

    DSA_RP omits ``MemoryReuse``; PTOAS also omits ``AllocateMemoryAddr``. The
    run-time context must match the planner that chose those passes, rather
    than combine one planner's recipe with another planner's storage lowering.
    The planner also controls whether AutoTile may enumerate automatic dbC.
    """

    @staticmethod
    def _trivial_program():
        span = ir.Span.unknown()
        dt = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dt), span)
        z = ir.Var("z", ir.ScalarType(dt), span)
        func = ir.Function("f", [x], [], ir.AssignStmt(z, x, span), span)
        return ir.Program([func], "p", span)

    def test_construct_pypto_run_ptoas_raises(self):
        """Built outside PTOAS (default PYPTO, so MemoryReuse is IN the pipeline), then
        run inside a PTOAS context -> the mismatch must raise, not silently mis-schedule."""
        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS):
            with pytest.raises(RuntimeError, match="memory_planner"):
                pm.run_passes(self._trivial_program())

    def test_construct_ptoas_run_pypto_raises(self):
        """The converse: built under PTOAS (MemoryReuse dropped) then run under the
        default PYPTO planner leaves no memory planning at all -> also a mismatch."""
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS):
            pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        with pytest.raises(RuntimeError, match="memory_planner"):
            pm.run_passes(self._trivial_program())

    def test_construct_pypto_run_dsa_rp_raises(self):
        """A pipeline built for legacy PyPTO cannot silently switch to DSA-RP."""
        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
            with pytest.raises(RuntimeError, match="memory_planner"):
                pm.run_passes(self._trivial_program())

    def test_construct_dsa_rp_run_pypto_raises(self):
        """A pipeline built for DSA-RP cannot silently switch to legacy PyPTO."""
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
            pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        with pytest.raises(RuntimeError, match="memory_planner"):
            pm.run_passes(self._trivial_program())

    def test_construct_and_run_same_planner_ok(self):
        """Matched planner at construction and run -> the guard does not fire (both the
        default PYPTO and an explicit PTOAS context)."""
        pm_pypto = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        pm_pypto._check_planner_consistency()  # PYPTO == PYPTO, no raise
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PTOAS):
            pm_ptoas = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
            pm_ptoas._check_planner_consistency()  # PTOAS == PTOAS, no raise
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
            pm_dsa_rp = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
            pm_dsa_rp._check_planner_consistency()  # DSA_RP == DSA_RP, no raise


class TestPassManagerDumpIR:
    """Test dump_ir mode in PassManager."""

    def test_dump_ir_creates_files(self, tmp_path):
        """dump_ir=True creates frontend + per-pass IR dump files."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(z, x, span)
        func = ir.Function("test_func", [x], [], assign, span)
        program = ir.Program([func], "dump_test", span)

        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        output_dir = str(tmp_path / "dump_output")
        result = pm.run_passes(program, dump_ir=True, output_dir=output_dir)

        assert result is not None
        # Frontend + one file per pass (warning .log files may also be present)
        expected_py_files = ["00_frontend.py"] + [
            f"{i + 1:02d}_after_{name}.py" for i, name in enumerate(pm.pass_names)
        ]
        actual_files = sorted(os.listdir(output_dir))
        actual_py_files = [f for f in actual_files if f.endswith(".py")]
        assert actual_py_files == sorted(expected_py_files)
        # Any extra files must be .log warning dumps
        extra_files = [f for f in actual_files if not f.endswith(".py")]
        assert all(f.endswith(".log") for f in extra_files)

    def test_dump_ir_requires_output_dir(self):
        """dump_ir=True without output_dir raises ValueError."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(z, x, span)
        func = ir.Function("test_func", [x], [], assign, span)
        program = ir.Program([func], "dump_test", span)

        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        with pytest.raises(ValueError, match="output_dir is required"):
            pm.run_passes(program, dump_ir=True)

    def test_dump_ir_preserves_outer_instruments(self, tmp_path):
        """dump_ir=True preserves instruments from an outer PassContext."""
        span = ir.Span.unknown()
        dtype = DataType.INT64
        x = ir.Var("x", ir.ScalarType(dtype), span)
        z = ir.Var("z", ir.ScalarType(dtype), span)
        assign = ir.AssignStmt(z, x, span)
        func = ir.Function("test_func", [x], [], assign, span)
        program = ir.Program([func], "dump_test", span)

        log: list[str] = []

        def before_cb(p: passes.Pass, _program: ir.Program) -> None:
            log.append(p.get_name())

        outer_instrument = passes.CallbackInstrument(before_pass=before_cb, name="Outer")

        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        output_dir = str(tmp_path / "dump_output")

        with passes.PassContext([outer_instrument]):
            pm.run_passes(program, dump_ir=True, output_dir=output_dir)

        # Outer instrument's before callback should have fired for each pass
        assert len(log) == len(pm.pass_names)

    @staticmethod
    def _acc_tile_program():
        """A program whose signature carries an Acc tile (implicit boxed view).

        ``Mem.Acc``'s implicit view is ``blayout=col_major, slayout=row_major,
        fractal=1024`` yet the canonical ``tile_view_`` is ``nullopt``, so the
        concise dump prints no ``TileView`` at all — the exact omission issue
        #2088 addresses. The frontend dump (written before any pass) is a stable
        place to observe whether the resolved layout is printed.
        """
        span = ir.Span.unknown()
        dims = [ir.ConstInt(128, DataType.INT32, span), ir.ConstInt(128, DataType.INT32, span)]
        acc = ir.TileType(dims, DataType.FP32, None, None, ir.MemorySpace.Acc)
        t = ir.Var("t", acc, span)
        z = ir.Var("z", acc, span)
        body = ir.SeqStmts([ir.AssignStmt(z, t, span), ir.ReturnStmt(span)], span)
        func = ir.Function("main", [t], [], body, span)
        return ir.Program([func], "acc_dump_test", span)

    @pytest.mark.parametrize("dump_arg", [True, ir.PassDumpLevel.CONCISE])
    def test_dump_ir_concise_omits_implicit_tile_layout(self, tmp_path, dump_arg):
        """CONCISE (and bool ``True``) keep the concise form (no TileView on Acc)."""
        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        output_dir = str(tmp_path / "dump_output")

        # VerificationLevel.NONE: the intentionally-minimal Acc-tile passthrough is
        # not a valid post-pass pipeline state, so the autouse RoundtripInstrument
        # would reject it — irrelevant to what the frontend dump (written before any
        # pass) records here.
        with passes.PassContext([], passes.VerificationLevel.NONE):
            pm.run_passes(self._acc_tile_program(), dump_ir=dump_arg, output_dir=output_dir)

        frontend = (tmp_path / "dump_output" / "00_frontend.py").read_text()
        assert "pl.Mem.Acc" in frontend
        assert "TileView" not in frontend

    def test_dump_ir_explicit_level_resolves_tile_layout(self, tmp_path):
        """PassDumpLevel.EXPLICIT makes dumps state the resolved tile layout."""
        pm = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        output_dir = str(tmp_path / "dump_output")

        with passes.PassContext([], passes.VerificationLevel.NONE):
            pm.run_passes(
                self._acc_tile_program(),
                dump_ir=ir.PassDumpLevel.EXPLICIT,
                output_dir=output_dir,
            )

        frontend = (tmp_path / "dump_output" / "00_frontend.py").read_text()
        assert (
            "pl.Mem.Acc, pl.TileView(blayout=pl.TileLayout.col_major, "
            "slayout=pl.TileLayout.row_major, fractal=1024)" in frontend
        )


def _two_vec_to_mat_transfers(
    shared_repack: bool,
    *,
    dtype: str = "BF16",
    op: str = "mul",
    reversed_operands: bool = False,
    size: int = 32,
) -> ir.Program:
    shared_move = ""
    send_source = "product"
    if shared_repack:
        shared_move = (
            "        packed = pl.tile.move(product, target_memory=pl.Mem.Vec, "
            "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)\n"
        )
        send_source = "packed"
    operands = "row, matrix" if reversed_operands else "matrix, row"
    return pl.parse_program(f"""\
import pypto.language as pl

@pl.program
class TwoTransfers:
    @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
    def main(
        a: pl.Tensor[[{size}, {size}], pl.{dtype}],
        scale: pl.Tensor[[1, {size}], pl.{dtype}],
        out: pl.Out[pl.Tensor[[{size}, {size}], pl.FP32]],
    ) -> pl.Tensor[[{size}, {size}], pl.FP32]:
        matrix = pl.tile.load(a, [0, 0], [{size}, {size}], [{size}, {size}], target_memory=pl.Mem.Vec)
        row = pl.tile.load(scale, [0, 0], [1, {size}], [1, {size}], target_memory=pl.Mem.Vec)
        product = pl.tile.{op}({operands})
{shared_move}        lhs_mat = pl.tile.move({send_source}, target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.move({send_source}, target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(lhs_mat, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(rhs_mat, target_memory=pl.Mem.Right)
        result = pl.tile.matmul(lhs, rhs)
        stored = pl.tile.store(result, [0, 0], out)
        return stored
""")


def _assignments(body: ir.SeqStmts, op_name: str) -> list[tuple[ir.Var, ir.Call]]:
    name = ir.get_op(op_name).name
    return [
        (stmt.var, stmt.value)
        for stmt in body.stmts
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call) and stmt.value.op.name == name
    ]


def _pushes(body: ir.SeqStmts) -> list[ir.Call]:
    name = ir.get_op("tile.tpush_to_aic").name
    return [
        stmt.expr
        for stmt in body.stmts
        if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call) and stmt.expr.op.name == name
    ]


@pytest.mark.parametrize(
    ("op", "reversed_operands"), [("mul", False), ("mul", True), ("add", True), ("sub", False)]
)
@pytest.mark.parametrize(
    ("ascend_backend", "shared_repack", "repack_count"),
    [
        pytest.param(BackendType.Ascend950, False, 2, id="a5-per-push-nz"),
        pytest.param(BackendType.Ascend950, True, 1, id="a5-explicit-shared-nz"),
        pytest.param(BackendType.Ascend910, False, 0, id="a2a3-flat"),
    ],
    indirect=["ascend_backend"],
)
def test_two_vec_to_mat_transfers(
    ascend_backend: BackendType, shared_repack: bool, repack_count: int, op: str, reversed_operands: bool
) -> None:
    """Track logical transfers, layout conversions, and physical reuse independently."""
    dtype = "FP16" if ascend_backend == BackendType.Ascend910 else "BF16"
    program = _two_vec_to_mat_transfers(
        shared_repack, dtype=dtype, op=op, reversed_operands=reversed_operands
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        lowered = ir.PassManager.get_strategy().run_passes(program)

    [aic] = [fn.body for fn in lowered.functions.values() if fn.func_type == ir.FunctionType.AIC]
    [aiv_fn] = [fn for fn in lowered.functions.values() if fn.func_type == ir.FunctionType.AIV]
    aiv = aiv_fn.body
    helpers = [
        function for function in lowered.functions.values() if function.func_type == ir.FunctionType.VF
    ]
    bundle = codegen.PTOCodegen().generate_bundle(ir.Program([aiv_fn, *helpers], aiv_fn.name, lowered.span))
    pto = bundle.caller_source
    assert len(helpers) == int(shared_repack)
    if helpers:
        (copy_writer,) = bundle.helpers
        assert "pto.vmi.vgather " in copy_writer.source and "pto.vmi.vload " not in copy_writer.source
        assert "pto.vmi.vstore " in copy_writer.source

    assert f"pto.tcolexpand{op} " in pto
    assert f"pto.t{op} " not in pto
    assert isinstance(aic, ir.SeqStmts)
    assert isinstance(aiv, ir.SeqStmts)

    (lhs_pop, _), (rhs_pop, _) = _assignments(aic, "tile.tpop_from_aiv")
    (lhs, lhs_move), (rhs, rhs_move) = _assignments(aic, "tile.move")
    [(result, matmul)] = _assignments(aic, "tile.matmul")
    [(_, store)] = _assignments(aic, "tile.store")
    assert lhs_move.args[0].same_as(lhs_pop)
    assert rhs_move.args[0].same_as(rhs_pop)
    assert matmul.args[0].same_as(lhs)
    assert matmul.args[1].same_as(rhs)
    assert store.args[0].same_as(result)

    if ascend_backend == BackendType.Ascend910:
        # Ascend910 dispatches both lanes. The inactive lane uses empty tiles
        # but must match the active lane's transfer count and order.
        [dispatch] = [stmt for stmt in aiv.stmts if isinstance(stmt, ir.IfStmt)]
        assert not _pushes(aiv)
        branches = (dispatch.then_body.stmts, dispatch.else_body.stmts)
    else:
        branches = (aiv,)

    for lane, branch in enumerate(branches):
        [(product, arithmetic)] = _assignments(branch, f"tile.col_expand_{op}")
        (matrix, _), (row, _) = _assignments(branch, "tile.load" if lane == 0 else "tile.create")
        assert arithmetic.args[0].same_as(matrix)
        assert arithmetic.args[1].same_as(row)
        repacks = _assignments(branch, "tile.move")
        if helpers:
            (helper,) = helpers
            repacks += [
                (stmt.var, stmt.value)
                for stmt in branch.stmts
                if isinstance(stmt, ir.AssignStmt)
                and isinstance(stmt.value, ir.Call)
                and stmt.value.op.name == helper.name
            ]

        pushes = _pushes(branch)
        assert len(repacks) == repack_count
        assert len(pushes) == 2
        for packed, move in repacks:
            assert move.args[0].same_as(product)
            assert isinstance(packed.type, ir.TileType)
            view = packed.type.get_effective_tile_view()
            assert view.blayout == ir.TileLayout.col_major
            assert view.slayout == ir.TileLayout.row_major

        # Each implicit A5 conversion has its own SSA result. Their lifetimes
        # are disjoint, so the PYPTO planner can reuse the same Vec storage.
        if repack_count == 2:
            (first, _), (second, _) = repacks
            assert not first.same_as(second)
            assert isinstance(first.type, ir.TileType) and isinstance(second.type, ir.TileType)
            first_ref, second_ref = first.type.memref, second.type.memref
            assert first_ref is not None and second_ref is not None
            assert first_ref.base_.same_as(second_ref.base_)
            assert ir.structural_equal(first_ref.byte_offset_, second_ref.byte_offset_)
            sources = (first, second)
        elif repack_count == 1:
            [(packed, _)] = repacks
            sources = (packed, packed)
        else:
            assert isinstance(product.type, ir.TileType)
            assert product.type.get_effective_tile_view().slayout == ir.TileLayout.none_box
            sources = (product, product)
        for push, source in zip(pushes, sources, strict=True):
            assert push.args[0].same_as(source)


def _place_shared_nz_move(program: ir.Program, compact: ir.CompactMode) -> ir.Program:
    [function] = program.functions.values()
    assert isinstance(function.body, ir.SeqStmts)
    [(product, _)] = _assignments(function.body, "tile.col_expand_mul")
    assert isinstance(product.type, ir.TileType)
    packed_type = ir.TileType(
        product.type.shape,
        product.type.dtype,
        tile_view=ir.TileView(
            blayout=ir.TileLayout.col_major, slayout=ir.TileLayout.row_major, compact=compact
        ),
        memory_space=ir.MemorySpace.Vec,
    )
    packed = ir.Var("packed", packed_type, product.span)
    move = ir.get_op("tile.move")
    pack = ir.Call(
        move,
        [product],
        {
            "target_memory": ir.MemorySpace.Vec,
            "blayout": ir.TileLayout.col_major,
            "slayout": ir.TileLayout.row_major,
        },
        packed_type,
        product.span,
    )
    statements: list[ir.Stmt] = []
    replaced = 0
    for stmt in function.body.stmts:
        if not isinstance(stmt, ir.AssignStmt):
            statements.append(stmt)
            continue
        if stmt.var.same_as(product):
            statements.extend([stmt, ir.AssignStmt(packed, pack, stmt.span)])
        elif (
            isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == move.name
            and stmt.value.args[0].same_as(product)
        ):
            call = stmt.value
            statements.append(
                ir.AssignStmt(stmt.var, ir.Call(move, [packed], call.kwargs, call.type, call.span), stmt.span)
            )
            replaced += 1
        else:
            statements.append(stmt)
    assert replaced == 2
    rewritten = ir.Function(
        function.name,
        list(zip(function.params, function.param_directions, strict=True)),
        function.return_types,
        ir.SeqStmts(statements, function.body.span),
        function.span,
        type=function.func_type,
        level=function.level,
        role=function.role,
        attrs=function.attrs,
    )
    return ir.Program([rewritten], program.name, program.span)


def _compile_shared_nz_pair(padded: bool) -> tuple[str, str]:
    prefix, layout_resolution, suffix = (passes.PassPipeline() for _ in range(3))
    current = prefix
    for stage in ir.PassManager.get_strategy().passes:
        current.add_pass(stage)
        if stage.get_name() == "InferTileMemorySpace":
            current = layout_resolution
        elif stage.get_name() == "ResolveBackendOpLayouts":
            current = suffix

    compact = ir.CompactMode.row_plus_one if padded else ir.CompactMode.null
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        front = prefix.run(_two_vec_to_mat_transfers(False, size=128))
        shared_front = _place_shared_nz_move(front, compact)
        [before_fn] = shared_front.functions.values()
        assert isinstance(before_fn.body, ir.SeqStmts)
        [before] = [var for var, _ in _assignments(before_fn.body, "tile.move") if var.name_hint == "packed"]
        private = suffix.run(layout_resolution.run(front))
        shared_layout = layout_resolution.run(shared_front)
        [function] = shared_layout.functions.values()
        assert isinstance(function.body, ir.SeqStmts)
        [(packed, pack)] = [
            (var, call) for var, call in _assignments(function.body, "tile.move") if var.name_hint == "packed"
        ]
        assert isinstance(packed.type, ir.TileType) and isinstance(pack.type, ir.TileType)
        assert ir.structural_equal(before.type, packed.type)
        assert ir.structural_equal(packed.type, pack.type)
        assert packed.type.get_effective_tile_view().compact == compact
        shared = suffix.run(shared_layout)

    emitted: list[str] = []
    for lowered, shared_route in [(private, False), (shared, True)]:
        [aiv] = [fn for fn in lowered.functions.values() if fn.func_type == ir.FunctionType.AIV]
        [aic] = [fn for fn in lowered.functions.values() if fn.func_type == ir.FunctionType.AIC]
        assert isinstance(aiv.body, ir.SeqStmts)
        moves = _assignments(aiv.body, "tile.move")
        pushes = _pushes(aiv.body)
        assert len(moves) == (1 if shared_route else 2) and len(pushes) == 2
        for index, push in enumerate(pushes):
            packed, _ = moves[0 if shared_route else index]
            assert push.args[0].same_as(packed) and isinstance(packed.type, ir.TileType)
            ref = packed.type.memref
            assert ref is not None and isinstance(ref.byte_offset_, ir.ConstInt)
            assert ref.byte_offset_.value % 32 == 0
            assert ref.size_ == 128 * 128 * 2 + (256 if shared_route and padded else 0)
        aic_pto = codegen.PTOCodegen().generate(
            ir.Program([aic], aic.name, lowered.span), emit_source_loc=False
        )
        [reservation] = [line for line in aic_pto.splitlines() if "pto.reserve_buffer" in line]
        assert "size = 65536," in reservation
        aiv_pto = codegen.PTOCodegen().generate(
            ir.Program([aiv], aiv.name, lowered.span), emit_source_loc=False
        )
        assert aiv_pto.count("pto.tmov ") == len(moves)
        transfer_lines = [line for line in aiv_pto.splitlines() if "pto.tpush_to_aic(" in line]
        assert len(transfer_lines) == 2
        assert all(
            ("{split = 0}" in line and ("compact=2" in line) == (shared_route and padded))
            for line in transfer_lines
        )
        emitted.append(
            codegen.PTOCodegen().generate(
                ir.Program([aic, aiv], lowered.name, lowered.span), emit_source_loc=False
            )
        )
    return emitted[0], emitted[1]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("padded", [False, True], ids=["plain", "row_plus_one"])
def test_shared_nz_materialized_after_memory_inference(ascend_backend: BackendType, padded: bool) -> None:
    assert ascend_backend == BackendType.Ascend950
    _compile_shared_nz_pair(padded)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("padded", [False, True], ids=["plain", "row_plus_one"])
def test_shared_nz_materialized_after_memory_inference_ptoas(
    ascend_backend: BackendType, padded: bool, tmp_path
) -> None:
    assert ascend_backend == BackendType.Ascend950
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    private, shared = _compile_shared_nz_pair(padded)
    for pto, name in [(private, "private"), (shared, "shared")]:
        cpp = pto_backend._compile_pto_module(pto, name, str(tmp_path))
        # Both programs retain the Mat-to-Left and Mat-to-Right moves.
        assert cpp.count("TMOV(") == (4 if name == "private" else 3)
        assert cpp.count("TPUSH<") == 2
        assert ("CompactMode::RowPlusOne" in cpp) == (name == "shared" and padded)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
