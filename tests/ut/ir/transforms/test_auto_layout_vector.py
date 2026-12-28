# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""AutoLayout vector selection through mixed lowering and PTO code generation."""

import re
from collections import defaultdict
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

from tests.auto_layout_cases import coverage, emit, materialize, pipeline, probe_path

_DIRECT_TRANSFER = "auto_layout_direct_flat_transfer"
_TILE_MOVE = ir.get_op("tile.move").name


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("swaps", "pinned", "expected"), [(2, False, 0), (3, False, 1), (2, True, 2)])
@pytest.mark.parametrize("rows", [32, 64])
def test_transpose_views_pipeline(
    ascend_backend: BackendType, tmp_path: Path, swaps: int, pinned: bool, expected: int, rows: int
) -> None:
    """Use the normal passes and check the actual native transposes and moves."""
    shape = (rows, 64) if swaps == 2 else (64, rows)
    out_type = f"pl.Tensor[{list(shape)}, pl.BF16]"
    mirror_type = f"pl.Tensor[[64, {rows}], pl.BF16]"
    mirror_param = f", mirror: pl.Out[{mirror_type}]" if pinned else ""
    returned = f"tuple[{out_type}, {mirror_type}]" if pinned else out_type
    chain = []
    source = "source"
    for i in range(swaps):
        result = f"transposed_{i}"
        chain.append(f"        {result} = pl.tile.transpose({source}, axis1=0, axis2=1)")
        source = result
    if pinned:
        chain.append("        side = pl.tile.add(transposed_0, transposed_0)")
        chain.append("        saved = pl.tile.store(side, [0, 0], mirror)")
    body = "\n".join(chain)
    return_values = "stored, saved" if pinned else "stored"
    program = pl.parse_program(f"""
@pl.program
class Transposes:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, a: pl.Tensor[[{rows}, 64], pl.BF16], out: pl.Out[{out_type}]{mirror_param}
    ) -> {returned}:
        source = pl.tile.load(a, [0, 0], [{rows}, 64], target_memory=pl.Mem.Vec)
{body}
        stored = pl.tile.store({source}, [0, 0], out)
        return {return_values}
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        default_manager = PassManager.get_strategy(OptimizationStrategy.Default)
        default, default_bytes = emit(default_manager.run_passes(program))
        auto, auto_bytes = emit(PassManager.get_strategy(OptimizationStrategy.AutoLayout).run_passes(program))
    assert default.caller_source.count("pto.ttrans ") == swaps
    assert auto.caller_source.count("pto.ttrans ") == expected
    assert "pto.tmov " not in auto.caller_source
    if expected == 0:
        assert auto_bytes == rows * 64 * 2 < default_bytes
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(auto.caller_source, "transpose", str(tmp_path))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("g_first", [False, True])
@pytest.mark.parametrize(
    "operation", [None, "precise_log", "log", "sqrt"], ids=["none", "unproved-log", "native-log", "sqrt"]
)
def test_transpose_views_independent_memory_domains(
    ascend_backend: BackendType, tmp_path: Path, g_first: bool, operation: str | None
) -> None:
    """Pin only the kernel whose arithmetic has unknown scratch."""
    # Functions are analyzed in name order, so swap the prefixes to exercise both orders.
    f, g = ("z_f", "a_g") if g_first else ("a_f", "z_g")

    def kernel(name: str, finish_op: str | None = None) -> str:
        if finish_op == "precise_log":
            finish = "        result = pl.tile.log(second, high_precision=True)\n"
        else:
            finish = f"        result = pl.tile.{finish_op}(second)\n" if finish_op else ""
        result = "result" if finish_op else "second"
        return f"""
    @pl.function(type=pl.FunctionType.InCore)
    def {name}(self, a: pl.Tensor[[32, 64], pl.FP32], out: pl.Out[pl.Tensor[[32, 64], pl.FP32]]
    ) -> pl.Tensor[[32, 64], pl.FP32]:
        tile = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        first = pl.tile.transpose(tile, axis1=0, axis2=1)
        second = pl.tile.transpose(first, axis1=0, axis2=1)
{finish}        return pl.tile.store({result}, [0, 0], out)
"""

    header = "@pl.program\nclass Transposes:\n"
    program = pl.parse_program(header + kernel(f) + kernel(g, operation))
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        prefix = pipeline(manager.passes[:boundary])
        snapshot = prefix.run(program)
        selected = manager.passes[boundary](snapshot)
        if operation == "precise_log":
            ordinary_g, selected_g = snapshot[g], selected[g]
            assert ordinary_g is not None and selected_g is not None
            ir.assert_structural_equal(ordinary_g, selected_g)
            alone = prefix.run(pl.parse_program(header + kernel(g, operation)))
            ir.assert_structural_equal(alone, manager.passes[boundary](alone))
        if operation == "precise_log" and g_first:
            clean = prefix.run(pl.parse_program(header + kernel(f) + kernel(g)))
        bundle, _ = emit(selected, pipeline(manager.passes[boundary + 1 :]))
    assert bundle.caller_source.count("pto.ttrans ") == (2 if operation == "precise_log" else 0)
    if operation is not None:
        instruction = "log" if operation == "precise_log" else operation
        assert bundle.caller_source.count(f"pto.t{instruction} ") == 1
    if operation == "precise_log" and g_first:
        source = tmp_path / "input.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        probe = probe_path()
        rows = coverage(probe, source, "Ascend950")
        (log,) = [row for row in rows["site"] if row["op"] == ir.get_op("tile.log").name]
        assert rows["pinned_domain"] == [{"region": log["region"], "function": g}]
        assert {row["scope"] for row in rows["limit"]} == {"effective", "pinned", "inventory"}
        assert rows["capacity_solve"][0]["feasible"] == "1"
        assert any(
            row["plan"] == "probe_selected" and row["evidence"] == "scratch" and row["site"] == log["id"]
            for row in rows["memory_blocker"]
        )
        output = tmp_path / "forced.msgpack"
        transpose = ir.get_op("tile.transpose").name
        first, second = [row["id"] for row in rows["site"] if row["function"] == g and row["op"] == transpose]
        (original_output,) = [
            row["output_layout"] for row in rows["choice"] if row["site"] == second and row["declared"] == "1"
        ]
        # Force both views while supplying log with its original layout.
        forced = [
            f"{row['site']}={row['id']}"
            for row in rows["choice"]
            if row["declared"] == "0"
            and (row["site"] == first or (row["site"] == second and row["output_layout"] == original_output))
        ]
        assert len(forced) == 2
        with pytest.raises(AssertionError, match="Assignment violates numeric layout constraints"):
            materialize(probe, source, output, "Ascend950", "forced", *forced, mode="buffer")
        # g comes first, so removing log after its transposes preserves their site IDs.
        ir.serialize_to_file(clean, str(source))
        forced_program, _ = materialize(probe, source, output, "Ascend950", "forced", *forced, mode="buffer")
        assert str(forced_program).count("pl.tile.transpose_view(") == 2
        ir.serialize_to_file(alone, str(source))
        single = coverage(probe, source, "Ascend950")
        assert single["solve"][0]["numerically_feasible"] == "1"
        assert single["capacity_solve"][0]["status"] == "unknown_lifetime"
        assert "capacity_choice" not in single


def _transfers(width: int = 16, *, pad: bool = True, split: bool = False) -> ir.Program:
    # The two Vec tiles each produce one receipt. The shorter valid window
    # starts at a variable GM offset and has a runtime row bound.
    left = "pl.tile.fillpad(x)" if pad else "x"
    right = "pl.tile.fillpad(w)" if pad else "w"
    split_attr = 'pl.func_attr({"split": pl.SplitMode.UP_DOWN})' if split else ""
    return pl.parse_program(f"""
@pl.program
class Transfers:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[16, 8], pl.BF16],
        b: pl.Tensor[[32, 8], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        batches: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[16, 32], pl.FP32]:
        {split_attr}
        total = pl.tile.full([16, 32], pl.FP32, 0.0)
        for batch in pl.range(batches):
            for k in pl.pipeline(4, stage=1):
                x = pl.tile.load(a, [0, k], [16, {width}], [valid_rows, 1], target_memory=pl.Mem.Vec)
                w = pl.tile.load(b, [0, k], [32, {width}], [32, 1], target_memory=pl.Mem.Vec)
                x_pad = {left}
                w_pad = {right}
                x_full = pl.tile.set_validshape(x_pad, 16, {width})
                w_full = pl.tile.set_validshape(w_pad, 32, {width})
                w_mat = pl.tile.move(w_full, target_memory=pl.Mem.Mat)
                w_transposed = pl.tile.transpose_view(w_mat)
                lhs = pl.tile.move(x_full, target_memory=pl.Mem.Left)
                rhs = pl.tile.move(w_transposed, target_memory=pl.Mem.Right)
                dot = pl.tile.matmul(lhs, rhs)
                partial = pl.tile.move(dot, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major,
                                       slayout=pl.TileLayout.none_box)
                total = pl.tile.add(total, partial)
        return pl.tile.store(total, [0, 0], out)
""")


def _loop_contracts(
    program: ir.Program,
) -> list[tuple[ir.ForKind, dict[str, object], int, ir.HardwareLoopPolicy]]:
    function = program["kernel"]
    assert function is not None
    block = function.body
    assert isinstance(block, ir.SeqStmts)
    (outer,) = [stmt for stmt in block.stmts if isinstance(stmt, ir.ForStmt)]
    (inner,) = [stmt for stmt in outer.body.stmts.stmts if isinstance(stmt, ir.ForStmt)]
    return [
        (loop.kind, loop.attrs, len(loop.iter_args), loop.hardware_loop_policy) for loop in (outer, inner)
    ]


def _direct_routes(rows: dict[str, list[list[str]]]) -> list[str]:
    work: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for site, choice, _, action, lowering, *_ in rows["action"]:
        work[site, choice].append((action, lowering))
    demands: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for site, choice, tensor, layout, _ in rows["demand"]:
        demands[site, choice].append((tensor, layout))
    ordinary = {row[0]: row[1] for row in rows["choice"] if row[2] == "1"}
    return [
        f"{site}={choice}"
        for (site, choice), actions in work.items()
        if actions == [("transfer", "typed_call")]
        and work[site, ordinary[site]] == [("repack", "explicit"), ("transfer", "keep_original")]
        and demands[site, choice] == demands[site, ordinary[site]]
    ]


def _pushes(pto: str) -> list[str]:
    return [line for line in pto.splitlines() if "pto.tpush_to_aic(" in line]


def _payloads(pto: str) -> list[tuple[str, str]]:
    payloads = []
    for push in _pushes(pto):
        shape = re.search(r"dtype=bf16, rows=(\d+), cols=(\d+)", push)
        assert shape and "split = 0" in push, push
        payloads.append((shape[1], shape[2]))
    return payloads


def _repacks(pto: str) -> int:
    return sum("pto.tmov " in line and line.count("loc=vec, dtype=bf16") == 2 for line in pto.splitlines())


def _assert_tile_mode(program: ir.Program) -> None:
    vector = program["kernel_aiv"]
    assert vector is not None and vector.ir_stage == ir.FunctionIRStage.Functional


class _StaleDirectMarker(ir.IRMutator):
    """Attach the compiler-owned marker without the analysis that normally proves it."""

    def __init__(self) -> None:
        super().__init__()
        self.marked = 0

    def visit_call(self, op: ir.Call) -> ir.Expr:
        if op.op.name == _TILE_MOVE and isinstance(op.type, ir.TileType):
            src = op.args[0].type
            if (
                isinstance(src, ir.TileType)
                and src.memory_space == ir.MemorySpace.Vec
                and op.type.memory_space in (ir.MemorySpace.Mat, ir.MemorySpace.Left)
            ):
                self.marked += 1
                return ir.Call(
                    op.op,
                    op.args,
                    op.kwargs,
                    {**op.attrs, _DIRECT_TRANSFER: True},
                    op.type,
                    op.span,
                )
        return super().visit_call(op)


class _DirectMarkers(ir.IRVisitor):
    def __init__(self, program: ir.Program) -> None:
        super().__init__()
        self.count = 0
        self.visit_program(program)

    def visit_call(self, op: ir.Call) -> None:
        if op.attrs.get(_DIRECT_TRANSFER, False):
            assert op.op.name == _TILE_MOVE
            self.count += 1
        super().visit_call(op)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_nested_transfers_default(ascend_backend: BackendType) -> None:
    """The default strategy still lowers the two original Vec repacks."""
    with passes.PassContext([], enable_buffer_ir=True):
        default = PassManager.get_strategy()
        split = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
        snapshot = pipeline(default.passes[:split]).run(_transfers())
        assert "AutoLayout" not in default.pass_names
        assert [kind for kind, *_ in _loop_contracts(snapshot)] == [
            ir.ForKind.Sequential,
            ir.ForKind.Pipeline,
        ]
        lowered = pipeline(default.passes[split:]).run(snapshot)
        _assert_tile_mode(lowered)
        pto, _ = emit(lowered)
    assert len(_pushes(pto.caller_source)) == 2
    assert _repacks(pto.caller_source) == 2


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_nested_transfers_materialized(ascend_backend: BackendType, tmp_path: Path) -> None:
    """Padded single-panel Vec -> Mat/Left removes precisely the selected adapters."""
    probe = probe_path()
    source = tmp_path / "input.msgpack"
    with passes.PassContext([], enable_buffer_ir=True):
        default = PassManager.get_strategy()
        opt_in = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        split = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
        assert opt_in.pass_names == [*default.pass_names[:split], "AutoLayout", *default.pass_names[split:]]
        snapshot = pipeline(default.passes[:split]).run(_transfers())
        ir.serialize_to_file(snapshot, str(source))
        declared, rows = materialize(
            probe, source, tmp_path / "declared.msgpack", "Ascend950", "declared", mode="buffer"
        )
        ir.assert_structural_equal(snapshot, declared, enable_auto_mapping=True)
        assert _DirectMarkers(declared).count == 0
        routes = _direct_routes(rows)
        assert len(routes) == 2
        control = _loop_contracts(snapshot)
        suffix = pipeline(default.passes[split:])
        ordinary, _ = emit(declared, suffix)
        assert sorted(_payloads(ordinary.caller_source)) == [("16", "16"), ("32", "16")]
        for expected, forced in ((1, routes[:1]), (0, routes)):
            selected, rows = materialize(
                probe,
                source,
                tmp_path / f"selected{expected}.msgpack",
                "Ascend950",
                "forced",
                *forced,
                mode="buffer",
            )
            assert _loop_contracts(selected) == control
            assert _DirectMarkers(selected).count == len(forced)
            lowered = suffix.run(selected)
            _assert_tile_mode(lowered)
            bundle, actual_vec = emit(lowered)
            pto = bundle.caller_source
            assert _repacks(pto) == expected
            assert _payloads(pto) == _payloads(ordinary.caller_source)
            assert sum("blayout=row_major, slayout=none_box" in push for push in _pushes(pto)) == len(forced)
            assert [line for line in pto.splitlines() if "slot_num" in line] == [
                line for line in ordinary.caller_source.splitlines() if "slot_num" in line
            ]
            ring = re.search(r"pto\.aiv_initialize_pipe.*slot_size = (\d+), slot_num = (\d+)", pto)
            assert ring and [int(row[2]) for row in rows["reserve_c2v"]] == [int(ring[1]) * int(ring[2])]
            assert all(
                memory != "Vec" or evidence != "storage"
                for _, _, memory, evidence, _ in rows["memory_unknown"]
            )
            assert 0 < actual_vec <= max(int(row[4]) for row in rows["capacity"] if row[2] == "Vec")
            if find_ptoas_binary() is not None:
                cpp = pto_backend._compile_pto_module(pto, f"transfer{expected}", str(tmp_path))
                pushes = [
                    line for line in cpp.splitlines() if "TPUSH<" in line and "Tile<TileType::Vec" in line
                ]
                assert len(pushes) == 2
                assert sum(
                    "BLayout::RowMajor" in push and "SLayout::NoneBox" in push for push in pushes
                ) == len(forced)
        optimized_program = opt_in.run_passes(_transfers())
        _assert_tile_mode(optimized_program)
        optimized, _ = emit(optimized_program)
    assert _repacks(optimized.caller_source) == 0


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("width", "pad", "split"),
    [(32, True, False), (16, False, False), (16, True, True)],
    ids=["multiple_panels", "missing_padding", "split"],
)
def test_direct_transfer_withholds_unsupported_routes(
    ascend_backend: BackendType, tmp_path: Path, width: int, pad: bool, split: bool
) -> None:
    probe = probe_path()
    with passes.PassContext([], enable_buffer_ir=True):
        default = PassManager.get_strategy()
        capture = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
        snapshot = pipeline(default.passes[:capture]).run(_transfers(width, pad=pad, split=split))
        source = tmp_path / "input.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        _, rows = materialize(
            probe, source, tmp_path / "declared.msgpack", "Ascend950", "declared", mode="buffer"
        )
        assert not _direct_routes(rows)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("width", "pad"), [(32, True), (16, False)], ids=["multiple_panels", "stale_padding"]
)
def test_expand_revalidates_transfer_marker(ascend_backend: BackendType, width: int, pad: bool) -> None:
    with passes.PassContext([], enable_buffer_ir=True):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
        snapshot = pipeline(manager.passes[:boundary]).run(_transfers(width, pad=pad))
        stale = _StaleDirectMarker()
        marked = stale.visit_program(snapshot)
        assert stale.marked == 2
        bundle, _ = emit(marked, pipeline(manager.passes[boundary:]))
    assert len(_pushes(bundle.caller_source)) == 2
    assert _repacks(bundle.caller_source) == 2


@pytest.mark.parametrize(
    ("ascend_backend", "width", "offset", "direct"),
    [
        (BackendType.Ascend950, 16, "0, 16", True),
        (BackendType.Ascend950, 32, "0, 0", False),
        (BackendType.Ascend950, 16, "0, 1", False),
        (BackendType.Ascend950, 16, "row, 0", False),
        (BackendType.Ascend910, 16, "0, 16", False),
    ],
    indirect=["ascend_backend"],
    ids=["aligned", "multiple_panels", "unaligned_column", "unproved_row", "a2a3"],
)
def test_direct_transfer_from_full_load(
    ascend_backend: BackendType, tmp_path: Path, width: int, offset: str, direct: bool
) -> None:
    program = pl.parse_program(f"""
@pl.program
class LoadTransfer:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[32, 32], pl.BF16],
        b: pl.Tensor[[{width}, 64], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        row: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        x = pl.tile.load(a, [{offset}], [16, {width}], target_memory=pl.Mem.Vec)
        w = pl.tile.load(b, [0, 0], [{width}, 64], target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(x, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(w, target_memory=pl.Mem.Right)
        return pl.tile.store(pl.tile.matmul(lhs, rhs), [0, 0], out)
""")
    target = "Ascend950" if ascend_backend == BackendType.Ascend950 else "Ascend910"
    with passes.PassContext([], enable_buffer_ir=True):
        manager = PassManager.get_strategy()
        capture = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
        snapshot = pipeline(manager.passes[:capture]).run(program)
        source = tmp_path / "load.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        chosen, rows = materialize(
            probe_path(), source, tmp_path / "selected.msgpack", target, "solver", mode="buffer"
        )
        assert len(_direct_routes(rows)) == int(direct)
        assert _DirectMarkers(chosen).count == int(direct)
        if ascend_backend == BackendType.Ascend910:
            return

        suffix = pipeline(manager.passes[capture:])
        ordinary, _ = emit(snapshot, suffix)
        assert _repacks(ordinary.caller_source) == 1
        if not direct:
            stale = _StaleDirectMarker()
            chosen = stale.visit_program(snapshot)
            assert stale.marked == 1
        actual, _ = emit(chosen, suffix)
        assert _payloads(actual.caller_source) == _payloads(ordinary.caller_source) == [("16", str(width))]
        assert _repacks(actual.caller_source) == int(not direct)


def _matrix_loop(
    schedule: str, width: int = 512, *, outer_setup: str = "", reader_setup: str = "", reader: str = "receipt"
) -> ir.Program:
    body = {
        "generated_k": """
        result = pl.tile.matmul(scaled, rhs_mat)
        return pl.tile.store(result, [0, 0], out)
""",
        "authored_k": f"""
        receipt = pl.tile.move(scaled, target_memory=pl.Mem.Mat)
        seed = pl.tile.create([16, 64], dtype=pl.FP32, target_memory=pl.Mem.Acc)
{outer_setup}
        for k, (acc,) in pl.pipeline(0, {width}, 256, stage=2, init_values=(seed,)):
{reader_setup}
            left = pl.tile.extract({reader}, 0, k, [16, 256], target_memory=pl.Mem.Left)
            right = pl.tile.extract(rhs_mat, k, 0, [256, 64], target_memory=pl.Mem.Right)
            update = pl.tile.matmul_acc(acc, left, right, init_cond=(k == 0))
            result = pl.yield_(update)
        return pl.tile.store(result, [0, 0], out)
""",
        "authored_n": """
        receipt = pl.tile.move(scaled, target_memory=pl.Mem.Mat)
        left = pl.tile.move(receipt, target_memory=pl.Mem.Left)
        for n in pl.range(0, 64, 32):
            right = pl.tile.extract(rhs_mat, 0, n, [512, 32], target_memory=pl.Mem.Right)
            result = pl.tile.matmul(left, right)
            out = pl.tile.store(result, [0, n], out)
        return out
""",
    }[schedule]
    return pl.parse_program(f"""
@pl.program
class MatrixLoop:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        lhs: pl.Tensor[[16, {width}], pl.BF16],
        scale: pl.Tensor[[1, {width}], pl.BF16],
        rhs: pl.Tensor[[{width}, 64], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        lhs_vec = pl.tile.load(lhs, [0, 0], [16, {width}], target_memory=pl.Mem.Vec)
        scale_vec = pl.tile.load(scale, [0, 0], [1, {width}], target_memory=pl.Mem.Vec)
        rhs_mat = pl.tile.load(rhs, [0, 0], [{width}, 64], target_memory=pl.Mem.Mat)
        scaled = pl.tile.mul(lhs_vec, scale_vec)
{body}
""")


def _matrix_loop_schedule(program: ir.Program) -> tuple[ir.ForKind, int, int] | None:
    kernel = program["kernel"]
    assert kernel is not None and isinstance(kernel.body, ir.SeqStmts)
    loops = [stmt for stmt in kernel.body.stmts if isinstance(stmt, ir.ForStmt)]
    if not loops:
        return None
    (loop,) = loops
    assert isinstance(loop.stop, ir.ConstInt) and isinstance(loop.step, ir.ConstInt)
    return loop.kind, loop.stop.value, loop.step.value


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("schedule", "width"),
    [("generated_k", k) for k in (256, 512, 768, 1024, 2048)] + [("authored_k", 512), ("authored_n", 512)],
)
def test_auto_layout_preserves_matrix_loop_schedule(
    ascend_backend: BackendType, tmp_path: Path, schedule: str, width: int
) -> None:
    """Changing the transfer input keeps the original receipt and scheduled Cube work."""
    reduction = schedule != "authored_n" and width > 256
    expected = (ir.ForKind.Pipeline, width, 256) if reduction else None
    if schedule == "authored_n":
        expected = (ir.ForKind.Sequential, 64, 32)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(_matrix_loop(schedule, width))
        assert _matrix_loop_schedule(snapshot) == expected
        selected = manager.passes[boundary](snapshot)
        assert _matrix_loop_schedule(selected) == expected
        suffix = pipeline(manager.passes[boundary + 1 :])
        lowered = suffix.run(selected)
        _assert_tile_mode(lowered)
        bundle, _ = emit(lowered)
        ordinary, _ = emit(snapshot, suffix)
    pto = bundle.caller_source
    assert "pto.tmatmul " in pto
    assert ("pto.tmatmul.acc " in pto) == reduction
    assert len(_pushes(pto)) == 1

    if schedule != "authored_n":
        assert _repacks(ordinary.caller_source) == 1 and _repacks(pto) == 0
        assert len(bundle.helpers) == 1
        invariant_ops = (
            "pto.textract",
            "pto.tmatmul",
            "pto.tstore",
            "pto.tpop_from_aiv",
            "pto.tfree_from_aiv",
            "slot_num",
        )
        assert [line for line in pto.splitlines() if any(op in line for op in invariant_ops)] == [
            line for line in ordinary.caller_source.splitlines() if any(op in line for op in invariant_ops)
        ]

    if reduction:
        source = tmp_path / "input.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        rows = coverage(probe_path(), source, "Ascend950")
        assert rows["function"] == [{"region": "0", "name": "kernel", "planner": "PyPTO", "lowering": "tile"}]
        (transfer,) = [
            row for row in rows["site"] if row["op"] == _TILE_MOVE and row["ordinary_binding"] == "borrowed"
        ]
        (receipt,) = [row["id"] for row in rows["tensor"] if row["definition_site"] == transfer["id"]]
        (reader,) = [row["site"] for row in rows["use"] if row["tensor"] == receipt and row["fixed"] == "1"]
        (extract,) = [row for row in rows["site"] if row["id"] == reader]
        assert extract["op"] == ir.get_op("tile.extract").name and extract["enclosing_site"]
        assert extract["scratch_unknown"] == "0" and extract["readable_result"] == "0"
        assert int(extract["ordinary_bytes"]) == 16 * 256 * 2
        (accumulate,) = [row for row in rows["site"] if row["op"] == ir.get_op("tile.matmul_acc").name]
        assert accumulate["scratch_unknown"] == "0" and accumulate["readable_result"] == "0"
        assert accumulate["ordinary_alias"] == "0" and not accumulate["ordinary_bytes"]
        assert rows["solve"][0]["numerically_feasible"] == "1"
        (selected_transfer,) = [
            row for row in rows["choice"] if row["site"] == transfer["id"] and row["probe_selected"] == "1"
        ]
        assert selected_transfer["declared"] == "0" and selected_transfer["output_layout"] == "0"
        assert {row["memory"] for row in rows["memory_unknown"] if row["evidence"] == "stage_storage"} == {
            "Left",
            "Right",
        }
        pop = re.search(r"(%[\w.]+) = pto\.tpop_from_aiv", pto)
        assert pop and f"pto.textract ins({pop[1]}," in pto
        assert pto.rindex(f"pto.textract ins({pop[1]},") < pto.index("pto.tfree_from_aiv")
        assert "extract_buf" not in pto
        acc_addresses = r"pto\.alloc_tile addr = (%\w+).*loc=acc"
        assert set(re.findall(acc_addresses, pto)) == set(re.findall(acc_addresses, ordinary.caller_source))
        assert len(set(re.findall(acc_addresses, pto))) == 1


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("outer_setup", "reader_setup", "reader"),
    [
        (
            "",
            "            transposed = pl.tile.transpose_view(receipt)\n"
            "            alias = pl.tile.transpose_view(transposed)",
            "alias",
        ),
        (
            "        transposed = pl.tile.transpose_view(receipt)\n"
            "        alias = pl.tile.transpose_view(transposed)",
            "",
            "alias",
        ),
        ("", "            pl.system.barrier(pipe=pl.PipeType.M)", "receipt"),
    ],
    ids=["inner_alias", "outer_alias", "opaque_effect"],
)
def test_auto_layout_keeps_unproved_captured_receipt(
    ascend_backend: BackendType, tmp_path: Path, outer_setup: str, reader_setup: str, reader: str
) -> None:
    """An alias or unclassified effect prevents changing the captured handoff."""
    with passes.PassContext([], enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(
            _matrix_loop("authored_k", outer_setup=outer_setup, reader_setup=reader_setup, reader=reader)
        )
        selected = manager.passes[boundary](snapshot)
        ir.assert_structural_equal(selected, snapshot)
    source = tmp_path / "input.msgpack"
    ir.serialize_to_file(snapshot, str(source))
    rows = coverage(probe_path(), source, "Ascend950")
    (transfer,) = [
        row for row in rows["site"] if row["op"] == _TILE_MOVE and row["ordinary_binding"] == "borrowed"
    ]
    assert transfer["offered"] == "3" and transfer["choices"] == "1"
    if reader == "alias":
        (receipt,) = [row["id"] for row in rows["tensor"] if row["definition_site"] == transfer["id"]]
        alias_sites = {
            row["id"] for row in rows["site"] if row["op"] == ir.get_op("tile.transpose_view").name
        }
        assert any(row["tensor"] == receipt and row["site"] in alias_sites for row in rows["use"])


@pytest.mark.parametrize(
    ("ascend_backend", "dtype", "saturation", "has_scratch", "buffer_selected", "rank", "choices"),
    [
        (BackendType.Ascend950, "FP16", "off", False, False, 2, 3),
        (BackendType.Ascend950, "FP16", "on", False, False, 2, 0),
        (BackendType.Ascend950, "BF16", "off", False, False, 1, 0),
        (BackendType.Ascend910, "FP16", "off", False, True, 2, 0),
        (BackendType.Ascend910, "INT16", "off", True, False, 2, 0),
        (BackendType.Ascend910, "INT16", "on", False, False, 2, 0),
    ],
    ids=["a5-flat-reader", "a5-saturating", "a5-rank-one", "a2a3-buffer", "a2a3-scratch", "a2a3-saturating"],
    indirect=["ascend_backend"],
)
def test_auto_layout_fixed_cast_emission(
    ascend_backend: BackendType,
    tmp_path: Path,
    dtype: str,
    saturation: str,
    has_scratch: bool,
    buffer_selected: bool,
    rank: int,
    choices: int,
) -> None:
    """The ordinary cast stays unchanged while the selected lowering owns its scratch decision."""
    shape, origin = ([32], [0]) if rank == 1 else ([16, 32], [0, 0])
    output_shape = [1, 32] if rank == 1 else shape
    stored = "pl.tile.reshape(converted, [1, 32])" if rank == 1 else "converted"
    program = pl.parse_program(f"""
@pl.program
class Cast:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        src: pl.Tensor[{shape}, pl.FP32],
        out: pl.Out[pl.Tensor[{output_shape}, pl.{dtype}]],
    ) -> pl.Tensor[{output_shape}, pl.{dtype}]:
        tile = pl.tile.load(src, {origin}, {shape}, target_memory=pl.Mem.Vec)
        converted = pl.tile.cast(tile, target_type=pl.{dtype}, mode="rint", saturation_mode="{saturation}")
        return pl.tile.store({stored}, [0, 0], out)
""")
    source = tmp_path / "input.msgpack"
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        ir.serialize_to_file(snapshot, str(source))
        selected = manager.passes[boundary](snapshot)
        ir.assert_structural_equal(snapshot, selected)
        lowered = pipeline(manager.passes[boundary + 1 :]).run(selected)
        kernel = lowered["kernel"]
        assert kernel is not None
        assert (kernel.ir_stage == ir.FunctionIRStage.Buffer) == buffer_selected
        bundle, _ = emit(lowered)
    target = "Ascend950" if ascend_backend == BackendType.Ascend950 else "Ascend910"
    rows = coverage(probe_path(), source, target)
    (function,) = rows["function"]
    assert function["planner"] == "PyPTO"
    assert function["lowering"] == ("tile" if target == "Ascend950" else "pending")
    (cast,) = [row for row in rows["site"] if row["op"] == ir.get_op("tile.cast").name]
    assert cast["choices"] == str(choices)
    assert int(cast["ordinary_bytes"]) == (64 if rank == 1 else 1024)
    assert cast["scratch_unknown"] == str(int(has_scratch))
    assert cast["readable_result"] == str(int(target == "Ascend950" and dtype == "FP16"))
    if rank == 1:
        assert not cast["access"]
    (tcvt,) = [line for line in bundle.caller_source.splitlines() if "pto.tcvt " in line]
    assert ("tcvt_tmp_view" in tcvt) == has_scratch
    assert f"satmode = #pto<saturation_mode {saturation.upper()}>" in tcvt


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("columns", [64, 48], ids=["full_row", "partial_row"])
def test_auto_layout_rank_one_bias_storage(ascend_backend: BackendType, tmp_path: Path, columns: int) -> None:
    """The original rank-one GM partition and its reshaped Vec row keep their physical backing."""
    program = pl.parse_program(f"""
@pl.program
class Bias:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        matrix: pl.Tensor[[16, 64], pl.FP32],
        bias: pl.Tensor[[128], pl.BF16],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        offset = pl.tile.get_block_idx() % 2 * 64
        data = pl.tile.load(matrix, [0, 0], [16, 64], [16, {columns}], target_memory=pl.Mem.Vec)
        vector = pl.tile.load(bias, [offset], [64], [{columns}], target_memory=pl.Mem.Vec)
        converted = pl.tile.cast(vector, target_type=pl.FP32, mode="round")
        row = pl.tile.reshape(converted, [1, 64])
        result = pl.tile.col_expand_add(data, row)
        return pl.tile.store(result, [0, 0], out)
""")
    source = tmp_path / "bias.msgpack"
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        ir.serialize_to_file(snapshot, str(source))
        selected = manager.passes[boundary](snapshot)
        ir.assert_structural_equal(snapshot, selected)
        if columns == 64:
            bundle, _ = emit(selected, pipeline(manager.passes[boundary + 1 :]))
            pto = bundle.caller_source
            assert re.search(r"pto\.partition_view .*offsets = \[%\w+\].*partition_tensor_view<64xbf16>", pto)
            cast = re.search(r"pto\.tcvt .*outs\((%[\w.]+) :", pto)
            broadcast = re.search(r"pto\.tcolexpandadd ins\(%[\w.]+, (%[\w.]+) :", pto)
            assert cast and broadcast
            allocations = dict(re.findall(r"(%[\w.]+) = pto\.alloc_tile addr = (%\w+)", pto))
            assert allocations[cast[1]] == allocations[broadcast[1]]

    rows = coverage(probe_path(), source, "Ascend950")
    (bias_tensor,) = [row for row in rows["tensor"] if row["dtype"] == "BF16" and row["shape"] == "64"]
    (load,) = [row for row in rows["site"] if row["id"] == bias_tensor["definition_site"]]
    (add,) = [row for row in rows["site"] if row["op"] == ir.get_op("tile.col_expand_add").name]
    assert load["op"] == ir.get_op("tile.load").name
    for site, footprint in ((load, 128), (add, 4096)):
        assert site["offered"] == "0" and site["readable_result"] == "0"
        assert site["scratch_unknown"] == ("0" if columns == 64 else "1")
        assert site["ordinary_bytes"] == (str(footprint) if columns == 64 else "")


def _dn_store_kernels(
    *, pinned: bool = False, unproved: bool = False, mixed: bool = False, dtype: str = "FP16"
) -> ir.Program:
    out = f"pl.Tensor[[32, 144], pl.{dtype}, pl.TensorView(stride=[1, 32], layout=pl.DN)]"
    mirror = ", mirror: pl.Out[pl.Tensor[[16, 128], pl.FP16]]" if mixed else ""
    side = "\n        saved = pl.tile.store(result, [0, 0], mirror)" if mixed else ""
    result_type = f"tuple[{out}, pl.Tensor[[16, 128], pl.FP16]]" if mixed else out
    returned = "stored, saved" if mixed else "stored"

    def kernel(name: str, pitch: int, blocker: str = "") -> str:
        return f"""
    @pl.function(type=pl.FunctionType.InCore)
    def {name}(self, a: pl.Tensor[[128, {pitch}], pl.{dtype}], out: pl.Out[{out}]{mirror}) -> {result_type}:
        source = pl.tile.load(a, [0, 0], [128, 16], target_memory=pl.Mem.Vec)
        result = pl.tile.transpose(source, axis1=0, axis2=1){side}
        stored = pl.tile.store(result, [16, 8], out)
{blocker}        return {returned}
"""

    header = "@pl.program\nclass DnStore:\n"
    problem = ""
    if pinned:
        problem = kernel("blocked", 16, "        unused = pl.tile.log(source, high_precision=True)\n")
    elif unproved:
        problem = f"""
    @pl.function(type=pl.FunctionType.InCore)
    def blocked(self, a: pl.Tensor[[16, 129], pl.FP16], out: pl.Out[{out}]) -> {out}:
        source = pl.tile.load(a, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
        return pl.tile.store(source, [16, 8], out)
"""
    return pl.parse_program(header + problem + kernel("eligible", 16))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("case", "dtype"),
    [
        ("plain", "FP16"),
        ("plain", "FP32"),
        ("plain", "BF16"),
        ("plain", "INT16"),
        ("plain", "INT32"),
        ("mixed", "FP16"),
        ("pinned", "FP16"),
        ("unproved", "FP16"),
    ],
)
def test_dn_store_selection(ascend_backend: BackendType, tmp_path: Path, case: str, dtype: str) -> None:
    program = _dn_store_kernels(
        pinned=case == "pinned", unproved=case == "unproved", mixed=case == "mixed", dtype=dtype
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        default = PassManager.get_strategy(OptimizationStrategy.Default)
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = auto.pass_names.index("AutoLayout")
        snapshot = pipeline(auto.passes[:boundary]).run(program)
        selected = auto.passes[boundary](snapshot)
        source = tmp_path / "dn_snapshot.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        declared, ordinary = materialize(
            probe_path(), source, tmp_path / "declared.msgpack", "Ascend950", "declared"
        )
        ir.assert_structural_equal(declared, snapshot, enable_auto_mapping=True)
        assert len(ordinary["selected_copy"]) == (2 if case == "pinned" else 1)
        if case in ("pinned", "unproved"):
            original_blocked, selected_blocked = snapshot["blocked"], selected["blocked"]
            assert original_blocked is not None and selected_blocked is not None
            ir.assert_structural_equal(original_blocked, selected_blocked, enable_auto_mapping=True)
        if case == "mixed":
            original_eligible, selected_eligible = snapshot["eligible"], selected["eligible"]
            assert original_eligible is not None and selected_eligible is not None
            ir.assert_structural_equal(original_eligible, selected_eligible, enable_auto_mapping=True)
        else:
            assert str(selected["eligible"]).count("pl.tile.transpose_view(") == 1
            assert "pl.tile.transpose(" not in str(selected["eligible"])
        if case == "plain":
            rows = coverage(probe_path(), source, "Ascend950")
            (transpose,) = [row["id"] for row in rows["site"] if row["op"] == "tile.transpose"]
            (choice,) = [
                row["id"] for row in rows["choice"] if row["site"] == transpose and row["declared"] == "0"
            ]
            forced, chosen = materialize(
                probe_path(),
                source,
                tmp_path / "forced.msgpack",
                "Ascend950",
                "forced",
                f"{transpose}={choice}",
            )
            ir.assert_structural_equal(forced, selected, enable_auto_mapping=True)
            assert not chosen["selected_copy"]
        if case == "unproved":
            return
        default_bundle, _ = emit(default.run_passes(program))
        auto_bundle, _ = emit(auto.run_passes(program))
    default_pto = default_bundle.caller_source
    auto_pto = auto_bundle.caller_source
    assert default_pto.count("pto.tstore ") == auto_pto.count("pto.tstore ") == (1 if case == "plain" else 2)
    total = {"plain": (2, 0), "mixed": (2, 2), "pinned": (4, 2)}
    assert (default_pto.count("pto.ttrans "), auto_pto.count("pto.ttrans ")) == total[case]
    assert "pto.tmov " not in default_pto and "pto.tmov " not in auto_pto
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(default_pto, "dn_default", str(tmp_path))
        pto_backend._compile_pto_module(auto_pto, "dn_auto", str(tmp_path))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("binding", ["direct", "misaligned", "wide_tail"])
def test_dn_store_final_binding(ascend_backend: BackendType, tmp_path: Path, binding: str) -> None:
    # A 16x96 tile is a legal DN TSTORE input. The same row-major tile
    # cannot be repaired by wide TTRANS because its final issue reads 128 lanes.
    direct = binding == "direct"
    misaligned = binding == "misaligned"
    cols = 128 if misaligned else 96
    shape = f"[{cols}, 16]" if direct else f"[16, {cols}]"
    bind = "        column = pl.tile.transpose_view(source)\n" if direct else ""
    operand = "column" if direct else "source"
    row = 1 if misaligned else 16
    out = f"pl.Tensor[[48, {cols + 16}], pl.BF16, pl.TensorView(stride=[1, 48], layout=pl.DN)]"
    program = pl.parse_program(f"""
@pl.program
class DnBinding:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[{shape}, pl.BF16], out: pl.Out[{out}]) -> {out}:
        source = pl.tile.load(a, [0, 0], {shape}, target_memory=pl.Mem.Vec)
{bind}        return pl.tile.store({operand}, [{row}, 8], out)
""")
    with passes.PassContext([], enable_buffer_ir=False):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            lowered = PassManager.get_strategy(strategy).run_passes(program)
            if not direct:
                with pytest.raises(ValueError, match=r"A5 tile[.]store from Vec to DN requires"):
                    emit(lowered)
                continue
            bundle, _ = emit(lowered)
            assert "pto.ttrans " not in bundle.caller_source
            (store,) = [line for line in bundle.caller_source.splitlines() if "pto.tstore " in line]
            assert "blayout=col_major, slayout=none_box" in store
            if find_ptoas_binary() is not None:
                pto_backend._compile_pto_module(
                    bundle.caller_source, f"direct_{strategy.name}", str(tmp_path)
                )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_padded_dn_vector_store_keeps_physical_pitch(ascend_backend: BackendType, tmp_path: Path) -> None:
    dn = "pl.Tensor[[7, 1], pl.FP32, pl.TensorView(stride=[1, 7], layout=pl.DN)]"
    program = pl.parse_program(f"""
@pl.program
class PaddedDnStore:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: {dn}, out: pl.Out[{dn}]) -> {dn}:
        value: pl.Tile[[7, 1], pl.FP32, pl.Mem.Vec,
                       pl.TileView(stride=[1, 8], blayout=pl.TileLayout.col_major)] = pl.tile.load(
            x, [0, 0], [7, 1], target_memory=pl.Mem.Vec
        )
        return pl.tile.store(value, [0, 0], out)
""")
    with passes.PassContext([], enable_buffer_ir=False):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            bundle, _ = emit(PassManager.get_strategy(strategy).run_passes(program))
            (store,) = [line for line in bundle.caller_source.splitlines() if "pto.tstore " in line]
            assert "rows=8, cols=1" in store and "blayout=col_major" in store
            assert "!pto.partition_tensor_view<7x1xf32>" in store
            if find_ptoas_binary() is not None:
                pto_backend._compile_pto_module(
                    bundle.caller_source, f"padded_{strategy.name}", str(tmp_path)
                )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_dn_store_shared_assign_and_eval(ascend_backend: BackendType, tmp_path: Path) -> None:
    out = "pl.Tensor[[48, 128], pl.FP16, pl.TensorView(stride=[1, 48], layout=pl.DN)]"
    program = pl.parse_program(f"""
@pl.program
class SharedStore:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, a: pl.Tensor[[16, 128], pl.FP16], b: pl.Tensor[[128, 16], pl.FP16], out: pl.Out[{out}]
    ) -> {out}:
        x = pl.tile.load(a, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
        y = pl.tile.load(b, [0, 0], [128, 16], target_memory=pl.Mem.Vec)
        t = pl.tile.transpose(y, axis1=0, axis2=1)
        first = pl.tile.store(x, [0, 0], out)
        second = pl.tile.store(t, [16, 0], first)
        pl.tile.store(x, [32, 0], second)
        return second
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        default = PassManager.get_strategy(OptimizationStrategy.Default)
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = auto.pass_names.index("AutoLayout")
        snapshot = pipeline(auto.passes[:boundary]).run(program)
        source = tmp_path / "shared_snapshot.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        _, chosen = materialize(probe_path(), source, tmp_path / "chosen.msgpack", "Ascend950", "solver")
        assert [row[2] for row in chosen["selected_copy"]] == ["2"]
        default_bundle, _ = emit(default.run_passes(program))
        auto_bundle, _ = emit(auto.run_passes(program))
    assert (
        default_bundle.caller_source.count("pto.tstore ")
        == auto_bundle.caller_source.count("pto.tstore ")
        == 3
    )
    assert default_bundle.caller_source.count("pto.ttrans ") == 3
    assert auto_bundle.caller_source.count("pto.ttrans ") == 1
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(auto_bundle.caller_source, "shared_dn_store", str(tmp_path))


def _ordinary_acc_delivery(
    shape: tuple[int, int],
    layout: str,
    dn_store: bool,
    *,
    stride: int | None = None,
    aliased: bool = False,
    accumulate: bool = False,
    neighbor: str = "",
    inline_neighbor: str = "",
    reader: str = "store",
    dtype: str = "FP16",
) -> ir.Program:
    rows, cols = shape
    late_peer = reader == "max_late"
    if late_peer:
        reader = "max_left"
    kwargs = {
        "implicit": "",
        "nd": ", blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box",
        "stale_nd": (
            ", blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box,"
            ' attrs={"__compiler_inferred_acc_to_vec_layout": True}'
        ),
        "partial": ", blayout=pl.TileLayout.col_major",
        "dn": ", blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.none_box",
    }[layout]
    view = f", pl.TensorView(stride=[1, {stride or rows}], layout=pl.TensorLayout.DN)" if dn_store else ""
    extra = "        acc = pl.tile.matmul_acc(acc, a, b)\n" if accumulate else ""
    alias = "        aliased = receipt\n" if aliased else ""
    stored_value = "aliased" if aliased else "receipt"
    sink = {
        "store": f"        stored = pl.tile.store({stored_value}, [0, 0], out)",
        "abs": (
            f"        magnitude = pl.tile.abs({stored_value})\n"
            "        stored = pl.tile.store(magnitude, [0, 0], out)"
        ),
        "log": (
            f"        transformed = pl.tile.log({stored_value})\n"
            "        stored = pl.tile.store(transformed, [0, 0], out)"
        ),
        "max_left": (
            f"        maximum = pl.tile.maximum({stored_value}, peer)\n"
            "        stored = pl.tile.store(maximum, [0, 0], out)"
        ),
        "max_right": (
            f"        maximum = pl.tile.maximum(peer, {stored_value})\n"
            "        stored = pl.tile.store(maximum, [0, 0], out)"
        ),
        "min_left": (
            f"        minimum = pl.tile.minimum({stored_value}, peer)\n"
            "        stored = pl.tile.store(minimum, [0, 0], out)"
        ),
        "min_right": (
            f"        minimum = pl.tile.minimum(peer, {stored_value})\n"
            "        stored = pl.tile.store(minimum, [0, 0], out)"
        ),
        "max_create": (
            f"        peer = pl.tile.create([{rows}, {cols}], pl.FP32, target_memory=pl.Mem.Vec)\n"
            f"        maximum = pl.tile.maximum({stored_value}, peer)\n"
            "        stored = pl.tile.store(maximum, [0, 0], out)"
        ),
        "max_repeat": (
            f"        maximum = pl.tile.maximum({stored_value}, {stored_value})\n"
            "        stored = pl.tile.store(maximum, [0, 0], out)"
        ),
        "max_alias": (
            "        alias = peer\n"
            f"        maximum = pl.tile.maximum({stored_value}, alias)\n"
            "        stored = pl.tile.store(maximum, [0, 0], out)"
        ),
        "pinned_abs": (
            f'        magnitude: pl.Tile[[{rows}, {cols}], pl.FP32, pl.MemRef("known"), pl.Mem.Vec,'
            " pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)]"
            f" = pl.tile.abs({stored_value})\n"
            "        stored = pl.tile.store(magnitude, [0, 0], out)"
        ),
        "mixed_pointwise": (
            "        panel = pl.tile.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)\n"
            "        boxed = pl.tile.move(panel, pl.Mem.Vec, blayout=pl.TileLayout.col_major,"
            " slayout=pl.TileLayout.row_major)\n"
            f"        mixed = pl.tile.add({stored_value}, boxed)\n"
            "        stored = pl.tile.store(mixed, [0, 0], out)"
        ),
        "two_stores": (
            f"        stored = pl.tile.store({stored_value}, [0, 0], out)\n"
            f"        pl.tile.store({stored_value}, [0, 0], stored)"
        ),
    }[reader]
    has_peer = reader in {"max_left", "max_right", "max_alias", "min_left", "min_right"}
    other = f"other: pl.Tensor[[{rows}, {cols}], pl.FP32], " if has_peer else ""
    peer = (
        f"        peer = pl.tile.load(other, [0, 0], [{rows}, {cols}], target_memory=pl.Mem.Vec)\n"
        if has_peer
        else ""
    )
    out_type = f"pl.Tensor[[{rows}, {cols}], pl.FP32{view}]"
    mirror_type = f"pl.Tensor[[{rows}, 64], pl.FP16]"
    mirror = f", mirror: pl.Out[{mirror_type}]" if inline_neighbor else ""
    result_type = f"tuple[{out_type}, {mirror_type}]" if inline_neighbor else out_type
    result_values = "stored, mirrored" if inline_neighbor else "stored"
    inline_work = ""
    if inline_neighbor:
        computation = {
            "transpose": """
        first = pl.tile.transpose(vec, axis1=0, axis2=1)
        second = pl.tile.transpose(first, axis1=0, axis2=1)
""",
            "pointwise": f"""
        second: pl.Tile[
            [{rows}, 64], pl.FP16, pl.MemRef("known"), pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.row_plus_one),
        ] = pl.tile.mul(vec, vec)
""",
        }[inline_neighbor]
        inline_work = f"""
        vec = pl.tile.load(x, [0, 0], [{rows}, 64], target_memory=pl.Mem.Vec)
{computation}
        mirrored = pl.tile.store(second, [0, 0], mirror)
"""
    return pl.parse_program(f"""
@pl.program
class AccPipe:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, x: pl.Tensor[[{rows}, 64], pl.{dtype}], y: pl.Tensor[[64, {cols}], pl.{dtype}],
        {other}out: pl.Out[{out_type}]{mirror},
    ) -> {result_type}:
{"" if late_peer else peer}{inline_work}{peer if late_peer else ""}
        a = pl.tile.load(x, [0, 0], [{rows}, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(y, [0, 0], [64, {cols}], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(a, b)
{extra}        receipt = pl.tile.move(acc, pl.Mem.Vec{kwargs})
{alias}{sink}
        return {result_values}
{neighbor}
""")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("layout", "rows", "cols", "dn_store"),
    [
        ("implicit", 64, 128, True),
        ("nd", 64, 128, True),
        ("dn", 64, 128, True),
        ("stale_nd", 64, 128, True),
        ("implicit", 32, 64, False),
    ],
)
@pytest.mark.parametrize("dtype", ["FP16", "BF16", "FP32"])
def test_ordinary_acc_to_vec_delivery(
    ascend_backend: BackendType, tmp_path: Path, layout: str, rows: int, cols: int, dn_store: bool, dtype: str
) -> None:
    program = _ordinary_acc_delivery((rows, cols), layout, dn_store, dtype=dtype)
    ir.assert_structural_equal(program, pl.parse_program(ir.python_print(program)), enable_auto_mapping=True)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        default = PassManager.get_strategy(OptimizationStrategy.Default)
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = auto.pass_names.index("AutoLayout")
        snapshot = pipeline(default.passes[:boundary]).run(program)
        ir.assert_structural_equal(snapshot, pipeline(auto.passes[:boundary]).run(program))
        ir.assert_structural_equal(
            snapshot, pl.parse_program(ir.python_print(snapshot)), enable_auto_mapping=True
        )
        ir.assert_structural_equal(snapshot, default.passes[boundary - 1](snapshot))
        for manager in (default, auto):
            bundle, _ = emit(manager.run_passes(program))
            pto = bundle.caller_source
            selects_dn = layout == "dn" or (
                manager.strategy == OptimizationStrategy.AutoLayout and layout == "implicit" and dn_store
            )
            # The equally priced delivery modes transfer the same payload.
            # The DN endpoint avoids the separate transpose when the store can use it.
            assert pto.count("pto.ttrans ") == int(dn_store and not selects_dn)
            assert pto.count("pto.tstore ") == 1
            assert pto.count("pto.tpush_to_aiv(") == 1
            assert pto.count("pto.tfree_from_aic") == 1
            (pop,) = [line for line in pto.splitlines() if "pto.tpop_from_aic" in line]
            assert ("blayout=col_major" if selects_dn else "blayout=row_major") in pop
            first_read = "pto.ttrans " if dn_store and not selects_dn else "pto.tstore "
            assert pto.index(pop) < pto.index(first_read) < pto.index("pto.tfree_from_aic")
            assert pto.count("layout = nz2dn, quant = no_convert, relu = no_relu") == 2 * int(selects_dn)
            if find_ptoas_binary() is not None:
                pto_backend._compile_pto_module(pto, f"{layout}_{manager.strategy.name}", str(tmp_path))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("case", ["partial_pin", "view_pin", "alias", "unsupported_stride", "accumulate"])
@pytest.mark.parametrize("dtype", ["FP16", "BF16", "FP32"])
def test_cube_receipt_normalization_preserves_unproved_layouts(
    ascend_backend: BackendType, case: str, dtype: str
) -> None:
    program = _ordinary_acc_delivery(
        (64, 128),
        "partial" if case == "partial_pin" else "implicit",
        True,
        stride=72 if case == "unsupported_stride" else None,
        aliased=case == "alias",
        accumulate=case == "accumulate",
        dtype=dtype,
    )
    if case == "view_pin":
        # The printer includes an explicit result view. Removing its
        # serialized provenance yields an authored annotation.
        text = ir.python_print(program)
        without_inference = text.replace(', attrs={"__compiler_inferred_acc_to_vec_layout": True}', "")
        assert text != without_inference
        program = pl.parse_program(without_inference)
    manager = PassManager.get_strategy(OptimizationStrategy.Default)
    boundary = manager.pass_names.index("NormalizeCubeToVecReceipts")
    with passes.PassContext([], enable_buffer_ir=True):
        inferred = pipeline(manager.passes[:boundary]).run(program)
        ir.assert_structural_equal(inferred, manager.passes[boundary](inferred))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("dtype", ["FP16", "BF16", "FP32"])
def test_ordinary_cube_receipt_preserves_independent_selection(
    ascend_backend: BackendType, tmp_path: Path, dtype: str
) -> None:
    neighbor = """
    @pl.function(type=pl.FunctionType.InCore)
    def neighbor(
        self, data: pl.Tensor[[32, 64], pl.FP32], out: pl.Out[pl.Tensor[[32, 64], pl.FP32]]
    ) -> pl.Tensor[[32, 64], pl.FP32]:
        value = pl.tile.load(data, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        first = pl.tile.transpose(value, axis1=0, axis2=1)
        second = pl.tile.transpose(first, axis1=0, axis2=1)
        stored = pl.tile.store(second, [0, 0], out)
        return stored
"""
    program = _ordinary_acc_delivery((64, 128), "implicit", True, neighbor=neighbor, dtype=dtype)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        default, _ = emit(PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program))
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        auto, _ = emit(manager.run_passes(program))
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        source = tmp_path / "source.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        recovered, report = materialize(
            probe_path(),
            source,
            tmp_path / "recovered.msgpack",
            "Ascend950",
            "retry",
            "kernel",
            mode="buffer",
        )
        retried, _ = emit(recovered, pipeline(manager.passes[boundary + 1 :]))
    assert default.caller_source.count("pto.ttrans ") == 3
    assert auto.caller_source.count("pto.ttrans ") == 0
    assert auto.caller_source.count("layout = nz2dn, quant = no_convert, relu = no_relu") == 2
    # The Vec rejection is attributed to the original mixed kernel. The
    # independent function keeps its two views and the fallback repairs once.
    assert report["preflight"] == [["2", "0", "1"]]
    assert retried.caller_source.count("pto.ttrans ") == 1
    assert retried.caller_source.count("pto.tstore ") == 2
    assert retried.caller_source.count("pto.tpush_to_aiv(") == 1
    assert retried.caller_source.count("pto.tpop_from_aic") == 1
    assert retried.caller_source.count("pto.tfree_from_aic") == 1
    assert "nz2dn" not in retried.caller_source


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("rows,cols", [(64, 128), (32, 64)])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("buffer", [True, False])
def test_fixed_contraction_and_accumulator_reuse(
    ascend_backend: BackendType, tmp_path: Path, rows: int, cols: int, accumulate: bool, buffer: bool
) -> None:
    program = _ordinary_acc_delivery(
        (rows, cols), "nd" if accumulate else "implicit", not accumulate, accumulate=accumulate
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=buffer):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        path = tmp_path / "input.msgpack"
        ir.serialize_to_file(snapshot, str(path))
        records = coverage(probe_path(), path, "Ascend950", mode="buffer" if buffer else "tile")
        bundle, _ = emit(snapshot, pipeline(manager.passes[boundary:]))
        if accumulate:
            dn = _ordinary_acc_delivery((rows, cols), "implicit", True, accumulate=True)
            for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
                lowered = PassManager.get_strategy(strategy).run_passes(dn)
                with pytest.raises(ValueError, match=r"A5 tile[.]store from Vec to DN requires"):
                    emit(lowered)

    (contraction,) = [row for row in records["contraction"] if row["accumulator"] == ""]
    assert (contraction["left"], contraction["right"]) == ("0", "1")
    assert (contraction["left_axis"], contraction["right_axis"], contraction["extent"]) == ("1", "0", "64")
    (product,) = [s for s in records["site"] if s["id"] == contraction["site"]]
    assert product["op"] == "tile.matmul" and product["readable_result"] == "1"
    assert product["ordinary_binding"] == "owned" and int(product["ordinary_bytes"]) == rows * cols * 4
    assert product["choices"] == product["priced"] == product["scratch_unknown"] == "0"
    tensors = {t["id"]: t for t in records["tensor"]}
    inputs = [u for u in records["use"] if u["site"] == product["id"]]
    assert [(u["slot"], tensors[u["tensor"]]["memory"], u["initialized"]) for u in inputs] == [
        ("0", "Left", "1"),
        ("1", "Right", "1"),
    ]
    (acc,) = [t for t in tensors.values() if t["definition_site"] == product["id"]]
    assert (
        acc["memory"] == "Acc" and acc["dtype"] == "FP32" and acc["initialized_shape"] == f"{rows} x {cols}"
    )
    assert bundle.caller_source.count("pto.tmatmul ") == 1
    assert bundle.caller_source.count("pto.tmatmul.acc ") == int(accumulate)
    if accumulate:
        (update,) = [s for s in records["site"] if s["op"] == "tile.matmul_acc"]
        assert update["ordinary_alias"] == "0" and update["readable_result"] == "0"
        assert update["access"] == "contraction" and update["choices"] == "0"
        (accumulation,) = [row for row in records["contraction"] if row["site"] == update["id"]]
        assert (accumulation["accumulator"], accumulation["left"], accumulation["right"]) == ("0", "1", "2")
        (reused,) = [t for t in tensors.values() if t["definition_site"] == update["id"]]
        assert reused["fresh"] == "0" and reused["initialized_shape"] == acc["initialized_shape"]
        (prior,) = [u for u in records["use"] if u["site"] == update["id"] and u["slot"] == "0"]
        assert prior["tensor"] == acc["id"] and prior["initialized"] == "1"
        assert "nz2dn" not in bundle.caller_source
    else:
        (receipt,) = [s for s in records["site"] if s["ordinary_binding"] == "borrowed"]
        assert receipt["choices"] == receipt["priced"] == "2"
        assert "nz2dn" in bundle.caller_source and "pto.ttrans " not in bundle.caller_source


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("layout", ["implicit", "nd"])
@pytest.mark.parametrize("rows,cols", [(64, 128), (32, 64)])
@pytest.mark.parametrize("dtype", ["FP16", "BF16", "FP32"])
def test_borrowed_cube_receipt_ordinary_budget(
    ascend_backend: BackendType, tmp_path: Path, rows: int, cols: int, layout: str, dtype: str
) -> None:
    program = _ordinary_acc_delivery((rows, cols), layout, True, dtype=dtype)
    probe = probe_path()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        path = tmp_path / "input.msgpack"
        ir.serialize_to_file(snapshot, str(path))
        ledger = coverage(probe, path, "Ascend950")
        # Measure the ordinary path, which always includes this priced repair.
        _, actual = emit(PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program))
    payload = rows * cols * 4
    (copy,) = ledger["borrowed_copy"]
    assert float(copy["weighted_cycles"]) > 0
    assert int(copy["reservation_bytes"]) == 2 * payload
    assert {int(copy[field]) for field in ("covered_bytes", "readable_bytes", "scratch_bytes")} == {payload}
    (ordinary,) = [row for row in ledger["plan"] if row["label"] == "declared"]
    assert ordinary["resolve_status"] == "ok"
    assert ordinary["copies"] == "1"
    (vec,) = [row for row in ledger["capacity"] if row["plan"] == "declared" and row["memory"] == "Vec"]
    assert int(vec["peak_bytes"]) == 4 * payload == actual


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("borrowed", [False, True])
def test_unpriced_store_repair_keeps_physical_work(
    ascend_backend: BackendType, tmp_path: Path, borrowed: bool
) -> None:
    program = (
        _ordinary_acc_delivery((64, 128), "implicit", True, inline_neighbor="transpose")
        if borrowed
        else _dn_store_kernels(mixed=True)
    )
    function = "kernel" if borrowed else "eligible"
    mode = "buffer" if borrowed else "tile"
    payload = 64 * 128 * 4 if borrowed else 16 * 128 * 2
    probe = probe_path()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=borrowed):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        source = tmp_path / "source.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        suffix = pipeline(manager.passes[boundary + 1 :])
        selected, report = materialize(
            probe, source, tmp_path / "selected.msgpack", "Ascend950", "unpriced", mode=mode
        )
        ordinary, _ = materialize(
            probe, source, tmp_path / "ordinary.msgpack", "Ascend950", "unpriced-ordinary", mode=mode
        )
        fallback, fallback_report = materialize(
            probe,
            source,
            tmp_path / "fallback.msgpack",
            "Ascend950",
            "unpriced-fallback",
            function,
            mode=mode,
        )
        ir.assert_structural_equal(
            ordinary, passes.resolve_backend_op_layouts()(snapshot), enable_auto_mapping=True
        )
        fallback_function, original_function = fallback[function], snapshot[function]
        assert fallback_function is not None and original_function is not None
        ir.assert_structural_equal(fallback_function, original_function, enable_auto_mapping=True)
        selected_bundle, _ = emit(selected, suffix)
        fallback_bundle, _ = emit(fallback, suffix)

    for physical in (report, fallback_report):
        (copy,) = physical["retained_copy"]
        assert copy[-3:] == ["1", str(payload), ""]
        (work,) = physical["retained_copy_work"]
        assert work[-2:] == ["repack", ""]
        (scratch,) = physical["retained_copy_scratch"]
        assert scratch[-3:] == [str(payload), "0", "0"]
        assert any(row[1] == "price" and row[0] == copy[3] for row in physical["diagnostic"])
        assert len(physical["selected_copy"]) == 1
        if borrowed:
            (proof,) = physical["retained_copy_external"]
            assert proof[3:7] == ["a5_automatic_c2v", str(2 * payload), str(payload), str(payload)]
            assert proof[-2:] == [copy[3], ""]
            assert [int(row[2]) for row in physical["reserve_c2v"]] == [2 * payload]
        else:
            assert not physical["retained_copy_external"]

    selected_pto, fallback_pto = selected_bundle.caller_source, fallback_bundle.caller_source
    # The ND side reader keeps its original source. Only the DN reader
    # appears in the retained copy's physical work.
    assert selected_pto.count("pto.tstore ") == fallback_pto.count("pto.tstore ") == 2
    assert selected_pto.count("pto.ttrans ") == (1 if borrowed else 2)
    assert fallback_pto.count("pto.ttrans ") == (3 if borrowed else 2)
    if borrowed:
        assert selected_pto.count("pto.tfree_from_aic") == 1
        assert selected_pto.index("pto.ttrans ") < selected_pto.index("pto.tfree_from_aic")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("layout", "reader"),
    [
        ("implicit", "store"),
        ("nd", "store"),
        ("dn", "store"),
        ("implicit", "abs"),
        ("implicit", "log"),
        ("implicit", "max_left"),
        ("implicit", "max_right"),
        ("nd", "max_left"),
        ("nd", "max_right"),
    ],
)
def test_borrowed_cube_receipt_survives_same_kernel_rewrite(
    ascend_backend: BackendType, layout: str, reader: str
) -> None:
    program = _ordinary_acc_delivery(
        (64, 128), layout, reader == "store", inline_neighbor="transpose", reader=reader
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        default = PassManager.get_strategy(OptimizationStrategy.Default)
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = auto.pass_names.index("AutoLayout")
        snapshot = pipeline(auto.passes[:boundary]).run(program)
        selected = auto.passes[boundary](snapshot)
        ordinary, _ = emit(default.run_passes(program))
        optimized, _ = emit(selected, pipeline(auto.passes[boundary + 1 :]))
    # Selecting the two typed views in the same allocation domain retains
    # a single repair for pinned ND and no repair for a direct DN receipt.
    assert ordinary.caller_source.count("pto.ttrans ") == 2 + int(layout != "dn" and reader == "store")
    assert optimized.caller_source.count("pto.ttrans ") == int(layout == "nd" and reader == "store")
    assert optimized.caller_source.count("pto.tpush_to_aiv(") == 1
    assert optimized.caller_source.count("pto.tfree_from_aic") == 1
    assert optimized.caller_source.count("pto.tstore ") == 2
    if reader != "store":
        mnemonic = "max" if reader.startswith("max_") else reader
        assert optimized.caller_source.count(f"pto.t{mnemonic} ") == 1
        assert optimized.caller_source.index(f"pto.t{mnemonic} ") < optimized.caller_source.index(
            "pto.tfree_from_aic"
        )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("rows", "cols"), [(32, 64), (64, 128)])
@pytest.mark.parametrize(
    "reader", ["store", "abs", "log", "max_left", "max_right", "min_left", "min_right", "two_stores"]
)
def test_cube_receipt_native_nd_readers(
    ascend_backend: BackendType, tmp_path: Path, rows: int, cols: int, reader: str
) -> None:
    authored = _ordinary_acc_delivery((rows, cols), "nd", False, reader=reader)
    inferred = _ordinary_acc_delivery((rows, cols), "implicit", False, reader=reader)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        default = PassManager.get_strategy(OptimizationStrategy.Default)
        control, _ = emit(default.run_passes(authored))
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(inferred)
        source = tmp_path / "receipt.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        selected, ledger = materialize(
            probe_path(), source, tmp_path / "selected.msgpack", "Ascend950", "solver"
        )
        inferred_default, _ = emit(default.run_passes(inferred))
        inferred_auto, _ = emit(selected, pipeline(manager.passes[boundary + 1 :]))
        authored_auto, _ = emit(manager.run_passes(authored))

    sites = coverage(probe_path(), source, "Ascend950", mode="tile")["site"]
    (receipt,) = [site for site in sites if site["ordinary_binding"] == "borrowed"]
    assert receipt["offered"] == ("0" if reader == "two_stores" else "2")
    choices = [row for row in ledger["choice"] if row[0] == receipt["id"]]
    assert [row[4] for row in choices if row[3] == "1"] == ([] if reader == "two_stores" else ["0"])
    assert not ledger["selected_copy"]
    arithmetic = {
        "abs": "abs",
        "log": "log",
        "max_left": "maximum",
        "max_right": "maximum",
        "min_left": "minimum",
        "min_right": "minimum",
    }.get(reader)
    if arithmetic:
        (operation,) = [site for site in sites if site["op"] == f"tile.{arithmetic}"]
        demands = [row for row in ledger["demand"] if row[0] == operation["id"]]
        assert len(demands) == (2 if arithmetic in {"maximum", "minimum"} else 1)
        assert all(row[-2:] == ["0", "1"] for row in demands)
        [borrowed] = [row[0] for row in ledger["tensor"] if row[1] == receipt["id"]]
        assert demands[int(reader.endswith("_right"))][2] == borrowed

    for bundle in (control, inferred_default, inferred_auto, authored_auto):
        pto = bundle.caller_source
        assert pto.count("pto.tpush_to_aiv(") == pto.count("pto.tpop_from_aic") == 1
        assert pto.count("pto.tfree_from_aic") == 1
        assert pto.count("pto.tstore ") == (2 if reader == "two_stores" else 1)
        assert "pto.ttrans " not in pto and "nz2dn" not in pto
        if arithmetic:
            mnemonic = {"maximum": "max", "minimum": "min"}.get(arithmetic, arithmetic)
            assert pto.count(f"pto.t{mnemonic} ") == 1
            assert pto.index(f"pto.t{mnemonic} ") < pto.index("pto.tfree_from_aic")
            assert not bundle.helpers


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("reader", ["pinned_abs", "mixed_pointwise", "max_create", "max_repeat", "max_alias"])
def test_cube_receipt_keeps_unsupported_reader_unchanged(ascend_backend: BackendType, reader: str) -> None:
    program = _ordinary_acc_delivery((32, 64), "implicit", False, reader=reader)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        normalize = auto.pass_names.index("NormalizeCubeToVecReceipts")
        before = pipeline(auto.passes[:normalize]).run(program)
        after = auto.passes[normalize](before)
    ir.assert_structural_equal(before, after, enable_auto_mapping=True)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_cube_receipt_withholds_peer_loaded_after_gm_write(ascend_backend: BackendType) -> None:
    program = _ordinary_acc_delivery(
        (64, 128), "implicit", False, reader="max_late", inline_neighbor="transpose"
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        normalize = manager.pass_names.index("NormalizeCubeToVecReceipts")
        before = pipeline(manager.passes[:normalize]).run(program)
        after = manager.passes[normalize](before)
    ir.assert_structural_equal(before, after, enable_auto_mapping=True)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("rows", "cols"), [(64, 128), (32, 64)])
def test_cube_receipt_selection_cost_reversal_and_capacity(
    ascend_backend: BackendType, tmp_path: Path, rows: int, cols: int
) -> None:
    probe = probe_path()
    program = _ordinary_acc_delivery((rows, cols), "implicit", True)
    payload = rows * cols * 4
    ring = 2 * payload
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        source = tmp_path / "receipt.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        suffix = pipeline(manager.passes[boundary + 1 :])
        scenarios = (
            ("direct", 12, 0, 12, True),
            ("repair", 20, 0, 16, False),
            ("pressure", 20, ring, 20, True),
        )
        for label, dn_cost, budget, winner_cost, direct in scenarios:
            selected, report = materialize(
                probe,
                source,
                tmp_path / f"{label}.msgpack",
                "Ascend950",
                "delivery",
                "10",
                str(dn_cost),
                "6",
                str(budget),
                mode="buffer",
            )
            assert report["selection"] == [["delivery", "0", str(winner_cost)]]
            assert len(report["selected_copy"]) == int(not direct)
            assert [int(row[2]) for row in report["reserve_c2v"]] == [ring]
            (capacity,) = [row for row in report["capacity"] if row[2] == "Vec"]
            assert capacity[5] == "ok"
            assert int(capacity[4]) == (ring if direct else 4 * payload)
            if not direct:
                ir.assert_structural_equal(selected, snapshot, enable_auto_mapping=True)
            bundle, actual = emit(selected, suffix)
            pto = bundle.caller_source
            (init,) = [line for line in pto.splitlines() if "pto.aiv_initialize_pipe" in line]
            assert f"slot_size = {payload}, slot_num = 2" in init
            (reserve,) = [line for line in pto.splitlines() if "pto.reserve_buffer" in line]
            assert f"size = {ring}," in reserve
            assert pto.count("pto.tpush_to_aiv(") == 1
            (pop,) = [line for line in pto.splitlines() if "pto.tpop_from_aic" in line]
            assert ("blayout=col_major" if direct else "blayout=row_major") in pop
            assert pto.count("pto.tfree_from_aic") == 1
            assert pto.count("pto.tstore ") == 1
            assert pto.count("pto.ttrans ") == int(not direct)
            assert pto.count("layout = nz2dn, quant = no_convert, relu = no_relu") == 2 * int(direct)
            assert actual == (0 if direct else 4 * payload)
            if find_ptoas_binary() is not None:
                pto_backend._compile_pto_module(pto, f"{label}_delivery", str(tmp_path))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("layout", ["implicit", "nd"])
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
def test_borrowed_cube_receipt_repair_survives_bounded_vf(
    ascend_backend: BackendType, tmp_path: Path, layout: str, strategy: OptimizationStrategy
) -> None:
    program = _ordinary_acc_delivery((64, 128), layout, True, inline_neighbor="pointwise")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(strategy)
        boundary = manager.pass_names.index("ResolveBackendOpLayouts") + 1
        repaired = pipeline(manager.passes[:boundary]).run(program)
        bundle, _ = emit(repaired, pipeline(manager.passes[boundary:]))
    (helper,) = [
        function for function in repaired.functions.values() if function.func_type == ir.FunctionType.VF
    ]
    assert "pl.reg.store(" in str(helper)
    assert f"self.{helper.name}" in str(repaired)
    pto = bundle.caller_source
    assert "pto.tmul " in pto
    assert pto.count("pto.tpush_to_aiv(") == 1
    assert pto.count("pto.tfree_from_aic") == 1
    assert pto.count("pto.tstore ") == 2
    (pop,) = [line for line in pto.splitlines() if "pto.tpop_from_aic" in line]
    receives_nd = "blayout=row_major" in pop
    if layout == "nd" or strategy == OptimizationStrategy.Default:
        assert receives_nd
    transpose = r'pl(?:\.tile\.transpose\(|\._dump\.call\("tile\.transpose",)'
    assert len(re.findall(transpose, str(repaired))) == pto.count("pto.ttrans ") == int(receives_nd)
    if receives_nd:
        assert pto.index("pto.tpop_from_aic") < pto.index("pto.ttrans ") < pto.index("pto.tfree_from_aic")
    if find_ptoas_binary() is not None:
        pto_backend._compile_pto_module(pto, "cube_receipt_with_vf", str(tmp_path))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
