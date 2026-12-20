# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""AutoLayout keeps nested single-panel transfers legal through mixed lowering."""

import re
from collections import defaultdict
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

from tests.auto_layout_cases import emit, materialize, pipeline, probe_path

_DIRECT_TRANSFER = "auto_layout_direct_flat_transfer"
_TILE_MOVE = ir.get_op("tile.move").name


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
        if actions == [("transfer", "direct_flat_transfer")]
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
        split = default.pass_names.index("InferTileMemorySpace") + 1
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
        split = default.pass_names.index("InferTileMemorySpace") + 1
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
        capture = default.pass_names.index("InferTileMemorySpace") + 1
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
        boundary = manager.pass_names.index("InferTileMemorySpace") + 1
        snapshot = pipeline(manager.passes[:boundary]).run(_transfers(width, pad=pad))
        stale = _StaleDirectMarker()
        marked = stale.visit_program(snapshot)
        assert stale.marked == 2
        bundle, _ = emit(marked, pipeline(manager.passes[boundary:]))
    assert len(_pushes(bundle.caller_source)) == 2
    assert _repacks(bundle.caller_source) == 2
