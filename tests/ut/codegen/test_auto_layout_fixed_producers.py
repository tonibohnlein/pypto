# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Fixed load, reduction and contraction evidence through ordinary A5 lowering."""

from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from test_reg_bundle import compile_vf_bundle

from tests.auto_layout_cases import coverage, emit, materialize, pipeline, probe_path


def _dn_input(
    cols: int,
    pinned: bool = False,
    *,
    offset: int = 0,
    direct: bool = False,
    dtype: str = "FP16",
    rows: int = 32,
) -> ir.Program:
    leading = rows + (16 if offset else 0)
    layout = ", blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major" if pinned else ""
    name, target = ("m", "Mat") if direct else ("a", "Vec")
    transfer = "" if direct else f"        m = pl.tile.move(a, target_memory=pl.Mem.Mat{layout})\n"
    return pl.parse_program(f"""
@pl.program
class DNInput:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[{leading}, {cols}], pl.{dtype},
                                  pl.TensorView(stride=[1, {leading}], layout=pl.TensorLayout.DN)],
               b: pl.Tensor[[{cols}, 16], pl.{dtype}], y: pl.Out[pl.Tensor[[{rows}, 16], pl.FP32]]
    ) -> pl.Tensor[[{rows}, 16], pl.FP32]:
        {name} = pl.tile.load(x, [{offset}, 0], [{rows}, {cols}], target_memory=pl.Mem.{target})
{transfer}        rhs = pl.tile.load(b, [0, 0], [{cols}, 16], target_memory=pl.Mem.Mat)
        return pl.tile.store(pl.tile.matmul(m, rhs), [0, 0], y)
""")


def _reduction(rows: int, reduction: str) -> ir.Program:
    return pl.parse_program(f"""
@pl.program
class RowReduction:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[{rows + 16}, 128], pl.FP16], b: pl.Tensor[[128, 64], pl.FP16],
               y: pl.Out[pl.Tensor[[{rows}, 64], pl.FP32]]) -> pl.Tensor[[{rows}, 64], pl.FP32]:
        a = pl.tile.load(x, [16, 0], [{rows}, 128], target_memory=pl.Mem.Vec)
        tmp = pl.tile.create([{rows}, 128], dtype=pl.FP16, target_memory=pl.Mem.Vec)
        coefficient = pl.tile.row_{reduction}(a, tmp)
        product = pl.tile.row_expand_mul(a, coefficient)
        rhs = pl.tile.load(b, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
        return pl.tile.store(pl.tile.matmul(product, rhs), [0, 0], y)
""")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("rows", [16, 32])
@pytest.mark.parametrize("buffer", [True, False])
@pytest.mark.parametrize("operation", ["sum", "max", "min"])
def test_window_and_row_reduction_feed_selected_writer(
    ascend_backend: BackendType, tmp_path: Path, rows: int, buffer: bool, operation: str
) -> None:
    program = _reduction(rows, operation)
    source = tmp_path / "input.msgpack"
    probe = probe_path()
    mode = "buffer" if buffer else "tile"
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=buffer):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        ir.serialize_to_file(snapshot, str(source))
        records = coverage(probe, source, "Ascend950", mode=mode)
        chosen, _ = materialize(probe, source, tmp_path / "chosen.msgpack", "Ascend950", "solver", mode=mode)
        ir.assert_structural_equal(manager.passes[boundary](snapshot), chosen)
        bundle, peak = emit(chosen, pipeline(manager.passes[boundary + 1 :]))
        ordinary, ordinary_peak = emit(
            PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        )

    sites = {s["id"]: s for s in records["site"]}
    tensors = {t["id"]: t for t in records["tensor"]}
    window, rhs = records["load_window"]
    assert window["slot"] == "0" and window["layout"] == "ND" and window["bounded"] == "1"
    assert window["source_shape"] == f"{rows + 16} x 128" and window["offsets"] == "16 x 0"
    assert window["shape"] == window["valid_shape"] == f"{rows} x 128"
    (reduction,) = records["reduction"]
    assert (reduction["input"], reduction["axis"], reduction["scratch"]) == ("0", "1", "1")
    for access in (window, rhs, reduction):
        site = sites[access["site"]]
        assert site["ordinary_binding"] == "owned" and site["readable_result"] == "1"
        assert site["choices"] == site["priced"] == site["offered"] == site["scratch_unknown"] == "0"
    data, scratch = [u for u in records["use"] if u["site"] == reduction["site"]]
    assert data["slot"] == "0" and data["initialized"] == "1" and data["workspace"] == "0"
    assert tensors[data["tensor"]]["definition_site"] == window["site"]
    assert scratch["slot"] == "1" and scratch["workspace"] == "1" and scratch["initialized"] == "0"
    assert tensors[scratch["tensor"]]["shape"] == window["shape"]
    assert int(sites[reduction["site"]]["ordinary_bytes"]) == 2 * rows
    workspace = {w["site"]: int(w["bytes"]) for w in records["ordinary_workspace"]}
    assert workspace[reduction["site"]] == 0
    (reader,) = [s for s in sites.values() if s["op"] == "tile.row_expand_mul"]
    assert reader["offered"] == reader["priced"] == "3"
    (choice,) = [c["id"] for c in records["capacity_choice"] if c["site"] == reader["id"]]
    matrix, coefficient = [
        p for p in records["pointwise_input"] if p["site"] == reader["id"] and p["choice"] == choice
    ]
    assert matrix["tensor"] == data["tensor"] and coefficient["slot"] == "1"
    assert tensors[coefficient["tensor"]]["definition_site"] == reduction["site"]
    assert coefficient["valid_shape"] == f"{rows} x 1"
    # The original input, explicit scratch and column are simultaneously live.
    assert ordinary_peak == rows * (2 * 128 * 2 + 2)
    peaks = {p["plan"]: int(p["peak_bytes"]) for p in records["capacity"] if p["memory"] == "Vec"}
    assert peaks["declared"] == ordinary_peak and peaks["probe_selected"] == peak
    native = f"pto.trow{operation} "
    assert ordinary.caller_source.count(native) == bundle.caller_source.count(native) == 1
    assert "pto.trowexpandmul " in ordinary.caller_source and "pto.trowexpandmul " not in bundle.caller_source
    (helper,) = bundle.helpers
    assert "pto.vmi.vbrc " in helper.source and "pto.vmi.vmul " in helper.source
    assert "pto.tpush_to_aic(" in bundle.caller_source and "pto.tmatmul " in bundle.caller_source
    if find_ptoas_binary() is not None:
        compile_vf_bundle(bundle, tmp_path)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("op", "scratch"), [("max", False), ("sum", False), ("sum", True)])
def test_column_reduction_retains_its_authored_workspace(
    ascend_backend: BackendType, tmp_path: Path, op: str, scratch: bool
) -> None:
    workspace = "        tmp = pl.tile.create([16, 128], pl.FP16, target_memory=pl.Mem.Vec)\n"
    program = pl.parse_program(f"""
@pl.program
class ColumnReduction:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16, 128], pl.FP16],
               y: pl.Out[pl.Tensor[[1, 128], pl.FP16]]) -> pl.Tensor[[1, 128], pl.FP16]:
        x_tile = pl.tile.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
{workspace if scratch else ""}        reduction = pl.tile.col_{op}(x_tile{", tmp" if scratch else ""})
        return pl.tile.store(reduction, [0, 0], y)
""")
    manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
    boundary = manager.pass_names.index("AutoLayout")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        path = tmp_path / "column.msgpack"
        ir.serialize_to_file(snapshot, str(path))
        records = coverage(probe_path(), path, "Ascend950")
        selected = manager.passes[boundary](snapshot)
        ir.assert_structural_equal(snapshot, selected)
        bundle, _ = emit(selected, pipeline(manager.passes[boundary + 1 :]))
    (access,) = records["reduction"]
    assert access["input"] == "0" and access["axis"] == "0" and access["scratch"] == ("1" if scratch else "")
    (site,) = [site for site in records["site"] if site["id"] == access["site"]]
    assert site["offered"] == site["priced"] == site["choices"] == "0"
    writes = [use for use in records["use"] if use["site"] == access["site"] and use["workspace"] == "1"]
    assert [use["slot"] for use in writes] == (["1"] if scratch else [])
    assert bundle.caller_source.count(f"pto.tcol{op} ") == 1


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("dtype", "cols", "offset", "element_bytes"),
    [("FP16", 16, 0, 2), ("FP16", 32, 0, 2), ("BF16", 144, 16, 2), ("FP32", 80, 8, 4)],
)
@pytest.mark.parametrize("pinned", [False, True])
def test_dn_load_with_native_mat_reader(
    ascend_backend: BackendType,
    tmp_path: Path,
    cols: int,
    pinned: bool,
    dtype: str,
    offset: int,
    element_bytes: int,
) -> None:
    program = _dn_input(cols, pinned, offset=offset, dtype=dtype)
    source = tmp_path / "dn.msgpack"
    with passes.PassContext([]):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        ir.serialize_to_file(snapshot, str(source))
        records = coverage(probe_path(), source, "Ascend950")
        chosen = manager.passes[boundary](snapshot)
        ir.assert_structural_equal(snapshot, chosen)
        bundle, peak = emit(chosen, pipeline(manager.passes[boundary + 1 :]))
        ordinary, ordinary_peak = emit(
            PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        )
    window, _ = records["load_window"]
    assert (
        window["layout"] == "DN"
        and window["strides"] == f"1 x {48 if offset else 32}"
        and window["bounded"] == "1"
    )
    assert window["valid_shape"] == window["shape"] == f"32 x {cols}"
    (load,) = [s for s in records["site"] if s["id"] == window["site"]]
    (move,) = [s for s in records["site"] if s["ordinary_binding"] == "borrowed"]
    assert load["readable_result"] == load["choices"] == move["choices"] == "0"
    # Native DN staging shares its allocation with the view. The NZ result
    # needs one more Tile, and the Mat reader pushes that same result.
    workspace = {w["site"]: int(w["bytes"]) for w in records["ordinary_workspace"]}
    assert workspace[load["id"]] == int(load["ordinary_bytes"]) == 32 * cols * element_bytes
    assert workspace[move["id"]] == 0
    assert peak == ordinary_peak == 2 * 32 * cols * element_bytes
    assert {int(p["peak_bytes"]) for p in records["capacity"] if p["memory"] == "Vec"} == {peak}
    assert bundle.caller_source == ordinary.caller_source
    (helper,) = bundle.helpers
    assert helper.source == ordinary.helpers[0].source
    assert "pto.vmi.vgather " in helper.source and "pto.vmi.vstore " in helper.source
    assert f"xui{element_bytes * 8}>" in helper.source
    if offset:
        # One full issue and a 16-lane tail. The final mask is used by the
        # gather, so the last column cannot read into the next staging buffer.
        assert helper.source.count("pto.vmi.vgather ") == 2
        (tail_gather,) = [
            line for line in helper.source.splitlines() if "pto.vmi.vgather " in line and "16x" in line
        ]
        assert f"16xui{element_bytes * 8}" in tail_gather
    lines = bundle.caller_source.splitlines()
    (native,) = [line for line in lines if "pto.tload " in line and "loc=vec" in line]
    assert "blayout=col_major, slayout=none_box" in native
    (push,) = [line for line in lines if "pto.tpush_to_aic(" in line]
    (pop,) = [line for line in lines if "pto.tpop_from_aiv" in line]
    for endpoint in (push, pop):
        assert f"rows=32, cols={cols}" in endpoint and "blayout=col_major, slayout=row_major" in endpoint
    assert "pto.ttrans " not in bundle.caller_source
    assert not any("pto.tmov " in line and "loc=vec" in line for line in lines)
    if find_ptoas_binary() is not None:
        compile_vf_bundle(bundle, tmp_path)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("dtype", "cols"), [("FP16", 16), ("BF16", 32), ("FP32", 32)])
def test_direct_dn_mat_load_uses_native_zn(
    ascend_backend: BackendType,
    cols: int,
    dtype: str,
    tmp_path: Path,
) -> None:
    program = _dn_input(cols, direct=True, dtype=dtype)
    with passes.PassContext([]):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        source = tmp_path / "direct.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        records = coverage(probe_path(), source, "Ascend950")
        bundle, peak = emit(snapshot, pipeline(manager.passes[boundary:]))
    window, _ = records["load_window"]
    assert window["layout"] == "DN"
    (tile,) = [t for t in records["tensor"] if t["definition_site"] == window["site"]]
    assert (tile["memory"], tile["block"], tile["scatter"]) == ("Mat", "row_major", "col_major")
    (load,) = [s for s in records["site"] if s["id"] == window["site"]]
    assert load["readable_result"] == "1" and load["choices"] == "0"
    assert peak == 0 and not bundle.helpers
    assert any(
        "pto.tload " in line and "blayout=row_major, slayout=col_major" in line
        for line in bundle.caller_source.splitlines()
    )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_misaligned_dn_window_stays_fixed(ascend_backend: BackendType, tmp_path: Path) -> None:
    program = _dn_input(32, False, offset=1)
    source = tmp_path / "misaligned.msgpack"
    with passes.PassContext([]):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        ir.serialize_to_file(snapshot, str(source))
        records = coverage(probe_path(), source, "Ascend950")
        ir.assert_structural_equal(snapshot, manager.passes[boundary](snapshot))
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            lowered = PassManager.get_strategy(strategy).run_passes(program)
            with pytest.raises(ValueError, match=r"A5 tile\.load from DN into Vec requires"):
                emit(lowered)
    window, _ = records["load_window"]
    assert window["offsets"] == "1 x 0" and window["bounded"] == "1"
    (load,) = [s for s in records["site"] if s["id"] == window["site"]]
    assert load["readable_result"] == load["offered"] == "0"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("flat_reader", [False, True])
def test_dn_load_requires_agreement_of_all_readers(
    ascend_backend: BackendType, flat_reader: bool, tmp_path: Path
) -> None:
    second = "pl.tile.abs(a)" if flat_reader else "a"
    program = pl.parse_program(f"""
@pl.program
class SharedLoad:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32, 32], pl.FP16,
                                  pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)],
               b: pl.Tensor[[32, 16], pl.FP16], y: pl.Out[pl.Tensor[[64, 16], pl.FP32]]
    ) -> pl.Tensor[[64, 16], pl.FP32]:
        a = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        m = pl.tile.move(a, target_memory=pl.Mem.Mat)
        n = pl.tile.move({second}, target_memory=pl.Mem.Mat)
        rhs = pl.tile.load(b, [0, 0], [32, 16], target_memory=pl.Mem.Mat)
        first = pl.tile.store(pl.tile.matmul(m, rhs), [0, 0], y)
        return pl.tile.store(pl.tile.matmul(n, rhs), [32, 0], first)
""")
    with passes.PassContext([]):
        if flat_reader:
            auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
            boundary = auto.pass_names.index("AutoLayout")
            snapshot = pipeline(auto.passes[:boundary]).run(program)
            source = tmp_path / "mixed-reader.msgpack"
            ir.serialize_to_file(snapshot, str(source))
            trace = coverage(probe_path(), source, "Ascend950", mode="buffer")
            (window,) = [row for row in trace["load_window"] if row["layout"] == "DN"]
            (load,) = [row for row in trace["site"] if row["id"] == window["site"]]
            # The ordinary repair owns a flat result and still has no grant
            # to read the provisional DMA binding in an inferred conversion.
            assert load["readable_result"] == "0"
            assert int(load["ordinary_bytes"]) == 32 * 32 * 2
            (workspace,) = [row for row in trace["ordinary_workspace"] if row["site"] == load["id"]]
            # Staging and scratch each need a full copy-sized allocation.
            assert int(workspace["bytes"]) == 2 * int(load["ordinary_bytes"])
            selected, _ = materialize(
                probe_path(), source, tmp_path / "selected.msgpack", "Ascend950", "solver", mode="buffer"
            )
            packed, _ = emit(selected, pipeline(auto.passes[boundary + 1 :]))
            assert packed.caller_source.count("pto.ttrans ") == 1
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            lowered = PassManager.get_strategy(strategy).run_passes(program)
            bundle, _ = emit(lowered)
            assert bundle.caller_source.count("pto.tpush_to_aic(") == 2
            (native,) = [
                line
                for line in bundle.caller_source.splitlines()
                if "pto.tload " in line and "loc=vec" in line
            ]
            assert "blayout=col_major, slayout=none_box" in native
            if flat_reader:
                assert bundle.caller_source.count("pto.ttrans ") == 1
            else:
                assert len(bundle.helpers) == 1
                assert bundle.helpers[0].source.count("pto.vmi.vgather ") == 1
            if find_ptoas_binary() is not None:
                work = tmp_path / strategy.name
                work.mkdir()
                compile_vf_bundle(bundle, work)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("dtype", "pitch", "columns", "column", "rows", "cols", "valid_rows"),
    [
        # The tile fits Vec, while its GM origin exceeds even uint64 byte addressing.
        ("FP32", 4294967296, 2147483648, 2147483568, 16, 80, 16),
        # A full FP16 issue would need a relative offset of 127 * 528 > UINT16_MAX.
        ("FP16", 528, 128, 0, 528, 128, 528),
        # Unwritten rows cannot be gathered into the packed result.
        ("BF16", 32, 64, 0, 32, 64, 16),
    ],
)
def test_dn_load_rejects_unproved_gather(
    ascend_backend: BackendType,
    dtype: str,
    pitch: int,
    columns: int,
    column: int,
    rows: int,
    cols: int,
    valid_rows: int,
) -> None:
    program = pl.parse_program(f"""
@pl.program
class UnprovedGather:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, x: pl.Tensor[[{pitch}, {columns}], pl.{dtype},
                          pl.TensorView(stride=[1, {pitch}], layout=pl.DN)],
        w: pl.Tensor[[{cols}, 16], pl.{dtype}], out: pl.Out[pl.Tensor[[{rows}, 16], pl.FP32]],
    ) -> pl.Tensor[[{rows}, 16], pl.FP32]:
        a = pl.tile.load(x, [0, {column}], [{rows}, {cols}], valid_shape=[{valid_rows}, {cols}],
                         target_memory=pl.Mem.Vec)
        m = pl.tile.move(a, target_memory=pl.Mem.Mat)
        b = pl.tile.load(w, [0, 0], [{cols}, 16], target_memory=pl.Mem.Mat)
        return pl.tile.store(pl.tile.matmul(m, b), [0, 0], out)
""")
    with passes.PassContext([], enable_buffer_ir=False):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            manager = PassManager.get_strategy(strategy)
            if (cols - 1) * rows > 65535:
                # This shape also exceeds Vec capacity, so check the rejected
                # helper before the unrelated allocator failure.
                boundary = manager.pass_names.index("LowerConfiguredPointwise") + 1
                lowered = pipeline(manager.passes[:boundary]).run(program)
                assert all(fn.func_type != ir.FunctionType.VF for fn in lowered.functions.values())
                continue
            lowered = manager.run_passes(program)
            with pytest.raises(ValueError, match=r"A5 tile[.]load from DN into Vec requires"):
                emit(lowered)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("operation", ["sum", "max", "min"])
def test_unproved_reduction_keeps_independent_transposes_eligible(
    ascend_backend: BackendType, tmp_path: Path, operation: str
) -> None:
    program = pl.parse_program(f"""
@pl.program
class Independent:
    @pl.function(type=pl.FunctionType.InCore)
    def short_row(self, x: pl.Tensor[[16, 32], pl.FP16], y: pl.Out[pl.Tensor[[16, 1], pl.FP16]]
    ) -> pl.Tensor[[16, 1], pl.FP16]:
        a = pl.tile.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
        tmp = pl.tile.create([16, 32], dtype=pl.FP16, target_memory=pl.Mem.Vec)
        reduced = pl.tile.row_{operation}(a, tmp)
        return pl.tile.store(reduced, [0, 0], y)

    @pl.function(type=pl.FunctionType.InCore)
    def eligible(self, x: pl.Tensor[[32, 64], pl.FP32], y: pl.Out[pl.Tensor[[32, 64], pl.FP32]]
    ) -> pl.Tensor[[32, 64], pl.FP32]:
        a = pl.tile.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        transposed = pl.tile.transpose(a, axis1=0, axis2=1)
        restored = pl.tile.transpose(transposed, axis1=0, axis2=1)
        return pl.tile.store(restored, [0, 0], y)
""")
    with passes.PassContext([]):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        source = tmp_path / "domains.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        records = coverage(probe_path(), source, "Ascend950")
        selected = manager.passes[boundary](snapshot)
        original, retained = snapshot["short_row"], selected["short_row"]
        assert original is not None and retained is not None
        ir.assert_structural_equal(original, retained)
        bundle, _ = emit(selected, pipeline(manager.passes[boundary + 1 :]))
    (reduction,) = [s for s in records["site"] if s["op"] == f"tile.row_{operation}"]
    assert reduction["access"] == "reduction" and reduction["readable_result"] == "0"
    assert reduction["scratch_unknown"] == "1"
    assert any(b["site"] == reduction["id"] and b["evidence"] == "scratch" for b in records["memory_blocker"])
    assert records["capacity_solve"][0]["feasible"] == "1"
    assert bundle.caller_source.count(f"pto.trow{operation} ") == 1
    assert "pto.ttrans " not in bundle.caller_source


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("rows", [16, 32])
def test_constant_writer_feeds_selected_neighbor(
    ascend_backend: BackendType, rows: int, tmp_path: Path
) -> None:
    program = pl.parse_program(f"""
@pl.program
class ConstantProducer:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, b: pl.Tensor[[128, 64], pl.FP16],
               y: pl.Out[pl.Tensor[[{rows}, 64], pl.FP32]]) -> pl.Tensor[[{rows}, 64], pl.FP32]:
        a = pl.tile.full([{rows}, 128], dtype=pl.FP16, value=-2.0)
        product = pl.tile.abs(a)
        rhs = pl.tile.load(b, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
        return pl.tile.store(pl.tile.matmul(product, rhs), [0, 0], y)
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        source = tmp_path / "constant.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        records = coverage(probe_path(), source, "Ascend950", mode="tile")
        chosen, _ = materialize(
            probe_path(), source, tmp_path / "constant-selected.msgpack", "Ascend950", "solver", mode="tile"
        )
        ir.assert_structural_equal(manager.passes[boundary](snapshot), chosen)
        selected, peak = emit(snapshot, pipeline(manager.passes[boundary:]))
        bound, bound_peak = emit(chosen, pipeline(manager.passes[boundary + 1 :]))
        assert bound.caller_source == selected.caller_source
        assert [helper.source for helper in bound.helpers] == [helper.source for helper in selected.helpers]
        assert bound_peak == peak
        ordinary, ordinary_peak = emit(
            PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        )
    (full,) = [site for site in records["site"] if site["op"] == "tile.full"]
    assert full["readable_result"] == "1" and full["choices"] == "0"
    assert selected.caller_source.count("pto.texpands ") == ordinary.caller_source.count("pto.texpands ") == 1
    assert "pto.tabs " in ordinary.caller_source and "pto.tabs " not in selected.caller_source
    assert any("pto.vmi.vabs " in helper.source for helper in selected.helpers)
    assert peak == ordinary_peak + 256


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
