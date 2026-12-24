# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Materialized Ascend NZ producer and shared-pack code generation."""

import json
import re
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.instruments import make_roundtrip_instrument
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from test_reg_bundle import compile_vf_bundle
from test_reg_codegen import compile_review_pto

from tests.auto_layout_cases import coverage, emit, materialize, pipeline, probe_path

_PLAIN_BYTES = 128 * 128 * 4
_BINARY_MATMUL_HEADER = "@pl.program\nclass BF16BinaryMatmul:\n"


def _binary_matmul_kernel(
    second_rows: int,
    *,
    width: int = 128,
    dtype: str = "BF16",
    operation: str = "mul",
    manual: bool = False,
    reverse: bool = False,
    repeated: bool = False,
    side_reader: bool = False,
    name: str = "kernel",
    peer: str | None = None,
) -> str:
    lhs, rhs = ("y", "x") if reverse else ("x", "y")
    if repeated:
        rhs = lhs
    unary = operation in ("abs", "neg", "exp")
    operands = lhs if unary else f"{lhs}, {rhs}"
    product = f"        scaled = pl.tile.{operation}({operands})"
    row_expand = operation.startswith("row_expand_")
    rhs_width = 1 if row_expand else width
    valid = ", valid_shape=[16, 1]" if row_expand and second_rows != 16 else ""
    load_y = (
        ""
        if unary
        else f"        y = pl.tile.load(b, [0, 0], [{second_rows}, {rhs_width}]{valid}, "
        "target_memory=pl.Mem.Vec)\n"
    )
    if manual:
        product = """        scaled: pl.Tile[
            [16, 128], pl.BF16, pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.row_plus_one),
        ] = pl.tile.create([16, 128], pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=128)
            for i in pl.hardware_loop(16):
                lhs = pl.reg.load(x, i * 128, lanes=128)
                other = pl.reg.load(y, i * 128, lanes=128)
                prod = pl.reg.mul(lhs, other, mask)
                written = pl.reg.store(scaled, i * 16, prod, mask, block_stride=17)"""
    side_param = f"        mirror: pl.Out[pl.Tensor[[16, {width}], pl.{dtype}]]," if side_reader else ""
    side_store = "        side = pl.tile.store(scaled, [0, 0], mirror)" if side_reader else ""
    output_type = "pl.Tensor[[16, 64], pl.FP32]"
    if side_reader:
        output_type = f"tuple[{output_type}, pl.Tensor[[16, {width}], pl.{dtype}]]"
    returned = "stored, side" if side_reader else "stored"
    imported = f'        pl.import_peer_buffer(name="peer_tile", peer_func="{peer}")\n' if peer else ""
    return f"""
    @pl.function(type=pl.FunctionType.InCore)
    def {name}(
        self,
        a: pl.Tensor[[16, {width}], pl.{dtype}],
        b: pl.Tensor[[{second_rows}, {rhs_width}], pl.{dtype}],
        rhs: pl.Tensor[[{width}, 64], pl.{dtype}],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
{side_param}
    ) -> {output_type}:
{imported}        x = pl.tile.load(a, [0, 0], [16, {width}], target_memory=pl.Mem.Vec)
{load_y}        right = pl.tile.load(rhs, [0, 0], [{width}, 64], target_memory=pl.Mem.Mat)
{product}
{side_store}
        result = pl.tile.matmul(scaled, right)
        stored = pl.tile.store(result, [0, 0], out)
        return {returned}
"""


def _row_dependent_loads(source: str) -> dict[str, bool]:
    # Follow the emitted offset arithmetic, independently of the names chosen
    # for the VPTO loads or their position in the printed block.
    row_loop = re.search(r"scf.for (%[\w.]+) = [^\n]+ to %c16_index step ", source)
    assert row_loop
    row_addresses = {row_loop[1]}
    for address, operands in re.findall(r"(%[\w.]+) = arith\.(?:muli|addi) ([^:\n]+)", source):
        if row_addresses.intersection(re.findall(r"%[\w.]+", operands)):
            row_addresses.add(address)
    return {
        value: address in row_addresses
        for value, address in re.findall(r"(%[\w.]+) = pto\.vmi\.vload %[^\[]+\[(%[\w.]+)\]", source)
    }


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("second_rows", "manual", "strategy", "repacks"),
    [
        pytest.param(1, False, OptimizationStrategy.Default, 1, id="broadcast-default"),
        pytest.param(1, False, OptimizationStrategy.AutoLayout, 0, id="broadcast-auto"),
        pytest.param(16, False, OptimizationStrategy.Default, 1, id="same-shape-default"),
        pytest.param(16, False, OptimizationStrategy.AutoLayout, 0, id="same-shape-auto"),
        pytest.param(16, True, OptimizationStrategy.Default, 0, id="same-shape-manual"),
    ],
)
def test_bf16_mul_matmul_pipeline(
    ascend_backend: BackendType,
    tmp_path: Path,
    second_rows: int,
    manual: bool,
    strategy: OptimizationStrategy,
    repacks: int,
) -> None:
    """Pin the unforced choices and a handwritten control through the same Cube consumer."""
    program = pl.parse_program(_BINARY_MATMUL_HEADER + _binary_matmul_kernel(second_rows, manual=manual))
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy(strategy)
        bundle, _ = emit(manager.run_passes(program))
    pto = bundle.caller_source
    (push,) = [line for line in pto.splitlines() if "pto.tpush_to_aic(" in line]
    assert "loc=vec, dtype=bf16, rows=16, cols=128" in push and "split = 0" in push
    assert "blayout=col_major, slayout=row_major, fractal=512" in push
    assert pto.count("pto.tpop_from_aiv ") == pto.count("pto.tfree_from_aiv ") == 1
    assert pto.count("pto.tmatmul ") == 1
    moves = [line for line in pto.splitlines() if "pto.tmov " in line]
    assert sum(line.count("loc=vec") == 2 for line in moves) == repacks
    for operand in ("left", "right"):
        assert sum("loc=mat" in line and f"loc={operand}" in line for line in moves) == 1

    # The handwritten destination and the selected writers use the
    # same padded pitch. The FIFO still transfers only the valid 16x128 tile.
    assert len(bundle.helpers) == int(repacks == 0)
    if bundle.helpers:
        (helper,) = bundle.helpers
        assert helper.source.count("pto.vmi.vload ") == 2
        assert sorted(_row_dependent_loads(helper.source).values()) == [second_rows == 16, True]
        assert helper.source.count("pto.vmi.vmul ") == 1
        assert helper.source.count("pto.vmi.vstore ") == 1
        assert "arith.constant 17 : i16" in helper.source and "compact=2" in push
    else:
        assert ("pto.tcolexpandmul " if second_rows == 1 else "pto.tmul ") in pto
    if find_ptoas_binary() is not None:
        compile_vf_bundle(bundle, tmp_path)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS])
def test_binary_writers_in_independent_compilation_units(
    ascend_backend: BackendType, tmp_path: Path, planner: passes.MemoryPlanner
) -> None:
    """Each mixed kernel is bundled with its own addressed VF under the PyPTO planner."""
    orchestration = """
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[16, 128], pl.BF16],
        b: pl.Tensor[[16, 128], pl.BF16],
        rhs: pl.Tensor[[128, 64], pl.BF16],
        product: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        difference: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
        mul = self.multiply(a, b, rhs, product)
        sub = self.subtract(a, b, rhs, difference)
        return mul, sub
"""
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER
        + _binary_matmul_kernel(16, name="multiply")
        + _binary_matmul_kernel(16, name="subtract", operation="sub", reverse=True)
        + orchestration
    )
    skip_ptoas = find_ptoas_binary() is None
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=True):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            strategy=OptimizationStrategy.AutoLayout,
            backend_type=ascend_backend,
            dump_passes=False,
            skip_ptoas=skip_ptoas,
        )
    adapters = set()
    for name, operation in (("multiply", "mul"), ("subtract", "sub")):
        caller = (tmp_path / ("kernels" if skip_ptoas else "ptoas") / f"{name}.pto").read_text()
        artifacts = tmp_path / "vpto" / name
        manifest = artifacts / "manifest.json"
        assert "pto.tmatmul " in caller
        if planner == passes.MemoryPlanner.PTOAS:
            assert not manifest.exists()
            continue
        metadata = json.loads(manifest.read_text())
        (helper,) = metadata["helpers"]
        ((entry, symbols),) = [(entry, deps) for entry, deps in metadata["entry_helpers"].items() if deps]
        assert symbols == [helper["symbol"]] and f"func.func @{entry}(" in caller
        assert f"func.call @{helper['adapter_symbol']}" in caller
        assert "pto.alloc_tile addr" in caller
        assert not any("pto.tmov " in line and line.count("loc=vec") == 2 for line in caller.splitlines())
        body = (artifacts / helper["source"]).read_text()
        assert f"pto.vmi.v{operation} %lhs_value, %rhs_value" in body
        adapters.add(helper["adapter_symbol"])
    if planner == passes.MemoryPlanner.PYPTO:
        assert len(adapters) == 2


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("peer", ["receiver", "missing"])
def test_binary_writers_require_independent_peer_units(
    ascend_backend: BackendType, tmp_path: Path, peer: str
) -> None:
    """A one-way import excludes both named endpoints and leaves other entries eligible."""
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER
        + _binary_matmul_kernel(16, name="sender", peer=peer)
        + _binary_matmul_kernel(16, name="receiver")
        + _binary_matmul_kernel(16, name="independent")
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
    source = tmp_path / "input.msgpack"
    ir.serialize_to_file(snapshot, str(source))
    rows = coverage(probe_path(), source, "Ascend950", mode="tile")
    multiply = ir.get_op("tile.mul").name
    assert {row["function"]: row["addressed_vf"] for row in rows["site"] if row["op"] == multiply} == {
        "sender": "0",
        "receiver": "0" if peer == "receiver" else "1",
        "independent": "1",
    }


@pl.program
class Fanout:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[1, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        matrix = pl.tile.load(a, [0, 0], [128, 128], target_memory=pl.Mem.Vec)
        row = pl.tile.load(b, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
        product = pl.tile.col_expand_mul(matrix, row)
        lhs_mat = pl.tile.move(product, target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.move(product, target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(lhs_mat, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(rhs_mat, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        return pl.tile.store(acc, [0, 0], out)


@pl.program
class CastFanout:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        source: pl.Tensor[[16, 16], pl.FP16],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ) -> pl.Tensor[[16, 16], pl.FP32]:
        data = pl.tile.load(source, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        value = pl.tile.cast(data, target_type=pl.FP32, mode="rint")
        lhs_mat = pl.tile.move(value, target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.move(value, target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(lhs_mat, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(rhs_mat, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        return pl.tile.store(acc, [0, 0], out)


def _producer_and_readers(
    rows: dict[str, list[list[str]]], op: str = "tile.col_expand_mul", reader_count: int = 2
) -> tuple[str, list[str]]:
    producer_op = ir.get_op(op).name
    move_op = ir.get_op("tile.move").name
    (producer,) = [row[0] for row in rows["site"] if row[4] == producer_op]
    (product,) = [row[0] for row in rows["tensor"] if row[1] == producer]
    moves = {row[0] for row in rows["site"] if row[4] == move_op}
    readers = sorted({row[0] for row in rows["demand"] if row[0] in moves and row[2] == product})
    assert len(readers) == reader_count
    return producer, readers


def _force_plain(rows: dict[str, list[list[str]]], *, direct: bool) -> list[str]:
    producer, readers = _producer_and_readers(rows)
    # The direct VF creates the packed value itself. The shared route uses the
    # same reader requirements, while the producer retains its declared layout.
    vf_choices = {row[1] for row in rows["action"] if row[0] == producer and row[6] == "1"}
    for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
        if site != producer or choice not in vf_choices:
            continue
        if int(footprint) != _PLAIN_BYTES:
            continue
        demands = {site: choice for site, choice, _, target, _ in rows["demand"] if target == layout}
        if all(reader in demands for reader in readers):
            overrides = [f"{reader}={demands[reader]}" for reader in readers]
            return [f"{producer}={choice}", *overrides] if direct else overrides
    pytest.fail("Expected a direct NZ producer compatible with both Mat readers")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_short_cast_has_one_bounded_copy(ascend_backend: BackendType, tmp_path: Path) -> None:
    """Either shared NZ pitch gathers exactly one FP32 row at a time."""
    probe = probe_path()
    source = tmp_path / "input.msgpack"
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy()
        split = manager.pass_names.index("InferTileMemorySpace") + 1
        snapshot = pipeline(manager.passes[:split]).run(CastFanout)
        suffix = pipeline(manager.passes[split:])
        ir.serialize_to_file(snapshot, str(source))
        _, rows = materialize(
            probe, source, tmp_path / "declared.msgpack", "Ascend950", "declared", mode="buffer"
        )
        cast, readers = _producer_and_readers(rows, "tile.cast")
        ordinary = [row[1] for row in rows["choice"] if row[0] == cast and row[2] == "1"]
        copies = [row for row in rows["copy"] if row[3] == cast]
        assert len(copies) == 2
        for _, _, layout, _, _, footprint in copies:
            stride = int(footprint) // (16 * 4)
            overrides = [
                f"{site}={choice}"
                for site, choice, _, target, _ in rows["demand"]
                if site in readers and target == layout
            ]
            assert len(overrides) == 2
            selected, ledger = materialize(
                probe,
                source,
                tmp_path / f"pitch{stride}.msgpack",
                "Ascend950",
                "forced",
                *(f"{cast}={choice}" for choice in ordinary),
                *overrides,
                mode="buffer",
            )
            (copy,) = ledger["selected_copy"]
            assert copy[2] == "2"
            bundle, actual_vec = emit(selected, suffix)
            pto = bundle.caller_source
            (helper,) = bundle.helpers
            (vec,) = [row for row in ledger["capacity"] if row[2] == "Vec"]
            assert vec[-1] == "ok" and actual_vec == int(vec[4])
            assert (
                pto.index("pto.tcvt ")
                < pto.index(f"func.call @{helper.adapter_symbol}")
                < pto.index("pto.tpush_to_aic(")
            )
            pushes = [line for line in pto.splitlines() if "pto.tpush_to_aic(" in line]
            assert len(pushes) == 2 and pushes[0] == pushes[1]
            assert "loc=vec, dtype=f32, rows=16, cols=16" in pushes[0] and "split = 0" in pushes[0]
            assert ("compact=2" in pushes[0]) == (stride == 17)
            assert pto.count("slot_size = 1024, slot_num = 2") == 2
            assert not any("pto.tmov " in line and line.count("loc=vec") == 2 for line in pto.splitlines())
            body = helper.source
            assert body.count("pto.vmi.vgather ") == body.count("pto.vmi.vstore ") == 1
            assert "pto.vmi.vload " not in body and "pto.vmi.vci %c0_ui32" in body
            assert "!pto.vmi.vreg<16xui32>" in body and "pto.vmi.create_mask %c16_index" in body
            assert "scf.for %row = %c0_index to %c16_index" in body
            assert "arith.muli %row, %c16_index" in body and "arith.muli %row, %c8_index" in body
            assert f"arith.constant {stride} : i16" in body
            if find_ptoas_binary() is not None:
                compile_vf_bundle(bundle, tmp_path)


def _cast_matmul(source_dtype: str, width: int, mode: str, saturation: str | None) -> ir.Program:
    dst_dtype = "FP32" if source_dtype == "FP16" else "FP16"
    native_attrs = "" if saturation is None else f", saturation_mode='{saturation}'"
    return pl.parse_program(f"""
@pl.program
class CastToCube:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, {width}], pl.{source_dtype}],
               b: pl.Tensor[[{width}, 64], pl.{dst_dtype}],
               c: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        x = pl.tile.load(a, [0, 0], [16, {width}], target_memory=pl.Mem.Vec)
        rhs = pl.tile.load(b, [0, 0], [{width}, 64], target_memory=pl.Mem.Mat)
        y = pl.tile.cast(x, target_type=pl.{dst_dtype}, mode="{mode}"{native_attrs})
        acc = pl.tile.matmul(y, rhs)
        return pl.tile.store(acc, [0, 0], c)
""")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("source_dtype", "width", "mode", "saturation", "direct"),
    [
        ("FP16", 16, "rint", "on", True),
        ("FP16", 96, "none", "off", True),
        ("FP32", 96, "round", "off", True),
        ("FP32", 32, "trunc", "off", True),
        ("FP32", 64, "none", None, True),
        ("FP32", 64, "rint", "on", False),
        ("FP32", 64, "floor", "off", False),
    ],
)
def test_cast_direct_writer(
    ascend_backend: BackendType,
    tmp_path: Path,
    source_dtype: str,
    width: int,
    mode: str,
    saturation: str | None,
    direct: bool,
) -> None:
    widening = source_dtype == "FP16"
    dst_bytes = 4 if widening else 2
    program = _cast_matmul(source_dtype, width, mode, saturation)
    source = tmp_path / "input.msgpack"
    probe = probe_path()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("InferTileMemorySpace") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
        suffix = pipeline(manager.passes[boundary:])
        ordinary, rows = materialize(probe, source, tmp_path / "ordinary.msgpack", "Ascend950", "declared")
        ordinary_bundle, _ = emit(ordinary, suffix)
        assert not ordinary_bundle.helpers and "pto.tcvt " in ordinary_bundle.caller_source
        cast, (reader,) = _producer_and_readers(rows, "tile.cast", reader_count=1)
        vf_choices = {row[1] for row in rows["action"] if row[0] == cast and row[6] == "1"}
        if not direct:
            assert not vf_choices
            return
        pitches = set()
        for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
            if site != cast or choice not in vf_choices:
                continue
            pitch = int(footprint) // (width * dst_bytes)
            pitches.add(pitch)
            (reader_choice,) = [
                choice
                for site, choice, _, demanded, _ in rows["demand"]
                if site == reader and demanded == layout
            ]
            selected, ledger = materialize(
                probe,
                source,
                tmp_path / f"pitch{pitch}.msgpack",
                "Ascend950",
                "forced",
                f"{cast}={choice}",
                f"{reader}={reader_choice}",
            )
            assert not ledger["selected_copy"]
            bundle, actual_vec = emit(selected, suffix)
            (vec,) = [row for row in ledger["capacity"] if row[2] == "Vec"]
            assert vec[-1] == "ok" and actual_vec == int(vec[4])
            assert "pto.tcvt " not in bundle.caller_source
            (helper,) = bundle.helpers
            body = helper.source
            paths = int(width >= 64) + int(width % 64 != 0)
            assert body.count("pto.vmi.vcvt ") == body.count("pto.vmi.vstore ") == paths
            assert ("pto.vmi.vload " in body) == (width >= 64)
            assert ("pto.vmi.vgather " in body) == (width % 64 != 0)
            if width % 64:
                assert f"!pto.vmi.vreg<{width % 64}xui{16 if widening else 32}>" in body
            if not widening:
                assert 'saturate = "NOSAT"' in body
                rounding = {"round": "A", "trunc": "Z", "none": "R"}[mode]
                assert f'rounding = "{rounding}"' in body
            if find_ptoas_binary() is not None:
                compile_vf_bundle(bundle, tmp_path)
                lowered = compile_review_pto(body, tmp_path, "level3").read_text()
                predicates = len(re.findall(r"pto\.pset_b(?:16|32) ", lowered))
                assert predicates == (paths + 1 + int(width % 64 != 0) if widening else 2 * paths)
                if widening:
                    assert ('dist = "UNPK_B16"' in lowered) == (width >= 64)
                    assert ("pto.vzunpack " in lowered) == (width % 64 != 0)
                else:
                    assert lowered.count("pto.vpack ") == paths
        assert pitches == {16, 17}


@pytest.mark.parametrize(
    ("ascend_backend", "operation", "width", "register_op", "native_op"),
    [
        (BackendType.Ascend950, "neg", 128, "vmuls", "tneg"),
        (BackendType.Ascend950, "row_expand_sub", 144, "vsub", "trowexpandsub"),
        (BackendType.Ascend950, "cast", 96, "vcvt", "tcvt"),
        (BackendType.Ascend910, "neg", 128, None, "tneg"),
        (BackendType.Ascend910, "cast", 96, None, "tcvt"),
    ],
    indirect=["ascend_backend"],
)
def test_vector_writers_public_compile(
    ascend_backend: BackendType,
    tmp_path: Path,
    operation: str,
    width: int,
    register_op: str | None,
    native_op: str,
) -> None:
    """Roundtrip the public pipeline and verify the caller and helper together."""
    program = (
        _cast_matmul("FP16", width, "rint", None)
        if operation == "cast"
        else pl.parse_program(
            _BINARY_MATMUL_HEADER + _binary_matmul_kernel(16, width=width, dtype="FP16", operation=operation)
        )
    )
    skip_ptoas = find_ptoas_binary() is None
    for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
        output = tmp_path / strategy.name
        direct = strategy == OptimizationStrategy.AutoLayout and register_op is not None
        with passes.PassContext(
            [make_roundtrip_instrument()], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False
        ):
            ir.compile(
                program,
                output_dir=str(output),
                strategy=strategy,
                backend_type=ascend_backend,
                dump_passes=False,
                skip_ptoas=skip_ptoas,
            )
        caller = (output / ("kernels" if skip_ptoas else "ptoas") / "kernel.pto").read_text()
        assert "pto.tmatmul " in caller
        assert (f"pto.{native_op} " in caller) == (not direct)
        artifacts = output / "vpto" / "kernel"
        manifest = artifacts / "manifest.json"
        assert manifest.exists() == direct
        if direct:
            (helper,) = json.loads(manifest.read_text())["helpers"]
            assert f"func.call @{helper['adapter_symbol']}" in caller
            assert not any("pto.tmov " in line and line.count("loc=vec") == 2 for line in caller.splitlines())
            body = (artifacts / helper["source"]).read_text()
            assert f"pto.vmi.{register_op} " in body


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("operation", "second_rows", "width", "reverse", "repeated"),
    [
        ("mul", 16, 128, False, False),
        ("add", 16, 128, False, False),
        ("sub", 16, 256, False, False),
        ("sub", 16, 256, True, False),
        ("mul", 16, 256, False, True),
        ("sub", 1, 128, True, False),
        ("col_expand_sub", 1, 128, False, False),
    ],
)
def test_bf16_binary_writer_choices(
    ascend_backend: BackendType,
    tmp_path: Path,
    operation: str,
    second_rows: int,
    width: int,
    reverse: bool,
    repeated: bool,
) -> None:
    """Force the ordinary, plain-NZ, and padded-NZ implementations."""
    target = "Ascend950"
    probe = probe_path()
    source = tmp_path / "input.msgpack"
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER
        + _binary_matmul_kernel(
            second_rows, width=width, operation=operation, reverse=reverse, repeated=repeated
        )
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("InferTileMemorySpace") + 1
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        suffix = pipeline(manager.passes[boundary:])
        ir.serialize_to_file(snapshot, str(source))
        ordinary, rows = materialize(
            probe, source, tmp_path / "declared.msgpack", target, "declared", mode="buffer"
        )
        producer, (reader,) = _producer_and_readers(rows, f"tile.{operation}", reader_count=1)
        ordinary_bundle, _ = emit(ordinary, suffix)
        assert len(ordinary_bundle.helpers) == 0
        assert (
            sum(
                "pto.tmov " in line and line.count("loc=vec") == 2
                for line in ordinary_bundle.caller_source.splitlines()
            )
            == 1
        )
        vf_choices = {row[1] for row in rows["action"] if row[0] == producer and row[6] == "1"}
        assert len(vf_choices) == 2
        pitches = set()
        for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
            if site != producer or choice not in vf_choices:
                continue
            stride = int(footprint) // (width * 2)
            pitches.add(stride)
            (reader_choice,) = [
                choice
                for site, choice, _, demanded, _ in rows["demand"]
                if site == reader and demanded == layout
            ]
            selected, ledger = materialize(
                probe,
                source,
                tmp_path / f"pitch{stride}.msgpack",
                target,
                "forced",
                f"{producer}={choice}",
                f"{reader}={reader_choice}",
                mode="buffer",
            )
            assert not ledger["selected_copy"]
            assert all(row[-1] == "ok" for row in ledger["capacity"])
            bundle, actual_vec = emit(selected, suffix)
            (peak_vec,) = [int(row[4]) for row in ledger["capacity"] if row[2] == "Vec"]
            assert actual_vec == peak_vec
            pto = bundle.caller_source
            (push,) = [line for line in pto.splitlines() if "pto.tpush_to_aic(" in line]
            assert f"loc=vec, dtype=bf16, rows=16, cols={width}" in push
            assert ("compact=2" in push) == (stride == 17)
            assert "split = 0" in push and pto.count("pto.tmatmul ") == 1
            assert not any("pto.tmov " in line and line.count("loc=vec") == 2 for line in pto.splitlines())
            (helper,) = bundle.helpers
            body = helper.source
            assert _row_dependent_loads(body) == {
                "%lhs_value": second_rows == 16 or not reverse,
                "%rhs_value": second_rows == 16 or reverse,
            }
            scalar = operation.removeprefix("col_expand_")
            assert f"pto.vmi.v{scalar} %lhs_value, %rhs_value" in body
            assert body.count("pto.vmi.vstore ") == 1 and f"arith.constant {stride} : i16" in body
            assert f"scf.for %chunk = %c0_index to %c{width // 128}_index " in body
            if repeated:
                (lhs, rhs) = re.findall(r"pto\.vmi\.vload (%[\w.]+)\[", body)
                assert lhs == rhs
            if find_ptoas_binary() is not None:
                compile_vf_bundle(bundle, tmp_path)
        assert pitches == {16, 17}


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("operation", "dtype", "width", "coefficient_rows"),
    [
        ("mul", "FP32", 128, 32),
        ("sub", "FP32", 80, 16),
        ("add", "FP16", 32, 16),
        ("mul", "BF16", 144, 16),
    ],
)
def test_row_coefficient_writer_choices(
    ascend_backend: BackendType, tmp_path: Path, operation: str, dtype: str, width: int, coefficient_rows: int
) -> None:
    op = f"row_expand_{operation}"
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER
        + _binary_matmul_kernel(coefficient_rows, dtype=dtype, width=width, operation=op)
    )
    byte_width = 4 if dtype == "FP32" else 2
    source = tmp_path / "input.msgpack"
    probe = probe_path()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("InferTileMemorySpace") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
        suffix = pipeline(manager.passes[boundary:])
        ordinary, rows = materialize(probe, source, tmp_path / "ordinary.msgpack", "Ascend950", "declared")
        ordinary_bundle, _ = emit(ordinary, suffix)
        assert not ordinary_bundle.helpers
        assert f"pto.trowexpand{operation} " in ordinary_bundle.caller_source
        producer, (reader,) = _producer_and_readers(rows, f"tile.{op}", reader_count=1)
        vf_choices = {row[1] for row in rows["action"] if row[0] == producer and row[6] == "1"}
        pitches = set()
        for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
            if site != producer or choice not in vf_choices:
                continue
            pitch = int(footprint) // (width * byte_width)
            pitches.add(pitch)
            (reader_choice,) = [
                choice
                for site, choice, _, demanded, _ in rows["demand"]
                if site == reader and demanded == layout
            ]
            selected, ledger = materialize(
                probe,
                source,
                tmp_path / f"pitch{pitch}.msgpack",
                "Ascend950",
                "forced",
                f"{producer}={choice}",
                f"{reader}={reader_choice}",
            )
            assert not ledger["selected_copy"]
            bundle, _ = emit(selected, suffix)
            (helper,) = bundle.helpers
            body = helper.source
            paths = int(width * byte_width >= 256) + int(width * byte_width % 256 != 0)
            coefficients = re.findall(r"(%[\w.]+) = pto\.vmi\.vbrc ", body)
            matrices = re.findall(
                r"(%[\w.]+) = pto\.vmi\.(?:vload|vgather) .* -> !pto\.vmi\.vreg<(?!1x)", body
            )
            operands = re.findall(rf"pto\.vmi\.v{operation} (%[\w.]+), (%[\w.]+),", body)
            assert len(operands) == len(coefficients) == len(matrices) == paths
            assert operands == list(zip(matrices, coefficients, strict=True))
            if find_ptoas_binary() is not None:
                compile_vf_bundle(bundle, tmp_path)
                lowered = compile_review_pto(body, tmp_path, "level3").read_text()
                assert lowered.count(f'dist = "BRC_B{byte_width * 8}"') == paths
        assert pitches == {16, 17}


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("case", ["byte_multiply", "strided_coefficient"])
def test_row_coefficient_memory_proof_is_conservative(
    ascend_backend: BackendType, tmp_path: Path, case: str
) -> None:
    dtype = "INT8" if case == "byte_multiply" else "FP32"
    view = ", pl.TensorView(stride=[1, 64], layout=pl.DN)" if case == "strided_coefficient" else ""
    program = pl.parse_program(f"""
@pl.program
class RowMultiply:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[32, 256], pl.{dtype}], b: pl.Tensor[[32, 1], pl.{dtype}{view}],
               out: pl.Out[pl.Tensor[[32, 256], pl.{dtype}]]) -> pl.Tensor[[32, 256], pl.{dtype}]:
        x = pl.tile.load(a, [0, 0], [32, 256], target_memory=pl.Mem.Vec)
        y = pl.tile.load(b, [0, 0], [32, 1], target_memory=pl.Mem.Vec)
        product = pl.tile.row_expand_mul(x, y)
        return pl.tile.store(product, [0, 0], out)
""")
    source = tmp_path / "input.msgpack"
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("InferTileMemorySpace") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
    records = coverage(probe_path(), source, "Ascend950", mode="tile")
    (product,) = [row for row in records["site"] if row["op"] == "tile.row_expand_mul"]
    assert product["readable_result"] == "0"
    if case == "byte_multiply":
        assert product["ordinary_binding"] == "unknown" and product["scratch_unknown"] == "1"
    else:
        loads = [row for row in records["site"] if row["op"] == "tile.load"]
        assert [row["readable_result"] for row in loads] == ["1", "0"]
        assert product["offered"] == "0"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("operation", "width"),
    [("abs", 32), ("abs", 256), ("neg", 128), ("neg", 144), ("exp", 128), ("exp", 144)],
)
def test_unary_writer_choices(
    ascend_backend: BackendType, tmp_path: Path, operation: str, width: int
) -> None:
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER + _binary_matmul_kernel(16, dtype="FP16", width=width, operation=operation)
    )
    source = tmp_path / "input.msgpack"
    probe = probe_path()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("InferTileMemorySpace") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
        suffix = pipeline(manager.passes[boundary:])
        ordinary, rows = materialize(probe, source, tmp_path / "ordinary.msgpack", "Ascend950", "declared")
        ordinary_bundle, _ = emit(ordinary, suffix)
        assert not ordinary_bundle.helpers
        assert f"pto.t{operation} " in ordinary_bundle.caller_source
        producer, (reader,) = _producer_and_readers(rows, f"tile.{operation}", reader_count=1)
        vf_choices = {row[1] for row in rows["action"] if row[0] == producer and row[6] == "1"}
        pitches = set()
        for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
            if site != producer or choice not in vf_choices:
                continue
            pitch = int(footprint) // (width * 2)
            pitches.add(pitch)
            (reader_choice,) = [
                choice
                for site, choice, _, demanded, _ in rows["demand"]
                if site == reader and demanded == layout
            ]
            selected, ledger = materialize(
                probe,
                source,
                tmp_path / f"pitch{pitch}.msgpack",
                "Ascend950",
                "forced",
                f"{producer}={choice}",
                f"{reader}={reader_choice}",
            )
            assert not ledger["selected_copy"]
            bundle, _ = emit(selected, suffix)
            (helper,) = bundle.helpers
            body = helper.source
            opcode = "vmuls" if operation == "neg" else f"v{operation}"
            paths = int(width >= 128) + int(width % 128 != 0)
            assert body.count(f"pto.vmi.{opcode} ") == body.count("pto.vmi.vstore ") == paths
            assert ("pto.vmi.vload " in body) == (width >= 128)
            assert ("pto.vmi.vgather " in body) == (width % 128 != 0)
            assert f"arith.constant {pitch} : i16" in body
            if operation == "neg":
                assert re.search(r"arith\.constant -1\.0+e\+00 : f16", body)
            assert f"pto.t{operation} " not in bundle.caller_source
            if find_ptoas_binary() is not None:
                compile_vf_bundle(bundle, tmp_path)
        assert pitches == {16, 17}


@pytest.mark.parametrize(
    ("ascend_backend", "operation", "dtype", "side_reader"),
    [
        (BackendType.Ascend950, "mul", "BF16", True),
        (BackendType.Ascend910, "mul", "FP16", False),
        (BackendType.Ascend950, "abs", "FP16", True),
        (BackendType.Ascend950, "neg", "BF16", False),
    ],
    indirect=["ascend_backend"],
)
def test_pointwise_keeps_ordinary_writer(
    ascend_backend: BackendType, operation: str, dtype: str, side_reader: bool
) -> None:
    """A flat side store, an older backend, or unsupported register arithmetic retains the tile op."""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        program = pl.parse_program(
            _BINARY_MATMUL_HEADER
            + _binary_matmul_kernel(16, dtype=dtype, operation=operation, side_reader=side_reader)
        )
        bundle, _ = emit(manager.run_passes(program))
    pto = bundle.caller_source
    assert not bundle.helpers
    assert f"pto.t{operation} " in pto and "pto.tmatmul " in pto
    assert pto.count("pto.tstore ") == 1 + int(side_reader)


@pytest.mark.parametrize(
    ("ascend_backend", "route", "repacks", "copies"),
    [
        (BackendType.Ascend910, "declared", 0, 0),
        (BackendType.Ascend950, "declared", 2, 0),
        (BackendType.Ascend950, "shared", 1, 1),
        (BackendType.Ascend950, "direct", 0, 0),
        (BackendType.Ascend950, "padded", 0, 0),
    ],
    indirect=["ascend_backend"],
)
def test_nz_producer_reaches_fifo(
    tmp_path: Path, ascend_backend: BackendType, route: str, repacks: int, copies: int
) -> None:
    """One shared copy or one direct producer serves both pushes without a late repair."""
    probe = probe_path()
    source = tmp_path / "input.msgpack"
    is_a5 = ascend_backend == BackendType.Ascend950
    explicit_producer = route in ("direct", "padded")
    target = "Ascend950" if is_a5 else "Ascend910"
    with passes.PassContext([], enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        split = manager.pass_names.index("InferTileMemorySpace") + 1
        snapshot = pipeline(manager.passes[:split]).run(Fanout)
        ir.serialize_to_file(snapshot, str(source))
        declared, ledger = materialize(probe, source, tmp_path / "declared.msgpack", target, "declared")
        ir.assert_structural_equal(snapshot, declared, enable_auto_mapping=True)
        if route == "declared":
            selected = declared
        elif route == "padded":
            _, plain = materialize(
                probe,
                source,
                tmp_path / "plain.msgpack",
                target,
                "forced",
                *_force_plain(ledger, direct=True),
            )
            selected, ledger = materialize(probe, source, tmp_path / "padded.msgpack", target, "solver")
            # Production scoring chooses the staggered result despite its
            # larger reservation. The same snapshot has a legal plain route.
            assert float(ledger["selection"][0][2]) < float(plain["selection"][0][2])
        else:
            selected, ledger = materialize(
                probe,
                source,
                tmp_path / "selected.msgpack",
                target,
                "forced",
                *_force_plain(ledger, direct=explicit_producer),
            )
        assert len(ledger["selected_copy"]) == copies
        if copies:
            assert ledger["selected_copy"][0][2] == "2"
        assert all(row[-1] == "ok" for row in ledger["capacity"])
        bundle, actual_vec = emit(selected, pipeline(manager.passes[split:]))
        pto = bundle.caller_source
        assert "pto.tmatmul " in pto
        pushes = [line for line in pto.splitlines() if "pto.tpush_to_aic(" in line]
        # Ascend910 specializes both lane branches, including the empty-lane
        # handshakes. Ascend950 emits the two ordinary pushes in one path.
        assert len(pushes) == (2 if is_a5 else 4)
        assert sum("pto.tmov " in line and line.count("loc=vec") == 2 for line in pto.splitlines()) == repacks
        assert len(bundle.helpers) == int(explicit_producer)
        if is_a5:
            (predicted_vec,) = [int(row[4]) for row in ledger["capacity"] if row[2] == "Vec"]
            # The allocator coalesces the ordinary output with the matrix input.
            # The explicit VF destination remains live alongside both inputs.
            assert 0 < actual_vec <= predicted_vec
            if explicit_producer:
                assert actual_vec == predicted_vec
                producer, _ = _producer_and_readers(ledger)
                (allocation,) = [
                    int(row[6]) for row in ledger["choice"] if row[0] == producer and row[3] == "1"
                ]
                assert allocation == _PLAIN_BYTES + (512 if route == "padded" else 0)
            assert all("dtype=f32, rows=128, cols=128" in push and "split = 0" in push for push in pushes)
            assert all("blayout=col_major, slayout=row_major, fractal=512" in push for push in pushes)
            assert pto.count("slot_size = 65536, slot_num = 2") == 2
            if route != "declared":
                assert pushes[0] == pushes[1]
        if find_ptoas_binary() is not None:
            cpp = pto_backend._compile_pto_module(pto, "fanout", str(tmp_path))
            assert cpp.count("TPUSH<") == len(pushes)
            if explicit_producer:
                adapter = bundle.helpers[0].adapter_symbol
                assert f"  {adapter}(" in cpp
