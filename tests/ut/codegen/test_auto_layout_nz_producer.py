# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Materialized Ascend NZ producer and shared-pack code generation."""

import itertools
import json
import re
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import codegen, ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.instruments import make_roundtrip_instrument
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.diagnostics import ParserTypeError
from test_reg_bundle import compile_vf_bundle
from test_reg_codegen import compile_review_pto

from tests.auto_layout_cases import (
    coverage,
    emit,
    materialize,
    maximum_matmul,
    pipeline,
    probe_path,
    selected_writer_count,
)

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
    unary = operation in ("abs", "neg", "exp", "sqrt", "relu")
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


def _with_authored_nz_result(
    kernel: str, *, pitch: str = "row_plus_one", width: int = 128, dtype: str = "BF16"
) -> str:
    return kernel.replace(
        "scaled = ",
        f"""scaled: pl.Tile[
            [16, {width}], pl.{dtype}, pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.{pitch}),
        ] = """,
    )


def _assert_authored_lowering_matches(
    program: ir.Program, expected: codegen.PTOCodegenBundle, expected_vec: int
) -> None:
    for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
        bundle, actual_vec = emit(PassManager.get_strategy(strategy).run_passes(program))
        assert actual_vec == expected_vec
        assert bundle.caller_source == expected.caller_source
        assert [helper.source for helper in bundle.helpers] == [helper.source for helper in expected.helpers]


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


class _MultiplyAssignments(ir.IRVisitor):
    def __init__(self) -> None:
        super().__init__()
        self.assignments: list[ir.AssignStmt] = []

    def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
        value = op.value
        if isinstance(value, ir.Call) and value.op.name == ir.get_op("tile.mul").name:
            self.assignments.append(op)
        super().visit_assign_stmt(op)


def _multiply_result(program: ir.Program, *, configured: bool, pitch: ir.CompactMode) -> None:
    visitor = _MultiplyAssignments()
    visitor.visit_program(program)
    (assignment,) = visitor.assignments
    call = assignment.value
    assert isinstance(call, ir.Call)
    assert isinstance(call.type, ir.TileType)
    assert call.args[0] is call.args[1]
    assert not call.kwargs
    ir.assert_structural_equal(call.type, assignment.var.type, enable_auto_mapping=True)
    assert not any(function.func_type == ir.FunctionType.VF for function in program.functions.values())
    if configured:
        assert call.type.tile_view is not None
        assert call.type.tile_view.blayout == ir.TileLayout.col_major
        assert call.type.tile_view.slayout == ir.TileLayout.row_major
        assert call.type.tile_view.fractal == 512
        assert call.type.tile_view.compact == pitch
    else:
        assert call.type.tile_view is None or call.type.tile_view.slayout == ir.TileLayout.none_box


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("width", [48, 128, 256])
@pytest.mark.parametrize("authored_pitch", ["null", "row_plus_one"])
def test_authored_and_selected_mul_use_ordinary_lowering(
    ascend_backend: BackendType, tmp_path: Path, width: int, authored_pitch: str
) -> None:
    plain = pl.parse_program(_BINARY_MATMUL_HEADER + _binary_matmul_kernel(16, width=width, repeated=True))
    authored = pl.parse_program(
        _BINARY_MATMUL_HEADER
        + _with_authored_nz_result(
            _binary_matmul_kernel(16, width=width, repeated=True), width=width, pitch=authored_pitch
        )
    )
    pitch = getattr(ir.CompactMode, authored_pitch)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        default = PassManager.get_strategy(OptimizationStrategy.Default)
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        flattened = default.pass_names.index("FlattenTileNdTo2D") + 1
        configured = default.pass_names.index("LowerConfiguredPointwise")
        boundary = auto.pass_names.index("AutoLayout")
        suffix = pipeline(default.passes[configured:])
        _multiply_result(pipeline(default.passes[:flattened]).run(authored), configured=True, pitch=pitch)
        ordinary = pipeline(default.passes[:configured]).run(plain)
        typed = pipeline(default.passes[:configured]).run(authored)
        typed_auto = pipeline(auto.passes[: boundary + 1]).run(authored)
        _multiply_result(ordinary, configured=False, pitch=pitch)
        for program in (typed, typed_auto):
            _multiply_result(program, configured=True, pitch=pitch)

        source = tmp_path / "implicit.msgpack"
        ir.serialize_to_file(ordinary, str(source))
        _, rows = materialize(
            probe_path(), source, tmp_path / "declared.msgpack", "Ascend950", "declared", mode="buffer"
        )
        producer, (reader,) = _producer_and_readers(rows, "tile.mul", reader_count=1)
        physical_bytes = (16 + int(authored_pitch == "row_plus_one")) * width * 2
        [(choice, layout)] = [
            (row[1], row[4])
            for row in rows["choice"]
            if row[0] == producer
            and row[2] == "0"
            and int(row[6]) == physical_bytes
            and row[1] in _flat_input_choices(rows, producer)
            and any(demand[0] == reader and demand[3] == row[4] for demand in rows["demand"])
        ]
        [(reader_choice,)] = [(row[1],) for row in rows["demand"] if row[0] == reader and row[3] == layout]
        selected, ledger = materialize(
            probe_path(),
            source,
            tmp_path / "selected.msgpack",
            "Ascend950",
            "forced",
            f"{producer}={choice}",
            f"{reader}={reader_choice}",
            mode="buffer",
        )
        assert not ledger["selected_copy"]
        for program in (typed, typed_auto, selected):
            _multiply_result(program, configured=True, pitch=pitch)
            for explicit_layout in (False, True):
                printed = ir.python_print(program, explicit_layout=explicit_layout)
                ir.assert_structural_equal(program, pl.parse_program(printed), enable_auto_mapping=True)

        ordinary_bundle, _ = emit(ordinary, suffix)
        assert not ordinary_bundle.helpers
        assert "pto.tmul " in ordinary_bundle.caller_source
        assert (
            sum(
                "pto.tmov " in line and line.count("loc=vec") == 2
                for line in ordinary_bundle.caller_source.splitlines()
            )
            == 1
        )

        authored_bundle, authored_vec = emit(typed, suffix)
        (helper,) = authored_bundle.helpers
        assert helper.source.count("pto.vmi.vmul ") == 1
        assert f"arith.constant {16 + int(authored_pitch == 'row_plus_one')} : i16" in helper.source
        assert not any(
            "pto.tmov " in line and line.count("loc=vec") == 2
            for line in authored_bundle.caller_source.splitlines()
        )
        for program in (typed_auto, selected):
            bundle, actual_vec = emit(program, suffix)
            assert actual_vec == authored_vec
            assert bundle.caller_source == authored_bundle.caller_source
            assert [entry.source for entry in bundle.helpers] == [helper.source]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "reader", ["transfer", "flat-store", "physical", "mixed", "ordered", "ordered-physical", "stale"]
)
def test_authored_ordinary_evidence_matches_configured_eligibility(
    ascend_backend: BackendType, tmp_path: Path, reader: str
) -> None:
    side_reader = reader in ("flat-store", "mixed", "ordered", "stale")
    ordered = reader.startswith("ordered")
    kernel = _binary_matmul_kernel(
        1 if ordered else 16,
        dtype="FP16",
        operation="sub" if ordered else "mul",
        reverse=ordered,
        side_reader=side_reader,
    )
    if reader in ("physical", "mixed", "ordered", "ordered-physical"):
        kernel = kernel.replace(
            "        result = pl.tile.matmul(scaled, right)",
            "        values = (scaled, x)\n        result = pl.tile.matmul(values[0], right)",
        )
    if reader == "stale":
        kernel = kernel.replace(
            "        side = pl.tile.store(scaled, [0, 0], mirror)",
            """        with pl.reg_scope():
            val = pl.reg.load(x, 0, lanes=128)
            written = pl.reg.store(scaled, 0, val, block_stride=17)
        side = pl.tile.store(scaled, [0, 0], mirror)""",
        )
    program = pl.parse_program(_BINARY_MATMUL_HEADER + _with_authored_nz_result(kernel, dtype="FP16"))
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(OptimizationStrategy.Default)
        boundary = manager.pass_names.index("LowerConfiguredPointwise")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
    path = tmp_path / "authored.msgpack"
    ir.serialize_to_file(snapshot, str(path))
    rows = coverage(probe_path(), path, "Ascend950", mode="tile")
    (arithmetic,) = [site for site in rows["site"] if site["op"] in ("tile.mul", "tile.sub")]
    assert arithmetic["readable_result"] == str(int(reader == "transfer"))
    assert arithmetic["scratch_unknown"] == str(int(reader in ("mixed", "ordered", "stale")))
    expected_bytes = {"flat-store": "4096", "stale": ""}
    assert arithmetic["ordinary_bytes"] == expected_bytes.get(reader, "4352")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
@pytest.mark.parametrize(
    ("reader", "dtype"),
    [("add", "BF16"), ("log", "FP16"), (None, "BF16")],
    ids=["nz-pointwise", "flat-pointwise", "flat-store-and-fifo"],
)
def test_authored_mul_retains_flat_reader(
    ascend_backend: BackendType,
    tmp_path: Path,
    strategy: OptimizationStrategy,
    reader: str | None,
    dtype: str,
) -> None:
    kernel = _binary_matmul_kernel(16, dtype=dtype, side_reader=reader is None)
    if reader is not None:
        expression = "pl.tile.add(scaled, x)" if reader == "add" else "pl.tile.log(scaled)"
        kernel = kernel.replace("pl.tile.matmul(scaled, right)", f"pl.tile.matmul({expression}, right)")
    program = pl.parse_program(_BINARY_MATMUL_HEADER + _with_authored_nz_result(kernel, dtype=dtype))
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        lowered = PassManager.get_strategy(strategy).run_passes(program)
        bundle, _ = emit(lowered)
    assert "pto.tmatmul " in bundle.caller_source
    if reader == "add":
        assert "pto.tmul " not in bundle.caller_source
        assert any("pto.vmi.vmul " in helper.source for helper in bundle.helpers)
        assert any("pto.vmi.vadd " in helper.source for helper in bundle.helpers)
    else:
        assert "pto.tmul " in bundle.caller_source
        assert all("pto.vmi.vmul " not in helper.source for helper in bundle.helpers)
    for line in bundle.caller_source.splitlines():
        if "pto.tmov " in line and line.count("loc=vec") == 2:
            source, destination = line.split(" outs(")
            assert "slayout=none_box" in source and "slayout=row_major" in destination
    if find_ptoas_binary() is not None:
        compile_vf_bundle(bundle, tmp_path)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
@pytest.mark.parametrize(
    "reader",
    [
        "final = pl.tile.log(scaled, high_precision=True)",
        "final = pl.tile.log(pl.tile.sqrt(scaled), high_precision=True)",
        "final = pl.tile.log(pl.tile.relu(scaled), high_precision=True)",
        "final = pl.tile.set_validshape(scaled, 16, 128)",
        "final = pl.tile.log(pl.tile.log(scaled, high_precision=True), high_precision=True)",
        "final = scaled",
        "for i, (carry,) in pl.range(4, init_values=(scaled,)):\n"
        "            final = pl.yield_(pl.tile.log(carry, high_precision=True))",
        "if width != 0:\n"
        "            final = pl.yield_(pl.tile.log(scaled, high_precision=True))\n"
        "        else:\n"
        "            final = pl.yield_(scaled)",
    ],
    ids=["log", "sqrt", "relu", "valid-shape", "chain", "alias", "carry", "join"],
)
def test_authored_fallback_rebinds_inherited_layouts(
    ascend_backend: BackendType, strategy: OptimizationStrategy, reader: str
) -> None:
    kernel = _binary_matmul_kernel(16, dtype="FP16").replace(
        "result = pl.tile.matmul(scaled, right)", reader + "\n        result = pl.tile.matmul(final, right)"
    )
    if "width != 0" in reader:
        kernel = kernel.replace("        self,", "        self,\n        width: pl.Scalar[pl.INDEX],")
    implicit = pl.parse_program(_BINARY_MATMUL_HEADER + kernel)
    authored = pl.parse_program(_BINARY_MATMUL_HEADER + _with_authored_nz_result(kernel, dtype="FP16"))
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(strategy)
        boundary = manager.pass_names.index("LowerConfiguredPointwise") + 1
        prefix, suffix = pipeline(manager.passes[:boundary]), pipeline(manager.passes[boundary:])
        after_implicit = prefix.run(implicit)
        after_authored = prefix.run(authored)
        ir.assert_structural_equal(after_implicit, after_authored, enable_auto_mapping=True)
        lowered = suffix.run(after_authored)
        ir.assert_structural_equal(suffix.run(after_implicit), lowered, enable_auto_mapping=True)
        functions = [
            function
            for function in lowered.functions.values()
            if ir.is_incore_type(function.func_type) or function.func_type == ir.FunctionType.VF
        ]
        bundle = codegen.PTOCodegen().generate_bundle(
            ir.Program(functions, lowered.name, lowered.span), emit_source_loc=False
        )
    assert not bundle.helpers
    pushes = [line for line in bundle.caller_source.splitlines() if "pto.tpush_to_aic(" in line]
    assert len(pushes) == 1 and "compact=2" not in pushes[0]
    assert "blayout=col_major, slayout=row_major" in pushes[0]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
@pytest.mark.parametrize("pitch", ["null", "row_plus_one"])
@pytest.mark.parametrize(
    "reader",
    ["register", "alias", "mixed-alias", "shaped-store", "branch", "reverse-branch", "carry", "tuple"],
)
def test_authored_fallback_restores_physical_layout(
    ascend_backend: BackendType,
    tmp_path: Path,
    strategy: OptimizationStrategy,
    pitch: str,
    reader: str,
) -> None:
    stride = 17 if pitch == "row_plus_one" else 16
    side_reader = reader in ("register", "mixed-alias", "shaped-store")
    kernel = _binary_matmul_kernel(16, dtype="FP16", side_reader=side_reader).replace(
        "        self,", "        self,\n        count: pl.Scalar[pl.INDEX],"
    )
    authored = _with_authored_nz_result(kernel, pitch=pitch, dtype="FP16")
    other = authored[authored.index("        scaled:") : authored.index(" = pl.tile.mul")]
    other = other.replace("scaled:", "other:") + (
        " = pl.tile.move(x, target_memory=pl.Mem.Vec, "
        "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)\n"
    )
    if reader in ("register", "alias", "mixed-alias", "shaped-store"):
        source = "scaled" if reader in ("register", "shaped-store") else "alias"
        prelude = "" if reader in ("register", "shaped-store") else "        alias = scaled\n"
        prelude += f"""        v = pl.tile.create([16, 128], pl.FP16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            for i in pl.hardware_loop(16):
                val = pl.reg.load({source}, i * 16, lanes=128, block_stride={stride})
                written = pl.reg.store(v, i * 128, val)
"""
        # This ND store must consume the flat computation while the raw
        # register load keeps the original physical address calculation.
        if reader == "mixed-alias":
            authored = authored.replace(
                "pl.tile.store(scaled, [0, 0], mirror)", "pl.tile.store(alias, [0, 0], mirror)"
            )
        if reader == "shaped-store":
            authored = authored.replace(
                "pl.tile.store(scaled, [0, 0], mirror)", "pl.tile.store(scaled, [0, 0], mirror, [16, 128])"
            )
        if side_reader:
            authored = authored.replace("        side =", prelude + "        side =")
            prelude = ""
    elif reader in ("branch", "reverse-branch"):
        arms = ("scaled", "other") if reader == "branch" else ("other", "scaled")
        prelude = (
            other
            + f"""        if count != 0:
            v = pl.yield_({arms[0]})
        else:
            v = pl.yield_({arms[1]})
"""
        )
    elif reader == "carry":
        prelude = (
            other
            + """        for i, (carry,) in pl.range(count, init_values=(other,)):
            v = pl.yield_(scaled)
"""
        )
    else:
        prelude = """        z = ((scaled, x), y)
        v = z[0][0]
"""

    program = pl.parse_program(
        _BINARY_MATMUL_HEADER
        + authored.replace(
            "        result = pl.tile.matmul(scaled, right)",
            prelude + "        result = pl.tile.matmul(v, right)",
        )
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        lowered = PassManager.get_strategy(strategy).run_passes(program)
        bundle, _ = emit(lowered)
    source = bundle.caller_source
    assert "pto.tmul " in source
    (restore,) = [
        line
        for line in source.splitlines()
        if "pto.tmov " in line and re.search(r"ins\(%scaled[^ :]+_flat :", line)
    ]
    flat, physical = restore.split(" outs(")
    assert "slayout=none_box" in flat and "slayout=row_major" in physical
    assert ("compact=2" in physical) == (pitch == "row_plus_one")
    match = re.search(r"^(%[\w.]+) :", physical)
    assert match is not None
    packed = match[1]

    class FindPackedAllocation(ir.IRVisitor):
        def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
            if f"%{op.var.name_hint}" == packed:
                self.type = op.var.type
            super().visit_assign_stmt(op)

    allocation = FindPackedAllocation()
    allocation.visit_program(lowered)
    assert isinstance(allocation.type, ir.TileType) and allocation.type.memref is not None
    assert allocation.type.memref.size_ == 8 * stride * 32
    if reader in ("register", "alias", "mixed-alias", "shaped-store"):
        (helper,) = bundle.helpers
        load = re.search(r"pto\.vmi\.vload (%\w+)\[(%\w+)\], (%\w+)", helper.source)
        assert load
        assert re.search(rf"{load[2]} = arith\.muli %i[^,]*, %c16_index", helper.source)
        assert f"{load[3]} = arith.constant {stride} : i16" in helper.source
        adapter = re.search(rf"func\.call @(\w+_tile_adapter)\(({packed}, %\w+)\)", source)
        assert adapter
        args = adapter[2].split(", ")
        adapter_body = source.split(f"func.func private @{adapter[1]}(", 1)[1].split("\n  }", 1)[0]
        base = re.search(r"pto\.tile_buf_addr %arg([01])", adapter_body)
        assert base

        def address(tile: str) -> int:
            match = re.search(rf"{tile} = pto\.alloc_tile addr = %c(\d+)_i64", source)
            assert match
            return int(match[1])

        offset = 0
        if load[1] != "%arg0":
            capture = re.search(rf"{load[1]} = pto\.addptr %arg0, %c(\d+)_index", helper.source)
            assert capture
            offset = int(capture[1]) * 2
        assert address(args[int(base[1])]) + offset == address(packed)
        assert (7 * stride + 15) * 32 + 32 <= allocation.type.memref.size_
    else:
        (push,) = [line for line in source.splitlines() if "pto.tpush_to_aic(" in line]
        assert ("compact=2" in push) == (pitch == "row_plus_one")
    if reader in ("branch", "reverse-branch", "carry"):
        # Allocation can put the incoming yield and the result at different
        # addresses. The copy traverses complete panel payloads and skips the
        # gap in each padded row, including the last row.
        panel_moves = [line for line in source.splitlines() if "pto.tmov ins(%nz_source_panels" in line]
        assert panel_moves
        for copy in panel_moves:
            assert copy.count(f"rows=8, cols={stride * 16}, v_row=8, v_col=256") == 2
            assert copy.count("blayout=row_major, slayout=none_box") == 2
            view_args = re.findall(r"\((%nz_\w+_panels\w*) :", copy)
            assert len(view_args) == 2
            for view_arg in view_args:
                (addr,) = re.findall(rf"{view_arg} = pto\.alloc_tile addr = (%\w+_i64)", source)
                assert re.search(
                    rf"pto\.alloc_tile addr = {addr} [^\n]+blayout=col_major, slayout=row_major", source
                )
        assert not any(
            line.count("loc=vec") == 2 and line.count("blayout=col_major, slayout=row_major") == 2
            for line in source.splitlines()
            if "pto.tmov " in line
        )
    if side_reader:
        assert any(
            re.search(r"ins\(%scaled[^ :]+_flat :", line) and "slayout=none_box" in line
            for line in source.splitlines()
            if "pto.tstore " in line
        )
    if find_ptoas_binary() is not None:
        compile_vf_bundle(bundle, tmp_path)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
@pytest.mark.parametrize("pitch", ["null", "row_plus_one"])
@pytest.mark.parametrize(
    ("consumer", "instruction", "slots"),
    [
        ("add(scaled, x)", "tadd", (0,)),
        ("add(x, scaled)", "tadd", (1,)),
        ("add(scaled, scaled)", "tadd", (0, 1)),
        ("relu(scaled)", "trelu", (0,)),
        ("log(scaled)", "tlog", (0,)),
        ("log(alias)", "tlog", (0,)),
    ],
    ids=["first", "second", "repeated", "relu", "log", "aliased-log"],
)
def test_authored_fallback_forwards_flat_arguments(
    ascend_backend: BackendType,
    tmp_path: Path,
    strategy: OptimizationStrategy,
    pitch: str,
    consumer: str,
    instruction: str,
    slots: tuple[int, ...],
) -> None:
    stride = 17 if pitch == "row_plus_one" else 16
    alias = "        alias = scaled\n" if "alias" in consumer else ""
    kernel = _binary_matmul_kernel(16, dtype="FP16", side_reader=True).replace(
        "        side = pl.tile.store(scaled, [0, 0], mirror)",
        f"""{alias}        updated = pl.tile.{consumer}
        side = pl.tile.store(updated, [0, 0], mirror)
        observed = pl.tile.create([16, 128], pl.FP16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            for i in pl.hardware_loop(16):
                val = pl.reg.load(scaled, i * 16, lanes=128, block_stride={stride})
                written = pl.reg.store(observed, i * 128, val)""",
    )
    kernel = kernel.replace("pl.tile.matmul(scaled, right)", "pl.tile.matmul(observed, right)")
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER + _with_authored_nz_result(kernel, pitch=pitch, dtype="FP16")
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        lowered = PassManager.get_strategy(strategy).run_passes(program)
        bundle, _ = emit(lowered)
    source = bundle.caller_source
    (reader,) = [line for line in source.splitlines() if f"pto.{instruction} " in line]
    inputs, output = reader.split(" outs(")
    tiles = re.findall(r"%[\w.]+", inputs.split(" :", 1)[0])
    assert len(tiles) == (2 if instruction == "tadd" else 1)
    assert tuple(i for i, name in enumerate(tiles) if name.endswith("_flat")) == slots
    assert "slayout=none_box" in output
    assert any(
        output.split(" :", 1)[0] in store and "slayout=none_box" in store
        for store in source.splitlines()
        if "pto.tstore " in store
    )
    assert not any(
        "slayout=row_major" in src
        and "slayout=none_box" in dst
        and src.count("loc=vec") == dst.count("loc=vec") == 1
        for line in source.splitlines()
        if "pto.tmov " in line
        for src, dst in [line.split(" outs(")]
    )
    if find_ptoas_binary() is not None:
        compile_vf_bundle(bundle, tmp_path)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("staged", [False, True], ids=["store", "multistage-add"])
def test_authored_fallback_does_not_forward_flat_value_after_alias_write(
    ascend_backend: BackendType, staged: bool
) -> None:
    kernel = _binary_matmul_kernel(16, dtype="FP16", side_reader=True).replace(
        "        side = pl.tile.store(scaled, [0, 0], mirror)",
        """        alias = scaled
        with pl.reg_scope():
            for i in pl.hardware_loop(16):
                val = pl.reg.load(x, i * 128, lanes=128)
                written = pl.reg.store(alias, i * 16, val, block_stride=17)
        side = pl.tile.store(scaled, [0, 0], mirror)""",
    )
    kernel = _with_authored_nz_result(kernel, dtype="FP16")
    if staged:
        marker = "        scaled:"
        begin, end = kernel.index(marker), kernel.index("        result =")
        body = kernel[begin:end].replace(
            "        side = pl.tile.store(scaled, [0, 0], mirror)",
            """        updated = pl.tile.add(x, scaled)
        stored_side = pl.tile.store(updated, [0, 0], sink)
        side = pl.yield_(stored_side)""",
        )
        loop = "        for step, (sink,) in pl.pipeline(0, 2, 1, stage=2, init_values=(mirror,)):\n"
        kernel = (
            kernel[:begin]
            + loop
            + "".join("    " + line for line in body.splitlines(keepends=True))
            + kernel[end:]
        )
        kernel = kernel.replace("pl.tile.matmul(scaled, right)", "pl.tile.matmul(x, right)")
    program = pl.parse_program(_BINARY_MATMUL_HEADER + kernel)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(OptimizationStrategy.Default)
        boundary = manager.pass_names.index("LowerConfiguredPointwise") + 1
        op = "add" if staged else "store"
        with pytest.raises(ValueError, match=rf"tile\.{op} requires the current flat value"):
            pipeline(manager.passes[:boundary]).run(program)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
@pytest.mark.parametrize("pitch", ["null", "row_plus_one"])
@pytest.mark.parametrize(
    ("operation", "rows", "width", "reverse", "native"),
    [
        ("mul", 16, 48, False, "tmul"),
        ("sub", 1, 128, True, "tsub"),
        ("mul", 1, 128, True, "tcolexpandmul"),
        ("row_expand_sub", 16, 128, False, "trowexpandsub"),
    ],
    ids=["short", "ordered-column-sub", "reversed-column-mul", "row-expand-sub"],
)
def test_authored_mixed_readers_keep_flat_arithmetic(
    ascend_backend: BackendType,
    tmp_path: Path,
    strategy: OptimizationStrategy,
    pitch: str,
    operation: str,
    rows: int,
    width: int,
    reverse: bool,
    native: str,
) -> None:
    kernel = _binary_matmul_kernel(
        rows, dtype="FP16", width=width, operation=operation, reverse=reverse, side_reader=True
    ).replace(
        "        result = pl.tile.matmul(scaled, right)",
        "        z = (scaled, x)\n        result = pl.tile.matmul(z[0], right)",
    )
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER + _with_authored_nz_result(kernel, pitch=pitch, dtype="FP16", width=width)
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        bundle, _ = emit(PassManager.get_strategy(strategy).run_passes(program))
    source = bundle.caller_source
    (arithmetic,) = [line for line in source.splitlines() if f"pto.{native} " in line]
    operands, destination = arithmetic.split(" outs(")
    assert "slayout=none_box" in destination
    if operation == "sub":
        assert re.search(r"ins\(%scaled[^,]+_expanded, %x[^ ]+ :", operands)
    if operation == "row_expand_sub":
        assert "blayout=col_major, slayout=none_box" in operands
    (store,) = [line for line in source.splitlines() if "pto.tstore " in line and "loc=vec" in line]
    assert store.split(" ins(")[1].split(" :", 1)[0] == destination.split(" :", 1)[0]
    (push,) = [line for line in source.splitlines() if "pto.tpush_to_aic(" in line]
    assert ("compact=2" in push) == (pitch == "row_plus_one")
    if width == 48:
        (helper,) = bundle.helpers
        assert "pto.vmi.vgather " in helper.source and "pto.vmi.vload " not in helper.source
        assert f"arith.constant {17 if pitch == 'row_plus_one' else 16} : i16" in helper.source
    else:
        assert not bundle.helpers
    if find_ptoas_binary() is not None:
        compile_vf_bundle(bundle, tmp_path)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
@pytest.mark.parametrize("pitch", ["null", "row_plus_one"])
def test_authored_short_vec_move_retains_nz_pitch(
    ascend_backend: BackendType, strategy: OptimizationStrategy, pitch: str
) -> None:
    move = (
        "scaled = pl.tile.move(x, target_memory=pl.Mem.Vec, "
        "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)"
    )
    kernel = _binary_matmul_kernel(16, dtype="FP16", width=48).replace("scaled = pl.tile.mul(x, y)", move)
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER + _with_authored_nz_result(kernel, pitch=pitch, dtype="FP16", width=48)
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(strategy)
        boundary = manager.pass_names.index("LowerConfiguredPointwise")
        selected = pipeline(manager.passes[:boundary]).run(program)
        snapshot = ir.python_print(selected, explicit_layout=True)
        assert ("compact=pl.CompactMode.row_plus_one" in snapshot) == (pitch == "row_plus_one")
        bundle, _ = emit(selected, pipeline(manager.passes[boundary:]))
    (helper,) = bundle.helpers
    assert "pto.vmi.vgather " in helper.source and "pto.vmi.vload " not in helper.source
    assert f"arith.constant {17 if pitch == 'row_plus_one' else 16} : i16" in helper.source
    (push,) = [line for line in bundle.caller_source.splitlines() if "pto.tpush_to_aic(" in line]
    assert ("compact=2" in push) == (pitch == "row_plus_one")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_authored_mul_requires_exact_transfer(ascend_backend: BackendType) -> None:
    class ChangeTransfer(ir.IRMutator):
        def visit_call(self, op: ir.Call) -> ir.Expr:
            if (
                op.op.name == ir.get_op("tile.move").name
                and isinstance(op.args[0].type, ir.TileType)
                and op.args[0].type.memory_space == ir.MemorySpace.Vec
                and isinstance(op.type, ir.TileType)
                and op.type.memory_space in (ir.MemorySpace.Mat, ir.MemorySpace.Left)
            ):
                return ir.Call(op.op, op.args, {**op.kwargs, "lane_stride": 16}, op.attrs, op.type, op.span)
            return super().visit_call(op)

    program = pl.parse_program(
        _BINARY_MATMUL_HEADER
        + _with_authored_nz_result(_binary_matmul_kernel(16, name="modified"))
        + _with_authored_nz_result(
            _binary_matmul_kernel(16, name="configured_pointwise_vf")
            .replace("x = pl.tile.load", "configured_pointwise_destination = pl.tile.load")
            .replace("pl.tile.mul(x, y)", "pl.tile.mul(configured_pointwise_destination, y)")
        )
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("LowerConfiguredPointwise")
        typed = pipeline(manager.passes[:boundary]).run(program)
        functions = [
            ChangeTransfer().visit_function(function) if function.name == "modified" else function
            for function in typed.functions.values()
        ]
        lowered = manager.passes[boundary](ir.Program(functions, typed.name, typed.span))
    visitor = _MultiplyAssignments()
    visitor.visit_program(lowered)
    (assignment,) = visitor.assignments
    assert isinstance(assignment.var.type, ir.TileType) and assignment.var.type.tile_view is None
    (helper,) = [
        function for function in lowered.functions.values() if function.func_type == ir.FunctionType.VF
    ]
    assert helper.name != "configured_pointwise_vf"
    eligible = ir.Program(
        [function for function in lowered.functions.values() if function.name != "modified"],
        lowered.name,
        lowered.span,
    )
    printed = ir.python_print(eligible)
    assert f"self.{helper.name}(" in printed
    ir.assert_structural_equal(eligible, pl.parse_program(printed), enable_auto_mapping=True)


@pytest.mark.parametrize(
    ("ascend_backend", "planner"),
    [
        (BackendType.Ascend910, passes.MemoryPlanner.PYPTO),
        (BackendType.Ascend950, passes.MemoryPlanner.PTOAS),
    ],
    indirect=["ascend_backend"],
)
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
def test_authored_mul_uses_ordinary_arithmetic_when_addressed_writer_is_unavailable(
    ascend_backend: BackendType, planner: passes.MemoryPlanner, strategy: OptimizationStrategy
) -> None:
    dtype = "FP16" if ascend_backend == BackendType.Ascend910 else "BF16"
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER + _with_authored_nz_result(_binary_matmul_kernel(16, dtype=dtype), dtype=dtype)
    )
    with passes.PassContext([], memory_planner=planner):
        manager = PassManager.get_strategy(strategy)
        boundary = manager.pass_names.index("LowerConfiguredPointwise")
        lowered = pipeline(manager.passes[: boundary + 1]).run(program)
    visitor = _MultiplyAssignments()
    visitor.visit_program(lowered)
    (assignment,) = visitor.assignments
    assert isinstance(assignment.var.type, ir.TileType) and assignment.var.type.tile_view is None
    assert not any(function.func_type == ir.FunctionType.VF for function in lowered.functions.values())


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
@pytest.mark.parametrize(
    ("neighbor", "declaration", "nested"),
    [
        ("", "", False),
        ("last", 'pl.MemRef("hold", slots=2)[0], ', False),
        ("first", 'pl.MemRef("hold", slots=2)[1], ', False),
        ("last", "", False),
        ("last", 'pl.MemRef("hold"), ', False),
        ("last", 'pl.MemRef("hold", slots=2)[1], ', True),
    ],
    ids=["solo", "slot-after", "slot-before", "unbound", "single-slot", "nested-alias"],
)
def test_deferred_declaration_pins_only_its_kernel(
    ascend_backend: BackendType, tmp_path: Path, neighbor: str, declaration: str, nested: bool
) -> None:
    independent = _binary_matmul_kernel(16, dtype="FP16", name="middle")
    kernel = independent
    if neighbor:
        side = _binary_matmul_kernel(16, dtype="FP16", name=neighbor, side_reader=True)
        hold = (
            f"hold: pl.Tile[[16, 128], pl.FP16, {declaration}pl.Mem.Vec] = "
            "pl.tile.load(a, [0, 0], [16, 128], target_memory=pl.Mem.Vec)"
        )
        side_store = f"{hold}\n        side = pl.tile.store(hold, [0, 0], mirror)"
        if nested:
            side_store = f"""side = mirror
        for i in pl.range(2):
            {hold}
            alias = hold
            side = pl.tile.store(alias, [0, 0], mirror)"""
        side = side.replace("side = pl.tile.store(scaled, [0, 0], mirror)", side_store)
        kernel = side + independent if neighbor == "first" else independent + side
    program = pl.parse_program(_BINARY_MATMUL_HEADER + kernel)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            output = tmp_path / strategy.name
            ir.compile(
                program,
                output_dir=str(output),
                strategy=strategy,
                backend_type=ascend_backend,
                dump_passes=False,
                skip_ptoas=True,
            )
            for caller in ("middle", neighbor) if neighbor else ("middle",):
                (path,) = (output / "kernels").rglob(f"{caller}.pto")
                source = path.read_text()
                optimized = strategy == OptimizationStrategy.AutoLayout and (
                    caller == "middle" or not declaration
                )
                assert ("pto.vmi.vmul " in source) == optimized
                assert ("pto.tmul " in source) != optimized
                (push,) = [line for line in source.splitlines() if "pto.tpush_to_aic(" in line]
                assert ("compact=2" in push) == optimized
                if caller == neighbor and declaration and strategy == OptimizationStrategy.AutoLayout:
                    ordinary = tmp_path / OptimizationStrategy.Default.name / path.relative_to(output)
                    assert source == ordinary.read_text()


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
    fixed = [row for row in rows["site"] if row["op"] == "tile.load"]
    assert fixed and all(row["offered"] == row["priced"] == "0" for row in fixed)
    reasons = {(row["site"], row["fixed_reason"]) for row in rows["diagnostic"] if row["issue"] == "fixed"}
    assert all(
        row["access"] == "load_window" and (row["id"], "missing_ordinary_offer") in reasons for row in fixed
    )

    multiply = ir.get_op("tile.mul").name
    products = [row for row in rows["site"] if row["op"] == multiply]
    assert products and all(row["uses_pypto_planner"] == "1" for row in products)
    assert {row["function"]: row["independent_device_entry"] for row in products} == {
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


def _flat_input_choices(ledger: dict[str, list[list[str]]], site: str) -> set[str]:
    ordered = {}
    for row in ledger["pointwise_input"]:
        if row[0] == site:
            ordered.setdefault(row[1], []).append(row)
    return {choice for choice, inputs in ordered.items() if all(row[9] == "none_box" for row in inputs)}


def _assert_matrix_input_variants(
    ledger: dict[str, list[list[str]]], site: str, masks: set[tuple[int, ...]]
) -> None:
    outputs = [row for row in ledger["pointwise_output"] if row[0] == site and row[9] == "row_major"]
    pitches = ("null", "row_plus_one")
    independent = {(0,), (1,)} <= masks
    expected = set()
    for slots in masks | {()}:
        assignments = (
            itertools.product(pitches, repeat=len(slots))
            if independent or not slots
            else (tuple(pitch for _ in slots) for pitch in pitches)
        )
        expected.update(
            (tuple(zip(slots, assignment, strict=True)), output)
            for assignment in assignments
            for output in pitches
        )
    actual = set()
    for output in outputs:
        rows = [row for row in ledger["pointwise_input"] if row[:2] == output[:2]]
        blocked = [row for row in rows if row[9] == "row_major"]
        if blocked:
            assert any(row[:2] == output[:2] and float(row[4]) > 0 for row in ledger["action_estimate"])
        variant = (tuple((int(row[2]), row[12]) for row in blocked), output[12])
        assert variant not in actual
        actual.add(variant)
    assert actual == expected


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
    configured_choices = {row[1] for row in rows["action"] if row[0] == producer and row[6] == "1"}
    for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
        if site != producer or choice not in configured_choices:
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
        split = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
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
        for _, _, layout, _, _, footprint, writer in copies:
            assert writer == "1"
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
            assert len(bundle.helpers) == selected_writer_count(ledger)
            for explicit_layout in (False, True):
                authored = pl.parse_program(ir.python_print(selected, explicit_layout=explicit_layout))
                ir.assert_structural_equal(selected, authored, enable_auto_mapping=True)
                authored_bundle, authored_vec = emit(authored, suffix)
                assert authored_vec == actual_vec
                assert authored_bundle.caller_source == bundle.caller_source
                assert [helper.source for helper in authored_bundle.helpers] == [
                    helper.source for helper in bundle.helpers
                ]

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


def _cast_matmul(
    source_dtype: str,
    width: int,
    mode: str,
    saturation: str | None,
    *,
    pitch: str | None = None,
    native_layout: str | None = None,
) -> ir.Program:
    dst_dtype = "FP32" if source_dtype == "FP16" else "FP16"
    native_attrs = "" if saturation is None else f", saturation_mode='{saturation}'"
    if native_layout is not None:
        native_attrs += f", layout=pl.{native_layout}"
    kernel = f"""
@pl.program
class CastToCube:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[16, {width}], pl.{source_dtype}],
               b: pl.Tensor[[{width}, 64], pl.{dst_dtype}],
               c: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        x = pl.tile.load(a, [0, 0], [16, {width}], target_memory=pl.Mem.Vec)
        rhs = pl.tile.load(b, [0, 0], [{width}, 64], target_memory=pl.Mem.Mat)
        scaled = pl.tile.cast(x, target_type=pl.{dst_dtype}, mode="{mode}"{native_attrs})
        acc = pl.tile.matmul(scaled, rhs)
        return pl.tile.store(acc, [0, 0], c)
"""
    if pitch is not None:
        kernel = _with_authored_nz_result(kernel, pitch=pitch, width=width, dtype=dst_dtype)
    return pl.parse_program(kernel)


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
        boundary = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
        suffix = pipeline(manager.passes[boundary:])
        ordinary, rows = materialize(probe, source, tmp_path / "ordinary.msgpack", "Ascend950", "declared")
        ordinary_bundle, _ = emit(ordinary, suffix)
        assert not ordinary_bundle.helpers and "pto.tcvt " in ordinary_bundle.caller_source
        cast, (reader,) = _producer_and_readers(rows, "tile.cast", reader_count=1)
        configured_choices = {row[1] for row in rows["action"] if row[0] == cast and row[6] == "1"}
        if not direct:
            assert not configured_choices
            authored = _cast_matmul(source_dtype, width, mode, saturation, pitch="row_plus_one")
            for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
                bundle, _ = emit(PassManager.get_strategy(strategy).run_passes(authored))
                assert not bundle.helpers and "pto.tcvt " in bundle.caller_source
            return
        pitches = set()
        flat = _flat_input_choices(rows, cast)
        assert len(flat) == 3
        for site, choice, _, _, layout, modeled_cycles, footprint, *_ in rows["choice"]:
            if site != cast or choice not in configured_choices & flat:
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
            for explicit_layout in (False, True):
                printed = ir.python_print(selected, explicit_layout=explicit_layout)
                ir.assert_structural_equal(selected, pl.parse_program(printed), enable_auto_mapping=True)
            bundle, actual_vec = emit(selected, suffix)
            assert len(bundle.helpers) == selected_writer_count(ledger)
            authored = _cast_matmul(
                source_dtype, width, mode, saturation, pitch="row_plus_one" if pitch == 17 else "null"
            )
            _assert_authored_lowering_matches(authored, bundle, actual_vec)
            (vec,) = [row for row in ledger["capacity"] if row[2] == "Vec"]
            assert vec[-1] == "ok" and actual_vec == int(vec[4])
            assert "pto.tcvt " not in bundle.caller_source
            (helper,) = bundle.helpers
            body = helper.source
            paths = int(width >= 64) + int(width % 64 != 0)
            assert body.count("pto.vmi.vcvt ") == body.count("pto.vmi.vstore ") == paths
            assert ("pto.vmi.vload " in body) == (width >= 64)
            assert ("pto.vmi.vgather " in body) == (width % 64 != 0)
            full_chunks, tail_columns = divmod(width, 64)
            has_tail = bool(tail_columns)
            chunks = full_chunks + has_tail
            row_chunks = 16 * chunks
            # Each executed row/chunk has a loop step, read, conversion and
            # store. Narrowing packs each result, widening rearranges gathers.
            predicates = paths + 1 + has_tail if widening else 2 * paths
            rearrangements = 16 * has_tail if widening else row_chunks
            extra_panel_addresses = 16 * (width * dst_bytes // 32 - chunks) if pitch == 16 else 0
            expected_cycles = (
                1
                + full_chunks
                + 4 * row_chunks
                + predicates
                + has_tail
                + rearrangements
                + extra_panel_addresses
            )
            assert float(modeled_cycles) == expected_cycles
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


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_authored_cast_retains_explicit_native_layout(ascend_backend: BackendType) -> None:
    with pytest.raises(ParserTypeError, match="RowPlusOne tile.cast requires layout=pl.NZ"):
        _cast_matmul("FP16", 128, "rint", None, pitch="row_plus_one", native_layout="ND")
    program = _cast_matmul("FP16", 128, "rint", None, pitch="null", native_layout="ND")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            bundle, _ = emit(PassManager.get_strategy(strategy).run_passes(program))
            assert not bundle.helpers
            assert "pto.tcvt " in bundle.caller_source
            assert any(
                "pto.tmov " in line and line.count("loc=vec") == 2
                for line in bundle.caller_source.splitlines()
            )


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
        ("add", 16, 144, False, False),
        ("sub", 16, 256, False, False),
        ("sub", 16, 256, True, False),
        ("mul", 16, 256, False, True),
        ("sub", 1, 128, True, False),
        ("sub", 1, 144, True, False),
        ("col_expand_sub", 1, 128, False, False),
        ("col_expand_sub", 1, 144, False, False),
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
    kernel = _binary_matmul_kernel(
        second_rows, width=width, operation=operation, reverse=reverse, repeated=repeated
    )
    program = pl.parse_program(_BINARY_MATMUL_HEADER + kernel)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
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
        writer_choices = {
            row[1]
            for row in rows["action"]
            if row[0] == producer and row[4] == "configured" and row[6] == "1"
        }
        flat = _flat_input_choices(rows, producer)
        assert len(writer_choices & flat) == 2
        # Full equal-shape matrices admit both NZ pitches independently per source.
        masks = {(0, 1)} if repeated else {(0,), (1,), (0, 1)}
        if operation.startswith("col_expand") or second_rows != 16 or width % 128:
            masks = set()
        _assert_matrix_input_variants(rows, producer, masks)
        writer_choices &= flat
        pitches = set()
        for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
            if site != producer or choice not in writer_choices:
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
            if second_rows == 16:
                assert not any(
                    function.func_type == ir.FunctionType.VF for function in selected.functions.values()
                )
                if operation == "mul" and repeated:
                    pitch = ir.CompactMode.row_plus_one if stride == 17 else ir.CompactMode.null
                    _multiply_result(selected, configured=True, pitch=pitch)
            bundle, actual_vec = emit(selected, suffix)
            assert len(bundle.helpers) == selected_writer_count(ledger)
            authored = pl.parse_program(
                _BINARY_MATMUL_HEADER
                + _with_authored_nz_result(
                    kernel, width=width, pitch="row_plus_one" if stride == 17 else "null"
                )
            )
            _assert_authored_lowering_matches(authored, bundle, actual_vec)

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
            has_tail = width % 128 != 0
            assert body.count("pto.vmi.vstore ") == 1 + int(has_tail)
            assert body.count("pto.vmi.vgather ") == 2 * int(has_tail)
            assert f"arith.constant {stride} : i16" in body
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
        boundary = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
        suffix = pipeline(manager.passes[boundary:])
        ordinary, rows = materialize(probe, source, tmp_path / "ordinary.msgpack", "Ascend950", "declared")
        ordinary_bundle, _ = emit(ordinary, suffix)
        assert not ordinary_bundle.helpers
        assert f"pto.trowexpand{operation} " in ordinary_bundle.caller_source
        producer, (reader,) = _producer_and_readers(rows, f"tile.{op}", reader_count=1)
        configured_choices = {row[1] for row in rows["action"] if row[0] == producer and row[6] == "1"}
        pitches = set()
        for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
            if site != producer or choice not in configured_choices:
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
        boundary = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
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
    ("operation", "dtype", "width"),
    [
        ("abs", "FP16", 32),
        ("abs", "FP16", 256),
        ("neg", "FP16", 128),
        ("neg", "FP16", 144),
        ("exp", "FP16", 128),
        ("exp", "FP16", 144),
        ("sqrt", "FP16", 128),
        ("sqrt", "FP16", 144),
        ("sqrt", "FP32", 64),
        ("sqrt", "FP32", 32),
        ("relu", "FP16", 128),
        ("relu", "FP16", 48),
        ("relu", "FP32", 64),
        ("relu", "FP32", 80),
    ],
)
def test_unary_writer_choices(
    ascend_backend: BackendType, tmp_path: Path, operation: str, dtype: str, width: int
) -> None:
    element_bytes = 2 if dtype == "FP16" else 4
    lanes = 256 // element_bytes
    kernel = _binary_matmul_kernel(16, dtype=dtype, width=width, operation=operation)
    program = pl.parse_program(_BINARY_MATMUL_HEADER + kernel)
    source = tmp_path / "input.msgpack"
    probe = probe_path()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
        suffix = pipeline(manager.passes[boundary:])
        ordinary, rows = materialize(probe, source, tmp_path / "ordinary.msgpack", "Ascend950", "declared")
        ordinary_bundle, _ = emit(ordinary, suffix)
        assert not ordinary_bundle.helpers
        assert f"pto.t{operation} " in ordinary_bundle.caller_source
        producer, (reader,) = _producer_and_readers(rows, f"tile.{operation}", reader_count=1)
        configured_choices = {row[1] for row in rows["action"] if row[0] == producer and row[6] == "1"}
        if configured_choices:
            _assert_matrix_input_variants(rows, producer, {(0,)} if width % lanes == 0 else set())
        pitches = set()
        for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
            if site != producer or choice not in configured_choices & _flat_input_choices(rows, producer):
                continue
            pitch = int(footprint) // (width * element_bytes)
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
            bundle, actual_vec = emit(selected, suffix)
            assert len(bundle.helpers) == selected_writer_count(ledger)
            authored = pl.parse_program(
                _BINARY_MATMUL_HEADER
                + _with_authored_nz_result(
                    kernel, dtype=dtype, width=width, pitch="row_plus_one" if pitch == 17 else "null"
                )
            )
            _assert_authored_lowering_matches(authored, bundle, actual_vec)

            (helper,) = bundle.helpers
            body = helper.source
            opcode = "vmuls" if operation == "neg" else f"v{operation}"
            paths = int(width >= lanes) + int(width % lanes != 0)
            assert body.count(f"pto.vmi.{opcode} ") == body.count("pto.vmi.vstore ") == paths
            assert ("pto.vmi.vload " in body) == (width >= lanes)
            assert ("pto.vmi.vgather " in body) == (width % lanes != 0)
            assert f"arith.constant {pitch} : i16" in body
            if operation == "neg":
                assert re.search(r"arith\.constant -1\.0+e\+00 : f16", body)
            assert f"pto.t{operation} " not in bundle.caller_source
            if find_ptoas_binary() is not None:
                compile_vf_bundle(bundle, tmp_path)
        assert pitches == {16, 17}


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("operation", ["sqrt", "relu"])
@pytest.mark.parametrize("strategy", [OptimizationStrategy.Default, OptimizationStrategy.AutoLayout])
def test_unary_writer_respects_flat_reader_in_independent_kernel(
    ascend_backend: BackendType, tmp_path: Path, operation: str, strategy: OptimizationStrategy
) -> None:
    direct = _binary_matmul_kernel(16, dtype="FP16", operation=operation, name="direct")
    if strategy == OptimizationStrategy.Default:
        direct = _with_authored_nz_result(direct, dtype="FP16")
    flat = _binary_matmul_kernel(16, dtype="FP16", operation=operation, side_reader=True, name="flat")
    source = _BINARY_MATMUL_HEADER + direct + _with_authored_nz_result(flat, dtype="FP16")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        ir.compile(
            pl.parse_program(source),
            output_dir=str(tmp_path),
            strategy=strategy,
            backend_type=ascend_backend,
            dump_passes=False,
            skip_ptoas=True,
        )
    direct_pto = (tmp_path / "kernels/direct.pto").read_text()
    flat_pto = (tmp_path / "kernels/flat.pto").read_text()
    assert f"pto.t{operation} " not in direct_pto and "compact=2" in direct_pto
    assert f"pto.t{operation} " in flat_pto
    assert f"pto.vmi.v{operation} " in direct_pto
    assert f"pto.vmi.v{operation} " not in flat_pto


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("runtime", [False, True], ids=["literal", "runtime"])
def test_authored_scalar_subtraction_matches_selection(
    ascend_backend: BackendType, runtime: bool, tmp_path: Path
) -> None:
    width = 96 if runtime else 64
    kernel = _binary_matmul_kernel(16, dtype="FP32", width=width, operation="abs")
    if runtime:
        kernel = kernel.replace("        self,", "        self,\n        scale: pl.Scalar[pl.FP32],")
    operand = "scale" if runtime else "0.5"
    kernel = kernel.replace("pl.tile.abs(x)", f"pl.tile.subs(x, {operand})")
    plain = pl.parse_program(_BINARY_MATMUL_HEADER + kernel)
    authored = pl.parse_program(
        _BINARY_MATMUL_HEADER + _with_authored_nz_result(kernel, width=width, dtype="FP32")
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = auto.pass_names.index("AutoLayout")
        source = tmp_path / "scalar.msgpack"
        ir.serialize_to_file(pipeline(auto.passes[:boundary]).run(plain), str(source))
        probe = probe_path()
        _, rows = materialize(probe, source, tmp_path / "declared.msgpack", "Ascend950", "declared")
        producer, (reader,) = _producer_and_readers(rows, "tile.subs", reader_count=1)
        [(choice, layout)] = [
            (row[1], row[4])
            for row in rows["choice"]
            if row[0] == producer
            and row[2] == "0"
            and int(row[6]) == 17 * width * 4
            and row[1] in _flat_input_choices(rows, producer)
        ]
        [reader_choice] = [row[1] for row in rows["demand"] if row[0] == reader and row[3] == layout]
        selected, ledger = materialize(
            probe,
            source,
            tmp_path / "selected.msgpack",
            "Ascend950",
            "forced",
            f"{producer}={choice}",
            f"{reader}={reader_choice}",
        )
        assert not any(function.func_type == ir.FunctionType.VF for function in selected.functions.values())
        bundle, actual_vec = emit(selected, pipeline(auto.passes[boundary + 1 :]))
        assert len(bundle.helpers) == selected_writer_count(ledger) == 1
        (helper,) = bundle.helpers
        assert "arith.negf " in helper.source and "pto.vmi.vadds " in helper.source
        _assert_authored_lowering_matches(authored, bundle, actual_vec)
    if find_ptoas_binary() is not None:
        compile_vf_bundle(bundle, tmp_path)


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


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("rows", "repeated", "reverse"), [(16, True, False), (32, False, False), (32, False, True)]
)
@pytest.mark.parametrize("dtype", ["FP16", "FP32"])
@pytest.mark.parametrize(("operation", "isa"), [("maximum", "max"), ("minimum", "min")])
def test_extrema_join_registered_pointwise_choices(
    ascend_backend: BackendType,
    tmp_path: Path,
    rows: int,
    repeated: bool,
    reverse: bool,
    dtype: str,
    operation: str,
    isa: str,
) -> None:
    probe = probe_path()
    source = tmp_path / f"{operation}.msgpack"
    program = maximum_matmul(rows, dtype=dtype, repeated=repeated, operation=operation, reverse=reverse)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        default = PassManager.get_strategy()
        split = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
        ir.serialize_to_file(pipeline(default.passes[:split]).run(program), str(source))
        suffix = pipeline(default.passes[split:])
        declared, ledger = materialize(probe, source, tmp_path / "declared.msgpack", "Ascend950", "declared")
        producer, (consumer,) = _producer_and_readers(ledger, f"tile.{operation}", reader_count=1)
        [declared_choice] = [row[1] for row in ledger["choice"] if row[0] == producer and row[2] == "1"]
        assert any(
            row[:2] == [producer, declared_choice] and float(row[4]) > 0 for row in ledger["action_estimate"]
        )
        inputs = [row for row in ledger["pointwise_input"] if row[:2] == [producer, declared_choice]]
        assert [row[2] for row in inputs] == ["0", "1"]
        assert (inputs[0][3] == inputs[1][3]) == repeated
        ordinary, _ = emit(declared, suffix)
        default_bundle, _ = emit(default.run_passes(program))
        assert ordinary.caller_source == default_bundle.caller_source
        assert not ordinary.helpers and f"pto.t{isa} " in ordinary.caller_source

        configured = {row[1] for row in ledger["action"] if row[0] == producer and row[6] == "1"}
        masks = {(0, 1)} if repeated else {(0,), (1,), (0, 1)}
        _assert_matrix_input_variants(ledger, producer, masks)
        outputs = [
            row
            for row in ledger["pointwise_output"]
            if row[0] == producer and row[1] in configured & _flat_input_choices(ledger, producer)
        ]
        assert len(outputs) == 2
        by_pitch = {}
        for record in outputs:
            choice, compact = record[1], record[-1]
            [layout] = [row[4] for row in ledger["choice"] if row[:2] == [producer, choice]]
            [reader_choice] = [row[1] for row in ledger["demand"] if row[0] == consumer and row[3] == layout]
            selected, forced = materialize(
                probe,
                source,
                tmp_path / f"forced_{compact}.msgpack",
                "Ascend950",
                "forced",
                f"{producer}={choice}",
                f"{consumer}={reader_choice}",
            )
            assert not forced["selected_copy"]
            bundle, vec = emit(selected, suffix)
            assert len(bundle.helpers) == selected_writer_count(forced) == 1
            (helper,) = bundle.helpers
            assert helper.source.count("pto.vmi.vload ") == 2
            assert helper.source.count(f"pto.vmi.v{isa} ") == helper.source.count("pto.vmi.vstore ") == 1
            pitch = "row_plus_one" if compact == "row_plus_one" else "null"
            stride = rows + int(pitch == "row_plus_one")
            assert f"arith.constant {stride} : i16" in helper.source
            assert f"pto.t{isa} " not in bundle.caller_source
            _assert_authored_lowering_matches(
                maximum_matmul(
                    rows, dtype=dtype, repeated=repeated, pitch=pitch, operation=operation, reverse=reverse
                ),
                bundle,
                vec,
            )
            if find_ptoas_binary() is not None:
                ptoas_dir = tmp_path / pitch
                ptoas_dir.mkdir()
                compile_vf_bundle(bundle, ptoas_dir)
            by_pitch[pitch] = bundle
        assert set(by_pitch) == {"null", "row_plus_one"}

        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        selected, solved = materialize(probe, source, tmp_path / "solver.msgpack", "Ascend950", "solver")
        solved_bundle, _ = emit(selected, suffix)
        auto_bundle, _ = emit(auto.run_passes(program))
        assert len(solved_bundle.helpers) == selected_writer_count(solved) == len(auto_bundle.helpers) == 1
        assert auto_bundle.caller_source == solved_bundle.caller_source
        assert auto_bundle.caller_source == by_pitch["row_plus_one"].caller_source
        assert auto_bundle.helpers[0].source == by_pitch["row_plus_one"].helpers[0].source


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("dtype", "broadcast"), [("FP32", True), ("BF16", False)], ids=["broadcast-row", "unproved-dtype"]
)
@pytest.mark.parametrize(("operation", "isa"), [("maximum", "max"), ("minimum", "min")])
def test_extrema_retain_ordinary_binding_outside_proved_signature(
    ascend_backend: BackendType, tmp_path: Path, dtype: str, broadcast: bool, operation: str, isa: str
) -> None:
    program = maximum_matmul(16, dtype=dtype, broadcast=broadcast, operation=operation)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        default = PassManager.get_strategy()
        split = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
        source = tmp_path / f"{operation}.msgpack"
        ir.serialize_to_file(pipeline(default.passes[:split]).run(program), str(source))
        trace = coverage(probe_path(), source, "Ascend950", mode="tile")
        [extrema] = [row for row in trace["site"] if row["op"] == f"tile.{operation}"]
        assert extrema["offered"] == extrema["priced"] == "0"
        ordinary, _ = emit(default.run_passes(program))
        auto, _ = emit(PassManager.get_strategy(OptimizationStrategy.AutoLayout).run_passes(program))
        assert not ordinary.helpers and not auto.helpers
        assert f"pto.t{isa} " in ordinary.caller_source and f"pto.t{isa} " in auto.caller_source


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(("operation", "isa"), [("maximum", "max"), ("minimum", "min")])
def test_fp32_extrema_keep_other_target_native_binding(
    ascend_backend: BackendType, operation: str, isa: str
) -> None:
    program = pl.parse_program(f"""
@pl.program
class OrdinaryExtrema:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16, 128], pl.FP32], y: pl.Tensor[[16, 128], pl.FP32],
               out: pl.Out[pl.Tensor[[16, 128], pl.FP32]]) -> pl.Tensor[[16, 128], pl.FP32]:
        a = pl.tile.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
        b = pl.tile.load(y, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
        return pl.tile.store(pl.tile.{operation}(a, b), [0, 0], out)
""")
    with passes.PassContext([], enable_buffer_ir=False):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            bundle, _ = emit(PassManager.get_strategy(strategy).run_passes(program))
            assert bundle.caller_source.count(f"pto.t{isa} ") == 1
            assert not bundle.helpers


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("operation, isa", [("maximum", "max"), ("minimum", "min")])
def test_extrema_keep_flat_store_binding(
    ascend_backend: BackendType, tmp_path: Path, operation: str, isa: str
) -> None:
    program = pl.parse_program(
        _BINARY_MATMUL_HEADER + _binary_matmul_kernel(16, dtype="FP16", operation=operation, side_reader=True)
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        source = tmp_path / "flat-user.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        trace = coverage(probe_path(), source, "Ascend950", mode="tile")
        (producer,) = [site for site in trace["site"] if site["op"] == f"tile.{operation}"]
        assert int(producer["offered"]) >= 3
        auto, _ = emit(snapshot, pipeline(manager.passes[boundary:]))
    assert auto.caller_source.count(f"pto.t{isa} ") == 1
    assert auto.caller_source.count("pto.tstore ") == 2
    assert auto.caller_source.count("pto.tpush_to_aic(") == 1
    assert all(f"pto.vmi.v{isa} " not in helper.source for helper in auto.helpers)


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
        split = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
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


def _authored_nz_raw_reader(
    rows: int,
    op: str,
    binding: str = "",
    *,
    padded: bool = True,
    offset: str = "row * 16",
    trip_count: int | None = None,
) -> ir.Program:
    dtype, compute = {
        "mul": ("FP16", "pl.tile.mul(source, source)"),
        "cast": ("FP32", 'pl.tile.cast(source, target_type=pl.FP16, mode="rint")'),
        "legalized": ("INT32", 'pl.tile.cast(source, target_type=pl.FP16, mode="rint")'),
    }[op]
    pitch = rows + int(padded)
    compact = ", compact=pl.CompactMode.row_plus_one" if padded else ""
    return pl.parse_program(f"""
@pl.program
class AuthoredNzReader:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, inp: pl.Tensor[[{rows}, 128], pl.{dtype}],
               out: pl.Out[pl.Tensor[[{rows}, 128], pl.FP16]]) -> pl.Tensor[[{rows}, 128], pl.FP16]:
        source = pl.tile.load(inp, [0, 0], [{rows}, 128], target_memory=pl.Mem.Vec)
        product: pl.Tile[
            [{rows}, 128], pl.FP16, {binding}pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512{compact}),
        ] = {compute}
        result = pl.tile.create([{rows}, 128], pl.FP16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            for row in pl.hardware_loop({trip_count or rows}):
                address = {offset}
                lanes = pl.reg.load(product, address, lanes=128, block_stride={pitch})
                written = pl.reg.store(result, row * 128, lanes)
        stored = pl.tile.store(result, [0, 0], out)
        return stored
""")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("rows,padded", [(16, True), (32, True), (16, False)])
@pytest.mark.parametrize("op", ["mul", "cast", "legalized"])
@pytest.mark.parametrize("named", [False, True], ids=["free", "named"])
def test_authored_nz_backing_reaches_raw_reader(
    ascend_backend: BackendType, tmp_path: Path, rows: int, padded: bool, op: str, named: bool
) -> None:
    program = _authored_nz_raw_reader(rows, op, 'pl.MemRef("known"), ' if named else "", padded=padded)
    pitch = rows + int(padded)
    storage = pitch * 128 * 2
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            lowered = PassManager.get_strategy(strategy).run_passes(program)
            printed = ir.python_print(lowered, format=False)
            # Slot sizing alone does not prove the reader still uses the
            # authored pitch. Check the actual Tile captured by the raw VF.
            (reader,) = [
                line
                for line in printed.splitlines()
                if "pl.reg.load(product" in line and f"block_stride={pitch}" in line
            ]
            capture = re.search(r"pl\.reg\.load\((\w+),", reader)
            assert capture
            (result,) = [line for line in printed.splitlines() if line.lstrip().startswith(capture[1] + ":")]
            assert f", {storage})" in result
            assert "blayout=pl.TileLayout.col_major" in result
            assert "slayout=pl.TileLayout.row_major" in result
            assert ("compact=pl.CompactMode.row_plus_one" in result) == padded
            if named:
                assert "pl.MemRef(known," in result
                assert f"known: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, {storage}, pinned=True)" in printed
            if op == "legalized":
                assert "target_type=pl.FP32" in printed or '"target_type": pl.FP32' in printed
            bundle, _ = emit(lowered)
            (helper,) = bundle.helpers
            assert f"arith.constant {pitch} : i16" in helper.source
            if find_ptoas_binary() is not None:
                sdk_dir = tmp_path / strategy.name
                sdk_dir.mkdir()
                compile_vf_bundle(bundle, sdk_dir)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("operation", "coefficient_width", "scratch"),
    [
        ("maximum", 0, False),
        ("minimum", 0, False),
        ("row_expand_add", 1, True),
        ("row_expand_add", 8, False),
        ("row_expand_add", 8, True),
        ("log", 0, False),
    ],
    ids=["maximum", "minimum", "row-column-scratch", "row-packed", "row-packed-scratch", "log"],
)
@pytest.mark.parametrize("named", [False, True], ids=["free", "named"])
@pytest.mark.parametrize(("padded", "trips"), [(True, 16), (False, 2)], ids=["padded", "plain-short"])
def test_authored_nz_capture_requires_restore_or_diagnostic(
    ascend_backend: BackendType,
    operation: str,
    coefficient_width: int,
    scratch: bool,
    named: bool,
    padded: bool,
    trips: int,
) -> None:
    binding = 'pl.MemRef("known"), ' if named else ""
    compact = ", compact=pl.CompactMode.row_plus_one" if padded else ""
    coefficient = f", rv: pl.Tensor[[16, {coefficient_width}], pl.FP32]" if coefficient_width else ""
    prelude = ""
    args = "source" if operation == "log" else "source, source"
    if coefficient_width:
        prelude = (
            f"        coeff = pl.tile.load(rv, [0, 0], [16, {coefficient_width}], target_memory=pl.Mem.Vec)\n"
        )
        args = "source, coeff"
    if scratch:
        prelude += "        tmp = pl.tile.create([16, 64], pl.FP32, target_memory=pl.Mem.Vec)\n"
        args += ", tmp"
    pitch = 16 + int(padded)
    program = pl.parse_program(f"""
@pl.program
class AuthoredCapture:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, inp: pl.Tensor[[16, 64], pl.FP32]{coefficient},
               out: pl.Out[pl.Tensor[[16, 64], pl.FP32]]) -> pl.Tensor[[16, 64], pl.FP32]:
        source = pl.tile.load(inp, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
{prelude}        product: pl.Tile[
            [16, 64], pl.FP32, {binding}pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512{compact}),
        ] = pl.tile.{operation}({args})
        result = pl.tile.create([16, 64], pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            for row in pl.hardware_loop({trips}):
                lanes = pl.reg.load(product, row * 8, lanes=64, block_stride={pitch})
                written = pl.reg.store(result, row * 64, lanes)
        return pl.tile.store(result, [0, 0], out)
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            manager = PassManager.get_strategy(strategy)
            if operation == "log":
                with pytest.raises(ValueError, match="VF NZ capture requires.*physical layout"):
                    emit(manager.run_passes(program))
                continue

            lowered = manager.run_passes(program)
            printed = ir.python_print(lowered, format=False)
            (reader,) = [line for line in printed.splitlines() if "pl.reg.load(product" in line]
            assert f"block_stride={pitch}" in reader
            capture = re.search(r"pl\.reg\.load\((\w+),", reader)
            assert capture
            (tile,) = [line for line in printed.splitlines() if line.lstrip().startswith(capture[1] + ":")]
            assert f", {pitch * 64 * 4})" in tile
            assert "blayout=pl.TileLayout.col_major" in tile and "slayout=pl.TileLayout.row_major" in tile
            assert ("compact=pl.CompactMode.row_plus_one" in tile) == padded
            if named:
                assert "pl.MemRef(known," in tile
            bundle, _ = emit(lowered)
            native = {"maximum": "max", "minimum": "min", "row_expand_add": "rowexpandadd"}[operation]
            assert f"pto.t{native} " in bundle.caller_source and "pto.tmov " in bundle.caller_source
            (helper,) = bundle.helpers
            assert f"arith.constant {pitch} : i16" in helper.source


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("binding", "offset", "trip_count", "message"),
    [
        ('pl.MemRef("known", 0, 4096), ', "row * 16", 16, r"backing has 4096 bytes but needs 4352"),
        ("", "row", 17, r"Cannot prove register access"),
        ("", "row * 16", 17, r"Cannot prove register access"),
        ("", "row * 16 + 17 * 16", 16, r"Register access exceeds capacity"),
    ],
    ids=["undersized", "misaligned", "padding-row", "after-final-panel"],
)
def test_authored_nz_rejects_unproved_raw_backing(
    ascend_backend: BackendType, binding: str, offset: str, trip_count: int, message: str
) -> None:
    program = _authored_nz_raw_reader(16, "mul", binding, offset=offset, trip_count=trip_count)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            with pytest.raises(ValueError, match=message):
                PassManager.get_strategy(strategy).run_passes(program)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("read_stale_value", [False, True], ids=["current", "overwritten"])
def test_authored_nz_restores_two_results_in_one_slot(
    ascend_backend: BackendType, read_stale_value: bool
) -> None:
    annotation = """pl.Tile[
        [16, 128], pl.FP16, pl.MemRef("known"), pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ]"""
    second_input = "first" if read_stale_value else "second"
    program = pl.parse_program(f"""
@pl.program
class SharedAuthoredSlot:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16, 128], pl.FP16], y: pl.Tensor[[16, 128], pl.FP16],
               out: pl.Out[pl.Tensor[[32, 128], pl.FP16]]) -> pl.Tensor[[32, 128], pl.FP16]:
        left = pl.tile.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
        right = pl.tile.load(y, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
        first: {annotation} = pl.tile.mul(left, left)
        first_store = pl.tile.store(first, [0, 0], out)
        second: {annotation} = pl.tile.mul(right, right)
        second_store = pl.tile.store({second_input}, [16, 0], first_store)
        return second_store
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            manager = PassManager.get_strategy(strategy)
            if read_stale_value:
                with pytest.raises(ValueError, match="requires the current flat value"):
                    manager.run_passes(program)
                continue
            boundary = manager.pass_names.index("LowerConfiguredPointwise") + 1
            configured = pipeline(manager.passes[:boundary]).run(program)
            text = ir.python_print(configured, format=False)
            stores = [line for line in text.splitlines() if "pl.tile.store(" in line]
            assert len(stores) == 2
            assert "pl.tile.store(first__ssa_v0_flat" in stores[0]
            assert "pl.tile.store(second__ssa_v0_flat" in stores[1]
            final = pipeline(manager.passes[boundary:]).run(configured)
            lowered = ir.python_print(final, format=False)
            assert "known: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 4352, pinned=True)" in lowered


def _authored_nz_pointwise_chain(
    rows: int,
    width: int,
    input_padded: bool | None,
    output_padded: bool | None,
    operation: str,
    *,
    initialized: bool = True,
    side_reader: bool = False,
) -> ir.Program:
    source_dtype, result_dtype, operation_code = {
        "abs": ("FP16", "FP16", "pl.tile.abs(squared)"),
        "repeat": ("FP16", "FP16", "pl.tile.add(squared, squared)"),
        "mixed": ("FP16", "FP16", "pl.tile.add(squared, value)"),
        "widen": ("FP16", "FP32", 'pl.tile.cast(squared, target_type=pl.FP32, mode="rint")'),
        "narrow": (
            "FP32",
            "FP16",
            'pl.tile.cast(squared, target_type=pl.FP16, mode="rint", saturation_mode="off")',
        ),
    }[operation]

    def annotation(dtype: str, padded: bool | None) -> str:
        if padded is None:
            return ""
        compact = ", compact=pl.CompactMode.row_plus_one" if padded else ""
        return f""": pl.Tile[
            [{rows}, {width}], pl.{dtype}, pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512{compact}),
        ]"""

    first = (
        "pl.tile.mul(value, value)"
        if initialized
        else f"pl.tile.create([{rows}, {width}], pl.{source_dtype}, target_memory=pl.Mem.Vec)"
    )
    side_arg = f", side: pl.Out[pl.Tensor[[{rows}, {width}], pl.{source_dtype}]]" if side_reader else ""
    result_type = f"pl.Tensor[[{rows}, 64], pl.FP32]"
    if side_reader:
        result_type = f"tuple[{result_type}, pl.Tensor[[{rows}, {width}], pl.{source_dtype}]]"
    side_read = "flat = pl.tile.store(squared, [0, 0], side)" if side_reader else ""
    result = "output, flat" if side_reader else "output"
    return pl.parse_program(f"""
@pl.program
class AuthoredNzPointwiseChain:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[{rows}, {width}], pl.{source_dtype}],
               y: pl.Tensor[[{width}, 64], pl.{result_dtype}],
               out: pl.Out[pl.Tensor[[{rows}, 64], pl.FP32]]{side_arg}) -> {result_type}:
        value = pl.tile.load(x, [0, 0], [{rows}, {width}], target_memory=pl.Mem.Vec)
        squared{annotation(source_dtype, input_padded)} = {first}
        {side_read}
        result{annotation(result_dtype, output_padded)} = {operation_code}
        right = pl.tile.load(y, [0, 0], [{width}, 64], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(result, right)
        output = pl.tile.store(acc, [0, 0], out)
        return {result}
""")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("rows", "input_padded", "output_padded"), [(16, True, False), (32, False, True)])
@pytest.mark.parametrize("operation", ["abs", "widen", "narrow"])
def test_authored_pointwise_reads_full_nz_rows(
    ascend_backend: BackendType,
    tmp_path: Path,
    rows: int,
    input_padded: bool,
    output_padded: bool,
    operation: str,
) -> None:
    program = _authored_nz_pointwise_chain(rows, 128, input_padded, output_padded, operation)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        default = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
        optimized = PassManager.get_strategy(OptimizationStrategy.AutoLayout).run_passes(program)
        ordinary, _ = emit(default)
        selected, _ = emit(optimized)
    assert ordinary.caller_source == selected.caller_source
    assert [helper.source for helper in ordinary.helpers] == [helper.source for helper in selected.helpers]
    assert len(ordinary.helpers) == 2
    # A block-strided load and store in the same helper have independently
    # determined pitches. The widening/narrowing cases also use different
    # element widths to compute source and destination row offsets.
    lowered = ir.python_print(default, format=False)
    source_stride = rows + int(input_padded)
    target_stride = rows + int(output_padded)
    reg_op = "vabs" if operation == "abs" else "vcvt"
    (consumer_index,) = [
        index for index, helper in enumerate(ordinary.helpers) if f"pto.vmi.{reg_op}" in helper.source
    ]
    consumer = ordinary.helpers[consumer_index].source
    assert f"arith.constant {source_stride} : i16" in consumer
    assert f"arith.constant {target_stride} : i16" in consumer
    source_block = 8 if operation == "narrow" else 16
    target_block = 8 if operation == "widen" else 16
    assert re.search(rf"pl\.reg\.load\(lhs[^\n]*\* {source_block}[^\n]*block_stride={source_stride}", lowered)
    assert re.search(
        rf"pl\.reg\.store\(destination[^\n]*\* {target_block}[^\n]*block_stride={target_stride}", lowered
    )
    if find_ptoas_binary() is not None:
        compile_vf_bundle(ordinary, tmp_path)
        if operation == "widen":
            llvm = (tmp_path / f"helper_{consumer_index}.ll").read_text()
            # A full unmasked 128-lane FP16 issue would read past the
            # last four source panels. PAT_VL64 is enum value 8 in PTOAS.
            predicate = re.search(r"(%\w+) = call [^\n]+pset\.b16\(i32 8\)", llvm)
            assert predicate
            assert re.search(rf"call [^\n]+vsldb\.v128f16\([^\n]* {predicate[1]}\)", llvm)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("input_padded", [False, True], ids=["plain", "padded"])
def test_authored_pointwise_rejects_uninitialized_nz_reader(
    ascend_backend: BackendType, input_padded: bool
) -> None:
    program = _authored_nz_pointwise_chain(16, 128, input_padded, False, "abs", initialized=False)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            with pytest.raises(ValueError, match="Cannot prove full initialized Vec NZ operands"):
                PassManager.get_strategy(strategy).run_passes(program)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("input_padded", [False, True])
def test_nz_chain_uses_flat_fallback_when_final_reader_requires_it(
    ascend_backend: BackendType, input_padded: bool
) -> None:
    input_compact = ", compact=pl.CompactMode.row_plus_one" if input_padded else ""
    program = pl.parse_program(f"""
@pl.program
class AuthoredNzFlatStore:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16, 128], pl.FP16],
               out: pl.Out[pl.Tensor[[16, 128], pl.FP16]]) -> pl.Tensor[[16, 128], pl.FP16]:
        value = pl.tile.load(x, [0, 0], [16, 128], target_memory=pl.Mem.Vec)
        squared: pl.Tile[
            [16, 128], pl.FP16, pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512{input_compact}),
        ] = pl.tile.mul(value, value)
        result: pl.Tile[
            [16, 128], pl.FP16, pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.row_plus_one),
        ] = pl.tile.abs(squared)
        saved = pl.tile.store(result, [0, 0], out)
        return saved
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            bundle, _ = emit(PassManager.get_strategy(strategy).run_passes(program))
            assert not bundle.helpers
            assert bundle.caller_source.count("pto.tmul ") == 1
            assert bundle.caller_source.count("pto.tabs ") == 1
            assert bundle.caller_source.count("pto.tstore ") == 1


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_nz_chain_keeps_flat_reads_for_incomplete_loads(ascend_backend: BackendType) -> None:
    program = _authored_nz_pointwise_chain(16, 112, True, False, "abs")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
            bundle, _ = emit(PassManager.get_strategy(strategy).run_passes(program))
            assert "pto.tmul " in bundle.caller_source
            assert "pto.tabs " in bundle.caller_source or "pto.tcvt " in bundle.caller_source
            assert not any(
                "pto.vmi.vabs" in helper.source or "pto.vmi.vcvt" in helper.source
                for helper in bundle.helpers
            )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("rows", "operation"), [(16, "abs"), (32, "repeat"), (16, "mixed")])
def test_pointwise_nz_choices_agree_with_authored_lowering(
    ascend_backend: BackendType, tmp_path: Path, rows: int, operation: str
) -> None:
    program = _authored_nz_pointwise_chain(rows, 128, None, None, operation)
    source = tmp_path / "chain.msgpack"
    target = "Ascend950"
    probe = probe_path()
    consumer_name = "tile.abs" if operation == "abs" else "tile.add"
    input_count = 1 if operation == "abs" else 2
    nz_count = 2 if operation == "repeat" else 1
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
        suffix = pipeline(manager.passes[boundary:])
        _, ledger = materialize(probe, source, tmp_path / "ordinary.msgpack", target, "declared")
        (producer,) = [row[0] for row in ledger["site"] if row[4] == "tile.mul"]
        (consumer,) = [row[0] for row in ledger["site"] if row[4] == consumer_name]
        producers = {
            row[12]: row[1]
            for row in ledger["pointwise_output"]
            if row[0] == producer
            and row[9] == "row_major"
            and row[1] in _flat_input_choices(ledger, producer)
        }
        assert set(producers) == {"null", "row_plus_one"}
        assert len([row for row in ledger["choice"] if row[0] == producer]) == 7
        _assert_matrix_input_variants(ledger, producer, {(0, 1)})
        masks = {"abs": {(0,)}, "repeat": {(0, 1)}, "mixed": {(0,), (1,), (0, 1)}}[operation]
        _assert_matrix_input_variants(ledger, consumer, masks)
        by_choice = {}
        for site, choice, slot, value, _, _, _, _, _, scatter, _, _, pitch in ledger["pointwise_input"]:
            if site == consumer:
                by_choice.setdefault(choice, []).append((slot, value, scatter, pitch))
        tuples = {}
        for row in ledger["pointwise_output"]:
            site, choice, *_ = row
            if site != consumer or row[9] != "row_major":
                continue
            operands = by_choice[choice]
            assert [slot for slot, *_ in operands] == list(map(str, range(input_count)))
            assert len({value for _, value, _, _ in operands}) == (2 if operation == "mixed" else 1)
            blocked = [(slot, pitch) for slot, _, scatter, pitch in operands if scatter == "row_major"]
            if [slot for slot, _ in blocked] == list(map(str, range(nz_count))):
                assert len({pitch for _, pitch in blocked}) == 1
                tuples[blocked[0][1], row[12]] = choice
        assert set(tuples) == {(left, right) for left in producers for right in producers}
        for (left, right), choice in tuples.items():
            transfer = _matching_nz_transfer(ledger, consumer, choice)
            (work,) = [row for row in ledger["pointwise_work"] if row[:2] == [consumer, choice]]
            assert int(work[6]) == rows * (input_count - nz_count)
            assert int(work[-1]) == rows * nz_count
            authored = _authored_nz_pointwise_chain(
                rows, 128, left == "row_plus_one", right == "row_plus_one", operation
            )
            authored = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(authored)
            expected, _ = emit(authored)
            selected, selected_ledger = materialize(
                probe,
                source,
                tmp_path / f"{left}-{right}.msgpack",
                target,
                "forced",
                f"{producer}={producers[left]}",
                f"{consumer}={choice}",
                transfer,
            )
            actual, _ = emit(selected, suffix)
            assert not selected_ledger["selected_copy"]
            assert actual.caller_source == expected.caller_source
            assert [helper.source for helper in actual.helpers] == [
                helper.source for helper in expected.helpers
            ]
        if find_ptoas_binary() is not None:
            compile_vf_bundle(actual, tmp_path)


def _matching_nz_transfer(ledger: dict[str, list[list[str]]], consumer: str, choice: str) -> str:
    (value,) = [row[3] for row in ledger["pointwise_output"] if row[:2] == [consumer, choice]]
    (layout,) = [row[4] for row in ledger["choice"] if row[:2] == [consumer, choice]]
    moves = {row[0] for row in ledger["site"] if row[4] == "tile.move"}
    ((site, transfer),) = [
        (site, transfer)
        for site, transfer, tensor, requested, _ in ledger["demand"]
        if site in moves and tensor == value and requested == layout
    ]
    return f"{site}={transfer}"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("operation", "opcode", "reads"), [("abs", "abs", 1), ("repeat", "add", 2)])
def test_pointwise_flat_side_reader_keeps_convertible_nz_tuple(
    ascend_backend: BackendType, tmp_path: Path, operation: str, opcode: str, reads: int
) -> None:
    program = _authored_nz_pointwise_chain(16, 128, None, None, operation, side_reader=True)
    source = tmp_path / "side_reader.msgpack"
    probe = probe_path()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        boundary = manager.pass_names.index("NormalizeCubeToVecReceipts") + 1
        ir.serialize_to_file(pipeline(manager.passes[:boundary]).run(program), str(source))
        suffix = pipeline(manager.passes[boundary:])
        _, ledger = materialize(probe, source, tmp_path / "ordinary.msgpack", "Ascend950", "declared")
        (producer,) = [row[0] for row in ledger["site"] if row[4] == "tile.mul"]
        (consumer,) = [row[0] for row in ledger["site"] if row[4] == f"tile.{opcode}"]
        nz_input = {
            row[1]
            for row in ledger["pointwise_input"]
            if row[0] == consumer and row[9] == "row_major" and row[12] == "null"
        }
        (choice,) = [
            row[1]
            for row in ledger["pointwise_output"]
            if row[0] == consumer and row[1] in nz_input and row[12] == "row_plus_one"
        ]
        selected, ledger = materialize(
            probe,
            source,
            tmp_path / "packed.msgpack",
            "Ascend950",
            "forced",
            f"{consumer}={choice}",
            _matching_nz_transfer(ledger, consumer, choice),
        )
        assert [row[4] for row in ledger["choice"] if row[0] == producer and row[3] == "1"] == ["0"]
        ((binding, _, users),) = ledger["selected_copy"]
        assert int(users) == reads
        uses = ledger["selected_copy_read"]
        assert all(row[:2] == [binding, consumer] for row in uses)
        assert len({row[2] for row in uses}) == reads
        bundle, _ = emit(selected, suffix)
    assert "pto.tmul " in bundle.caller_source
    assert len(bundle.helpers) == 1
    assert f"pto.vmi.v{opcode} " in bundle.helpers[0].source


def _independent_pitch_chain(
    dtype: str, reverse: bool, authored: tuple[str, str, str] | None = None, *, control: str = ""
) -> ir.Program:
    def annotation(slot: int) -> str:
        if authored is None:
            return ""
        return (
            f": pl.Tile[[32, 128], pl.{dtype}, pl.Mem.Vec, "
            "pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, "
            f"fractal=512, compact=pl.CompactMode.{authored[slot]})]"
        )

    operands = "right, left" if reverse else "left, right"
    alias = "        shared = left\n" if control == "alias" else ""
    if alias:
        operands = "left, shared"
    result_type = "pl.Tensor[[32, 64], pl.FP32]"
    flat_type = f"pl.Tensor[[32, 128], pl.{dtype}]"
    mirror = f", mirror: pl.Out[{flat_type}]" if control == "flat" else ""
    side_store = "        mirrored = pl.tile.store(left, [0, 0], mirror)\n" if mirror else ""
    returns = f"tuple[{result_type}, {flat_type}]" if mirror else result_type
    result = "written, mirrored" if mirror else "written"
    return pl.parse_program(f"""
@pl.program
class IndependentPitches:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self, x: pl.Tensor[[32, 128], pl.{dtype}], y: pl.Tensor[[32, 128], pl.{dtype}],
        weights: pl.Tensor[[128, 64], pl.{dtype}], out: pl.Out[{result_type}]{mirror},
    ) -> {returns}:
        a = pl.tile.load(x, [0, 0], [32, 128], target_memory=pl.Mem.Vec)
        b = pl.tile.load(y, [0, 0], [32, 128], target_memory=pl.Mem.Vec)
        left{annotation(0)} = pl.tile.abs(a)
        right{annotation(1)} = pl.tile.mul(b, b)
{alias}{side_store}        product{annotation(2)} = pl.tile.mul({operands})
        w = pl.tile.load(weights, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
        written = pl.tile.store(pl.tile.matmul(product, w), [0, 0], out)
        return {result}
""")


def _selected_pointwise_pitches(ledger, site, choice):
    return tuple(
        row[12] if row[9] == "row_major" else ""
        for row in ledger["pointwise_input"]
        if row[:2] == [site, choice]
    )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("dtype", ["FP16", "FP32"])
@pytest.mark.parametrize("reverse", [False, True])
def test_independent_nz_input_pitches_follow_available_sources(
    ascend_backend: BackendType, tmp_path: Path, dtype: str, reverse: bool
) -> None:
    probe = probe_path()
    source = tmp_path / "independent.msgpack"
    program = _independent_pitch_chain(dtype, reverse)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = auto.pass_names.index("AutoLayout")
        snapshot = pipeline(auto.passes[:boundary]).run(program)
        suffix = pipeline(auto.passes[boundary + 1 :])
        ir.serialize_to_file(snapshot, str(source))
        target = "Ascend950"
        _, ledger = materialize(probe, source, tmp_path / "declared.msgpack", target, "declared")
        (producer_left,) = [row[0] for row in ledger["site"] if row[4] == "tile.abs"]
        producer_right, consumer = [row[0] for row in ledger["site"] if row[4] == "tile.mul"]
        _assert_matrix_input_variants(ledger, consumer, {(0,), (1,), (0, 1)})
        ordered = ("row_plus_one", "null") if reverse else ("null", "row_plus_one")
        output = "row_plus_one"
        (consume,) = [
            row[1]
            for row in ledger["pointwise_output"]
            if row[0] == consumer
            and row[12] == output
            and _selected_pointwise_pitches(ledger, consumer, row[1]) == ordered
        ]
        transfer = _matching_nz_transfer(ledger, consumer, consume)
        transfer_site = transfer.partition("=")[0]
        sites = (producer_left, producer_right, consumer, transfer_site)
        (left,) = [
            row[1]
            for row in ledger["pointwise_output"]
            if row[0] == producer_left
            and row[9] == "row_major"
            and row[12] == "null"
            and row[1] in _flat_input_choices(ledger, producer_left)
        ]
        (right,) = [
            row[1]
            for row in ledger["pointwise_output"]
            if row[0] == producer_right
            and row[9] == "row_major"
            and row[12] == "row_plus_one"
            and row[1] in _flat_input_choices(ledger, producer_right)
        ]
        forced, plan = materialize(
            probe,
            source,
            tmp_path / "forced.msgpack",
            target,
            "forced",
            f"{producer_left}={left}",
            f"{producer_right}={right}",
            f"{consumer}={consume}",
            transfer,
        )
        forced_choices = (left, right, consume, transfer.partition("=")[2])
        assert float(plan["selection"][0][2]) == pytest.approx(
            _enumerate_fanout_prices(ledger, sites)[forced_choices]
        )
        assert not plan["selected_copy"]
        actual, actual_bytes = emit(forced, suffix)
        authored = _independent_pitch_chain(dtype, reverse, ("null", "row_plus_one", output))
        _assert_authored_lowering_matches(authored, actual, actual_bytes)

        (left_name,) = [row[3] for row in ledger["tensor"] if row[1] == producer_left]
        (right_name,) = [row[3] for row in ledger["tensor"] if row[1] == producer_right]
        selected, restricted = materialize(
            probe,
            source,
            tmp_path / "restricted.msgpack",
            target,
            "pointwise",
            "10",
            "1",
            f"{left_name}=plain",
            f"{right_name}=padded",
        )
        for producer, pitch in ((producer_left, "null"), (producer_right, "row_plus_one")):
            assert {
                row[12]
                for row in restricted["pointwise_output"]
                if row[0] == producer and row[9] == "row_major"
            } == {pitch}
        for producer in (producer_left, producer_right):
            (value,) = [row[0] for row in restricted["tensor"] if row[1] == producer]
            allowed = {row[4] for row in restricted["choice"] if row[0] == producer and row[2] == "0"}
            assert {row[2] for row in restricted["copy"] if row[0] == value} <= allowed
        choices = {row[0]: row[1] for row in restricted["choice"] if row[3] == "1"}
        winner = tuple(choices[site] for site in sites)
        oracle = _enumerate_fanout_prices(restricted, sites)
        assert [assignment for assignment, score in oracle.items() if score == min(oracle.values())] == [
            winner
        ]
        assert float(restricted["selection"][0][2]) == pytest.approx(oracle[winner])
        assert _selected_pointwise_pitches(restricted, consumer, winner[2]) == ordered
        # A cheap block load also makes the right producer's repeated
        # operand use one shared conversion. The oracle charges it once.
        ((binding, _, users),) = restricted["selected_copy"]
        assert users == "2"
        uses = [row for row in restricted["selected_copy_read"] if row[0] == binding]
        assert {(row[1], row[2]) for row in uses} == {(producer_right, "0"), (producer_right, "1")}
        copy = restricted["copy"][int(binding)]
        repeated_reads = [row for row in restricted["demand"] if row[:2] == [producer_right, winner[1]]]
        assert [(row[2], row[3]) for row in repeated_reads] == [(copy[0], copy[2])] * 2
        solved, solved_bytes = emit(selected, suffix)
        consumer_ops = ("pto.vmi.vload ", "pto.vmi.vmul ", "pto.vmi.vstore ")
        assert [solved.helpers[-1].source.count(op) for op in consumer_ops] == [2, 1, 1]
        assert 0 < solved_bytes <= _vec_budget(restricted)
        unrestricted, unrestricted_plan = materialize(
            probe, source, tmp_path / "unrestricted.msgpack", target, "solver"
        )
        assert float(unrestricted_plan["selection"][0][2]) == pytest.approx(
            min(_enumerate_fanout_prices(ledger, sites).values())
        )
        assert emit(auto.run_passes(program))[0].caller_source == emit(unrestricted, suffix)[0].caller_source

        lowered = ir.python_print(suffix.run(selected), format=False)
    elem_bytes = 2 if dtype == "FP16" else 4
    for argument, stride in zip(("lhs", "rhs"), (33, 32) if reverse else (32, 33), strict=True):
        assert re.search(rf"pl[.]reg[.]load\({argument}[^\n]*block_stride={stride}", lowered)
    live_bytes = {(row[0], row[1]): int(row[6]) for row in restricted["choice"]}
    assert [live_bytes[site, choices[site]] for site in sites[:3]] == [
        32 * 128 * elem_bytes,
        33 * 128 * elem_bytes,
        33 * 128 * elem_bytes,
    ]
    (work,) = [row for row in restricted["pointwise_work"] if row[:2] == [consumer, winner[2]]]
    assert int(work[-1]) == 2 * 32 * (128 * elem_bytes // 256)
    assert all(row[-1] == "ok" for row in restricted["capacity"])
    if find_ptoas_binary() is not None:
        compile_vf_bundle(solved, tmp_path)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("control", ["alias", "flat"])
def test_independent_pitches_require_distinct_current_backings(
    ascend_backend: BackendType, tmp_path: Path, control: str
) -> None:
    program = _independent_pitch_chain("FP16", False, control=control)
    with passes.PassContext([], enable_buffer_ir=False):
        auto = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = auto.pass_names.index("AutoLayout")
        snapshot = pipeline(auto.passes[:boundary]).run(program)
        source = tmp_path / "control.msgpack"
        ir.serialize_to_file(snapshot, str(source))
        suffix = pipeline(auto.passes[boundary + 1 :])
        probe = probe_path()
        _, ledger = materialize(probe, source, tmp_path / "declared.msgpack", "Ascend950", "declared")
        (left,) = [row[0] for row in ledger["site"] if row[4] == "tile.abs"]
        right, consumer = [row[0] for row in ledger["site"] if row[4] == "tile.mul"]
        outputs = [row for row in ledger["pointwise_output"] if row[0] == consumer and row[9] == "row_major"]
        if control == "alias":
            for site, choice, *_ in outputs:
                pitches = _selected_pointwise_pitches(ledger, site, choice)
                assert pitches[0] == pitches[1]
            return

        # The side store requires the author's flat backing. An NZ input is
        # still feasible for the other reader through a separate checked copy.
        (original_left,) = [row[1] for row in ledger["choice"] if row[0] == left and row[2] == "1"]
        (right_nz,) = [
            row[1]
            for row in ledger["pointwise_output"]
            if row[0] == right and row[12] == "row_plus_one" and row[1] in _flat_input_choices(ledger, right)
        ]
        (mixed,) = [
            row[1]
            for row in outputs
            if row[12] == "row_plus_one"
            and _selected_pointwise_pitches(ledger, consumer, row[1]) == ("null", "row_plus_one")
        ]
        selected, plan = materialize(
            probe,
            source,
            tmp_path / "mixed.msgpack",
            "Ascend950",
            "forced",
            f"{left}={original_left}",
            f"{right}={right_nz}",
            f"{consumer}={mixed}",
            _matching_nz_transfer(ledger, consumer, mixed),
        )
        ((binding, _, users),) = plan["selected_copy"]
        (read,) = [row for row in plan["selected_copy_read"] if row[0] == binding]
        assert users == "1" and read[1:3] == [consumer, "0"]
        bundle, _ = emit(selected, suffix)
        assert bundle.caller_source.count("pto.tstore ") == 2
        assert "pto.tabs " in bundle.caller_source
        assert bundle.helpers[-1].source.count("pto.vmi.vload ") == 2
        assert bundle.helpers[-1].source.count("pto.vmi.vmul ") == 1


def _pointwise_mat_fanout(rows: int, operation: str) -> ir.Program:
    arguments = "product" if operation == "abs" else "product, product"
    return pl.parse_program(f"""
@pl.program
class NzPointwiseFanout:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[{rows}, 128], pl.FP16],
        b: pl.Tensor[[{rows}, 128], pl.FP16],
        weight: pl.Tensor[[128, 128], pl.FP16],
        out0: pl.Out[pl.Tensor[[{rows}, 128], pl.FP32]],
        out1: pl.Out[pl.Tensor[[{rows}, 128], pl.FP32]],
    ) -> tuple[pl.Tensor[[{rows}, 128], pl.FP32], pl.Tensor[[{rows}, 128], pl.FP32]]:
        x = pl.tile.load(a, [0, 0], [{rows}, 128], target_memory=pl.Mem.Vec)
        y = pl.tile.load(b, [0, 0], [{rows}, 128], target_memory=pl.Mem.Vec)
        rhs = pl.tile.load(weight, [0, 0], [128, 128], target_memory=pl.Mem.Mat)
        product = pl.tile.mul(x, y)
        result = pl.tile.{operation}({arguments})
        mat0 = pl.tile.move(result, target_memory=pl.Mem.Mat)
        mat1 = pl.tile.move(result, target_memory=pl.Mem.Mat)
        acc0 = pl.tile.matmul(mat0, rhs)
        out0 = pl.tile.store(acc0, [0, 0], out0)
        acc1 = pl.tile.matmul(mat1, rhs)
        out1 = pl.tile.store(acc1, [0, 0], out1)
        return out0, out1
""")


def _enumerate_fanout_prices(
    ledger: dict[str, list[list[str]]], sites: tuple[str, ...]
) -> dict[tuple[str, ...], float]:
    """Price all compatible choices from the reported ports, charging each conversion once."""
    choices = [[row for row in ledger["choice"] if row[0] == site] for site in sites]
    values = {row[1]: row[0] for row in ledger["tensor"] if row[1] in sites}
    prices = {(value, source, target): float(cost) for value, source, target, cost in ledger["copy_cost"]}
    demands: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for site, choice, value, target, native in ledger["demand"]:
        demands.setdefault((site, choice), []).append((value, target, native))
    feasible = {}
    for assignment in itertools.product(*choices):
        selected = tuple(row[1] for row in assignment)
        layouts = {values[row[0]]: row[4] for row in assignment}
        copies = set()
        valid = True
        for site, choice in zip(sites, selected, strict=True):
            for value, target, native in demands[site, choice]:
                source = layouts.get(value, "0")  # Fixed SSA definitions retain their declared layout.
                if source == target:
                    continue
                copy = (value, source, target)
                if native == "1" or copy not in prices:
                    valid = False
                copies.add(copy)
        if valid:
            feasible[selected] = sum(float(row[5]) for row in assignment) + sum(
                prices[copy] for copy in copies
            )
    return feasible


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("rows", [16, 32])
@pytest.mark.parametrize("operation", ["abs", "minimum"])
def test_pointwise_mat_fanout_copies_match_exhaustive_prices(
    ascend_backend: BackendType, tmp_path: Path, rows: int, operation: str
) -> None:
    program = _pointwise_mat_fanout(rows, operation)
    source = tmp_path / "fanout.msgpack"
    target = "Ascend950"
    probe = probe_path()
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        default = PassManager.get_strategy(OptimizationStrategy.Default)
        cut = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
        snapshot = pipeline(default.passes[:cut]).run(program)
        ir.serialize_to_file(snapshot, str(source))
        suffix = pipeline(default.passes[cut:])
        declared, ledger = materialize(probe, source, tmp_path / "declared.msgpack", target, "declared")
        ir.assert_structural_equal(snapshot, declared, enable_auto_mapping=True)
        (mul,) = [row[0] for row in ledger["site"] if row[4] == "tile.mul"]
        absolute, readers = _producer_and_readers(ledger, f"tile.{operation}")
        sites = (mul, absolute, *readers)
        assert {row[0] for row in ledger["choice"]} == set(sites)
        oracle = _enumerate_fanout_prices(ledger, sites)

        # Both output pitches are available to each transfer. Discover their
        # ordered port bindings from the same accepted instance.
        outputs = {(row[0], row[1]): row[4] for row in ledger["choice"]}
        baseline = {row[0]: row[1] for row in ledger["choice"] if row[2] == "1"}
        nz_abs = {
            row[12]: row[1]
            for row in ledger["pointwise_output"]
            if row[0] == absolute
            and row[9] == "row_major"
            and any(
                operand[0:2] == row[0:2] and operand[9] == "none_box" for operand in ledger["pointwise_input"]
            )
        }
        plain = outputs[absolute, nz_abs["null"]]
        padded = outputs[absolute, nz_abs["row_plus_one"]]
        moves = {(row[0], row[3]): row[1] for row in ledger["demand"] if row[0] in readers}
        scenarios = {
            "private": (tuple(baseline[site] for site in sites), 2, (), 0),
            "shared": (
                (baseline[mul], baseline[absolute], *(moves[site, padded] for site in readers)),
                1,
                (2,),
                0,
            ),
            "different_pitches": (
                (baseline[mul], baseline[absolute], moves[readers[0], plain], moves[readers[1], padded]),
                2,
                (1, 1),
                0,
            ),
            "direct": (
                (baseline[mul], nz_abs["row_plus_one"], *(moves[site, padded] for site in readers)),
                0,
                (),
                1,
            ),
        }
        bundles = {}
        for label, (choices, repacks, copy_users, helpers) in scenarios.items():
            selected, plan = materialize(
                probe,
                source,
                tmp_path / f"{label}.msgpack",
                target,
                "forced",
                *(f"{site}={choice}" for site, choice in zip(sites, choices, strict=True)),
            )
            assert float(plan["selection"][0][2]) == pytest.approx(oracle[choices])
            assert tuple(sorted(int(row[2]) for row in plan["selected_copy"])) == copy_users
            for binding, first, last in plan["selected_copy_storage"]:
                placed = plan["copy"][int(binding)]
                assert placed[3] == absolute and placed[1] == "0"
                assert int(placed[5]) == (rows + int(placed[2] == padded)) * 256
                uses = [row for row in plan["selected_copy_read"] if row[0] == binding]
                assert {row[1] for row in uses}.issubset(readers)
                assert len({row[1] for row in uses}) == len(uses)
                assert int(first) < min(int(row[3]) for row in uses)
                assert int(last) == max(int(row[3]) for row in uses)
            if copy_users == (1, 1):
                copies = [plan["copy"][int(row[0])] for row in plan["selected_copy"]]
                assert {row[2] for row in copies} == {plain, padded}
                assert len({row[1] for row in plan["selected_copy"]}) == 2
            bundle, footprint = emit(selected, suffix)
            bundles[label] = bundle
            pto = bundle.caller_source
            assert all(row[-1] == "ok" for row in plan["capacity"])
            assert 0 < footprint <= _vec_budget(plan)
            assert len(bundle.helpers) == helpers
            assert pto.count("pto.tmatmul ") == pto.count("pto.tpush_to_aic(") == 2
            assert (
                sum("pto.tmov " in line and line.count("loc=vec") == 2 for line in pto.splitlines())
                == repacks
            )
            if find_ptoas_binary() is not None:
                work = tmp_path / label
                work.mkdir()
                compile_vf_bundle(bundle, work)

        wrong = (baseline[mul], nz_abs["row_plus_one"], *(moves[site, plain] for site in readers))
        assert wrong not in oracle
        with pytest.raises(AssertionError, match="violates numeric layout constraints"):
            materialize(
                probe,
                source,
                tmp_path / "wrong.msgpack",
                target,
                "forced",
                *(f"{site}={choice}" for site, choice in zip(sites, wrong, strict=True)),
            )
        selected, winner = materialize(probe, source, tmp_path / "winner.msgpack", target, "solver")
        assert float(winner["selection"][0][2]) == pytest.approx(min(oracle.values()))
        assert not winner["selected_copy"]
        optimized, footprint = emit(selected, suffix)
        assert 0 < footprint <= _vec_budget(winner)
        ordinary, _ = emit(default.run_passes(program))
        auto, _ = emit(PassManager.get_strategy(OptimizationStrategy.AutoLayout).run_passes(program))
        assert ordinary.caller_source == bundles["private"].caller_source
        assert auto.caller_source == optimized.caller_source
        assert [helper.source for helper in auto.helpers] == [helper.source for helper in optimized.helpers]


def _fixed_load_pointwise_fanout(
    rows: int,
    *,
    share: bool = True,
    authored: tuple[bool, bool] | None = None,
    width: int = 128,
    blocked: str = "",
) -> ir.Program:
    result_type = f"pl.Tensor[[{rows}, 128], pl.FP32]"
    first_arg = f"out0: pl.Out[{result_type}], " if share else ""
    returned = f"tuple[{result_type}, {result_type}]" if share else result_type
    lhs = "x"
    annotation = ""
    prepare = ""
    if authored is not None:
        input_pad, output_pad = authored
        input_compact = ", compact=pl.CompactMode.row_plus_one" if input_pad else ""
        output_compact = ", compact=pl.CompactMode.row_plus_one" if output_pad else ""
        prepare = (
            f"        packed: pl.Tile[[{rows}, {width}], pl.FP16, pl.Mem.Vec, "
            "pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, "
            f"fractal=512{input_compact})] = pl.tile.move(x, pl.Mem.Vec, "
            "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)\n"
        )
        lhs = "packed"
        annotation = (
            f": pl.Tile[[{rows}, {width}], pl.FP16, pl.Mem.Vec, "
            "pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, "
            f"fractal=512{output_compact})]"
        )
    first = (
        f"        mat0 = pl.tile.move({lhs}, target_memory=pl.Mem.Mat)\n"
        "        acc0 = pl.tile.matmul(mat0, rhs)\n"
        "        pl.tile.store(acc0, [0, 0], out0)\n"
        if share
        else ""
    )
    flag = ""
    if blocked == "write":
        first = "        pl.tile.write(x, [0, 0], pl.const(1.0, pl.FP16))\n" + first
    if blocked == "branch":
        flag = "enabled: pl.Scalar[pl.BOOL], "
        first = "        if enabled:\n" + "".join(f"    {line}" for line in first.splitlines(keepends=True))
    return pl.parse_program(f"""
@pl.program
class FixedLoadPointwiseFanout:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, source: pl.Tensor[[{rows}, {width}], pl.FP16],
               weight: pl.Tensor[[{width}, 128], pl.FP16],
               {flag}{first_arg}out1: pl.Out[{result_type}]) -> {returned}:
        x = pl.tile.load(source, [0, 0], [{rows}, {width}], target_memory=pl.Mem.Vec)
{prepare}        result{annotation} = pl.tile.abs({lhs})
        rhs = pl.tile.load(weight, [0, 0], [{width}, 128], target_memory=pl.Mem.Mat)
{first}        mat1 = pl.tile.move(result, target_memory=pl.Mem.Mat)
        acc1 = pl.tile.matmul(mat1, rhs)
        out1 = pl.tile.store(acc1, [0, 0], out1)
        return {"out0, out1" if share else "out1"}
""")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("rows", [16, 32])
def test_fixed_load_pack_shares_with_pointwise_and_cube(
    ascend_backend: BackendType, tmp_path: Path, rows: int
) -> None:
    default = PassManager.get_strategy(OptimizationStrategy.Default)
    split = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
    suffix = pipeline(default.passes[split:])
    source = tmp_path / "source.msgpack"
    probe = probe_path()
    program = _fixed_load_pointwise_fanout(rows)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        snapshot = pipeline(default.passes[:split]).run(program)
        ir.serialize_to_file(snapshot, str(source))
        for load, block_load in (("4", "1"), ("1", "4"), ("1", "1")):
            selected, plan = materialize(
                probe,
                source,
                tmp_path / f"layout-{load}-{block_load}.msgpack",
                "Ascend950",
                "pointwise",
                load,
                block_load,
            )
            (absolute,) = [row[0] for row in plan["site"] if row[4] == "tile.abs"]
            (x,) = [row[3] for row in plan["pointwise_input"] if row[:3] == [absolute, "0", "0"]]
            (load_site,) = [row[1] for row in plan["tensor"] if row[0] == x]
            assert all(row[0] != load_site for row in plan["choice"])
            assert any(row[0] == x for row in plan["copy_cost"])
            sites = tuple(dict.fromkeys(row[0] for row in plan["choice"]))
            oracle = _enumerate_fanout_prices(plan, sites)
            chosen = tuple(
                next(row[1] for row in plan["choice"] if row[0] == site and row[3] == "1") for site in sites
            )
            assert float(plan["selection"][0][2]) == pytest.approx(min(oracle.values()))
            assert oracle[chosen] == pytest.approx(min(oracle.values()))
            flat = {row[1] for row in plan["pointwise_input"] if row[0] == absolute and row[9] == "none_box"}
            assert len(flat) == 3
            assert sum(row[0] == absolute for row in plan["choice"]) == 7
            absolute_choice = chosen[sites.index(absolute)]
            chosen_bundle, peak = emit(selected, suffix)
            assert chosen_bundle.caller_source.count("pto.tpush_to_aic(") == 2
            assert chosen_bundle.caller_source.count("pto.tmatmul ") == 2
            assert peak <= _vec_budget(plan)
            if load == block_load:
                continue
            if int(load) < int(block_load):
                assert absolute_choice in flat
                continue
            assert absolute_choice not in flat
            (vec_capacity,) = [row for row in plan["capacity"] if row[2] == "Vec"]
            assert peak == int(vec_capacity[4])
            (conversion,) = plan["selected_copy"]
            binding, _, users = conversion
            assert users == "2"
            (placement,) = plan["selected_copy_storage"]
            (_, first, last) = placement
            reads = [row for row in plan["selected_copy_read"] if row[0] == binding]
            assert {row[1] for row in reads} == {absolute, sites[1]}
            assert int(first) < min(int(row[3]) for row in reads)
            assert int(last) == max(int(row[3]) for row in reads)
            assert len(chosen_bundle.helpers) == 1
            assert chosen_bundle.helpers[0].source.count("pto.vmi.vabs ") == 1
            assert (
                sum(
                    "pto.tmov " in line and line.count("loc=vec") == 2
                    for line in chosen_bundle.caller_source.splitlines()
                )
                == 1
            )
            input_pitch = next(
                row[12] for row in plan["pointwise_input"] if row[:2] == [absolute, absolute_choice]
            )
            output_pitch = next(
                row[12] for row in plan["pointwise_output"] if row[:2] == [absolute, absolute_choice]
            )
            authored = _fixed_load_pointwise_fanout(
                rows, authored=(input_pitch == "row_plus_one", output_pitch == "row_plus_one")
            )
            for strategy in (OptimizationStrategy.Default, OptimizationStrategy.AutoLayout):
                authored_bundle, authored_peak = emit(PassManager.get_strategy(strategy).run_passes(authored))
                assert authored_peak == peak
                # Match the authored allocation's SSA name with the shared copy.
                assert authored_bundle.caller_source == chosen_bundle.caller_source.replace(
                    "%auto_layout_copy_0", "%packed__ssa_v0"
                )
                assert [helper.source for helper in authored_bundle.helpers] == [
                    helper.source for helper in chosen_bundle.helpers
                ]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("width", "rate", "choices"), [(128, "1", 7), (128, "none", 3), (112, "1", 3)])
def test_unshared_pointwise_nz_demand_requires_a_bounded_priced_reader(
    ascend_backend: BackendType, tmp_path: Path, width: int, rate: str, choices: int
) -> None:
    default = PassManager.get_strategy(OptimizationStrategy.Default)
    cut = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
    source = tmp_path / "source.msgpack"
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        snapshot = pipeline(default.passes[:cut]).run(
            _fixed_load_pointwise_fanout(16, share=False, width=width)
        )
        ir.serialize_to_file(snapshot, str(source))
        _, plan = materialize(
            probe_path(), source, tmp_path / "selected.msgpack", "Ascend950", "pointwise", "4", rate
        )
    (absolute,) = [row[0] for row in plan["site"] if row[4] == "tile.abs"]
    assert sum(row[0] == absolute for row in plan["choice"]) == choices
    assert all(row[2] == "1" for row in plan["selected_copy"])
    flat = {row[1] for row in plan["pointwise_input"] if row[0] == absolute and row[9] == "none_box"}
    assert len(flat) == 3


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("blocked", ["write", "branch"])
def test_fixed_load_pack_stops_at_changed_version_or_branch(
    ascend_backend: BackendType, tmp_path: Path, blocked: str
) -> None:
    source = tmp_path / "source.msgpack"
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        default = PassManager.get_strategy(OptimizationStrategy.Default)
        cut = default.pass_names.index("NormalizeCubeToVecReceipts") + 1
        program = _fixed_load_pointwise_fanout(16, blocked=blocked)
        snapshot = pipeline(default.passes[:cut]).run(program)
        ir.serialize_to_file(snapshot, str(source))
        report = coverage(probe_path(), source, "Ascend950", mode="tile")
        (absolute,) = [site["id"] for site in report["site"] if site["op"] == "tile.abs"]
        (input_use,) = [use for use in report["use"] if use["site"] == absolute and use["slot"] == "0"]
        assert input_use["initialized"] == "1"
        moves = {site["id"] for site in report["site"] if site["op"] == "tile.move"}
        (second_use,) = [
            use for use in report["use"] if use["site"] in moves and use["tensor"] == input_use["tensor"]
        ]
        assert second_use["initialized"] == "0"
        (mat0,) = [site for site in report["site"] if site["id"] == second_use["site"]]
        assert mat0["choices"] == "0"
        if blocked == "write":
            with pytest.raises(AssertionError, match="No feasible solver assignment: unknown_lifetime"):
                materialize(
                    probe_path(), source, tmp_path / "selected.msgpack", "Ascend950", "pointwise", "4", "1"
                )
            ordinary, _ = emit(default.run_passes(program))
            retained, _ = emit(PassManager.get_strategy(OptimizationStrategy.AutoLayout).run_passes(program))
            assert retained.caller_source == ordinary.caller_source
        else:
            _, plan = materialize(
                probe_path(), source, tmp_path / "selected.msgpack", "Ascend950", "pointwise", "4", "1"
            )
            assert all(row[2] == "1" for row in plan["selected_copy"])


def _vec_budget(ledger: dict[str, list[list[str]]]) -> int:
    (capacity,) = [int(row[3]) for row in ledger["capacity"] if row[2] == "Vec"]
    return capacity
