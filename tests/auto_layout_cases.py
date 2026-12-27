# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Exercise AutoLayout plans through the C++ probe and the normal lowering suffix."""

import csv
import runpy
import subprocess
from collections import defaultdict
from pathlib import Path

import pytest
from pypto import codegen, ir, passes
from pypto import language as pl


def maximum_matmul(
    rows: int,
    *,
    dtype: str = "FP16",
    repeated: bool = True,
    broadcast: bool = False,
    pitch: str | None = None,
    operation: str = "maximum",
    reverse: bool = False,
) -> ir.Program:
    """Feed a matrix comparison result into a Vec-to-Cube transfer."""
    second_rows = 1 if broadcast else rows
    has_second = broadcast or not repeated
    second_param = f"        other: pl.Tensor[[{second_rows}, 128], pl.{dtype}],\n" if has_second else ""
    second_load = (
        f"        y = pl.tile.load(other, [0, 0], [{second_rows}, 128], target_memory=pl.Mem.Vec)\n"
        if has_second
        else ""
    )
    result_type = (
        f""": pl.Tile[
            [{rows}, 128], pl.{dtype}, pl.Mem.Vec,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                        fractal=512, compact=pl.CompactMode.{pitch}),
        ]"""
        if pitch
        else ""
    )
    left, right = ("y", "x") if reverse else ("x", "y" if has_second else "x")
    return pl.parse_program(f"""
@pl.program
class MaximumMatmul:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        data: pl.Tensor[[{rows}, 128], pl.{dtype}],
{second_param}        rhs: pl.Tensor[[128, 64], pl.{dtype}],
        out: pl.Out[pl.Tensor[[{rows}, 64], pl.FP32]],
    ) -> pl.Tensor[[{rows}, 64], pl.FP32]:
        x = pl.tile.load(data, [0, 0], [{rows}, 128], target_memory=pl.Mem.Vec)
{second_load}        right = pl.tile.load(rhs, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
        scaled{result_type} = pl.tile.{operation}({left}, {right})
        result = pl.tile.matmul(scaled, right)
        return pl.tile.store(result, [0, 0], out)
""")


def probe_path() -> Path:
    path = Path(__file__).resolve().parents[1] / "build/tests/ut/cpp/pypto_auto_layout_instance_test"
    if not path.is_file():
        pytest.skip("AutoLayout materialization requires the C++ unit-test build")
    return path


def pipeline(items: tuple[passes.Pass, ...]) -> passes.PassPipeline:
    pipeline = passes.PassPipeline()
    for item in items:
        pipeline.add_pass(item)
    return pipeline


def _run_probe(probe: Path, *args: str) -> str:
    result = subprocess.run([str(probe), *args], capture_output=True, text=True, check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    return result.stdout


def coverage(
    probe: Path, source: Path, target: str, *, planner: str = "PyPTO", mode: str = "buffer"
) -> dict[str, list[dict[str, str]]]:
    collector = Path(__file__).with_name("benchmarks") / "auto_layout_coverage.py"
    parse_records = runpy.run_path(str(collector))["parse_records"]
    return parse_records(_run_probe(probe, "--coverage", target, str(source), planner, mode))


def materialize(
    probe: Path, source: Path, output: Path, target: str, label: str, *overrides: str, mode: str = "tile"
) -> tuple[ir.Program, dict[str, list[list[str]]]]:
    records = _run_probe(
        probe, "--materialize", target, str(source), "PyPTO", mode, str(output), label, *overrides
    )
    rows: dict[str, list[list[str]]] = defaultdict(list)
    for kind, *columns in csv.reader(records.splitlines()):
        rows[kind].append(columns)
    program = ir.deserialize_from_file(str(output))
    assert isinstance(program, ir.Program)
    return program, rows


def selected_writer_count(ledger: dict[str, list[list[str]]]) -> int:
    """Count configured actions and bounded copies in a materialized assignment."""
    choices = {(row[0], row[1]) for row in ledger["choice"] if row[3] == "1"}
    operations = sum(row[6] == "1" and (row[0], row[1]) in choices for row in ledger["action"])
    copies = sum(
        ledger["copy"][binding][6] == "1"
        for binding in (int(row[0]) for row in ledger["selected_copy"])
        if binding < len(ledger["copy"])
    )
    return operations + copies


class _VecFootprint(ir.IRVisitor):
    def __init__(self) -> None:
        super().__init__()
        self.high_water = 0

    def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
        tile = op.var.type
        if isinstance(tile, ir.TileType) and tile.memory_space == ir.MemorySpace.Vec and tile.memref:
            offset = tile.memref.byte_offset_
            assert isinstance(offset, ir.ConstInt)
            self.high_water = max(self.high_water, offset.value + tile.memref.size_)
        super().visit_assign_stmt(op)


def emit(
    program: ir.Program, suffix: passes.PassPipeline | None = None
) -> tuple[codegen.PTOCodegenBundle, int]:
    lowered = suffix.run(program) if suffix is not None else program
    properties = passes.IRPropertySet()
    for prop in (
        passes.IRProperty.SSAForm,
        passes.IRProperty.UseAfterDef,
        passes.IRProperty.AllocatedMemoryAddr,
    ):
        properties.insert(prop)
    passes.verify_properties(properties, lowered, "AutoLayout materialization test")
    functions = [
        func
        for func in lowered.functions.values()
        if ir.is_incore_type(func.func_type) or func.func_type == ir.FunctionType.VF
    ]
    footprint = _VecFootprint()
    footprint.visit_program(lowered)
    bundle = codegen.PTOCodegen().generate_bundle(
        ir.Program(functions, lowered.name, lowered.span), emit_source_loc=False
    )
    return bundle, footprint.high_water
