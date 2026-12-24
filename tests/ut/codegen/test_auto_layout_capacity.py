# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Physical allocation parity through the public Ascend compile pipeline."""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import LogLevel, get_log_level, ir, passes, set_log_level
from pypto.backend import BackendType
from pypto.ir.instruments import make_roundtrip_instrument
from pypto.ir.pass_manager import PassManager


def _broadcast_matmul(held_rows: int, operation: str, repetitions: int = 1) -> ir.Program:
    unary = operation == "exp"
    dtype = "FP16" if unary else "BF16"
    row = "" if unary else "        y = pl.tile.load(s,[0,0],[1,256],target_memory=pl.Mem.Vec)\n"
    operands = "x" if unary else "x,y"
    scale = "" if unary else f" s: pl.Tensor[[1,256],pl.{dtype}],"
    broadcast = f"""
        x = pl.tile.load(a,[0,0],[16,256],target_memory=pl.Mem.Vec)
        w = pl.tile.load(b,[0,0],[256,64],target_memory=pl.Mem.Mat)
{row}        v = pl.tile.{operation}({operands})
        z = pl.tile.matmul(v,w)
        o = pl.tile.store(z,[0,0],o)
"""
    return pl.parse_program(f"""@pl.program
class Packing:
    @pl.function(type=pl.FunctionType.InCore)
    def mm(self, a: pl.Tensor[[16,256],pl.{dtype}],{scale}
           b: pl.Tensor[[256,64],pl.{dtype}], d: pl.Tensor[[{held_rows + 66},128],pl.BF16],
           e: pl.Out[pl.Tensor[[{held_rows + 66},128],pl.BF16]], o: pl.Out[pl.Tensor[[16,64],pl.FP32]]
    ) -> tuple[pl.Tensor[[{held_rows + 66},128],pl.BF16],pl.Tensor[[16,64],pl.FP32]]:
        t = pl.tile.load(d,[0,0],[{held_rows},128],target_memory=pl.Mem.Vec){broadcast * repetitions}
        u = pl.tile.load(d,[{held_rows},0],[33,128],target_memory=pl.Mem.Vec)
        r = pl.tile.load(d,[{held_rows + 33},0],[33,128],target_memory=pl.Mem.Vec)
        e = pl.tile.store(u,[{held_rows},0],e)
        e = pl.tile.store(r,[{held_rows + 33},0],e)
        e = pl.tile.store(t,[0,0],e)
        return e,o
""")


@pl.program
class PinnedTranspose:
    @pl.function(type=pl.FunctionType.InCore)
    def transpose_with_sqrt(
        self, src: pl.Tensor[[32, 64], pl.FP32], out: pl.Out[pl.Tensor[[32, 64], pl.FP32]]
    ) -> pl.Tensor[[32, 64], pl.FP32]:
        tile = pl.tile.load(src, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        first = pl.tile.transpose(tile, axis1=0, axis2=1)
        second = pl.tile.transpose(first, axis1=0, axis2=1)
        root = pl.tile.sqrt(second)
        return pl.tile.store(root, [0, 0], out)


def _with_pinned_transpose(program: ir.Program) -> ir.Program:
    return ir.Program(
        [*program.functions.values(), *PinnedTranspose.functions.values()], program.name, program.span
    )


def _pto_source(output: Path, name: str = "*") -> str:
    (pto,) = (output / "kernels").rglob(f"{name}.pto")
    return pto.read_text()


def _vec_repacks(source: str) -> list[str]:
    return [line for line in source.splitlines() if "pto.tmov " in line and line.count("loc=vec") == 2]


@pytest.fixture
def warning_log_level() -> Iterator[None]:
    original = get_log_level()
    set_log_level(LogLevel.WARN)
    try:
        yield
    finally:
        set_log_level(original)


@pytest.mark.parametrize(("held_rows", "direct"), [(893, True), (894, False)])
def test_exp_writer_at_physical_capacity(tmp_path: Path, held_rows: int, direct: bool) -> None:
    # The ordinary plan still fits at 894 rows after every selected NZ candidate overflows.
    with passes.PassContext([make_roundtrip_instrument()], memory_planner=passes.MemoryPlanner.PYPTO):
        ir.compile(
            _broadcast_matmul(held_rows, "exp"),
            output_dir=str(tmp_path),
            strategy=ir.OptimizationStrategy.AutoLayout,
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=True,
        )
    source = _pto_source(tmp_path)
    assert ("pto.texp " in source) == (not direct)
    assert ("compact=2" in source) == direct
    assert len(_vec_repacks(source)) == int(not direct)


@pytest.mark.parametrize("multiply", ["mul", "col_expand_mul"])
@pytest.mark.parametrize(
    ("held_rows", "layout"), [(891, "direct"), (892, "copy"), (893, "copy"), (894, "ordinary")]
)
@pytest.mark.usefixtures("warning_log_level")
def test_auto_layout_physical_capacity(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], multiply: str, held_rows: int, layout: str
) -> None:
    # The 892-row case passes the planner's live-byte test. The two later
    # 33x128 tiles overlap and grow an earlier slot by one 256-byte row.
    # At 894 rows the chosen padded copy also overflows physical storage.
    program = _broadcast_matmul(held_rows, multiply)
    default = tmp_path / "default"
    optimized = tmp_path / "optimized"
    ir.compile(
        program,
        output_dir=str(default),
        strategy=ir.OptimizationStrategy.Default,
        backend_type=BackendType.Ascend950,
        dump_passes=False,
        skip_ptoas=True,
    )
    default_source = _pto_source(default)
    assert len(_vec_repacks(default_source)) == 1
    assert "compact=2" not in default_source
    capfd.readouterr()

    before: list[str] = []
    after: list[str] = []

    def record_before(pass_obj: passes.Pass, _program: ir.Program) -> None:
        before.append(pass_obj.get_name())

    def record_after(pass_obj: passes.Pass, _program: ir.Program) -> None:
        after.append(pass_obj.get_name())

    instrument = passes.CallbackInstrument(before_pass=record_before, after_pass=record_after)
    with passes.PassContext([instrument], memory_planner=passes.MemoryPlanner.PYPTO):
        ir.compile(
            program,
            output_dir=str(optimized),
            strategy=ir.OptimizationStrategy.AutoLayout,
            backend_type=BackendType.Ascend950,
            dump_passes=True,
            skip_ptoas=True,
        )
        # The public compile pipeline also checks backend capabilities after the
        # frontend Simplify pass. Neither callbacks nor dumps see the preflight.
        expected = PassManager.get_strategy(
            ir.OptimizationStrategy.AutoLayout, verify_backend_capabilities=True
        ).pass_names
    assert before == after == expected
    assert len(list((optimized / "passes_dump").glob("*_after_*.py"))) == len(expected)
    source = _pto_source(optimized)
    repacks = _vec_repacks(source)
    assert len(repacks) == int(layout != "direct")
    assert ("compact=2" in source) == (layout != "ordinary")
    if layout == "copy":
        assert "compact=2" in repacks[0]
    # MemoryReuse can emit a capacity warning from its own per-function
    # context. A vetoed probe must not leak that warning into a successful compile.
    assert "[warning] [MemoryReuse]" not in capfd.readouterr().err


@pytest.mark.parametrize(
    ("held_rows", "layout"), [(891, "direct"), (892, "copy"), (893, "copy"), (894, "ordinary")]
)
def test_physical_retry_with_pinned_independent_kernel(tmp_path: Path, held_rows: int, layout: str) -> None:
    # Mixed expansion renames the kernel that owns the overflowing allocation.
    # At 892 rows retrying that owner still fits while the sqrt kernel stays pinned.
    program = _with_pinned_transpose(_broadcast_matmul(held_rows, "mul"))
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            strategy=ir.OptimizationStrategy.AutoLayout,
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=True,
        )
    source = _pto_source(tmp_path, "mm")
    repacks = _vec_repacks(source)
    assert len(repacks) == int(layout != "direct")
    assert ("compact=2" in source) == (layout != "ordinary")
    if layout == "copy":
        assert "compact=2" in repacks[0]
    assert _pto_source(tmp_path, "transpose_with_sqrt").count("pto.ttrans ") == 2


@pytest.mark.parametrize(
    ("held_rows", "repacks", "paired"), [(891, 0, False), (892, 2, False), (892, 2, True)]
)
def test_multiple_storage_owners_keep_ordinary_layout(
    tmp_path: Path, held_rows: int, repacks: int, paired: bool
) -> None:
    # Two sequential broadcasts are independently optimizable in the same
    # kernel. When both padded results are implicated, excluding either one
    # alone is ambiguous and must leave both ordinary repacks in place.
    before_layout: list[ir.Program] = []

    def record_before(pass_obj: passes.Pass, program: ir.Program) -> None:
        if pass_obj.get_name() == "AutoLayout":
            before_layout.append(program)

    # Direct NZ helpers must roundtrip with implicit input views and an explicit NZ destination.
    capture = passes.CallbackInstrument(before_pass=record_before)
    program = _broadcast_matmul(held_rows, "mul", repetitions=2)
    if paired:
        program = _with_pinned_transpose(program)
    with passes.PassContext([capture, make_roundtrip_instrument()]):
        ir.compile(
            program,
            output_dir=str(tmp_path),
            strategy=ir.OptimizationStrategy.AutoLayout,
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=True,
        )
    (snapshot,) = before_layout
    with passes.PassContext([make_roundtrip_instrument()]):
        selected = passes.auto_layout()(snapshot)
    assert sum(function.func_type == ir.FunctionType.VF for function in selected.functions.values()) == 2
    assert len(_vec_repacks(_pto_source(tmp_path, "mm"))) == repacks


def test_fixed_unproved_transfer_keeps_its_private_pack(tmp_path: Path) -> None:
    @pl.program
    class AdjacentTransfers:
        @pl.function(type=pl.FunctionType.InCore)
        def diag(
            self, x: pl.Tensor[[16, 16], pl.FP16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            a = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            c = pl.tile.cast(a, target_type=pl.FP32, mode="rint")
            b = pl.tile.full([16, 16], pl.FP32, 2.0)
            prod = pl.tile.matmul(c, c)
            d = pl.tile.adds(b, 1.0)
            z = pl.tile.matmul_acc(prod, d, c)
            return pl.tile.store(z, [0, 0], out)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=True):
        for strategy, expected in (
            (ir.OptimizationStrategy.Default, 3),
            (ir.OptimizationStrategy.AutoLayout, 1),
        ):
            output = tmp_path / strategy.name
            ir.compile(
                AdjacentTransfers,
                output_dir=str(output),
                strategy=strategy,
                backend_type=BackendType.Ascend950,
                dump_passes=False,
                skip_ptoas=True,
            )
            source = _pto_source(output, "diag")
            repacks = _vec_repacks(source)
            assert len(repacks) == expected
    # The surviving private pack reads the result of the unchanged adds.
    (adds,) = [line for line in source.splitlines() if "pto.tadds " in line]
    adds_result = adds.split(" outs(", 1)[1].split(" : ", 1)[0]
    assert f"pto.tmov ins({adds_result} :" in repacks[0]


@pytest.mark.parametrize("strategy", [ir.OptimizationStrategy.Default, ir.OptimizationStrategy.AutoLayout])
def test_ordinary_physical_overflow_remains_a_value_error(
    tmp_path: Path, strategy: ir.OptimizationStrategy
) -> None:
    with pytest.raises(ValueError, match=r"(?i)vec buffer usage .* exceeds platform limit"):
        ir.compile(
            _broadcast_matmul(895, "mul"),
            output_dir=str(tmp_path),
            strategy=strategy,
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=True,
        )


def test_reentered_pass_context_keeps_default_capacity_diagnostic(tmp_path: Path) -> None:
    # Run in a child so a diagnostic regression cannot hang the test process.
    script = """
import runpy
import sys

from pypto import LogLevel, ir, passes, set_log_level
from pypto.backend import BackendType

program = runpy.run_path(sys.argv[1])["_broadcast_matmul"](895, "mul")
set_log_level(LogLevel.WARN)
context = passes.PassContext([])
with context, context:
    try:
        ir.compile(
            program,
            output_dir=sys.argv[2],
            strategy=ir.OptimizationStrategy.Default,
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=True,
        )
    except ValueError as error:
        assert "exceeds platform limit" in str(error)
    else:
        raise AssertionError("Expected physical capacity overflow")
"""
    run = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve()), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "[warning] [MemoryReuse]" in run.stderr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
