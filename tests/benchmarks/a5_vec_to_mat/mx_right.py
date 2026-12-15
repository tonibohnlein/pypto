# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the original and forced MX Right transpose routes for A5 replay."""

import argparse
import csv
import hashlib
import importlib
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pypto.language as pl
from pypto import backend, ir, passes, pypto_core
from pypto.ir.pass_manager import PassManager
from pypto.runtime import ExecutionMode


def rectangular_program(n: int, k: int, interleave_scale: bool = False) -> ir.Program:
    """A minimal matrix with independent N and K axes and explicit MX scale operands."""
    m = 32
    groups = k // 32
    scale_move = "sb_right = pl.tile.move(sb, target_memory=pl.Mem.RightScale)"
    before = "" if interleave_scale else scale_move
    between = scale_move if interleave_scale else ""
    source = f"""@pl.program
class MxRight:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[{m}, {k}], pl.FP8E4M3FN],
        a_scale: pl.Tensor[[1, {m * groups}], pl.FP8E8M0],
        b: pl.Tensor[[{n}, {k}], pl.FP8E4M3FN],
        b_scale: pl.Tensor[[1, {n * groups}], pl.FP8E8M0],
        c: pl.Out[pl.Tensor[[{m}, {n}], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mx_right"):
            a_mx = pl.tensor.view(a_scale, [{m}, {groups}], layout=pl.MX_A_ZZ)
            b_mx = pl.tensor.view(b_scale, [{groups}, {n}], layout=pl.MX_B_NN)
            a_tile = pl.load(a, [0, 0], [{m}, {k}], target_memory=pl.Mem.Mat)
            sa = pl.load(a_mx, [0, 0], [{m}, {groups}], target_memory=pl.Mem.Mat)
            sb = pl.load(b_mx, [0, 0], [{groups}, {n}], target_memory=pl.Mem.Mat)
            a_left = pl.tile.move(a_tile, target_memory=pl.Mem.Left)
            sa_left = pl.tile.move(sa, target_memory=pl.Mem.LeftScale)
            {before}
            keys = pl.load(b, [0, 0], [{n}, {k}], target_memory=pl.Mem.Vec)
            transposed = pl.tile.transpose(pl.reinterpret_view(keys, pl.INT8), 0, 1)
            keys_kn = pl.reinterpret_view(transposed, pl.FP8E4M3FN)
            {between}
            keys_right = pl.tile.move(keys_kn, target_memory=pl.Mem.Right)
            pl.store(pl.matmul_mx(a_left, sa_left, keys_right, sb_right), [0, 0], c)
        return c
"""
    program = pl.parse(source)
    assert isinstance(program, ir.Program)
    return program


def deepseek_program(lib: Path, n: int) -> ir.Program:
    """Specialize the original pooled prefill scorer from the selected PyPTO-Lib checkout."""
    sys.path[:0] = [str(lib / "models" / "deepseek_v4_1_flash"), str(lib)]
    score = importlib.import_module("prefill_indexer")._prefill_index_scores

    @pl.jit
    # Match the original scorer's tensor interface for benchmark replay.
    def prefill_index(  # noqa: PLR0913
        query: pl.Tensor[[1024, 4096], pl.FP8E4M3FN],
        query_scale: pl.Tensor[[1024, 128], pl.FP8E8M0],
        weights: pl.Tensor[[1024, 32], pl.BF16],
        cache: pl.Tensor[[8, 128, 1, 64], pl.UINT8],
        cache_scale: pl.Tensor[[8, 128, 1, 4], pl.FP8E8M0],
        table: pl.Tensor[[1, 8], pl.INT32],
        requests: pl.Tensor[[1024], pl.INT32],
        lengths: pl.Tensor[[1024], pl.INT32],
        pool_ids: pl.Tensor[[1024, 128], pl.INT32],
        counts: pl.Tensor[[1024], pl.INT32],
        output: pl.Out[pl.Tensor[[1024, 1024], pl.FP32]],
    ):
        ready = pl.system.task_dummy(deps=[])
        count = pl.const(1024, pl.INT32)
        score(
            query,
            query_scale,
            weights,
            cache,
            cache_scale,
            table,
            requests,
            lengths,
            pool_ids,
            counts,
            output,
            count,
            ready,
            tile_n=n,
            query_tile=4,
            pool=True,
            skip_short=False,
            head_rows=128,
            part_rows=8,
        )
        return output

    return prefill_index.specialize()


def compile_arm(program: ir.Program, dest: Path, solver: Path, force: str | None) -> None:
    """Save the pre-pass IR and compile through PTOAS with the selected AutoLayout route."""
    dest.mkdir(parents=True, exist_ok=True)

    def capture(manager, current, **_kwargs):
        for step in manager.passes:
            name = step.get_name()
            if name == "AutoLayout":
                before = dest / "before.msgpack"
                ir.serialize_to_file(current, str(before))
                command = [solver, "list-vec-to-mat", before]
                with (dest / "sites.tsv").open("w") as handle:
                    subprocess.run(command, stdout=handle, check=True)
                if force:
                    with (dest / "sites.tsv").open() as handle:
                        sites = {
                            row["op_id"]
                            for row in csv.DictReader(handle, delimiter="\t")
                            if row["route"] == force and row["pricing"] != "unavailable"
                        }
                    if len(sites) != 1:
                        raise ValueError(f"Expected one {force} site, found {len(sites)}")
                    selected = dest / "forced.msgpack"
                    command = [solver, "force-vec-to-mat-sites", before, selected, f"{sites.pop()}={force}"]
                    with (dest / "forced.tsv").open("w") as handle:
                        subprocess.run(command, stdout=handle, check=True)
                    current = ir.deserialize_from_file(str(selected))
                else:
                    current = step(current)
            else:
                current = step(current)
            if name in {"AutoLayout", "ExpandMixedKernel"}:
                (dest / f"{name}.txt").write_text(ir.python_print(current))
        return current

    with patch.object(PassManager, "run_passes", capture):
        compiled = ir.compile(
            program,
            output_dir=str(dest),
            backend_type=backend.BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            memory_planner=passes.MemoryPlanner.PYPTO,
            strategy=ir.OptimizationStrategy.AutoLayout,
            dump_passes=False,
        )
    assert isinstance(compiled, ir.CompiledProgram)
    compiled.load()


def main() -> None:
    """Compile one case and one route per Python process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--n", required=True, type=int)
    parser.add_argument("--k", default=128, type=int)
    parser.add_argument("--pypto-lib", type=Path, help="Compile the original DeepSeek pooled scorer")
    parser.add_argument("--force", choices=("vec-transpose", "mat-view"))
    parser.add_argument(
        "--interleave-scale",
        action="store_true",
        help="Place RightScale's move between the bit view and Right move in the MX fixture",
    )
    args = parser.parse_args()
    if args.pypto_lib and args.k != 128:
        parser.error("The DeepSeek model fixes K at 128. Omit --pypto-lib for the rectangular fixture.")
    if args.pypto_lib and args.interleave_scale:
        parser.error("Scale interleaving applies to the independent MX fixture. Omit --pypto-lib.")
    backend.set_backend_type(backend.BackendType.Ascend950)
    extension = Path(pypto_core.__file__).resolve()
    print(extension, hashlib.sha256(extension.read_bytes()).hexdigest(), flush=True)
    program = (
        deepseek_program(args.pypto_lib, args.n)
        if args.pypto_lib
        else rectangular_program(args.n, args.k, args.interleave_scale)
    )
    compile_arm(program, args.output, args.solver, args.force)


if __name__ == "__main__":
    main()
