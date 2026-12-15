# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare the ordinary compiler, forced handoffs and comparable-cost writeback."""

import argparse
import csv
import hashlib
import importlib
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pypto.language as pl
import torch
from pypto import backend, ir, passes, pypto_core
from pypto.ir.pass_manager import PassManager
from pypto.runtime import ExecutionMode


def explicit(epochs: int, streamed: bool, readers: int) -> ir.Program:
    # Explicit AIV leaf, matching compiler_witness.py. Leave one unused slot
    # between adjacent destinations for the physical readback guards.
    shape = f"[{(epochs if streamed else 2) * 64}, 64]"
    offset = "epoch" if streamed else "(epoch % 2)"
    view = "pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)"
    body = f"""
@pl.program
class Probe:
    @pl.function(type=pl.FunctionType.AIV)
    def explicit_insert(self, input: pl.Tensor[{shape}, pl.BF16]):
        for epoch in pl.range({epochs}):
            src = pl.tile.load(input, [{offset} * 64, 0], [64, 64], target_memory=pl.Mem.Vec)
"""
    for i in range(readers):
        ty = f'pl.Tile[[64, 64], pl.BF16, pl.MemRef("mat", slots=8)[{2 * i + 1}], pl.Mem.Mat, {view}]'
        body += f"""
            dst{i}: {ty} = pl.tile.create([64, 64], dtype=pl.BF16, target_memory=pl.Mem.Mat)
            inserted{i}: {ty} = pl.tile.assemble(dst{i}, src, [0, 0])
"""
    return pl.parse_program(body)


def model_program(lib: Path, name: str) -> ir.Program:
    if name == "mtp":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        return importlib.import_module("mtp_prefill").production_block(lib)
    sys.path[:0] = [str(lib / "models/qwen3_8_27b"), str(lib)]
    module = importlib.import_module(name)
    if name == "in_proj_qkv":
        return module.a8w8_linear.build_kernel(
            1024,
            module.K,
            module.N,
            name=name,
            m_tile=module.M_TILE,
            n_tile=module.N_TILE,
            k_tile=module.K_TILE,
            m_group=module.M_GROUP,
            n_group=module.N_GROUP,
        ).specialize()
    if hasattr(module, "build_kernel"):
        return module.build_kernel(t=1024).specialize()
    specs = module.build_tensor_specs(1024)
    inputs = [torch.empty(t.shape, dtype=t.dtype) for t in specs]
    return getattr(module, ("gdn_layer_test" if name == "gdn_layer" else f"gdn_{name}_test")).specialize(
        *inputs
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument(
        "--model",
        choices=[
            "wy_fast",
            "chunk_o",
            "chunk_h",
            "scaled_dot_kkt",
            "chunk_cumsum",
            "solve_tril",
            "gdn_layer",
            "mtp",
            "gated_rmsnorm",
            "qk_norm_gate",
            "quant_x",
            "gdn_block",
            "short_conv",
            "in_proj_qkv",
            "in_proj_ab",
            "in_proj_z",
            "out_proj",
        ],
    )
    parser.add_argument("--lib", type=Path, default=Path("build_output/pypto-lib"))
    parser.add_argument("--streamed", action="store_true")
    parser.add_argument("--epochs", type=int, default=64)
    parser.add_argument("--readers", type=int, default=4)
    parser.add_argument("--force", choices=["plain", "row-plus-one"])
    args = parser.parse_args()
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    extension = Path(pypto_core.__file__).resolve()
    print(extension, hashlib.sha256(extension.read_bytes()).hexdigest(), flush=True)
    target = backend.BackendType.Ascend950
    backend.set_backend_type(target)
    program = (
        model_program(args.lib, args.model)
        if args.model
        else explicit(args.epochs, args.streamed, args.readers)
    )

    def capture(manager, current, **kwargs):
        for step in manager.passes:
            if step.get_name() != "AutoLayout":
                current = step(current)
                continue
            before = dest / "before.msgpack"
            ir.serialize_to_file(current, str(before))
            for mode, options in [("ordinary", []), ("priced", ["--apply-comparable-operation-costs"])]:
                command = [args.solver, "list-vec-to-mat", before, *options]
                with (dest / f"{mode}.tsv").open("w") as sites:
                    subprocess.run(
                        [*command, "--write-priced-ir", dest / f"{mode}.msgpack"], stdout=sites, check=True
                    )
                with (dest / f"{mode}.costs").open("w") as handle:
                    subprocess.run([*command, "--dump-operation-costs"], stdout=handle, check=True)
            if args.force:
                with (dest / "ordinary.tsv").open() as handle:
                    ids = [
                        row["op_id"]
                        for row in csv.DictReader(handle, delimiter="\t")
                        if row["selected"] == "yes"
                    ]
                assert len(ids) == args.readers
                output = dest / "forced.msgpack"
                with (dest / "forced.tsv").open("w") as handle:
                    subprocess.run(
                        [
                            args.solver,
                            "force-vec-to-mat-sites",
                            before,
                            output,
                            *(f"{site}={args.force}" for site in ids),
                        ],
                        stdout=handle,
                        check=True,
                    )
                current = ir.deserialize_from_file(str(output))
            else:
                current = step(current)
            ir.serialize_to_file(current, str(dest / "selected.msgpack"))
        return current

    with patch.object(PassManager, "run_passes", capture):
        ir.compile(
            program,
            output_dir=str(dest),
            backend_type=target,
            execution_mode=ExecutionMode.ONBOARD,
            memory_planner=passes.MemoryPlanner.PYPTO,
            strategy=ir.OptimizationStrategy.AutoLayout,
            dump_passes=False,
        )


if __name__ == "__main__":
    main()
