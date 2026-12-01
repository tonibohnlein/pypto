# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Sweep fixed ND/NZ A, B and C layouts for direct BF16 matmuls on Ascend910.

plan compiles every contract through PTOAS. measure replays the artifacts on one
card with an independent FP32 golden. fit estimates empirical corrections to
within-shape layout differences and evaluates them on a held-out shape.
See docs/en/dev/passes/22-infer_tile_memory_space.md.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import statistics
from pathlib import Path

import pypto.language as pl
import torch
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.ir.param_info import _reorder_nd_nz
from pypto.runtime import benchmark

LAYOUTS = tuple(itertools.product(("ND", "NZ"), repeat=3))
DEFAULT_SHAPES = ("64x64x64", "64x256x128", "128x64x128", "192x512x64")
HINT = re.compile(
    r"Selected direct matmul in mm with (ND|NZ) output, L0 \(m,n,k\)=\((\d+),(\d+),(\d+)\), "
    r"(\d+) modeled local cycles A=(ND|NZ) B=(ND|NZ) load_a_cycles=([\d.eE+-]+) "
    r"load_b_cycles=([\d.eE+-]+) stationarity=(\d) dbC=([01]) holds_a=([01]) "
    r"mat_to_l0_cycles=([\d.eE+-]+) cube_cycles=(\d+) drain_cycles=([\d.eE+-]+)"
)


def dimensions(shape):
    dims = tuple(map(int, shape.split("x")))
    if len(dims) != 3 or any(x <= 0 or x % 16 for x in dims):
        raise ValueError(f"Expected MxNxK with positive multiples of 16, got {shape}")
    return dims


def source(shape, layouts):
    m, n, k = dimensions(shape)
    a, b, c = layouts
    args = (
        f"a: pl.Tensor[[{m},{k}], pl.BF16, pl.{a}], "
        f"b: pl.Tensor[[{k},{n}], pl.BF16, pl.{b}], "
        f"c: pl.Out[pl.Tensor[[{m},{n}], pl.FP32, pl.{c}]]"
    )
    result = f"pl.Tensor[[{m},{n}], pl.FP32, pl.{c}]"
    return f"""
@pl.program
class Sweep:
    @pl.function(type=pl.FunctionType.InCore)
    def mm(self, {args}) -> {result}:
        ta = pl.load(a, [0,0], [{m},{k}], target_memory=pl.Mem.Mat)
        tb = pl.load(b, [0,0], [{k},{n}], target_memory=pl.Mem.Mat)
        return pl.store(pl.matmul(ta, tb), [0,0], c)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, {args}) -> {result}:
        return self.mm(a, b, c)
"""


def artifact_digest(directory):
    digest = hashlib.sha256()
    paths = [directory / "compiled_meta.json", directory / "kernel_config.py"]
    for folder in ("kernels", "orchestration", "ptoas"):
        paths.extend(sorted(p for p in (directory / folder).rglob("*") if p.suffix in (".cpp", ".pto", ".h")))
    for path in paths:
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def plan(args):
    if len(set(args.shapes)) != len(args.shapes):
        raise ValueError("Duplicate shape")
    for shape in args.shapes:
        dimensions(shape)
    args.directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for shape, layouts in itertools.product(args.shapes, LAYOUTS):
        key = shape + "_" + "_".join(layouts)
        directory = args.directory / key
        ir.compile(
            pl.parse(source(shape, layouts), filename=key + ".py"),
            output_dir=str(directory),
            strategy=ir.OptimizationStrategy.JointAutoLayout,
            backend_type=BackendType.Ascend910,
            memory_planner=passes.MemoryPlanner.PYPTO,
            skip_ptoas=False,
            dump_passes=ir.PassDumpLevel.EXPLICIT,
        )
        hints = (directory / "report/perf_hints.log").read_text()
        matches = HINT.findall(hints)
        if len(matches) != 1:
            raise ValueError(f"{key}: expected one scored direct matmul, found {len(matches)}")
        c, m, n, k, local, a, b, load_a, load_b, stationarity, dbc, holds_a, mat, cube, drain = matches[0]
        pto = (directory / "ptoas/mm.pto").read_text()
        expected_tiles = {("left", m, k), ("right", k, n), ("acc", m, n)}
        emitted_tiles = set(
            re.findall(r"!pto.tile_buf<loc=(left|right|acc), dtype=\w+, rows=(\d+), cols=(\d+)", pto)
        )
        if expected_tiles != emitted_tiles:
            raise ValueError(f"{key}: expected {expected_tiles}, emitted {emitted_tiles}")
        meta = json.loads((directory / "compiled_meta.json").read_text())
        abi = tuple(p["layout"] for p in meta["lowered_params"])
        if layouts != (a, b, c) or abi != layouts:
            raise ValueError(f"{key}: selected {(a, b, c)}, lowered ABI {abi}")
        rows.append(
            dict(
                key=key,
                shape=shape,
                layouts=layouts,
                tile=list(map(int, (m, n, k))),
                stationarity=("C", "A", "B")[int(stationarity)],
                dbC=bool(int(dbc)),
                holds_a=bool(int(holds_a)),
                load_a_cycles=float(load_a),
                load_b_cycles=float(load_b),
                local_cycles=int(local),
                mat_to_l0_cycles=float(mat),
                cube_cycles=int(cube),
                drain_cycles=float(drain),
                total_cycles=float(load_a) + float(load_b) + int(local),
                digest=artifact_digest(directory),
            )
        )
    (args.directory / "plans.json").write_text(json.dumps(rows, indent=2) + "\n")


def measure(args):
    rows = json.loads((args.directory / "plans.json").read_text())
    for row in rows:
        if artifact_digest(args.directory / row["key"]) != row["digest"]:
            raise ValueError(f"Artifact changed: {row['key']}")
    if args.blocks < 2 or args.blocks % 2 or min(args.warmup, args.rounds) < 1:
        raise ValueError("Use an even number of matched blocks and positive warmup and timed round counts")
    with (args.directory / "samples.jsonl").open("x") as log:
        for shape in sorted({r["shape"] for r in rows}):
            m, n, k = dimensions(shape)
            generator = torch.Generator().manual_seed(args.seed)
            a, b = [
                torch.randint(-3, 4, dims, generator=generator).to(torch.bfloat16)
                for dims in ((m, k), (k, n))
            ]
            expected = a.float() @ b.float()
            arms = [r for r in rows if r["shape"] == shape]
            for block in range(args.blocks):
                order = arms.copy()
                random.Random(args.seed + block // 2).shuffle(order)
                if block % 2:
                    order.reverse()
                for position, row in enumerate(order):
                    la, lb, lc = row["layouts"]
                    args_in = [_reorder_nd_nz(a, "ND", la), _reorder_nd_nz(b, "ND", lb)]
                    output = torch.full((m, n), math.nan)
                    compiled = ir.CompiledProgram.from_dir(args.directory / row["key"], platform="a2a3")
                    stats = benchmark(
                        compiled,
                        [*args_in, output],
                        platform="a2a3",
                        device_id=args.device,
                        rounds=args.rounds,
                        warmup=args.warmup,
                    )
                    torch.testing.assert_close(_reorder_nd_nz(output, lc, "ND"), expected, atol=0, rtol=0)
                    samples = stats.device_wall_us
                    if len(samples) != args.rounds or not all(math.isfinite(t) and t > 0 for t in samples):
                        raise ValueError(f"Missing device-wall times for {row['key']}")
                    print(
                        json.dumps(
                            dict(
                                key=row["key"],
                                digest=row["digest"],
                                block=block,
                                position=position,
                                device=args.device,
                                seed=args.seed,
                                warmup=args.warmup,
                                blocks=args.blocks,
                                device_us=samples,
                            )
                        ),
                        file=log,
                        flush=True,
                    )


def fit(args):
    rows = json.loads((args.directory / "plans.json").read_text())
    plans = {r["key"]: r for r in rows}
    times = {}
    protocols = set()
    for line in (args.directory / "samples.jsonl").read_text().splitlines():
        s = json.loads(line)
        key, block = s["key"], s["block"]
        samples = s["device_us"]
        if (
            (key, block) in times
            or plans[key]["digest"] != s["digest"]
            or not samples
            or not all(t > 0 and math.isfinite(t) for t in samples)
        ):
            raise ValueError(f"Invalid or duplicate receipt for {key}, block {block}")
        protocols.add((s["device"], s["blocks"], s["seed"], s["warmup"], len(samples)))
        times[key, block] = statistics.median(samples)
    if len(protocols) != 1:
        raise ValueError("Expected one matched timing protocol")
    _, blocks, _, _, _ = protocols.pop()
    if set(times) != set(itertools.product(plans, range(blocks))):
        raise ValueError("Missing matched blocks")
    shapes = {r["shape"] for r in rows}
    if args.holdout not in shapes or len(shapes) < 3 or not math.isfinite(args.mhz) or args.mhz <= 0:
        raise ValueError(
            "Supply a measured clock in MHz, at least two training shapes and one held-out shape"
        )
    features = {(r["shape"], tuple(r["layouts"])): r for r in rows}
    if len(plans) != len(rows) or set(features) != set(itertools.product(shapes, LAYOUTS)):
        raise ValueError("Expected exactly eight fixed layout contracts per shape")

    def contrast(shape, left, right):
        p, q = features[shape, left], features[shape, right]
        paired = [times[q["key"], i] - times[p["key"], i] for i in range(blocks)]
        predicted = (q["total_cycles"] - p["total_cycles"]) / args.mhz
        return paired, predicted

    def sizes_kib(shape):
        m, n, k = dimensions(shape)
        return (2 * m * k / 1024, 2 * k * n / 1024, 4 * m * n / 1024)

    # Fit residual time per KiB for an ND -> NZ change on one port. Match the
    # L0 schedule during fitting so a schedule change cannot masquerade as a
    # transfer coefficient. The held-out shape may use different schedules.
    corrections = []
    training_shapes = []
    for port in range(3):
        xs, ys, used = [], [], []
        for shape in sorted(shapes - {args.holdout}):
            errors = []
            for left in LAYOUTS:
                if left[port] != "ND":
                    continue
                right = (*left[:port], "NZ", *left[port + 1 :])
                p, q = features[shape, left], features[shape, right]
                if any(p[k] != q[k] for k in ("tile", "stationarity", "dbC", "holds_a")):
                    continue
                paired, predicted = contrast(shape, left, right)
                errors.append(statistics.mean(paired) - predicted)
            if errors:
                xs.append(sizes_kib(shape)[port])
                ys.append(statistics.mean(errors))
                used.append(shape)
        if len(xs) < 2:
            raise ValueError(f"Need at least two training shapes with matched schedules for port {port}")
        corrections.append(sum(x * y for x, y in zip(xs, ys, strict=True)) / sum(x * x for x in xs))
        training_shapes.append(used)

    held = []
    for layouts in LAYOUTS[1:]:
        paired, predicted = contrast(args.holdout, LAYOUTS[0], layouts)
        correction = sum(
            kib * slope
            for layout, kib, slope in zip(layouts, sizes_kib(args.holdout), corrections, strict=True)
            if layout == "NZ"
        )
        held.append(
            dict(
                layouts=layouts,
                paired_delta_us=paired,
                observed_delta_us=statistics.mean(paired),
                original_delta_us=predicted,
                fitted_delta_us=predicted + correction,
            )
        )
    errors = {
        key: math.sqrt(statistics.mean((r[key] - r["observed_delta_us"]) ** 2 for r in held))
        for key in ("original_delta_us", "fitted_delta_us")
    }
    print(
        json.dumps(
            dict(
                holdout=args.holdout,
                mhz=args.mhz,
                training_shapes=dict(zip("ABC", training_shapes, strict=True)),
                nz_residual_us_per_kib=dict(zip("ABC", corrections, strict=True)),
                holdout_rmse_us=errors,
                comparisons=held,
            ),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("plan", plan), ("measure", measure), ("fit", fit)):
        sub = commands.add_parser(name)
        sub.add_argument("directory", type=Path)
        sub.set_defaults(action=action)
        if name == "plan":
            sub.add_argument("--shapes", nargs="+", default=DEFAULT_SHAPES, metavar="MxNxK")
        elif name == "measure":
            sub.add_argument("--device", type=int, required=True)
            sub.add_argument("--blocks", type=int, default=4)
            sub.add_argument("--warmup", type=int, default=10)
            sub.add_argument("--rounds", type=int, default=10)
            sub.add_argument("--seed", type=int, default=101)
        else:
            sub.add_argument("--mhz", type=float, required=True)
            sub.add_argument("--holdout", required=True)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
