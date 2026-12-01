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
plan-schedules replays candidates within each fixed layout contract.
rank-schedules compares their modeled order with paired device measurements.
See docs/en/dev/passes/22-infer_tile_memory_space.md.
"""

import argparse
import ast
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
from pypto.backend.pto_backend import PartialCodegenError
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


def source(shape, layouts, schedule_index=None):
    m, n, k = dimensions(shape)
    a, b, c = layouts
    args = (
        f"a: pl.Tensor[[{m},{k}], pl.BF16, pl.{a}], "
        f"b: pl.Tensor[[{k},{n}], pl.BF16, pl.{b}], "
        f"c: pl.Out[pl.Tensor[[{m},{n}], pl.FP32, pl.{c}]]"
    )
    result = f"pl.Tensor[[{m},{n}], pl.FP32, pl.{c}]"
    directive = ""
    if schedule_index is not None:
        directive = f'pl.func_attr({{"joint_l0_schedule_index": {schedule_index}}})'
    if schedule_index == -1:
        directive = 'pl.func_attr({"joint_l0_catalog": True})'
    return f"""
@pl.program
class Sweep:
    @pl.function(type=pl.FunctionType.InCore)
    def mm(self, {args}) -> {result}:
        {directive}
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


def verify_tiles(key, outer, tile, pto):
    # The emitter can peel an M, N or K tail into a smaller tile.
    extents = [{step, full % step} - {0} for full, step in zip(outer, tile, strict=True)]
    for space, i, j in (("left", 0, 2), ("right", 2, 1), ("acc", 0, 1)):
        found = {
            (int(m), int(n))
            for m, n in re.findall(rf"!pto.tile_buf<loc={space}, dtype=\w+, rows=(\d+), cols=(\d+)", pto)
        }
        if (tile[i], tile[j]) not in found or found - set(itertools.product(extents[i], extents[j])):
            raise ValueError(f"{key}: unexpected {space} tiles {found} for schedule {tile}")


def compile_plan(directory, key, shape, layouts, planner, index=None):
    ir.compile(
        # A common source filename keeps debug locations comparable across arms.
        pl.parse(source(shape, layouts, index), filename="<matmul-layout-sweep>"),
        output_dir=str(directory),
        strategy=ir.OptimizationStrategy.JointAutoLayout,
        backend_type=BackendType.Ascend910,
        memory_planner=planner,
        skip_ptoas=False,
        dump_passes=ir.PassDumpLevel.EXPLICIT,
    )
    hints = (directory / "report/perf_hints.log").read_text()
    matches = HINT.findall(hints)
    if len(matches) != 1:
        raise ValueError(f"{key}: expected one scored direct matmul, found {len(matches)}")
    c, m, n, k, local, a, b, load_a, load_b, stationarity, dbc, holds_a, mat, cube, drain = matches[0]
    pto = (directory / "ptoas/mm.pto").read_text()
    tile = tuple(map(int, (m, n, k)))
    verify_tiles(key, dimensions(shape), tile, pto)
    meta = json.loads((directory / "compiled_meta.json").read_text())
    abi = tuple(p["layout"] for p in meta["lowered_params"])
    if layouts != (a, b, c) or abi != layouts:
        raise ValueError(f"{key}: selected {(a, b, c)}, lowered ABI {abi}")
    row = dict(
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
        pto_sha256=hashlib.sha256(pto.encode()).hexdigest(),
        whole_tile=tile == dimensions(shape),
    )
    return row, hints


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
        row, _ = compile_plan(directory, key, shape, layouts, passes.MemoryPlanner.PYPTO)
        rows.append(row)
    (args.directory / "plans.json").write_text(json.dumps(rows, indent=2) + "\n")


def schedule_tuple(row):
    return (*row["tile"], ("C", "A", "B").index(row["stationarity"]), int(row["dbC"]), row["local_cycles"])


def verify_loop_schedule(directory, row):
    (path,) = (directory / "passes_dump").glob("*_after_JointAutoLayout.py")
    (fn,) = (
        n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef) and n.name == "mm"
    )
    has_dbc = any(
        isinstance(n, ast.Dict)
        and any(
            isinstance(key, ast.Constant)
            and key.value == "pipeline_double_buffer_c"
            and isinstance(val, ast.Constant)
            and val.value is True
            for key, val in zip(n.keys, n.values, strict=True)
        )
        for n in ast.walk(fn)
    )
    if has_dbc != row["dbC"]:
        raise ValueError(f"{row['key']}: emitted accumulator buffering disagrees with schedule")
    m, n, k = row["tile"]
    M, N, K = dimensions(row["shape"])
    if k != K:
        if row["stationarity"] != "C" or not any(
            isinstance(node, ast.Attribute) and node.attr == "matmul_acc" for node in ast.walk(fn)
        ):
            raise ValueError(f"{row['key']}: expected split-K accumulation")
    elif (m, n) != (M, N):
        outer = next(node for node in fn.body if isinstance(node, ast.For))
        held_a = row["stationarity"] == "A" or (row["stationarity"] == "C" and row["holds_a"])
        expected = "pipeline" if row["stationarity"] == "C" else "range"
        # Inspect the held operand extract itself. M and N can have equal extents.
        held = next(
            node
            for node in outer.body
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "extract"
        )
        if outer.iter.func.attr != expected or f"pl.Mem.{'Left' if held_a else 'Right'}" not in ast.unparse(
            held.annotation
        ):
            raise ValueError(f"{row['key']}: emitted loop order or held operand disagrees with schedule")


def sample_indices(catalog, winner, limit, full_k):
    if limit == 0 or limit >= len(catalog):
        return list(range(len(catalog)))
    # Cover distinct stationarity, accumulator buffering and split-K regimes
    # before filling remaining slots at equally spaced modeled-cost ranks.
    selected = [winner]
    groups = {(catalog[winner][3:5], catalog[winner][2] == full_k)}
    ordered = sorted(range(len(catalog)), key=lambda i: catalog[i][-1])
    for i in ordered:
        signature = (catalog[i][3:5], catalog[i][2] == full_k)
        if len(selected) < limit and signature not in groups:
            selected.append(i)
            groups.add(signature)
    remaining = [i for i in ordered if i not in selected]
    slots = limit - len(selected)
    selected.extend(remaining[(j + 1) * len(remaining) // (slots + 1)] for j in range(slots))
    return selected


def read_catalog(hints):
    (match,) = re.findall(r"Direct L0 candidates for mm:((?: [0-9,]+)+)", hints)
    return [tuple(map(int, entry.split(","))) for entry in match.split()]


def schedule_plan(args):
    planner = getattr(passes.MemoryPlanner, args.planner)
    layouts_list = [tuple(layout.split("-")) for layout in args.layouts]
    if not all(layout in LAYOUTS for layout in layouts_list) or len(set(layouts_list)) != len(layouts_list):
        raise ValueError("Supply distinct A-B-C layouts from ND and NZ")
    if args.limit < 0 or len(set(args.shapes)) != len(args.shapes):
        raise ValueError("Use distinct shapes and a nonnegative schedule limit")
    if args.indices is not None and (len(args.shapes) != 1 or len(layouts_list) != 1):
        raise ValueError("Schedule indices refer to one shape and layout contract")
    args.directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for shape, layouts in itertools.product(args.shapes, layouts_list):
        prefix = shape + "_" + "_".join(layouts)
        key = prefix + "_auto"
        row, hints = compile_plan(args.directory / key, key, shape, layouts, planner, -1)
        catalog = read_catalog(hints)
        winner = catalog.index(schedule_tuple(row))
        if len(set(entry[:5] for entry in catalog)) != len(catalog):
            raise ValueError(f"{key}: duplicate schedule in catalog")
        if args.indices is None:
            selected = sample_indices(catalog, winner, args.limit, dimensions(shape)[2])
        else:
            if not all(0 <= i < len(catalog) for i in args.indices):
                raise ValueError(f"{prefix}: requested index outside catalog of {len(catalog)} candidates")
            selected = list(dict.fromkeys([winner, *args.indices]))
        manifest = dict(
            columns=["m", "n", "k", "stationarity_0C_1A_2B", "dbC", "local_cycles"],
            candidates=catalog,
            winner=winner,
            selected=selected,
            planner=args.planner,
        )
        verify_loop_schedule(args.directory / key, row)
        first_arm = len(rows)
        rows.append(dict(row, schedule_index=winner, automatic=True, planner=args.planner))
        for i in selected:
            if i == winner:
                continue
            key = prefix + f"_s{i}"
            try:
                row, _ = compile_plan(args.directory / key, key, shape, layouts, planner, i)
            except PartialCodegenError as exc:
                # Keep vendor diagnostics and exclude unassembled schedules from timing.
                manifest.setdefault("codegen_failures", {})[i] = str(exc)
                print(f"{key}: codegen failed (see catalog and artifact report)", flush=True)
                continue
            if schedule_tuple(row) != catalog[i]:
                raise ValueError(f"{key}: forced schedule differs from catalog")
            verify_loop_schedule(args.directory / key, row)
            rows.append(dict(row, schedule_index=i, automatic=False, planner=args.planner))
        catalog_path = args.directory / (prefix + "_catalog.json")
        catalog_path.write_text(json.dumps(manifest) + "\n")
        for arm in rows[first_arm:]:
            arm.update(
                catalog_size=len(catalog),
                requested=len(selected),
                codegen_failures=len(manifest.get("codegen_failures", {})),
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


def matched_times(args):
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
    if blocks < 2 or blocks % 2 or len(plans) != len(rows):
        raise ValueError("Expected unique plans and an even number of matched blocks")
    return rows, plans, times, blocks


def rank(args):
    rows, _, times, blocks = matched_times(args)
    groups = {}
    for row in rows:
        groups.setdefault((row["shape"], tuple(row["layouts"]), row["planner"]), []).append(row)
    report = []
    for (shape, layouts, planner), arms in groups.items():
        (auto,) = (r for r in arms if r["automatic"])
        medians = {r["key"]: [times[r["key"], b] for b in range(blocks)] for r in arms}
        reference = medians[auto["key"]]
        measured = {
            key: statistics.median(t / a for t, a in zip(values, reference, strict=True))
            for key, values in medians.items()
        }
        order = sorted(arms, key=lambda r: r["total_cycles"])
        # Repeated PTO is an A/A control. Pick one representative per kernel
        # before consulting timings so noise cannot win a schedule comparison.
        representatives = {auto["pto_sha256"]: auto["key"]}
        for arm in order:
            representatives.setdefault(arm["pto_sha256"], arm["key"])
        best = min(representatives.values(), key=measured.__getitem__)
        unique = [arm for arm in order if arm["key"] == representatives[arm["pto_sha256"]]]
        controls = []
        for arm in order:
            key = arm["key"]
            representative = representatives[arm["pto_sha256"]]
            if key != representative:
                ratios = [t / ref for t, ref in zip(medians[key], medians[representative], strict=True)]
                controls.append(dict(key=key, representative=representative, paired_ratios=ratios))
        comparisons = dict(agree=0, reversed=0, mixed_or_tied=0, model_tie=0)
        for p, q in itertools.combinations(unique, 2):
            if p["total_cycles"] == q["total_cycles"]:
                verdict = "model_tie"
            else:
                gaps = [v - u for u, v in zip(medians[p["key"]], medians[q["key"]], strict=True)]
                verdict = "agree" if min(gaps) > 0 else "reversed" if max(gaps) < 0 else "mixed_or_tied"
            comparisons[verdict] += 1
        report.append(
            dict(
                shape=shape,
                layouts=layouts,
                planner=planner,
                automatic=auto["key"],
                distinct_pto=len(representatives),
                predicted_order=[r["key"] for r in order],
                pairwise_blocks=comparisons,
                identical_pto_controls=controls,
                catalog_size=auto["catalog_size"],
                requested=auto["requested"],
                assembled=len(arms),
                codegen_failures=auto["codegen_failures"],
                measured_fastest=best,
                observed_regret=1 / measured[best],
                arms=[
                    dict(
                        key=r["key"],
                        schedule=schedule_tuple(r)[:5],
                        predicted_cycles=r["total_cycles"],
                        pto_sha256=r["pto_sha256"],
                        representative=representatives[r["pto_sha256"]],
                        block_medians_us=medians[r["key"]],
                        relative_to_auto=measured[r["key"]],
                    )
                    for r in sorted(arms, key=lambda arm: measured[arm["key"]])
                ],
            )
        )
    print(json.dumps(report, indent=2))


def fit(args):
    rows, plans, times, blocks = matched_times(args)
    shapes = {r["shape"] for r in rows}
    if args.holdout not in shapes or len(shapes) < 3 or not math.isfinite(args.mhz) or args.mhz <= 0:
        raise ValueError(
            "Supply a measured clock in MHz, at least two training shapes and one held-out shape"
        )
    features = {(r["shape"], tuple(r["layouts"])): r for r in rows}
    if len(features) != len(rows) or set(features) != set(itertools.product(shapes, LAYOUTS)):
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
    for name, action in (
        ("plan", plan),
        ("plan-schedules", schedule_plan),
        ("measure", measure),
        ("fit", fit),
        ("rank-schedules", rank),
    ):
        sub = commands.add_parser(name)
        sub.add_argument("directory", type=Path)
        sub.set_defaults(action=action)
        if name in ("plan", "plan-schedules"):
            sub.add_argument("--shapes", nargs="+", default=DEFAULT_SHAPES, metavar="MxNxK")
            if name == "plan-schedules":
                sub.add_argument("--layouts", nargs="+", default=["-".join(layout) for layout in LAYOUTS])
                samples = sub.add_mutually_exclusive_group()
                samples.add_argument(
                    "--indices",
                    type=int,
                    nargs="+",
                    help="Replay listed catalog indices and the automatic winner",
                )
                samples.add_argument(
                    "--limit", type=int, default=6, help="Schedules per contract including auto; 0 for all"
                )
                sub.add_argument("--planner", choices=("PYPTO", "PTOAS"), default="PYPTO")
        elif name == "measure":
            sub.add_argument("--device", type=int, required=True)
            sub.add_argument("--blocks", type=int, default=4)
            sub.add_argument("--warmup", type=int, default=10)
            sub.add_argument("--rounds", type=int, default=10)
            sub.add_argument("--seed", type=int, default=101)
        elif name == "fit":
            sub.add_argument("--mhz", type=float, required=True)
            sub.add_argument("--holdout", required=True)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
