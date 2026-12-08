# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Measure generated A5 producers with a single FIFO and a 16-column Cube sink."""

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
from pathlib import Path

import pypto.language as pl
import torch
from mtp_prefill import ROUTES, child_hashes, compile_forced
from pypto import ir
from pypto.runtime import RunConfig
from pypto.runtime import bench as timing

TRAIN = ((16, 16), (64, 16), (32, 64), (32, 128), (64, 64), (128, 32), (64, 144))
HOLDOUT = ((48, 16), (48, 48), (48, 128), (128, 128))
CONTRACTS = ("cast-bf16", "mul-bf16", "mul-fp16", "cast-fp16")
LENGTHS = (1, 16, 64)
SENTINEL = -1e20


def parse_case(case):
    producer, dtype, shape = case.split("-")
    rows, cols = map(int, shape.split("x"))
    if f"{producer}-{dtype}" not in CONTRACTS or rows <= 0 or cols <= 0:
        raise ValueError(f"Invalid case {case}")
    return producer, dtype, rows, cols


def program(case, extra=False):
    op, dtype, r, c = parse_case(case)
    dst = dtype.upper()
    src = "FP32" if op == "cast" else dst
    # Only two input tiles in GM, independent of trip count. Every epoch has a
    # separate output slice, so dropped, duplicated and overrun writes are visible.
    producer = (
        f'v = pl.cast(a, pl.{dst}, mode="rint", saturation_mode="off")'
        if op == "cast"
        else (
            f"s = pl.load(scale, [0,0], [1,{c}], target_memory=pl.Mem.Vec)\n"
            "                v = pl.col_expand_mul(a,s)"
        )
    )
    extra_adds = ("a = pl.add(a,a)\n                " * 8) if extra else ""
    source = f"""@pl.program
class Producer:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[{2 * r},{c}],pl.{src}], scale: pl.Tensor[[1,{c}],pl.{dst}],
             b: pl.Tensor[[{c},16],pl.{dst}], y: pl.InOut[pl.Tensor[[{65 * r},16],pl.FP32]],
             trips: pl.Scalar[pl.INDEX]):
        with pl.spmd(1, name_hint="producer_fifo"):
            block = pl.tile.get_block_idx()
            rhs = pl.load(b, [0,block*16], [{c},16], target_memory=pl.Mem.Mat)
            for e in pl.range(trips):
                a = pl.load(x, [(e%2)*{r},0], [{r},{c}], target_memory=pl.Mem.Vec)
                {extra_adds}{producer}
                m = pl.move(v, pl.Mem.Mat)
                pl.store(pl.matmul(m,rhs), [e*{r},0], y)
        return y
"""
    parsed = pl.parse(source)
    assert isinstance(parsed, ir.Program)
    return parsed


def routes(case, pilot):
    op, dt, _, c = parse_case(case)
    arms: list[str] = list(ROUTES[:2] if (op, dt) == ("cast", "fp16") else ROUTES)
    if c == 16:
        arms.append("direct")
    if pilot:
        arms.append("extra")
    return arms


def build(case, root, solver, pilot):
    op, dt, r, c = parse_case(case)
    for label in routes(case, pilot):
        dest = root / label
        route = ROUTES[0] if label == "extra" else label
        compile_forced(program(case, label == "extra"), dest, solver, route)
        pto = (dest / "ptoas/producer_fifo.pto").read_text()
        (push,) = [s for s in pto.splitlines() if "pto.tpush_to_aic(" in s]
        operand = push.split("pto.tpush_to_aic(")[1].split(" :")[0]
        reg = label.startswith("register")
        repacks = sum("pto.tmov ins(" in s and f"outs({operand} :" in s for s in pto.splitlines())
        native = "pto.tcvt " if op == "cast" else "pto.tcolexpandmul "
        if (native in pto) == reg or repacks != int(not reg and route != "direct"):
            raise ValueError(f"{case}/{label}: unexpected producer or repack")
        if ("compact=2" in push) != ("row-plus-one" in route) or ("slayout=none_box" in push) != (
            route == "direct"
        ):
            raise ValueError(f"{case}/{label}: unexpected FIFO layout")
        if reg:
            (vf,) = (dest / "vpto").rglob("*.pto")
            pitch = r + int("row-plus-one" in route)
            if f"arith.constant {pitch} : i16" not in vf.read_text() or not any(
                "func.call @" in s and f", {operand})" in s for s in pto.splitlines()
            ):
                raise ValueError(f"{case}/{label}: missing direct write")
        if pto.count("pto.tadd ") != (8 if label == "extra" else 0):
            raise ValueError(f"{case}/{label}: positive control instruction count changed")
        # Check the push and pop each occur inside the dynamic on-chip loop.
        for endpoint, operations in (
            ("aic", ("pto.tpop_from_aiv", "pto.tmatmul", "pto.tstore")),
            ("aiv", ("pto.tpush_to_aic(",)),
        ):
            function = pto.split(f"func.func @producer_fifo_{endpoint}(", 1)[1].split("func.func ", 1)[0]
            loop = function.split("  scf.for ", 1)[1].split("\n  }", 1)[0]
            if " to %arg" not in loop.splitlines()[0] or any(opname not in loop for opname in operations):
                raise ValueError(f"Missing repeated {endpoint} work on {case}/{label}")
        print(case, label, hashlib.sha256(pto.encode()).hexdigest(), flush=True)
    if (op, dt) == ("cast", "fp16"):
        # Record the actual backend rejection separately from timing.
        for route in ROUTES[2:]:
            try:
                compile_forced(program(case), root / ("probe-" + route), solver, route)
            except subprocess.CalledProcessError as exc:
                if "unavailable" not in exc.stderr:
                    raise
                print(case, route, "unavailable:", exc.stderr.split("unavailable")[0][-120:], flush=True)
            else:
                raise ValueError(f"{case}/{route} is now supported: extend the timing matrix")


def fixture(case, seed, extra):
    op, dt, r, c = parse_case(case)
    rng = torch.Generator().manual_seed(seed)
    dtype = torch.bfloat16 if dt == "bf16" else torch.float16
    # Cast inputs exercise rounding. Quantized products lie on a fine dyadic
    # lattice whose signed 16-column projections sum exactly in FP32.
    x = torch.randint(2048, 8192, (2 * r, c), generator=rng).float() / 4096
    x *= 2 * torch.randint(0, 2, x.shape, generator=rng) - 1
    if op != "cast":
        x = x.to(dtype)
    scale = (torch.randint(16, 33, (1, c), generator=rng).float() / 32).to(dtype)
    # All columns contribute, with distinct signed projection fingerprints.
    b = torch.randint(-2, 3, (c, 16), generator=rng).to(dtype)
    a = x.float() * (256 if extra else 1)
    v = (a if op == "cast" else a * scale.float()).to(dtype)
    golden = v.float() @ b.float()
    return [x, scale, b], golden.reshape(2, r, 16)


def output(golden):
    return torch.full((65 * golden.shape[1], 16), SENTINEL)


def check(out, golden, length):
    y = out.reshape(65, *golden.shape[1:])
    torch.testing.assert_close(y[:length], golden[torch.arange(length) % 2], rtol=0, atol=0)
    if not torch.all(y[length:] == SENTINEL):
        raise ValueError("Trip-count guard overwritten")


def verify(case, root, pilot, device, seed):
    for label in routes(case, pilot):
        inputs, golden = fixture(case, seed, label == "extra")
        compiled = ir.CompiledProgram.from_dir(root / label)
        for length in LENGTHS:
            y = output(golden)
            compiled(*inputs, y, length, config=RunConfig(platform="a5", device_id=device))
            check(y, golden, length)
            try:
                check(y, golden, length - 1)
            except (ValueError, AssertionError):
                pass
            else:
                raise ValueError("Trip-count negative control passed")
        print(case, label, seed, "correct", flush=True)


def audit(case, root, pilot):
    baseline = {}
    for label in [*routes(case, pilot), "repeat"]:
        hashes = child_hashes(root / (ROUTES[0] if label == "repeat" else label))
        if label == ROUTES[0]:
            baseline = hashes
        if hashes[0] != baseline[0]:
            raise ValueError(f"Cube binary differs from the baseline in {case}/{label}: {hashes}")
        if label == "repeat" and hashes != baseline:
            raise ValueError("A/A binary mismatch")
        print(json.dumps(dict(case=case, label=label, children=hashes)), flush=True)


def time_lengths(arm, inputs, golden, lengths, config, log):
    # One registration for all three lengths. Keep teardown inside the capture
    # so the asynchronous device-wall logger drains before samples are assigned.
    old_level = timing.current_level()
    timing.configure_log(timing._STRACE_LOG_LEVEL)
    try:
        with (
            timing._capture_fd_stderr(log),
            timing.ChipWorker(
                config,
                runtime=arm.runtime_name,
                enable_sdma=bool(arm.runtime_config.get("enable_sdma", False)),
            ) as worker,
        ):
            handle = worker.register(arm)
            for length in lengths:
                args = arm._prepare_benchmark_args([*inputs, output(golden), length])
                timing._dispatch_loop(handle, args, rounds=6, warmup=4, dispatch_config=config)
    finally:
        timing.configure_log(old_level)
    stats = timing._parse_stats_from_strace(
        log.read_text(errors="replace"), rounds=10 * len(lengths), warmup=0
    )
    values = stats.device_wall_us
    if len(values) != 10 * len(lengths) or any(not math.isfinite(x) or x <= 0 for x in values):
        raise RuntimeError(f"Incomplete device trace: {log}")
    return [values[i + 4 : i + 10] for i in range(0, len(values), 10)]


def measure(case, root, pilot, device, block):
    seed = (101, 4111)[(block // 2) % 2]
    order = [*routes(case, pilot), "repeat"]
    rng = random.Random(f"{case}/{seed}/{block // 2}")
    rng.shuffle(order)
    lengths = list(LENGTHS)
    rng.shuffle(lengths)
    if block % 2:
        order.reverse()
        lengths.reverse()
    for label in order:
        inputs, golden = fixture(case, seed, label == "extra")
        arm = ir.CompiledProgram.from_dir(root / (ROUTES[0] if label == "repeat" else label))
        log = root / f"trace-{block}-{label}.log"
        if log.exists():
            raise FileExistsError(f"Archive the previous block attempt before retrying: {log}")
        samples_by_length = time_lengths(
            arm, inputs, golden, lengths, RunConfig(platform="a5", device_id=device), log
        )
        for length, samples in zip(lengths, samples_by_length, strict=True):
            print(
                json.dumps(
                    dict(
                        case=case,
                        block=block,
                        seed=seed,
                        arm=label,
                        length=length,
                        device_us=samples,
                        median_us=statistics.median(samples),
                    )
                ),
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "build", "audit", "verify", "measure"))
    p.add_argument("--case")
    p.add_argument("--root", type=Path)
    p.add_argument("--solver", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--block", type=int)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    if args.action == "plan":
        for split, shapes in (("train", TRAIN), ("holdout", HOLDOUT)):
            for r, c in shapes:
                for contract in CONTRACTS:
                    print(split, f"{contract}-{r}x{c}")
        return
    if not args.case or not args.root:
        p.error("--case and --root are required")
    root = args.root / args.case
    if args.action == "build":
        if not args.solver:
            p.error("--solver is required")
        build(args.case, root, args.solver.resolve(), args.pilot)
    elif args.action == "audit":
        audit(args.case, root, args.pilot)
    elif args.action == "verify":
        for seed in (101, 4111):
            verify(args.case, root, args.pilot, args.device, seed)
    else:
        if args.block is None or args.block < 0:
            p.error("--block must be nonnegative")
        measure(args.case, root, args.pilot, args.device, args.block)


if __name__ == "__main__":
    main()
