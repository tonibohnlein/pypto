# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure compiled synthetic projection writebacks with identical inputs and repeated baseline."""

import argparse
import itertools
import json
import os
import statistics
from importlib import import_module
from pathlib import Path

import pypto.language as pl
import torch
from pypto import backend, ir, passes
from pypto.jit._artifact_manifest import BuildKind
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig, bench
from pypto.runtime._prebuilt import prepare_prebuilt

from tests.benchmarks.a5_fixpipe_store_cast import load_probe, require_host

TARGET = backend.BackendType.Ascend950
CASES = {
    "signed": (pl.INT8, torch.int8, 1.0),
    "unsigned": (pl.UINT8, torch.uint8, 1.0),
    "scaled": (pl.INT8, torch.int8, 0.25),
    "int32_signed": (pl.INT8, torch.int8, 1.0),
    "int32_unsigned": (pl.UINT8, torch.uint8, 1.0),
}
ORDERS = tuple(itertools.permutations(("off", "on", "repeat")))
WARM = 8
REPS = 60


def program(name: str) -> ir.Program:
    dtype, _, factor = CASES[name]
    scaled = factor != 1
    integer = name.startswith("int32")
    operand = pl.INT8 if integer else pl.BF16
    accumulator = pl.INT32 if integer else pl.FP32

    @pl.jit
    def projection(
        lhs: pl.Tensor[[32768, 64], operand],
        rhs: pl.Tensor[[64, 128], operand],
        out: pl.InOut[pl.Tensor[[32768, 128], dtype]],
    ):
        for block in pl.spmd(
            512, name_hint="projection_block", optimizations=[pl.cross_core_slot(slot_num=1)]
        ):
            row = block * 64
            acc = pl.matmul(lhs[row : row + 64, :], rhs, out_dtype=accumulator)
            if scaled:
                result = pl.mul(acc, factor)
                out[row : row + 64, :] = pl.cast(result, target_type=dtype, mode="rint")
            else:
                out[row : row + 64, :] = pl.cast(acc, target_type=dtype, mode="rint")
        return out

    return projection.specialize()


def build(root: Path) -> None:
    require_host()
    backend.set_backend_type(TARGET)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Use an empty directory, got {root}")
    rng = torch.Generator().manual_seed(47721)
    data = [
        torch.randint(-64, 65, shape, generator=rng).bfloat16() / 16 for shape in ((32768, 64), (64, 128))
    ]
    torch.save(data, root / "bf16.pt")
    # Dyadic inputs and K=64 keep every accumulation exact in FP32.
    torch.save(data[0].double() @ data[1].double(), root / "bf16-reference.pt")
    packed = [torch.randint(-4, 5, t.shape, generator=rng, dtype=torch.int8) for t in data]
    torch.save(packed, root / "i8.pt")
    torch.save(packed[0].double() @ packed[1].double(), root / "i8-reference.pt")
    for name in CASES:
        pg = program(name)
        for arm in ("off", "on"):
            path = root / name / arm
            with passes.PassContext(
                [], memory_planner=passes.MemoryPlanner.PYPTO, enable_fixpipe_store_cast=arm == "on"
            ):
                c = ir.compile(
                    pg,
                    backend_type=TARGET,
                    execution_mode=ExecutionMode.ONBOARD,
                    dump_passes=True,
                    output_dir=str(path),
                )
                prepare_prebuilt(c.output_dir, c.platform, BuildKind.SINGLE_CHIP)
            load_probe(path)
            text = "\n".join(p.read_text() for p in (path / "ptoas").glob("*.pto"))
            stores = [line for line in text.splitlines() if "pto.tstore " in line]
            assert len(stores) == 1 and ("loc=acc" in stores[0]) == (arm == "on"), (path, stores)
            assert ("pto.tcvt " in text) == (arm == "off")
            assert (": i64" in stores[0]) == (arm == "on")
            assert ("pto.tmuls " in text) == (name == "scaled" and arm == "off")
            print("Verified", path, flush=True)


def dispatch(root: Path) -> None:
    if os.environ.get("TASKQUEUE_INSIDE") != "1":
        raise RuntimeError("Use TaskQueue for device execution")
    config = RunConfig(
        backend_type=TARGET, execution_mode=ExecutionMode.ONBOARD, device_id=int(os.environ["TASK_DEVICE"])
    )
    inputs = {k: torch.load(root / f"{k}.pt", weights_only=True) for k in ("bf16", "i8")}
    bench.configure_log("timing")
    for name, (_, dtype, _) in CASES.items():
        x, w = inputs["i8" if name.startswith("int32") else "bf16"]
        pg = {a: load_probe(root / name / a) for a in ("off", "on")}
        outs = {a: torch.empty((32768, 128), dtype=dtype) for a in pg}
        with (
            bench._capture_fd_stderr(root / name / "trace.log"),
            ChipWorker(config, runtime=pg["off"].runtime_name) as worker,
        ):
            handles = {a: worker.register(c) for a, c in pg.items()}
            for order in ORDERS:
                for label in order:
                    arm = "off" if label == "repeat" else label
                    bench._dispatch_loop(
                        handles[arm], [x, w, outs[arm]], rounds=REPS, warmup=WARM, dispatch_config=config
                    )
        torch.save(outs, root / name / "outputs.pt")
        print("RAN", name, flush=True)


def check(root: Path) -> None:
    require_host()
    strace_timing = import_module("simpler_setup.tools.strace_timing")

    results = {}
    for name, (_, dtype, scale) in CASES.items():
        kind = "i8" if name.startswith("int32") else "bf16"
        ref = torch.load(root / f"{kind}-reference.pt", weights_only=True)
        out = torch.load(root / name / "outputs.pt", weights_only=True)
        lo, hi = torch.iinfo(dtype).min, torch.iinfo(dtype).max
        target = (ref * scale).round().clamp(lo, hi).to(dtype)
        vector = target if kind == "i8" else (ref * scale).half().float().round().clamp(lo, hi).to(dtype)
        assert torch.equal(out["off"], vector)
        assert torch.equal(out["on"], target)
        raw = (root / name / "trace.log").read_text().replace("[STRACE]", "\n[STRACE]")
        spans = strace_timing.parse_spans(raw.splitlines())
        inv = strace_timing.group_invocations(strace_timing.invocation_spans(spans))
        host = bench._span_names()["host"]
        vals = [bench._mirror_invocation(i) for i in inv if bench._is_dispatch_invocation(i, host)]
        n = WARM + REPS
        assert len(vals) == n * len(ORDERS) * 3, len(vals)
        result: dict[str, object] = {"corrected": int((target != vector).sum())}
        for metric in ("effective_us", "device_wall_us"):
            groups = {a: [] for a in ORDERS[0]}
            for i, arm in enumerate(itertools.chain.from_iterable(ORDERS)):
                block = vals[i * n + WARM : (i + 1) * n]
                times = [getattr(v, metric) for v in block]
                assert min(times) > 0
                groups[arm].append(statistics.median(times))
            medians = {a: statistics.median(t) for a, t in groups.items()}
            speedup = medians["off"] / medians["on"]
            result[metric] = dict(blocks=groups, medians=medians, speedup=speedup)
            print(name, metric, medians, speedup, result["corrected"])
        results[name] = result
    (root / "timing.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("build", "dispatch", "check"))
    p.add_argument("--device")
    a = p.parse_args()
    {"build": build, "dispatch": dispatch, "check": check}[a.stage](a.root)
