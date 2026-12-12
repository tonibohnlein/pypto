import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from cases import cases
from pypto.ir.compiled_program import CompiledProgram
from pypto.runtime import ChipWorker, RunConfig
from simpler.callable_identity import _chip_callable_bytes
from simpler.task_interface import ChipCallable

images = json.loads(Path("images.json").read_text())
families = {f: ["move"] for f in json.loads(Path("selected.json").read_text())}
cfg = RunConfig(platform="a2a3", device_id=int(os.environ["TASK_DEVICE"]))
mode = sys.argv[1]


def dispatch(rt, args, slot=None):
    if mode == "trace":
        with Path("trace-order.jsonl").open("a") as f:
            f.write(json.dumps(slot) + "\n")
    rt._impl.run(*args)


def fixture(family, seed):
    torch.manual_seed(seed)
    specs = cases[family][1]()
    values = {s.name: s.create_tensor() for s in specs}
    if seed == 29:
        # Preserve distribution and shape, change the activation fixture.
        for key in ("x", "attended", "x_hc", "embed_weight", "residual", "logits"):
            if key in values:
                values[key] = values[key].flip([-1]).contiguous()
    n = {"attnquant": 2, "quantx": 2, "route": 4, "markov": 2}.get(family, 1)
    args = list(values.values())
    saved = [t.clone() for t in args[-n:]]
    cases[family][2](values)
    expected = [t.clone() for t in args[-n:]]
    return args[:-n] + saved, expected


def run(family, variants, writer):  # noqa: PLR0912 - preserve the measured per-fixture validation paths
    arms = ["base", "repeat", *variants]
    programs = {}
    validation = []
    for arm in arms:
        key = family + "-" + ("base" if arm == "repeat" else arm)
        p = CompiledProgram.from_dir(key)
        artifact = p._artifact
        blob = Path(key, "frozen.chip").read_bytes()
        artifact._chip_callable = ChipCallable.from_bytes(blob)
        artifact._runtime_name = images[key]["runtime"]
        artifact._runtime_config = images[key]["config"]
        assert hashlib.sha256(_chip_callable_bytes(p.chip_callable)).hexdigest() == images[key]["sha256"]
        programs[arm] = p
    with ChipWorker(cfg, runtime=programs["base"].runtime_name) as rt:
        handles = {a: rt.register(p) for a, p in programs.items()}
        for seed in (17, 29):
            args, ref = fixture(family, seed)
            dev = [rt.alloc_tensor(t.shape, t.dtype, init=t) for t in args]
            prepared = {
                a: (h.cid, p._build_orch_args(*dev, worker=rt._impl)[0], p._build_call_config(cfg))
                for a in arms
                for h, p in [(handles[a], programs[a])]
            }
            first = []
            for arm in arms:
                for t, d in zip(args[-len(ref) :], dev[-len(ref) :]):
                    rt.copy_to(d.data_ptr, t.data_ptr(), t.nbytes)
                dispatch(rt, prepared[arm])
                for i, (expected, d) in enumerate(zip(ref, dev[-len(ref) :])):
                    actual = torch.empty_like(expected)
                    rt.copy_from(actual.data_ptr(), d.data_ptr, actual.nbytes)
                    tol = 0.001 if family == "mixes" else 1 / 128
                    mismatch = (
                        (~torch.isclose(actual, expected, rtol=tol, atol=1e-5 if family == "mixes" else 1e-4))
                        .sum()
                        .item()
                        if expected.is_floating_point()
                        else (actual != expected).sum().item()
                    )
                    exact = (actual != first[i]).sum().item() if arm != "base" else 0
                    if arm == "base":
                        first.append(actual)
                    error = (actual.to(torch.float64) - expected).abs().max().item()
                    validation.append([seed, arm, i, mismatch, actual.numel(), exact, error])
                    if actual.dtype == torch.int8 and family in ("attnquant", "quantx", "route"):
                        threshold = 0.999 if family == "quantx" else 0.95
                        step = (actual.int() - expected.int()).abs()
                        ok = step.max().item() <= 1 and (step == 0).float().mean().item() >= threshold
                    elif actual.is_floating_point():
                        ok = torch.allclose(actual, expected, rtol=1 / 128, atol=1e-4)
                    else:
                        ok = torch.equal(actual, expected)
                    if not ok or exact != 0:
                        Path(f"{family}-failed.json").write_text(json.dumps(validation))
                        print("validation failure", family, validation[-1], flush=True)
                        return
            if seed == 17:
                for d in dev:
                    rt.free_tensor(d)
        Path(f"{family}-validation.json").write_text(json.dumps(validation))
        print(family, "validated", flush=True)
        for _ in range(8):
            for a in arms:
                dispatch(rt, prepared[a])
        if mode in ("deps", "swim"):
            directory = Path("graph", family).resolve()
            directory.mkdir(exist_ok=True, parents=True)
            ccfg = programs["base"]._build_call_config(
                RunConfig(platform="a2a3", device_id=int(os.environ["TASK_DEVICE"]), enable_dep_gen=True),
                dfx_dir=directory,
            )
            cid, args, _ = prepared["base"]
            rt._impl.run(cid, args, ccfg)
            if mode == "deps":
                return
        if mode == "swim":
            capture = RunConfig(
                platform="a2a3", device_id=int(os.environ["TASK_DEVICE"]), enable_chip_swimlane=3
            )
            for block in range(16):
                for candidate in ["repeat", *variants]:
                    order = (
                        ["base", candidate, candidate, "base"]
                        if block % 2 == 0
                        else [candidate, "base", "base", candidate]
                    )
                    for pos, arm in enumerate(order):
                        directory = Path("captures", family, candidate, str(block), str(pos)).resolve()
                        directory.mkdir(parents=True, exist_ok=True)
                        ccfg = programs[arm]._build_call_config(capture, dfx_dir=directory)
                        cid, args, _ = prepared[arm]
                        rt._impl.run(cid, args, ccfg)
            return
        pairs = ["repeat", *variants]
        rng = random.Random(741)
        for block in range(24):
            rng.shuffle(pairs)
            for candidate in pairs:
                order = ["base", candidate, candidate, "base"]
                if block % 2:
                    order = [candidate, "base", "base", candidate]
                for pos, arm in enumerate(order):
                    for rep in range(8 if mode == "time" else 4):
                        if mode == "trace":
                            print("TRACE_SLOT", family, candidate, block, pos, arm, rep, flush=True)
                        start = time.perf_counter_ns()
                        dispatch(rt, prepared[arm], [family, candidate, block, pos, arm, rep])
                        us = (time.perf_counter_ns() - start) / 1000
                        writer.writerow([family, candidate, block, pos, arm, rep, us])
        print(family, "complete", flush=True)


with Path(f"{mode}.csv").open("w", buffering=1) as f:
    writer = csv.writer(f)
    writer.writerow(["family", "candidate", "block", "position", "arm", "rep", "us"])
    for family, variants in families.items():
        run(family, variants, writer)
