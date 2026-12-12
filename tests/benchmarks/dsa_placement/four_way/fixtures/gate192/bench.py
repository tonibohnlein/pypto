import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from cases import cases
from golden import ratio_allclose, ratio_reldiff
from pypto.ir.compiled_program import CompiledProgram
from pypto.runtime import ChipWorker, RunConfig
from rotation import measure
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
        for key in ("z", "x", "attended", "x_hc", "embed_weight", "residual", "logits", "x_int8"):
            if key in values:
                values[key] = values[key].flip([-1]).contiguous()
    n = {"attnquant": 2, "quantx": 2, "route": 4, "markov": 2, "dsproj": 4, "llproj": 4}.get(family, 1)
    args = list(values.values())
    saved = [t.clone() for t in args[-n:]]
    cases[family][2](values)
    expected = [t.clone() for t in args[-n:]]
    return args[:-n] + saved, expected


def run(family, variants, writer):  # noqa: PLR0912 - preserve the measured per-fixture validation paths
    arms = ["base", "stock", "forced", "local"]
    programs = {}
    validation = []
    for arm in arms:
        key = family + "-" + ("base" if os.environ.get("SAME_IMAGE") == "1" else arm)
        p = CompiledProgram.from_dir(key)
        artifact = p._artifact
        blob = Path(key, "frozen.chip").read_bytes()
        artifact._chip_callable = ChipCallable.from_bytes(blob)
        artifact._runtime_name = images[key]["runtime"]
        artifact._runtime_config = images[key]["config"]
        assert hashlib.sha256(_chip_callable_bytes(p.chip_callable)).hexdigest() == images[key]["sha256"]
        programs[arm] = p
    with ChipWorker(cfg, runtime=programs["base"].runtime_name) as rt:
        handles = {
            a: rt.register(p)
            for a, p in (
                list(programs.items())[int(os.environ["ROUND"]) :]
                + list(programs.items())[: int(os.environ["ROUND"])]
            )
        }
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
                for t, d in zip(args, dev):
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
                    if family == "gatebf":
                        ok, _ = ratio_allclose(atol=3e-3, rtol=3e-3, max_error_ratio=0.02)(
                            actual,
                            expected,
                            actual_outputs={},
                            expected_outputs={},
                            inputs={},
                            atol=0.003,
                            rtol=0.003,
                        )
                    elif family in ("dsproj", "llproj", "dense"):
                        if family == "dense":
                            cmp = ratio_reldiff(diff_thd=0.003, pct_thd=0.01)
                        elif i < 2:
                            cmp = ratio_allclose(atol=1e-4, rtol=1 / 128)
                        elif i == 2:
                            cmp = ratio_allclose(atol=1, rtol=0, max_error_ratio=0)
                        else:
                            cmp = ratio_allclose(atol=2.5e-5, rtol=5e-3)
                        ok, _ = cmp(
                            actual,
                            expected,
                            actual_outputs={},
                            expected_outputs={},
                            inputs={},
                            rtol=0.005,
                            atol=0.005,
                        )
                    elif actual.dtype == torch.int8 and family in ("attnquant", "quantx", "route"):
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

        measure(family, rt, programs, prepared, args, dev)


with Path(f"{mode}.csv").open("w", buffering=1) as f:
    writer = csv.writer(f)
    writer.writerow(["family", "candidate", "block", "position", "arm", "rep", "us"])
    for family, variants in families.items():
        run(family, variants, writer)
