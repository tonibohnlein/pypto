# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare row quantization with precomputed scales and identical captured matrix values."""

import argparse
import json
import os
from fractions import Fraction
from pathlib import Path

import pypto.language as pl
import torch
from pypto import backend, ir, passes

from tests.benchmarks import a5_fixpipe_quantization as q

MAXIMA = (127, 3, 15, 19)
ARMS = ("chain", "quant", "direct")


def row_program(arm: str) -> ir.Program:
    chain = arm == "chain"
    quant = arm == "quant"

    @pl.jit
    def row_kernel(
        x: pl.Tensor[[16, 64], pl.FP32],
        s: pl.Tensor[[16, 1], pl.FP32],
        y: pl.Out[pl.Tensor[[16, 64], pl.INT8]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            data = pl.tile.load(x, [0, 0], [16, 64])
            scale = pl.tile.load(s, [0, 0], [16, 1])
            if quant:
                result = pl.tile.quant(data, scale)
            else:
                scaled = pl.tile.row_expand_mul(data, scale)
                if chain:
                    rounded = pl.tile.cast(scaled, target_type=pl.INT32, mode="rint")
                    mid = pl.tile.cast(rounded, target_type=pl.FP16, mode="round")
                    result = pl.tile.cast(mid, target_type=pl.INT8, mode="trunc")
                else:
                    result = pl.tile.cast(scaled, target_type=pl.INT8, mode="rint")
            pl.tile.store(result, [0, 0], y)
        return y

    return row_kernel.specialize()


def scale(m: int) -> float:
    return torch.tensor(127 / m, dtype=torch.float32).item()


def fixtures(root: Path) -> None:
    q.require_host()
    rng = torch.Generator().manual_seed(4889)
    data = []
    for m in MAXIMA:
        cut = (torch.arange(-127, 127, dtype=torch.float64) + 0.5) * m / 127
        v = cut.float()
        edge = torch.cat(
            (
                v,
                torch.nextafter(v, torch.full_like(v, -torch.inf)),
                torch.nextafter(v, torch.full_like(v, torch.inf)),
            )
        )
        samples = [
            ("boundary", p.reshape(8, 62))
            for p in torch.cat((edge, torch.zeros(992 - edge.numel()))).chunk(2)
        ]
        samples += [("random", ((2 * torch.rand((8, 62), generator=rng) - 1) * m)) for _ in range(3)]
        for index, (kind, body) in enumerate(samples):
            if kind == "boundary" and index == 1:
                body.flatten()[-230:] = torch.linspace(-m, m, 230)
            x = torch.cat([torch.full((8, 1), float(m)), torch.full((8, 1), m / 2), body], dim=1)
            # A 4-term BF16 expansion makes the matrix product recover the input FP32 values.
            a = torch.eye(8).repeat_interleave(4, 1).bfloat16()
            a = torch.cat((a, -a))
            parts = []
            e = x.clone()
            for _ in range(4):
                hi = e.bfloat16()
                parts.append(hi)
                e -= hi.float()
            b = torch.stack(parts, dim=1).reshape(32, 64)
            x = torch.cat((x, -x))
            assert torch.equal(x.double(), a.double() @ b.double())
            data.append((m, kind, x, torch.full((16, 1), scale(m)), a, b))
    torch.save(data, root / "inputs.pt")

    batches = []
    for i in range(12):
        gen = torch.Generator().manual_seed(512 + i)
        m = torch.rand((16, 1), generator=gen) * 2 ** (i - 4) + 0.001
        x = (torch.rand((16, 64), generator=gen) * 2 - 1) * m
        x[:, 0:1] = m
        x[:, 1:2] = m / 2
        x[:, 2:3] = -m / 2
        s = (127.0 / m.double()).float()
        batches.append((x, s))
    torch.save(batches, root / "mixed.pt")


def build(root: Path, mode: q.ExecutionMode) -> None:
    """Prepare all binaries before any queue reservation."""
    q.require_host()
    backend.set_backend_type(q.TARGET)
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Choose an empty output directory, got {root}")
    for arm in [*ARMS, "acc", *(f"fix{m}" for m in MAXIMA)]:
        if arm == "acc":
            pg = q.program("f32", "f32", 1.0, "capture")
        elif arm.startswith("fix"):
            pg = q.program("f32", "i8", scale(int(arm[3:])), "fix")
        else:
            pg = row_program(arm)
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
            compiled = ir.compile(
                pg, backend_type=q.TARGET, execution_mode=mode, dump_passes=True, output_dir=str(root / arm)
            )
            q.prepare_prebuilt(compiled.output_dir, compiled.platform, q.BuildKind.SINGLE_CHIP)
        assert q.load_probe(root / arm).chip_callable is not None


def dispatch(root: Path, mode: q.ExecutionMode, *, mixed: bool) -> None:
    """Run prebuilt kernels only. Physical runs use the queue-assigned device."""
    if mode == q.ExecutionMode.ONBOARD:
        if os.environ.get("TASKQUEUE_INSIDE") != "1":
            raise RuntimeError("Dispatch only through TaskQueue")
        device_id = int(os.environ["TASK_DEVICE"])
        folder = root / "device"
        platform = "a5"
    else:
        q.require_host()
        device_id = 0
        folder = root / "sim"
        platform = "a5sim"
    config = q.RunConfig(backend_type=q.TARGET, execution_mode=mode, device_id=device_id)
    labels = list(ARMS) if mixed else [*ARMS, "acc", *(f"fix{m}" for m in MAXIMA)]
    binaries = {p: q.load_probe(folder / p) for p in labels}
    if any(probe.platform != platform for probe in binaries.values()):
        raise ValueError(f"Expected only {platform} binaries in {folder}")
    data = torch.load(root / ("mixed.pt" if mixed else "inputs.pt"), weights_only=True)
    outputs = []
    with q.ChipWorker(config, runtime=binaries["quant"].runtime_name) as worker:
        for batch in data:
            obs = {arm: torch.full((16, 64), -128, dtype=torch.int8) for arm in ARMS}
            if mixed:
                x, s = batch
            else:
                m, _, x, s, a, b = batch
                obs["fix"] = torch.full((48, 64), -128, dtype=torch.int8)
                obs["acc"] = torch.full((48, 64), -128, dtype=torch.float32)
                worker.run(binaries["acc"], a, b, obs["acc"])
                worker.run(binaries[f"fix{m}"], a, b, obs["fix"])
            for arm in ARMS:
                worker.run(binaries[arm], x, s, obs[arm])
            outputs.append(obs)
    if mixed:
        for arm in ARMS:
            torch.save(torch.stack([o[arm] for o in outputs]), folder / f"{arm}.pt")
    else:
        torch.save(outputs, folder / "observations.pt")


def exact_row(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Round 127x/m exactly for finite FP32, using zero for all-zero rows."""
    assert x.dtype == m.dtype == torch.float32
    assert torch.isfinite(m).all() and (x.abs() <= m).all()

    def split(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = z.abs().contiguous().view(torch.int32).long()
        exponent = w >> 23
        significand = (w & 0x7FFFFF) | ((exponent > 0).long() << 23)
        return exponent.clamp_min(1), significand

    e, u = split(x)
    f, v = split(m)
    gap = f - e
    num = torch.where(gap > 8, 0, 254 * u)
    den = (v << gap.clamp_max(8)).clamp_min(1)
    assert num.max() < 2**32 and den.max() < 2**32
    # The ratio is doubled. An odd quotient with no remainder marks a tie.
    twice = num // den
    lo = twice >> 1
    up = (twice & 1) & (((num % den) > 0).long() | (lo & 1))
    return torch.where(x < 0, -lo - up, lo + up)


def oracle(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [
            round(Fraction(float(z)) * 127 / Fraction(float(mv))) if mv else 0
            for z, mv in zip(x.reshape(-1).tolist(), m.expand_as(x).reshape(-1).tolist(), strict=True)
        ]
    ).reshape_as(x)


def verify_reference() -> None:
    gen = torch.Generator().manual_seed(1973)
    m = torch.randint(0, 0x7F800000, (2048, 1), dtype=torch.int32, generator=gen).view(torch.float32)
    m[:6, 0] = torch.tensor([0, 1, 2, 0x7FFFFF, 0x800000, 0x7F7FFFFF], dtype=torch.int32).view(torch.float32)
    x = (torch.rand((len(m), 64), generator=gen) * 2 - 1) * m
    x[:, 0:4] = torch.cat([m, -m, m / 2, -m / 2], dim=1)
    assert torch.equal(exact_row(x, m), oracle(x, m))
    print("Verified exact rational reference", x.numel())


def analyze(root: Path, folder: Path) -> None:
    q.require_host()
    stats = {}
    for group in ("mixed", "uniform"):
        if group == "mixed":
            batches = torch.load(root / "mixed.pt", weights_only=True)
            outs = {
                p: torch.load(folder / f"{p}.pt", weights_only=True) for p in ("chain", "quant", "direct")
            }
        else:
            batches = [(x, s) for m, _, x, s, *_ in torch.load(root / "inputs.pt", weights_only=True)]
            obs = torch.load(folder / "observations.pt", weights_only=True)
            assert all(torch.equal(y["acc"][16:32], x) for (x, s), y in zip(batches, obs, strict=True))
            for y in obs:
                for p in ("acc", "fix"):
                    assert (y[p][:16] == -128).all() and (y[p][32:] == -128).all()
            outs = {
                p: torch.stack([y[p] if p != "fix" else y[p][16:32] for y in obs])
                for p in ("chain", "quant", "direct", "fix")
            }
        assert all((z != -128).all() for z in outs.values())
        x, s = map(torch.stack, zip(*batches))
        m = x.abs().amax(-1, keepdim=True)
        ref = exact_row(x, m)
        assert torch.equal(ref, oracle(x, m))
        prod = x * s
        fp = prod.round()
        supplied = (x.double() * s.double()).round()
        modeled = (x * (s.view(torch.int32) & -8192).view(torch.float32)).round()
        outputs = {**outs, "FP32": fp, "modeled FIXPIPE": modeled, "exact": ref}
        stats[group] = {}
        for p, z in outputs.items():
            info = dict(
                n=z.numel(),
                vs_fp32=int((z != fp).sum()),
                vs_exact=int((z != ref).sum()),
                vs_supplied=int((z != supplied).sum()),
                vs_fix_model=int((z != modeled).sum()),
                max_error=int((z - ref).abs().max()),
            )
            stats[group][p] = info
            print(group, p, *info.values())
        assert torch.equal(outs["chain"], fp) and torch.equal(outs["quant"], fp)
        # The guard assumes correctly rounded FP32 division and multiplication.
        guard = ((prod.abs() - prod.abs().floor()) - 0.5).abs() <= 2.0**-15
        assert torch.equal(torch.where(guard, ref, fp), ref)
        stats[group]["guard_count"] = int(guard.sum())
        if group == "uniform":
            for idx in (0, 5, 10, 15):
                print("half", float(x[idx, 0, 1]), {p: int(z[idx, 0, 1]) for p, z in outputs.items()})
    (folder / "exact.json").write_text(json.dumps(stats, indent=2))


def check_saved_scales(root: Path, d: Path) -> None:
    q.require_host()
    load_output = q.load_output
    x = load_output(d, "f32", "f32", 1.0, "capture")
    hardware = {}
    for factor in (1.0, 0.3, 0.25, 0.75, -0.5):
        y = load_output(d, "f32", "i8", factor, "fix")
        f = torch.tensor(factor)
        kept = (f.view(torch.int32) & -8192).view(torch.float32)
        ok = torch.isfinite(x)

        def calc(s):
            return (x * s).round().clamp(-128, 127).to(torch.int8)

        hardware[factor] = dict(
            factor=float(kept),
            n=int(ok.sum()),
            fp32=int(((calc(f) != y) & ok).sum()),
            model=int(((calc(kept) != y) & ok).sum()),
        )
        assert hardware[factor]["model"] == 0
    (root / "hardware-check.json").write_text(json.dumps(hardware, indent=2))


def compare_orders(root: Path) -> None:
    data = [(x, s) for m, _, x, s, *_ in torch.load(root / "inputs.pt", weights_only=True)] + torch.load(
        root / "mixed.pt", weights_only=True
    )
    x, s = map(torch.stack, zip(*data))
    m = x.abs().amax(-1, keepdim=True)
    ref = exact_row(x, m)
    stats = {}
    for label, t in [
        ("scale first", x * s),
        ("normalize first", (x / m) * 127),
        ("multiply first", (x * 127) / m),
        ("inverse first", x * ((1.0 / m) * 127)),
    ]:
        stats[label] = int((ref != t.round()).sum())
    print(stats)
    (root / "ordering.json").write_text(json.dumps(stats, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "action", choices=["prepare", "simulate", "build", "dispatch", "dispatch-mixed", "check", "check-sim"]
    )
    parser.add_argument("--captures", type=Path, help="Optional earlier full matrix probe directory")
    parser.add_argument("--device", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root
    if args.action in ("dispatch", "dispatch-mixed"):
        dispatch(root, q.ExecutionMode.ONBOARD, mixed=args.action == "dispatch-mixed")
        return
    q.require_host()
    if args.action == "prepare":
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError(f"Choose an empty probe directory, got {root}")
        fixtures(root)
        verify_reference()
        compare_orders(root)
        if args.captures:
            check_saved_scales(root, args.captures)
    elif args.action == "build":
        build(root / "device", q.ExecutionMode.ONBOARD)
    elif args.action == "simulate":
        build(root / "sim", q.ExecutionMode.SIM)
        for mixed in (True, False):
            dispatch(root, q.ExecutionMode.SIM, mixed=mixed)
        analyze(root, root / "sim")
    else:
        analyze(root, root / ("sim" if args.action == "check-sim" else "device"))


if __name__ == "__main__":
    main()
