# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Evaluate A5 store results offline and probe every byte rounding threshold."""

import argparse
import json
import math
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import torch

from tests.benchmarks import a5_fixpipe_quantization as probe

BOUNDARY_CASES = [
    case for case in probe.matrix() if case[0] == "f32" and case[2] == 1.0 and case[1] in ("f32", "i8", "u8")
]


def boundary_inputs() -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Produce each half-integer and its two adjacent FP32 values exactly from BF16."""
    whole = torch.arange(-256, 256, dtype=torch.float32).reshape(8, 64)
    mid = whole + 0.5
    down = torch.nextafter(mid, torch.full_like(mid, -torch.inf))
    up = torch.nextafter(mid, torch.full_like(mid, torch.inf))
    # The first two blocks sum to the midpoint. Each row group then adds its own residual.
    eye = torch.eye(8)
    common = torch.cat([eye, eye]).repeat(1, 2)
    left = torch.cat([common, torch.eye(16)], dim=1).bfloat16()
    data = []
    for a, b in ((down, up), (mid, whole)):
        right = torch.cat([whole, mid - whole, a - mid, b - mid]).bfloat16()
        assert torch.equal(left.double() @ right.double(), torch.cat([a, b]).double())
        data.append((left, right))
    return data


def build_boundaries(root: Path) -> None:
    probe.require_host()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Use an empty probe directory, got {root}")
    torch.save(boundary_inputs(), root / "f32.pt")
    for case in BOUNDARY_CASES:
        probe.build_one(root / probe.key(*case), *case)
    probe.verify(root, BOUNDARY_CASES)


def dispatch_boundaries(root: Path) -> None:
    probe.dispatch(root, BOUNDARY_CASES)


def check_boundaries(root: Path) -> None:
    probe.require_host()
    x = probe.load_output(root, "f32", "f32", 1.0, "capture")
    expected = torch.stack([a.double() @ b.double() for a, b in boundary_inputs()]).float()
    assert torch.equal(x, expected), "Matrix product did not preserve all FP32 thresholds"
    records = []
    for dest, low in (("i8", -128), ("u8", 0)):
        for arm in ("vec", "fix"):
            out = probe.load_output(root, "f32", dest, 1.0, arm)
            assert out.shape == x.shape
            for name, values, actual in zip(
                ("below", "above", "tie", "integer"), x.reshape(4, -1), out.reshape(4, -1), strict=True
            ):
                # Score all 255 transitions of this destination separately from the other lanes.
                start = 256 + low
                targets = [min(max(round(v), low), low + 255) for v in values.tolist()]
                diff = actual.int() != torch.tensor(targets)
                count = int(diff[start : start + 255].sum())
                records.append(
                    dict(
                        dst=dest,
                        arm=arm,
                        group=name,
                        boundary_errors=count,
                        other_errors=int(diff.sum()) - count,
                    )
                )
                print(records[-1])
    (root / "boundaries.json").write_text(json.dumps(records, indent=2) + "\n")


def binary_round(value: float, precision: int, emin: int, emax: int) -> float:
    """Round a finite exact dyadic to nearest, ties to even, including gradual underflow."""
    exponent = max(math.frexp(value)[1] - 1, emin)
    step = math.ldexp(1.0, exponent + 1 - precision)
    rounded = round(abs(value) / step) * step
    return math.copysign(math.inf if rounded >= 2.0 ** (emax + 1) else rounded, value)


def fp32(value: float) -> float:
    return binary_round(value, 24, -126, 127)


def hf8_value(word: int) -> float:
    """Decode the sign, exponent prefix and remaining fraction (PTO-ISA cpu/Hifloat8.hpp)."""
    if word == 0x80:
        return math.nan
    if word >= 128:
        return -hf8_value(word - 128)
    if word < 8:
        return 0.0 if word == 0 else 2.0 ** (word - 23)
    if word == 0x6F:
        return math.inf
    prefix = word >> 5
    if prefix == 0:
        return (1 + (word & 7) / 8) * (1.0 if word < 16 else 2.0 if word < 24 else 0.5)
    bits = 4 - prefix
    fraction = (word % (1 << bits)) / (1 << bits)
    exponent = (1 << prefix) + ((word & 15) >> bits)
    return math.ldexp(1 + fraction, -exponent if word & 16 else exponent)


HF8_LEVELS = sorted(hf8_value(word) for word in range(256) if math.isfinite(hf8_value(word)))


def targets(value: float, dest: str) -> tuple[float, ...]:
    if dest in ("i8", "u8"):
        low = -128 if dest == "i8" else 0
        return (min(max(round(value), low), low + 255),)
    if dest == "hf8":
        # Nearest representable value. Accept either equally near neighbor for HF8.
        i = bisect_left(HF8_LEVELS, value)
        if i == 0:
            return (HF8_LEVELS[0],)
        a, b = HF8_LEVELS[i - 1 : i + 1]
        mid = (a + b) / 2
        return (a, b) if value == mid else (a,) if value < mid else (b,)
    params = {"f16": (11, -14, 15), "bf16": (8, -126, 127), "f32": (24, -126, 127), "e4m3": (4, -6, 8)}
    return (binary_round(value, *params[dest]),)


def outcome(v: float, f: float, reference: tuple[float, ...]) -> str:
    if v in reference:
        return "both" if f in reference else "vector"
    return "fixpipe" if f in reference else "neither"


def score(root: Path) -> None:
    """Compare captured stores with requested FP32 operations and with single rounding."""
    probe.require_host()
    results = []
    captures = {s: probe.load_output(root, s, s, 1.0, "capture") for s in probe.CASES}
    for src, dst, scale, arm in probe.matrix():
        if arm != "vec":
            continue
        acc = captures[src]
        vec = probe.load_output(root, src, dst, scale, "vec")
        fix = probe.load_output(root, src, dst, scale, "fix")
        assert acc.shape == vec.shape == fix.shape
        words = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[vec.element_size()]
        differences = vec.view(words) != fix.view(words)
        staged: Counter[str] = Counter()
        direct: Counter[str] = Counter()
        disagreements: Counter[str] = Counter()
        skipped: Counter[str] = Counter()
        examples = {}
        factor = fp32(scale)
        for x, v, f, diff in zip(*(a.flatten().tolist() for a in (acc, vec, fix, differences)), strict=True):
            if not math.isfinite(x):
                skipped["nonfinite_input"] += 1
                continue
            # FP32 x FP32 requires at most 48 significant bits. Binary64 stores it exactly.
            # The scaled INT32 source program explicitly converts to FP32 before multiplication.
            product = x if scale == 1.0 else fp32(x) * factor
            intermediate = product if scale == 1.0 else fp32(product)
            if (dst == "hf8" and abs(product) > 32768) or (dst == "e4m3" and abs(product) > 448):
                skipped["fp8_overflow"] += 1
                continue
            if dst == "hf8":
                v, f = hf8_value(v), hf8_value(f)
            ref = targets(intermediate, dst)
            result = outcome(v, f, ref)
            staged[result] += 1
            direct[outcome(v, f, targets(product, dst))] += 1
            if diff:
                disagreements[result] += 1
            if result != "both" and result not in examples:
                examples[result] = dict(acc=x, vector=str(v), fixpipe=str(f), reference=str(ref[0]))
        results.append(
            dict(
                src=src,
                dst=dst,
                scale=scale,
                total=acc.numel(),
                staged=staged,
                direct=direct,
                disagreements=disagreements,
                skipped=skipped,
                examples=examples,
                unscored_differences=int(differences.sum()) - sum(disagreements.values()),
            )
        )
        print(src, dst, scale, dict(staged), dict(skipped))
    (root / "accuracy.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def folded_cases() -> list[probe.Case]:
    cases: list[probe.Case] = []
    for src in ("f32", "i32"):
        cases.append((src, src, 1.0, "capture"))
        scales = (1.0, 0.25, -0.5, 2.0, 2**-10) if src == "f32" else (1.0,)
        for dst in ("i8", "u8"):
            for scale in scales:
                for arm in ("vec", "fold", "fix"):
                    cases.append((src, dst, scale, arm))
    return cases


def build_folded(root: Path) -> None:
    """Compare the compiler rewrite, the same program without it and an explicit store."""
    probe.require_host()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Use an empty probe directory, got {root}")
    torch.save(probe.inputs("f32") + boundary_inputs(), root / "f32.pt")
    torch.save(probe.inputs("i32"), root / "i32.pt")
    cases = folded_cases()
    for case in cases:
        probe.build_one(root / probe.key(*case), *case)
    probe.verify(root, cases)


def check_folded(root: Path) -> None:
    probe.require_host()
    records = []
    captures = {src: probe.load_output(root, src, src, 1.0, "capture") for src in ("f32", "i32")}
    expected = torch.stack([a.double() @ b.double() for a, b in boundary_inputs()]).float()
    assert torch.equal(captures["f32"][-2:], expected)
    for src, dst, scale, arm in folded_cases():
        if arm != "fold":
            continue
        acc = captures[src]
        vec = probe.load_output(root, src, dst, scale, "vec")
        folded = probe.load_output(root, src, dst, scale, arm)
        explicit = probe.load_output(root, src, dst, scale, "fix")
        assert torch.equal(folded, explicit)
        valid = acc.isfinite()
        ref = torch.tensor([targets(v * scale, dst)[0] for v in acc[valid].tolist()])
        assert torch.equal(folded[valid], ref), (src, dst, scale)
        records.append(
            dict(src=src, dst=dst, scale=scale, count=ref.numel(), corrected=int((vec[valid] != ref).sum()))
        )
        print(records[-1])
    (root / "folded.json").write_text(json.dumps(records, indent=2) + "\n")


def main() -> None:
    stages = {
        "score": score,
        "fold-build": build_folded,
        "fold-dispatch": lambda root: probe.dispatch(root, folded_cases()),
        "fold-check": check_folded,
        "build": build_boundaries,
        "dispatch": dispatch_boundaries,
        "check": check_boundaries,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--device", help=argparse.SUPPRESS)
    args = parser.parse_args()
    stages[args.stage](args.root)


if __name__ == "__main__":
    main()
