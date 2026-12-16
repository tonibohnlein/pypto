# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare the ordinary A5 cast path with explicit FIXPIPE scaling on identical accumulators."""

import argparse
import json
import os
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import pypto.language as pl
import torch
from pypto import backend, ir, passes
from pypto.jit._artifact_manifest import BuildKind
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig
from pypto.runtime._prebuilt import prepare_prebuilt

from tests.benchmarks.a5_fixpipe_store_cast import load_probe, require_host

TARGET = backend.BackendType.Ascend950
TYPES = {
    "i8": (pl.INT8, torch.int8),
    "u8": (pl.UINT8, torch.uint8),
    "f16": (pl.FP16, torch.float16),
    "bf16": (pl.BF16, torch.bfloat16),
    "e4m3": (pl.FP8E4M3FN, torch.float8_e4m3fn),
    # Torch has no matching HF8 dtype. Preserve the raw bytes.
    "hf8": (pl.HF8, torch.uint8),
    "f32": (pl.FP32, torch.float32),
    "i32": (pl.INT32, torch.int32),
}


def program(source: str, dest: str, scale: float, arm: str) -> ir.Program:
    input_type = pl.BF16 if source == "f32" else pl.INT8
    out_type = TYPES[dest][0]
    # The fold arm uses exactly the Vector source with the compiler option enabled.
    direct = arm == "fix"
    capture = arm == "capture"
    scaled = scale != 1.0
    int_product = source == "i32"
    plain = dest == "f32"

    @pl.jit
    def project(
        lhs: pl.Tensor[[16, 32], input_type],
        rhs: pl.Tensor[[32, 64], input_type],
        out: pl.InOut[pl.Tensor[[48, 64], out_type]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            a = pl.tile.load(lhs, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
            b = pl.tile.load(rhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(a, b)
            if capture:
                pl.tile.store(acc, [16, 0], out)
            elif direct:
                pl.tile.store(acc, [16, 0], out, pre_quant=scale)
            elif scaled:
                if int_product:
                    widened = pl.tile.cast(acc, target_type=pl.FP32, mode="rint")
                    product = pl.tile.muls(widened, scale)
                else:
                    product = pl.tile.muls(acc, scale)
                if plain:
                    pl.tile.store(product, [16, 0], out)
                else:
                    value = pl.tile.cast(product, target_type=out_type, mode="rint")
                    pl.tile.store(value, [16, 0], out)
            else:
                value = pl.tile.cast(acc, target_type=out_type, mode="rint")
                pl.tile.store(value, [16, 0], out)
        return out

    return project.specialize()


def build_one(path: Path, source: str, dest: str, scale: float, arm: str) -> None:
    require_host()
    path.mkdir(parents=True, exist_ok=False)
    backend.set_backend_type(TARGET)
    with passes.PassContext(
        [], memory_planner=passes.MemoryPlanner.PYPTO, enable_fixpipe_store_cast=arm == "fold"
    ):
        compiled = ir.compile(
            program(source, dest, scale, arm),
            backend_type=TARGET,
            execution_mode=ExecutionMode.ONBOARD,
            dump_passes=True,
            output_dir=str(path),
        )
        assert isinstance(compiled, ir.CompiledProgram)
        prepare_prebuilt(compiled.output_dir, compiled.platform, BuildKind.SINGLE_CHIP)


# DeepSeek index weights include 1 / sqrt(128 * 64).
INDEX_SCALE = 0.011048543456039806
INTEGER_SCALES = (1.0, 0.25, 2**-10)
FLOAT_SCALES = (0.25, 0.3, 0.75, -0.5)
CASES = {
    "f32": {
        "i8": (1.0, *FLOAT_SCALES),
        "u8": (1.0, 0.25),
        "bf16": FLOAT_SCALES,
        "f16": (*FLOAT_SCALES, INDEX_SCALE),
        "f32": (*FLOAT_SCALES, INDEX_SCALE),
        "e4m3": (1.0, 0.25),
        "hf8": (1.0, 0.25),
    },
    "i32": {
        "i8": INTEGER_SCALES,
        "u8": INTEGER_SCALES,
        "bf16": (1.0, 0.25),
        "f16": (1.0, 0.25),
    },
}


Case = tuple[str, str, float, str]


def matrix() -> Iterator[Case]:
    for src, outputs in CASES.items():
        yield src, src, 1.0, "capture"
        for dst, scales in outputs.items():
            for scale in scales:
                for arm in ("vec", "fix"):
                    yield src, dst, scale, arm


def key(src: str, dst: str, scale: float, arm: str) -> str:
    return f"{src}-{dst}-{scale}-{arm}"


def inputs(src: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Construct ordinary, boundary and exceptional values without involving a device."""
    rng = torch.Generator().manual_seed(417)
    if src == "i32":
        x = torch.randint(-8, 9, (16, 32), generator=rng, dtype=torch.int8)
        w = torch.randint(-8, 9, (32, 64), generator=rng, dtype=torch.int8)
        a = torch.tensor([1, -1, 2, -2, 3, 4, 8, -8, 16, 32, 64, -64, 96, -96, 127, -128], dtype=torch.int8)
        b = torch.arange(-32, 32, dtype=torch.int8)
        b[:5] = torch.tensor([-128, -127, 127, 126, 96], dtype=torch.int8)
        return [(x, w), (a[:, None].repeat(1, 32), b[None, :].repeat(32, 1))]
    x = torch.cat([torch.eye(16)] * 2, dim=1).bfloat16()
    # Split each FP32 pattern between two BF16 products to expose double rounding.
    values = [0.0, -0.0, 1.0, 5.0, -5.0, 15.0, -15.0, 25.0, 35.0, 65.0, 0.5 + 2**-13, -(0.5 + 2**-13)]
    for center in (
        0.5,
        1.5,
        2.5,
        3.5,
        7.5,
        63.5,
        126.5,
        127.5,
        128.5,
        254.5,
        255.5,
        448.0,
        464.0,
        65504.0,
        65520.0,
        65536.0,
        262144.0,
        2**-10,
        2**-24,
        2**-25,
        2**-126,
        2**-133,
        1 + 2**-8,
        1 + 2**-11,
    ):
        for delta in (0.0, 2**-15, -(2**-15)):
            values.extend([center * (1 + delta), -center * (1 + delta)])
    values.extend([float(2**k) for k in range(-125, 128)])
    values.extend((torch.randint(-(2**19), 2**19, (1024,), generator=rng) / 2048).tolist())
    words = torch.tensor(values[:1024]).reshape(16, 64)
    high = words.bfloat16()
    rhs = torch.cat([high, (words - high.float()).bfloat16()])
    ordinary = (
        torch.randint(-127, 128, (16, 32), generator=rng).bfloat16() / 8,
        torch.randint(-127, 128, (32, 64), generator=rng).bfloat16() / 8,
    )
    # Use a dense positive lhs for nonfinite columns, avoiding zero times infinity.
    extreme = torch.zeros((32, 64), dtype=torch.bfloat16)
    extreme[0, :] = torch.tensor(
        [
            float("nan"),
            float("inf"),
            -float("inf"),
            torch.finfo(torch.bfloat16).max,
            -torch.finfo(torch.bfloat16).max,
            0.0,
            -0.0,
            1.0,
        ]
        * 8,
        dtype=torch.bfloat16,
    )
    return [(x, rhs), ordinary, (torch.ones_like(x), extreme)]


def freeze(root: Path) -> None:
    require_host()
    for src in CASES:
        data = inputs(src)
        torch.save(data, root / f"{src}.pt")
        reference = torch.stack([a.double() @ b.double() for a, b in data])
        torch.save(reference, root / f"{src}-reference.pt")


def build(root: Path) -> None:
    require_host()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Use an empty probe directory, got {root}")
    freeze(root)
    for case in matrix():
        build_one(root / key(*case), *case)
    verify(root)


def verify(root: Path, cases: list[Case] | None = None) -> None:
    require_host()
    if cases is None:
        cases = list(matrix())
    for case in cases:
        path = root / key(*case)
        compiled = load_probe(path)
        assert compiled.runtime_name and compiled.chip_callable is not None
        text = "\n".join(f.read_text() for f in (path / "ptoas").glob("*.pto"))
        stores = [line for line in text.splitlines() if "pto.tstore " in line]
        assert len(stores) == 1 and ("loc=acc" in stores[0]) == (case[-1] != "vec"), case
        if case[-1] == "fold":
            assert not any(op in text for op in ("pto.tcvt ", "pto.tmuls ", "pto.tpush_to_aiv")), case
        assert (": i64" in stores[0]) == (case[-1] in ("fix", "fold")), case
    print("Prepared", len(cases), "binaries")


def dispatch(root: Path, cases: list[Case] | None = None) -> None:
    if os.environ.get("TASKQUEUE_INSIDE") != "1":
        raise RuntimeError("Dispatch only through TaskQueue")
    config = RunConfig(
        backend_type=TARGET, execution_mode=ExecutionMode.ONBOARD, device_id=int(os.environ["TASK_DEVICE"])
    )
    if cases is None:
        cases = list(matrix())
    sources = {case[0] for case in cases}
    data = {s: torch.load(root / f"{s}.pt", weights_only=True) for s in sources}
    # Runtime registrations persist until the worker closes, with 64 slots per worker.
    remaining = iter(cases)
    while batch := list(islice(remaining, 64)):
        first = load_probe(root / key(*batch[0]))
        with ChipWorker(config, runtime=first.runtime_name) as worker:
            for case in batch:
                src, dst, _, _ = case
                label = key(*case)
                compiled = load_probe(root / label)
                out = torch.empty((len(data[src]), 48, 64), dtype=TYPES[dst][1])
                out.view(torch.uint8).fill_(0x55)
                for (x, w), y in zip(data[src], out, strict=True):
                    worker.run(compiled, x, w, y)
                torch.save(out.view(torch.uint8), root / label / "words.pt")
                print("RAN", label, flush=True)


def load_output(root: Path, src: str, dst: str, scale: float, arm: str) -> torch.Tensor:
    label = key(src, dst, scale, arm)
    words = torch.load(root / label / "words.pt", weights_only=True)
    assert words.dtype == torch.uint8 and words.ndim == 3, label
    output = words.view(TYPES[dst][1])
    assert output.shape[1:] == (48, 64), label
    assert torch.all(words[:, :16] == 0x55) and torch.all(words[:, 32:] == 0x55), label
    assert not (words[:, 16:32] == 0x55).flatten(1).all(dim=1).any(), label
    return output[:, 16:32].contiguous()


def check(root: Path) -> None:
    require_host()
    # Record counterexamples as data. A mismatch is a valid measurement.
    records = []
    captures = {}
    for src in CASES:
        observed = load_output(root, src, src, 1.0, "capture")
        ideal = torch.load(root / f"{src}-reference.pt", weights_only=True).to(observed.dtype)
        assert observed.shape == ideal.shape, src
        different = ~((observed == ideal) | (observed.isnan() & ideal.isnan()))
        print("producer deviations", src, int(different.sum()), "of", ideal.numel())
        captures[src] = observed
    for src, dst, scale, arm in matrix():
        if arm != "vec":
            continue
        x = captures[src]
        a = load_output(root, src, dst, scale, "vec")
        b = load_output(root, src, dst, scale, "fix")
        assert a.shape == b.shape == x.shape
        # Compare storage bits, including signed zero and NaN payloads.
        bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[a.element_size()]
        diff = a.view(bits) != b.view(bits)
        finite = diff & x.isfinite()
        entry: dict[str, object] = dict(
            src=src,
            dst=dst,
            scale=scale,
            total=x.numel(),
            different=int(diff.sum()),
            finite=int(finite.sum()),
        )
        if diff.any():
            index = tuple((finite if finite.any() else diff).nonzero()[0].tolist())
            entry.update(
                index=index, acc=str(x[index].item()), vec=str(a[index].item()), fix=str(b[index].item())
            )
        records.append(entry)
        print(
            src,
            dst,
            scale,
            entry["different"],
            entry["finite"],
            *(entry.get(k, "") for k in ("acc", "vec", "fix")),
        )
    print(sum(row["different"] != 0 for row in records), "of", len(records), "pairs differ")
    (root / "comparison.json").write_text(json.dumps(records, indent=2) + "\n")


def main() -> None:
    stages = {"build": build, "verify": verify, "dispatch": dispatch, "check": check}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--device", help=argparse.SUPPRESS)
    args = parser.parse_args()
    stages[args.stage](args.root)


if __name__ == "__main__":
    main()
