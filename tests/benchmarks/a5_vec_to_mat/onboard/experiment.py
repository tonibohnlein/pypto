# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Off-card oracle, queued paired measurement, and predeclared analysis."""

import argparse
import json
import math
import os
import statistics as stats
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle import GUARD_BYTES, make_buffers, words, write_buffers

SEEDS = (3181, 9241)


def prepare(directory: Path, rows: int, epochs: int, streamed: int, seed: int) -> None:
    # Repeated addresses and distinct addresses carry the same alternating sequence.
    def tile(index: int, pitch: str = "plain") -> dict[str, bytes]:
        return make_buffers(rows, 64, "bf16", pitch, 4, "full", True, seed + index)

    pair = [tile(0), tile(1)]
    count = epochs // 2
    sequence = (pair[0]["out_expected"] + pair[1]["out_expected"]) * count
    frame = len(pair[0]["out_expected"])
    guards = pair[0]["l1_initial"]
    physical = pair[1]["packed"]
    slot = 2 * GUARD_BYTES + len(physical)
    final = b"".join(
        guards[i : i + GUARD_BYTES] + physical + guards[i + slot - GUARD_BYTES : i + slot]
        for i in range(0, len(guards), slot)
    )
    result = {
        "nd": (pair[0]["nd"] + pair[1]["nd"]) * (count if streamed else 1),
        "identity": pair[0]["identity"],
        "poison": words([0x7E61] * ((rows + 1) * 64)),
        "l1": guards,
        "output": sequence if streamed else sequence[-frame:],
        "shortened": sequence[:-frame] + b"\xd5" * frame if streamed else sequence[:frame],
        "sequence": sequence,
    }
    for route, pitch in enumerate(("plain", "padded")):
        packed = (tile(0, pitch)["packed"] + tile(1, pitch)["packed"]) * count
        result[f"raw{route}"] = final + packed.ljust(len(result["poison"]) * epochs, b"\xa9")
    write_buffers(directory, result)


def interval(deltas: list[float]) -> tuple[float, float]:
    assert len(deltas) == 12
    return stats.mean(deltas), 2.200985 * stats.stdev(deltas) / len(deltas) ** 0.5


def paired_ratio(paired: list[tuple[float, float]]) -> tuple[float, float]:
    """Invert the paired t test of mean(plain - ratio * padded) = 0."""
    x, y = zip(*paired, strict=True)
    scale = 2.200985**2 / len(paired)
    a = stats.mean(y) ** 2 - scale * stats.variance(y)
    b = stats.mean(x) * stats.mean(y) - scale * stats.covariance(x, y)
    c = stats.mean(x) ** 2 - scale * stats.variance(x)
    if a <= 0:
        raise ValueError("Unbounded Fieller interval")
    root = math.sqrt(b * b - a * c)
    return (b - root) / a, (b + root) / a


def summarize(paths: list[Path]) -> dict:
    paired, controls = [], []
    for path in paths:
        data = {}
        lines = path.read_text().splitlines()
        assert lines and lines[-1].startswith("EXACT all"), f"Incomplete measurement in {path}"
        assert len([line for line in lines if line.startswith("EXACT route=")]) == 2
        for line in lines:
            if not line.startswith("TIME "):
                continue
            _, block, control, label, route, *values = line.split()
            assert len(values) == 21 and route == ("0" if int(control) else label)
            key = (int(block), int(control), int(label))
            assert key not in data and all(math.isfinite(float(v)) and float(v) > 0 for v in values)
            data[key] = stats.median(map(float, values))
        assert len(data) == 24
        for block in range(6):
            paired.append((data[block, 0, 0], data[block, 0, 1]))
            controls.append(data[block, 1, 0] - data[block, 1, 1])
    mean, half = interval([a - b for a, b in paired])
    center, radius = interval(controls)
    band = abs(center) + radius
    winner = "padded" if mean - half > band else "plain" if mean + half < -band else "unresolved"
    plain = stats.mean(a for a, _ in paired)
    padded = stats.mean(b for _, b in paired)
    return dict(
        plain_ns=plain,
        padded_ns=padded,
        plain_over_padded_ci=paired_ratio(paired),
        plain_over_fastest=plain / min(plain, padded),
        delta_ns=mean,
        ci_ns=[mean - half, mean + half],
        band_ns=band,
        winner=winner,
        paired_ns=paired,
        control_ns=controls,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "report"])
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["diagonal", "cross", "holdout"])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs=2, default=SEEDS)
    parser.add_argument("--variant", choices=["replay", "serial"])
    args = parser.parse_args()
    rows = 48 if args.phase == "holdout" else 64
    conditions = [(0, 1), (1, 0)] if args.phase == "cross" else [(0, 0), (1, 1)]
    if not 1 <= args.batch <= 32:
        parser.error("Expected 1 to 32 dispatches per event pair")
    if args.seeds[0] == args.seeds[1]:
        parser.error("Two distinct seeds are required")
    if args.variant and rows != 64:
        parser.error("Only 64x64 was compiled for replay")
    prefix = args.variant or "b"
    for streamed, per_slot in conditions:
        for epochs in [64] if rows == 48 or args.variant else [16, 64]:
            name = f"{prefix}{rows}-s{streamed}-p{per_slot}-n{epochs}-batch{args.batch}"
            paths = []
            for seed in args.seeds:
                directory = args.root / f"data-{rows}-{epochs}-{streamed}-{seed}"
                log = args.root / f"{name}-{seed}.log"
                paths.append(log)
                if args.action == "prepare":
                    prepare(directory, rows, epochs, streamed, seed)
                if args.action == "run":
                    if os.getenv("TASKQUEUE_INSIDE") != "1" or os.getenv("TASK_DEVICE") != "0":
                        parser.error("Use task-submit --device auto for a single card")
                    binary = f"{args.variant}{streamed}" if args.variant else f"{prefix}{rows}"
                    command = [
                        args.root / binary / "v2m",
                        directory,
                        str(epochs),
                        str(streamed),
                        str(per_slot),
                        str(args.batch),
                    ]
                    print(name, seed, flush=True)
                    with log.open("x") as handle:
                        subprocess.run(command, stdout=handle, check=True, timeout=40)
            if args.action == "report":
                result = summarize(paths)
                print(name, {k: v for k, v in result.items() if k not in ("paired_ns", "control_ns")})
                (args.root / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
