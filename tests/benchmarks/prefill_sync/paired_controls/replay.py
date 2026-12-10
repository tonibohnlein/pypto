# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Replay extracted Run AA controls with this checkout's descriptor projector."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from transforms import qualify_sync_guard_attribution as projector
from transforms.sync_cpp_descriptors import PIPES


def build_projectors(sources, output, kernel, cube):
    sums = (Path(__file__).parent / "SHA256SUMS").read_text().splitlines()
    expected = {name: digest for digest, name in (line.split() for line in sums)}
    projectors = {}
    for arm in ("pypto", "control", "stock"):
        name = f"{arm}/{kernel}.cpp"
        raw = (sources / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[name]:
            raise ValueError(f"Source digest mismatch for {name}")
        text = raw.decode()
        signature = f"static __aicore__ void {kernel}("
        if text.count(signature) != 1:
            raise ValueError(f"Expected one {kernel} definition")
        exe = output / f"{kernel}-{arm}"
        source = exe.with_suffix(".cpp")
        source.write_text(text.replace(signature, f"AICORE void {kernel}("))
        _, sites, kinds, _ = projector._build_projector(source, kernel, exe, "g++", cube=cube)
        projectors[arm] = exe, sites, kinds
    return projectors


def replay(projectors, workers, arguments, repeats, cube):
    counts = {arm: Counter() for arm in projectors}
    added = Counter()
    removed = Counter()
    witnesses = []
    for worker in range(workers):
        profiles = {}
        for arm, (exe, sites, kinds) in projectors.items():
            payloads, frontier, stats = projector._profile(
                exe, [*arguments, worker, workers], sites, kinds, cube=cube
            )
            if stats["event_lifetimes"]["unproved"]:
                raise ValueError(f"Unproved event reuse in {arm} on worker {worker}")
            profiles[arm] = payloads, frontier
            for key in ("commands", "guard_evaluations"):
                counts[arm].update({k: repeats * v for k, v in stats[key].items()})
        payloads, baseline = profiles["pypto"]
        if any(ops != payloads for ops, _ in profiles.values()):
            raise ValueError(f"Payload descriptor mismatch at worker {worker}")
        for i, (before, after) in enumerate(zip(baseline, profiles["control"][1], strict=True)):
            for src, a, b in zip(PIPES, before, after, strict=True):
                if a == b:
                    continue
                key = f"{src} to {payloads[i].split()[0]}"
                (added if b > a else removed)[key] += abs(b - a) * repeats
                if len(witnesses) < 2:
                    witnesses.append(
                        dict(worker=worker, index=i, source=src, payload=payloads[i], before=a, after=b)
                    )
    if removed or (added and not cube):
        raise ValueError(f"Unexpected frontier change: {added}, {removed}")
    a, b = counts["pypto"], counts["control"]
    if cube:
        if added != {"MTE2 to TEXTRACT": 3960} or any(a[k] != b[k] for k in a.keys() | b.keys()):
            raise ValueError("LM control must add order with identical guard and command counts")
        if not (
            witnesses[0]["source"] == "MTE2"
            and witnesses[0]["payload"].startswith("TEXTRACT ")
            and (witnesses[0]["before"], witnesses[0]["after"]) == (1, 2)
        ):
            raise ValueError("First extract did not acquire the intended weight-load dependency")
    elif not (b["sync_only"] < a["sync_only"] and b["set"] > a["set"] and a["bar"] == b["bar"]):
        raise ValueError("Cast control failed to exchange boundary guards for flags")
    return dict(
        workers=workers,
        repeats=repeats,
        args=arguments,
        counts=counts,
        control_only=added,
        baseline_only=removed,
        witnesses=witnesses,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cast = build_projectors(args.sources, args.output, "mlp_out_cast", False)
    head = build_projectors(args.sources, args.output, "lm_head", True)
    result = {
        "cast_128": replay(cast, 20, [128, 0], 2, False),
        "lm_head_batch1": replay(head, 24, [1], 1, True),
    }
    for rows in (0, 1, 127):
        result[f"cast_control_{rows}"] = replay(cast, 20, [rows, 0], 1, False)
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
