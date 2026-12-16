# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Audit paired A5 block medians and compare coverage with the frozen PyPTO-Lib sweep."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

REFERENCE = Path(__file__).with_suffix(".csv")
# Two-sided 95% Student t critical values, indexed by the number of paired blocks.
CRITICAL = {10: 2.262157, 12: 2.200985, 16: 2.131450}
Samples = tuple[float, ...]
Sweep = dict[tuple[str, str], dict[str, tuple[bool, Samples]]]
Comparison = tuple[str, str, str]


def read_sweep(path: Path, metric: str) -> Sweep:
    """Read ordered block medians and verify pairing within each run."""
    cases: Sweep = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["run"], row["case"]
            arms = cases.setdefault(name, {})
            arm = row["arm"]
            if arm in arms or row["same_as_auto"] not in ("0", "1"):
                raise ValueError(f"Duplicate arm or invalid code identity for {name} {arm}")
            samples = tuple(map(float, row[metric].split()))
            if len(samples) not in CRITICAL or not all(math.isfinite(x) and x > 0 for x in samples):
                raise ValueError(f"Invalid paired medians for {name} {arm}")
            arms[arm] = row["same_as_auto"] == "1", samples
    for name, arms in cases.items():
        if not {"auto", "default", "control"} <= arms.keys():
            raise ValueError(f"Missing measurement or control for {name}")
        if len({len(samples) for _, samples in arms.values()}) != 1:
            raise ValueError(f"Unpaired blocks for {name}")
        if not arms["auto"][0] or arms["control"][0] != arms["default"][0]:
            raise ValueError(f"Inconsistent code identity for {name}")
    return cases


def savings(reference: Samples, candidate: Samples) -> tuple[float, float, float]:
    """Return mean percentage savings and the paired 95% interval."""
    changes = [100 * (x - y) / x for x, y in zip(reference, candidate, strict=True)]
    center = mean(changes)
    radius = CRITICAL[len(changes)] * stdev(changes) / math.sqrt(len(changes))
    return center, center - radius, center + radius


def summarize(cases: Sweep, *, display: bool) -> dict[Comparison, str]:
    """Classify each comparison using its own repeated Default control."""
    results = {}
    for (run, name), arms in cases.items():
        _, left, right = savings(arms["default"][1], arms["control"][1])
        band = max(1.0, abs(left), abs(right))
        for arm, (same, samples) in arms.items():
            if arm in {"auto", "control"}:
                continue
            center, low, high = savings(samples, arms["auto"][1])
            outcome = "unresolved"
            if same:
                outcome = "identical"
            elif low > band:
                outcome = "faster"
            elif high < -band:
                outcome = "slower"
            results[run, name, arm] = outcome
            if display:
                print(f"{run} {name} vs {arm}  {center:.2f}% [{low:.2f}, {high:.2f}]  {outcome}")
    return results


def main() -> None:
    """Check the reference or a new sweep for missing coverage and changed outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", nargs="?", type=Path, default=REFERENCE)
    parser.add_argument("--metric", choices=["effective_us", "device_wall_us"], default="effective_us")
    args = parser.parse_args()
    baseline = read_sweep(REFERENCE, args.metric)
    current = read_sweep(args.candidate, args.metric)
    expected = summarize(baseline, display=False)
    actual = summarize(current, display=True)
    primary = [v for (run, _, arm), v in expected.items() if run == "primary" and arm == "default"]
    if len(primary) != 26 or primary.count("faster") != 12 or len(baseline) != 32 or len(expected) != 65:
        raise SystemExit("Incomplete reference sweep")
    print(f"Checked {len(baseline)} runs including {len(primary)} primary cases")
    if missing := expected.keys() - actual.keys():
        raise SystemExit(f"Missing benchmark coverage {sorted(missing)}")
    lost = [k for k, result in expected.items() if result == "faster" and actual[k] != "faster"]
    slower = [k for k, result in actual.items() if result == "slower"]
    if lost or slower:
        raise SystemExit(f"Review changed outcomes. Unconfirmed wins {lost}, slower cases {slower}")


if __name__ == "__main__":
    main()
