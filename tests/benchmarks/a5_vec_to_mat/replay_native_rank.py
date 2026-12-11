# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the same-pitch native producer ranking against archived physical 950PR samples."""

import argparse
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from producer_fit import LEGACY_PROTOCOL, noise, panel, signed, slopes
from producer_sweep import parse_case

PITCH_PAIRS = (("plain", "register-nz"), ("row-plus-one", "register-row-plus-one"))


def case_data(root):
    return {
        case.name: slopes(panel(root, case.name, protocol=LEGACY_PROTOCOL))
        for case in sorted(root.iterdir())
        if case.is_dir() and not case.name.startswith("cast-fp16-")
    }


def cast_features(cols):
    return [1, cols // 64, int(cols % 64 != 0)]


def fit(data):
    cast_x, cast_y = [], []
    mul = defaultdict(list)
    controls = []
    for case, cells in data.items():
        op, _, rows, cols = parse_case(case)
        # Pool the two pitches within each paired block before taking the
        # per-case median. Convert microseconds per dispatch to ns per row.
        trend = [
            float(np.median(sum(cells[reg][t] - cells[native][t] for native, reg in PITCH_PAIRS)))
            * 500
            / rows
            for t in ("mid", "slope")
        ]
        controls.append([noise(cells, t) * 1000 / rows for t in ("mid", "slope")])
        if op == "cast":
            cast_x.append(cast_features(cols))
            cast_y.append(trend)
        else:
            mul[cols].append(trend)
    cast = np.linalg.lstsq(cast_x, cast_y, rcond=None)[0]
    widths = sorted(mul)
    return (
        cast,
        widths,
        np.array([np.median(mul[c], axis=0) for c in widths]),
        np.quantile(controls, 0.75, axis=0),
    )


def prefer_register(case, target, model):
    op, _, _, cols = parse_case(case)
    cast, widths, mul, band = model
    if op == "cast":
        delta = cast_features(cols) @ cast
    else:
        if not widths[0] <= cols <= widths[-1]:
            return False
        delta = np.array([np.interp(cols, widths, mul[:, ix]) for ix in (0, 1)])
    weights = {"mid": (1, 0), "slope": (0, 1), "last": (1, 48)}[target]
    return np.dot(weights, delta) < -np.dot(weights, band)


def score(counts, case, target, model, comparison, fastest, routes):
    direct = prefer_register(case, target, model)
    for native, reg in PITCH_PAIRS:
        chosen, alternative = (reg, native) if direct else (native, reg)
        preference = comparison(chosen, alternative)
        result = {-1: "wins", 1: "losses", 0: "unresolved"}[preference]
        counts[target, "within pitch"][result] += 1
        if direct:
            counts[target, "switch from native"][result] += 1
    if target != "slope":
        chosen = PITCH_PAIRS[1][int(direct)]
        metric = counts[target, "full route, starting from padded"]
        metric["cases"] += 1
        metric["fastest"] += chosen == fastest
        metric["resolved regret"] += any(comparison(chosen, arm) > 0 for arm in routes if arm != chosen)


def replay_loso(data):
    counts = defaultdict(Counter)
    for case, cells in data.items():
        shape = case.split("-")[-1]
        model = fit({c: samples for c, samples in data.items() if c.split("-")[-1] != shape})
        routes = set(cells) - {"repeat"}
        for target in ("mid", "slope", "last"):
            band = noise(cells, target)

            def compare(a, b):
                return signed(cells[a][target] - cells[b][target], band)

            fastest = min(sorted(routes), key=lambda arm: np.median(cells[arm][target]))
            score(counts, case, target, model, compare, fastest, routes)
    return counts


def replay_extension(archive, model):
    counts = defaultdict(Counter)
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.extractfile("./analysis/ext3.json")
        if member is None:
            raise ValueError("Expected a file at ./analysis/ext3.json")
        with member:
            data = json.load(member)
    observed = {(s["case"], s["target"]): s["observed_fastest"] for s in data["selections"]}
    groups = defaultdict(dict)
    for pair in data["pairs"]:
        lo, hi = pair["ci"]
        direction = 1 if lo > pair["band"] else -1 if hi < -pair["band"] else 0
        group = groups[pair["case"], pair["target"]]
        result = 0 if pair["state"] == "unresolved" else direction
        group[pair["a"], pair["b"]] = result
        group[pair["b"], pair["a"]] = -result
    for (case, target), group in groups.items():
        if target != "first":
            score(
                counts,
                case,
                target,
                model,
                lambda a, b: group[a, b],
                observed.get((case, target)),
                {arm for arm, _ in group},
            )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Archive's extracted data directory")
    parser.add_argument(
        "--extension-archive", type=Path, help="Optional compressed fresh 80/96-column results"
    )
    args = parser.parse_args()
    data = case_data(args.data)
    model = fit(data)
    cast, widths, mul, band = model
    print("cast (intercept, full chunks, tail):", cast.round(6).tolist())
    print("multiply (width, mid, slope):", list(zip(widths, mul.round(6).tolist(), strict=True)))
    print("control band (mid, slope):", band.round(6).tolist())
    evaluations = {"leave one shape out": replay_loso(data)}
    if args.extension_archive:
        evaluations["fresh widths"] = replay_extension(args.extension_archive, model)
    for sample, counts in evaluations.items():
        for (target, metric), values in sorted(counts.items()):
            print(sample, target, metric, dict(values), sep="\t")


if __name__ == "__main__":
    main()
