# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Freeze geometry-based relative route costs and score them on unseen A5 tile shapes."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from producer_sweep import CONTRACTS, HOLDOUT, LENGTHS, ROUTES, TRAIN, parse_case, routes

BASE = ROUTES[0]
PILOT = "cast-bf16-32x128"
LEGACY_PROTOCOL = "unsplit-fifo-12-block-mid-slope-v2"
PROTOCOL = "unsplit-fifo-12-block-mid-slope-v3"
BLOCKS = 12
TARGETS = ("mid", "slope", "first")


def cases(shapes):
    return [f"{k}-{r}x{c}" for r, c in shapes for k in CONTRACTS]


def protocol_routes(case, pilot, protocol):
    arms = routes(case, pilot)
    if protocol == LEGACY_PROTOCOL and parse_case(case)[:2] == ("cast", "fp16"):
        # The v2 compiler could only repack FP16 cast results.
        return [arm for arm in arms if arm not in ("register-nz", "register-row-plus-one")]
    return arms


def panel(data, case, pilot=False, protocol=PROTOCOL):
    folder = data / case
    arms = [*protocol_routes(case, pilot, protocol), "repeat"]
    rows = []
    for file in sorted(folder.glob("block-*.jsonl")):
        block = int(file.stem.split("-")[-1])
        cells = {}
        for line in file.read_text().splitlines():
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            key = row["arm"], row["length"]
            expected_seed = (101, 4111)[(block // 2) % 2]
            if (row["case"], row["block"], row["seed"]) != (case, block, expected_seed) or key in cells:
                raise ValueError(f"Wrong or duplicate receipt in {file}")
            values = row["device_us"]
            if len(values) != 6 or not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError(f"Invalid samples in {file}")
            cells[key] = float(np.median(values))
        if case == PILOT and not pilot and set(cells) == set(itertools.product([*arms, "extra"], LENGTHS)):
            cells = {key: value for key, value in cells.items() if key[0] != "extra"}
        if set(cells) != set(itertools.product(arms, LENGTHS)):
            raise ValueError(f"Incomplete or unexpected arms in {file}")
        rows.append((block, cells))
    rows.sort()
    if [b for b, _ in rows] != list(range(BLOCKS)):
        raise ValueError(f"{case}: expected exactly {BLOCKS} consecutive blocks starting at 0")
    return {
        a: {
            key: np.array([v[a, length] for _, v in rows])
            for key, length in zip(("first", "mid", "last"), LENGTHS, strict=True)
        }
        for a in arms
    }


def slopes(cells):
    for v in cells.values():
        v["slope"] = (v["last"] - v["mid"]) / 48
    return cells


def interval(v):
    # Keep each pair of adjacent, order-reversed blocks together and stratify by seed.
    pairs = np.asarray(v).reshape(-1, 2)
    rng = np.random.default_rng(59179)
    draws = [
        rng.choice(ix, size=(4000, len(ix)))
        for ix in (np.arange(0, len(pairs), 2), np.arange(1, len(pairs), 2))
    ]
    med = np.median(pairs[np.concatenate(draws, axis=1)], axis=(1, 2))
    return [float(x) for x in np.quantile(med, [0.025, 0.975])]


def signed(v, band):
    lo, hi = interval(v)
    # Requiring seed agreement also prevents a single seed from deciding a calibration.
    medians = [np.median(v.reshape(-1, 2)[i::2]) for i in (0, 1)]
    if lo > band and min(medians) > 0:
        return 1
    if hi < -band and max(medians) < 0:
        return -1
    return 0


def noise(cells, target):
    # Include a fixed practical floor as well as the uncertainty of the measured control.
    return max(
        0.005 if target == "slope" else 0.2,
        *(abs(x) for x in interval(cells["repeat"][target] - cells[BASE][target])),
    )


def features(case, name):
    op, dt, r, c = parse_case(case)
    lanes = 64 if op == "cast" else 128
    work = {
        "setup": 1.0,
        "panels": r * (c // 16),
        "vectors": r * math.ceil(c / lanes),
        "tail": r * int(c % lanes != 0),
        "fp16": int(dt == "fp16"),
    }
    return [work[k] for k in name]


def regress(samples, terms):
    x = np.asarray([features(c, terms) for c, _ in samples])
    y = np.array([v for _, v in samples])
    if not terms:
        return []
    if len(y) <= len(terms) or np.linalg.matrix_rank(x) < len(terms):
        return None
    return np.linalg.lstsq(x, y, rcond=None)[0].tolist()


def estimate(case, terms, coef):
    return float(np.dot(features(case, terms), coef))


def select(samples):
    candidates = [
        [],
        ["setup"],
        ["panels"],
        ["vectors"],
        ["setup", "panels"],
        ["setup", "vectors"],
        ["vectors", "tail"],
        ["panels", "fp16"],
    ]
    shapes = {c.rsplit("-", 1)[-1] for c, _ in samples}
    best = None
    best_loss = math.inf
    for terms in candidates:
        errors = []
        for shape in sorted(shapes):
            train = [(c, y) for c, y in samples if c.rsplit("-", 1)[-1] != shape]
            coeff = regress(train, terms)
            if coeff is None:
                break
            errors.extend(
                abs(estimate(c, terms, coeff) - y) for c, y in samples if c.rsplit("-", 1)[-1] == shape
            )
        else:
            loss = float(np.mean(errors))
            if loss < best_loss:
                best_loss = loss
                best = dict(terms=terms, coef=regress(samples, terms), cv_mae=loss)
    if best is None:
        raise ValueError("No finite cross-validated model")
    return best


def fit(data, protocol=PROTOCOL):
    samples = {}
    for case in cases(TRAIN):
        cells = slopes(panel(data, case, protocol=protocol))
        for arm in protocol_routes(case, False, protocol):
            for target in TARGETS:
                key = "/".join((parse_case(case)[0], arm, target))
                samples.setdefault(key, []).append(
                    (case, float(np.median(cells[arm][target] - cells[BASE][target])))
                )
    models = {k: select(rows) for k, rows in samples.items()}
    predictions = {}
    for case in cases(HOLDOUT):
        predictions[case] = {}
        for arm in protocol_routes(case, False, protocol):
            pred = {}
            for target in TARGETS:
                model = models["/".join((parse_case(case)[0], arm, target))]
                pred[target] = estimate(case, model["terms"], model["coef"])
            pred["last"] = pred["mid"] + (LENGTHS[2] - LENGTHS[1]) * pred["slope"]
            predictions[case][arm] = pred
    return dict(
        protocol=protocol,
        units="microseconds, slope per additional epoch; relative to native RowPlusOne",
        models=models,
        predictions=predictions,
    )


def score(data, frozen):
    protocol = frozen.get("protocol")
    if protocol not in (LEGACY_PROTOCOL, PROTOCOL):
        raise ValueError(f"Unknown frozen protocol {protocol}")
    outcomes = []
    selections = []
    for case, pred in frozen["predictions"].items():
        if set(pred) != set(protocol_routes(case, False, protocol)):
            raise ValueError(f"{case}: missing or unexpected frozen routes for {protocol}")
        cells = slopes(panel(data, case, protocol=protocol))
        for target in ("first", "slope", "mid", "last"):
            band = noise(cells, target)
            if target in ("mid", "last"):
                # Candidate order retains the native baseline on an exact model tie.
                chosen = min(pred, key=lambda arm: pred[arm][target])
                best = min(pred, key=lambda arm: np.median(cells[arm][target]))
                ratios = cells[chosen][target] / cells[best][target]
                selections.append(
                    dict(
                        case=case,
                        target=target,
                        chosen=chosen,
                        observed_fastest=best,
                        paired_ratio=float(np.median(ratios)),
                        descriptive_ci=interval(ratios),
                        resolved_loss=signed(cells[chosen][target] - cells[best][target], band) > 0,
                    )
                )
            for a, b in itertools.combinations(pred, 2):
                delta = cells[a][target] - cells[b][target]
                measured = signed(delta, band)
                predicted = pred[a][target] - pred[b][target]
                state = (
                    "unresolved"
                    if not measured
                    else "model_tie"
                    if abs(predicted) < 1.0e-10
                    else "correct"
                    if np.sign(predicted) == measured
                    else "wrong"
                )
                outcomes.append(
                    dict(
                        case=case,
                        target=target,
                        a=a,
                        b=b,
                        predicted=predicted,
                        observed=float(np.median(delta)),
                        ci=interval(delta),
                        band=band,
                        state=state,
                    )
                )
    return dict(protocol=protocol, pairs=outcomes, selections=selections)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("pilot", "fit", "score"))
    p.add_argument("data", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument(
        "--fit-protocol", choices=(LEGACY_PROTOCOL, PROTOCOL), help="Fit the specified route catalogue"
    )
    args = p.parse_args()
    if args.fit_protocol and args.action != "fit":
        p.error("--fit-protocol applies only to fit")
    if args.action == "pilot":
        cells = slopes(panel(args.data, PILOT, True))
        delta = cells["extra"]["slope"] - cells[BASE]["slope"]
        base = cells[BASE]["slope"]
        band = noise(cells, "slope")
        aa = cells["repeat"]["slope"] - base
        passed = signed(delta, band) > 0 and interval(base)[0] > 0
        print(
            json.dumps(
                dict(
                    passed=passed,
                    contrast_us_per_tile=float(np.median(delta)),
                    ci=interval(delta),
                    control_band=band,
                    protocol=PROTOCOL,
                    control_signed=signed(aa, 0.005),
                    control_ci=interval(aa),
                    baseline_slope_ci=interval(base),
                )
            )
        )
        raise SystemExit(0 if passed else 1)
    if not args.model:
        p.error("--model is required")
    if args.action == "fit":
        result = fit(args.data, args.fit_protocol or PROTOCOL)
        with args.model.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    else:
        print(json.dumps(score(args.data, json.loads(args.model.read_text())), allow_nan=False))


if __name__ == "__main__":
    main()
