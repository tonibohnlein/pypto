# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fit training deltas, freeze holdout predictions, and score measured ranks."""

import itertools
from collections import defaultdict
from statistics import median


def case_key(job: dict) -> tuple:
    return job["rows"], job["cols"], job["dtype"], job["fanout"], job["protocol"]


def repack_features(rows: int, cols: int) -> tuple[float, ...]:
    # TMovNd2NzLoop processes one row and up to 256 bytes per VLDS/VSSTB pair.
    return 1.0, rows * ((cols + 127) // 128), rows * ((cols + 15) // 16)


def insert_features(route: str, rows: int, cols: int) -> tuple[float, ...]:
    # A full padded NZ copy traverses one source gap between adjacent bursts.
    # Direct is legal only for one panel. Its effective contrast can also
    # include protocol/setup effects, even when the payload is identical.
    return (float(cols // 16 - 1),) if route == "padded" else (1.0, float(rows))


def least_squares(samples: list[tuple[tuple[float, ...], float]]) -> list[float]:
    """Solve the three-column normal equations with partial pivoting."""
    width = len(samples[0][0])
    mat = [
        [sum(x[i] * x[j] for x, _ in samples) for j in range(width)] + [sum(x[i] * y for x, y in samples)]
        for i in range(width)
    ]
    for i in range(width):
        pivot = max(range(i, width), key=lambda j: abs(mat[j][i]))
        mat[i], mat[pivot] = mat[pivot], mat[i]
        divisor = mat[i][i]
        if abs(divisor) < 1e-8:
            raise ValueError("training rows are insufficient to identify the model")
        mat[i] = [v / divisor for v in mat[i]]
        for j in range(width):
            if j != i:
                scale = mat[j][i]
                mat[j] = [a - scale * b for a, b in zip(mat[j], mat[i])]
    return [row[-1] for row in mat]


def process_medians(records: list[dict], mode: str) -> dict[tuple, dict[str, list[float]]]:
    grouped: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record["status"] == "measured" and record["mode"] == mode and not record["verify"]:
            grouped[case_key(record)][record["label"]].append(record["steady_median"])
    return grouped


def assess(records: list[dict], mode: str, repeats: int) -> list[dict]:
    summary = []
    for (rows, cols, dtype, fanout, protocol), arms in sorted(process_medians(records, mode).items()):
        choices = ("direct", "plain", "padded") if cols == 16 else ("plain", "padded")
        if any(len(arms[label]) != repeats for label in (*choices, "plain_control")):
            continue
        # The same binary and dispatch are run in a separate process. Use worst
        # observed paired same-binary contrast as the tie/noise floor.
        noise = max(1.0, *(abs(a - b) for a, b in zip(arms["plain"], arms["plain_control"])))
        values = {route: median(arms[route]) for route in choices}
        winner = min(values, key=values.__getitem__)
        summary.append(
            {
                "rows": rows,
                "cols": cols,
                "dtype": dtype,
                "fanout": fanout,
                "protocol": protocol,
                "medians": values,
                "noise": noise,
                "winners": sorted(route for route in values if values[route] <= values[winner] + noise),
            }
        )
    return summary


def predict(parameters: list[float], x: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(parameters, x))


def nonnegative_fit(samples: list[tuple[tuple[float, ...], float]]) -> list[float]:
    """Solve the small NNLS problem on each face of the nonnegative orthant."""
    ordinary = least_squares(samples)
    if min(ordinary) >= 0:
        return ordinary
    width = len(ordinary)
    candidates = [[0.0] * width]
    for size in range(1, width):
        for indices in itertools.combinations(range(width), size):
            beta = least_squares([(tuple(x[i] for i in indices), y) for x, y in samples])
            if min(beta) >= 0:
                solution = [0.0] * width
                for index, value in zip(indices, beta):
                    solution[index] = value
                candidates.append(solution)
    return min(candidates, key=lambda beta: sum((predict(beta, x) - y) ** 2 for x, y in samples))


def transfer_contrasts(transfer: list[dict]) -> list[dict]:
    by_geom: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for row in transfer:
        rows, cols, dtype, fanout, protocol = case_key(row)
        by_geom[rows, cols, dtype, protocol][fanout] = row
    results = []
    for (rows, cols, dtype, protocol), repeats in sorted(by_geom.items()):
        if not {1, 4}.issubset(repeats):
            continue
        a, b = repeats[1], repeats[4]
        slopes = {route: (b["medians"][route] - a["medians"][route]) / 3 for route in a["medians"]}
        for route, slope in slopes.items():
            results.append(
                {
                    "dtype": dtype,
                    "protocol": protocol,
                    "rows": rows,
                    "cols": cols,
                    "parent_rows": rows,
                    "parent_cols": cols,
                    "row_offset": 0,
                    "col_offset": 0,
                    "route": route,
                    "shared_load_and_cube_contaminated_slope": slope,
                    "insert_delta_vs_plain_per_destination": slope - slopes["plain"],
                    "contrast_noise_two_fanouts": (a["noise"] + b["noise"]) / 3,
                    "absolute_insert_cycles": None,
                }
            )
    return results


def freeze(repack: list[dict], transfer: list[dict], training: list[dict], holdout: list[tuple]) -> dict:
    repack_samples: dict[tuple, list[tuple[tuple[float, ...], float]]] = defaultdict(list)
    insert_samples: dict[tuple, list[tuple[tuple[float, ...], float]]] = defaultdict(list)
    contrasts = transfer_contrasts(transfer)
    for row in repack:
        x = repack_features(row["rows"], row["cols"])
        repack_samples[row["dtype"], row["route"]].append((x, median(row["paired_deltas"])))
    for row in contrasts:
        if row["route"] != "plain":
            x = insert_features(row["route"], row["rows"], row["cols"])
            insert_samples[row["dtype"], row["protocol"], row["route"]].append(
                (x, row["insert_delta_vs_plain_per_destination"])
            )

    def fit(series: dict, solve) -> dict:
        result = {}
        for key, samples in series.items():
            # A partial campaign may have too few independent geometries.
            try:
                result[key] = solve(samples)
            except ValueError:
                continue
        return result

    repack_models = fit(repack_samples, nonnegative_fit)
    insert_models = fit(insert_samples, least_squares)
    noise = max([1.0, *(row["noise"] for row in training)])
    values_by_case = []
    for rows, cols, dtype, fanout, protocol in holdout:
        routes = ("direct", "plain", "padded") if cols == 16 else ("plain", "padded")
        x = repack_features(rows, cols)
        repack_cycles = {
            route: 0.0 if route == "direct" else predict(repack_models[dtype, route], x)
            for route in routes
            if route == "direct" or (dtype, route) in repack_models
        }
        insert_deltas = {
            route: 0.0
            if route == "plain"
            else predict(insert_models[dtype, protocol, route], insert_features(route, rows, cols))
            for route in routes
            if route == "plain" or (dtype, protocol, route) in insert_models
        }
        if len(repack_cycles) != len(routes) or len(insert_deltas) != len(routes):
            continue
        values = {
            route: repack_cycles[route] - repack_cycles["plain"] + fanout * insert_deltas[route]
            for route in routes
        }
        best = min(values.values())
        values_by_case.append(
            {
                "rows": rows,
                "cols": cols,
                "dtype": dtype,
                "fanout": fanout,
                "protocol": protocol,
                "repack_cycles": repack_cycles,
                "insert_delta_vs_plain_per_destination": insert_deltas,
                "model_delta": values,
                "winners": sorted(route for route in values if values[route] <= best + noise),
            }
        )

    return {
        "features": {
            "repack": ["intercept", "rows*ceil(cols/128)", "rows*ceil(cols/16)"],
            "padded_insert_delta": ["cols/16-1"],
            "direct_insert_delta": ["intercept", "rows"],
        },
        "training_noise": noise,
        "repack_nnls_coefficients": {"/".join(key): value for key, value in repack_models.items()},
        "insert_relative_coefficients": {"/".join(key): value for key, value in insert_models.items()},
        "training_transfer_contrasts": contrasts,
        "training_repack_candidates": [
            {
                "dtype": row["dtype"],
                "rows": row["rows"],
                "cols": row["cols"],
                "route": row["route"],
                "paired_deltas": row["paired_deltas"],
                "candidate_repack_cycles": predict(
                    repack_models[row["dtype"], row["route"]], repack_features(row["rows"], row["cols"])
                ),
            }
            for row in repack
            if (row["dtype"], row["route"]) in repack_models
        ],
        "absolute_insert_cycles": None,
        "identifiability": (
            "Matched component fanout differences identify insert contrasts only. "
            "An additive per-destination term shared by all routes is confounded with the Cube consumer."
        ),
        "predictions": values_by_case,
    }


def score(frozen: dict, observed: list[dict]) -> list[dict]:
    by_case = {case_key(row): row for row in observed}
    scored = []
    for expected in frozen["predictions"]:
        row = by_case.get(case_key(expected))
        if row is None:
            verdict = "unverified"
        elif len(expected["winners"]) > 1 or len(row["winners"]) > 1:
            verdict = "tie"
        else:
            verdict = "correct" if row["winners"] == expected["winners"] else "wrong"
        pairwise = []
        if row is not None:
            for left, right in itertools.combinations(sorted(expected["model_delta"]), 2):
                predicted_delta = expected["model_delta"][left] - expected["model_delta"][right]
                measured_delta = row["medians"][left] - row["medians"][right]
                if abs(predicted_delta) <= frozen["training_noise"] or abs(measured_delta) <= row["noise"]:
                    comparison = "tie"
                else:
                    comparison = "correct" if predicted_delta * measured_delta > 0 else "wrong"
                pairwise.append(
                    {
                        "left": left,
                        "right": right,
                        "predicted_delta": predicted_delta,
                        "measured_delta": measured_delta,
                        "verdict": comparison,
                    }
                )
        scored.append({**expected, "observed": row, "verdict": verdict, "pairs": pairwise})
    return scored
