# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Archive, dispatch, and analyze prebuilt A5 AutoLayout experiments."""

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PAIRS = 12
LAUNCHES = WARMUPS = 5
DRAWS = 10_000
MODELS = ("current", "scaled_legacy", "full_issues", "active_spacing")
PITCH = re.compile(r"pitch-(FP16|BF16|FP32)-(\d+)-(\d+)")
ISSUE = re.compile(r"pto\.vmi\.vstore\s+%[^,]+,\s+%[^\[]+\[[^\]]+\],\s*(%[\w]+),[^\n]+!pto\.vmi\.vreg<(\d+)x")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
        return sha.hexdigest()


def checked(root):
    directory = root / "check"
    archive = directory / "hash.json"
    if not archive.is_file():
        archive = directory / "digests.json"
    return read(archive), read(directory / "outcomes.json")


def pitch_features(shape, iterations, path, label):
    """Read the emitted register groups; expand the full-chunk loop by its checked shape."""
    dtype, rows, columns = shape
    bytes_per_element = 4 if dtype == "FP32" else 2
    panel_columns = 32 // bytes_per_element
    issue_lanes = 256 // bytes_per_element
    full, tail = divmod(columns, issue_lanes)
    if tail % panel_columns:
        raise ValueError(f"{path}: incomplete output panel")
    lane_counts = [issue_lanes] * bool(full) + ([tail] if tail else [])
    files = sorted(path.glob("vpto/**/*.pto"))
    if len(files) != 1:
        raise ValueError(f"{path}: expected the matched writer's one VF helper")
    helper = files[0].read_text()
    constants = dict(re.findall(r"(%[\w]+) = arith.constant (\d+) : i16", helper))
    stores = [(int(constants[stride]), int(lanes)) for stride, lanes in ISSUE.findall(helper)]
    expected = [(rows + (label == "pad"), lanes) for lanes in lane_counts]
    if stores != expected or helper.count("pto.vmi.vstore ") != len(stores):
        raise ValueError(f"{path}: actual register stores {stores} differ from expected pitch {expected}")
    if full and not re.search(rf"scf.for %chunk = %\w+ to %c{full}_index step %\w+", helper):
        raise ValueError(f"{path}: full issue repetitions could not be verified")
    if len(re.findall(rf"scf.for %\w+ = %\w+ to %c{rows}_index step %\w+", helper)) != len(stores):
        raise ValueError(f"{path}: row repetitions could not be verified")
    if not any(
        re.search(rf"scf.for %\w+ = %\w+ to %c{iterations}_index step %\w+", source.read_text())
        for source in path.glob("ptoas/*.pto")
    ):
        raise ValueError(f"{path}: dispatch iterations could not be verified")
    issues = []
    for stride, active in stores:
        issues.append(
            {
                "stride_bytes": stride * 32,
                "active_lanes": active,
                "issue_lanes": issue_lanes,
                "panels": active // panel_columns,
                "repetitions": iterations * rows * (full if active == issue_lanes else 1),
            }
        )
    # The ordered sequence is held fixed. Only the differential store penalty is modeled.
    legacy = sum((issue["panels"] - 1) * issue["repetitions"] for issue in issues) if label == "plain" else 0
    unstaggered = [issue for issue in issues if issue["stride_bytes"] % 256 == 0]
    return issues, {
        "current": legacy,
        "scaled_legacy": legacy / 7,
        "full_issues": sum(
            issue["repetitions"] for issue in unstaggered if issue["active_lanes"] == issue_lanes
        ),
        "active_spacing": math.fsum(
            (issue["panels"] - 1) / 7 * issue["active_lanes"] / issue_lanes * issue["repetitions"]
            for issue in unstaggered
        ),
    }


def read_control_exclusion(path, labels):
    if path.name.split("-", 1)[0] != "read":
        return None
    for label in labels:
        if label == "native":
            continue
        helpers = (file.read_text() for file in (path / label).glob("vpto/**/*.pto"))
        if not any(re.search(r"pto\.vmi\.vload %\w+\[[^\]]+\], %\w+ :", helper) for helper in helpers):
            return f"{label}: requested blocked vector read was not emitted"
    return None


def input_files(path):
    inputs = path if (path / "inputs0.pt").is_file() else path / "default"
    return [inputs / f"inputs{seed}.pt" for seed in range(2)]


def create_manifest(root, provenance):
    by_split = {
        case: split
        for split, source in (("calibration", "historical"), ("holdout", "holdout"))
        for case in (root / source).read_text().split()
    }
    if sum(len((root / source).read_text().split()) for source in ("historical", "holdout")) != len(by_split):
        raise ValueError("Pitch workload was predeclared more than once")
    cases = {}
    for suite in ("s4pitch", "s4anchors", "s4modes"):
        location = root / suite
        hashes, outcomes = checked(location)
        launch = read(location / "check/launch.json")
        if suite == "s4pitch" and set(launch) != by_split.keys():
            raise ValueError("Checked pitch cases differ from the predeclared split")
        for name, entries in launch.items():
            key = f"{suite}/{name}"
            path = location / name
            labels = list(dict.fromkeys(label for label, _, _ in entries))
            pitch = PITCH.fullmatch(name)
            dtype, rows, cols = (pitch[1], int(pitch[2]), int(pitch[3])) if pitch else (None, 0, 0)
            root_files = [*input_files(path), *sorted(path.glob("ref*.pt"))]
            alternatives = {}
            for label in labels:
                binary = location / name / label
                known = {k: v for k, v in hashes.items() if Path(k).is_relative_to(Path(name) / label)}
                observed = [path / label / f"observed{seed}.pt" for seed in range(2)]
                auxiliaries = [*observed, *sorted(path.glob(f"{label}.*"))]
                alternatives[label] = {
                    "strategy": {"default": "Default", "auto": "AutoLayout", "native": "Default"}.get(
                        label, "authored" if pitch or suite == "s4modes" else "forced"
                    ),
                    "artifacts": {f"{suite}/{file}": sha for file, sha in known.items()},
                    "evidence": {
                        str(file.relative_to(root)): digest(file) for file in auxiliaries if file.is_file()
                    },
                    "correctness": sorted(
                        [seed, passed]
                        for name_, label_, seed, passed in outcomes
                        if name_ == name and label_ == label
                    ),
                    "instruction_counts": dict(
                        sorted(
                            Counter(
                                opcode
                                for file in binary.glob("**/*.pto")
                                for opcode in re.findall(r"\bpto\.[\w.]+(?=\s)", file.read_text())
                            ).items()
                        )
                    ),
                }
                if pitch:
                    alternative = alternatives[label]
                    alternative["issues"], alternative["scores"] = pitch_features(
                        (dtype, rows, cols), 96, binary, label
                    )
            cases[key] = {
                "split": by_split[name] if pitch else "control",
                # Equal byte width and row count can carry the same physical work across types.
                "family": f"pitch-{rows}-{cols * (4 if dtype == 'FP32' else 2)}B" if pitch else name,
                "iterations": 96 if pitch or suite == "s4modes" else None,
                "seeds": [417, 470] if suite == "s4anchors" else [119, 150],
                "excluded": read_control_exclusion(path, labels) if suite == "s4modes" else None,
                "pairs": list(itertools.combinations(labels, 2)),
                "tie_order": ["plain", "pad"] if pitch else labels,
                "production": "auto" if "auto" in labels else None,
                "input_artifacts": {str(file.relative_to(root)): digest(file) for file in root_files},
                "alternatives": alternatives,
            }
    manifest = {
        "version": 1,
        "provenance": provenance,
        "protocol": {
            "paired_blocks": PAIRS,
            "launches": LAUNCHES,
            "warmups": WARMUPS,
            "bootstrap_draws": DRAWS,
        },
        "cases": cases,
    }
    validate_manifest(manifest)
    for key, case in cases.items():
        if key.startswith("s4pitch/"):
            validate_pitch_binding(root, key, case)
    control_file = root / "s4controls/work.json"
    if control_file.exists():
        install_control_work(root, cases, control_file)
    if (root / "protocol.sha").exists():
        manifest["archived_protocol"] = digest(root / "protocol.sha")
    return manifest


def install_control_work(root, cases, control_file):
    for name, options in read(control_file).items():
        case = cases[f"s4anchors/{name}"]
        if set(options) != set(case["alternatives"]):
            raise ValueError(f"{name}: control ledger does not cover all tested choices")
        case["control_work_manifest"] = {str(control_file.relative_to(root)): digest(control_file)}
        directory = control_file.parent / name
        tie_files = [directory / "tie.json", directory / "tie.emission"]
        if all(file.is_file() for file in tie_files):
            tie_ledger, tie_emission = map(read, tie_files)
            case["control_work_manifest"].update(
                {str(file.relative_to(root)): digest(file) for file in tie_files}
            )
            (selection,) = tie_ledger["selection"]
            if tie_emission["status"] == "emitted" and selection["violations"] == "0":
                case["zero_penalty_ties"] = {
                    "cycles": float(selection["weighted_cycles"]),
                    "choices": [
                        label
                        for label in options
                        if selection_identity(tie_ledger)
                        == selection_identity(read(directory / f"{label}.json"))
                        and tie_emission == read(directory / f"{label}.emission")
                    ],
                }
        for label, work in options.items():
            alternative = case["alternatives"][label]
            evidence = control_file.parent / name / f"{label}.json"
            emitted = directory / f"{label}.emission"
            alternative["evidence"].update(
                {str(file.relative_to(root)): digest(file) for file in (evidence, emitted)}
            )
            alternative["capacity"] = work["vec_peaks"]
            alternative["forced"] = work["choices"]
            alternative["control_work"] = work
            if work["exclusions"] or not work["vec_peaks"] or not work["choices"]:
                alternative["control_work_unavailable"] = (
                    "No independently comparable priced choices"
                    if not work["choices"]
                    else "Replay did not establish checked and comparable work"
                )


def validate_manifest(manifest):
    splits = {}
    for key, case in manifest["cases"].items():
        family, split = case["family"], case["split"]
        if splits.setdefault(family, split) != split:
            raise ValueError(f"{family}: related configurations span fit and evaluation")
        variants = set(case["alternatives"])
        if set(case["tie_order"]) != variants or any(
            len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= variants for pair in case["pairs"]
        ):
            raise ValueError(f"{key}: invalid alternative order or contrast")


def verify_artifacts(root, key, case):
    case_artifacts = (
        case["input_artifacts"] | case.get("binding_artifacts", {}) | case.get("control_work_manifest", {})
    )
    for file, baseline in case_artifacts.items():
        if digest(root / file) != baseline:
            raise ValueError(f"{key}: changed input, reference or binding evidence {file}")
    for label, alt in case["alternatives"].items():
        if alt["correctness"] != [[0, True], [1, True]]:
            raise ValueError(f"{key}/{label}: both seeds must pass correctness")
        local = root / key / label
        required = {str(path.relative_to(root)) for path in local.glob("prebuilt/*.bin")}
        required |= {str(path.relative_to(root)) for path in local.glob("**/*.pto")}
        if not required or not required.issubset(alt["artifacts"]):
            raise ValueError(f"{key}/{label}: missing preflight binary or PTO digests")
        for file, baseline in (alt["artifacts"] | alt["evidence"]).items():
            if digest(root / file) != baseline:
                raise ValueError(f"{key}/{label}: artifact changed since preflight: {file}")


def schedule(manifest, suite, seed):
    rng = random.Random(seed)
    cases = [
        (key.split("/", 1)[1], list(case["alternatives"]))
        for key, case in sorted(manifest["cases"].items())
        if key.startswith(f"{suite}/") and not case["excluded"]
    ]
    rng.shuffle(cases)
    plan = {}
    for name, labels in cases:
        entries = [[label, i % 2, -1] for label in labels for i in range(WARMUPS)]
        for pair in range(PAIRS):
            block = labels * 2
            rng.shuffle(block)
            for order in (block, block[::-1]):
                for label in order:
                    offset = (len(entries) - len(labels) * WARMUPS) // LAUNCHES
                    entries.extend([[label, pair % 2, offset]] * LAUNCHES)
        plan[name] = entries
    return plan


def occurrence_timings(entries, labels, durations):
    """Validate a complete schedule and return pair/block/variant/duplicate timings."""
    warmup_count = len(labels) * WARMUPS
    if Counter(label for label, _, _ in entries[:warmup_count]) != Counter(
        dict.fromkeys(labels, WARMUPS)
    ) or any(seed not in (0, 1) or ordinal != -1 for _, seed, ordinal in entries[:warmup_count]):
        raise ValueError("Warmups do not match the protocol")
    data = np.zeros((PAIRS, 2, len(labels), 2))
    group_count = 2 * len(labels)
    if len(entries) != warmup_count + PAIRS * 2 * group_count * LAUNCHES or len(durations) != len(entries):
        raise ValueError("Incomplete timing schedule")
    for pair in range(PAIRS):
        block_orders = []
        for block in range(2):
            order = []
            occurrences = Counter()
            for slot in range(group_count):
                ordinal = (2 * pair + block) * group_count + slot
                start = warmup_count + ordinal * LAUNCHES
                label = entries[start][0]
                if (
                    label not in labels
                    or entries[start : start + LAUNCHES] != [[label, pair % 2, ordinal]] * LAUNCHES
                ):
                    raise ValueError(f"Invalid occurrence {ordinal}")
                copy = occurrences[label]
                if copy >= 2:
                    raise ValueError(f"More than two duplicates in pair {pair}, block {block}")
                data[pair, block, labels.index(label), copy] = np.median(
                    durations[start + 1 : start + LAUNCHES]
                )
                occurrences[label] += 1
                order.append(label)
            block_orders.append(order)
        if block_orders[0] != block_orders[1][::-1]:
            raise ValueError(f"Pair {pair} did not reverse the block")
    return data


def device_spans(log):
    from pypto.runtime.bench import _span_names  # noqa: PLC0415
    from simpler_setup.tools.strace_timing import parse_spans  # noqa: PLC0415

    name = _span_names()["device"]
    with log.open(errors="replace") as stream:
        spans = sorted((span for span in parse_spans(stream) if span.name == name), key=lambda span: span.inv)
    if (
        len({span.pid for span in spans}) != 1
        or any(span.dur <= 0 for span in spans)
        or any(right.inv != left.inv + 1 for left, right in itertools.pairwise(spans))
    ):
        raise ValueError(f"{log}: device span sequence is incomplete or multi-process")
    return spans


def verify_schedule(directory, manifest_hash):
    frozen = read(directory / "schedule.json")
    launch_hash = digest(directory / "launch.json")
    if frozen["manifest"] != manifest_hash or frozen["launch"] != launch_hash:
        raise ValueError(f"{directory}: launch plan and manifest differ from the frozen schedule")
    return launch_hash


def verify_job(root, directory, manifest, manifest_hash, binary_hashes):
    if (directory / "job.json").exists():
        job = read(directory / "job.json")
        if (
            job["manifest"] != manifest_hash
            or job["launch"] != verify_schedule(directory, manifest_hash)
            or job["hashes"] != digest(binary_hashes)
        ):
            raise ValueError(f"{directory}: dispatch provenance differs from the frozen schedule")
        return
    # Import legacy jobs only when their original launch and binary digests were locked.
    protocol = root / "protocol.sha"
    if not protocol.is_file() or digest(protocol) != manifest.get("archived_protocol"):
        raise ValueError(f"{directory}: missing frozen pre-dispatch protocol")
    digests = {
        tuple(Path(file).parts[-3:]): sha
        for sha, file in (line.split(maxsplit=1) for line in protocol.read_text().splitlines())
    }
    for file in (directory / "launch.json", binary_hashes):
        if digests.get(file.relative_to(root).parts) != digest(file):
            raise ValueError(f"{file}: digest differs from the frozen pre-dispatch protocol")


def collect_run(root, manifest, name, manifest_hash):
    result = {}
    for suite in sorted({key.split("/", 1)[0] for key in manifest["cases"]}):
        directory = root / suite / name
        plan = read(directory / "launch.json")
        expected = {
            key.split("/", 1)[1]
            for key, case in manifest["cases"].items()
            if key.startswith(f"{suite}/") and not case["excluded"]
        }
        if set(plan) != expected:
            raise ValueError(f"{directory}: timing cases differ from manifest eligible cases")
        span_objects = device_spans(directory / "runtime.log")
        spans = iter(span_objects)
        if len(span_objects) != sum(map(len, plan.values())):
            raise ValueError(f"{directory}: timing launch count differs from trace")
        archived = directory / "hash.json"
        if not archived.exists():
            archived = directory / "digests.json"
        if not archived.exists():
            raise ValueError(f"{directory}: missing archived pre-dispatch digests")
        verify_job(root, directory, manifest, manifest_hash, archived)
        run_artifacts = read(archived)
        logs = [directory / "job.json", root / suite / f"{name}.queue.log"]
        job = {str(file.relative_to(root)): digest(file) for file in logs if file.is_file()}
        for case, entries in plan.items():
            key = f"{suite}/{case}"
            definition = manifest["cases"][key]
            verify_artifacts(root, key, definition)
            for alt in definition["alternatives"].values():
                if any(
                    run_artifacts.get(file.split("/", 1)[1]) != expected
                    for file, expected in alt["artifacts"].items()
                ):
                    raise ValueError(f"{key}: timing artifacts differ from preflight")
            samples = [next(spans) for _ in entries]
            labels = list(definition["alternatives"])
            result[key] = {
                "labels": labels,
                "job": job,
                "samples": [
                    [label, seed, ordinal, span.pid, span.inv, span.dur]
                    for (label, seed, ordinal), span in zip(entries, samples, strict=True)
                ],
                "occurrences_us": occurrence_timings(
                    entries, labels, [span.dur / 1000 for span in samples]
                ).tolist(),
                "trace": {
                    "path": str((directory / "runtime.log").relative_to(root)),
                    "sha256": digest(directory / "runtime.log"),
                },
            }
    return result


def selected(ledger):
    return [(row["site"], row["id"]) for row in ledger.get("choice", ()) if row["probe_selected"] == "1"]


def selection_identity(ledger):
    choices = set(selected(ledger))
    return sorted(
        (row["site"], row["identity"])
        for row in ledger.get("binding_identity", ())
        if (row["site"], row["choice"]) in choices
    )


def validate_pitch_binding(root, key, case):
    """Reconcile the forced price differential with the measured authored writer."""
    directory = root / "s4bindings" / key.split("/", 1)[1]
    choices = {}
    for label, alternative in case["alternatives"].items():
        ledger = read(directory / f"{label}.json")
        emission = read(directory / f"{label}.emission")
        (selection,) = ledger["selection"]
        if selection["violations"] != "0" or emission["status"] != "emitted" or not emission["vec_peaks"]:
            raise ValueError(f"{key}/{label}: forced binding did not emit within capacity")
        choices[label] = selected(ledger)
        keys = {
            row["key"] for row in ledger["work_action"] if (row["site"], row["binding"]) in choices[label]
        }
        frequencies = {row["key"]: int(row["pricing_executions"]) for row in ledger["work_price"]}
        issues = [
            {
                field: int(row[field])
                for field in ("stride_bytes", "issue_lanes", "active_lanes", "panels", "repetitions")
            }
            | {"repetitions": int(row["repetitions"]) * frequencies[row["key"]]}
            for row in ledger["work_issue"]
            if row["key"] in keys and row["direction"] == "write" and row["mode"] == "block"
        ]
        if issues != alternative["issues"]:
            raise ValueError(f"{key}/{label}: replayed writer differs from authored measurement")
        alternative["forced"] = choices[label]
        alternative["capacity"] = emission["vec_peaks"]
        alternative["scores"]["current"] = float(selection["weighted_cycles"])
    case["binding_artifacts"] = {
        str(path.relative_to(root)): digest(path)
        for path in sorted(directory.iterdir())
        if path.suffix in {".json", ".emission", ".msgpack"}
    }
    plain, pad = (case["alternatives"][label]["scores"] for label in ("plain", "pad"))
    if not math.isclose(
        plain["current"] - pad["current"], 7 * (plain["scaled_legacy"] - pad["scaled_legacy"])
    ):
        raise ValueError(f"{key}: pricing and ordered work disagree")
    if selected(read(directory / "tie.json")) != choices["plain"]:
        raise ValueError(f"{key}: archived production tie is not plain")
    (case["production"],) = [
        label for label, choice in choices.items() if selected(read(directory / "solver.json")) == choice
    ]
    if case["production"] != min(
        case["tie_order"], key=lambda label: case["alternatives"][label]["scores"]["current"]
    ):
        raise ValueError(f"{key}: measured choices disagree with the archived production winner")


def stratified(rng, draws):
    # Adjacent pairs alternate matched input seeds. Resample each seed separately.
    return np.column_stack([rng.choice(np.arange(seed, PAIRS, 2), (draws, PAIRS // 2)) for seed in range(2)])


def contrasts(run, pairs, bootstrap):
    block = np.asarray(run["occurrences_us"])
    logs = np.log(block)
    average = block.mean(axis=(1, 3))
    log_average = logs.mean(axis=(1, 3))
    result = []
    for left, right in pairs:
        indices = [run["labels"].index(label) for label in (left, right)]
        # Pool the within-block duplicate noise for the two binaries in this contrast.
        noise = np.abs(logs[:, :, indices, 0] - logs[:, :, indices, 1])
        band = float(np.quantile(noise, 0.95))
        left_i, right_i = indices
        ratios = log_average[:, left_i] - log_average[:, right_i]
        lo, hi = np.quantile(ratios[bootstrap].mean(axis=1), [0.025, 0.975])
        result.append(
            {
                "pair": [left, right],
                "delta_us": float((average[:, left_i] - average[:, right_i]).mean()),
                "log_ratio": float(ratios.mean()),
                "log_ci95": [float(lo), float(hi)],
                "duplicate_noise_log_p95": band,
                "resolved": 1 if lo > band else -1 if hi < -band else 0,
            }
        )
    return average, result


def score_difference(case, left, right, model):
    return case["alternatives"][left]["scores"][model] - case["alternatives"][right]["scores"][model]


def fit_models(cases, primary):
    rows = [
        (case, pair)
        for key, case in cases.items()
        if case["split"] == "calibration" and not case["excluded"]
        for pair in primary[key]
    ]
    if not rows:
        raise ValueError("Calibration contains no complete comparisons")
    result = {}
    for model in MODELS:
        weighted = [
            (score_difference(case, *pair["pair"], model), pair["delta_us"], 1 / len(case["pairs"]))
            for case, pair in rows
        ]
        denominator = math.fsum(x * x * weight for x, _, weight in weighted)
        result[model] = (
            max(0.0, math.fsum(x * y * weight for x, y, weight in weighted) / denominator)
            if denominator
            else None
        )
    return result


def find_choice(case, model, scale):
    if scale is None or any(
        model not in option.get("scores", {}) for option in case["alternatives"].values()
    ):
        return None
    if model == "current":
        return case["production"]
    return min(case["tie_order"], key=lambda label: scale * case["alternatives"][label]["scores"][model])


def graph_metrics(case, run, pairs, scale, model, bootstrap):
    labels = run["labels"]
    mean = np.asarray(run["occurrences_us"]).mean(axis=(1, 3))
    chosen = find_choice(case, model, scale)
    if chosen is None:
        return None
    observed = mean.mean(axis=0)
    observations = mean[bootstrap].mean(axis=1)
    decision = labels.index(chosen)
    predicted = np.asarray([scale * score_difference(case, *pair["pair"], model) for pair in pairs])
    left, right = np.asarray([[labels.index(label) for label in pair["pair"]] for pair in pairs]).T
    absolute = np.abs(predicted - (observed[left] - observed[right]))
    error = np.abs(predicted - (observations[:, left] - observations[:, right])).mean(axis=1)
    lost = observations[:, decision] - observations.min(axis=1)
    # Count the graph once if another tested plan is independently established faster.
    wrong = any(
        (chosen == pair["pair"][0] and pair["confirmed"] == 1)
        or (chosen == pair["pair"][1] and pair["confirmed"] == -1)
        for pair in pairs
    )
    metrics = {
        "choice": chosen,
        "prediction_us": predicted.tolist(),
        "mae_us": float(absolute.mean()),
        "decision_loss_us": float(observed[decision] - observed.min()),
        "resolved_wrong_choice": wrong,
    }
    return metrics, np.column_stack((error, lost))


def control_choice(case, scores, model, scale):
    minimum = min(scores.values())
    tied = {
        label for label, score in scores.items() if math.isclose(minimum, score, abs_tol=1e-12, rel_tol=1e-12)
    }
    if len(tied) == 1:
        return next(iter(tied))
    work = {label: case["alternatives"][label]["control_work"] for label in tied}
    production = case["production"]
    zero = case.get("zero_penalty_ties", {})
    counts = {"current": "proxy", "scaled_legacy": "proxy", "full_issues": "full", "active_spacing": "active"}
    feature = counts[model]
    if (
        len({(row["cycles"], row["proxy"], row[feature]) for row in work.values()}) == 1
        and production in tied
    ):
        return production
    if model != "current" and all(
        (not scale or row[feature] == 0) and row["cycles"] - row["proxy"] == zero.get("cycles")
        for row in work.values()
    ):
        matched = tied.intersection(zero["choices"])
        if len(matched) == 1:
            return next(iter(matched))
    return None


def control_models(case, scales, timings, pairs):
    models = {}
    unavailable = {
        label: option.get("control_work_unavailable", "No checked candidate replay")
        for label, option in case["alternatives"].items()
        if "control_work" not in option or "control_work_unavailable" in option
    }
    if unavailable:
        return models, unavailable
    for model, scale in scales.items():
        if scale is None:
            continue
        scores = {}
        for label, option in case["alternatives"].items():
            work = option["control_work"]
            if model == "current":
                scores[label] = scale * work["cycles"]
            else:
                term = {
                    "scaled_legacy": work["proxy"] / 7,
                    "full_issues": work["full"],
                    "active_spacing": work["active"],
                }[model]
                scores[label] = scales["current"] * (work["cycles"] - work["proxy"]) + scale * term
        chosen = control_choice(case, scores, model, scale)
        if chosen is None:
            unavailable[model] = "Tied scores have no applicable solver-backed winner"
            continue
        models[model] = {
            "choice": chosen,
            "scores_us": scores,
            "prediction_us": [
                scores[left] - scores[right] for left, right in (pair["pair"] for pair in pairs)
            ],
            "decision_loss_us": timings[chosen] - min(timings.values()),
        }
    return models, unavailable


def analyze(manifest, primary, confirmation, scales, draws=DRAWS) -> dict[str, Any]:
    cases = manifest["cases"]
    rng = np.random.default_rng(1234)
    bootstrap = {key: stratified(rng, draws) for key, case in cases.items() if not case["excluded"]}
    initial = {
        key: contrasts(primary[key], cases[key]["pairs"], indexes)[1] for key, indexes in bootstrap.items()
    }
    held = {model: [] for model in MODELS}
    result = {}
    for key, case in cases.items():
        if case["excluded"]:
            result[key] = {"split": case["split"], "excluded": case["excluded"]}
            continue
        average, pairs = contrasts(confirmation[key], case["pairs"], bootstrap[key])
        run = confirmation[key]
        means = dict(zip(run["labels"], average.mean(axis=0).tolist(), strict=True))
        for pair, first in zip(pairs, initial[key], strict=True):
            pair["confirmed"] = pair["resolved"] if pair["resolved"] == first["resolved"] else 0
        record = {
            "split": case["split"],
            "primary": initial[key],
            "confirmation": pairs,
            "mean_block_us": means,
            "production": case["production"],
            "models": {},
        }
        if case["split"] == "control":
            record["models"], record["unavailable"] = control_models(case, scales, means, pairs)
            result[key] = record
            continue
        for model, scale in scales.items():
            scored = graph_metrics(case, run, pairs, scale, model, bootstrap[key])
            if scored is not None:
                record["models"][model] = scored[0]
                if case["split"] == "holdout":
                    held[model].append((key, *scored))
        result[key] = record

    summaries = {}
    reference = held["current"]
    if not reference:
        raise ValueError("No held-out graphs have comparable production scores")
    # Pair model differences by graph and within-graph seed draws, then resample whole graphs.
    selected_graphs = rng.integers(len(reference), size=(len(reference), draws))
    draw_index = np.arange(draws)
    for model, rows in held.items():
        if [key for key, *_ in rows] != [key for key, *_ in reference]:
            summaries[model] = {"available": False, "reason": "Held-out comparisons are incomplete"}
            continue
        diff = np.stack([candidate[2] - base[2] for candidate, base in zip(rows, reference, strict=True)])
        values = diff[selected_graphs, draw_index].mean(axis=0)
        bounds = np.quantile(values, [0.025, 0.975], axis=0)
        no_control_regression = True
        controls_available = True
        control_revisions = 0
        for control in ("lib/wy_fast", "lib/solve_tril", "lib/hc_pre"):
            reports = [r for key, r in result.items() if key.endswith("/" + control)]
            if len(reports) != 1 or model not in reports[0]["models"]:
                controls_available = False
                continue
            report = reports[0]
            chosen = report["models"][model]["choice"]
            production = report["production"]
            control_revisions += chosen != production
            no_control_regression &= all(
                not (
                    (pair["pair"] == [chosen, production] and pair["confirmed"] == 1)
                    or (pair["pair"] == [production, chosen] and pair["confirmed"] == -1)
                )
                for pair in report["confirmation"]
            )
        summaries[model] = {
            "available": True,
            "heldout_graphs": len(rows),
            "mae_us": float(np.mean([metrics["mae_us"] for _, metrics, _ in rows])),
            "decision_loss_us": float(np.mean([metrics["decision_loss_us"] for _, metrics, _ in rows])),
            "resolved_wrong_choices": sum(metrics["resolved_wrong_choice"] for _, metrics, _ in rows),
            "delta_mae_ci95_us": bounds[:, 0].tolist(),
            "delta_loss_ci95_us": bounds[:, 1].tolist(),
            "controls_available": controls_available,
            "evaluated_controls_without_resolved_regression": no_control_regression,
            "evaluated_control_selection_changes": control_revisions,
            "promote": bool((bounds[1] < 0).all() and controls_available and no_control_regression),
        }
    return {
        "analysis": {
            "draws": draws,
            "seed": 1234,
            "units": "microseconds",
            "calibration": "primary run only, one nonnegative through-origin scale per model",
            "evaluation": "independent confirmation, paired graphs and seed-stratified paired blocks",
            "collinear": ["current", "scaled_legacy"],
            "scope": "Matched writer penalties only. Unavailable combined work remains unpriced.",
        },
        "scales": scales,
        "models": summaries,
        "cases": result,
    }


def dispatch(root, manifest, suite, name, manifest_hash, queue_device=None):
    """Run one existing schedule on the queue assigned A5 with prebuilt binaries."""
    import torch  # noqa: PLC0415
    from pypto.backend import BackendType  # noqa: PLC0415
    from pypto.runtime import ChipWorker, ExecutionMode, RunConfig  # noqa: PLC0415
    from pypto.runtime._prebuilt import BuildKind, load_prebuilt  # noqa: PLC0415
    from pypto.runtime.bench import _capture_fd_stderr  # noqa: PLC0415
    from pypto.runtime.device_runner import _execute_on_device  # noqa: PLC0415
    from pypto.runtime.log_config import configure_log  # noqa: PLC0415

    directory = root / suite / name
    launch_hash = verify_schedule(directory, manifest_hash)
    plan = read(directory / "launch.json")
    device = int(os.environ["TASK_DEVICE"])
    if queue_device is not None and queue_device != device:
        raise ValueError("--device does not match the queue assigned TASK_DEVICE")
    device_config = RunConfig(
        device_id=device, backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD
    )
    hashes = {}
    for case, entries in plan.items():
        key = f"{suite}/{case}"
        definition = manifest["cases"][key]
        if definition["excluded"]:
            raise ValueError(f"{key}: excluded from timing")
        labels = list(definition["alternatives"])
        occurrence_timings(entries, labels, np.ones(len(entries)))
        verify_artifacts(root, key, definition)
        for alternative in definition["alternatives"].values():
            hashes.update({file.split("/", 1)[1]: sha for file, sha in alternative["artifacts"].items()})
    if (directory / "runtime.log").exists():
        raise ValueError(f"{directory}: raw trace already exists")
    write(directory / "hash.json", hashes)
    write(
        directory / "job.json",
        {
            "task_device": device,
            "provenance": manifest["provenance"],
            "manifest": manifest_hash,
            "launch": launch_hash,
            "hashes": digest(directory / "hash.json"),
        },
    )
    configure_log("timing")
    with _capture_fd_stderr(directory / "runtime.log"):
        entries_by_case = list(plan.items())
        for offset in range(0, len(entries_by_case), 8):
            with ChipWorker(config=device_config):
                for case, entries in entries_by_case[offset : offset + 8]:
                    path = root / suite / case
                    alternatives = manifest["cases"][f"{suite}/{case}"]["alternatives"]
                    prebuilt = {
                        label: load_prebuilt((path / label).resolve(), "a5", BuildKind.SINGLE_CHIP)["."][:2]
                        for label in alternatives
                    }
                    inputs = [
                        torch.load(file, map_location="cpu", weights_only=True) for file in input_files(path)
                    ]
                    for label, seed, _ in entries:
                        chip, kernel = prebuilt[label]
                        arguments = [
                            value.clone()
                            if isinstance(value, torch.Tensor)
                            else ctypes.c_float(value)
                            if isinstance(value, float)
                            else value
                            for value in inputs[seed]
                        ]
                        _execute_on_device(chip, arguments, "a5", kernel, device, config=device_config)
    for case in plan:
        key = f"{suite}/{case}"
        verify_artifacts(root, key, manifest["cases"][key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="prebuilt experiment root")
    parser.add_argument("--manifest", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    bind = commands.add_parser(
        "bind", help="capture checked pricing sidecars from prebuilt experiment sources"
    )
    bind.add_argument("suite", choices=("s4pitch", "s4anchors"))
    bind.add_argument("--case", help="capture a single case for inspection")
    bind.add_argument("--output", type=Path, required=True, help="new evidence directory")
    create = commands.add_parser("manifest", help="record artifacts, workload split and checked alternatives")
    create.add_argument("--provenance", type=Path, required=True)
    plan = commands.add_parser("schedule", help="write deterministic launch.json for a prebuilt job")
    runner = commands.add_parser("dispatch", help="dispatch a recorded job via TASK_DEVICE")
    for subparser in (plan, runner):
        subparser.add_argument("suite", choices=("s4pitch", "s4anchors", "s4modes"))
        subparser.add_argument("run")
    runner.add_argument("--device", type=int, help="device option appended by the reservation queue")
    plan.add_argument("--seed", required=True, type=int)
    collect = commands.add_parser("collect", help="validate, archive and reduce a device trace")
    collect.add_argument("run")
    collect.add_argument("--output", required=True, type=Path)
    fit = commands.add_parser("fit", help="freeze calibration scales using only the primary job")
    fit.add_argument("--primary", required=True, type=Path)
    fit.add_argument("--output", required=True, type=Path)
    report = commands.add_parser("analyze", help="score independent confirmation using frozen scales")
    report.add_argument("--primary", required=True, type=Path)
    report.add_argument("--confirmation", required=True, type=Path)
    report.add_argument("--fit", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "bind":
        from tests.benchmarks.auto_layout_a5_bindings import bind_suite  # noqa: PLC0415

        bind_suite(args.root, args.suite, args.case, args.output)
        return
    if args.command == "manifest":
        manifest = create_manifest(args.root, read(args.provenance))
        write(args.manifest, manifest)
        return
    manifest = read(args.manifest)
    validate_manifest(manifest)
    if args.command == "schedule":
        directory = args.root / args.suite / args.run
        if (directory / "launch.json").exists():
            raise ValueError(f"{directory}: launch plan already exists")
        write(directory / "launch.json", schedule(manifest, args.suite, args.seed))
        write(
            directory / "schedule.json",
            {
                "random_seed": args.seed,
                "manifest": digest(args.manifest),
                "launch": digest(directory / "launch.json"),
            },
        )
    elif args.command == "dispatch":
        dispatch(args.root, manifest, args.suite, args.run, digest(args.manifest), args.device)
    elif args.command == "collect":
        write(
            args.output,
            {
                "run": args.run,
                "manifest": digest(args.manifest),
                "cases": collect_run(args.root, manifest, args.run, digest(args.manifest)),
            },
        )
    elif args.command == "fit":
        primary = read(args.primary)
        if primary["manifest"] != digest(args.manifest):
            raise ValueError("Calibration archive must use the frozen manifest")
        cases = manifest["cases"]
        calibration = {
            key: contrasts(
                primary["cases"][key], case["pairs"], stratified(np.random.default_rng(1234), DRAWS)
            )[1]
            for key, case in cases.items()
            if case["split"] == "calibration"
        }
        write(args.output, {"primary": digest(args.primary), "scales": fit_models(cases, calibration)})
    elif args.command == "analyze":
        primary, confirmation = read(args.primary), read(args.confirmation)
        if primary["manifest"] != digest(args.manifest) or primary["manifest"] != confirmation["manifest"]:
            raise ValueError("Both timing archives must use the same frozen manifest")
        if primary["run"] == confirmation["run"] or any(
            primary["cases"][key]["trace"]["sha256"] == confirmation["cases"][key]["trace"]["sha256"]
            for key in primary["cases"]
        ):
            raise ValueError("Confirmation must use an independent timing job")
        fit = read(args.fit)
        if fit["primary"] != digest(args.primary):
            raise ValueError("Frozen scales use a different calibration archive")
        write(args.output, analyze(manifest, primary["cases"], confirmation["cases"], fit["scales"]))


if __name__ == "__main__":
    main()
