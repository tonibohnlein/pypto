# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Attribute emitted C++ guards for a serial, descriptor-preserving replay campaign.

The campaign JSON lists cases with function, worker_argument, cube, samples and
sources (planner names mapped to paths relative to the campaign file).
Only invoke the tool on trusted compiler artifacts.
"""

import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

from .sync_cpp_descriptors import HOST_DESCRIPTORS, PIPES, profile_descriptors, project_descriptors
from .sync_guard_attribution import (
    HOST_INSTRUMENTATION,
    GuardInventory,
    attribute_trace,
    describe_guards,
    instrument_guards,
)

_PAYLOAD_LABEL = re.compile(r'^E\("([^"]+)"')


def _build_projector(source: Path, function: str, output: Path, compiler: str, *, cube: bool):
    bindings, bounds, projected, effects = project_descriptors(source, function, cube=cube)
    payloads = {
        _PAYLOAD_LABEL.match(line)[1] for number, line in projected if effects.get(number) == "payload"
    }
    code, sites = instrument_guards(projected, effects)
    arity = len(bounds)
    source_text = (
        HOST_DESCRIPTORS
        + HOST_INSTRUMENTATION
        + "\nvoid run(I* args) {\n"
        + "\n".join(bindings + code)
        + "\n}\n"
        + f"int main() {{ I args[{max(arity, 1)}] = {{}}; std::cout << std::setprecision(17);\n"
        + f"for (int i = 0; i < {arity}; ++i) {{ if (!(std::cin >> args[i])) {{ return 1; }} }}\n"
        + "run(args); }\n"
    )
    output.with_suffix(".cc").write_text(source_text)
    start = time.perf_counter()
    subprocess.run(
        [compiler, "-std=c++17", "-g0", "-O0", str(output.with_suffix(".cc")), "-o", str(output)],
        check=True,
        timeout=60,
    )
    return bounds, sites, payloads, time.perf_counter() - start


def _profile(output: Path, args: list[int], sites: GuardInventory, payload_kinds: set[str], *, cube: bool):
    trace = subprocess.check_output(
        [str(output.resolve())],
        input=" ".join(map(str, args)),
        text=True,
        timeout=40,
    )
    tape, counts = attribute_trace(trace, sites, payload_kinds)
    payloads, frontier, profile = profile_descriptors(tape, cube=cube)
    return (
        payloads,
        frontier,
        {
            **counts,
            **profile,
            "payload_descriptor_sha256": hashlib.sha256("\n".join(payloads).encode()).hexdigest(),
            "event_tape_sha256": hashlib.sha256("\n".join(tape).encode()).hexdigest(),
        },
    )


def _compare(reference: tuple, candidate: tuple) -> dict:
    before, after = reference[0], candidate[0]
    if before != after:
        first = next(
            (i for i, (a, b) in enumerate(zip(before, after)) if a != b), min(len(before), len(after))
        )
        return {"status": "different payloads or views", "first_payload_difference": first}
    reference_extra, candidate_extra = Counter(), Counter()
    first = None
    for i, (old, new) in enumerate(zip(reference[1], candidate[1], strict=True)):
        for pipe, a, b in zip(PIPES, old, new, strict=True):
            if a != b and first is None:
                first = [i, pipe, a, b]
            if a > b:
                reference_extra[pipe] += a - b
            elif b > a:
                candidate_extra[pipe] += b - a
    return {
        "status": "matched payloads and views",
        "first_frontier_difference": first,
        "production_only_relations": dict(reference_extra),
        "candidate_only_relations": dict(candidate_extra),
    }


def _replay_case(case: dict, base: Path, output: Path, compiler: str) -> dict:
    builds = {}
    variants = {}
    for planner, path in case["sources"].items():
        if not re.fullmatch(r"[\w-]+", planner):
            raise ValueError(f"Invalid planner label {planner}")
        source = (base / path).resolve()
        host = output / planner
        bounds, sites, payloads, seconds = _build_projector(
            source,
            case["function"],
            host,
            compiler,
            cube=case["cube"],
        )
        builds[planner] = host, bounds, sites, payloads
        variants[planner] = {
            "source": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "emitted_cpp_bytes": source.stat().st_size,
            "host_projector_compile_seconds": seconds,
            "sites": describe_guards(sites),
            "totals": {"guard_evaluations": Counter(), "commands": Counter()},
        }
    samples = []
    with gzip.open(output / "payload-frontiers.jsonl.gz", "wt", encoding="utf-8") as frontiers:
        for args in case["samples"]:
            profiles = {}
            worker_argument = case["worker_argument"]
            worker = args[worker_argument] if worker_argument is not None else 0
            for planner, (host, bounds, sites, payloads) in builds.items():
                if len(args) != len(bounds):
                    raise ValueError(f"Expected {len(bounds)} scalar arguments for {planner}; got {args}")
                for value, (lo, hi) in zip(args, bounds, strict=True):
                    if not lo <= value <= min(hi, (1 << 63) - 1):
                        raise ValueError(f"Scalar argument {value} outside the replay ABI for {planner}")
                profile = _profile(host, args, sites, payloads, cube=case["cube"])
                profiles[planner] = profile
                for key, totals in variants[planner]["totals"].items():
                    totals.update(profile[2][key])
                frontiers.write(
                    json.dumps(
                        {
                            "planner": planner,
                            "worker": worker,
                            "args": args,
                            "frontiers": profile[1],
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            samples.append(
                {
                    "worker": worker,
                    "args": args,
                    "variants": {planner: profile[2] for planner, profile in profiles.items()},
                    "comparisons": {
                        planner: _compare(profiles["production"], profile)
                        for planner, profile in profiles.items()
                        if planner != "production"
                    },
                }
            )
    return {"function": case["function"], "variants": variants, "samples": samples, "pipes": PIPES}


def main() -> None:
    """Run the campaign and retain the attribution and per-issue frontiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    campaign = json.loads(args.campaign.read_text())
    compiler = shutil.which("g++")
    if compiler is None:
        raise FileNotFoundError("Emitted-C++ replay requires a host g++ installation")
    failed = False
    for name, case in campaign.items():
        if not re.fullmatch(r"[\w-]+", name):
            raise ValueError(f"Invalid case label {name}")
        output = args.output / name
        output.mkdir(parents=True, exist_ok=True)
        try:
            report = _replay_case(case, args.campaign.resolve().parent, output, compiler)
        except (KeyError, ValueError, subprocess.SubprocessError) as error:
            report = {"status": "failed", "reason": str(error)}
            failed = True
        else:
            report["status"] = "replayed"
        (output / "guards.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
        if report["status"] == "replayed":
            print(name, {planner: info["totals"] for planner, info in report["variants"].items()}, flush=True)
        else:
            print(name, report["reason"], flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
