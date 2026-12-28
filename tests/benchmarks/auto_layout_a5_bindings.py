# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Compile-side evidence for the prebuilt A5 benchmark."""

import math
import re
from typing import Any

from pypto import backend, ir, passes
from pypto import language as pl
from pypto.ir.pass_manager import PassManager

from tests.auto_layout_cases import pipeline, probe_path
from tests.benchmarks.auto_layout_a5 import read, selected, write
from tests.benchmarks.auto_layout_coverage import (
    _emit,
    _forced_identities,
    _hardware_fit_exclusions,
    _profile_materialization,
    _read_program,
    _replay_inventory,
    _selected_work,
)


def bind_variant(probe, directory, snapshot, mode, label, strategy, overrides=(), profile="default"):
    bound = directory / f"{label}.ir"
    directory.mkdir(parents=True, exist_ok=True)
    ledger, error = _profile_materialization(
        probe, snapshot, "PyPTO", mode, bound, profile, strategy, overrides
    )
    if ledger is None or ledger["selection"][0]["violations"] != "0":
        raise ValueError(f"{snapshot}: invalid {label} binding: {error}")
    emission = _emit(_read_program(bound), "Ascend950", "PyPTO", mode, already_selected=True)
    if emission["status"] != "emitted":
        raise ValueError(f"{snapshot}: {label} did not emit: {emission}")
    write(directory / f"{label}.json", ledger)
    write(directory / f"{label}.emission", emission)
    return ledger, emission


def pitch_overrides(ledger, compact):
    """Bind the matched flat-input writer and its native NZ delivery."""
    (writer,) = {row["site"] for row in ledger["pointwise_output"]}
    (consumer,) = {row["site"] for row in ledger["demand"] if row["site"] != writer}
    (output,) = [
        row
        for row in ledger["pointwise_output"]
        if row["site"] == writer
        and row["block"] == "col_major"
        and row["compact"] == compact
        and all(
            source["block"] == "row_major"
            for source in ledger["pointwise_input"]
            if (source["site"], source["choice"]) == (writer, row["choice"])
        )
    ]
    (layout,) = [
        row["output_layout"]
        for row in ledger["choice"]
        if (row["site"], row["id"]) == (writer, output["choice"])
    ]
    (reader,) = [
        row["choice"] for row in ledger["demand"] if row["site"] == consumer and row["layout"] == layout
    ]
    return f"{writer}={output['choice']}", f"{consumer}={reader}"


def verify_forced(reference, ledger, overrides):
    sites, bindings, _, _ = _replay_inventory(reference)
    actual_sites, _, _, actual = _replay_inventory(ledger)
    expected = _forced_identities(overrides, sites, bindings)
    if actual_sites != sites or expected != {actual}:
        raise ValueError("Forced replay selected different structural bindings")


def bind_pitch(probe, source, output):
    # Strip only the one authored result declaration from the measurement fixture.
    original = (source / "plain.txt").read_text()
    authored, edits = re.subn(r"(\w+): pl\.Tile[^\n]*?( = pl\.tile\.mul\()", r"\1\2", original)
    if edits != 1:
        raise ValueError(f"{source}: expected one authored mul tile")
    snapshot = output / "snapshot.msgpack"
    output.mkdir(parents=True, exist_ok=True)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False):
        manager = PassManager.get_strategy(ir.OptimizationStrategy.AutoLayout)
        program = pipeline(manager.passes[: manager.pass_names.index("AutoLayout")]).run(
            pl.parse_program(authored)
        )
        ir.serialize_to_file(program, str(snapshot))
    ledger, _ = bind_variant(probe, output, snapshot, "tile", "solver", "solver")
    bind_variant(
        probe, output, snapshot, "tile", "tie", "solver", profile="vector.unstaggered_panel_address=0"
    )
    for label, compact in (("plain", "null"), ("pad", "row_plus_one")):
        overrides = pitch_overrides(ledger, compact)
        forced, _ = bind_variant(probe, output, snapshot, "tile", label, "forced", overrides)
        verify_forced(ledger, forced, overrides)
        if _selected_work(forced, float(forced["selection"][0]["weighted_cycles"])):
            raise ValueError(f"{source}: pitch comparison inserted an additional copy")


def summarize_control_work(ledger, emission) -> dict[str, Any]:
    cycles = float(ledger["selection"][0]["weighted_cycles"])
    choices = selected(ledger)
    keys = {row["key"] for row in ledger.get("work_action", ()) if (row["site"], row["binding"]) in choices}
    copies = set(_selected_work(ledger, cycles))
    keys.update(
        row["key"] for row in ledger.get("work_conversion", ()) if (row["identity"], row["step"]) in copies
    )
    weights = {
        row["key"]: int(row["pricing_executions"])
        for row in ledger.get("work_price", ())
        if row["key"] in keys
    }
    if keys != weights.keys():
        raise ValueError("Missing execution weight for a selected action or copy")
    proxy = sum(
        int(row["unstaggered_panel_addresses"]) * weights[row["key"]]
        for row in ledger.get("work_vector", ())
        if row["key"] in keys
    )
    issues = [
        [int(row[k]) for k in ("stride_bytes", "active_lanes", "issue_lanes", "panels")]
        + [weights[row["key"]] * int(row["repetitions"])]
        for row in ledger.get("work_issue", ())
        if row["key"] in keys and row["mode"] == "block" and row["direction"] == "write"
    ]
    unstaggered = [issue for issue in issues if issue[0] % 256 == 0]
    return {
        "cycles": cycles,
        "proxy": proxy,
        "full": sum(count for _, lanes, width, _, count in unstaggered if lanes == width),
        "active": math.fsum(
            count * (panels - 1) / 7 * lanes / width for _, lanes, width, panels, count in unstaggered
        ),
        "issues": issues,
        "exclusions": {key: value for key, value in _hardware_fit_exclusions(ledger).items() if key in keys},
        "keys": sorted(keys),
        "choices": choices,
        "vec_peaks": emission["vec_peaks"],
    }


def bind_control(probe, source, output, alternatives):
    snapshot = source / "auto.msgpack"
    ledger, emission = bind_variant(probe, output, snapshot, "buffer", "auto", "solver")
    production = _emit(_read_program(snapshot), "Ascend950", "PyPTO", "buffer")
    if production != emission:
        raise ValueError(f"{source}: probe winner materializes differently from production")
    result = {"auto": summarize_control_work(ledger, emission)}
    for label in alternatives:
        if label == "auto":
            continue
        overrides = ()
        if label != "default":
            request = read(source / f"{label}.json")
            overrides = tuple(
                f"{site}={choice}"
                for site, choice in (
                    selected(request)
                    if isinstance(request.get("choice", [None])[0], dict)
                    else [(row[0], row[1]) for row in request["choice"] if row[3] == "1"]
                )
            )
        strategy = "forced" if overrides else "declared"
        records, emitted = bind_variant(probe, output, snapshot, "buffer", label, strategy, overrides)
        work = summarize_control_work(records, emitted)
        if overrides:
            verify_forced(ledger, records, overrides)
        else:
            ordinary = _read_program(source / "default.msgpack")
            if _emit(ordinary, "Ascend950", "PyPTO", "buffer", already_selected=True) != emitted:
                work["exclusions"]["default"] = ["declared replay differs from measured Default lowering"]
        result[label] = work
    bind_variant(
        probe, output, snapshot, "buffer", "tie", "solver", profile="vector.unstaggered_panel_address=0"
    )
    return result


def bind_suite(root, suite, name, output):
    backend.set_backend_type(backend.BackendType.Ascend950)
    probe = probe_path()
    location = root / suite
    launch = read(location / "check/launch.json")
    if name is not None:
        launch = {name: launch[name]}
    output.mkdir(parents=True, exist_ok=False)
    controls = {}
    for case, entries in launch.items():
        if suite == "s4pitch":
            bind_pitch(probe, location / case, output / case)
        else:
            controls[case] = bind_control(
                probe, location / case, output / case, dict.fromkeys(row[0] for row in entries)
            )
    if controls:
        write(output / "work.json", controls)
