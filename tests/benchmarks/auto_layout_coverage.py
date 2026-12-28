# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Collect coverage from exact post-NormalizeCubeToVecReceipts Program snapshots.

Run with the worktree's Python package and built C++ unit tests. A CSV manifest
has columns case_id,target,path and optional planner,mode. Paths are relative
to the manifest. Use Ascend910 or Ascend950 for target, PyPTO/PtoAS/DsaRP for
planner, and buffer/tile for mode. Defaults match the standard pass context.

Register capture_after_infer(path) in a PassContext when running the normal
pipeline. The probe uses the supplied snapshot unchanged. It runs the current
analysis, instance builder and numeric solver, but never executes the kernel.
Use --emit to also run the production AutoLayout pass and lowering suffix
and record whether PTO generation succeeded for each distinct program.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pypto import backend, codegen
from pypto.backend.pto_backend import (
    _build_group_mapping,
    _generate_pto_bundle,
    _group_memory_planner,
    _with_device_helpers,
)
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import ir as _ir
from pypto.pypto_core import passes as _passes

from tests.auto_layout_cases import _VecFootprint

_COLUMNS = {
    "program": "target arch planner mode sites baseline bindings copies",
    "function": "region name planner lowering",
    "site": (
        "id region function function_type op boundary enclosing_site executions split_axis split_aiv "
        "independent_device_entry uses_pypto_planner buffer_may_select declared_access access access_failure "
        "target_registered "
        "has_typed_checker call_support call_support_reason ordinary_binding ordinary_bytes ordinary_alias "
        "scratch_unknown offered priced choices readable_result"
    ),
    "tensor": (
        "id definition_site result_slot name dtype shape valid_shape memory block scatter fractal "
        "compact initialized_shape fresh"
    ),
    "use": "site occurrence kind slot tensor initialized fixed workspace",
    "load_window": (
        "site slot source layout source_shape strides offsets shape valid_shape cache clamp bounded"
    ),
    "reduction": "site input axis scratch",
    "contraction": (
        "site left right left_axis right_axis extent accumulator bias left_scale right_scale "
        "init_condition batched"
    ),
    "ordinary_workspace": "site memory bytes",
    "diagnostic": (
        "site issue fixed_reason placement_failure tensor source target reader_site reader_occurrence"
    ),
    "plan": "label resolve_status copies unknown_scratch_regions",
    "memory_unknown": "plan region memory evidence count",
    "memory_blocker": "plan region memory evidence site",
    "limit": "region memory scope limit_bytes reservation_bytes",
    "pinned_domain": "region function",
    "capacity": "plan region memory limit_bytes peak_bytes status",
    "solve": "status numerically_feasible violations initial_cycles selected_cycles termination",
    "capacity_solve": "status feasible violations initial_cycles selected_cycles termination",
    "capacity_choice": "site id",
    "borrowed_copy": (
        "value source target protocol reservation_bytes covered_bytes readable_bytes "
        "weighted_cycles scratch_bytes"
    ),
    "choice": (
        "site id declared probe_selected output_layout modeled_cycles output_bytes alias_argument "
        "borrowed temporary_count"
    ),
    "action": "site choice step work lowering argument requires_writer modeled_cycles",
    "action_estimate": "site choice step setup_once recurring_cycles",
    "pointwise_input": (
        "site choice slot tensor dtype shape valid_shape memory block scatter fractal pitch_bytes compact"
    ),
    "pointwise_output": (
        "site choice slot tensor dtype shape valid_shape memory block scatter fractal pitch_bytes compact"
    ),
    "pointwise_work": (
        "site choice step row_iterations chunk_iterations predicates matrix_loads row_loads "
        "coefficient_loads gathers arithmetic scalar_operations flat_stores block_stores index_generations "
        "unstaggered_panel_addresses selects lane_rearrangements block_loads"
    ),
    "binding_identity": "site choice identity",
    "demand": "site choice value layout native",
    "copy_cost": "value source target weighted_cycles",
    "rate_profile": "snapshot profile",
    "selection": "mode violations weighted_cycles",
    "selected_copy": "binding backing users",
    "selected_copy_storage": "binding first last",
    "selected_copy_read": "binding site occurrence event",
    "reserve_c2v": "plan region reservation",
    "replay_limit": "region memory bytes reservation local",
    "replay_reservation_member": "region memory backing",
    "replay_pin": "site",
    "replay_boundary": "site occurrence value representation native rebind",
    "work_action": "snapshot key site binding step",
    "work_conversion": (
        "snapshot key value definition_site result_slot source target after retained step identity"
    ),
    "work_description": "snapshot key mode",
    "work_price": "snapshot key setup_once recurring_cycles executions pricing_executions weighted_cycles",
    "work_vector": (
        "snapshot key phase row_iterations chunk_iterations predicates matrix_loads row_loads "
        "coefficient_loads block_loads gathers scatters arithmetic scalar_operations flat_stores "
        "block_stores index_generations unstaggered_panel_addresses selects lane_rearrangements"
    ),
    "work_issue": (
        "snapshot key phase group slot direction mode element_bytes issue_lanes active_lanes panels "
        "stride_bytes repetitions"
    ),
    "work_fifo": (
        "snapshot key source target source_block target_block element_bytes payload_bytes bursts blocks "
        "source_gap_blocks target_gap_blocks source_stride_bytes target_stride_bytes"
    ),
    "copy": "tensor source target after executions output_bytes requires_writer",
    "retained_copy": "tensor source target after readers output_bytes weighted_cycles",
    "retained_copy_work": "tensor source target work weighted_cycles",
    "retained_copy_scratch": "tensor source target bytes first_action last_action",
    "retained_copy_external": (
        "tensor source target protocol reservation_bytes covered_bytes readable_bytes reader_site "
        "reader_occurrence release_after weighted_cycles"
    ),
}


def capture_after_infer(path: Path) -> _passes.CallbackInstrument:
    """Serialize the exact program produced by NormalizeCubeToVecReceipts."""

    def after_pass(pass_: _passes.Pass, program: _ir.Program) -> None:
        if pass_.get_name() == "NormalizeCubeToVecReceipts":
            path.parent.mkdir(parents=True, exist_ok=True)
            _ir.serialize_to_file(program, str(path))

    return _passes.CallbackInstrument(after_pass=after_pass, name="AutoLayoutCoverageCapture")


def _run(executable: Path, *args: str) -> str:
    return subprocess.run(
        [str(executable.resolve()), "--coverage", *args], check=True, text=True, capture_output=True
    ).stdout


def _inventory(output: str, source: str) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(output))
    rows = []
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{source} produced the wrong number of CSV columns on line {reader.line_num}")
        rows.append(row)
    return rows


def parse_records(output: str) -> dict[str, list[dict[str, str]]]:
    """Parse the probe's coverage records by column name."""
    records = defaultdict(list)
    for kind, *values in csv.reader(io.StringIO(output)):
        records[kind].append(dict(zip(_COLUMNS[kind].split(), values, strict=True)))
    return dict(records)


def _site_counts(records: dict[str, list[dict[str, str]]]) -> Counter[str]:
    diagnostics = defaultdict(set)
    for diagnostic in records.get("diagnostic", ()):
        diagnostics[diagnostic["site"]].add(diagnostic["issue"])
    counts = Counter()
    for site in records.get("site", ()):
        counts["all_sites"] += 1
        if not site["op"].startswith("tile."):
            continue
        counts["tile_sites"] += 1
        if site["access"]:
            counts["recognized_access"] += 1
        if site["priced"]:
            counts["priced_choices"] += int(site["priced"])
        choices = int(site["choices"])
        if not choices and site["readable_result"] == "1":
            counts["fixed_readable_results"] += 1
        if choices > 1:
            counts["selectable"] += 1
        elif choices == 1 and int(site["offered"]) == 1:
            counts["single_ordinary_offer"] += 1
        elif choices == 1:
            counts["ordinary_after_filtering"] += 1
        elif "price" in diagnostics[site["id"]]:
            counts["fixed_missing_price"] += 1
        elif site["offered"] == "0":
            counts["fixed_no_offers"] += 1
        else:
            counts["fixed_other"] += 1
    return counts


def _configuration_counts(records: dict[str, list[dict[str, str]]]) -> dict[str, int]:
    selected = {(row["site"], row["id"]) for row in records.get("choice", ()) if row["probe_selected"] == "1"}
    configured = [row for row in records.get("action", ()) if row["requires_writer"] == "1"]
    return {
        "configured_operations": len(configured),
        "selected_configured_operations": sum((row["site"], row["choice"]) in selected for row in configured),
        "bounded_copy_candidates": sum(row["requires_writer"] == "1" for row in records.get("copy", ())),
    }


def _read_cases(manifest: Path) -> list[dict[str, str]]:
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"case_id", "target", "path"} <= set(reader.fieldnames or ()):
            raise ValueError("Manifest requires case_id,target,path columns")
        cases = list(reader)
    case_ids = [case["case_id"] for case in cases]
    if not cases or any(not case_id for case_id in case_ids) or len(set(case_ids)) != len(case_ids):
        raise ValueError("Manifest requires nonempty, unique case IDs")
    return cases


def _emit(
    program: _ir.Program, target: str, planner: str, mode: str, *, already_selected: bool = False
) -> dict[str, Any]:
    """Observe production emission independently of diagnostic solver choices."""
    planners = {
        "PyPTO": _passes.MemoryPlanner.PYPTO,
        "PtoAS": _passes.MemoryPlanner.PTOAS,
        "DsaRP": _passes.MemoryPlanner.DSA_RP,
    }
    prior = backend.get_backend_type() if backend.is_backend_configured() else None
    try:
        backend.reset_for_testing()
        backend.set_backend_type(backend.BackendType.__members__[target])
        with _passes.PassContext([], memory_planner=planners[planner], enable_buffer_ir=mode == "buffer"):
            manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
            suffix = _passes.PassPipeline()
            start = manager.pass_names.index("AutoLayout") + int(already_selected)
            for item in manager.passes[start:]:
                suffix.add_pass(item)
            lowered = suffix.run(program)
            groups, singles = _build_group_mapping(lowered)
            units = [
                *((name, entries, True) for name, entries in groups.items()),
                *((entry.name, [entry], False) for entry in singles),
            ]
            if not units:
                return {"status": "no_device_functions"}
            generator = codegen.PTOCodegen()
            generator.set_scalar_offset_program(lowered)
            hashes = []
            peaks = []
            helper_count = 0
            for name, entries, grouped in sorted(units, key=lambda unit: unit[0]):
                unit = _ir.Program(_with_device_helpers(entries, lowered), name, lowered.span)
                caller, helpers, _ = _generate_pto_bundle(
                    unit,
                    generator=generator,
                    skip_ptoas=False,
                    emit_source_loc=False,
                    is_group=grouped,
                    memory_planner=_group_memory_planner(entries, planners[planner])
                    if grouped
                    else planners[planner],
                )
                if not caller.strip():
                    return {"status": "empty_caller", "unit": name}
                footprint = _VecFootprint()
                footprint.visit_program(unit)
                peaks.append(
                    {"entries": [entry.name for entry in entries], "vec_bytes": footprint.high_water}
                )
                sources = (caller, *(helper.source for helper in helpers))
                hashes.append((name, [hashlib.sha256(source.encode()).hexdigest() for source in sources]))
                helper_count += len(helpers)
            return {"status": "emitted", "helpers": helper_count, "pto_sha256": hashes, "vec_peaks": peaks}
    except (RuntimeError, ValueError, TypeError) as error:
        return {"status": "failed", "reason": str(error)}
    finally:
        backend.reset_for_testing()
        if prior is not None:
            backend.set_backend_type(prior)


def collect(manifest: Path, cpp_dir: Path, *, emit: bool = False) -> dict[str, Any]:
    """Audit registry coverage and report deduplicated captured programs."""
    analysis = cpp_dir / "pypto_auto_layout_analysis_test"
    backend_test = cpp_dir / "pypto_backend_extension_test"
    access = _inventory(_run(analysis), analysis.name)
    registrations = _inventory(_run(backend_test), backend_test.name)
    probe = cpp_dir / "pypto_auto_layout_instance_test"
    # A structural hash identifies buckets. Confirm equality so hash collisions
    # cannot hide a distinct program. Unsupported fields fall back to byte equality.
    seen = defaultdict(list)
    programs = []
    counts = defaultdict(Counter)
    for case in _read_cases(manifest):
        case_id = case["case_id"]
        target = case["target"]
        planner = case.get("planner") or "PyPTO"
        mode = case.get("mode") or "buffer"
        path = manifest.parent / case["path"]
        data = path.read_bytes()
        program = _ir.deserialize(data)
        if not isinstance(program, _ir.Program):
            raise ValueError(f"{case_id} requires a post-NormalizeCubeToVecReceipts Program")
        try:
            identity = _ir.structural_hash(program, enable_auto_mapping=True)
            comparison = "structural"
        except _ir.StructuralComparisonUnsupported:
            identity = data
            comparison = "byte_equal"
        bucket = seen[target, planner, mode, identity]
        duplicate = next(
            (
                index
                for previous, index in bucket
                if comparison == "byte_equal"
                or _ir.structural_equal(program, previous, enable_auto_mapping=True)
            ),
            None,
        )
        case_info = {
            "id": case_id,
            "input": case["path"],
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        if duplicate is not None:
            programs[duplicate]["cases"].append(case_info)
            continue
        try:
            records = parse_records(_run(probe, target, str(path), planner, mode))
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Coverage probe failed for {case_id}\n{error.stderr}") from error
        bucket.append((program, len(programs)))
        programs.append(
            {
                "cases": [case_info],
                "comparison": comparison,
                "configuration_counts": _configuration_counts(records),
                "emission": _emit(program, target, planner, mode) if emit else {"status": "unobserved"},
                "records": records,
            }
        )
        counts[target].update(_site_counts(records))
    return {
        "public_tile_access": access,
        "target_tile_registrations": registrations,
        "case_count": sum(len(program["cases"]) for program in programs),
        "distinct_program_count": len(programs),
        "site_counts_by_target": dict(counts),
        "selection_scope": "numeric probe; capacity results are separate",
        "emission_observed": emit,
        "programs": programs,
    }


_INFEASIBLE_ASSIGNMENT = (
    "Assignment violates numeric layout constraints",
    "Cannot resolve selected assignment:",
    "Selected assignment changes a pinned allocation domain",
    "Cannot prove selected assignment capacity:",
    "Materializer rejected the selected assignment",
)


def _profile_materialization(probe, snapshot, planner, mode, path, profile, strategy, overrides=()):
    result = subprocess.run(
        [
            str(probe.resolve()),
            "--materialize",
            "Ascend950",
            str(snapshot),
            planner,
            mode,
            str(path),
            "profile",
            profile,
            strategy,
            *overrides,
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        if strategy == "forced" and any(message in result.stderr for message in _INFEASIBLE_ASSIGNMENT):
            return None, result.stderr.strip()
        raise ValueError(result.stderr.strip())
    return parse_records(result.stdout), None


def _replay_inventory(records):
    bindings = defaultdict(dict)
    mapping = {}
    for row in records.get("binding_identity", ()):
        site, choice, identity = row["site"], row["choice"], row["identity"]
        if identity in bindings[site]:
            raise ValueError(f"Duplicate structural binding identity {identity}")
        bindings[site][identity] = choice
        mapping[site, choice] = identity
    sites = tuple(sorted(bindings, key=int))
    required = {"work_action", "work_description", "work_price"}
    if sites and not required <= records.keys():
        raise ValueError("Missing candidate work records")

    def assignment(field):
        chosen = {row["site"]: row["id"] for row in records.get("choice", ()) if row[field] == "1"}
        return tuple(mapping[site, chosen[site]] for site in sites)

    return sites, bindings, assignment("declared"), assignment("probe_selected")


def _physical_signature(records):
    signature = {}
    for kind in ("replay_limit", "replay_reservation_member", "replay_pin", "replay_boundary"):
        signature[kind] = sorted(tuple(row.values()) for row in records.get(kind, ()))
    signature["copies"] = sorted((row["identity"], row["step"]) for row in records.get("work_conversion", ()))
    return signature


def _forced_identities(forced, sites, reference):
    if not forced:
        return set()
    items = [item.split("=", 1) for item in forced]
    if len(items) != len(sites) or set(dict(items)) != set(sites):
        raise ValueError("Forced replay requires exactly one reference choice per site")
    by_id = {(site, index): identity for site in sites for identity, index in reference[site].items()}
    requested = dict(items)
    return {tuple(by_id[site, requested[site]] for site in sites)}


def _selected_work(ledger, cycles):
    selected = {(row["site"], row["id"]) for row in ledger.get("choice", ()) if row["probe_selected"] == "1"}
    actions = [
        row["key"] for row in ledger.get("work_action", ()) if (row["site"], row["binding"]) in selected
    ]
    copies = ledger.get("copy", ())
    conversions = defaultdict(list)
    for row in ledger.get("work_conversion", ()):
        if row["retained"] == "0":
            conversions[row["value"], row["source"], row["target"], row["after"]].append(row)
    selected_copies = {}
    for row in ledger.get("selected_copy", ()):
        index = int(row["binding"])
        if index < len(copies):  # Retained ordinary copies have no numerical price.
            copy = copies[index]
            for conversion in conversions[copy["tensor"], copy["source"], copy["target"], copy["after"]]:
                selected_copies[conversion["key"]] = conversion["identity"], conversion["step"]
    prices = {row["key"]: row for row in ledger.get("work_price", ())}
    computed = math.fsum(float(prices[key]["weighted_cycles"]) for key in (*actions, *selected_copies))
    if not math.isclose(computed, cycles, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"Work ledger has total {computed}, while the assignment has score {cycles}")
    return sorted(selected_copies.values())


def _hardware_fit_exclusions(ledger):
    exclusions = defaultdict(set)
    for row in ledger.get("work_description", ()):
        if row["mode"] in ("unavailable", "vector_counts_only"):
            exclusions[row["key"]].add("unavailable_accesses")
    input_values = defaultdict(list)
    for row in ledger.get("pointwise_input", ()):
        input_values[row["site"], row["choice"]].append(row["tensor"])
    for row in ledger.get("work_action", ()):
        values = input_values[row["site"], row["binding"]]
        if len(values) != len(set(values)):
            exclusions[row["key"]].add("ordered_repeated_loads_may_coalesce")
    accesses = defaultdict(list)
    for row in ledger.get("work_issue", ()):
        accesses[row["key"]].append(row)
    for key, rows in accesses.items():
        widths = {row["element_bytes"] for row in rows}
        if len(widths) > 1 and any(row["direction"] == "read" and row["mode"] == "block" for row in rows):
            exclusions[key].add("mixed_width_block_load_legalization")
    return {key: sorted(reasons) for key, reasons in exclusions.items()}


def _read_program(path: Path) -> _ir.Program:
    program = _ir.deserialize_from_file(str(path))
    if not isinstance(program, _ir.Program):
        raise ValueError(f"{path}: expected a Program snapshot")
    return program


def _replay_assignment(probe, snapshot, output, planner, mode, profile, sites, bindings, assignment):
    overrides = tuple(
        f"{site}={bindings[site][identity]}" for site, identity in zip(sites, assignment, strict=True)
    )
    strategy = "forced" if overrides else "declared"
    ledger, error = _profile_materialization(
        probe, snapshot, planner, mode, output, profile, strategy, overrides
    )
    if ledger is None:
        return {"status": "infeasible", "reason": error}
    actual_sites, _, _, actual = _replay_inventory(ledger)
    if actual_sites != sites or actual != assignment:
        raise ValueError("Forced replay returned different structural bindings")
    (selection,) = ledger["selection"]
    emitted = _emit(_read_program(output), "Ascend950", planner, mode, already_selected=True)
    if emitted["status"] != "emitted":
        raise ValueError(f"Replay did not emit: {emitted}")
    cycles = float(selection["weighted_cycles"])
    return {
        "status": "feasible",
        "cycles": cycles,
        "capacity": ledger.get("capacity", []),
        "priced_copies": _selected_work(ledger, cycles),
        "emission": emitted,
    }


def _check_solver_minimum(comparisons, sites, winner, records, label):
    selected = dict(zip(sites, winner, strict=True))
    (expected,) = records["selection"]
    (actual,) = [row[label] for row in comparisons if row["assignment"] == selected]
    if actual["status"] != "feasible":
        raise ValueError(f"{label} solver winner could not be replayed")
    if actual["cycles"] != float(expected["weighted_cycles"]):
        raise ValueError(f"{label} solver winner changed score during replay")
    observed_minimum = min(row[label]["cycles"] for row in comparisons if row[label]["status"] == "feasible")
    if not math.isclose(observed_minimum, actual["cycles"], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"{label} solver selected a higher-priced assignment")
    return actual


def replay_profiles(
    probe: Path,
    snapshot: Path,
    output: Path,
    profile: str,
    *,
    planner: str = "PyPTO",
    mode: str = "tile",
    exhaustive_limit: int = 256,
    forced: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Replay identical checked bindings under production and experimental A5 rates."""
    if exhaustive_limit < 0:
        raise ValueError("exhaustive_limit must be nonnegative")
    output.mkdir(parents=True, exist_ok=True)
    profiles = ("default", profile)
    inventories = []
    inputs = []
    for label, rates in zip(("reference", "candidate"), profiles, strict=True):
        records, _ = _profile_materialization(
            probe, snapshot, planner, mode, output / f"{label}_selected.msgpack", rates, "solver"
        )
        inputs.append(records)
        inventories.append(_replay_inventory(records))
    sites, reference, declared, old_winner = inventories[0]
    candidate_sites, candidate, new_declared, new_winner = inventories[1]
    if (
        sites != candidate_sites
        or new_declared != declared
        or any(sorted(reference[site]) != sorted(candidate[site]) for site in sites)
        or _physical_signature(inputs[0]) != _physical_signature(inputs[1])
    ):
        raise ValueError("Rate profile changed binding identities or physical constraints")

    assignments = _forced_identities(forced, sites, reference)
    assignments.update((declared, old_winner, new_winner))
    dimensions = [sorted(reference[site]) for site in sites]
    complete = math.prod(map(len, dimensions)) <= exhaustive_limit
    if complete:
        assignments.update(itertools.product(*dimensions))

    comparisons = []
    for index, assignment in enumerate(sorted(assignments)):
        before, after = [
            _replay_assignment(
                probe,
                snapshot,
                output / f"{index}_{name}.msgpack",
                planner,
                mode,
                rates,
                sites,
                bindings,
                assignment,
            )
            for name, rates, bindings in zip(
                ("reference", "candidate"), profiles, (reference, candidate), strict=True
            )
        ]
        if before["status"] != after["status"]:
            raise ValueError("Replay changed assignment feasibility")
        if before["status"] == "feasible":
            if any(before[key] != after[key] for key in ("capacity", "priced_copies", "emission")):
                raise ValueError("Replay changed capacity or emitted PTO for identical bindings")
            if profile == "default" and before["cycles"] != after["cycles"]:
                raise ValueError("Default replay changed the assignment price")
        comparisons.append(
            {"assignment": dict(zip(sites, assignment, strict=True)), "reference": before, "candidate": after}
        )
    reference_winner = _check_solver_minimum(comparisons, sites, old_winner, inputs[0], "reference")
    candidate_winner = _check_solver_minimum(comparisons, sites, new_winner, inputs[1], "candidate")
    if profile == "default" and reference_winner["cycles"] != candidate_winner["cycles"]:
        raise ValueError("Default replay changed the solver minimum")
    production = _emit(_read_program(snapshot), "Ascend950", planner, mode)
    if production["status"] != "emitted":
        raise ValueError(f"Production replay snapshot did not emit: {production}")
    return {
        "snapshot": str(snapshot),
        "profile": profile,
        "exhaustive": complete,
        "reference_ledger": inputs[0],
        "candidate_ledger": inputs[1],
        "comparisons": comparisons,
        "hardware_fit_exclusions": _hardware_fit_exclusions(inputs[0]),
        "production_emission": production,
        "production_matches_reference_winner": production == reference_winner["emission"],
    }


def main() -> None:
    """Read a case manifest or replay one captured A5 snapshot and write JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--cpp-dir", type=Path, default=Path("build/tests/ut/cpp"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--emit", action="store_true", help="Also run production lowering and PTO emission")
    parser.add_argument(
        "--replay-profile", help="Replay an A5 snapshot under a profile instead of reading a manifest"
    )
    parser.add_argument("--planner", default="PyPTO")
    parser.add_argument("--mode", choices=("tile", "buffer"), default="tile")
    parser.add_argument("--exhaustive-limit", type=int, default=256)
    parser.add_argument(
        "--force", action="append", default=[], help="Reference SITE=CHOICE for one complete assignment"
    )
    args = parser.parse_args()
    if args.replay_profile is not None:
        report = replay_profiles(
            args.cpp_dir / "pypto_auto_layout_instance_test",
            args.manifest,
            args.output.with_suffix(".plans"),
            args.replay_profile,
            planner=args.planner,
            mode=args.mode,
            exhaustive_limit=args.exhaustive_limit,
            forced=tuple(args.force),
        )
    else:
        report = collect(args.manifest, args.cpp_dir, emit=args.emit)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
