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
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pypto import backend, codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import ir as _ir
from pypto.pypto_core import passes as _passes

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


def _emit(program: _ir.Program, target: str, planner: str, mode: str) -> dict[str, Any]:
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
            for item in manager.passes[manager.pass_names.index("AutoLayout") :]:
                suffix.add_pass(item)
            lowered = suffix.run(program)
            functions = [
                func
                for func in lowered.functions.values()
                if _ir.is_incore_type(func.func_type) or func.func_type == _ir.FunctionType.VF
            ]
            if not functions:
                return {"status": "no_device_functions"}
            bundle = codegen.PTOCodegen().generate_bundle(
                _ir.Program(functions, lowered.name, lowered.span), emit_source_loc=False
            )
            if not bundle.caller_source.strip():
                return {"status": "empty_caller"}
            return {"status": "emitted", "helpers": len(bundle.helpers)}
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


def main() -> None:
    """Read a case manifest and write the coverage report as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--cpp-dir", type=Path, default=Path("build/tests/ut/cpp"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--emit", action="store_true", help="Also run production lowering and PTO emission")
    args = parser.parse_args()
    report = collect(args.manifest, args.cpp_dir, emit=args.emit)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
