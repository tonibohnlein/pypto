# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Inspect catalogue patterns on a pre-AllocateMemoryAddr Tile program (Ascend 910)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from pypto.pypto_core import ir, testing

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pypto.pypto_core.testing import (
        DsaAllocationInterval,
        DsaOperandAccess,
        DsaPairExplanation,
        DsaReusePenaltyEdge,
        DynamicStoreReport,
    )


class PairReport(TypedDict):
    intervals: list[int]
    pair_gate: str
    edge_origin: str
    existing_edges: list[DsaReusePenaltyEdge]
    edge_costs_at_offsets: list[int | None] | None
    patterns: list[dict[str, object]]
    enumeration_reason: str


class CatalogueReport(TypedDict):
    function: str
    intervals: list[DsaAllocationInterval]
    pairs: list[PairReport]
    structural_patterns: list[dict[str, object]]
    experimental_dynamic_store: DynamicStoreReport | None


def _is_store(access: DsaOperandAccess) -> bool:
    return (
        access["op"] == "tile.store"
        and access["position"] == "argument"
        and access["index"] == 0
        and access["issue_pipe"] == "MTE3"
        and access["phase"] == "read"
    )


def _is_load(access: DsaOperandAccess) -> bool:
    return (
        access["op"] == "tile.load"
        and access["position"] == "result"
        and access["issue_pipe"] == "MTE2"
        and access["effect"] == "write"
    )


def _pipe_pattern(old: DsaOperandAccess, new: DsaOperandAccess) -> str | None:
    if _is_store(old) and old["effect"] == "read":
        if _is_load(new):
            return "STORE_LOAD"
        if new["issue_pipe"] == "V" and new["effect"] == "write" and new["position"] == "result":
            return "STORE_VECTOR"
    if (
        _is_load(new)
        and old["issue_pipe"] == "V"
        and old["effect"] == "read"
        and old["position"] == "argument"
        and old["operand_role"] != "shape_descriptor"
    ):
        return "VECTOR_INPUT"
    return None


def _pair_patterns(explanation: DsaPairExplanation) -> list[dict[str, object]]:
    """Classify native frontier witnesses. Root pair membership alone does not prove a direction."""
    accesses = explanation["accesses"]
    findings: list[dict[str, object]] = []
    directions = [("legacy", d) for d in explanation["legacy_directions"]]
    directions.extend(("explicit_store", d) for d in explanation["explicit_store_directions"])
    if explanation["operand_role_direction"] is not None:
        directions.append(("operand_roles", explanation["operand_role_direction"]))
    for model, direction in directions:
        for witness in direction["witnesses"]:
            reason = witness["explicit_store_rule"] if model == "explicit_store" else witness["reason"]
            if reason == "not_evaluated":
                continue
            old, new = accesses[witness["old_access"]], accesses[witness["new_access"]]
            pattern = _pipe_pattern(old, new)
            if pattern is None:
                continue
            findings.append(
                {
                    "pattern": pattern,
                    "status": "frontier_candidate" if reason in ("candidate", "qualified") else "blocked",
                    "reason": reason,
                    "model": model,
                    "value_dependency": witness["value_dependency"],
                    "read_interval": old["interval"],
                    "write_interval": new["interval"],
                    "read_statement": old["statement"],
                    "write_statement": new["statement"],
                    "old_op": old["op"],
                    "new_op": new["op"],
                    "crossed_loop": witness["crossed_loop"],
                }
            )

    # Metadata alone cannot prove a physical footprint or a feasible successor. Keep the
    # actual bounds attached, including the native reason a tail could not be resolved.
    shape_updates = {
        a["interval"] for a in accesses if a["op"] == "tile.set_validshape" and a["effect"] == "metadata"
    }
    for store in accesses:
        if _is_store(store) and store["interval"] in shape_updates:
            findings.append(
                {
                    "pattern": "DYNAMIC_STORE",
                    "status": "metadata_on_store_root",
                    "reason": "requires_reaching_shape_and_handoff_proof",
                    "read_interval": store["interval"],
                    "read_statement": store["statement"],
                    "active_shape": store["valid_shape"],
                    "physical_footprint": store["physical_footprint"],
                }
            )
    return findings


def _edge_cost(edge: DsaReusePenaltyEdge, sizes: list[int], offsets: dict[int, int]) -> int | None:
    """Score paired half-open windows once, using the solver's whole-root fallback."""
    i, j = edge["first_interval"], edge["second_interval"]
    if i not in offsets or j not in offsets:
        return None
    windows = edge.get("windows") or [(0, sizes[i], 0, sizes[j])]
    overlaps = any(
        max(offsets[i] + a, offsets[j] + c) < min(offsets[i] + b, offsets[j] + d) for a, b, c, d in windows
    )
    return edge["cost"] if overlaps else 0


def inspect_program(
    program: ir.Program,
    function_name: str,
    pairs: Iterable[tuple[int, int]] = (),
    *,
    offsets: dict[int, int] | None = None,
    gm_ranges: list[tuple[int, int]] | None = None,
) -> CatalogueReport:
    """Explain requested interval pairs and report structural patterns once per function.

    The caller selects the backend. IDs come from get_dsa_allocation_plan; both the
    pair coverage and structural evidence refer to this pre-allocation function.
    Pass gm_ranges to run the experimental store analyzer under a checked fixture
    specialization. Each tuple describes a GM formal's base and byte length.
    Inspecting a program does not mutate it or install a compiler pass.
    """
    from pypto.tools._dsa_catalogue_structure import analyze_structure  # noqa: PLC0415

    function = program.get_function(function_name)
    if function is None:
        raise ValueError(f"Unknown function {function_name!r}")
    plan = testing.get_dsa_allocation_plan(function)
    count = len(plan["intervals"])
    sizes = [item["size"] for item in plan["intervals"]]
    if offsets is not None and any(i < 0 or i >= count or addr < 0 for i, addr in offsets.items()):
        raise ValueError("Placement offsets require valid interval IDs and nonnegative byte addresses")
    requested: set[tuple[int, int]] = set()
    for a, b in pairs:
        if min(a, b) < 0 or max(a, b) >= count or a == b:
            raise ValueError(f"Expected two distinct interval IDs in [0, {count}), got {(a, b)}")
        requested.add((min(a, b), max(a, b)))

    results: list[PairReport] = []
    for a, b in sorted(requested):
        explanation = testing.explain_dsa_reuse_penalties(function, a, b, program=program)
        edges = [
            edge
            for edge in explanation["production_edges"]
            if {edge["first_interval"], edge["second_interval"]} == {a, b}
        ]
        results.append(
            {
                "intervals": [a, b],
                "pair_gate": explanation["pair_gate"],
                "edge_origin": explanation["edge_origin"],
                "existing_edges": edges,
                "edge_costs_at_offsets": [_edge_cost(e, sizes, offsets) for e in edges]
                if offsets is not None
                else None,
                "patterns": _pair_patterns(explanation),
                "enumeration_reason": explanation["enumeration_reason"],
            }
        )
    report: CatalogueReport = {
        "function": function_name,
        "intervals": plan["intervals"],
        "pairs": results,
        "structural_patterns": analyze_structure(function, plan),
        "experimental_dynamic_store": None,
    }
    if gm_ranges is not None:
        report["experimental_dynamic_store"] = testing.recognize_dynamic_store(
            program, function_name, gm_ranges
        )
    return report


def main() -> None:
    from pypto import backend  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path, help="serialized pre-allocation PyPTO program")
    parser.add_argument("function")
    parser.add_argument("--pair", nargs=2, action="append", type=int, default=[], metavar=("OLD", "NEW"))
    parser.add_argument("--offset", nargs=2, action="append", type=int, metavar=("INTERVAL", "BYTES"))
    parser.add_argument("--experimental-store", action="store_true", help="include the test-only store proof")
    parser.add_argument(
        "--gm-range",
        nargs=2,
        action="append",
        type=int,
        metavar=("ADDRESS", "LENGTH"),
        help="known GM extent in formal order for the experimental fixture",
    )
    args = parser.parse_args()
    backend.set_backend_type(backend.BackendType.Ascend910)
    program = ir.deserialize(args.program.read_bytes())
    if not isinstance(program, ir.Program):
        parser.error("serialized input must contain an IR Program")
    parsed_ranges: list[list[int]] | None = args.gm_range
    if parsed_ranges and not args.experimental_store:
        parser.error("--gm-range requires --experimental-store")
    gm_ranges = (
        [(base, length) for base, length in (parsed_ranges or [])] if args.experimental_store else None
    )
    report = inspect_program(
        program,
        args.function,
        args.pair,
        offsets=dict(args.offset) if args.offset else None,
        gm_ranges=gm_ranges,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
