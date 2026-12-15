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

from pypto._function_attrs import BUFFER_IR_SELECTED_ATTR
from pypto.pypto_core import ir, passes, testing

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pypto.pypto_core.testing import (
        DsaAllocationInterval,
        DsaOperandAccess,
        DsaPairExplanation,
        DsaPlacementReport,
        DsaReusePenaltyEdge,
    )


class PairReport(TypedDict):
    intervals: list[int]
    pair_gate: str
    edge_origin: str
    existing_edges: list[DsaReusePenaltyEdge]
    edge_costs_at_offsets: list[int | None] | None
    patterns: list[dict[str, object]]
    enumeration_reason: str


class _CataloguePlacement(TypedDict, total=False):
    placement: DsaPlacementReport


class CatalogueReport(_CataloguePlacement):
    function: str
    intervals: list[DsaAllocationInterval]
    pairs: list[PairReport]
    structural_patterns: list[dict[str, object]]
    production_edges: list[DsaReusePenaltyEdge]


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
    if explanation["edge_origin"] == "dynamic_store":
        findings.append({"pattern": "DYNAMIC_STORE", "status": "production_preference"})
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
    explain_placement: bool = False,
) -> CatalogueReport:
    """Explain requested interval pairs and report structural patterns once per function.

    The caller selects the backend. IDs come from get_dsa_allocation_plan; both the
    pair coverage and structural evidence refer to this pre-allocation function.
    Production edges use the same caller information as AllocateMemoryAddr.
    With explain_placement, the report includes the allocator's selected offsets
    and objective. The supplied offsets only score requested pairs hypothetically.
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

    decision = None
    if explain_placement:
        with passes.PassContext(
            [],
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=bool(function.attrs.get(BUFFER_IR_SELECTED_ATTR, False)),
        ):
            decision = testing.get_dsa_allocation_decision(function, program)
    production_edges = decision["production_edges"] if decision is not None else None

    results: list[PairReport] = []
    ordered = sorted(requested)
    explanations = testing.explain_dsa_reuse_penalties_batch(function, ordered, program=program)
    if production_edges is None and explanations:
        production_edges = explanations[0]["production_edges"]
    by_pair = {(e["first_interval"], e["second_interval"]): e for e in production_edges or []}
    for (a, b), explanation in zip(ordered, explanations, strict=True):
        edges = [by_pair[a, b]] if (a, b) in by_pair else []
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
    if production_edges is None:
        production_edges = testing.recognize_dsa_reuse_penalties(function, program=program)
    report: CatalogueReport = {
        "function": function_name,
        "intervals": plan["intervals"],
        "pairs": results,
        "structural_patterns": analyze_structure(function, plan),
        "production_edges": production_edges,
    }
    if decision is not None:
        report["placement"] = decision["placement"]
    return report


def main() -> None:
    from pypto import backend  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path, help="serialized pre-allocation PyPTO program")
    parser.add_argument("function")
    parser.add_argument("--pair", nargs=2, action="append", type=int, default=[], metavar=("OLD", "NEW"))
    parser.add_argument(
        "--offset",
        nargs=2,
        action="append",
        type=int,
        metavar=("INTERVAL", "BYTES"),
        help="score requested pairs at hypothetical byte offsets",
    )
    parser.add_argument(
        "--explain-placement", action="store_true", help="include the production DSA-RP placement decision"
    )
    args = parser.parse_args()
    backend.set_backend_type(backend.BackendType.Ascend910)
    program = ir.deserialize(args.program.read_bytes())
    if not isinstance(program, ir.Program):
        parser.error("serialized input must contain an IR Program")
    report = inspect_program(
        program,
        args.function,
        args.pair,
        offsets=dict(args.offset) if args.offset else None,
        explain_placement=args.explain_placement,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
