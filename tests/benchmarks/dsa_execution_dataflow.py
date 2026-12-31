# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Measure pre-allocation pending sets on a pypto-lib JIT entry point.

Put the model directory on PYTHONPATH and run this file with the module
and JIT entry names. Each invocation uses a fresh process for model imports.
"""

from __future__ import annotations

import argparse
import importlib
import json

from pypto import backend, ir, passes, testing
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


def _summarize(report: testing._DsaExecutionReport, run: testing._DsaPendingRun) -> dict:
    # Pair enumeration belongs to this offline measurement, never to the solver.
    summary = {k: v for k, v in run.items() if k != "pending"}
    if run["over_budget"]:
        return summary
    accesses = report["accesses"]
    intervals = report["intervals"]
    excluded = set(report["excluded"])
    pairs: set[tuple[int, int]] = set()
    counts = {"read": 0, "write": 0}
    pending = unresolved = 0
    for incoming in accesses:
        if incoming["direction"] != "write" or incoming["space"] == ir.MemorySpace.DDR:
            continue
        row = run["pending"].get(incoming["site"])
        if row is None:
            continue
        bits = int.from_bytes(row, "little")
        pending += bits.bit_count()
        while bits:
            lowest = bits & -bits
            old = accesses[lowest.bit_length() - 1]
            bits ^= lowest
            if old["space"] == ir.MemorySpace.DDR:
                continue
            src, dst = old["interval"], incoming["interval"]
            if src is None or dst is None or old["space"] is None or incoming["space"] is None:
                unresolved += 1
                continue
            if src == dst or old["space"] != incoming["space"]:
                continue
            pair = (min(src, dst), max(src, dst))
            # The strict problem also excludes pipeline-only separations.
            # Reads at p precede definitions at p. Two definitions at p overlap.
            a, b = intervals[src], intervals[dst]
            if pair in excluded or a[0] == b[0] or (a[1] > b[0] and b[1] > a[0]):
                continue
            pairs.add(pair)
            counts[old["direction"]] += 1
    return dict(
        summary,
        pending_ids=pending,
        unresolved=unresolved,
        pairs=len(pairs),
        war=counts["read"],
        waw=counts["write"],
    )


def main() -> None:
    """Specialize one kernel and analyze the captured DSA-RP allocation input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("entry")
    parser.add_argument("--target", choices=("a2a3", "a5"), default="a2a3")
    parser.add_argument("--buffer", action="store_true")
    args = parser.parse_args()
    backend.set_backend_type(
        backend.BackendType.Ascend910 if args.target == "a2a3" else backend.BackendType.Ascend950
    )
    program = getattr(importlib.import_module(args.module), args.entry).specialize()
    captured: list[ir.Function] = []

    def before_pass(pass_obj: passes.Pass, candidate: ir.Program) -> None:
        if pass_obj.get_name() == "AllocateMemoryAddr":
            captured.extend(fn for fn in candidate.functions.values() if ir.is_incore_type(fn.func_type))

    instrument = passes.CallbackInstrument(before_pass=before_pass)
    with passes.PassContext(
        [instrument], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=args.buffer
    ):
        PassManager(OptimizationStrategy.Default).run_passes(program)
        if not captured:
            raise RuntimeError("No in-core functions reached AllocateMemoryAddr")
        for fn in captured:
            report = testing._collect_dsa_pending_accesses(fn)
            result = {
                "kernel": fn.name,
                "target": args.target,
                "stage": fn.ir_stage.name,
                "buffer_selected": fn.attrs.get("buffer_ir_selected", False),
                "accesses": len(report["accesses"]),
                "unknown_bytes": sum(a["runs"] is None for a in report["accesses"]),
                "opaque_edges": report["opaque_edges"],
                "submits": report["submits"],
                "unlisted_sites": report["unlisted_sites"],
                "issues": _summarize(report, report["issues"]),
                "direct": _summarize(report, report["direct"]),
                "synchronized": _summarize(report, report["synchronized"]),
            }
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
