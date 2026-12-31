# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Opt-in DSA-RP comparison against PyPTO-Lib a2998c6.

Run with the checkout and an output JSON path as positional arguments.
With PYPTO_LOG_LEVEL=debug, capture stdout and stderr separately. Each
function's query rows follow the order of its pairs, including unmapped
queries. The recognizer runs afterward and reports its own lifetime sweep.
"""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from pypto import backend, ir, passes, testing

_ENTRIES = {
    "glm5_3_flash.vision": "vision_attention_test vision_mlp_test vision_patch_embed_test vision_fusion_test",
    "glm5_3_flash.kda": (
        "kda_conv_prefill_test kda_conv_decode_test kda_projection_test kda_output_test decode_kda_test"
    ),
    "glm5_3_flash.elementwise": "elementwise_test",
    "qwen3_8_27b.chunk_cumsum": "gdn_chunk_cumsum_test",
    "qwen3_8_27b.chunk_h": "gdn_chunk_h_final_test",
    "qwen3_8_27b.scaled_dot_kkt": "gdn_scaled_dot_kkt_test",
    "qwen3_8_27b.solve_tril": "gdn_solve_tril_test",
    "deepseek_v4_flash_lowlat.hc_post": "hc_post_test",
    "qwen3_8_27b.swiglu_quant": "qwen3_swiglu_quant_test",
    "deepseek_v4_flash_lowlat.hc_head": "hc_head_test",
    "deepseek_v4_flash_lowlat.hc_pre": "hc_pre_test",
    "qwen3_8_27b.act_quant": "qwen3_act_quant_test",
    "qwen3_8_27b.gated_rmsnorm": "gdn_gated_rmsnorm_test gdn_gated_rmsnorm_bf16_test",
    "qwen3_8_27b.attn_gate_quant": "qwen3_attn_gate_quant_test",
    "glm5_3_flash.mhc": "mhc_head_test mhc_post_test mhc_mixes_test",
    "glm5_3_flash.rmsnorm": "rmsnorm_quant_test",
    "glm5_3_flash.dense_mlp": "dense_mlp_test",
    "glm5_3_flash.expert_shared": "expert_shared_test",
}


def _probe(function: ir.Function) -> dict[str, Any]:
    result: dict[str, Any] = {"type": function.func_type.name, "pairs": [], "skipped": []}
    if not ir.is_incore_type(function.func_type):
        result["skip"] = "non_incore"
        return result
    sites = testing._collect_dsa_operation_sites(function)
    slots = {
        (site["site"], slot["index"], slot["is_result"]): (position, slot)
        for site in sites
        for position, slot in enumerate(site["slots"])
    }
    bases: list[ir.Var] = []
    accesses = []
    for physical in testing._collect_dsa_physical_accesses(function):
        site = physical["site"]
        position, slot = slots[site, physical["index"], physical["is_result"]]
        direction = physical["direction"]
        key = (site, position, direction)
        pipe = sites[site]["pipe"]
        space = physical["space"]
        base = physical["base"]
        runs = physical["runs"]
        reason = None
        if slot[direction] == "never":
            reason = "never"
        elif runs is None:
            reason = "unknown_bytes"
        elif not runs:
            reason = "empty"
        elif base is None:
            reason = "unknown_base"
        elif space is None:
            reason = "unknown_space"
        elif pipe is None:
            reason = "unknown_pipe"
        if reason is not None:
            result["skipped"].append({"access": key, "reason": reason})
            continue
        assert base is not None and space is not None
        ordinal = next((i for i, known in enumerate(bases) if base.same_as(known)), len(bases))
        if ordinal == len(bases):
            bases.append(base)
        accesses.append({"key": key, "base": ordinal, "space": space.name, "pipe": pipe, "runs": runs})

    # This exhaustive pair enumeration is offline. The production sweep
    # selects endpoints and checks lifetime separation independently.
    queries = []
    for old in accesses:
        for incoming in accesses:
            if (
                incoming["key"][2] != "write"
                or old["space"] != incoming["space"]
                or old["base"] == incoming["base"]
                or old["pipe"] == incoming["pipe"]
            ):
                continue
            src, slot, direction = old["key"]
            dst, target, _ = incoming["key"]
            queries.append((src, slot, direction == "write", dst, target))
    orders = testing._compare_dsa_execution(function, queries)
    result["accesses"] = accesses
    result["pairs"] = [
        {
            "old": (src, slot, "write" if write else "read"),
            "incoming": (dst, target, "write"),
            "first_512": index < 512,
            "order": order,
        }
        for index, ((src, slot, write, dst, target), order) in enumerate(zip(queries, orders, strict=True))
    ]
    result["edges"] = testing.recognize_dsa_reuse_penalties(function)
    return result


def _lower(module: str, entry: str) -> dict[str, Any]:
    records: dict[str, Any] = {}
    result: dict[str, Any] = {"module": module, "entry": entry, "functions": records}

    def capture(step: passes.Pass, program: ir.Program) -> None:
        if step.get_name() != "AllocateMemoryAddr":
            return
        for global_var, function in program.functions.items():
            records[global_var.name] = _probe(function)

    try:
        model = import_module(f"models.{module}")
        with passes.PassContext(
            [passes.CallbackInstrument(before_pass=capture)],
            memory_planner=passes.MemoryPlanner.DSA_RP,
            enable_buffer_ir=False,
        ):
            getattr(model, entry).lower()
        if not records:
            result["error"] = "missing AllocateMemoryAddr callback"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    sys.path.insert(0, str(checkout))
    backend.set_backend_type(backend.BackendType.Ascend910)
    results = []
    for module, entries in _ENTRIES.items():
        sys.path.insert(0, str(checkout / "models" / module.split(".")[0]))
        try:
            results.extend(_lower(module, entry) for entry in entries.split())
        finally:
            sys.path.pop(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results), encoding="utf-8")
    return int(any("error" in result for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
