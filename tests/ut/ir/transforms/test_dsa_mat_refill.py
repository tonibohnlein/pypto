# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Physical byte windows across MAT panel transitions."""

from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing


def _panel_refills(body: str, inputs: str):
    fn = pl.parse(f"""@pl.function(type=pl.FunctionType.AIC)
def kernel({inputs}):
{indent(body, "    ")}
""")
    assert isinstance(fn, ir.Function)
    return _panel_decision(ir.Program([fn], "panels", fn.span))


def _panel_decision(program: ir.Program):
    result = None
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        manager = ir.PassManager(ir.OptimizationStrategy.Default)
        for name, step in zip(manager.pass_names, manager.passes, strict=True):
            if name == "AllocateMemoryAddr":
                kernel = program.get_function("kernel")
                assert kernel is not None
                plan = testing.get_dsa_allocation_plan(kernel)
                ids = {x["name"].split("__ssa")[0]: i for i, x in enumerate(plan["intervals"])}
                decision = testing.get_dsa_allocation_decision(kernel, program=program)
                assert decision["production_edges"] == testing.recognize_dsa_reuse_penalties(
                    kernel, reference_enumeration=True, program=program
                )
                offsets = decision["placement"]["selected_offsets"]
                assert offsets is not None
                edges = {}
                for edge in decision["placement"]["penalties"]:
                    if edge["strict_origin"] != "mat_transfer_refill":
                        continue
                    a, b = edge["first_interval"], edge["second_interval"]
                    proof = testing.explain_dsa_reuse_penalties(kernel, a, b, program=program)
                    assert proof["edge_origin"] == edge["strict_origin"] and edge["weight"] == 1
                    edges[a, b] = {event["window"] for event in proof["activations"]}
                result = ids, edges, offsets
            program = step(program)
    assert result is not None
    return result


@pytest.mark.parametrize("old_count,new_count", [(1, 1), (2, 3), (3, 1)])
@pytest.mark.parametrize("layout", ["", ", pl.NZ"])
def test_terminal_mat_slice_pairs(ascend_backend, old_count, new_count, layout):
    # Three visits per panel. The last 32 rows touch two noncontiguous NZ
    # stripes. The incoming panels are smaller and use a different parameter.
    loads = [f"a{i} = pl.load(x,[0,{i * 64}],[96,64],target_memory=pl.Mem.Mat)" for i in range(old_count)]
    reads = [
        f"for k{i} in pl.range(3):\n"
        f"    r{i} = pl.tile.extract(a{i},k{i}*32,0,[32,64],target_memory=pl.Mem.Right)"
        for i in range(old_count)
    ]
    fills = [f"b{i} = pl.load(y,[0,{i * 32}],[96,32],target_memory=pl.Mem.Mat)" for i in range(new_count)]
    uses = [f"s{i} = pl.tile.move(b{i},target_memory=pl.Mem.Right)" for i in range(new_count)]
    ids, edges, _ = _panel_refills(
        "\n".join(loads + reads + fills + uses),
        f"x: pl.Tensor[[96,192],pl.INT8{layout}], y: pl.Tensor[[96,96],pl.INT8{layout}]",
    )
    assert edges == {
        (ids[f"a{i}"], ids[f"b{j}"]): {(2048, 3072, 0, 3072), (5120, 6144, 0, 3072)}
        for i in range(old_count)
        for j in range(new_count)
    }


@pytest.mark.parametrize("mode", ["fence", "unknown", "unreachable", "too_many", "partial", "intervening"])
def test_terminal_mat_slice_rejects_unproven_pairs(ascend_backend, mode):
    bound = {"unknown": "n", "too_many": "9"}.get(mode, "2")
    valid = ",[48,32]" if mode == "partial" else ""
    between = {
        "fence": "pl.system.barrier(pipe=pl.PipeType.ALL)",
        "intervening": """for j in pl.range(3):
    mid = pl.load(x,[0,32],[32,32],target_memory=pl.Mem.Mat)
    tmp = pl.tile.move(mid,target_memory=pl.Mem.Right)""",
    }.get(mode, "")
    row = 0 if mode == "partial" else 32
    body = f"""a = pl.load(x,[0,0],[64,32]{valid},target_memory=pl.Mem.Mat)
for k in pl.range({bound}):
    r = pl.tile.extract(a,{row},0,[32,32],target_memory=pl.Mem.Right)
{between}
b = pl.load(x,[0,32],[32,32],target_memory=pl.Mem.Mat)
s = pl.tile.move(b,target_memory=pl.Mem.Right)"""
    if mode == "unreachable":
        body = "for i in pl.range(2):\n    if (i == 0) and (i == 1):\n" + indent(body, "        ")
    ids, edges, _ = _panel_refills(body, "x: pl.Tensor[[64,64],pl.INT8], n: pl.Scalar[pl.INDEX]")
    assert (ids["a"], ids["b"]) not in edges


@pytest.mark.parametrize(
    ("fence", "exposed"),
    [
        ("none", True),
        ("terminal_early", True),
        ("terminal_last", False),
        ("incoming_late", True),
        ("incoming_first", False),
        ("unrelated", False),
    ],
)
def test_nested_terminal_carried_mat_slice(ascend_backend, fence, exposed):
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    incoming = """a = pl.load(x,[0,0],[32,16],target_memory=pl.Mem.Mat)
am = pl.tile.move(a,target_memory=pl.Mem.Right)"""
    if fence.startswith("incoming"):
        visit = 1 if fence == "incoming_late" else 0
        incoming = f"for h in pl.range(2):\n    if h == {visit}:\n        {barrier}\n" + indent(
            incoming, "    "
        )
    if fence == "unrelated":
        incoming = f"for h in pl.range(2):\n    if h == 1:\n        {barrier}\n" + (
            "for h in pl.range(2):\n" + indent(incoming, "    ")
        )

    terminal = "bm = pl.tile.extract(b,j*16,0,[16,16],target_memory=pl.Mem.Left)"
    if fence.startswith("terminal"):
        visit = 0 if fence == "terminal_early" else 1
        terminal += f"\nif j == {visit}:\n    {barrier}"

    # The outgoing slice uses j=1 at i=2. The successor i=4 enters its
    # incoming loop at h=0. A fence in a separate loop keeps its own IV.
    body = f"""for i in pl.range(0,8,2):
    if i == 4:
{indent(incoming, "        ")}
    if i == 2:
        b = pl.load(y,[0,0],[32,16],target_memory=pl.Mem.Mat)
        for j in pl.range(2):
{indent(terminal, "            ")}
"""
    ids, edges, _ = _panel_refills(body, "x: pl.Tensor[[32,16],pl.FP16], y: pl.Tensor[[32,16],pl.FP16]")
    assert edges == ({(ids["a"], ids["b"]): {(512, 1024, 0, 1024)}} if exposed else {})


@pytest.mark.parametrize("fresh", [True, False])
def test_mat_forward_store_needs_caller_disjointness(ascend_backend, fresh):
    dst = "local" if fresh else "external"
    program = pl.parse(f"""@pl.program
class Panels:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, x: pl.Tensor[[64,64],pl.BF16], dst: pl.InOut[pl.Tensor[[16,16],pl.FP32]]):
        a = pl.load(x,[0,0],[32,32],target_memory=pl.Mem.Mat)
        left = pl.tile.extract(a,0,0,[16,16],target_memory=pl.Mem.Left)
        weights = pl.load(x,[32,0],[32,32],target_memory=pl.Mem.Mat)
        right = pl.tile.extract(weights,16,16,[16,16],target_memory=pl.Mem.Right)
        product = pl.tile.matmul(left,right)
        stored = pl.tile.store(product,[0,0],dst)
        b = pl.load(x,[0,32],[32,32],target_memory=pl.Mem.Mat)
        read = pl.tile.move(b,target_memory=pl.Mem.Left)

    @pl.function(type=pl.FunctionType.Orchestration)
    def launch(self, x: pl.Tensor[[64,64],pl.BF16], external: pl.Tensor[[16,16],pl.FP32]):
        local = pl.create_tensor([16,16],dtype=pl.FP32)
        self.kernel(x,{dst})
""")
    assert isinstance(program, ir.Program)
    ids, edges, _ = _panel_decision(program)
    assert ((ids["weights"], ids["b"]) in edges) is fresh


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_unrolling_preserves_mat_slice_evidence(ascend_backend, depth):
    reads = (
        """lo = pl.tile.extract(a,32,32,[32,32],target_memory=pl.Mem.Right)
hi = pl.tile.extract(a,64,32,[32,32],target_memory=pl.Mem.Right)""",
        """for k in pl.range(0,64,32):
    part = pl.tile.extract(a,k + 32,32,[32,32],target_memory=pl.Mem.Right)""",
        """for panel in pl.range(1,3):
    for k in pl.range(0,64,32):
        part = pl.tile.extract(a,k + panel * 16,32,[32,32],target_memory=pl.Mem.Right)""",
    )
    # At depth two only the last values of both suffix IVs give row 64.
    body = f"""a = pl.load(x,[0,0],[96,64],target_memory=pl.Mem.Mat)
{reads[depth]}
b = pl.load(x,[0,64],[96,64],target_memory=pl.Mem.Mat)
s = pl.tile.move(b,target_memory=pl.Mem.Right)"""
    ids, edges, offsets = _panel_refills(body, "x: pl.Tensor[[96,128],pl.INT8,pl.NZ]")
    assert edges == {(ids["a"], ids["b"]): {(5120, 6144, 0, 6144)}}
    assert offsets[ids["a"]] != offsets[ids["b"]]
