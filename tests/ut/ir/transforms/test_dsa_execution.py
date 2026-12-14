# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DSA execution facts checked at the allocator boundary in the Default pipeline."""

from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _analyze(args: str, body: str, pair: tuple[str, str], kind: str = "AIV"):
    source = f"@pl.function(type=pl.FunctionType.{kind})\ndef main({args}):\n" + indent(body, "    ") + "\n"
    function = pl.parse(source)
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "main", function.span)
    result = None
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        manager = PassManager(OptimizationStrategy.Default)
        for name, step in zip(manager.pass_names, manager.passes, strict=True):
            if name == "AllocateMemoryAddr":
                fn = next(iter(program.functions.values()))
                ids = {
                    item["name"].split("__ssa")[0]: i
                    for i, item in enumerate(testing.get_dsa_allocation_plan(fn)["intervals"])
                }
                left, right = (ids[key] for key in pair)
                decision = testing.get_dsa_allocation_decision(fn, program=program)
                proof = testing.explain_dsa_reuse_penalties(fn, left, right, program=program)
                reference = testing.recognize_dsa_reuse_penalties(
                    fn, reference_enumeration=True, program=program
                )
                assert proof["production_edges"] == reference == decision["production_edges"]
                placement = decision["placement"]
                offsets, objective = placement["selected_offsets"], placement["objective"]
                assert offsets is not None and objective is not None
                result = proof, (offsets[left], offsets[right]), objective["peak_by_pool"]
            program = step(program)
    assert result is not None
    return result


@pytest.mark.parametrize("condition", ["False", "predicate"])
@pytest.mark.parametrize("drain", [False, True])
def test_matrix_control_keeps_matrix_route(condition: str, drain: bool):
    store = "tmp = pl.tile.store(updated, [0,0], out)" if drain else ""
    proof, offsets, peaks = _analyze(
        "x: pl.Tensor[[16,16],pl.BF16], y: pl.Tensor[[16,16],pl.BF16], "
        "out: pl.Out[pl.Tensor[[32,16],pl.FP32]], predicate: pl.Scalar[pl.BOOL]",
        f"""l = pl.load(x,[0,0],[16,16],target_memory=pl.Mem.Mat)
r = pl.load(y,[0,0],[16,16],target_memory=pl.Mem.Mat)
left = pl.move(l,target_memory=pl.Mem.Left)
right = pl.move(r,target_memory=pl.Mem.Right)
first = pl.tile.matmul(left,right)
updated = pl.tile.matmul_acc(first,left,right,init_cond={condition})
{store}
second = pl.tile.matmul(left,right)
return pl.tile.store(second,[16,0],{"tmp" if drain else "out"})""",
        ("first", "second"),
        "AIC",
    )
    assert {(a["resource"], a["issue_pipe"]) for a in proof["accesses"] if a["op"] == "tile.matmul_acc"} == {
        ("matrix_compute", "M")
    }
    assert proof["edge_origin"] == ("legacy" if drain else "none")
    assert offsets == (0, 1024 if drain else 0)
    assert peaks["Acc"] == (2048 if drain else 1024)


@pytest.mark.parametrize(
    ("mode", "init", "expected"),
    [
        ("input_fence", "k == 0", "accumulator_fix"),
        ("input_fence", "k < 1", "accumulator_fix"),
        ("both_fences", "k == 0", "none"),
        ("no_fence", "k == 0", "none"),
        ("input_fence", "k == 1", "none"),
        ("unknown_fence", "k == 0", "none"),
        ("unknown_trip_count", "k == 0", "none"),
    ],
)
def test_fix_to_initializing_mad_changes_default_acc_placement(mode: str, init: str, expected: str):
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    pre = fence if mode != "no_fence" else ""
    post = {"both_fences": fence, "unknown_fence": f"if limit > 0:\n    {fence}"}.get(mode, "")
    stop = "limit" if mode == "unknown_trip_count" else "2"
    proof, offsets, peaks = _analyze(
        "lhs: pl.Tensor[[16,16],pl.BF16], rhs: pl.Tensor[[16,16],pl.BF16], "
        "out: pl.Out[pl.Tensor[[32,16],pl.FP32]], limit: pl.Scalar[pl.INDEX]",
        f"""la = pl.load(lhs,[0,0],[16,16],target_memory=pl.Mem.Mat)
rb = pl.load(rhs,[0,0],[16,16],target_memory=pl.Mem.Mat)
left = pl.move(la,target_memory=pl.Mem.Left)
right = pl.move(rb,target_memory=pl.Mem.Right)
prior = pl.tile.matmul(left,right)
{pre}
a = pl.store(prior,[0,0],out)
{post}
seed = pl.tile.create([16,16],dtype=pl.FP32,target_memory=pl.Mem.Acc)
for k in pl.range({stop}):
    updated = pl.tile.matmul_acc(seed,left,right,init_cond=({init}))
    ret = pl.store(updated,[16,0],a)""",
        ("prior", "seed"),
        "AIC",
    )
    assert proof["edge_origin"] == expected
    if expected == "none":
        assert offsets == (0, 0) and peaks["Acc"] == 1024
        assert not proof["activations"]
        return

    assert offsets == (0, 1024) and peaks["Acc"] == 2048
    (event,) = proof["activations"]
    (witness,) = proof["accumulator_handoffs"]
    assert event["iteration"] == "forward" and event["crossed_loop"] is None
    assert event["window"] == (0, 1024, 0, 1024)
    assert event["old_access"] == witness["old_access"] and event["new_access"] == witness["new_access"]
    assert proof["accesses"][event["old_access"]]["issue_pipe"] == "FIX"
    assert proof["accesses"][event["new_access"]]["issue_pipe"] == "M"
    assert proof["accesses"][event["new_access"]]["effect"] == "write"
    edge = next(edge for edge in proof["production_edges"] if edge["first_name"].startswith("prior"))
    assert edge["cost"] == 1 and "windows" in edge and edge["windows"] == [(0, 1024, 0, 1024)]


def test_element_transfers_still_use_scalar_resource():
    proof, _, _ = _analyze(
        "out: pl.Out[pl.Tensor[[1,32],pl.FP32]]",
        """first = pl.tile.full([1,32], dtype=pl.FP32, value=0.0)
value = pl.tile.read(first,[0,1])
second = pl.tile.full([1,32], dtype=pl.FP32, value=1.0)
updated = pl.tile.write(second,[0,0],value)
return pl.store(updated,[0,0],out)""",
        ("first", "second"),
    )
    assert {a["op"] for a in proof["accesses"] if a["resource"] == "scalar_access"} == {
        "tile.read",
        "tile.write",
    }


@pytest.mark.parametrize("mode", ["absent", "optional", "always"])
@pytest.mark.parametrize("target", ["used", "following"])
def test_completion_must_hold_on_bypass(mode: str, target: str):
    bridge = """reload = pl.load(stored,[0,0],[8,32],target_memory=pl.Mem.Vec)
bridge = pl.add(reload,reload)
side_result = pl.store(bridge,[0,0],side)"""
    middle = {"absent": "", "optional": "if predicate:\n" + indent(bridge, "    "), "always": bridge}[mode]
    proof, offsets, _ = _analyze(
        "inp: pl.Tensor[[8,32], pl.FP32], scratch: pl.Tensor[[8,32], pl.FP32], "
        "side: pl.Tensor[[8,32], pl.FP32], out: pl.Out[pl.Tensor[[16,32], pl.FP32]], "
        "predicate: pl.Scalar[pl.BOOL]",
        f"""source = pl.load(inp,[0,0],[8,32],target_memory=pl.Mem.Vec)
stored = pl.store(source,[0,0],scratch)
{middle}
used = pl.add(source,source)
following = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
a = pl.store(used,[0,0],out)
return pl.store(following,[8,0],a)""",
        ("source", target),
    )
    traces: list[list[str]] = []
    for predicate in (False, True):
        trace = ["store"]
        if mode == "always" or (mode == "optional" and predicate):
            trace.append("consume_reload")
        traces.append([*trace, "read_original", "overwrite"])
    pending = any(map(_outstanding_at_write, traces))
    assert proof["edge_origin"] == ("legacy" if pending else "none")
    if target == "used":
        assert (offsets[0] != offsets[1]) == pending


@pytest.mark.parametrize("mode", ["none", "always", "optional", "unknown"])
def test_all_pipe_fence_must_cover_the_handoff(mode: str):
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    middle = {
        "none": "",
        "always": fence,
        "optional": "if predicate:\n    " + fence,
        "unknown": "if n > 0:\n    " + fence,
    }[mode]
    proof, offsets, peaks = _analyze(
        "out: pl.Out[pl.Tensor[[2,32],pl.FP32]], predicate: pl.Scalar[pl.BOOL], n: pl.Scalar[pl.INDEX]",
        f"""prior = pl.tile.full([1,32], dtype=pl.FP32, value=0.0)
a = pl.store(prior,[0,0],out)
{middle}
following = pl.tile.full([1,32], dtype=pl.FP32, value=1.0)
return pl.store(following,[1,0],a)""",
        ("prior", "following"),
    )
    assert proof["edge_origin"] == ("none" if mode == "always" else "legacy")
    assert peaks["Vec"] == (128 if mode == "always" else 256)
    assert (offsets[0] == offsets[1]) == (mode == "always")


@pytest.mark.parametrize(
    ("guard", "repeat"), [("i == 0", False), ("i < 2", True), ("i != 1", True), ("i < n", True)]
)
def test_reverse_handoff_needs_two_visits(guard: str, repeat: bool):
    proof, _, _ = _analyze(
        "a: pl.Tensor[[8,32],pl.FP32], b: pl.Tensor[[8,32],pl.FP32], n: pl.Scalar[pl.INDEX]",
        f"""for i in pl.range(3):
    if {guard}:
        first = pl.tile.full([8,32], dtype=pl.FP32, value=0.0)
        used = pl.add(first,first)
        ax = pl.store(used,[0,0],a)
        second = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
        bx = pl.store(second,[0,0],b)""",
        ("first", "second"),
    )
    assert proof["edge_origin"] == ("legacy" if repeat else "none")
    if repeat:
        (event,) = proof["activations"]
        assert event["iteration"] == "later_visit" and event["crossed_loop"] is not None
        assert proof["accesses"][event["old_access"]]["op"] == "tile.store"
        assert proof["accesses"][event["new_access"]]["op"] == "tile.full"


def _store_work(count: int, roots: int, partner: bool, guarded: bool = True):
    body: list[str] = []
    for root in range(roots):
        body.append(f"source{root} = pl.load(inp,[0,0],[1,32],target_memory=pl.Mem.Vec)")
        for i in range(count):
            row = root * count + i
            guard = f"if n > {i}:\n    " if guarded else ""
            body.append(f"{guard}stored_{row} = pl.store(source{root},[{row},0],out)")
    if partner:
        body.append("following = pl.tile.full([1,32],dtype=pl.FP32,value=1.0)")
    fn = pl.parse(f"""@pl.function(type=pl.FunctionType.AIV)
def main(inp: pl.Tensor[[1,32],pl.FP32],
         out: pl.Tensor[[{roots * count},32],pl.FP32], n: pl.Scalar[pl.INDEX]):
{indent(chr(10).join(body), "    ")}
""")
    assert isinstance(fn, ir.Function)
    pg = passes.init_mem_ref()(ir.Program([fn], "main", fn.span))
    lowered = next(iter(pg.functions.values()))
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        decision = testing.get_dsa_allocation_decision(lowered, program=pg)
        reference = testing.recognize_dsa_reuse_penalties(lowered, reference_enumeration=True, program=pg)
        assert decision["production_edges"] == reference
        assert decision["placement"]["selected_offsets"] is not None
        return decision["placement"]["recognition_work"], reference


def test_no_partner_skips_frontier_work():
    work, edges = _store_work(256, 1, False)
    assert work["access_occurrences"] == 257
    assert work["frontier_dominance_comparisons"] == work["candidate_pairs"] == 0
    assert not edges


def test_root_budget_never_certifies_a_truncated_summary():
    small, edges = _store_work(64, 1, True)
    assert edges and small["frontier_dominance_comparisons"] > 64
    large, edges = _store_work(256, 1, True)
    assert not edges
    assert large["bounded_analysis_fallbacks"] > 0
    assert large["frontier_dominance_comparisons"] < 10


def test_function_budget_bounds_many_eligible_roots():
    work, edges = _store_work(127, 17, True, guarded=False)
    # Sixteen full 128-access roots consume all reservations. The final
    # root and the fill cannot acquire a partial frontier.
    assert work["frontier_dominance_comparisons"] <= 4 * 256 * 1024
    assert all(max(edge["first_interval"], edge["second_interval"]) < 16 for edge in edges)
    assert edges


@pytest.mark.parametrize("row", [0, 2])
def test_alternative_store_sites_share_one_charge(row: int):
    proof, _, _ = _analyze(
        "dst: pl.Tensor[[1,16],pl.FP32], out: pl.Out[pl.Tensor[[1,8],pl.FP32]], "
        "predicate: pl.Scalar[pl.BOOL]",
        f"""prior = pl.tile.full([4,16], dtype=pl.FP32, value=0.0)
if predicate:
    top = pl.tile.slice(prior,[1,16],[0,0])
    a = pl.store(top,[0,0],dst)
else:
    bottom = pl.tile.slice(prior,[1,16],[{row},0])
    b = pl.store(bottom,[0,0],dst)
following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)
return pl.store(following,[0,0],out)""",
        ("prior", "following"),
    )
    (edge,) = proof["production_edges"]
    events = proof["activations"]
    assert len({event["old_access"] for event in events}) == 2
    assert len({event["new_access"] for event in events}) == 1
    expected = {(0, 64, 0, 32), (64 * row, 64 * (row + 1), 0, 32)}
    assert {event["window"] for event in events} == expected
    assert "windows" in edge and edge["windows"] == sorted(expected)
    assert edge["cost"] == 1


@pytest.mark.parametrize("rows", [16, 17, 33])
def test_pitched_store_respects_work_limits_without_pricing_a_prefix(rows: int):
    proof, offsets, peaks = _analyze(
        f"dst: pl.Tensor[[{rows},8],pl.FP32], out: pl.Out[pl.Tensor[[1,8],pl.FP32]]",
        f"""prior = pl.tile.full([{rows},16],dtype=pl.FP32,value=0.0)
view = pl.tile.set_validshape(prior,{rows},8)
a = pl.store(view,[0,0],dst)
following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)
return pl.store(following,[0,0],out)""",
        ("prior", "following"),
    )
    assert peaks == {"Vec": 64 * rows}
    if rows == 16:
        (edge,) = proof["production_edges"]
        assert "windows" in edge and edge["windows"] == [(64 * i, 64 * i + 32, 0, 32) for i in range(rows)]
        assert offsets == (0, 32)
    else:
        # Either the 16 endpoint pairs or the 32 root accesses overflow.
        assert not proof["activations"] and not proof["production_edges"]
        assert offsets == (0, 0)


def test_fragmented_terminal_store_keeps_both_sides_of_later_read():
    proof, offsets, peaks = _analyze(
        "dst: pl.Tensor[[4,16],pl.FP32], out: pl.Out[pl.Tensor[[1,8],pl.FP32]]",
        """prior = pl.tile.full([4,16],dtype=pl.FP32,value=0.0)
a = pl.store(prior,[0,0],dst)
view = pl.tile.slice(prior,[1,16],[1,0])
b = pl.store(view,[0,0],a)
following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)
return pl.store(following,[0,0],out)""",
        ("prior", "following"),
    )
    # The second MTE3 store replaces row 1 on the terminal frontier. The
    # original store still contributes row 0 and rows 2-3, under one site.
    first, second = [i for i, a in enumerate(proof["accesses"]) if a["op"] == "tile.store"][:2]
    expected = {(first, 0, 64), (first, 128, 128), (second, 64, 64)}
    events = proof["activations"]
    assert {(e["old_access"], w[0], w[1] - w[0]) for e in events if (w := e["window"])} == expected
    assert {
        (w["old_access"], w["old_byte_offset"], w["old_byte_size"])
        for w in proof["directional_proofs"][0]["witnesses"]
        if w["reason"] == "candidate"
    } == expected
    (edge,) = proof["production_edges"]
    assert edge["cost"] == 1
    assert offsets == (0, 256) and peaks == {"Vec": 288}


def _outstanding_at_write(trace: list[str]) -> bool:
    """Execute one concrete trace of the fixture's store and vector engines.

    The vector engine can read the original input without waiting for the
    outbound store. Consuming a reload of that store's result does wait.
    A fence ends all outstanding transfers. No compiler facts enter the trace.
    """
    pending = False
    for op in trace:
        if op == "store":
            pending = True
        elif op in {"fence", "consume_reload"}:
            pending = False
        elif op == "overwrite":
            if pending:
                return True
        else:
            assert op == "read_original"
    return False


@pytest.mark.parametrize("fence", ["none", "p", "q", "not p"])
@pytest.mark.parametrize("writer", ["p", "q", "not p"])
def test_guarded_store_matches_executed_paths(fence: str, writer: str):
    # Each if is a separate statement. Equal conditions correlate across
    # different control IDs, even when they select opposite paths.
    traces: list[list[str]] = []
    for p in (False, True):
        for q in (False, True):
            flags = {"none": False, "p": p, "q": q, "not p": not p}
            trace = ["store"] if p else []
            if flags[fence]:
                trace.append("fence")
            if flags[writer]:
                trace.append("overwrite")
            traces.append(trace)
    barrier = "" if fence == "none" else f"if {fence}:\n    pl.system.barrier(pipe=pl.PipeType.ALL)"
    proof, _, _ = _analyze(
        "dst: pl.Tensor[[1,32],pl.FP32], out: pl.Tensor[[1,32],pl.FP32], "
        "p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL]",
        f"""prior = pl.tile.full([1,32],dtype=pl.FP32,value=0.0)
if p:
    a = pl.store(prior,[0,0],dst)
{barrier}
if {writer}:
    following = pl.tile.full([1,32],dtype=pl.FP32,value=1.0)
    b = pl.store(following,[0,0],out)""",
        ("prior", "following"),
    )
    assert bool(proof["production_edges"]) == any(map(_outstanding_at_write, traces))


@pytest.mark.parametrize("trips", [2, 3, 4])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("fence_index", [0, 1, 2, 5])
def test_loop_store_matches_executed_visits(trips: int, fence_index: int, descending: bool):
    trace: list[str] = []
    bounds = f"{trips - 1}, -1, -1" if descending else str(trips)
    for i in reversed(range(trips)) if descending else range(trips):
        if i != 1:
            trace.extend(("overwrite", "store"))
        if i == fence_index:
            trace.append("fence")
    proof, _, _ = _analyze(
        "a: pl.Tensor[[8,32],pl.FP32], b: pl.Tensor[[8,32],pl.FP32]",
        f"""for i in pl.range({bounds}):
    if i != 1:
        first = pl.tile.full([8,32],dtype=pl.FP32,value=0.0)
        used = pl.add(first,first)
        ax = pl.store(used,[0,0],a)
        second = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
        bx = pl.store(second,[0,0],b)
    if i == {fence_index}:
        pl.system.barrier(pipe=pl.PipeType.ALL)""",
        ("first", "second"),
    )
    assert bool(proof["activations"]) == _outstanding_at_write(trace)


@pytest.mark.parametrize("shared", [False, True])
def test_descriptor_does_not_hide_a_payload_view(shared: bool):
    payload = (
        "pl.tile.slice(descriptor,[1,8],[0,0])"
        if shared
        else ("pl.load(values,[0,0],[1,8],target_memory=pl.Mem.Vec)")
    )
    proof, _, _ = _analyze(
        "inp: pl.Tensor[[8,8],pl.FP32], values: pl.Tensor[[1,8],pl.FP32], "
        "scratch: pl.Tensor[[8,8],pl.FP32], output: pl.Out[pl.Tensor[[8,8],pl.FP32]]",
        f"""descriptor = pl.load(inp,[0,0],[8,8],target_memory=pl.Mem.Vec)
payload = {payload}
expanded = pl.tile.col_expand(descriptor,payload)
_saved = pl.store(descriptor,[0,0],scratch)
following = pl.tile.full([8,8],dtype=pl.FP32,value=1.0)
return pl.store(following,[0,0],output)""",
        ("descriptor", "following"),
    )
    # Only the payload's first eight elements are read. Sharing with the
    # descriptor therefore cannot establish a whole 8x8 access.
    accesses = [a for a in proof["accesses"] if a["op"] == "tile.col_expand"]
    assert [(a["index"], a["effect"]) for a in accesses] == (
        [(0, "metadata"), (1, "read")] if shared else [(0, "metadata")]
    )
    assert proof["edge_origin"] == ("none" if shared else "operand_roles")
