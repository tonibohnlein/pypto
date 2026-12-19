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
from pypto import backend, ir, passes, testing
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


@pytest.mark.parametrize("mode", ["direct", "reread", "index", "unrelated", "fenced", "partial"])
def test_vector_read_before_refill(mode: str):
    prelude = "other = pl.load(y,[0,0],[7,48],target_memory=pl.Mem.Vec)\n" if mode == "unrelated" else ""
    source = "a"
    if mode == "partial":
        source = "pl.tile.set_validshape(a,6,48)"
    between = {
        "reread": "late = pl.tile.cast(a,target_type=pl.FP32)\n",
        "fenced": "pl.system.barrier(pipe=pl.PipeType.ALL)\n",
    }.get(mode, "")
    row = "0"
    if mode in ("index", "unrelated"):
        payload = "b" if mode == "index" else "other"
        between = f"v = pl.tile.read({payload},[0,0])\nidx = pl.cast(v > 0.0,pl.INDEX)\n"
        row = "idx"
    value = "pl.add(b,late)" if mode == "reread" else "b"
    proof, _, _ = _analyze(
        "x: pl.Tensor[[7,48],pl.BF16], y: pl.Tensor[[8,48],pl.BF16], out: pl.Out[pl.Tensor[[7,48],pl.FP32]]",
        f"""{prelude}a = pl.load(x,[0,0],[7,48],target_memory=pl.Mem.Vec)
b = pl.tile.cast({source},target_type=pl.FP32)
{between}c = pl.load(y,[{row},0],[7,48],target_memory=pl.Mem.Vec)
d = pl.tile.cast(c,target_type=pl.FP32)
z = pl.add({value},d)
return pl.store(z,[0,0],out)""",
        ("a", "c"),
    )
    if mode in ("index", "fenced", "partial"):
        assert proof["edge_origin"] == "none"
        if mode == "index":
            assert any(
                w["reason"] == "load_index_requires_result"
                for w in proof["legacy_directions"][0]["witnesses"]
            )
        return
    # A full-root edge already covers this read. No duplicate conversion charge.
    assert proof["edge_origin"] == "legacy"
    (event,) = proof["activations"]
    casts = [i for i, a in enumerate(proof["accesses"]) if a["op"] == "tile.cast"]
    assert event["old_access"] == casts[1 if mode == "reread" else 0]


@pytest.mark.parametrize(
    ("common", "between", "first_guard", "initializer", "separates"),
    [
        ("", "", "", "k == 3", True),
        ("for item in pl.range(limit):", "", "", "k == 3", True),
        ("for item in pl.range(limit):\n    if limit > 0:", "", "", "k == 3", True),
        ("for item in pl.range(limit):\n    if limit == 0:", "", "", "k == 3", False),
        ("for item in pl.range(limit):\n    if limit < 0:", "", "", "k == 3", False),
        ("for item in pl.range(limit):\n    if item < limit:", "", "", "k == 3", True),
        ("for item in pl.range(limit):\n    if item >= limit:", "", "", "k == 3", False),
        # A simple equality outside the loop folds away before allocation.
        ("if (limit == 0) or (limit == -1):\n    for item in pl.range(limit):", "", "", "k == 3", False),
        ("if limit == 32:\n    for item in pl.range(limit):", "", "", "k == 3", True),
        ("for item in pl.range(limit):\n    for pair in pl.range(3):", "", "", "k == 3", True),
        ("for item in pl.range(limit):", "pl.system.syncall()", "", "k == 3", False),
        ("for item in pl.range(limit):", "pl.system.barrier(pipe=pl.PipeType.ALL)", "", "k == 3", False),
        ("for item in pl.range(limit):", "", "k > 3", "k == 3", False),
        ("for item in pl.range(limit):", "", "", "k == 5", False),
        ("for item in pl.range(limit):", "", "", "k == item", False),
    ],
)
def test_fix_to_initializing_mad_on_common_visit(common, between, first_guard, initializer, separates):
    # Both products use reductions. The two syncs outside the handoff do not
    # complete the old FIX before the incoming reduction starts.
    args = (
        "lhs: pl.Tensor[[16, 16], pl.BF16], rhs: pl.Tensor[[16, 16], pl.BF16], "
        "out: pl.InOut[pl.Tensor[[32, 16], pl.FP32]], limit: pl.Scalar[pl.INDEX]"
    )
    inputs = """\
a = pl.load(lhs, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
b = pl.load(rhs, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
left = pl.move(a, target_memory=pl.Mem.Left)
right = pl.move(b, target_memory=pl.Mem.Right)
pl.system.syncall()
"""
    handoff = """\
old = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Acc)
for z in pl.range(2):
    prior = pl.tile.matmul_acc(old, left, right, init_cond=z == 0)
    old = prior
pl.system.barrier(pipe=pl.PipeType.ALL)
drained = pl.store(old, [0, 0], out)
"""
    if between:
        handoff += between + "\n"
    handoff += "seed = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Acc)\n"
    handoff += "for k in pl.range(3, 9, 2):\n"
    write = f"""\
updated = pl.tile.matmul_acc(seed, left, right, init_cond=({initializer}))
result = pl.store(updated, [16, 0], drained)
"""
    if first_guard:
        write = f"if {first_guard}:\n" + indent(write, "    ")
    handoff += indent(write, "    ")
    if common:
        handoff = common + "\n" + indent(handoff, "    " * len(common.splitlines()))
    proof, offsets, _ = _analyze(args, inputs + handoff + "pl.system.syncall()\n", ("old", "seed"), "AIC")
    assert (proof["edge_origin"] == "accumulator_fix") is separates
    if separates:
        assert abs(offsets[0] - offsets[1]) == 1024
        (event,) = proof["activations"]
        assert event["window"] == (0, 1024, 0, 1024)
        witness = proof["accumulator_handoffs"][0]
        assert (event["old_access"], event["new_access"]) == (witness["old_access"], witness["new_access"])


@pytest.mark.parametrize("unused", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("predicate", ["", " and p and q"])
def test_forward_mat_visit_ignores_unused_booleans(unused: int, predicate: str):
    args = "x: pl.Tensor[[64,16],pl.FP16], limit: pl.Scalar[pl.INDEX]"
    if predicate:
        args += ", p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL]"
    args += "".join(f", extra{i}: pl.Scalar[pl.BOOL]" for i in range(unused))
    body = f"""for i in pl.range(limit):
    if (limit == 32) and (i == 3){predicate}:
        a = pl.load(x, [0,0], [32,16], target_memory=pl.Mem.Mat)
        am = pl.tile.move(a, target_memory=pl.Mem.Right)
        b = pl.load(x, [32,0], [16,16], [7,16], target_memory=pl.Mem.Mat)
        bm = pl.tile.move(b, target_memory=pl.Mem.Left)"""
    proof, offsets, _ = _analyze(args, body, ("a", "b"), "AIC")
    assert proof["edge_origin"] == "mat_transfer_refill"
    assert offsets[0] + 1024 <= offsets[1] or offsets[1] + 224 <= offsets[0]


@pytest.mark.parametrize("reference", [False, True])
def test_batch_explanations_preserve_pair_local_records(reference: bool):
    fn = pl.parse("""@pl.function(type=pl.FunctionType.AIV)
def main(inp: pl.Tensor[[4,16],pl.FP32], scratch: pl.Tensor[[1,16],pl.FP32],
         out: pl.Out[pl.Tensor[[1,8],pl.FP32]]):
    first = pl.load(inp,[0,0],[4,16],target_memory=pl.Mem.Vec)
    view = pl.tile.slice(first, [1,16],[1,0])
    stored = pl.store(view,[0,0],scratch)
    other = pl.load(stored,[0,0],[1,16],target_memory=pl.Mem.Vec)
    second = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)
    return pl.store(second,[0,0],out)
""")
    assert isinstance(fn, ir.Function)
    program = passes.init_mem_ref()(ir.Program([fn], "main", fn.span))
    function = next(iter(program.functions.values()))
    assert len(testing.get_dsa_allocation_plan(function)["intervals"]) == 3
    pairs = [(2, 0), (1, 2), (0, 1), (0, 2)]
    batch = testing.explain_dsa_reuse_penalties_batch(function, pairs, reference, program)
    assert batch == [
        testing.explain_dsa_reuse_penalties(function, a, b, reference, program) for a, b in pairs
    ]
    assert batch[0] == batch[-1]
    assert any(row["gm_dependencies"] for row in batch)
    assert any(row["activations"] for row in batch)
    assert testing.explain_dsa_reuse_penalties_batch(function, []) == []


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
        ("input_fence", "True", "accumulator_fix"),
        ("input_fence", "(k == 0) or (k == 1)", "accumulator_fix"),
        ("input_fence", "False", "none"),
        ("input_fence", "predicate", "none"),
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
        "out: pl.Out[pl.Tensor[[32,16],pl.FP32]], limit: pl.Scalar[pl.INDEX], predicate: pl.Scalar[pl.BOOL]",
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


@pytest.mark.parametrize(
    "mode",
    [
        "absent",
        "optional",
        "always",
        "both",
        "other_window",
        "other_input",
        "independent_vector",
        "nested",
        "nested_both",
    ],
)
@pytest.mark.parametrize("target", ["used", "following"])
@pytest.mark.parametrize("use", ["pl.add(source,source)", "pl.tile.muls(source,2.0)"])
def test_completion_must_hold_on_bypass(mode: str, target: str, use: str):
    bridge = """reload = pl.load(stored,[0,0],[8,32],target_memory=pl.Mem.Vec)
bridge = pl.add(reload,reload)
side_result = pl.store(bridge,[0,0],side)"""
    alternative = (
        bridge.replace("reload", "other_reload")
        .replace("bridge", "other_bridge")
        .replace("side_result", "other_result")
    )
    if mode == "other_window":
        alternative = alternative.replace("pl.load(stored,[0,0]", "pl.load(stored,[8,0]")
    if mode == "other_input":
        alternative = alternative.replace("pl.load(stored", "pl.load(inp")
    if mode == "independent_vector":
        alternative = alternative.replace("pl.add(other_reload,other_reload)", "pl.add(source,source)")
    if mode in {"nested", "nested_both"}:
        fallback = alternative.replace("other_", "last_")
        alternative = "if nested:\n" + indent(alternative, "    ")
        if mode == "nested_both":
            alternative += "\nelse:\n" + indent(fallback, "    ")
    optional = "if predicate:\n" + indent(bridge, "    ")
    middle = {"absent": "", "optional": optional, "always": bridge}.get(
        mode, optional + "\nelse:\n" + indent(alternative, "    ")
    )
    proof, offsets, _ = _analyze(
        "inp: pl.Tensor[[8,32], pl.FP32], scratch: pl.Tensor[[16,32], pl.FP32], "
        "side: pl.Tensor[[8,32], pl.FP32], out: pl.Out[pl.Tensor[[16,32], pl.FP32]], "
        "predicate: pl.Scalar[pl.BOOL], nested: pl.Scalar[pl.BOOL]",
        f"""source = pl.load(inp,[0,0],[8,32],target_memory=pl.Mem.Vec)
stored = pl.store(source,[0,0],scratch)
{middle}
used = {use}
following = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
a = pl.store(used,[0,0],out)
return pl.store(following,[8,0],a)""",
        ("source", target),
    )
    traces: list[list[str]] = []
    for predicate in (False, True):
        trace = ["store"]
        if mode in {"always", "both", "nested_both"} or (mode != "absent" and predicate):
            trace.append("consume_reload")
        traces.append([*trace, "read_original", "overwrite"])
    pending = any(map(_outstanding_at_write, traces))
    assert proof["edge_origin"] == ("legacy" if pending else "none")
    if target == "used":
        assert (offsets[0] != offsets[1]) == pending


@pytest.mark.parametrize("gm_source", ["stored", "scratch"])
@pytest.mark.parametrize(
    ("row", "valid_rows", "pending"),
    [(8, 8, True), (4, 8, True), (0, 0, True), (0, 8, False)],
    ids=["disjoint", "partial_overlap", "empty", "same_window"],
)
def test_straight_line_completion_needs_nonempty_gm_raw(
    gm_source: str, row: int, valid_rows: int, pending: bool
):
    # Using the store result creates a value dependency even when the reload
    # cannot wait for the old physical read of source.
    proof, offsets, _ = _analyze(
        "inp: pl.Tensor[[8,32],pl.FP32], scratch: pl.InOut[pl.Tensor[[16,32],pl.FP32]], "
        "side: pl.Out[pl.Tensor[[8,32],pl.FP32]], out: pl.Out[pl.Tensor[[8,32],pl.FP32]]",
        f"""source = pl.load(inp,[0,0],[8,32],target_memory=pl.Mem.Vec)
stored = pl.store(source,[0,0],scratch)
reload = pl.load({gm_source},[{row},0],[8,32],valid_shape=[{valid_rows},32],target_memory=pl.Mem.Vec)
bridge = pl.add(reload,reload)
side_result = pl.store(bridge,[0,0],side)
used = pl.add(source,source)
return pl.store(used,[0,0],out)""",
        ("source", "used"),
    )
    assert proof["edge_origin"] == ("legacy" if pending else "none")
    expected_offset = 0 if not pending else 2048 if valid_rows else 1024
    assert offsets == (0, expected_offset)
    if pending:
        (event,) = proof["activations"]
        assert event["window"] is None  # A legacy edge charges the whole pair.
        assert proof["accesses"][event["old_access"]]["op"] == "tile.store"
        assert proof["accesses"][event["new_access"]]["op"] == "tile.add"
    else:
        assert not proof["activations"]


@pytest.mark.parametrize("gm_source", ["stored", "scratch"])
@pytest.mark.parametrize("same_window", [False, True])
@pytest.mark.parametrize(("rows", "cols"), [(4, 32), (8, 16)], ids=["rows", "pitched"])
def test_partial_store_retirement_needs_nonempty_gm_raw(
    gm_source: str, same_window: bool, rows: int, cols: int
):
    reload_row = 0 if same_window else 8
    proof, offsets, _ = _analyze(
        "inp: pl.Tensor[[8,32],pl.FP32], scratch: pl.InOut[pl.Tensor[[16,32],pl.FP32]], "
        f"side: pl.Out[pl.Tensor[[{rows},{cols}],pl.FP32]], out: pl.Out[pl.Tensor[[16,32],pl.FP32]]",
        f"""source = pl.load(inp,[0,0],[8,32],target_memory=pl.Mem.Vec)
view = pl.tile.slice(source,[{rows},{cols}],[0,0])
stored = pl.store(view,[0,0],scratch)
reload = pl.load({gm_source},[{reload_row},0],[{rows},{cols}],target_memory=pl.Mem.Vec)
bridge = pl.add(reload,reload)
side_result = pl.store(bridge,[0,0],side)
used = pl.mul(source,2.0)
following = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
first_result = pl.store(used,[0,0],out)
return pl.store(following,[8,0],first_result)""",
        ("source", "following"),
    )
    assert proof["edge_origin"] == ("none" if same_window else "directional_windows")
    # The mul result shares source's base and stays live across the fill.
    # The selected bases can therefore agree despite distinct penalties.
    assert offsets == (0, 1024)
    direction = proof["directional_proofs"][0]
    store_witnesses = [
        witness
        for witness in direction["witnesses"]
        if proof["accesses"][witness["old_access"]]["op"] == "tile.store"
    ]
    assert {witness["last_access"] for witness in store_witnesses} == {
        "later_completion_covers_bytes" if same_window else "possibly_outstanding_terminal"
    }
    if same_window:
        assert not proof["activations"]
        return

    # The gap between pitched rows is absent from the physical store footprint.
    windows = (
        [(0, 4 * 128, 0, 1024)] if cols == 32 else [(i * 128, i * 128 + 64, 0, 1024) for i in range(rows)]
    )
    assert [event["window"] for event in proof["activations"]] == windows
    edge = next(edge for edge in proof["production_edges"] if edge["second_name"].startswith("following"))
    assert edge["cost"] == 1 and "windows" in edge and edge["windows"] == windows


def test_symbolic_reload_at_join_needs_nonempty_transfer():
    args = (
        "inp: pl.Tensor[[8,32], pl.FP32], scratch: pl.Tensor[[8,32], pl.FP32], "
        "aux: pl.Tensor[[8,32], pl.FP32], side: pl.Tensor[[8,32], pl.FP32], "
        "out: pl.Out[pl.Tensor[[16,32], pl.FP32]], predicate: pl.Scalar[pl.BOOL], rows: pl.Scalar[pl.INDEX]"
    )
    body = """source = pl.load(inp,[0,0],[8,32],target_memory=pl.Mem.Vec)
partial = pl.load(inp,[0,0],[8,32],valid_shape=[rows,32],target_memory=pl.Mem.Vec)
stored = pl.store(source,[0,0],scratch)
updated = pl.store(partial,[0,0],aux)
if predicate:
    reload = pl.load(updated,[0,0],[8,32],valid_shape=[rows,32],target_memory=pl.Mem.Vec)
    bridge = pl.add(reload,reload)
    side_result = pl.store(bridge,[0,0],side)
else:
    other = pl.load(updated,[0,0],[8,32],valid_shape=[rows,32],target_memory=pl.Mem.Vec)
    other_bridge = pl.add(other,other)
    other_result = pl.store(other_bridge,[0,0],side)
used = pl.add(source,source)
following = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
a = pl.store(used,[0,0],out)
return pl.store(following,[8,0],a)"""
    # Both arms consume the same GM version and window. When rows is zero
    # neither arm proves the earlier store on the same DMA pipe has drained.
    partial, _, _ = _analyze(args, body, ("partial", "reload"))
    assert partial["gm_dependencies"][0]["value_dependency"] == "proved_same_gm_raw"
    proof, _, _ = _analyze(args, body, ("source", "following"))
    assert proof["edge_origin"] == "legacy"
    positive, _, _ = _analyze(args, body.replace("[rows,32]", "[8,32]"), ("source", "following"))
    assert positive["edge_origin"] == "none"


@pytest.mark.parametrize("position", ["before", "after", "inside", "separate"])
def test_directional_domains_are_local(position: str):
    separate_loop = """for i in pl.range(3):
    temp = pl.tile.full([1,8], dtype=pl.FP32,value=0.0)
    unused = pl.store(temp,[i,0],side)"""
    old = """prior = pl.tile.full([4,16],dtype=pl.FP32,value=0.0)
view = pl.tile.slice(prior,[1,16],[1,0])
stored = pl.store(view,[0,0],first)"""
    new = """following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)
updated = pl.store(following,[0,0],second)"""
    if position in {"inside", "separate"}:
        new = "for j in pl.range(2):\n" + indent(new, "    ")
    if position == "separate":
        old = "for i in pl.range(2):\n" + indent(old, "    ")
    blocks = [old, new]
    if position == "before":
        blocks.insert(0, separate_loop)
    elif position == "after":
        blocks.append(separate_loop)
    proof, _, _ = _analyze(
        "first: pl.Tensor[[1,16],pl.FP32], second: pl.Tensor[[1,8],pl.FP32], side: pl.Tensor[[3,8],pl.FP32]",
        "\n".join(blocks),
        ("prior", "following"),
    )
    assert proof["edge_origin"] == ("directional_windows" if position in {"before", "after"} else "none")
    if position in {"before", "after"}:
        assert [event["window"] for event in proof["activations"]] == [(64, 128, 0, 32)]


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
    ("guard", "repeat", "fenced"),
    [
        ("i == 0", False, False),
        ("i < 2", True, False),
        ("i != 1", True, False),
        ("i < n", True, False),
        ("i != 1", False, True),
    ],
)
def test_reverse_handoff_needs_two_visits(guard: str, repeat: bool, fenced: bool):
    # A fence on the intervening inactive visit also drains the old store.
    fence = "if i == 1:\n        pl.system.barrier(pipe=pl.PipeType.ALL)" if fenced else ""
    proof, _, _ = _analyze(
        "a: pl.Tensor[[8,32],pl.FP32], b: pl.Tensor[[8,32],pl.FP32], n: pl.Scalar[pl.INDEX]",
        f"""for i in pl.range(3):
    {fence}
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


@pytest.mark.parametrize(
    ("stop", "guard", "possible"),
    [
        ("pl.cast(not (p and q), pl.INDEX) * 2", "q", False),
        ("pl.cast(p or q, pl.INDEX) * 2", "q", True),
        ("pl.cast(p or q, pl.INDEX) * 2", "q and not p", False),
        ("n", "q", True),
        ("n", "q and not p", False),
    ],
)
def test_dynamic_handoff_requires_joint_entry(stop: str, guard: str, possible: bool):
    proof, offsets, peaks = _analyze(
        "out: pl.InOut[pl.Tensor[[16,32],pl.FP32]], p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL], "
        "n: pl.Scalar[pl.INDEX]",
        f"""for i in pl.range({stop}):
    if p:
        x = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
        a = pl.store(x,[0,0],out)
    if {guard}:
        y = pl.tile.full([8,32],dtype=pl.FP32,value=2.0)
        b = pl.store(y,[8,0],out)""",
        ("x", "y"),
    )
    assert proof["edge_origin"] == ("legacy" if possible else "none")
    assert (offsets[0] != offsets[1]) == possible
    assert peaks["Vec"] == (2048 if possible else 1024)


@pytest.mark.parametrize("guard", ["p", "not p"])
def test_dynamic_handoff_fences_use_the_entry_assignment(guard: str):
    # The first fence covers the forward handoff and the second covers the backedge.
    proof, offsets, _ = _analyze(
        "out: pl.InOut[pl.Tensor[[16,32],pl.FP32]], p: pl.Scalar[pl.BOOL]",
        f"""for i in pl.range(pl.cast(p, pl.INDEX) * 2):
    x = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
    a = pl.store(x,[0,0],out)
    if {guard}:
        pl.system.barrier(pipe=pl.PipeType.ALL)
    y = pl.tile.full([8,32],dtype=pl.FP32,value=2.0)
    b = pl.store(y,[8,0],out)
    if {guard}:
        pl.system.barrier(pipe=pl.PipeType.ALL)""",
        ("x", "y"),
    )
    assert proof["edge_origin"] == ("none" if guard == "p" else "legacy")
    assert (offsets[0] == offsets[1]) == (guard == "p")


@pytest.mark.parametrize(
    ("stop", "repeat"),
    [("pl.cast(p, pl.INDEX)", False), ("pl.cast(p, pl.INDEX) * 2", True), ("n", True)],
)
def test_dynamic_reverse_handoff_needs_two_visits(stop: str, repeat: bool):
    proof, _, _ = _analyze(
        "a: pl.Tensor[[8,32],pl.FP32], b: pl.Tensor[[8,32],pl.FP32], p: pl.Scalar[pl.BOOL], "
        "n: pl.Scalar[pl.INDEX]",
        f"""for i in pl.range({stop}):
    first = pl.tile.full([8,32], dtype=pl.FP32, value=0.0)
    used = pl.add(first,first)
    ax = pl.store(used,[0,0],a)
    second = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
    bx = pl.store(second,[0,0],b)""",
        ("first", "second"),
    )
    assert proof["edge_origin"] == ("legacy" if repeat else "none")
    if repeat:
        assert proof["activations"][0]["iteration"] == "later_visit"


@pytest.mark.parametrize(
    ("cols", "payload", "scratch", "eligible"),
    [
        (64, "source", "x", True),
        (64, "source", "spare", True),
        (128, "source", "x", False),
        (64, "x", "spare", False),
        (64, "x", "x", False),
    ],
)
def test_whole_handoff_ignores_only_bypassed_scratch(cols: int, payload: str, scratch: str, eligible: bool):
    proof, _, _ = _analyze(
        f"src: pl.Tensor[[16,{cols}],pl.FP32], dst: pl.Out[pl.Tensor[[8,1],pl.FP32]], "
        f"out: pl.Out[pl.Tensor[[16,{cols}],pl.FP32]]",
        f"""x = pl.load(src,[0,0],[8,{cols}],target_memory=pl.Mem.Vec)
written = pl.store(x,[0,0],out)
spare = pl.tile.create([8,{cols}],dtype=pl.FP32, target_memory=pl.Mem.Vec)
source = pl.tile.full([8,{cols}],dtype=pl.FP32,value=1.0)
result = pl.tile.row_sum({payload},{scratch})
y = pl.load(src,[8,0],[8,{cols}],target_memory=pl.Mem.Vec)
a = pl.store(result,[0,0],dst)
return a, pl.store(y,[8,0],written)""",
        ("x", "y"),
    )
    assert proof["edge_origin"] == ("legacy" if eligible else "none")
    if eligible:
        event = proof["activations"][0]
        assert proof["accesses"][event["old_access"]]["op"] == "tile.store"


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


def test_directional_access_limit_counts_only_overflow():
    at_limit, _ = _store_work(31, 1, True, guarded=False)
    over_limit, _ = _store_work(32, 1, True, guarded=False)
    assert at_limit["bounded_analysis_fallbacks"] == 0
    assert over_limit["bounded_analysis_fallbacks"] == 1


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


@pytest.mark.parametrize("trips", [0, 1])
def test_store_cannot_handoff_to_a_nonexistent_successor_visit(trips: int):
    # Keep the original loop through InitMemRef so recognition sees the
    # zero-trip body before an optimization can remove it.
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.AIV)
def main(a: pl.Tensor[[8,32],pl.FP32], b: pl.Tensor[[8,32],pl.FP32]):
    for i in pl.range({trips}):
        first = pl.tile.full([8,32],dtype=pl.FP32,value=0.0)
        used = pl.add(first,first)
        ax = pl.store(used,[0,0],a)
        second = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
        bx = pl.store(second,[0,0],b)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = passes.init_mem_ref()(ir.Program([function], "main", function.span))
        lowered = next(iter(program.functions.values()))
        intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
        names = {item["name"].split("__ssa")[0]: i for i, item in enumerate(intervals)}
        proof = testing.explain_dsa_reuse_penalties(lowered, names["first"], names["second"], program=program)
        reference = testing.recognize_dsa_reuse_penalties(
            lowered, reference_enumeration=True, program=program
        )
    trace = ["overwrite", "store"] * trips
    assert proof["production_edges"] == reference
    assert bool(proof["activations"]) == _outstanding_at_write(trace)


@pytest.mark.parametrize("scoped", [31, 32, 33])
@pytest.mark.parametrize("between", [False, True])
def test_scope_fence_budget_excludes_unconditional_regions(scoped: int, between: bool):
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    # The 128 top-level fences surround the actual handoff. An additional
    # top-level fence between its endpoints still completes it at overflow.
    flood = (barrier + "\n") * 64
    guarded = "if p:\n" + indent((barrier + "\n") * scoped, "    ")
    direct = barrier + "\n" if between else ""
    fn = pl.parse(f"""@pl.function(type=pl.FunctionType.AIV)
def main(scratch: pl.Tensor[[8,32],pl.FP32], dst: pl.Tensor[[8,6],pl.INT32], p: pl.Scalar[pl.BOOL]):
{indent(flood, "    ")}    prior = pl.tile.full([8,32],dtype=pl.FP32,value=0.0)
    stored = pl.store(prior,[0,0],scratch)
{indent(guarded + direct, "    ")}    following = pl.tile.full([8,8],dtype=pl.INT32,value=0)
    partial = pl.tile.set_validshape(following,8,6)
    followed = pl.store(partial,[0,0],dst)
{indent(flood, "    ")}""")
    assert isinstance(fn, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = passes.init_mem_ref()(ir.Program([fn], "main", fn.span))
        lowered = next(iter(program.functions.values()))
        proof = testing.explain_dsa_reuse_penalties(lowered, 0, 1, program=program)
        reference = testing.recognize_dsa_reuse_penalties(
            lowered, reference_enumeration=True, program=program
        )
    traces = [
        ["fence"] * 64 + ["store"] + ["fence"] * (scoped * p + between) + ["overwrite"] + ["fence"] * 64
        for p in (False, True)
    ]
    assert proof["production_edges"] == reference
    # The capped analysis can decline a concrete bypass at 33 scoped sites.
    assert bool(proof["activations"]) == (scoped <= 32 and any(map(_outstanding_at_write, traces)))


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


def test_guarded_direct_consumer_orders_alias_read():
    # The direct read needs the load, then the alias read follows on V.
    # The load alone cannot prove completion to the aliased consumer.
    proof, offsets, peaks = _analyze(
        "inp: pl.Tensor[[1,8],pl.FP32], predicate: pl.Scalar[pl.BOOL], "
        "before: pl.Out[pl.Tensor[[1,1,8],pl.FP32]], side: pl.Out[pl.Tensor[[1,1,8],pl.FP32]], "
        "scratch: pl.Out[pl.Tensor[[1,1,8],pl.FP32]]",
        """prior = pl.tile.full([1,8],dtype=pl.FP32,value=0.0)
saved = pl.tile.store(prior,[0,0,0],before,shapes=[1,1,8])
source = pl.load(inp,[0,0],[1,8])
view = pl.tile.set_validshape(source,1,8)
if predicate:
    direct = pl.abs(source)
    one = pl.tile.store(direct,[0,0,0],side,shapes=[1,1,8])
    alias = pl.abs(view)
    two = pl.tile.store(alias,[0,0,0],side,shapes=[1,1,8])
return pl.tile.store(source,[0,0,0],scratch,shapes=[1,1,8])""",
        ("prior", "source"),
    )

    assert proof["edge_origin"] == "explicit_nd_store"
    assert offsets == (0, 32) and peaks["Vec"] == 64


@pytest.mark.parametrize("same_arm", [True, False])
def test_nonterminal_direct_consumer_retires_load_only_on_its_path(same_arm: bool):
    # The last vector read names a view. Only the earlier read names
    # source itself, and it proves completion only on the taken path.
    pad = "    " if same_arm else ""
    proof, _, _ = _analyze(
        "inp: pl.Tensor[[8,32],pl.FP32], predicate: pl.Scalar[pl.BOOL], "
        "side: pl.Out[pl.Tensor[[16,32],pl.FP32]], out: pl.Out[pl.Tensor[[8,32],pl.FP32]]",
        f"""source = pl.load(inp,[0,0],[8,32])
view = pl.tile.set_validshape(source,8,32)
if predicate:
    direct = pl.abs(source)
    one = pl.store(direct,[0,0],side)
    alias = pl.abs(view)
    two = pl.store(alias,[8,0],one)
{pad}following = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
{pad}done = pl.store(following,[0,0],out)""",
        ("source", "following"),
    )
    assert proof["edge_origin"] == ("none" if same_arm else "legacy")


def _assert_pipeline_scratch_weights(placement, then_bonus: bool, else_bonus: bool):
    assert placement["relaxed_attempt"] is not None and placement["relaxed_attempt"]["status"] == "feasible"
    # The two first-stage loads and final-stage scratch roots are in then/else order.
    expected = {(0, 25): then_bonus, (4, 29): else_bonus}
    relaxations = {entry["intervals"]: entry for entry in placement["relaxations"]}
    penalties = {(edge["first_interval"], edge["second_interval"]): edge for edge in placement["penalties"]}
    offsets = placement["selected_offsets"]
    buffers = placement["buffers"]
    assert offsets is not None
    for pair, bonus in expected.items():
        weight = 2 if bonus else 1
        relaxation = relaxations[pair]
        penalty = penalties[pair]
        assert relaxation["reason"] == ("guarded_scratch_handoff" if bonus else "pipeline_stage")
        assert relaxation["weight"] == penalty["weight"] == weight
        assert penalty["strict_weight"] is None and not penalty["windows"]
        # Coefficients are independent of whether the selected storage overlaps.
        overlaps = max(offsets[i] for i in pair) < min(offsets[i] + buffers[i]["size"] for i in pair)
        assert penalty["contribution"] == weight * overlaps

    assert {
        (w["initial_interval"], w["terminal_interval"], w["guard_value"], w["stages"])
        for w in placement["pipeline_turnovers"]
    } == {(pair[0], pair[1], pair[0] == 0, (3, 0)) for pair, bonus in expected.items() if bonus}


@pytest.mark.parametrize(
    ("yes", "no"), [("inp", "inp"), ("state", "state"), ("inp", "state"), ("out", "out")]
)
def test_pipeline_scratch_bonus_requires_independent_source(yes: str, no: str):
    def branch(source: str) -> str:
        return f"""            data = pl.load({source},[0,0],[16,512])
            scratch = pl.tile.create([16,512],dtype=pl.FP32)
            sums = pl.tile.row_sum(data,scratch)
            expanded = pl.tile.row_expand(data,sums)
            updated = pl.store(expanded,[0,0],state)
            result = pl.yield_(updated)"""

    function = pl.parse(f"""@pl.function(type=pl.FunctionType.AIV)
def main(inp: pl.Tensor[[16,512],pl.FP32], flag: pl.Scalar[pl.BOOL],
         out: pl.InOut[pl.Tensor[[16,512],pl.FP32]]):
    for k,(state,) in pl.pipeline(16, stage=4, init_values=(out,)):
        if flag:
{branch(yes)}
        else:
{branch(no)}
        final = pl.yield_(result)
    return final
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, lowered = _before_allocation(function)
        placement = testing.get_dsa_allocation_decision(lowered, program)["placement"]
    # Both the returned version and the original parameter can name the GM
    # bytes written by the previous visit. Two external parameters may alias.
    _assert_pipeline_scratch_weights(placement, then_bonus=False, else_bonus=False)


@pytest.mark.parametrize(
    "mode", ["independent", "scalar_then", "scalar_else", "dead_then", "live_read", "unused_scratch"]
)
def test_pipeline_scratch_bonus_requires_independent_issue(mode: str):
    # Keep tile bytes and pipeline pressure fixed. A one-repeat row uses
    # only the source and result of TROWSUM even with a scratch argument.
    rows, cols = (128, 64) if mode == "unused_scratch" else (16, 512)

    def branch(side: str) -> str:
        row = "row" if mode == f"scalar_{side}" else "k"
        return f"""            data = pl.load(inp,[{row},0],[{rows},{cols}])
            scratch = pl.tile.create([{rows},{cols}],dtype=pl.FP32)
            sums = pl.tile.row_sum(data,scratch)
            value = pl.tile.read(sums,[0,0])
            expanded = pl.tile.row_expand(data,sums)
            extra = pl.tile.read(expanded,[0,0])
            next_row = pl.cast(value + extra > 0.0,pl.INDEX) * 16
            result = pl.yield_(next_row)"""

    predicate = "flag"
    setup = ""
    if mode in ("dead_then", "live_read"):
        test = "(bit > 3) and (bit == 2)" if mode == "dead_then" else "bit > 3"
        setup = f"    bit = pl.tensor.read(mask,[0])\n    ok = {test}\n"
        predicate = "ok"
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.AIV)
def main(inp: pl.Tensor[[{rows + 16},{cols}],pl.FP32], flag: pl.Scalar[pl.BOOL],
         mask: pl.Tensor[[1],pl.INT32], out: pl.Out[pl.Tensor[[32,32],pl.FP32]]):
{setup}    for k,(row,) in pl.pipeline(16,stage=4,init_values=(pl.const(0,pl.INDEX),)):
        if {predicate}:
{branch("then")}
        else:
{branch("else")}
        final = pl.yield_(result)
    output = pl.tile.full([1,32],dtype=pl.FP32,value=1.0)
    return pl.store(output,[final,0],out)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, lowered = _before_allocation(function)
        placement = testing.get_dsa_allocation_decision(lowered, program)["placement"]
    _assert_pipeline_scratch_weights(
        placement,
        then_bonus=mode not in ("scalar_then", "dead_then", "unused_scratch"),
        else_bonus=mode not in ("scalar_else", "unused_scratch"),
    )


def _before_allocation(fn: ir.Function) -> tuple[ir.Program, ir.Function]:
    program = ir.Program([fn], "main", fn.span)
    manager = PassManager(OptimizationStrategy.Default)
    for name, step in zip(manager.pass_names, manager.passes, strict=True):
        if name == "AllocateMemoryAddr":
            break
        program = step(program)
    return program, next(iter(program.functions.values()))


@pytest.mark.parametrize(
    ("rows", "stages", "strict", "relaxed", "status", "eligible"),
    [
        (16, 1, "feasible", None, "feasible", 0),
        (16, 2, "feasible", None, "feasible", 1),
        (49, 2, "search_exhausted", "feasible", "feasible", 1),
        (89, 2, "no_fit", "feasible", "feasible", 1),
        (93, 2, None, None, "capacity_precheck_failed", 1),
    ],
)
def test_pipeline_retry_reports_strict_search_outcome(rows, stages, strict, relaxed, status, eligible):
    fn = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(inp: pl.Tensor[[{rows * 8}, 512], pl.FP32], out: pl.Out[pl.Tensor[[1, 8], pl.FP32]]):
    for i, (n,) in pl.pipeline(8, stage={stages}, init_values=(pl.const(0, pl.INDEX),)):
        data = pl.load(inp, [i * {rows}, 0], [{rows}, 512])
        element = pl.tile.read(data, [0, 0])
        val = pl.cast(element > 0.0, pl.INDEX)
        result = pl.yield_(val + n)
    output = pl.tile.full([1, 8], dtype=pl.FP32, value=1.0)
    return pl.store(output, [0, 0], out)
""")
    assert isinstance(fn, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, lowered = _before_allocation(fn)
        placement = testing.get_dsa_allocation_decision(lowered, program)["placement"]
    assert placement["status"] == status
    strict_attempt, relaxed_attempt = placement["strict_attempt"], placement["relaxed_attempt"]
    assert (strict_attempt["status"] if strict_attempt else None) == strict
    assert (relaxed_attempt["status"] if relaxed_attempt else None) == relaxed
    assert len(placement["eligible_pipeline_pairs"]) == eligible
    assert len(placement["relaxations"]) == int(relaxed is not None)
    assert not placement["pipeline_turnovers"]


def test_guarded_execution_work_scales_with_statements():
    n, visits = 64, 4
    body = []
    for i in range(n):
        if i % 4 == 0:
            body.extend(["        if b and c and d:", "            pl.system.barrier(pipe=pl.PipeType.ALL)"])
        guard = "p" if i % 2 else "not p"
        body.extend(
            [
                f"        if {guard}:",
                f"            v{i} = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)",
                f"            s{i} = pl.store(v{i},[{i},0],out)",
            ]
        )
    fn = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def main(out: pl.Out[pl.Tensor[[{n},8],pl.FP32]], p: pl.Scalar[pl.BOOL],
         b: pl.Scalar[pl.BOOL], c: pl.Scalar[pl.BOOL], d: pl.Scalar[pl.BOOL]):
    for k in pl.range({visits}):
"""
        + "\n".join(body)
        + "\n"
    )
    assert isinstance(fn, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, lowered = _before_allocation(fn)
        decision = testing.get_dsa_allocation_decision(lowered, program)
        assert decision["production_edges"] == testing.recognize_dsa_reuse_penalties(
            lowered, reference_enumeration=True, program=program
        )
    # Exactly two mutually exclusive groups of 32. Every same-group pair
    # can hand off on the bypass of all sixteen conditional fences.
    edges = decision["production_edges"]
    assert edges is not None
    assert {(edge["first_interval"], edge["second_interval"]) for edge in edges} == {
        (i, j) for i in range(n) for j in range(i + 1, n) if i % 2 == j % 2
    }
    work = decision["placement"]["recognition_work"]
    assert work["candidate_pairs"] == 2016
    assert 0 < work["execution_scenarios"] <= (128 + 16) * 4 * 16
    assert 0 < work["guard_nodes"] <= 3 * work["execution_scenarios"]
    assert 0 < work["fence_probes"] <= 16 * 17 // 2
    assert work["bounded_analysis_fallbacks"] == 0


def _partial_store_work(n: int, guarded: bool, stores: int = 1):
    body = []
    for i in range(n):
        if i % (n // 16) == 0:
            # Keep all four parameters active even without per-root guards.
            body.extend(
                ["        if p and b and c and d:", "            pl.system.barrier(pipe=pl.PipeType.ALL)"]
            )
        pad = "        "
        if guarded:
            guard = "p" if i % 2 == 0 else "not p"
            body.append(f"{pad}if {guard}:")
            pad += "    "
        body.extend(
            [
                f"{pad}v{i} = pl.tile.full([2,8],dtype=pl.FP32,value=0.0)",
                f"{pad}r{i} = pl.tile.slice(v{i},[1,8],[0,0])",
            ]
        )
        body.extend(f"{pad}s{i}_{j} = pl.store(r{i},[{i},0],out)" for j in range(stores))
    fn = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def main(out: pl.Out[pl.Tensor[[{n},8],pl.FP32]], p: pl.Scalar[pl.BOOL],
         b: pl.Scalar[pl.BOOL], c: pl.Scalar[pl.BOOL], d: pl.Scalar[pl.BOOL]):
    for i in pl.range(4):
"""
        + "\n".join(body)
        + "\n"
    )
    assert isinstance(fn, ir.Function)
    program = passes.init_mem_ref()(ir.Program([fn], "main", fn.span))
    function = program.get_function("main")
    assert isinstance(function, ir.Function)
    return program, function


@pytest.mark.parametrize("n", [16, 32, 64])
@pytest.mark.parametrize("guarded", [False, True])
def test_partial_store_work_is_reused_across_paired_roots(n: int, guarded: bool):
    program, function = _partial_store_work(n, guarded)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        decision = testing.get_dsa_allocation_decision(function, program)
        reference = testing.recognize_dsa_reuse_penalties(
            function, reference_enumeration=True, program=program
        )
    edges = decision["production_edges"]
    assert edges is not None and edges == reference
    # With invariant guards the later root hands off to the earlier root on
    # the next visit. At least one assignment bypasses the guarded fences.
    expected = {(a, b) for a in range(n) for b in range(a + 1, n) if not guarded or a % 2 == b % 2}
    assert {(e["first_interval"], e["second_interval"]) for e in edges} == expected
    assert all("windows" in e and e["windows"] == [(0, 64, 0, 32)] for e in edges)
    placement = decision["placement"]
    assert placement["status"] == "feasible"
    work = placement["recognition_work"]
    assert work["directional_budget_fallbacks"] == 0
    assert work["directional_terminal_states"] == n * 4 * (8 if guarded else 16)
    assert work["directional_byte_probes"] <= 4 * work["directional_terminal_states"]
    assert 0 < work["directional_visit_pairs"] <= 6 * len(edges)
    assert 0 < work["directional_fence_queries"] <= work["directional_visit_pairs"]
    assert work["directional_intervening_probes"] <= 4 * len(edges)


@pytest.mark.parametrize(("n", "stores", "bound"), [(48, 8, "mixed"), (128, 1, "pair")])
def test_partial_store_work_budget_drops_complete_roots(n: int, stores: int, bound: str):
    program, function = _partial_store_work(n, guarded=False, stores=stores)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        decision = testing.get_dsa_allocation_decision(function, program)
        reference = testing.recognize_dsa_reuse_penalties(
            function, reference_enumeration=True, program=program
        )
    edges = decision["production_edges"]
    assert edges is not None and edges == reference
    placement = decision["placement"]
    assert placement["status"] == "feasible"
    work = placement["recognition_work"]
    fallbacks = work["directional_budget_fallbacks"]
    assert 0 < fallbacks < n
    assert work["bounded_analysis_fallbacks"] >= fallbacks
    limit = n - fallbacks
    # The mixed case qualifies 33 roots before exhausting the cache.
    # Cross-root reservations reject additional roots after qualification.
    qualified = 33 if bound == "mixed" else n
    if bound == "mixed":
        assert limit < qualified < n
    assert work["directional_terminal_states"] == qualified * stores * 4 * 16
    assert {(e["first_interval"], e["second_interval"]) for e in edges} == {
        (a, b) for a in range(limit) for b in range(a + 1, limit)
    }
    assert all("windows" in e and e["windows"] == [(0, 64, 0, 32)] for e in edges)
    pairs = [(0, limit), (0, 1), (limit, 0)]
    batch = testing.explain_dsa_reuse_penalties_batch(function, pairs, program=program)
    assert [row["edge_origin"] for row in batch] == ["none", "directional_windows", "none"]
    assert batch[0] == batch[2] and all(row["production_edges"] == edges for row in batch)


def test_execution_budget_does_not_prove_missing_visits_impossible():
    # With 16 assignments and 8 visits, the budget covers 512 statements.
    # It runs out within root 5, leaving even the fill of root 6 uncached.
    body = []
    for root in range(7):
        body.append(f"        v{root} = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)")
        for i in range(90):
            row = root * 90 + i
            body.append(
                f"        if p and b and c and d:\n            s{row} = pl.store(v{root},[{row},0],out)"
            )
    fn = pl.parse(
        """@pl.function(type=pl.FunctionType.AIV)
def main(out: pl.Out[pl.Tensor[[630,8],pl.FP32]], p: pl.Scalar[pl.BOOL],
         b: pl.Scalar[pl.BOOL], c: pl.Scalar[pl.BOOL], d: pl.Scalar[pl.BOOL]):
    for k in pl.range(8):
"""
        + "\n".join(body)
        + "\n"
    )
    assert isinstance(fn, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, lowered = _before_allocation(fn)
        decision = testing.get_dsa_allocation_decision(lowered, program)
        edges = decision["production_edges"]
        assert edges == testing.recognize_dsa_reuse_penalties(
            lowered, reference_enumeration=True, program=program
        )
    work = decision["placement"]["recognition_work"]
    assert work["execution_scenarios"] == 65_536 and work["bounded_analysis_fallbacks"] > 0
    assert edges is not None
    assert {(edge["first_interval"], edge["second_interval"]) for edge in edges} == {
        (i, j) for i in range(7) for j in range(i + 1, 7)
    }


@pytest.mark.parametrize("stores", [64, 507, 508, 509, 520])
def test_supplemental_execution_budget_preserves_directional_windows(stores: int):
    body = []
    for root in range(3):
        body.extend(
            [
                "        if p:" if root < 2 else "        if b and c and d:",
                f"            v{root} = pl.tile.full([2,8],dtype=pl.FP32,value=0.0)",
                f"            r{root} = pl.tile.slice(v{root},[1,8],[0,0])",
            ]
        )
        body.extend(
            f"            s{root}_{i} = pl.store(r{root},[{root + i},0],out)"
            for i in range(stores if root == 2 else 1)
        )
    fn = pl.parse(
        """@pl.function(type=pl.FunctionType.AIV)
def main(out: pl.Out[pl.Tensor[[640,8],pl.FP32]], p: pl.Scalar[pl.BOOL],
         b: pl.Scalar[pl.BOOL], c: pl.Scalar[pl.BOOL], d: pl.Scalar[pl.BOOL]):
    for i in pl.range(8):
"""
        + "\n".join(body)
        + "\n"
    )
    assert isinstance(fn, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, lowered = _before_allocation(fn)
        decision = testing.get_dsa_allocation_decision(lowered, program)
        intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
        ids = {interval["name"].split("__ssa")[0]: i for i, interval in enumerate(intervals)}
        left, right = ids["v0"], ids["v1"]
        proof = testing.explain_dsa_reuse_penalties(lowered, left, right, program=program)
        assert proof["production_edges"] == decision["production_edges"]

    placement = decision["placement"]
    assert placement["status"] == "feasible"
    assert proof["edge_origin"] == "directional_windows"
    offsets, objective = placement["selected_offsets"], placement["objective"]
    assert offsets is not None and objective is not None
    # The outgoing first row must miss the incoming tile. Either address
    # order is feasible and its peak depends on which incumbent wins.
    assert offsets[left] + 32 <= offsets[right] or offsets[right] + 64 <= offsets[left]
    assert objective["reuse_cost"] == 0
    assert objective["peak_by_pool"] == {"Vec": max(offsets.values()) + 64}

    work = placement["recognition_work"]
    # Four masks cover the first two roots. The remaining literal fill is
    # also a possible first writer, so it and its stores use one each.
    # Each mask has 8 visits times 16 assignments.
    masks = 4 + 1 + stores
    assert work["execution_scenarios"] == min(masks * 128, 65_536)
    # The first four masks read p. The last root's guard uses five nodes.
    assert work["guard_nodes"] == 4 * 128 + 5 * (work["execution_scenarios"] - 4 * 128)
    assert work["directional_terminal_states"] == 128
    # Root 2 always exceeds the directional access limit. The supplemental
    # index reports one more fallback only after the remaining budget is full.
    assert work["bounded_analysis_fallbacks"] == 1 + (masks * 128 > 65_536)


def _refill_chain(
    guard: str,
    second: str | None,
    *,
    fence: str = "none",
    stop: str = "2",
    next_guard: str | None = None,
    fence_guard: str | None = None,
):
    args = (
        "p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL], x: pl.Tensor[[16,16],pl.BF16], "
        "w: pl.Tensor[[16,48],pl.BF16], mask: pl.Tensor[[1],pl.INT32], "
        "out: pl.InOut[pl.Tensor[[16,48],pl.FP32]]"
    )
    if fence in ("joint", "disjoint"):
        args = "g: pl.Scalar[pl.BOOL], " + args
    body = """a = pl.load(x,[0,0],[16,16],target_memory=pl.Mem.Mat)
l = pl.tile.move(a,target_memory=pl.Mem.Left)
w0 = pl.load(w,[0,0],[16,48],target_memory=pl.Mem.Mat)
w1 = pl.load(w,[0,0],[16,48],target_memory=pl.Mem.Mat)
bit = pl.tensor.read(mask,[0])
"""
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)\n"
    if fence == "before":
        body += barrier
    body += f"for k in pl.range({stop}):\n    if {guard}:\n"
    for i in range(0 if guard == "p" else 1, 3):
        if fence in ("joint", "disjoint"):
            if i == 1:
                last = "g" if fence == "joint" else "(not g)"
                body += f"    if p and q and {last}:\n" + indent(barrier, "        ")
            if i == 2:
                body += "    if g:\n"
        if i == 1 and second:
            body += f"    if {second}:\n"
        if i == 2:
            if fence_guard is not None:
                body += f"    if {fence_guard}:\n" + indent(barrier, "        ")
            if next_guard is not None or fence_guard is not None:
                body += f"    if {next_guard or second or guard}:\n"
            if fence == "between":
                body += indent(barrier, "        ")
        body += f"""\
        r{i} = pl.tile.extract(w{int(i > 0)},0,{16 * i},[16,16],target_memory=pl.Mem.Right)
        c{i} = pl.tile.matmul(l,r{i})
        s{i} = pl.tile.store(c{i},[0,{16 * i}],out)
"""
    if fence == "after":
        body += barrier
    return _analyze(args, body, ("r1", "r2"), "AIC")


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("fence", ["none", "before", "between", "after"])
@pytest.mark.parametrize(
    "guard,reachable",
    [
        ("k == 0", True),
        ("(k == 0) and (k == 1)", False),
        ("bit > 0", True),
        ("p and (pl.cast(bit, pl.INDEX) == 2)", True),
    ],
)
def test_refill_requires_executable_unordered_sites(ascend_backend, guard, fence, reachable):
    proof, offsets, peak = _refill_chain(guard, None, fence=fence)
    live = reachable and fence != "between"
    assert (proof["edge_origin"] == "matrix_operand_refill") == live
    assert (offsets, peak["Right"]) == (((0, 512), 1024) if live else ((0, 0), 512))


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("fence", ["none", "between"])
@pytest.mark.parametrize("guard", ["p", "p and (pl.cast(bit, pl.INDEX) == 2)"])
@pytest.mark.parametrize(("bound", "compatible"), [("p", True), ("not p", False)])
def test_refill_requires_compatible_loop_entry(ascend_backend, fence, guard, bound, compatible):
    # If the loop requires not p and the body requires p, no refill can issue.
    # An additional dynamic guard cannot make the empty execution path live.
    proof, offsets, _ = _refill_chain(guard, None, fence=fence, stop=f"pl.cast({bound}, pl.INDEX) * 2")
    live = compatible and fence == "none"
    assert proof["edge_origin"] == ("matrix_operand_refill" if live else "none")
    if live:
        assert offsets[0] != offsets[1]


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(
    ("old_guard", "new_guard", "fence_guard", "bound", "live"),
    [
        ("p", "q", None, "not (p and q)", False),
        ("p", "q", None, "p and q", True),
        ("q", "q", "p", "p", False),
        ("q", "q", "p", "not p", True),
    ],
)
def test_refill_requires_one_assignment_for_entry_endpoints_and_fence(
    ascend_backend, old_guard, new_guard, fence_guard, bound, live
):
    # A different assignment cannot justify loop entry or skipping a fence.
    proof, offsets, _ = _refill_chain(
        old_guard, None, stop=f"pl.cast({bound}, pl.INDEX) * 2", next_guard=new_guard, fence_guard=fence_guard
    )
    assert proof["edge_origin"] == ("matrix_operand_refill" if live else "none")
    if live:
        assert offsets[0] != offsets[1]


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(
    "guard",
    [
        "pl.cast(bit, pl.INDEX) > 2147483647",
        "pl.cast(bit, pl.INDEX) < -2147483648",
    ],
)
def test_refill_requires_one_representable_integer_value(ascend_backend, guard):
    proof, offsets, peak = _refill_chain(guard, None)
    assert proof["edge_origin"] == "none"
    assert (offsets, peak["Right"]) == ((0, 0), 512)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("fence,expected", [("joint", 1), ("disjoint", 2)])
def test_guarded_acc_price_needs_one_unfenced_joint_visit(ascend_backend, fence, expected):
    proof, _, _ = _refill_chain("p", "q", fence=fence)
    assert proof["edge_origin"] == "matrix_operand_refill"
    costs = [e["cost"] for e in proof["production_edges"] if e["first_name"].startswith("c0")]
    assert costs == [expected, expected]


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("second", [None, "p", "p and p", "p and q", "q or p", "q and (bit > 0)", "q"])
def test_guarded_acc_price_uses_execution_domain(ascend_backend, second):
    proof, _, _ = _refill_chain("p", second)
    costs = [e["cost"] for e in proof["production_edges"] if e["first_name"].startswith("c0")]
    # An independent Boolean admits the three required cases on one
    # visit. The tensor-read conjunction lacks a complete mask proof.
    assert costs == ([2, 2] if second == "q" else [1, 1])


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(
    ("bound", "expected"),
    [("p", [1, 1]), ("q", [1, 1]), ("p and q", [1, 1]), ("p or q", [2, 2]), ("not (p and q)", [])],
)
def test_guarded_acc_price_requires_loop_entry_for_each_exposure(ascend_backend, bound, expected):
    proof, _, _ = _refill_chain("p", "q", stop=f"pl.cast({bound}, pl.INDEX) * 2")
    # A base edge needs a joint visit. The bonus also needs drain-only and consumer-only visits.
    # When p and q exclude entry together, c1 and c2 still execute together under q alone.
    edges = proof["production_edges"]
    assert [e["cost"] for e in edges if e["first_name"].startswith("c0")] == expected
    assert [e["cost"] for e in edges if e["first_name"].startswith("c1")] == [1]


def _drain_refill_exposure(length: int, side: str, mode: str):
    count = length + 1
    x_rows = 16 * count if side == "Left" else 16
    w_cols = 32 * count if side == "Right" else 32
    args = (
        f"p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL], x: pl.Tensor[[{x_rows},16],pl.BF16], "
        f"w: pl.Tensor[[16,{w_cols}],pl.BF16], out: pl.InOut[pl.Tensor[[16,{32 * count}],pl.FP32]]"
    )
    fixed = ("x_parent", "Left") if side == "Right" else ("w_parent", "Right")
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)\n"
    body = f"""\
x_parent = pl.load(x,[0,0],[{x_rows},16],target_memory=pl.Mem.Mat)
w_parent = pl.load(w,[0,0],[16,{w_cols}],target_memory=pl.Mem.Mat)
fixed = pl.tile.move({fixed[0]},target_memory=pl.Mem.{fixed[1]})
"""
    if mode != "gm_unproved":
        body += barrier
    body += "for k in pl.range(2):\n"
    for i in range(count):
        if side == "Right":
            extract = f"pl.tile.extract(w_parent,0,{i * 32},[16,32],target_memory=pl.Mem.Right)"
            operands = f"fixed, operand{i}"
        else:
            extract = f"pl.tile.extract(x_parent,{i * 16},0,[16,16],target_memory=pl.Mem.Left)"
            operands = f"operand{i}, fixed"
        product = f"pl.tile.matmul({operands})"
        if mode == "accumulate" and i == 2:
            product = f"pl.tile.matmul_acc(c1, {operands})"
        block = f"operand{i} = {extract}\nc{i} = {product}\n"
        if i == 0 and mode == "partial":
            block += "drain_view = pl.tile.slice(c0,[16,16],[0,0])\n"
        payload = "drain_view" if i == 0 and mode == "partial" else f"c{i}"
        if mode == "accumulate" and i == 1:
            body += "    if p:\n" + indent(block, "        ")
            continue
        block += f"s{i} = pl.tile.store({payload},[0,{32 * i}],out)\n"
        guard = "p"
        if i == 2 and mode == "disjoint":
            guard = "not p"
        if i == 2 and mode == "equivalent":
            guard = "p and (q or not q)"
        if mode != "accumulate" or i != 2:
            body += f"    if {guard}:\n"
        body += indent(block, "        ")
        if i == 1 and mode == "fenced":
            body += indent(barrier, "    ")
    return _analyze(args, body, ("c0", "c1"), "AIC")[0]


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(
    ("length", "side", "mode", "expected"),
    [
        (1, "Right", "same", False),
        (2, "Right", "same", True),
        (2, "Left", "equivalent", True),
        (4, "Right", "equivalent", True),
        (2, "Right", "disjoint", False),
        (2, "Left", "fenced", False),
        (2, "Right", "accumulate", False),
        (2, "Right", "partial", False),
        (2, "Left", "gm_unproved", False),
    ],
)
def test_accumulator_exposure_uses_actual_refill_without_expanding_bonus(
    ascend_backend, length, side, mode, expected
):
    proof = _drain_refill_exposure(length, side, mode)
    exposed = [
        witness
        for witness in proof["accumulator_handoffs"]
        if witness["reason"] == "accumulator_drain_refill_exposure"
    ]
    assert bool(exposed) == expected
    assert proof["edge_origin"] != "guarded_acc_store"
    if exposed:
        (witness,) = exposed
        assert witness["execution_path"] == "proved_joint_refill_visit"
        assert witness["completion"] == "potentially_outstanding"
        assert witness["gm_alias"] == "not_applicable"
        assert witness["first_definition"] == "initializing_mad_on_first_iteration"
        drain, new = (proof["accesses"][witness[key]] for key in ("old_access", "new_access"))
        assert (drain["op"], new["op"]) == ("tile.store", "tile.matmul")
        assert witness["shadow_windows"] == [(0, 2048, 0, 2048)]


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("dtype", ["FP16", "BF16"])
@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("barrier", [False, True])
def test_matrix_operand_refill_uses_actual_sites(ascend_backend, dtype, side, barrier):
    # Both operands change, with different roots and different sizes.
    # An intervening transfer separates an extract from its consumer.
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if barrier else ""
    proof, offsets, _ = _analyze(
        f"x: pl.Tensor[[48,16],pl.{dtype}], w: pl.Tensor[[16,48],pl.{dtype}], "
        "out: pl.InOut[pl.Tensor[[48,48],pl.FP32]]",
        f"""a = pl.load(x,[0,0],[16,16],target_memory=pl.Mem.Mat)
b = pl.load(w,[0,0],[16,16],target_memory=pl.Mem.Mat)
c = pl.load(x,[16,0],[32,16],target_memory=pl.Mem.Mat)
d = pl.load(w,[0,16],[16,32],target_memory=pl.Mem.Mat)
r0 = pl.tile.extract(b,0,0,[16,16],target_memory=pl.Mem.Right)
l0 = pl.tile.extract(a,0,0,[16,16],target_memory=pl.Mem.Left)
p0 = pl.tile.matmul(l0,r0)
first = pl.tile.store(p0,[0,0],out)
{fence}
r1 = pl.tile.extract(d,0,0,[16,32],target_memory=pl.Mem.Right)
l1 = pl.tile.extract(c,0,0,[32,16],target_memory=pl.Mem.Left)
p1 = pl.tile.matmul(l1,r1)
return pl.tile.store(p1,[16,16],first)""",
        ("l0", "l1") if side == "Left" else ("r0", "r1"),
        "AIC",
    )
    if barrier:
        assert proof["edge_origin"] == "none"
        assert offsets[0] == offsets[1]
    else:
        assert proof["edge_origin"] == "matrix_operand_refill"
        (event,) = proof["activations"]
        old, new = (proof["accesses"][event[key]] for key in ("old_access", "new_access"))
        assert (old["op"], old["index"], old["phase"]) == ("tile.matmul", int(side == "Right"), "read")
        assert (new["op"], new["phase"]) == ("tile.extract", "write")
        assert offsets[0] != offsets[1]


@pytest.mark.parametrize(("op", "cols"), [("row_sum", 96), ("row_max", 32), ("row_min", 160)])
@pytest.mark.parametrize("mode", ["repeat", "fence", "once", "partial", "alias", "later"])
def test_vec_payload_to_next_dma(op, cols, mode):
    """The terminal payload is independent of whether the operation uses its workspace."""
    scratch = "payload" if mode == "alias" else "workspace"
    valid = ",valid_shape=[4,16]" if mode == "partial" else ""
    tail = {
        "fence": "pl.system.barrier(pipe=pl.PipeType.ALL)",
        "later": "other = pl.tile.add(payload, payload)",
    }.get(mode, "")
    proof, offsets, _ = _analyze(
        "x: pl.Tensor[[12,32],pl.FP16]",
        f"""for i in pl.range({1 if mode == "once" else 3}):
    incoming = pl.load(x,[i*4,0],[4,32]{valid},target_memory=pl.Mem.Vec)
    converted = pl.cast(incoming,target_type=pl.FP32)
    payload = pl.tile.full([4,{cols}],dtype=pl.FP32,value=1.0)
    workspace = pl.tile.create([4,{cols}],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    reduced = pl.tile.{op}(payload, {scratch})
    {tail}""",
        ("incoming", "payload"),
    )
    assert (proof["edge_origin"] == "vector_read_refill") is (mode == "repeat")
    if mode == "repeat":
        event = proof["activations"][0]
        assert proof["accesses"][event["old_access"]]["op"] == f"tile.{op}"
        assert event["window"] == (0, 4 * cols * 4, 0, 4 * 32 * 2)
        assert offsets[0] + 256 <= offsets[1] or offsets[1] + 16 * cols <= offsets[0]


@pytest.mark.parametrize(("cols", "used"), [(32, False), (64, False), (80, True), (192, True)])
def test_vec_refill_distinguishes_workspace_from_payload(cols, used):
    proof, _, _ = _analyze(
        "x: pl.Tensor[[8,16],pl.FP16]",
        f"""for row in pl.range(0,8,2):
    incoming = pl.load(x,[row,0],[2,16],target_memory=pl.Mem.Vec)
    wide = pl.cast(incoming,target_type=pl.FP32)
    payload = pl.tile.full([2,{cols}],dtype=pl.FP32,value=1.0)
    workspace = pl.tile.create([2,{cols}],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    reduced = pl.tile.row_sum(payload,workspace)""",
        ("incoming", "workspace"),
    )
    assert (proof["edge_origin"] == "vector_read_refill") is used
    if used:
        (event,) = proof["activations"]
        access = proof["accesses"][event["old_access"]]
        assert (access["op"], access["index"], access["phase"]) == ("tile.row_sum", 1, "read")
        assert event["window"] is None


@pytest.mark.parametrize(
    ("op", "origin"),
    [("pl.cast(source,target_type=pl.FP16)", "legacy"), ("pl.tile.fillpad(source)", "vector_read_refill")],
)
def test_vec_refill_non_reduction_sources(op, origin):
    proof, _, _ = _analyze(
        "x: pl.Tensor[[8,16],pl.FP16]",
        f"""for row in pl.range(0,8,2):
    incoming = pl.load(x,[row,0],[2,16],target_memory=pl.Mem.Vec)
    wide = pl.cast(incoming,target_type=pl.FP32)
    source = pl.tile.full([2,48],dtype=pl.FP32,value=1.0)
    other = {op}""",
        ("incoming", "source"),
    )
    # A complete legacy frontier takes precedence. The same pair pays once.
    assert proof["edge_origin"] == origin
    edges = [
        e
        for e in proof["production_edges"]
        if e["second_name"].startswith("source") and e["first_name"].startswith("incoming")
    ]
    assert [e["cost"] for e in edges] == [1]


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div", "minimum", "maximum"])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("mode", ["repeat", "fence", "dead"])
def test_vec_refill_pointwise_reads_through_full_reshape(op, index, mode):
    args = "view, left" if index == 0 else "left, view"
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if mode == "fence" else ""
    loop = f"""for i in pl.range(3):
    incoming = pl.load(x,[i,0],[1,32],target_memory=pl.Mem.Vec)
    wide = pl.cast(incoming,target_type=pl.FP32)
    payload = pl.tile.full([16,32],dtype=pl.FP32,value=1.0)
    space = pl.tile.create([16,32],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    result = pl.tile.row_min(payload,space)
    view = pl.tile.reshape(result,[1,16])
    other = pl.tile.{op}({args})
    {fence}"""
    if mode == "dead":
        loop = "if (p or q) and ((not p) and (not q)):\n" + indent(loop, "    ")
    proof, _, _ = _analyze(
        "x: pl.Tensor[[3,32],pl.FP16], p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL]",
        "left = pl.tile.full([1,16],dtype=pl.FP32,value=1.0)\n" + loop,
        ("incoming", "result"),
    )
    assert (proof["edge_origin"] == "vector_read_refill") is (mode == "repeat")
    if mode == "repeat":
        (event,) = proof["activations"]
        access = proof["accesses"][event["old_access"]]
        assert (access["op"], access["index"]) == (f"tile.{op}", index)
        assert event["window"] == (0, 64, 0, 64)


@pytest.mark.parametrize("op", ["row_sum", "row_min", "row_max"])
@pytest.mark.parametrize(
    "mode", ["repeat", "fence", "loop_tail", "loop_head", "partial", "alias", "after", "dead", "long"]
)
def test_vec_exit_reload(op, mode):
    scratch = "payload" if mode == "alias" else "workspace"
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    valid = ",valid_shape=[2,16]" if mode == "partial" else ""
    body = f"""for i in pl.range({63 if mode == "long" else 3}):
    {barrier if mode == "loop_head" else ""}
    payload = pl.tile.full([2,80],dtype=pl.FP32,value=1.0)
    workspace = pl.tile.create([2,80],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    reduced = pl.tile.{op}(payload, {scratch})
    {barrier if mode == "loop_tail" else ""}
{barrier if mode == "fence" else ""}
incoming = pl.load(x,[0,0],[2,32]{valid},target_memory=pl.Mem.Vec)
converted = pl.cast(incoming,target_type=pl.FP32)
{barrier if mode == "after" else ""}"""
    if mode == "dead":
        body = "for j in pl.range(3):\n    if (j == 0) and (j == 1):\n" + indent(body, "        ")
    proof, offsets, _ = _analyze(
        "x: pl.Tensor[[2,32],pl.FP16], p: pl.Scalar[pl.BOOL]", body, ("payload", "incoming")
    )
    hit = mode in ("repeat", "long", "after", "loop_head")
    assert (proof["edge_origin"] == "vector_read_refill") is hit
    if hit:
        (event,) = proof["activations"]
        assert event["iteration"] == "forward" and event["window"] == (0, 640, 0, 128)
        assert offsets[0] + 640 <= offsets[1] or offsets[1] + 128 <= offsets[0]


@pytest.mark.parametrize("mode", ["static", "moving", "pitched", "alias", "fenced"])
def test_vec_payload_window_to_next_dma(mode):
    rows = 2 if mode == "pitched" else 1
    row = "(i % 2) * 2" if mode == "moving" else "1"
    operation = "pl.tile.add(view, view)" if mode == "alias" else "pl.cast(view,target_type=pl.FP16)"
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if mode == "fenced" else ""
    proof, _, _ = _analyze(
        "x: pl.Tensor[[3,16],pl.FP16]",
        f"""for i in pl.range(3):
    incoming = pl.load(x,[i,0],[1,16],target_memory=pl.Mem.Vec)
    temp = pl.cast(incoming,target_type=pl.FP32)
    payload = pl.tile.full([4,32],dtype=pl.FP32,value=1.0)
    row = {row}
    view = pl.tile.slice(payload,[{rows},16],[row,8])
    result = {operation}
    {fence}""",
        ("incoming", "payload"),
    )
    if mode in ("static", "moving"):
        assert proof["edge_origin"] == "vector_read_refill"
        offsets = {160} if mode == "static" else {32, 288}
        assert {event["window"] for event in proof["activations"]} == {
            (offset, offset + 64, 0, 32) for offset in offsets
        }
    else:
        assert proof["edge_origin"] != "vector_read_refill"


@pytest.mark.parametrize(
    "extra", ["", "for j in pl.range(3):\n    other = pl.tile.full([2,80], dtype=pl.FP32, value=2.0)"]
)
def test_vec_exit_one_trip_is_independent_of_other_loops(extra):
    proof, _, _ = _analyze(
        "x: pl.Tensor[[2,32],pl.FP16]",
        f"""for i in pl.range(1):
    payload = pl.tile.full([2,80],dtype=pl.FP32,value=1.0)
    workspace = pl.tile.create([2,80],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    reduced = pl.tile.row_sum(payload,workspace)
incoming = pl.load(x,[0,0],[2,32],target_memory=pl.Mem.Vec)
converted = pl.cast(incoming,target_type=pl.FP32)
{extra}""",
        ("payload", "incoming"),
    )
    assert proof["edge_origin"] != "vector_read_refill"


@pytest.mark.parametrize("incoming", ["before", "after"])
def test_vec_refill_workspace_can_be_bypassed_at_runtime(incoming):
    load = """incoming = pl.load(x,[0,0],[2,32],target_memory=pl.Mem.Vec)
converted = pl.cast(incoming,target_type=pl.FP32)"""
    body = """payload = pl.tile.full([2,80],dtype=pl.FP32,value=1.0)
narrow = pl.tile.set_validshape(payload,2,32)
workspace = pl.tile.create([2,80],dtype=pl.FP32,target_memory=pl.Mem.Vec)
reduced = pl.tile.row_sum(narrow,workspace)"""
    if incoming == "before":
        body = load + "\n" + body
    body = "for i in pl.range(3):\n" + indent(body, "    ")
    if incoming == "after":
        body += "\n" + load
    proof, _, _ = _analyze("x: pl.Tensor[[2,32],pl.FP16]", body, ("workspace", "incoming"))
    assert proof["edge_origin"] != "vector_read_refill"


@pytest.mark.parametrize("stop", ["limit", "limit+1"])
def test_vec_refill_outer_entry_shares_the_window_assignment(stop):
    proof, _, _ = _analyze(
        "x: pl.Tensor[[12,32],pl.FP16], limit: pl.Scalar[pl.INDEX]",
        f"""for group in pl.range({stop}):
    height = pl.max(1,4-limit)
    for i in pl.range(3):
        incoming = pl.load(x,[i*4,0],[4,32],valid_shape=[height,32],target_memory=pl.Mem.Vec)
        converted = pl.cast(incoming,target_type=pl.FP32)
        payload = pl.tile.full([4,80],dtype=pl.FP32,value=1.0)
        workspace = pl.tile.create([4,80],dtype=pl.FP32,target_memory=pl.Mem.Vec)
        reduced = pl.tile.row_sum(payload,workspace)""",
        ("incoming", "payload"),
    )
    assert (proof["edge_origin"] == "vector_read_refill") is (stop == "limit+1")


@pytest.mark.parametrize(
    ("count", "spacing", "extra"),
    [(8, 0, 0), (31, 1, 0), (32, 1, 0), (32, 1, 1), (64, 2, 1), (128, 1, 0)],
)
def test_unconditional_fences_close_candidate_buckets(count: int, spacing: int, extra: int):
    barrier = "    pl.system.barrier(pipe=pl.PipeType.ALL)"
    body, dest = [], "out"
    for i in range(count):
        body.append(f"    a{i} = pl.load(x,[{i},0],[1,32],target_memory=pl.Mem.Vec)")
        body.append(f"    o{i} = pl.store(a{i},[{i},0],{dest})")
        dest = f"o{i}"
        if spacing and (i + 1) % spacing == 0:
            body.append(barrier)
    body.extend([barrier] * extra)
    body.append(f"    return {dest}")
    fn = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def main(x: pl.Tensor[[{count},32],pl.FP32], out: pl.Out[pl.Tensor[[{count},32],pl.FP32]]):
"""
        + "\n".join(body)
        + "\n"
    )
    assert isinstance(fn, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, lowered = _before_allocation(fn)
        decision = testing.get_dsa_allocation_decision(lowered, program)
        reference = testing.recognize_dsa_reuse_penalties(
            lowered, reference_enumeration=True, program=program
        )
        proof = testing.explain_dsa_reuse_penalties(lowered, 0, count - 1, program=program)
    assert proof["production_edges"] == decision["production_edges"] == reference
    expected = count * ((spacing or count) - 1) // 2
    assert len(reference) == expected
    work = decision["placement"]["recognition_work"]
    assert work["candidate_pairs"] == expected
    assert work["fence_probes"] == 0
    if spacing:
        assert not proof["visited_by_enumerator"]
        assert proof["enumeration_reason"] == "ordered_completion"


@pytest.mark.parametrize(
    ("count", "position", "reason"),
    [
        (127, "none", "visited"),
        (127, "before", "visited"),
        (127, "between", "ordered_completion"),
        (128, "none", "incomplete_accesses"),
        (128, "before", "incomplete_accesses"),
        (128, "between", "incomplete_accesses"),
    ],
)
@pytest.mark.parametrize("large_first", [True, False])
def test_pair_completion_requires_both_region_bounds(
    count: int, position: str, reason: str, large_first: bool
):
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    load = "pl.load(x,[0,0],[1,32],target_memory=pl.Mem.Vec)"
    body = [barrier] if position == "before" else []
    dest = "out"
    row = 0
    for name in ("a", "b"):
        if name == "b" and position == "between":
            body.append(barrier)
        body.append(f"{name} = {load}")
        # The load also consumes an access entry. At 128 stores the root
        # misses frontier reservation, on either side of the queried pair.
        stores = count if (name == "a") == large_first else 1
        for _ in range(stores):
            body.append(f"o{row} = pl.store({name},[{row},0],{dest})")
            dest = f"o{row}"
            row += 1
    body.append(f"return {dest}")
    proof, offsets, _ = _analyze(
        f"x: pl.Tensor[[1,32],pl.FP32], out: pl.Out[pl.Tensor[[{row},32],pl.FP32]]",
        "\n".join(body),
        ("a", "b"),
    )
    assert proof["pair_gate"] == "eligible"
    assert proof["enumeration_reason"] == reason
    assert len(proof["production_edges"]) == (1 if reason == "visited" else 0)
    assert offsets == ((0, 128) if reason == "visited" else (0, 0))


@pytest.mark.parametrize("stores", [31, 32, 33])
def test_truncated_directional_inventory_cannot_prove_completion(stores: int):
    body = ["a = pl.load(x,[0,0],[1,32],[1,24],target_memory=pl.Mem.Vec)"]
    dest = "out"
    for row in range(stores):
        body.append(f"o{row} = pl.store(a,[{row},0],{dest})")
        dest = f"o{row}"
    # The load and 32 stores fill even the directional overflow sentinel.
    # The whole-root summary cannot classify the read after the fence.
    body.extend(
        [
            "pl.system.barrier(pipe=pl.PipeType.ALL)",
            "late = pl.tile.fillpad(a,pad_value=pl.PadValue.min)",
            "b = pl.load(x,[0,0],[1,32],target_memory=pl.Mem.Vec)",
            "r = pl.add(b,late)",
            f"return pl.store(r,[{stores},0],{dest})",
        ]
    )
    proof, _, _ = _analyze(
        f"x: pl.Tensor[[1,32],pl.FP32], out: pl.Out[pl.Tensor[[{stores + 1},32],pl.FP32]]",
        "\n".join(body),
        ("a", "b"),
    )
    assert proof["enumeration_reason"] == "incomplete_accesses"
    assert not proof["production_edges"]


def test_directional_endpoints_supply_region_bounds_for_incomplete_root():
    proof, offsets, _ = _analyze(
        "x: pl.Tensor[[2,32],pl.FP32], out: pl.Out[pl.Tensor[[2,32],pl.FP32]]",
        """a = pl.load(x,[0,0],[2,32],target_memory=pl.Mem.Vec)
part = pl.tile.slice(a,[1,32],[0,0])
o = pl.store(part,[0,0],out)
pl.system.barrier(pipe=pl.PipeType.ALL)
b = pl.load(x,[1,0],[1,32],target_memory=pl.Mem.Vec)
return pl.store(b,[1,0],o)""",
        ("a", "b"),
    )
    # The partial store leaves the whole-root frontier incomplete.
    assert proof["pair_gate"] == "eligible"
    assert proof["enumeration_reason"] == "ordered_completion"
    assert not proof["production_edges"]
    assert offsets == (0, 0)


def test_unconditional_fence_preserves_handoffs_for_spanning_root():
    proof, _, _ = _analyze(
        "x: pl.Tensor[[2,32],pl.FP32], out: pl.Out[pl.Tensor[[2,32],pl.FP32]]",
        """a = pl.load(x,[0,0],[1,32],target_memory=pl.Mem.Vec)
pl.system.barrier(pipe=pl.PipeType.ALL)
o = pl.store(a,[0,0],out)
b = pl.load(x,[1,0],[1,32],target_memory=pl.Mem.Vec)
return pl.store(b,[1,0],o)""",
        ("a", "b"),
    )
    assert proof["visited_by_enumerator"]
    assert proof["edge_origin"] != "none"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("op", ["adds", "muls"])
@pytest.mark.parametrize("mode", ["forward", "exit", "backedge", "partial", "address", "fence"])
def test_operand_local_refill_across_scopes(op, mode):
    reduce = f"""a = pl.load(x,[0,0],[16,64],target_memory=pl.Mem.Vec)
ws = pl.tile.create([16,64],dtype=pl.FP32,target_memory=pl.Mem.Vec)
source = pl.tile.row_min(a,ws)
view = pl.tile.reshape(source,[1,16])
result = pl.tile.{op}(view,2.0)"""
    load = "incoming = pl.load(y,[0,0],[4,32],target_memory=pl.Mem.Vec)"
    if mode == "partial":
        load = load.replace("target_memory", "valid_shape=[2,32],target_memory")
    if mode == "address":
        reduce += "\nv = pl.tile.read(result,[0,0])\nidx = pl.cast(v > 0.0,pl.INDEX)"
        load = load.replace("y,[0,0]", "y,[idx,0]")
    if mode == "fence":
        reduce += "\npl.system.barrier(pipe=pl.PipeType.ALL)"
    if mode == "exit":
        reduce = "for i in pl.range(3):\n" + indent(reduce, "    ")
    body = reduce + "\n" + load
    if mode == "backedge":
        body = "for i in pl.range(3):\n" + indent(load + "\n" + reduce, "    ")
    proof, _, _ = _analyze(
        "x: pl.Tensor[[32,64],pl.FP32], y: pl.Tensor[[32,64],pl.FP32]", body, ("source", "incoming")
    )
    assert [w["reason"] for w in proof["vector_exposures"]] == (
        ["vector_read_refill"] if mode == "forward" else []
    )
    assert proof["edge_origin"] == ("vector_read_refill" if mode in {"exit", "backedge"} else "none")


@pytest.mark.parametrize("mode", ["independent", "dependent", "late", "fenced"])
def test_same_pipe_probe_keeps_completion_order(mode):
    source = "c" if mode == "dependent" else "b"
    load = "b = pl.load(y,[0,0],[4,32],target_memory=pl.Mem.Vec)"
    proof, _, _ = _analyze(
        "x: pl.Tensor[[4,32],pl.FP32], y: pl.Tensor[[4,32],pl.FP32]",
        f"""a = pl.load(x,[0,0],[4,32],target_memory=pl.Mem.Vec)
{load if mode != "late" else ""}
c = pl.tile.adds(a,1.0)
{load if mode == "late" else ""}
{"pl.system.barrier(pipe=pl.PipeType.ALL)" if mode == "fenced" else ""}
d = pl.tile.muls({source},2.0)""",
        ("a", "d"),
    )
    assert proof["edge_origin"] == "none"
    assert [w["reason"] for w in proof["vector_exposures"]] == (
        ["same_pipe_vector_reuse"] if mode == "independent" else []
    )


@pytest.mark.parametrize(
    ("width", "other", "outer", "repeats"),
    [
        (15, None, False, True),
        (16, None, False, False),
        (17, None, False, False),
        ("width", None, False, True),
        (17, 15, False, True),
        (16, "width", False, True),
        (16, None, True, True),
    ],
)
def test_distributed_loop_checks_every_launch(width, other, outer, repeats):
    body = """for i in pl.range(start, 16, step):
    a = pl.load(x,[i,0],[1,32],target_memory=pl.Mem.Vec)
    b = pl.cast(a,target_type=pl.FP32)
    c = pl.load(x,[i,0],[1,32],target_memory=pl.Mem.Vec)
    d = pl.cast(c,target_type=pl.FP32)
    out = pl.store(d,[i,0],out)"""
    if outer:
        body = "for j in pl.range(2):\n" + indent(body, "    ")
    second = f"out, done2 = pl.spmd_submit(self.kernel, x, out, core_num={other})" if other else ""
    program = pl.parse(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16,32],pl.FP16],
               out: pl.InOut[pl.Tensor[[16,32],pl.FP32]]) -> pl.Tensor[[16,32],pl.FP32]:
        start = pl.tile.get_block_idx()
        step = pl.cast(pl.tile.get_block_num(),pl.INDEX)
{indent(body, "        ")}
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self,x: pl.Tensor[[16,32],pl.FP16],out: pl.InOut[pl.Tensor[[16,32],pl.FP32]],
             width: pl.Scalar[pl.INDEX]) -> pl.Tensor[[16,32],pl.FP32]:
        with pl.manual_scope():
            out, done = pl.spmd_submit(self.kernel, x, out, core_num={width})
            {second}
        return out
""")
    assert isinstance(program, ir.Program)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        manager = PassManager(OptimizationStrategy.Default)
        for name, step in zip(manager.pass_names, manager.passes, strict=True):
            if name == "AllocateMemoryAddr":
                fn = program.get_function("kernel")
                assert fn is not None
                edges = testing.get_dsa_allocation_decision(fn, program=program)["production_edges"]
                assert edges is not None
                assert edges == testing.recognize_dsa_reuse_penalties(
                    fn, program=program, reference_enumeration=True
                )
                pairs = {(e["first_name"].split("__")[0], e["second_name"].split("__")[0]) for e in edges}
                assert ("a", "c") in pairs
                assert (("a", "d") in pairs) is repeats
            program = step(program)


@pytest.mark.parametrize("op", ["row_sum", "row_min", "row_max"])
@pytest.mark.parametrize("mode", ["repeat", "fenced", "once", "partial"])
def test_competing_store_and_packed_result(op, mode):
    valid = ",valid_shape=[8,64]" if mode == "partial" else ""
    proof, _, _ = _analyze(
        "x: pl.Tensor[[16,64],pl.FP32], out: pl.Out[pl.Tensor[[16,64],pl.FP16]]",
        f"""for i in pl.range({1 if mode == "once" else 3}):
    a = pl.load(x,[0,0],[16,64]{valid},target_memory=pl.Mem.Vec)
    ws = pl.tile.create([16,64],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    result = pl.tile.{op}(a,ws)
    view = pl.tile.reshape(result,[1,16])
    used = pl.tile.adds(view,1.0)
    other = pl.load(x,[0,0],[16,64],target_memory=pl.Mem.Vec)
    writer = pl.cast(other,target_type=pl.FP16)
    out = pl.store(writer,[0,0],out)
    {"pl.system.barrier(pipe=pl.PipeType.ALL)" if mode == "fenced" else ""}
return out""",
        ("result", "writer"),
    )
    competing = [w for w in proof["vector_exposures"] if w["reason"] == "store_vector_overwrite"]
    if mode == "repeat":
        (witness,) = competing
        assert (witness["old_byte_size"], witness["new_byte_size"]) == (2048, 64)
        assert witness["crossed_loop"] is not None
    else:
        assert not competing
