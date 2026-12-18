# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Diagnostic MAD modes do not establish whole-accumulator coverage."""

from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.backend import BackendType


def _explain_pair(
    function: ir.Function,
    first: str,
    second: str,
    *,
    reference: bool = False,
    program: ir.Program | None = None,
):
    intervals = testing.get_dsa_allocation_plan(function)["intervals"]
    ids = {item["name"]: index for index, item in enumerate(intervals)}
    return testing.explain_dsa_reuse_penalties(
        function, ids[first], ids[second], reference_enumeration=reference, program=program
    )


def _matmul_function(partial: bool, body: str, *, counted: bool, drain_prior: bool = False) -> ir.Function:
    partial_view = "left_partial = pl.tile.set_validshape(left, 8, 16)" if partial else ""
    arguments = (
        "predicate: pl.Scalar[pl.BOOL], n: pl.Scalar[pl.INDEX]"
        if counted
        else "predicate: pl.Scalar[pl.BOOL]"
    )
    if drain_prior:
        arguments += ", out: pl.Tensor[[16, 16], pl.FP32]"
    store = "drained = pl.tile.store(prior, [0, 0], out)" if drain_prior else ""
    parsed = pl.parse(f"""\
@pl.function(type=pl.FunctionType.InCore)
def main({arguments}):
    left_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 512)
    right_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 512)
    old_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 1024)
    new_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 1024)
    left: pl.Tile[[16, 16], pl.BF16, pl.MemRef(left_mem, 0, 512), pl.Mem.Left] = pl.tile.create(
        [16, 16], pl.BF16, target_memory=pl.Mem.Left)
    right: pl.Tile[[16, 16], pl.BF16, pl.MemRef(right_mem, 0, 512), pl.Mem.Right] = pl.tile.create(
        [16, 16], pl.BF16, target_memory=pl.Mem.Right)
    {partial_view}
    prior: pl.Tile[[16, 16], pl.FP32, pl.MemRef(old_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul(left, right)
    {store}
    seed: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.create(
        [16, 16], pl.FP32, target_memory=pl.Mem.Acc)
{body}
""")
    assert isinstance(parsed, ir.Function)
    return parsed


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "separate_guard,fence", [(True, None), (False, None), (True, "in_chain"), (True, "before_chain")]
)
@pytest.mark.parametrize("reduction", [False, True], ids=["direct", "loop_result"])
@pytest.mark.parametrize("independent_source", [False, True])
def test_matrix_operand_refill_and_guarded_drain(
    ascend_backend, separate_guard, fence, reduction, independent_source
):
    head = """@pl.function(type=pl.FunctionType.InCore)
def main(p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL], out: pl.Tensor[[16, 48], pl.FP32]):
    lm: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 512)
    m: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1536)
    left: pl.Tile[[16, 16], pl.BF16, pl.MemRef(lm, 0, 512), pl.Mem.Left] = pl.tile.create(
        [16, 16], pl.BF16, target_memory=pl.Mem.Left)
    source: pl.Tile[[16, 48], pl.BF16, pl.MemRef(m, 0, 1536), pl.Mem.Mat] = pl.tile.create(
        [16, 48], pl.BF16, target_memory=pl.Mem.Mat)
"""
    products = []
    for i in range(3):
        head += f"    r{i}: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 512)\n"
        head += f"    c{i}: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 1024)\n"
        products.append(f"""\
rhs{i}: pl.Tile[[16, 16], pl.BF16, pl.MemRef(r{i}, 0, 512), pl.Mem.Right] = pl.tile.extract(
    source, 0, {i * 16}, [16, 16], target_memory=pl.Mem.Right)
acc{i}: pl.Tile[[16, 16], pl.FP32, pl.MemRef(c{i}, 0, 1024), pl.Mem.Acc] = pl.tile.matmul(left, rhs{i})
store{i} = pl.tile.store(acc{i}, [0, {i * 16}], out)
""")
    if reduction:
        # The score store drains the last MAD of a nested K loop. The
        # conservative frontier can retain both the MAD and its store.
        ty = "pl.Tile[[16, 16], pl.FP32, pl.MemRef(c0, 0, 1024), pl.Mem.Acc]"
        products[0] = f"""\
acc0: {ty} = pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Acc)
for k, (carry,) in pl.range(0, 2, init_values=(acc0,)):
    score_rhs: pl.Tile[[16, 16], pl.BF16, pl.MemRef(r0, 0, 512), pl.Mem.Right] = pl.tile.extract(
        source, 0, 0, [16, 16], target_memory=pl.Mem.Right)
    score: {ty} = pl.tile.matmul_acc(carry, left, score_rhs, init_cond=k == 0)
    reduced: {ty} = pl.yield_(score)
store0 = pl.tile.store(reduced, [0, 0], out)
"""
    if independent_source:
        # A different MAT root and a different element type retain the
        # same physical refill and drain, including for a loop result.
        head += """    other_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 1536)
    other: pl.Tile[[16, 48], pl.BF16, pl.MemRef(other_mem, 0, 1536), pl.Mem.Mat] = pl.tile.create(
        [16, 48], pl.BF16, target_memory=pl.Mem.Mat)
"""
        head = head.replace("pl.BF16", "pl.FP16")
        products[2] = products[2].replace("source,", "other,")
        products = [item.replace("pl.BF16", "pl.FP16") for item in products]
    head += "    for i in pl.range(4):\n        if p:\n"
    if separate_guard:
        head += indent(products.pop(0), " " * 12) + "        if q:\n"
    if fence:
        products.insert(-1 if fence == "in_chain" else 0, "pl.system.syncall()\n")
    fn = pl.parse(head + indent("".join(products), " " * 12))
    assert isinstance(fn, ir.Function)
    edges = testing.recognize_dsa_reuse_penalties(fn)
    assert edges == testing.recognize_dsa_reuse_penalties(fn, reference_enumeration=True)
    rhs = _explain_pair(fn, "rhs1", "rhs2")
    expected = ascend_backend == BackendType.Ascend910 and fence != "in_chain"
    assert (rhs["edge_origin"] == "matrix_operand_refill") == expected
    if expected:
        (event,) = rhs["activations"]
        old = rhs["accesses"][event["old_access"]]
        new = rhs["accesses"][event["new_access"]]
        assert (old["op"], old["index"], old["phase"]) == ("tile.matmul", 1, "read")
        assert (new["op"], new["phase"]) == ("tile.extract", "write")
    acc = _explain_pair(fn, "acc0", "acc2")
    boost = expected and separate_guard and fence is None
    assert (acc["edge_origin"] == "guarded_acc_store") == boost
    weights = {(edge["first_name"], edge["second_name"]): edge["cost"] for edge in edges}
    if boost:
        assert weights["rhs1", "rhs2"] == 1
        assert weights["acc0", "acc1"] == weights["acc0", "acc2"] == 2
        assert acc["activations"]
    else:
        assert all(edge["cost"] == 1 for edge in edges)
    reverse = _explain_pair(fn, "acc2", "acc0", reference=True)
    assert reverse["activations"] == acc["activations"]
    assert reverse["production_edges"] == edges


def _peeled_reductions(change, pairs=2, *, guard: str | None = None):
    source = """@pl.function(type=pl.FunctionType.AIC)
def main(mask: pl.Tensor[[1], pl.INT32], out: pl.Tensor[[192, 16], pl.FP32]):
    x = pl.tile.create([32, 64], pl.BF16, target_memory=pl.Mem.Mat)
    w = pl.tile.create([64, 16], pl.BF16, target_memory=pl.Mem.Mat)
"""
    terms = []
    for i in range(2 * pairs):
        source += f"    mem{i}: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 2048)\n"
        ty = f"pl.Tile[[32, 16], pl.FP32, pl.MemRef(mem{i}, 0, 2048), pl.Mem.Acc]"
        acc = "pl.Tile[[32, 16], pl.FP32, pl.Mem.Acc]"
        stage = "2:0" if i == 3 and change == "different_stage" else "1:0"
        attrs = f'attrs={{"pipeline_membership": "{stage}"}}'
        left = f"pop{i}" if i >= pairs else "x"
        second_left = "x" if i == 2 and change == "unrelated_pop" else left
        init = "False" if i == 1 and change == "live" else f"k{i} == 0"
        source += f"    l{i}: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 1024)\n"
        source += f"    r{i}: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 512)\n"
        code = f"""seed{i}: {ty} = pl._dump.call(
    "tile.create", [[32, 16]], {acc}, kwargs={{"dtype": pl.FP32, "target_memory": pl.Mem.Acc}}, {attrs})
"""
        if i >= pairs:
            code += f"pop{i}: pl.Tile[[32, 64], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=0)\n"
        single = change == "single_mad"
        code += f"""for k{i}, (c{i},) in pl.range(0, 64, {16 if single else 32}, init_values=(seed{i},)):
    a{i}: pl.Tile[[32,16],pl.BF16,pl.MemRef(l{i},0,1024),pl.Mem.Left] = pl.tile.extract(
        {left}, 0, k{i}, [32, 16], target_memory=pl.Mem.Left)
    b{i}: pl.Tile[[16,16],pl.BF16,pl.MemRef(r{i},0,512),pl.Mem.Right] = pl.tile.extract(
        w, k{i}, 0, [16, 16], target_memory=pl.Mem.Right)
"""
        if not single:
            code += f"""\
    aa{i} = pl.tile.extract({second_left}, 0, k{i}+16, [32, 16], target_memory=pl.Mem.Left)
    bb{i} = pl.tile.extract(w, k{i}+16, 0, [16, 16], target_memory=pl.Mem.Right)
"""
        code += (
            f'    tmp{i}: {ty} = pl._dump.call("tile.matmul_acc", '
            f"[c{i}, a{i}, b{i}, {init}], {acc}, {attrs})\n"
        )
        if not single:
            code += (
                f'    res{i}: {ty} = pl._dump.call("tile.matmul_acc", '
                f"[tmp{i}, aa{i}, bb{i}, False], {acc}, {attrs})\n"
            )
        value = f"tmp{i}" if single else f"res{i}"
        code += f"    value{i}: {ty} = pl.yield_({value})\n"
        if i < pairs:
            split = int(i == 1 and change == "split")
            code += (
                f'pl._dump.call("tile.tpush_to_aiv", [value{i}], pl._dump.Unknown, '
                f'kwargs={{"split": {split}}})\n'
            )
        else:
            code += f"pl.system.tfree_to_aiv(pop{i}, split=0)\n"
            for j in range(2):
                half = 0 if i == pairs and change == "duplicate_half" else j
                if change == "reverse":
                    half = 1 - j
                if change == "drain_fence" and j:
                    code += "pl.system.barrier(pipe=pl.PipeType.ALL)\n"
                ref = f"pl.MemRef(mem{i}, {1024 * half}, 1024)"
                code += f"""v{i}{j}: pl.Tile[[16, 16], pl.FP32, {ref}, pl.Mem.Acc] = pl._dump.call(
    "tile.slice", [value{i}, [16, 16], [{16 * half}, 0]], pl.Tile[[16, 16], pl.FP32, pl.Mem.Acc])
y{i}{j} = pl.tile.store(v{i}{j}, [{32 * i + 16 * j}, 0], out)
"""
        terms.append(code)
    pipeline = terms[0] + f"for idx in pl.range({2 if change == 'repeat' else 1}):\n"
    fence = "pl.system.syncall()\n" if change == "fence" else ""
    middle = "".join(terms[1:pairs]) + fence + "".join(terms[pairs:-1])
    pipeline += indent(middle, "    ") + terms[-1]
    if change in ("masked", "dead_mask") or guard is not None:
        source += "    bit = pl.tensor.read(mask, [0])\n"
        condition = "0 < pl.cast(bit, pl.INDEX)"
        if change == "dead_mask":
            condition = f"({condition}) and (pl.cast(bit, pl.INDEX) <= 0)"
        if guard is not None:
            source = source.replace("def main(", "def main(p: pl.Scalar[pl.BOOL], ", 1)
            condition = guard
        pipeline = f"if {condition}:\n" + indent(pipeline, "    ")
    return pl.parse(source + indent(pipeline, "    "))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "change",
    [
        "none",
        "longer",
        "masked",
        "dead_mask",
        "single_mad",
        "live",
        "duplicate_half",
        "reverse",
        "drain_fence",
        "repeat",
        "fence",
        "different_stage",
        "split",
        "unrelated_pop",
    ],
)
def test_acc_handoffs(ascend_backend, change):
    pairs = 3 if change == "longer" else 2
    fn = _peeled_reductions(change, pairs)
    assert isinstance(fn, ir.Function)
    edges = testing.recognize_dsa_reuse_penalties(fn)
    assert edges == testing.recognize_dsa_reuse_penalties(fn, reference_enumeration=True)
    # Each edge is independent. A fence, split or live-in affects only
    # the read or write it invalidates, even inside a longer pipeline.
    for i in range(2 * pairs - 1):
        proof = _explain_pair(fn, f"seed{i}", f"seed{i + 1}")
        active = (
            ascend_backend == BackendType.Ascend910
            and change != "dead_mask"
            and not (i == 0 and change == "live")
            and not (i == 1 and change in ("split", "fence"))
            and not (i == pairs and change in ("duplicate_half", "drain_fence"))
        )
        assert proof["edge_origin"] == ("accumulator_fix" if active else "none"), i
        assert proof["production_edges"] == edges


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(
    "guard",
    [
        "p",
        "p and (0 < pl.cast(bit, pl.INDEX))",
        "pl.cast(bit, pl.INDEX) == 2",
        "(pl.cast(bit, pl.INDEX) > 1) and (pl.cast(bit, pl.INDEX) < 2)",
    ],
)
def test_peeled_acc_handoffs_across_different_inner_loops(ascend_backend, guard: str):
    # The outer guard covers all four generations. The producer and consumer
    # of each handoff have different inner reduction loops.
    fn = _peeled_reductions("none", guard=guard)
    assert isinstance(fn, ir.Function)
    for i in range(3):
        proof = _explain_pair(fn, f"seed{i}", f"seed{i + 1}")
        assert proof["edge_origin"] == ("none" if "< 2" in guard else "accumulator_fix"), i


def _accumulator_accesses(proof):
    return [
        access
        for access in proof["accesses"]
        if access["op"] == "tile.matmul_acc" and access["position"] == "argument" and access["index"] == 0
    ]


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("", "accumulate"),
        (", init_cond=False", "accumulate"),
        (", init_cond=True", "initialize"),
        (", init_cond=predicate", "conditional"),
    ],
)
@pytest.mark.parametrize("partial", [False, True])
def test_matmul_acc_mode_is_independent_of_coverage(ascend_backend, condition, expected, partial):
    # A shortened lhs valid shape computes only part of the accumulator. Even
    # initialization of that product cannot establish a whole-root first write.
    lhs_operand = "left_partial" if partial else "left"
    body = (
        "    updated: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = "
        f"pl.tile.matmul_acc(seed, {lhs_operand}, right{condition})"
    )
    before = _matmul_function(partial, body, counted=False)
    proof = _explain_pair(before, "prior", "seed")
    reference = _explain_pair(before, "prior", "seed", reference=True)
    assert proof["production_edges"] == reference["production_edges"]
    init = [access for access in proof["accesses"] if access["op"] == "tile.matmul"]
    assert any(access["accumulator_mode"] == "initialize" for access in init)
    updates = _accumulator_accesses(proof)
    assert updates and {access["accumulator_mode"] for access in updates} == {expected}
    writes = [access for access in updates if access["effect"] == "write"]
    expected_coverage = "proved" if expected == "initialize" and not partial else "unknown"
    assert writes and all(access["first_write_coverage"] == expected_coverage for access in writes)
    for access in writes:
        footprint = access["physical_footprint"]
        if partial:
            assert footprint is None
        else:
            assert footprint is not None
            assert (
                footprint["must"] == footprint["may"] == {"offset": 0, "rows": 1, "pitch": 0, "width": 1024}
            )


@pytest.mark.parametrize(
    ("stop", "init", "guarded", "expected_first", "expected_later"),
    [
        ("4", "k == 0", False, "initialize", "accumulate"),
        ("4", "k == 2", False, "accumulate", "mixed"),
        ("1", "k == 0", False, "initialize", "none"),
        ("0", "k == 0", False, "none", "none"),
        ("n", "k == 0", False, "unknown", "unknown"),
        ("4", "predicate", False, "unknown", "unknown"),
        ("4", "k == 0", True, "unknown", "unknown"),
    ],
)
@pytest.mark.parametrize("partial", [False, True])
def test_matmul_acc_counted_generation_modes(
    ascend_backend, stop, init, guarded, expected_first, expected_later, partial
):
    # The Boolean guard can skip any generation, so even a known init
    # predicate alone cannot prove which operation actually executes there.
    lhs = "left_partial" if partial else "left"
    call = f"updated = pl.tile.matmul_acc(seed, {lhs}, right, init_cond=({init}))"
    statement = f"        if predicate:\n            {call}" if guarded else f"        {call}"
    body = f"    for k in pl.range({stop}):\n{statement}"
    before = _matmul_function(partial, body, counted=True)
    proof = _explain_pair(before, "prior", "seed")
    updates = _accumulator_accesses(proof)
    assert updates
    assert {access["accumulator_first_generation"] for access in updates} == {expected_first}
    assert {access["accumulator_later_generations"] for access in updates} == {expected_later}
    writes = [access for access in updates if access["effect"] == "write"]
    assert writes and all(access["first_write_coverage"] == "unknown" for access in writes)


@pytest.mark.parametrize(
    ("outer", "inner", "init", "guarded", "first", "later"),
    [
        ("0, 4096, 1024", "0, 512, 256", "k0 == 0 and ko == 0", False, "initialize", "accumulate"),
        ("0, 4096, 1024", "0, 512, 256", "k0 == 0 and ko + 128 == 0", False, "accumulate", "accumulate"),
        ("1, 3", "2, 4", "k0 == 1 and ko == 2", False, "initialize", "accumulate"),
        ("9223372036854775805, 9223372036854775807", "0, 1", "k0 + 3 > 0", False, "unknown", "unknown"),
        ("0, 3", "0, 3", "k0 == 0 and ko == 0", False, "unknown", "unknown"),
        ("0, n", "0, 2", "k0 == 0 and ko == 0", False, "unknown", "unknown"),
        ("0, 2", "0, 2", "k0 == 0 and ko == 0", True, "unknown", "unknown"),
    ],
)
@pytest.mark.parametrize("partial", [False, True])
def test_matmul_acc_nested_counted_generations(
    ascend_backend, outer, inner, init, guarded, first, later, partial
):
    # The lexical first tuple initializes only when both induction tests hold.
    # A partial product still supplies no whole-allocation coverage proof.
    lhs = "left_partial" if partial else "left"
    call = f"updated = pl.tile.matmul_acc(seed, {lhs}, right, init_cond=({init}))"
    statement = f"            if predicate:\n                {call}" if guarded else f"            {call}"
    body = f"    for k0 in pl.range({outer}):\n        for ko in pl.range({inner}):\n{statement}"
    before = _matmul_function(partial, body, counted=True)
    proof = _explain_pair(before, "prior", "seed")
    updates = _accumulator_accesses(proof)
    assert updates
    assert {access["accumulator_first_generation"] for access in updates} == {first}
    assert {access["accumulator_later_generations"] for access in updates} == {later}
    writes = [access for access in updates if access["effect"] == "write"]
    assert writes and all(access["first_write_coverage"] == "unknown" for access in writes)


@pytest.mark.parametrize("correlated", [False, True])
def test_guarded_handoff_distinguishes_correlated_predicates(ascend_backend, correlated):
    # Separate tests of p and !p cannot coexecute, while p and !q can. The
    # predicates are in different branches, so branch IDs alone cannot tell.
    second_guard = "predicate" if correlated else "other"
    before = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(scratch: pl.Tensor[[8, 32], pl.FP32], predicate: pl.Scalar[pl.BOOL], other: pl.Scalar[pl.BOOL]):
    old: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 1024)
    new: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 1024)
    prior: pl.Tile[[8, 32], pl.FP32, pl.MemRef(old, 0, 1024), pl.Mem.Vec] = pl.tile.full(
        [8, 32], dtype=pl.FP32, value=0.0)
    if predicate:
        _stored = pl.store(prior, [0, 0], scratch)
    if not {second_guard}:
        following: pl.Tile[[8, 32], pl.FP32, pl.MemRef(new, 0, 1024), pl.Mem.Vec] = pl.tile.full(
            [8, 32], dtype=pl.FP32, value=1.0)
""")
    assert isinstance(before, ir.Function)
    proof = _explain_pair(before, "prior", "following")
    accesses = proof["accesses"]
    witness = next(
        item
        for item in proof["directional_proofs"][0]["witnesses"]
        if accesses[item["old_access"]]["op"] == "tile.store"
        and accesses[item["new_access"]]["op"] == "tile.full"
    )
    assert witness["execution_path"] == ("incompatible_predicates" if correlated else "proved_same_iteration")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_partial_box_column_write_preserves_live_suffix(ascend_backend):
    # The seed defines both 1 KiB block columns. The second product has a
    # narrower Right.ValidCol. A subsequent full-width store still needs the
    # original second column of boxes, even though init_cond is true.
    function = pl.parse("""\
@pl.function(type=pl.FunctionType.InCore)
def main(out: pl.Tensor[[16, 32], pl.FP32]):
    a: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 512)
    b: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 1024)
    c: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 2048)
    left: pl.Tile[[16, 16], pl.BF16, pl.MemRef(a, 0, 512), pl.Mem.Left] = pl.tile.create(
        [16, 16], pl.BF16, target_memory=pl.Mem.Left)
    right: pl.Tile[[16, 32], pl.BF16, pl.MemRef(b, 0, 1024), pl.Mem.Right] = pl.tile.create(
        [16, 32], pl.BF16, target_memory=pl.Mem.Right)
    seed: pl.Tile[[16, 32], pl.FP32, pl.MemRef(c, 0, 2048), pl.Mem.Acc] = pl.tile.matmul(left, right)
    narrow: pl.Tile[[16, 32], pl.BF16, pl.MemRef(b, 0, 1024), pl.Mem.Right,
                    pl.TileView(valid_shape=[16, 16])] = pl.tile.set_validshape(right, 16, 16)
    updated: pl.Tile[[16, 32], pl.FP32, pl.MemRef(c, 0, 2048), pl.Mem.Acc] = pl.tile.matmul_acc(
        seed, left, narrow, init_cond=True)
    drained = pl.tile.store(updated, [0, 0], out)
""")
    assert isinstance(function, ir.Function)
    proof = _explain_pair(function, "seed", "left")
    store = next(access for access in proof["accesses"] if access["op"] == "tile.store")
    if ascend_backend == BackendType.Ascend910:
        # The last MAD only covered the first box column. FIX still reads both.
        read = store["physical_footprint"]
        assert read is not None and read["must"] is not None
        assert read["must"]["width"] == 2048
    else:
        assert store["physical_footprint"] is None
    accesses = _accumulator_accesses(proof)
    write = next(access for access in accesses if access["effect"] == "write")
    assert write["first_write_coverage"] == "unknown"
    footprint = write["physical_footprint"]
    if ascend_backend == BackendType.Ascend910:
        assert footprint is not None
        assert footprint["must"] == footprint["may"] == {"offset": 0, "rows": 1, "pitch": 0, "width": 1024}
    else:
        assert footprint is None


@pytest.mark.parametrize("rows", [16, 32])
def test_int8_mad_compares_written_bytes_to_reserved_bytes(ascend_backend, rows):
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.InCore)
def main():
    a: pl.Ptr = pl.tile.alloc(pl.Mem.Left, {rows * 32})
    b: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 1024)
    c: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 4096)
    left: pl.Tile[[{rows}, 32], pl.INT8, pl.MemRef(a, 0, {rows * 32}), pl.Mem.Left] = pl.tile.create(
        [{rows}, 32], pl.INT8, target_memory=pl.Mem.Left)
    right: pl.Tile[[32, 32], pl.INT8, pl.MemRef(b, 0, 1024), pl.Mem.Right] = pl.tile.create(
        [32, 32], pl.INT8, target_memory=pl.Mem.Right)
    acc: pl.Tile[[{rows}, 32], pl.INT32, pl.MemRef(c, 0, 4096), pl.Mem.Acc] = pl.tile.matmul(left, right)
""")
    assert isinstance(function, ir.Function)
    proof = _explain_pair(function, "acc", "left")
    write = next(access for access in proof["accesses"] if access["accumulator_mode"] == "initialize")
    bounds = write["physical_footprint"]
    assert bounds is not None
    assert bounds["must"] == bounds["may"] == {"offset": 0, "rows": 1, "pitch": 0, "width": rows * 32 * 4}
    assert write["first_write_coverage"] == ("proved" if rows == 32 else "unknown")


@pytest.mark.parametrize(
    ("stop", "condition", "fence", "expected"),
    [
        ("2", "k == 0", "", "potentially_outstanding"),
        ("2", "k == 0", "pl.system.barrier(pipe=pl.PipeType.ALL)", "proved_all_pipe_fence"),
        (
            "2",
            "k == 0",
            "if predicate:\n        pl.system.barrier(pipe=pl.PipeType.ALL)",
            "unknown_fence_guard",
        ),
        ("2", "k == 0", "pl.system.fence()", "unmodelled_sync"),
        ("2", "k == 1", "", "live_in"),
        ("0", "k == 0", "", None),
        ("n", "k == 0", "", None),
    ],
)
def test_acc_handoff_needs_initialization_and_tracks_fix_completion(
    ascend_backend, stop, condition, fence, expected
):
    body = f"""    {fence}
    for k in pl.range({stop}):
        updated: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul_acc(
            seed, left, right, init_cond=({condition}))"""
    function = _matmul_function(False, body, counted=True, drain_prior=True)
    proof = _explain_pair(function, "prior", "seed")
    witnesses = proof["accumulator_handoffs"]
    assert witnesses == _explain_pair(function, "seed", "prior", reference=True)["accumulator_handoffs"]
    if expected is None:
        assert not witnesses
        return
    (handoff,) = witnesses
    if expected == "live_in":
        assert handoff["first_definition"] == "accumulates_live_value"
        assert handoff["value_dependency"] == "requires_live_accumulator"
        assert handoff["shadow_windows"] == []
        return
    assert handoff["completion"] == expected
    assert (handoff["old_byte_offset"], handoff["old_byte_size"]) == (0, 1024)
    assert (handoff["new_byte_offset"], handoff["new_byte_size"]) == (0, 1024)
    assert proof["accesses"][handoff["old_access"]]["op"] == "tile.store"
    assert proof["accesses"][handoff["new_access"]]["effect"] == "write"


def _issue_dependency_source(mode: str) -> str:
    # Materialize both inputs by real GM loads and L1-to-L0 moves. A barrier
    # before FIX closes the pre-FIX GM reads without completing FIX itself.
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if mode != "unfenced" else ""
    after = ""
    lhs = "left"
    if mode in {"post_load", "store_result", "alias_write"}:
        base = "drained_view" if mode == "store_result" else "lhs"
        view = (
            "    drained_view = pl.reinterpret_view(drained, pl.BF16, shape=[16, 32])\n"
            if mode == "store_result"
            else ""
        )
        after = f"""\
{view}    late_mat: pl.Tile[[16, 16], pl.BF16, pl.MemRef(mat_a, 0, 512), pl.Mem.Mat] = pl.load(
        {base}, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
    late_left: pl.Tile[[16, 16], pl.BF16, pl.MemRef(left_mem, 0, 512), pl.Mem.Left] = pl.tile.move(
        late_mat, target_memory=pl.Mem.Left)
"""
        lhs = "left" if mode == "alias_write" else "late_left"
    if mode in {"block_index", "opaque_index"}:
        intrinsic = "get_block_idx" if mode == "block_index" else "get_block_num"
        after = f"""\
    worker = pl.tile.{intrinsic}()
    zero = worker - worker
    late_left: pl.Tile[[16, 16], pl.BF16, pl.MemRef(left_mem, 0, 512), pl.Mem.Left] = pl.tile.extract(
        a, zero, 0, [16, 16], target_memory=pl.Mem.Left)
"""
        lhs = "late_left"
    if mode == "budget":
        previous = "n - n"
        lines = []
        for index in range(260):
            name = f"index_{index}"
            lines.append(f"    {name} = {previous} + 0")
            previous = name
        lines.append(
            "    late_left: pl.Tile[[16, 16], pl.BF16, pl.MemRef(left_mem, 0, 512), pl.Mem.Left] = "
            f"pl.tile.extract(a, {previous}, 0, [16, 16], target_memory=pl.Mem.Left)"
        )
        after = "\n".join(lines)
        lhs = "late_left"
    return f"""\
@pl.function(type=pl.FunctionType.InCore)
def main(lhs: pl.Tensor[[16, 16], pl.BF16], rhs: pl.Tensor[[16, 16], pl.BF16],
         out: pl.Tensor[[16, 16], pl.FP32], n: pl.Scalar[pl.INDEX]):
    mat_a: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 512)
    mat_b: pl.Ptr = pl.tile.alloc(pl.Mem.Mat, 512)
    left_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Left, 512)
    right_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Right, 512)
    old_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 1024)
    new_mem: pl.Ptr = pl.tile.alloc(pl.Mem.Acc, 1024)
    a: pl.Tile[[16, 16], pl.BF16, pl.MemRef(mat_a, 0, 512), pl.Mem.Mat] = pl.load(
        lhs, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
    b: pl.Tile[[16, 16], pl.BF16, pl.MemRef(mat_b, 0, 512), pl.Mem.Mat] = pl.load(
        rhs, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
    left: pl.Tile[[16, 16], pl.BF16, pl.MemRef(left_mem, 0, 512), pl.Mem.Left] = pl.tile.move(
        a, target_memory=pl.Mem.Left)
    right: pl.Tile[[16, 16], pl.BF16, pl.MemRef(right_mem, 0, 512), pl.Mem.Right] = pl.tile.move(
        b, target_memory=pl.Mem.Right)
    prior: pl.Tile[[16, 16], pl.FP32, pl.MemRef(old_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul(left, right)
    {fence}
    drained = pl.store(prior, [0, 0], out)
{after}
    seed: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.create(
        [16, 16], pl.FP32, target_memory=pl.Mem.Acc)
    for k in pl.range(1):
        updated: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul_acc(
            seed, {lhs}, right, init_cond=(k == 0))
"""


@pytest.mark.parametrize("store_completed", [False, True])
def test_straight_line_bf16_acc_handoff(ascend_backend, store_completed):
    # Independent of the loop initializer and caller lineage used by MTP:
    # both inputs are ready before FIX and the second product is a fresh MAD.
    prefix = _issue_dependency_source("fenced").split("    seed:")[0]
    fence = "    pl.system.barrier(pipe=pl.PipeType.ALL)\n" if store_completed else ""
    product = """\
    fresh: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul(
        left, right)
    result = pl.store(fresh, [0, 0], drained)
"""
    function = pl.parse(prefix + fence + product)
    assert isinstance(function, ir.Function)
    proof = _explain_pair(function, "prior", "fresh")
    (handoff,) = proof["accumulator_handoffs"]
    assert handoff["gm_alias"] == "not_applicable"
    assert handoff["value_dependency"] == "proved_no_store_result_ssa_path"
    completion = "proved_all_pipe_fence" if store_completed else "potentially_outstanding"
    assert handoff["completion"] == completion
    assert handoff["shadow_windows"] == ([] if store_completed else [(0, 1024, 0, 1024)])


def test_live_product_across_fix_store_blocks_accumulator_reuse(ascend_backend):
    prefix = _issue_dependency_source("fenced").split("    drained =")[0]
    body = """\
    live: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul(left, right)
    drained = pl.store(prior, [0, 0], out)
    updated: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul_acc(
        live, left, right)
    result = pl.store(updated, [0, 0], drained)
"""
    function = pl.parse(prefix + body)
    assert isinstance(function, ir.Function)
    proof = _explain_pair(function, "prior", "live")
    assert proof["pair_gate"] == "overlapping_lifetimes"
    assert proof["accumulator_handoffs"] == []


def _issue_dependency_function(mode: str) -> ir.Function:
    parsed = pl.parse(_issue_dependency_source(mode))
    assert isinstance(parsed, ir.Function)
    return parsed


@pytest.mark.parametrize(
    ("mode", "dependency", "alias", "has_window"),
    [
        ("fenced", "proved_no_store_result_ssa_path", "not_applicable", True),
        ("unfenced", "proved_no_store_result_ssa_path", "unknown_gm_alias", False),
        ("post_load", "proved_no_store_result_ssa_path", "unknown_gm_alias", False),
        ("store_result", "proved_store_result_ssa_path", "unknown_gm_alias", False),
        ("alias_write", "unknown_intervening_write", "unknown_not_examined", False),
        ("budget", "unknown_issue_budget", "unknown_not_examined", False),
        ("block_index", "proved_no_store_result_ssa_path", "not_applicable", True),
        ("opaque_index", "unknown_opaque_producer", "unknown_not_examined", False),
    ],
)
def test_acc_issue_dependency_and_shadow_window(ascend_backend, mode, dependency, alias, has_window):
    function = _issue_dependency_function(mode)
    proof = _explain_pair(function, "prior", "seed")
    (witness,) = proof["accumulator_handoffs"]
    assert witness["value_dependency"] == dependency
    assert witness["gm_alias"] == alias
    assert bool(witness["shadow_windows"]) == has_window
    if has_window:
        assert witness["shadow_windows"] == [(0, 1024, 0, 1024)]
    assert witness["completion"] == "potentially_outstanding"


@pytest.mark.parametrize(
    ("mode", "second_site", "expected_pairs", "has_window"),
    [
        ("unfenced", "", [(2, 0), (2, 1)], True),
        ("post_load", "", [(2, 0)], True),
        # A second, async caller with two external parameters invalidates
        # only the rhs proof. The fresh lhs remains independently allocated.
        ("unfenced", "external", [(2, 0)], False),
        # A view of the destination in another call defeats the lhs proof.
        ("post_load", "alias", [], False),
        ("unfenced", "reshaped", [(2, 0), (2, 1)], True),
        ("unfenced", "reshaped_external", [(2, 0)], False),
    ],
)
def test_acc_handoff_caller_storage(ascend_backend, mode, second_site, expected_pairs, has_window):
    kernel = _issue_dependency_source(mode).replace("def main(", "def kernel(self, ")
    # Model the production tuple writeback and SPMD wrapper. Permute the
    # wrapper arguments so matching by position across functions would fail.
    producer = """@pl.function(type=pl.FunctionType.InCore)
def prepare(self, other: pl.Out[pl.Tensor[[16, 16], pl.BF16]],
            dst: pl.Out[pl.Tensor[[16, 16], pl.BF16]]) -> tuple[pl.Tensor[[16, 16], pl.BF16],
                                                                  pl.Tensor[[16, 16], pl.BF16]]:
    return other, dst
"""
    wrapper = """@pl.function(type=pl.FunctionType.Spmd)
def dispatch(self, out: pl.Tensor[[16, 16], pl.FP32], lhs: pl.Tensor[[16, 16], pl.BF16],
             rhs: pl.Tensor[[16, 16], pl.BF16]):
    self.kernel(lhs, rhs, out, 1)
"""
    caller = """@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, weight: pl.Tensor[[16, 16], pl.BF16], ext: pl.Tensor[[16, 16], pl.FP32]):
    activation = pl.create_tensor([16, 16], dtype=pl.BF16)
    result = pl.create_tensor([16, 16], dtype=pl.FP32)
    other = pl.create_tensor([16, 16], dtype=pl.BF16)
    unused, produced = self.prepare(other, activation)
    self.dispatch(result, produced, weight)
"""
    if second_site.startswith("reshaped"):
        caller += """    flat = pl.reshape(weight, [1, 256])
    restored = pl.reshape(flat, [16, 16])
"""
        dst = "ext" if second_site == "reshaped_external" else "result"
        caller += f"    self.dispatch({dst}, produced, restored)\n"
    if second_site == "external":
        caller += """    with pl.manual_scope():
        task = pl.submit(self.kernel, activation, weight, ext, 1)
"""
    if second_site == "alias":
        caller += """    alias = pl.reinterpret_view(result, pl.BF16, shape=[16, 32])
    sliced = pl.slice(alias, [16, 16], [0, 0])
    self.kernel(sliced, weight, result, 1)
"""
    program = pl.parse(
        "@pl.program\nclass Module:\n" + indent("\n".join((kernel, producer, wrapper, caller)), "    ")
    )
    assert isinstance(program, ir.Program)
    function = program.get_function("kernel")
    assert isinstance(function, ir.Function)
    proof = _explain_pair(function, "prior", "seed", program=program)
    (witness,) = proof["accumulator_handoffs"]
    assert witness["gm_disjoint_parameters"] == expected_pairs
    assert witness["gm_alias"] == ("proved_caller_disjoint" if has_window else "unknown_gm_alias")
    assert bool(witness["shadow_windows"]) == has_window
    bare = _explain_pair(function, "prior", "seed")
    assert bare["accumulator_handoffs"][0]["gm_alias"] == "unknown_gm_alias"
    assert bare["edge_origin"] == "none"
    assert proof["edge_origin"] == ("accumulator_fix" if has_window else "none")
    assert proof["production_edges"] == testing.recognize_dsa_reuse_penalties(function, program=program)
    reference = _explain_pair(function, "seed", "prior", reference=True, program=program)
    assert proof["production_edges"] == reference["production_edges"]
    assert proof["activations"] == reference["activations"]
    unrelated = _explain_pair(function, "left", "right", program=program)
    assert unrelated["production_edges"] == proof["production_edges"]
    if has_window:
        (event,) = proof["activations"]
        assert event["old_access"] == witness["old_access"]
        assert event["new_access"] == witness["new_access"]
        assert event["window"] == (0, 1024, 0, 1024)
    else:
        assert proof["production_edges"] == bare["production_edges"]
        assert not proof["activations"]
    no_calls = ir.Program([function], "standalone", function.span)
    assert (
        _explain_pair(function, "prior", "seed", program=no_calls)["accumulator_handoffs"]
        == bare["accumulator_handoffs"]
    )


def _caller_depth_program(depth: int, binding: str) -> ir.Program:
    kernel = """@pl.function(type=pl.FunctionType.AIC)
def kernel(self, lhs: pl.Tensor[[16,16],pl.BF16], rhs: pl.Tensor[[16,16],pl.BF16],
           out: pl.Tensor[[48,16],pl.FP32]):
    a = pl.load(lhs,[0,0],[16,16],target_memory=pl.Mem.Mat)
    b = pl.load(rhs,[0,0],[16,16],target_memory=pl.Mem.Mat)
    left_a = pl.tile.move(a,target_memory=pl.Mem.Left)
    left_b = pl.tile.move(b,target_memory=pl.Mem.Left)
    right_a = pl.tile.move(a,target_memory=pl.Mem.Right)
    right_b = pl.tile.move(b,target_memory=pl.Mem.Right)
    prior = pl.tile.matmul(left_a,right_b)
    drained = pl.store(prior,[0,0],out)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    shallow = pl.tile.matmul(left_a,right_a)
    deep = pl.tile.matmul(left_b,right_b)
    a_result = pl.store(shallow,[16,0],drained)
    b_result = pl.store(deep,[32,0],a_result)
"""
    signature = "self, source: pl.Tensor[[16,16],pl.BF16], dest: pl.Tensor[[48,16],pl.FP32]"

    def wrapper(name: str, body: str) -> str:
        return f"@pl.function(type=pl.FunctionType.Orchestration)\ndef {name}({signature}):\n" + indent(
            body, "    "
        )

    local = "other = pl.create_tensor([16,16],dtype=pl.BF16)\n"
    # Queries for lhs and rhs reach the same two forwarding parameters at
    # different depths. The other call site uses a fresh tensor for that input.
    hops = [wrapper("hop0", local + "self.kernel(other,source,dest)")]
    for i in range(1, depth - 3):
        hops.append(wrapper(f"hop{i}", f"self.hop{i - 1}(source,dest)"))
    suffix_body = local + f"self.kernel(source,other,dest)\nself.hop{len(hops) - 1}(source,dest)"
    if binding == "cycle":
        suffix_body += "\nself.upstream(source,dest)"
    suffix = wrapper("suffix", suffix_body)
    upstream = wrapper("upstream", "self.suffix(source,dest)")
    source = (
        "view = pl.reinterpret_view(dest,pl.BF16,shape=[48,32])\nsource = pl.slice(view,[16,16],[0,0])"
        if binding == "alias"
        else "source = pl.create_tensor([16,16],dtype=pl.BF16)"
    )
    caller = "@pl.function(type=pl.FunctionType.Orchestration)\ndef launch(self):\n" + indent(
        f"dest = pl.create_tensor([48,16],dtype=pl.FP32)\n{source}\nself.upstream(source,dest)", "    "
    )
    program = pl.parse_program(
        "@pl.program\nclass Module:\n"
        + indent("\n\n".join([kernel, *hops, suffix, upstream, caller]), "    ")
    )
    return passes.init_mem_ref()(program)


@pytest.mark.parametrize(
    ("depth", "binding", "expected"),
    [
        (31, "fresh", ([(2, 0)], [(2, 1)])),
        (32, "fresh", ([(2, 0)], [(2, 1)])),
        (33, "fresh", ([(2, 0)], [])),
        (31, "cycle", ([], [])),
        (31, "alias", ([], [])),
    ],
)
@pytest.mark.parametrize("reference", [False, True])
def test_acc_handoff_caller_cache_depth(ascend_backend, depth, binding, expected, reference):
    program = _caller_depth_program(depth, binding)
    function = program.get_function("kernel")
    assert isinstance(function, ir.Function)
    intervals = testing.get_dsa_allocation_plan(function)["intervals"]
    ids = {item["name"]: index for index, item in enumerate(intervals)}
    pairs = [(ids["prior"], ids[name]) for name in ("shallow", "deep")]
    singletons = [testing.explain_dsa_reuse_penalties(function, *pair, reference, program) for pair in pairs]
    witnesses = [row["accumulator_handoffs"][0] for row in singletons]
    assert tuple(witness["gm_disjoint_parameters"] for witness in witnesses) == expected
    assert all(witness["completion"] == "proved_all_pipe_fence" for witness in witnesses)
    assert all(not witness["shadow_windows"] for witness in witnesses)

    # The fence keeps production from warming the cache for these pairs.
    # Each batch now exercises the result of both warm-up orders directly.
    forward = testing.explain_dsa_reuse_penalties_batch(function, pairs, reference, program)
    reverse = testing.explain_dsa_reuse_penalties_batch(function, pairs[::-1], reference, program)
    warm_witnesses = [
        [row["accumulator_handoffs"][0]["gm_disjoint_parameters"] for row in batch]
        for batch in (forward, reverse)
    ]
    assert warm_witnesses == [list(expected), list(expected[::-1])]
    assert forward == singletons
    assert reverse == singletons[::-1]
    order = [0, 1, 1, 0]
    repeated = testing.explain_dsa_reuse_penalties_batch(
        function, [(pairs[i][1], pairs[i][0]) for i in order], reference, program
    )
    assert repeated == [singletons[i] for i in order]
    production = testing.recognize_dsa_reuse_penalties(function, reference, program)
    assert production == testing.recognize_dsa_reuse_penalties(function, reference)
    assert all(row["production_edges"] == production for row in singletons)


def test_acc_issue_uninitialized_input_is_unknown(ascend_backend):
    body = """    for k in pl.range(1):
        updated: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul_acc(
            seed, left, right, init_cond=(k == 0))"""
    function = _matmul_function(False, body, counted=True, drain_prior=True)
    (witness,) = _explain_pair(function, "prior", "seed")["accumulator_handoffs"]
    assert witness["value_dependency"] == "unknown_uninitialized_input"
    assert witness["gm_alias"] == "unknown_not_examined"
    assert not witness["shadow_windows"]


def test_acc_issue_partial_mad_has_no_shadow_window(ascend_backend):
    body = """    for k in pl.range(1):
        updated: pl.Tile[[16, 16], pl.FP32, pl.MemRef(new_mem, 0, 1024), pl.Mem.Acc] = pl.tile.matmul_acc(
            seed, left_partial, right, init_cond=(k == 0))"""
    function = _matmul_function(True, body, counted=True, drain_prior=True)
    assert not _explain_pair(function, "prior", "seed")["accumulator_handoffs"]


@pytest.mark.parametrize("later_alias", [False, True])
def test_acc_handoff_caller_tensor_created_after_join(ascend_backend, later_alias):
    kernel = _issue_dependency_source("post_load").replace("def main(", "def kernel(self, ")
    select = """\
if predicate:
    selected = pl.yield_(left)
else:
    selected = pl.yield_(right)
"""
    allocate = "target = pl.create_tensor([16, 16], dtype=pl.FP32)\n"
    if later_alias:
        # The join can now return a view of target. Its two possible
        # origins remain unknown, and the allocation predates that view.
        select = """\
if predicate:
    alias = pl.reinterpret_view(target, pl.BF16, shape=[16, 32])
    selected = pl.yield_(pl.slice(alias, [16, 16], [0, 0]))
else:
    selected = pl.yield_(right)
"""
    body = allocate + select if later_alias else select + allocate
    caller = """\
@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, left: pl.Tensor[[16, 16], pl.BF16], right: pl.Tensor[[16, 16], pl.BF16],
           predicate: pl.Scalar[pl.BOOL]):
""" + indent(body + "self.kernel(selected, right, target, 1)\n", "    ")
    program = pl.parse("@pl.program\nclass Module:\n" + indent(kernel + "\n" + caller, "    "))
    assert isinstance(program, ir.Program)
    function = program.get_function("kernel")
    assert isinstance(function, ir.Function)
    proof = _explain_pair(function, "prior", "seed", program=program)
    (witness,) = proof["accumulator_handoffs"]
    assert witness["gm_disjoint_parameters"] == ([] if later_alias else [(2, 0)])
    assert (proof["edge_origin"] == "accumulator_fix") is not later_alias
    assert proof["production_edges"] == testing.recognize_dsa_reuse_penalties(
        function, reference_enumeration=True, program=program
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
