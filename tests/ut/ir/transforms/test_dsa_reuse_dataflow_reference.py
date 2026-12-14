# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Small exhaustive reference for path-sensitive reuse witnesses.

This intentionally executes fixture events rather than reconstructing the compiler's
frontiers. Byte ranges are half-open, and a completion ends all outstanding accesses.
"""

from dataclasses import dataclass
from itertools import product

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


@dataclass(frozen=True)
class _Access:
    site: str
    root: str
    kind: str
    start: int
    end: int


@dataclass(frozen=True)
class _If:
    guard: str
    value: bool
    body: tuple


@dataclass(frozen=True)
class _Loop:
    trips: int
    body: tuple


_FENCE = "fence"


def _execute(program, guards):
    events = []
    for instruction in program:
        if isinstance(instruction, _If):
            if guards[instruction.guard] == instruction.value:
                events.extend(_execute(instruction.body, guards))
        elif isinstance(instruction, _Loop):
            for _ in range(instruction.trips):
                events.extend(_execute(instruction.body, guards))
        else:
            events.append(instruction)
    return events


def _paths(program, guard_names=()):
    return [
        _execute(program, dict(zip(guard_names, values, strict=True)))
        for values in product((False, True), repeat=len(guard_names))
    ]


def _witness(path, old, new, byte, bases=None):
    """Check dynamic sites at one physical byte, including first access and explicit completion."""
    bases = bases or {"a": 0, "b": 0}

    def touches(event):
        return (
            isinstance(event, _Access)
            and bases[event.root] + event.start <= byte < bases[event.root] + event.end
        )

    for i, event in enumerate(path):
        if not touches(event) or event.site != old:
            continue
        for j in range(i + 1, len(path)):
            candidate = path[j]
            if candidate == _FENCE:
                break
            if not touches(candidate) or candidate.site != new:
                continue
            if candidate.kind != "write":
                continue
            if any(touches(e) and e.root == candidate.root for e in path[:j]):
                continue
            return True
    return False


def _overlap(base_a, a, base_b, b):
    return base_a + a[0] < base_b + b[1] and base_b + b[0] < base_a + a[1]


def test_reference_guard_correlation_and_bypass():
    old = _Access("old", "a", "read", 0, 4)
    new = _Access("new", "b", "write", 0, 4)
    paths = _paths((_If("p", True, (old,)), _If("p", False, (new,))), ("p",))
    assert any(old in path for path in paths) and any(new in path for path in paths)
    assert not any(_witness(path, "old", "new", 0) for path in paths)
    bypass = _paths((old, _If("p", True, (new,))), ("p",))
    assert [bool(_witness(path, "old", "new", 0)) for path in bypass] == [False, True]


def test_reference_optional_completion_is_not_universal():
    old = _Access("old", "a", "read", 0, 4)
    new = _Access("new", "b", "write", 0, 4)
    paths = _paths((old, _If("p", True, (_FENCE,)), new), ("p",))
    assert [bool(_witness(path, "old", "new", 0)) for path in paths] == [True, False]
    assert not all(_FENCE in path for path in paths)


def test_reference_partial_update_and_read_modify_write():
    old = _Access("old", "a", "read", 0, 4)
    partial = _Access("partial", "b", "write", 0, 2)
    preserve = _Access("preserve", "b", "read", 2, 4)
    write = _Access("new", "b", "write", 0, 4)
    path = _execute((old, partial, preserve, write), {})
    assert not any(_witness(path, "old", "new", byte) for byte in range(4))
    assert all(_witness(path, "old", "partial", byte) for byte in range(2))


@pytest.mark.parametrize("trips", [0, 1, 2])
def test_reference_bounded_loop(trips):
    old = _Access("old", "a", "read", 0, 4)
    new = _Access("new", "b", "write", 0, 4)
    path = _execute((_Loop(trips, (old, new)),), {})
    assert _witness(path, "old", "new", 0) == (trips > 0)
    assert len(path) == trips * 2


@pytest.mark.parametrize("mode", ["straight", "fenced", "opposite"])
def test_gather_shadow_matches_independent_byte_interpreter(ascend_backend, mode):
    old = _Access("old", "a", "read", 0, 256)
    new = _Access("new", "b", "write", 0, 128)
    if mode == "opposite":
        events = (_If("p", True, (old,)), _If("p", False, (new,)))
        handoff = """if predicate:
        _stored = pl.store(prior, [0, 0], first)
    else:
        result = pl.tile.gather_mask(source, pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        _out = pl.store(result, [0, 0], second)"""
    else:
        events = (old, _FENCE, new) if mode == "fenced" else (old, new)
        fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if mode == "fenced" else ""
        handoff = f"""_stored = pl.store(prior, [0, 0], first)
    {fence}
    result = pl.tile.gather_mask(source, pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
    _out = pl.store(result, [0, 0], second)"""
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(first: pl.Tensor[[1, 64], pl.FP32], second: pl.Tensor[[1, 32], pl.INT32],
         predicate: pl.Scalar[pl.BOOL]):
    source = pl.tile.full([1, 64], dtype=pl.FP32, value=1.0)
    prior = pl.tile.full([1, 64], dtype=pl.FP32, value=2.0)
    {handoff}
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        initialized = passes.materialize_semantic_aliases()(
            passes.init_mem_ref()(ir.Program([function], "main", function.span))
        )
    lowered = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
    ids = {entry["name"]: i for i, entry in enumerate(intervals)}
    explanation = testing.explain_dsa_reuse_penalties(lowered, ids["prior"], ids["result"])
    shadows = [
        window
        for direction in explanation["directional_proofs"]
        for witness in direction["witnesses"]
        for window in witness["shadow_windows"]
    ]
    paths = _paths(events, ("p",) if mode == "opposite" else ())
    for base in (0, 128, 256):
        interpreted = {
            byte
            for byte in range(384)
            if any(_witness(path, "old", "new", byte, {"a": 0, "b": base}) for path in paths)
        }
        reported = {byte for a, b, c, d in shadows for byte in range(max(a, base + c), min(b, base + d))}
        assert reported == interpreted


def test_reference_later_access_does_not_complete_pending_read():
    old = _Access("old", "a", "read", 0, 4)
    later = _Access("later", "a", "read", 0, 4)
    new = _Access("new", "b", "write", 0, 4)
    assert _witness([old, later, new], "old", "new", 0)
    assert not _witness([old, later, _FENCE, new], "old", "new", 0)


def test_reference_dynamic_visits_and_placement():
    old = _Access("old", "a", "read", 0, 4)
    new = _Access("new", "b", "write", 0, 4)
    path = _execute((_Loop(2, (new, old)), new), {})
    # A later execution of the same static write is not the first write.
    assert not _witness(path, "old", "new", 0)
    path = [old, new]
    assert not _witness(path, "old", "new", 0, {"a": 0, "b": 4})
    assert _witness(path, "old", "new", 2, {"a": 0, "b": 2})


def test_reference_paired_windows_do_not_mix_paths():
    alternatives = [((0, 32), (0, 32)), ((128, 160), (64, 96))]
    costs = [int(any(_overlap(0, old, base, new) for old, new in alternatives)) for base in (0, 64, 128)]
    assert costs == [1, 1, 0]


@pytest.mark.parametrize("mode", ["none", "optional", "all"])
def test_real_recognizer_fence_control_matches_reference(ascend_backend, mode):
    barrier = {
        "none": "",
        "optional": "    if predicate:\n        pl.system.barrier(pipe=pl.PipeType.ALL)\n",
        "all": "    pl.system.barrier(pipe=pl.PipeType.ALL)\n",
    }[mode]
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(scratch: pl.Tensor[[8, 32], pl.FP32], dst: pl.Tensor[[8, 6], pl.INT32],
         predicate: pl.Scalar[pl.BOOL]):
    prior = pl.tile.full([8, 32], dtype=pl.FP32, value=0.0)
    _stored = pl.store(prior, [0, 0], scratch)
{barrier}    following = pl.tile.full([8, 8], dtype=pl.INT32, value=0)
    partial = pl.tile.set_validshape(following, 8, 6)
    _followed = pl.store(partial, [0, 0], dst)
""")
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "main", function.span)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        initialized = passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))
    lowered = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
    ids = {entry["name"]: i for i, entry in enumerate(intervals)}
    explanation = testing.explain_dsa_reuse_penalties(lowered, ids["prior"], ids["following"])
    exhaustive = testing.explain_dsa_reuse_penalties(
        lowered, ids["prior"], ids["following"], reference_enumeration=True
    )
    assert explanation["production_edges"] == exhaustive["production_edges"]
    accesses = explanation["accesses"]
    witness = next(
        w
        for w in explanation["directional_proofs"][0]["witnesses"]
        if (accesses[w["old_access"]]["op"], accesses[w["new_access"]]["op"]) == ("tile.store", "tile.full")
    )
    old = _Access("old", "a", "read", 0, 4)
    new = _Access("new", "b", "write", 0, 4)
    middle = {"none": (), "optional": (_If("p", True, (_FENCE,)),), "all": (_FENCE,)}[mode]
    paths = _paths((old, *middle, new), ("p",))
    assert (witness["reason"] == "candidate") == any(_witness(path, "old", "new", 0) for path in paths)
    completed = all(_FENCE in path for path in paths)
    assert witness["completion"] == ("proved_all_pipe_fence" if completed else "unknown_async_release")
    if mode == "optional":
        assert explanation["edge_origin"] == "directional_whole"
    if mode == "all":
        assert not explanation["production_edges"]


def test_real_compiler_window_at_unequal_bases(ascend_backend):
    function = pl.parse("""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    first: pl.Out[pl.Tensor[[1, 16], pl.FP32]], second: pl.Out[pl.Tensor[[1, 8], pl.FP32]]
) -> tuple[pl.Tensor[[1, 16], pl.FP32], pl.Tensor[[1, 8], pl.FP32]]:
    prior = pl.tile.full([4, 16], dtype=pl.FP32, value=0.0)
    view = pl.tile.slice(prior, [1, 16], [2, 0])
    stored = pl.store(view, [0, 0], first)
    following = pl.tile.full([1, 8], dtype=pl.FP32, value=1.0)
    return stored, pl.store(following, [0, 0], second)
""")
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "main", function.span)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        manager = PassManager(OptimizationStrategy.Default)
        pipeline = passes.PassPipeline()
        for operation in manager.passes[: manager.pass_names.index("AllocateMemoryAddr")]:
            pipeline.add_pass(operation)
        before = pipeline.run(program)
    lowered = next(iter(before.functions.values()))
    intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
    ids = {entry["name"]: i for i, entry in enumerate(intervals)}
    explanation = testing.explain_dsa_reuse_penalties(lowered, ids["prior__ssa_v0"], ids["following__ssa_v0"])
    assert explanation["edge_origin"] == "directional_windows"
    (edge,) = explanation["production_edges"]
    assert "windows" in edge
    (old_start, old_end, new_start, new_end) = edge["windows"][0]
    assert (old_start, old_end, new_start, new_end) == (128, 192, 0, 32)
    path = [_Access("old", "a", "read", 128, 192), _Access("new", "b", "write", 0, 32)]
    for new_base in (0, 64, 128, 160, 192):
        model = any(_witness(path, "old", "new", byte, {"a": 0, "b": new_base}) for byte in range(256))
        claimed = _overlap(0, (old_start, old_end), new_base, (new_start, new_end))
        assert model == claimed == (new_base in (128, 160))


def test_three_root_resource_projection_changes_untouched_pair_order(ascend_backend):
    program = pl.parse_program("""\
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[8, 512], pl.FP32], dst: pl.Tensor[[1, 2, 1, 512], pl.FP32],
             out: pl.Out[pl.Tensor[[2, 512], pl.FP32]],
             result: pl.Out[pl.Tensor[[1, 2, 1, 512], pl.FP32]]
    ) -> pl.Tensor[[1, 2, 1, 512], pl.FP32]:
        prior = pl.load(src, [0, 0], [2, 512], target_memory=pl.Mem.Vec)
        ignored = pl.store(prior, [0, 0], out)
        third = pl.load(src, [2, 0], [2, 512], target_memory=pl.Mem.Vec)
        updated: pl.Tensor[[1, 2, 1, 512], pl.FP32] = pl._dump.call(
            "tile.store", [third, [0, 0, 0, 0], dst, [1, 2, 1, 512]],
            pl.Tensor[[1, 2, 1, 512], pl.FP32], kwargs={"atomic": 0})
        following = pl.load(updated, [0, 0, 0, 0], [1, 2, 1, 512], target_memory=pl.Mem.Vec)
        return pl.store(following, [0, 0, 0, 0], result)
""")
    initialized = passes.init_mem_ref()(program)
    lowered = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
    ids = {entry["name"]: i for i, entry in enumerate(intervals)}
    explanation = testing.explain_dsa_reuse_penalties(lowered, ids["prior"], ids["following"])
    third_explanation = testing.explain_dsa_reuse_penalties(lowered, ids["third"], ids["following"])
    third_stores = [
        access
        for access in third_explanation["accesses"]
        if access["interval"] == ids["third"] and access["op"] == "tile.store"
    ]
    assert len(third_stores) == 1
    assert third_stores[0]["store_proof"] == "proved_whole_contiguous_nd_store"
    legacy = explanation["legacy_directions"][0]
    projected = explanation["explicit_store_directions"][0]
    (old_witness,) = legacy["witnesses"]
    (new_witness,) = projected["witnesses"]
    assert (old_witness["old_access"], old_witness["new_access"]) == (
        new_witness["old_access"],
        new_witness["new_access"],
    )
    assert old_witness["indexed_order"] == "not_in_index"
    assert new_witness["indexed_order"] == "ordered_in_index"
    assert legacy["reason"] == "candidate"
    assert projected["reason"] == "no_qualified_handoff"
    assert explanation["edge_origin"] == "legacy"
    all_pairs = testing.explain_dsa_reuse_penalties(
        lowered, ids["prior"], ids["following"], reference_enumeration=True
    )
    assert explanation["production_edges"] == all_pairs["production_edges"]


def test_operand_site_identity_is_independent_of_pair_recording(ascend_backend):
    """Two stores in one return have distinct expression IDs across pair filters."""
    function = pl.parse("""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    first: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
    second: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
    third_out: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
    fourth: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
) -> tuple[pl.Tensor[[4, 8], pl.FP32], pl.Tensor[[4, 8], pl.FP32],
           pl.Tensor[[4, 8], pl.FP32], pl.Tensor[[4, 8], pl.FP32]]:
    prior = pl.tile.full([4, 8], dtype=pl.FP32, value=0.0)
    following = pl.tile.full([4, 8], dtype=pl.FP32, value=1.0)
    other = pl.tile.full([4, 8], dtype=pl.FP32, value=2.0)
    return pl.store(prior, [0, 0], first), pl.store(prior, [0, 0], second), \\
        pl.store(following, [0, 0], third_out), pl.store(other, [0, 0], fourth)
""")
    assert isinstance(function, ir.Function)
    initialized = passes.init_mem_ref()(ir.Program([function], "main", function.span))
    lowered = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
    ids = {entry["name"]: index for index, entry in enumerate(intervals)}

    def stores(second):
        explanation = testing.explain_dsa_reuse_penalties(lowered, ids["prior"], ids[second])
        return [
            (access["statement"], access["expression"], access["position"], access["index"], access["phase"])
            for access in explanation["accesses"]
            if access["interval"] == ids["prior"] and access["op"] == "tile.store"
        ]

    first_pair, second_pair = stores("following"), stores("other")
    assert first_pair == second_pair
    assert len(first_pair) == 2
    assert first_pair[0][0] == first_pair[1][0]
    assert first_pair[0][1] != first_pair[1][1]
    assert all(site[2:] == ("argument", 0, "read") for site in first_pair)


def test_in_place_operand_has_distinct_read_and_write_sites(ascend_backend):
    function = pl.parse("""\
@pl.function(type=pl.FunctionType.AIV)
def main(dst: pl.Tensor[[4, 8], pl.FP32]):
    prior = pl.tile.full([4, 8], dtype=pl.FP32, value=0.0)
    padded = pl.tile.fillpad_inplace(prior)
    following = pl.tile.full([4, 8], dtype=pl.FP32, value=1.0)
    _stored = pl.store(following, [0, 0], dst)
""")
    assert isinstance(function, ir.Function)
    initialized = passes.init_mem_ref()(ir.Program([function], "main", function.span))
    lowered = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
    ids = {entry["name"]: index for index, entry in enumerate(intervals)}
    explanation = testing.explain_dsa_reuse_penalties(lowered, ids["prior"], ids["following"])
    sites = [
        (access["statement"], access["expression"], access["position"], access["index"], access["phase"])
        for access in explanation["accesses"]
        if access["interval"] == ids["prior"] and access["op"] == "tile.fillpad_inplace"
    ]
    assert len(sites) == 2
    assert sites[0][:-1] == sites[1][:-1]
    assert {site[-1] for site in sites} == {"read", "write"}


@pytest.mark.parametrize(
    ("mode", "implementation"),
    [
        ("straight", "composed"),
        ("guarded", "composed"),
        ("arms", "composed"),
        ("loop", "loop"),
        ("budget", "access_limit"),
    ],
)
def test_explicit_store_projected_frontier_engine(ascend_backend, mode, implementation):
    store = (
        "updated{index}: pl.Tensor[[1, 2, 1, 512], pl.FP32] = pl._dump.call("
        '"tile.store", [prior, [0, 0, 0, 0], dst, [1, 2, 1, 512]], '
        'pl.Tensor[[1, 2, 1, 512], pl.FP32], kwargs={{"atomic": 0}})'
    )
    if mode == "guarded":
        body = "    if predicate:\n        " + store.format(index=0)
    elif mode == "arms":
        body = (
            "    if predicate:\n        "
            + store.format(index=0)
            + "\n    else:\n        "
            + store.format(index=1)
        )
    elif mode == "loop":
        body = "    for i in pl.range(2):\n        " + store.format(index=0)
    else:
        count = 33 if mode == "budget" else 1
        body = "\n".join("    " + store.format(index=i) for i in range(count))
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    src: pl.Tensor[[2, 512], pl.FP32], dst: pl.Tensor[[1, 2, 1, 512], pl.FP32],
    out: pl.Tensor[[2, 512], pl.FP32], other: pl.Tensor[[2, 512], pl.FP32],
    predicate: pl.Scalar[pl.BOOL],
):
    prior = pl.load(src, [0, 0], [2, 512], target_memory=pl.Mem.Vec)
    saved = pl.store(prior, [0, 0], out)
{body}
    following = pl.load(other, [0, 0], [2, 512], target_memory=pl.Mem.Vec)
    _stored = pl.store(following, [0, 0], out)
""")
    assert isinstance(function, ir.Function)
    initialized = passes.init_mem_ref()(ir.Program([function], "main", function.span))
    lowered = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
    ids = {entry["name"]: index for index, entry in enumerate(intervals)}
    report = testing.explain_dsa_reuse_penalties(lowered, ids["prior"], ids["following"])
    comparison = next(c for c in report["explicit_frontier_comparisons"] if c["interval"] == ids["prior"])
    assert comparison["implementation"] == implementation and comparison["equal"]
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        decision = testing.get_dsa_allocation_decision(lowered, program=initialized)
    assert decision["production_edges"] == report["production_edges"]
    work = decision["placement"]["recognition_work"]
    # Loops and oversized summaries bypass bounded, straight-line composition.
    assert (work["bounded_analysis_fallbacks"] > 0) == (mode in {"budget", "loop"})
    assert report["production_edges"] == testing.recognize_dsa_reuse_penalties(
        lowered, reference_enumeration=True
    )
    if mode in {"guarded", "arms"}:
        # Only the one-arm case has a bypass on which the earlier store is terminal.
        witnesses = report["explicit_store_directions"][0]["witnesses"]
        old = [report["accesses"][w["old_access"]] for w in witnesses]
        stores = [access for access in old if access["op"] == "tile.store"]
        assert any(not access["branches"] for access in stores) == (mode == "guarded")
        assert any(access["branches"] for access in stores)
        if mode == "arms":
            assert {tuple(access["branches"]) for access in stores if access["branches"]} == {
                ((0, False),),
                ((0, True),),
            }


def test_descriptor_only_role_resolution_preserves_other_accesses(ascend_backend):
    program = pl.parse_program("""\
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, inp: pl.Tensor[[8, 8], pl.FP32], values: pl.Tensor[[1, 8], pl.FP32],
             scratch: pl.Tensor[[8, 8], pl.FP32], output: pl.Out[pl.Tensor[[8, 8], pl.FP32]]
    ) -> pl.Tensor[[8, 8], pl.FP32]:
        descriptor = pl.load(inp, [0, 0], [8, 8], target_memory=pl.Mem.Vec)
        source = pl.load(values, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
        expanded = pl.tile.col_expand(descriptor, source)
        _saved = pl.store(descriptor, [0, 0], scratch)
        following = pl.tile.full([8, 8], dtype=pl.FP32, value=1.0)
        return pl.store(following, [0, 0], output)
""")
    initialized = passes.init_mem_ref()(program)
    lowered = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(lowered)["intervals"]
    ids = {entry["name"]: index for index, entry in enumerate(intervals)}
    report = testing.explain_dsa_reuse_penalties(lowered, ids["descriptor"], ids["following"])
    assert report["edge_origin"] == "operand_roles"
    assert report["operand_role_direction"] is not None
    assert report["operand_role_direction"]["reason"] == "candidate"
    (descriptor,) = [
        access
        for access in report["accesses"]
        if access["op"] == "tile.col_expand" and access["interval"] == ids["descriptor"]
    ]
    assert descriptor["operand_role"] == "shape_descriptor"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
