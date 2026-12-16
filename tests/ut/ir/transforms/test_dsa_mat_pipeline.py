# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""MAT placements follow ordinary lifetime, reuse and capacity constraints."""

from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.backend import BackendType


def _pipeline(
    rows: int,
    depth: int,
    *,
    transpose: bool = True,
    partial: bool = False,
    stages: int = 2,
    expected_pairs: int | None = None,
) -> ir.Program:
    weights = f"[256, {depth}]" if transpose else f"[{depth}, 256]"
    slice_w = "w[:, k : k + 512]" if transpose else "w[k : k + 512, :]"
    slice_x = "pl.slice(x, [16, 512], [0, k], valid_shape=[8, 512])" if partial else "x[:, k : k + 512]"
    program = pl.parse(f"""\
@pl.program
class Module:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[{rows}, {depth}], pl.INT8],
               w: pl.Tensor[{weights}, pl.INT8, pl.TensorView(layout=pl.TensorLayout.NZ)],
               out: pl.Out[pl.Tensor[[{rows}, 256], pl.INT32]]) -> pl.Tensor[[{rows}, 256], pl.INT32]:
        acc = pl.create_tensor([{rows}, 256], dtype=pl.INT32)
        for k in pl.pipeline(0, {depth}, 512, stage={stages}):
            a = {slice_x}
            b = {slice_w}
            acc = pl.matmul_acc(acc, a, b, b_trans={transpose}, init_cond=k == 0)
        out[:, :] = acc
        return out
""")
    return _allocate(program, expected_pairs=expected_pairs)


def test_three_stage_stream_adjacency(ascend_backend):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        _pipeline(32, 3072, stages=3, expected_pairs=4)


def _mat_overlap_fixture(mode: str) -> ir.Program:
    dtype = "INT8" if mode == "unequal" else "BF16"
    k = 32 if mode == "unequal" else 16
    old_rows = 32 if mode == "partial_read" else 16
    new_rows = 32 if mode == "unequal" else 16
    newer_src = "x" if mode == "same_source" else "y"
    newer_offset = "i * 16 + 32" if mode == "same_source" else f"i * {new_rows}"
    earlier = f"older = pl.load(x, [i * {old_rows}, 0], [{old_rows}, {k}], target_memory=pl.Mem.Mat)"
    later = f"newer = pl.load({newer_src}, [{newer_offset}, 0], [{new_rows}, {k}], target_memory=pl.Mem.Mat)"
    dependent = mode in {"dependent", "straight_dependency", "straight_prior_store"}
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)"

    def product(name: str, root: str, rows: int = 16, shared: bool = False) -> list[str]:
        annotation = (
            f': pl.Tile[[{rows}, {k}], pl.{dtype}, pl.MemRef("shared"), pl.Mem.Left]' if shared else ""
        )
        move = f"pl.tile.move({root}, target_memory=pl.Mem.Left)"
        if mode == "partial_read" and root == "older":
            move = f"pl.tile.extract({root}, 0, 0, [{rows}, {k}], target_memory=pl.Mem.Left)"
        return [f"{name}{annotation} = {move}", f"p_{name} = pl.tile.matmul({name}, rhs)"]

    count = 33 if mode == "truncated" else 3 if mode in {"intermediate", "shared"} else 1
    uses = [
        line
        for i in range(count)
        for line in product(f"old_{i}", "older", shared=mode == "shared" and i == 1)
    ]
    after = product("incoming", "newer", new_rows, shared=mode == "shared")
    if mode == "ordered":
        steps = [earlier, *uses, later, *after]
    elif mode == "fenced":
        steps = [earlier, later, fence, *uses, *after]
    elif mode == "fence_before":
        steps = [earlier, fence, later, *uses, *after]
    elif mode == "fence_after":
        steps = [earlier, later, *uses, fence, *after]
    elif dependent:
        steps = [earlier, *uses, "written = pl.store(p_old_0, [0, 0], scratch)"]
        if mode != "straight_prior_store":
            steps.extend(
                ["scalar = pl.tensor.read(written, [0, 0])", "row = pl.cast(scalar > 0.0, pl.INDEX) * 16"]
            )
            later = later.replace(newer_offset, "row")
        steps.append(later)
        steps.extend([*product("old_again", "older"), *after])
    else:
        steps = [earlier, later, *uses, *after]
    if mode == "fanout":
        steps.append("p_second_use = pl.tile.matmul(old_0, rhs)")
    loop = indent("\n".join(steps), "        ")
    visits = 1 if mode in {"single_visit", "straight_dependency", "straight_prior_store"} else 2
    scratch = ", scratch: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]" if dependent else ""
    fn = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIC)
def kernel(x: pl.Tensor[[64, {k}], pl.{dtype}], w: pl.Tensor[[{k}, 16], pl.{dtype}],
           y: pl.Tensor[[64, {k}], pl.{dtype}]{scratch}):
    weights = pl.load(w, [0, 0], [{k}, 16], target_memory=pl.Mem.Mat)
    rhs = pl.tile.move(weights, target_memory=pl.Mem.Right)
    for i in pl.range({visits}):
{loop}
""")
    assert isinstance(fn, ir.Function)
    return ir.Program([fn], "mat_overlap", fn.span)


@pytest.mark.parametrize(
    ("ascend_backend", "mode", "bounds"),
    [
        (BackendType.Ascend910, "different_sources", (512, 512)),
        (BackendType.Ascend910, "unequal", (512, 1024)),
        (BackendType.Ascend910, "same_source", (512, 512)),
        (BackendType.Ascend910, "intermediate", (512, 512)),
        (BackendType.Ascend910, "fanout", (512, 512)),
        (BackendType.Ascend910, "single_visit", (512, 512)),
        (BackendType.Ascend910, "fence_before", (512, 512)),
        (BackendType.Ascend910, "fence_after", (512, 512)),
        (BackendType.Ascend910, "shared", None),
        (BackendType.Ascend910, "partial_read", None),
        (BackendType.Ascend910, "truncated", None),
        (BackendType.Ascend910, "ordered", None),
        (BackendType.Ascend910, "fenced", None),
        (BackendType.Ascend910, "dependent", None),
        (BackendType.Ascend910, "straight_dependency", None),
        (BackendType.Ascend910, "straight_prior_store", None),
        (BackendType.Ascend950, "different_sources", None),
    ],
    indirect=["ascend_backend"],
)
def test_mat_diagnostic_uses_all_actual_reads_without_pricing(ascend_backend, mode, bounds):
    program = _mat_overlap_fixture(mode)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        manager = ir.PassManager(ir.OptimizationStrategy.Default)
        pipeline = passes.PassPipeline()
        for step in manager.passes[: manager.pass_names.index("AllocateMemoryAddr")]:
            pipeline.add_pass(step)
        prepared = pipeline.run(program)
        fn = prepared.get_function("kernel")
        assert fn is not None
        ids = {
            interval["name"].split("__ssa_v")[0]: idx
            for idx, interval in enumerate(testing.get_dsa_allocation_plan(fn)["intervals"])
        }
        first, second = ids["older"], ids["newer"]
        trace = testing.explain_dsa_reuse_penalties(fn, first, second, program=prepared)
        reference = testing.explain_dsa_reuse_penalties(
            fn, second, first, program=prepared, reference_enumeration=True
        )
        decision = testing.get_dsa_allocation_decision(fn, program=prepared)
    assert trace["production_edges"] == reference["production_edges"] == decision["production_edges"]
    assert trace["directional_proofs"] == reference["directional_proofs"]
    assert decision["placement"]["address_preference"] is None
    overlaps = [p for p in trace["directional_proofs"] if p["reason"] == "mat_transfer_overlap"]
    assert bool(overlaps) == (bounds is not None)
    if bounds is not None:
        (direction,) = overlaps
        (witness,) = direction["witnesses"]
        assert (direction["old_interval"], direction["new_interval"]) == (first, second)
        assert witness["execution_path"] == "proved_same_iteration"
        assert (witness["old_byte_size"], witness["new_byte_size"]) == bounds
        assert witness["old_byte_offset"] == witness["new_byte_offset"] == 0
        old, new = (trace["accesses"][witness[key]] for key in ("old_access", "new_access"))
        assert (old["op"], old["position"], old["phase"]) == ("tile.move", "argument", "read")
        assert (new["op"], new["position"], new["phase"]) == ("tile.load", "result", "write")
        assert old["expression"] > new["expression"]
        assert trace["pair_gate"] == "overlapping_lifetimes"
        assert trace["edge_origin"] == "none" and not trace["activations"]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
def test_independent_mat_allocations_preserve_other_streams(ascend_backend):
    program = pl.parse("""\
@pl.program
class ExtraProduct:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16, 2048], pl.INT8],
               w: pl.Tensor[[256, 2048], pl.INT8, pl.TensorView(layout=pl.TensorLayout.NZ)],
               out: pl.Out[pl.Tensor[[32, 256], pl.INT32]]) -> pl.Tensor[[32, 256], pl.INT32]:
        acc = pl.create_tensor([16, 256], dtype=pl.INT32)
        for k in pl.pipeline(0, 2048, 512, stage=2):
            acc = pl.matmul_acc(acc, x[:, k:k+512], w[:, k:k+512], b_trans=True, init_cond=k == 0)
        out[0:16, :] = acc
        out[16:32, :] = pl.matmul(x[:, 0:128], w[:, 0:128], b_trans=True)
        return out
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        offsets = _mat_offsets(_allocate(program))
    assert len(offsets) > 4


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("extra_product", [False, True])
@pytest.mark.parametrize("guard", ["bit > 0", "enabled"])
def test_guarded_mat_packing_is_independent_of_accumulator_count(ascend_backend, guard, extra_product):
    # Guard provenance must be available even when only one Acc root exists.
    extra = "out[16:32, :] = pl.matmul(x[:, 0:128], w[:, 0:128], b_trans=True)" if extra_product else ""
    program = pl.parse(f"""\
@pl.program
class GuardedProduct:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16, 2048], pl.INT8],
               w: pl.Tensor[[256, 2048], pl.INT8, pl.TensorView(layout=pl.TensorLayout.NZ)],
               mask: pl.Tensor[[1], pl.INT32], enabled: pl.Scalar[pl.BOOL],
               out: pl.InOut[pl.Tensor[[32, 256], pl.INT32]]) -> pl.Tensor[[32, 256], pl.INT32]:
        bit = pl.tensor.read(mask, [0])
        if {guard}:
            acc = pl.create_tensor([16, 256], dtype=pl.INT32)
            for k in pl.pipeline(0, 2048, 512, stage=2):
                acc = pl.matmul_acc(acc, x[:, k:k+512], w[:, k:k+512], b_trans=True, init_cond=k == 0)
            out[0:16, :] = acc
        {extra}
        return out
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        allocated = _allocate(program, expected_pairs=2)
    weights = [v for v in _mat_offsets(allocated).values() if len(v) == 2]
    # The independent product can reuse the first weight after the loop.
    assert sorted(weights) == [[0, 0]] * (1 + int(extra_product)) + [[262144, 262144]]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(
    "scope,guard,otherwise,reachable",
    [
        ("counted", "b == 0", False, True),
        ("counted", "(b == 0) and (b == 1)", False, False),
        ("direct", "b * 256 < 512", False, True),
        ("direct", "b * 256 < 512", True, True),
        ("direct", "(b == 0) and (b == 1)", False, False),
        ("distributed", "b * 256 < 512", True, True),
        ("distributed", "b * 256 < 1024", True, False),
    ],
)
def test_mat_preference_requires_reachable_outer_guard(
    ascend_backend, scope: str, guard: str, otherwise: bool, reachable: bool
):
    # The stage loads have their own reduction loop. The enclosing guard
    # can instead depend on a counted visit or a valid launch block.
    guarded = f"if {guard}:\n"
    if otherwise:
        guarded += "    skipped = 0\nelse:\n"
    guarded += """\
    acc = pl.create_tensor([16, 256], dtype=pl.INT32)
    for k in pl.pipeline(0, 2048, 512, stage=2):
        a = x[:, k:k+512]
        w0 = w[:, k:k+512]
        acc = pl.matmul_acc(acc, a, w0, b_trans=True, init_cond=k == 0)
    out[:, :] = acc
"""
    if scope == "direct":
        body = "b = pl.tile.get_block_idx()\n" + guarded
    elif scope == "distributed":
        body = """\
worker = pl.tile.get_block_idx()
workers = pl.tile.get_block_num()
for b in pl.range(worker, 4, workers):
""" + indent(guarded, "    ")
    else:
        body = "for b in pl.range(2):\n" + indent(guarded, "    ")
    program = pl.parse(f"""\
@pl.program
class Module:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[16, 2048], pl.INT8],
               w: pl.Tensor[[256, 2048], pl.INT8, pl.TensorView(layout=pl.TensorLayout.NZ)],
               out: pl.Out[pl.Tensor[[16, 256], pl.INT32]]) -> pl.Tensor[[16, 256], pl.INT32]:
{indent(body, "        ")}        return out
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        _allocate(program, expected_pairs=2 if reachable else 0)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("steps", [(512, 512), (512, 256), (256, 512), (512, 128), (128, 512), (256, 256)])
def test_independent_mat_groups_preserve_other_streams(ascend_backend, steps: tuple[int, int]):
    body = ""
    for i, step in enumerate(steps):
        body += f"""\
        acc{i} = pl.create_tensor([16, 256], dtype=pl.INT32)
        for k{i} in pl.pipeline(0, 2048, {step}, stage=2):
            acc{i} = pl.matmul_acc(acc{i}, x{i}[:, k{i}:k{i}+{step}], w{i}[:, k{i}:k{i}+{step}],
                                  b_trans=True, init_cond=k{i} == 0)
        out[{16 * i}:{16 * (i + 1)}, :] = acc{i}
"""
    program = pl.parse(f"""\
@pl.program
class Independent:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x0: pl.Tensor[[16, 2048], pl.INT8],
               w0: pl.Tensor[[256, 2048], pl.INT8, pl.TensorView(layout=pl.TensorLayout.NZ)],
               x1: pl.Tensor[[16, 2048], pl.INT8],
               w1: pl.Tensor[[256, 2048], pl.INT8, pl.TensorView(layout=pl.TensorLayout.NZ)],
               out: pl.Out[pl.Tensor[[32, 256], pl.INT32]]) -> pl.Tensor[[32, 256], pl.INT32]:
{body}        return out
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        _allocate(program, expected_pairs=4)


def _allocate(
    program: ir.Program | ir.Function, *, expected_pairs: int | None = None, peeled: bool | None = None
) -> ir.Program:
    assert isinstance(program, ir.Program)
    manager = ir.PassManager(ir.OptimizationStrategy.Default)
    pipeline = passes.PassPipeline()
    for item in manager.passes[: manager.pass_names.index("AllocateMemoryAddr")]:
        pipeline.add_pass(item)
    prepared = pipeline.run(program)
    kernel = prepared.get_function("kernel")
    assert kernel is not None
    report = testing.get_dsa_allocation_decision(kernel, program=prepared)["placement"]
    solution = report["selected_offsets"]
    objective = report["objective"]
    assert report["status"] == "feasible" and solution is not None and objective is not None
    allocated = passes.allocate_memory_addr()(prepared)
    emitted = _mat_offsets(allocated)
    selected = [solution[i] for i, b in report["buffers"].items() if b["pool"].lower() == "mat"]
    assert sorted(selected) == sorted(values[0] for values in emitted.values())
    preference = report["address_preference"]
    pairs = preference["opposite_sides"] if preference else []
    if expected_pairs is not None:
        assert len(pairs) == expected_pairs
    assert len(set(pairs)) == len(pairs)
    if peeled is not None:
        assert preference is not None
        assert bool(preference["avoid_overlap"]) == peeled
        if peeled:
            stages = {i for pair in pairs for i in pair}
            assert {i for i, _ in preference["avoid_overlap"]} == stages
            assert len({j for _, j in preference["avoid_overlap"]}) == 1
    separated = 0
    if preference:
        for (i, j), (last, first) in zip(pairs, preference["consumer_guards"], strict=True):
            left, right = report["buffers"][last], report["buffers"][first]
            assert left["pool"] == right["pool"] and left["pool"] in ("Left", "Right")
            if max(solution[last], solution[first]) < min(
                solution[last] + left["size"], solution[first] + right["size"]
            ):
                continue
            width = report["buffers"][i]["size"]
            assert width == report["buffers"][j]["size"]
            low_i = min(width, max(0, preference["boundary"] - solution[i]))
            low_j = min(width, max(0, preference["boundary"] - solution[j]))
            separated += abs(low_i - low_j)
        overlaps = sum(
            max(solution[i], solution[j])
            < min(solution[i] + report["buffers"][i]["size"], solution[j] + report["buffers"][j]["size"])
            for i, j in preference["avoid_overlap"]
        )
        assert objective["address_overlaps"] == overlaps
    assert objective["separated_bytes"] == separated
    assert objective["peak_by_pool"]["Mat"] == max(
        solution[i] + b["size"] for i, b in report["buffers"].items() if b["pool"] == "Mat"
    )
    return allocated


def _mat_offsets(program: ir.Program) -> dict[str, list[int]]:
    offsets: dict[str, list[int]] = {}

    class Collect(ir.IRVisitor):
        def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
            tile = op.var.type
            if isinstance(tile, ir.TileType) and tile.memory_space == ir.MemorySpace.Mat:
                assert tile.memref is not None
                offset = tile.memref.byte_offset_
                assert isinstance(offset, ir.ConstInt)
                offsets.setdefault(tile.memref.base_.name_hint, []).append(offset.value)
            super().visit_assign_stmt(op)

    for function in program.functions.values():
        Collect().visit_stmt(function.body)
    return offsets


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("rows", [16, 32, 48, 64])
def test_adjacent_streams_separate_across_tile_heights(ascend_backend, rows):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        offsets = _mat_offsets(_pipeline(rows, 2048))
    assert sorted(offsets.values()) == [[0, 0], [131072], [262144, 262144], [393216]]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(
    "depth,transpose,partial", [(1024, True, False), (2048, False, False), (2048, True, True)]
)
def test_streams_depend_on_repeated_transfers_and_validity(ascend_backend, depth, transpose, partial):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        offsets = _mat_offsets(_pipeline(16, depth, transpose=transpose, partial=partial))
    assert len(offsets) == 4
    expected = [0, 131072, 262144, 270336] if depth == 1024 else [0, 131072, 262144, 393216]
    if partial:
        expected = [0, 131072, 139264, 262144]
    assert sorted(group[0] for group in offsets.values()) == expected


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_mat_uses_same_packing_on_a5(ascend_backend):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        offsets = _mat_offsets(_pipeline(16, 2048))
    assert sorted(group[0] for group in offsets.values()) == [0, 131072, 262144, 270336]


def _dual_projection(rows: int, steps: int) -> ir.Program:
    depth = steps * 512
    program = pl.parse(f"""\
@pl.program
class Dual:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[{rows}, {depth}], pl.INT8],
               w: pl.Tensor[[128, {depth}], pl.INT8],
               v: pl.Tensor[[128, {depth}], pl.INT8],
               y: pl.Out[pl.Tensor[[{rows}, 256], pl.INT32]]) -> pl.Tensor[[{rows}, 256], pl.INT32]:
        left = pl.create_tensor([{rows}, 128], dtype=pl.INT32)
        right = pl.create_tensor([{rows}, 128], dtype=pl.INT32)
        for i in pl.pipeline(0, {steps}, stage=2):
            k = i * 512
            a = x[:, k : k + 512]
            left = pl.matmul_acc(left, a, w[:, k : k + 512], b_trans=True, init_cond=i == 0)
            right = pl.matmul_acc(right, a, v[:, k : k + 512], b_trans=True, init_cond=i == 0)
        y[:, 0:128] = left
        y[:, 128:256] = right
        return y
""")
    return _allocate(program, expected_pairs=3 if steps > 2 else 0)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("rows,steps", [(16, 10), (32, 10), (16, 2)])
def test_dual_weight_stage_placement(ascend_backend, rows, steps):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        offsets = _mat_offsets(_dual_projection(rows, steps))
    assert len(offsets) == 6


def _bf16_projection(steps: int, rows: int = 128, *, second: bool = False) -> dict[str, list[int]]:
    depth = steps * 256
    width = 512 if second else 256
    body = ""
    for i in range(2 if second else 1):
        body += f"""
        acc{i} = pl.create_tensor([{rows}, 256], dtype=pl.FP32)
        for j{i} in pl.pipeline(0, {steps}, stage=2):
            k{i} = j{i} * 256
            a{i} = pl.slice(x, [{rows}, 256], [0, k{i}])
            b{i} = pl.slice(w, [256, 256], [k{i}, {i * 256}])
            acc{i} = pl.matmul_acc(acc{i}, a{i}, b{i}, init_cond=j{i} == 0)
        y = pl.assemble(y, acc{i}, [0, {i * 256}])
"""
    program = pl.parse(f"""\
@pl.program
class Projection:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[{rows}, {depth}], pl.BF16],
               w: pl.Tensor[[{depth}, {width}], pl.BF16],
               y: pl.Out[pl.Tensor[[{rows}, {width}], pl.FP32]]) -> pl.Tensor[[{rows}, {width}], pl.FP32]:
{body}
        return y
""")
    return _mat_offsets(_allocate(program, peeled=bool(steps % 2)))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("steps", [20, 17, 9])
def test_bf16_mat_placement(ascend_backend, steps):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        offsets = _bf16_projection(steps)
    assert list(offsets.values())[:4] == [[131072], [0], [393216], [262144]]
    assert len(offsets) == 4 + 2 * (steps % 2)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("rows,second", [(64, False), (128, True)])
def test_bf16_mat_preserves_other_geometries(ascend_backend, rows, second):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        offsets = _bf16_projection(20, rows, second=second)
    # A second projection reusing L0 slots can drain each stage independently.
    assert list(offsets.values()) == [[131072], [0], [393216], [262144]] * (2 if second else 1)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("steps,partial", [(2, False), (16, False), (16, True)])
def test_bf16_transposed_stage_placement(ascend_backend, steps, partial):
    depth = steps * 256
    activation = "pl.slice(x, [256, 256], [0, k], valid_shape=[128, 256])" if partial else "x[:, k : k + 256]"
    program = pl.parse(f"""\
@pl.program
class Transposed:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[256, {depth}], pl.BF16],
               w: pl.Tensor[[128, {depth}], pl.BF16, pl.TensorView(layout=pl.TensorLayout.NZ)],
               y: pl.Out[pl.Tensor[[256, 128], pl.FP32]]) -> pl.Tensor[[256, 128], pl.FP32]:
        acc = pl.create_tensor([256, 128], dtype=pl.FP32)
        for i in pl.pipeline(0, {steps}, stage=2):
            k = i * 256
            a = {activation}
            b = w[:, k : k + 256]
            acc = pl.matmul_acc(acc, a, b, b_trans=True, init_cond=i == 0)
        y[:, :] = acc
        return y
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        offsets = _mat_offsets(_allocate(program))
    expected = (
        [0, 256, 128, 320] if steps == 2 or ascend_backend == BackendType.Ascend950 else [0, 128, 256, 384]
    )
    if partial and ascend_backend == BackendType.Ascend910:
        expected = [0, 128, 192, 320]
    assert list(offsets.values()) == [[v * 1024] * (1 + i % 2) for i, v in enumerate(expected)]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
