# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.backend import BackendType

pytestmark = pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)


def _program(width, caller, *, store_cols=None, metadata=True, with_scale=False):
    store_shape = "cols" if store_cols is None else str(store_cols)
    store_view = f"pl.tile.set_validshape(result, 1, {store_shape})" if metadata else "result"
    tile = f"pl.Tensor[[1, {width}], pl.BF16]"
    scale = ""
    if with_scale:
        scale = """
        scale = pl.tile.full([1, 32], pl.FP32, 2.0)
        scaled = pl.tile.col_expand_mul(fp, scale)"""
    kernel = f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: {tile}, out: pl.Out[{tile}]):
    for i in pl.range(0, {width}, 32):
        cols = pl.min({width} - i, 32)
        src = pl.load(x, [0, i], [1, 32], valid_shape=[1, cols], target_memory=pl.Mem.Vec)
        fp = pl.cast(src, target_type=pl.FP32){scale}
        result = pl.cast({"scaled" if with_scale else "fp"}, target_type=pl.BF16, mode="rint")
        view = {store_view}
        out = pl.store(view, [0, i], out)
"""
    launch = f"""@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, x: {tile}, out: pl.Out[{tile}]):
    temporary = pl.create_tensor([1, {width}], dtype=pl.BF16)
    self.kernel(x, temporary)
"""
    if caller == "forwarded":
        launch += "    self.kernel(x, out)\n"
    if caller == "aliased":
        launch += f"    aliased = pl.create_tensor([1, {width}], dtype=pl.BF16)\n"
        launch += "    self.kernel(aliased, aliased)\n"
    program = pl.parse("@pl.program\nclass Module:\n" + indent(kernel + "\n" + launch, "    "))
    assert isinstance(program, ir.Program)
    manager = ir.PassManager(ir.OptimizationStrategy.Default)
    pipeline = passes.PassPipeline()
    for item in manager.passes[: manager.pass_names.index("AllocateMemoryAddr")]:
        pipeline.add_pass(item)
    return pipeline.run(program)


@pytest.mark.parametrize(
    "width,caller,store_cols,metadata,expected",
    [
        (64, "fresh", None, True, True),
        (64, "forwarded", None, True, False),
        (64, "aliased", None, True, False),
        (32, "fresh", None, True, False),
        (48, "fresh", None, True, False),
        (64, "fresh", 16, True, False),
        (64, "fresh", None, False, False),
    ],
)
def test_loop_store_reuse_requires_proven_callers_and_dense_successor(
    ascend_backend, width, caller, store_cols, metadata, expected
):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = _program(width, caller, store_cols=store_cols, metadata=metadata)
        fn = program.get_function("kernel")
        assert fn is not None
        bare = testing.recognize_dsa_reuse_penalties(fn)
        edges = testing.recognize_dsa_reuse_penalties(fn, program=program)
        assert edges == testing.recognize_dsa_reuse_penalties(fn, reference_enumeration=True, program=program)
        # A placement explanation must use the same caller proof as the production planner.
        decision = testing.get_dsa_allocation_decision(fn, program=program)
        assert decision["production_edges"] == edges
        dynamic = [p for p in decision["placement"]["penalties"] if p["strict_origin"] == "dynamic_store"]
        assert len(dynamic) == int(expected)
        added = [edge for edge in edges if edge not in bare]
        assert len(added) == int(expected)
        if expected:
            (edge,) = added
            assert "windows" in edge and dynamic[0]["windows"] == edge["windows"]
            assert testing.get_dsa_allocation_decision(fn)["production_edges"] == bare
            assert edge["cost"] == 1 and edge["windows"] == [(0, 64, 0, 64)]
            why = testing.explain_dsa_reuse_penalties(
                fn, edge["first_interval"], edge["second_interval"], program=program
            )
            assert why["edge_origin"] == "dynamic_store" and why["production_edges"] == edges
        assert passes.allocate_memory_addr()(program).get_function("kernel") is not None


def test_dynamic_store_preserves_window_orientation(ascend_backend):
    """The outgoing BF16 root follows both incoming writers in allocation order."""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = _program(64, "fresh", with_scale=True)
        fn = program.get_function("kernel")
        assert fn is not None
        decision = testing.get_dsa_allocation_decision(fn, program=program)
        dynamic = [p for p in decision["placement"]["penalties"] if p["strict_origin"] == "dynamic_store"]
        assert sorted(p["windows"] for p in dynamic) == [[(0, 64, 0, 64)], [(0, 128, 0, 64)]]
        assert all(p["weight"] == 1 for p in dynamic)
        assert len({(p["first_interval"], p["second_interval"]) for p in dynamic}) == 2
        for edge in dynamic:
            report = testing.explain_dsa_reuse_penalties(
                fn,
                edge["second_interval"],
                edge["first_interval"],
                program=program,
                reference_enumeration=True,
            )
            assert report["edge_origin"] == "dynamic_store"
            (event,) = report["activations"]
            assert event["iteration"] == "next_iteration"
            assert report["accesses"][event["old_access"]]["interval"] == edge["second_interval"]
            assert report["accesses"][event["new_access"]]["interval"] == edge["first_interval"]
            (window,) = edge["windows"]
            assert event["window"] == (*window[2:], *window[:2])
            assert report["production_edges"] == decision["production_edges"]


@pytest.mark.parametrize(
    "rows,cols,trips,fresh,mode,expected",
    [
        (5, 128, 2, True, "fixed", True),
        (5, 64, 2, True, "fixed", False),
        (5, 128, 1, True, "fixed", False),
        (5, 128, 2, False, "fixed", False),
        (3, 128, 4, True, "fixed", True),
        (5, 128, 16, True, "block", True),
        (5, 128, 16, True, "before", True),
        (5, 128, 16, True, "inside", False),
        (5, 128, 4, True, "dead", False),
        (5, 128, 4, True, "guarded", True),
    ],
)
def test_flattened_store_backedge(ascend_backend, rows, cols, trips, fresh, mode, expected):
    width = rows * cols
    src = f"pl.Tensor[[{trips * 16}, 128], pl.FP32]"
    denom = f"pl.Tensor[[{trips * 16}, 1], pl.FP32]"
    dst = f"pl.Tensor[[{trips}, {width}], pl.BF16]"
    distributed = mode not in ("fixed", "guarded", "dead")
    scalar = ", step: pl.Scalar[pl.INDEX]" if distributed else ""
    guarded = mode in ("dead", "guarded")
    if guarded:
        scalar = ", p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL]"
    bounds = f"worker, {trips}, step" if distributed else str(trips)
    kernel = f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: {src}, d: {denom}, out: pl.Out[{dst}]{scalar}):
    {"pl.system.syncall()" if mode == "before" else ""}
    {"worker = pl.tile.get_block_idx()" if distributed else ""}
    for i in pl.range({bounds}):
        {"pl.system.syncall()" if mode == "inside" else ""}
        data = pl.load(x, [i * 16, 0], [16, 128], target_memory=pl.Mem.Vec)
        divisor = pl.load(d, [i * 16, 0], [16, 1], target_memory=pl.Mem.Vec)
        computed = pl.tile.row_expand_div(data, divisor)
        converted = pl.cast(computed, target_type=pl.BF16, mode="rint")
        window = pl.tile.slice(converted, [{rows}, {cols}], [0, 0])
        flat = pl.tile.reshape(window, [1, {width}])
        out = pl.store(flat, [i, 0], out)
"""
    if guarded:
        prefix, loop = kernel.split("    for i in ")
        predicate = "(p or q) and ((not p) and (not q))" if mode == "dead" else "p"
        kernel = prefix + f"    if {predicate}:\n" + indent("    for i in " + loop, "    ")
    launch = f"""@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, x: {src}, d: {denom}, out: pl.Out[{dst}]{scalar}):
    tmp = pl.create_tensor([{trips}, {width}], dtype=pl.BF16)
    self.kernel(x, d, {"tmp" if fresh else "out"}{", step" if distributed else ", p, q" if guarded else ""})
"""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        module = pl.parse("@pl.program\nclass Module:\n" + indent(kernel + "\n" + launch, "    "))
        manager = ir.PassManager(ir.OptimizationStrategy.Default)
        pipeline = passes.PassPipeline()
        for item in manager.passes[: manager.pass_names.index("AllocateMemoryAddr")]:
            pipeline.add_pass(item)
        assert isinstance(module, ir.Program)
        program = pipeline.run(module)
        fn = program.get_function("kernel")
        assert fn is not None
        edges = testing.recognize_dsa_reuse_penalties(fn, program=program)
        assert edges == testing.recognize_dsa_reuse_penalties(fn, reference_enumeration=True, program=program)
        decision = testing.get_dsa_allocation_decision(fn, program=program)
        assert decision["production_edges"] == edges
        bare = testing.recognize_dsa_reuse_penalties(fn)
        added = [e for e in edges if e not in bare]
        assert len(added) == 2 * int(expected), (edges, bare, testing.get_dsa_allocation_plan(fn))
        if expected:
            windows = {e["windows"][0] for e in added if "windows" in e}
            assert windows == {(0, n, 0, width * 2) for n in (8192, 64)}
            edge = added[0]
            assert "windows" in edge
            why = testing.explain_dsa_reuse_penalties(
                fn, edge["first_interval"], edge["second_interval"], program=program
            )
            assert why["edge_origin"] == "flattened_store_backedge"
            (event,) = why["activations"]
            assert event["iteration"] == "next_iteration" and event["crossed_loop"] is not None
            assert why["accesses"][event["old_access"]]["op"] == "tile.store"
            assert why["accesses"][event["new_access"]]["op"] == "tile.load"
            assert event["window"] == (0, width * 2, 0, edge["windows"][0][1])
            assert why["production_edges"] == edges
