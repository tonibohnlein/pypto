# Copyright (c) PyPTO Contributors. Licensed under CANN Open Software License Agreement Version 2.0.

from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.backend import BackendType

pytestmark = pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)


def _program(width, caller, *, store_cols=None, metadata=True):
    store_shape = "cols" if store_cols is None else str(store_cols)
    store_view = f"pl.tile.set_validshape(result, 1, {store_shape})" if metadata else "result"
    tile = f"pl.Tensor[[1, {width}], pl.BF16]"
    kernel = f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: {tile}, out: pl.Out[{tile}]):
    for i in pl.range(0, {width}, 32):
        cols = pl.min({width} - i, 32)
        src = pl.load(x, [0, i], [1, 32], valid_shape=[1, cols], target_memory=pl.Mem.Vec)
        fp = pl.cast(src, target_type=pl.FP32)
        result = pl.cast(fp, target_type=pl.BF16, mode="rint")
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
        bare = testing.recognize_dsa_reuse_penalties(fn)
        edges = testing.recognize_dsa_reuse_penalties(fn, program=program)
        assert edges == testing.recognize_dsa_reuse_penalties(fn, reference_enumeration=True, program=program)
        added = [edge for edge in edges if edge not in bare]
        assert len(added) == int(expected)
        if expected:
            (edge,) = added
            assert edge["cost"] == 1 and edge["windows"] == [(0, 64, 0, 64)]
            why = testing.explain_dsa_reuse_penalties(
                fn, edge["first_interval"], edge["second_interval"], program=program
            )
            assert why["edge_origin"] == "dynamic_store" and why["production_edges"] == edges
        assert passes.allocate_memory_addr()(program).get_function("kernel") is not None


@pytest.mark.parametrize(
    "rows,cols,trips,fresh,expected",
    [
        (5, 128, 2, True, True),
        (5, 64, 2, True, False),
        (5, 128, 1, True, False),
        (5, 128, 2, False, False),
        (3, 128, 4, True, True),
    ],
)
def test_flattened_store_backedge(ascend_backend, rows, cols, trips, fresh, expected):
    width = rows * cols
    src = f"pl.Tensor[[{trips * 16}, 128], pl.FP32]"
    denom = f"pl.Tensor[[{trips * 16}, 1], pl.FP32]"
    dst = f"pl.Tensor[[{trips}, {width}], pl.BF16]"
    kernel = f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: {src}, d: {denom}, out: pl.Out[{dst}]):
    for i in pl.range({trips}):
        data = pl.load(x, [i * 16, 0], [16, 128], target_memory=pl.Mem.Vec)
        divisor = pl.load(d, [i * 16, 0], [16, 1], target_memory=pl.Mem.Vec)
        computed = pl.tile.row_expand_div(data, divisor)
        converted = pl.cast(computed, target_type=pl.BF16, mode="rint")
        window = pl.tile.slice(converted, [{rows}, {cols}], [0, 0])
        flat = pl.tile.reshape(window, [1, {width}])
        out = pl.store(flat, [i, 0], out)
"""
    launch = f"""@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, x: {src}, d: {denom}, out: pl.Out[{dst}]):
    tmp = pl.create_tensor([{trips}, {width}], dtype=pl.BF16)
    self.kernel(x, d, {"tmp" if fresh else "out"})
"""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        module = pl.parse("@pl.program\nclass Module:\n" + indent(kernel + "\n" + launch, "    "))
        manager = ir.PassManager(ir.OptimizationStrategy.Default)
        pipeline = passes.PassPipeline()
        for item in manager.passes[: manager.pass_names.index("AllocateMemoryAddr")]:
            pipeline.add_pass(item)
        program = pipeline.run(module)
        fn = program.get_function("kernel")
        edges = testing.recognize_dsa_reuse_penalties(fn, program=program)
        assert edges == testing.recognize_dsa_reuse_penalties(fn, reference_enumeration=True, program=program)
        bare = testing.recognize_dsa_reuse_penalties(fn)
        added = [e for e in edges if e not in bare]
        assert len(added) == 2 * int(expected), (edges, bare, testing.get_dsa_allocation_plan(fn))
        if expected:
            assert {e["windows"][0] for e in added} == {(0, n, 0, width * 2) for n in (8192, 64)}
            edge = added[0]
            why = testing.explain_dsa_reuse_penalties(
                fn, edge["first_interval"], edge["second_interval"], program=program
            )
            assert why["edge_origin"] == "flattened_store_backedge"
