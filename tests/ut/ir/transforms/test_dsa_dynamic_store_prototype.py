# Copyright (c) PyPTO Contributors.
# Licensed under CANN Open Software License Agreement Version 2.0.

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.backend import BackendType

pytestmark = pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)


def _fixture(width=64, *, store_cols=None, metadata=True, vector_fill=False):
    store_shape = "cols" if store_cols is None else str(store_cols)
    store_view = f"pl.tile.set_validshape(result, 1, {store_shape})" if metadata else "result"
    arithmetic = (
        "fill = pl.tile.full([1, 32], dtype=pl.FP32, value=2.0)\n"
        "        weighted = pl.tile.col_expand_mul(fp, fill)\n"
        '        result = pl.cast(weighted, target_type=pl.BF16, mode="rint")'
        if vector_fill
        else 'result = pl.cast(fp, target_type=pl.BF16, mode="rint")'
    )
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(x: pl.Tensor[[1, {width}], pl.BF16], out: pl.Out[pl.Tensor[[1, {width}], pl.BF16]]):
    for i in pl.range(0, {width}, 32):
        cols = pl.min({width} - i, 32)
        src = pl.load(x, [0, i], [1, 32], valid_shape=[1, cols], target_memory=pl.Mem.Vec)
        fp = pl.cast(src, target_type=pl.FP32)
        {arithmetic}
        view = {store_view}
        out = pl.store(view, [0, i], out)
""")
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "test", function.span)
    manager = ir.PassManager(ir.OptimizationStrategy.Default)
    pipeline = passes.PassPipeline()
    for item in manager.passes[: manager.pass_names.index("AllocateMemoryAddr")]:
        pipeline.add_pass(item)
    return pipeline.run(program)


def _ranges(width):
    # Synthetic half-open views into disjoint GM allocations.
    return [(4096, 2 * width), (8192, 2 * width)]


def test_dynamic_store_checked_window_and_default_parity(ascend_backend):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        before = _fixture()
        natural = passes.allocate_memory_addr()(before)
        report = testing.recognize_dynamic_store(before, "main", _ranges(64))
        assert len(report["added"]) == 1, report
        edge = report["added"][0]
        assert edge["cost"] == 1 and edge.get("windows") == [(0, 64, 0, 64)]
        assert ir.python_print(natural) == ir.python_print(
            testing.allocate_memory_addr_dynamic_store(before, "main", [])
        )
        assert testing.allocate_memory_addr_dynamic_store(before, "main", _ranges(64)) is not None
        assert ir.python_print(natural) == ir.python_print(passes.allocate_memory_addr()(before))


@pytest.mark.parametrize(
    "width,cols,metadata,ranges",
    [
        (32, None, True, _ranges(32)),
        (48, None, True, _ranges(48)),
        (64, 0, True, _ranges(64)),
        (64, 16, True, _ranges(64)),
        (64, None, False, _ranges(64)),
        (64, None, True, []),
        (64, None, True, [(4096, 128), (4100, 128)]),
        (64, None, True, [(4096, 32), (8192, 128)]),
        (64, None, True, [(2**64 - 32, 128), (8192, 128)]),
    ],
)
def test_dynamic_store_declines_unproved_window(ascend_backend, width, cols, metadata, ranges):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = _fixture(width, store_cols=cols, metadata=metadata)
        assert testing.recognize_dynamic_store(program, "main", ranges)["added"] == []


def test_independent_vector_fill_is_a_distinct_physical_write(ascend_backend):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = _fixture(vector_fill=True)
        report = testing.recognize_dynamic_store(program, "main", _ranges(64))
        assert report["decisions"].get("added_store_to_vector_fill") == 1, report
        edges = report["added"]
        pairs = {(e["first_interval"], e["second_interval"]) for e in edges}
        assert len(edges) == len(pairs)
        function = next(iter(program.functions.values()))
        legacy = testing.recognize_dsa_reuse_penalties(function)
        assert not pairs.intersection((e["first_interval"], e["second_interval"]) for e in legacy)
