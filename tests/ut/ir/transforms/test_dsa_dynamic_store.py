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


@pytest.mark.parametrize("trips", [1, 2])
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_mat_only_loop_without_vec_facts(trips, planner, ascend_backend):
    # Exercise production allocation directly. Diagnostic access recording
    # would populate the definition index even for this Mat-only loop.
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.AIC)
def main(x: pl.Tensor[[32,16],pl.BF16]):
    for i in pl.range({trips}):
        a = pl.load(x,[i*16,0],[16,16],target_memory=pl.Mem.Mat)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        program = ir.Program([function], "main", function.span)
        result = ir.PassManager(ir.OptimizationStrategy.Default).run_passes(program)
    assert result.get_function("main") is not None


def _program(width, caller, *, store_cols=None, metadata=True, with_scale=False, initial_valid=None):
    store_shape = "cols" if store_cols is None else str(store_cols)
    store_view = f"pl.tile.set_validshape(result, 1, {store_shape})" if metadata else "result"
    tile = f"pl.Tensor[[1, {width}], pl.BF16]"
    scale = ""
    if with_scale:
        scale = """
        scale = pl.tile.full([1, 32], pl.FP32, 2.0)
        scaled = pl.tile.col_expand_mul(fp, scale)"""
    valid_columns = f"{width} - i" if initial_valid is None else f"i + {initial_valid}"
    kernel = f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: {tile}, out: pl.Out[{tile}]):
    for i in pl.range(0, {width}, 32):
        cols = pl.min({valid_columns}, 32)
        src = pl.load(x, [0, i], [1, 32], valid_shape=[1, cols], target_memory=pl.Mem.Vec)
        fp = pl.cast(src, target_type=pl.FP32){scale}
        result = pl.cast({"scaled" if with_scale else "fp"}, target_type=pl.BF16, mode="rint")
        view = {store_view}
        out = pl.store(view, [0, i], out)
"""
    predicate = ", p: pl.Scalar[pl.BOOL]" if caller == "joined_view" else ""
    launch = f"""@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, x: {tile}, out: pl.Out[{tile}]{predicate}):
"""
    if caller.endswith("_view"):
        launch += f"""    storage = pl.create_tensor([{width // 2}, 2], dtype=pl.BF16)
    flat = pl.reshape(storage, [{width}])
    temporary = pl.reshape(flat, [1, {width}])
"""
        if caller == "shared_view":
            launch += f"    alias = pl.reshape(storage, [1, {width}])\n    self.kernel(alias, temporary)\n"
        elif caller == "joined_view":
            launch += """    if p:
        destination = pl.yield_(temporary)
    else:
        destination = pl.yield_(out)
    self.kernel(x, destination)
"""
        else:
            launch += "    self.kernel(x, temporary)\n"
        if caller == "mixed_view":
            launch += "    self.kernel(x, out)\n"
    else:
        launch += f"""    temporary = pl.create_tensor([1, {width}], dtype=pl.BF16)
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
        (64, "fresh_view", None, True, True),
        (64, "shared_view", None, True, False),
        (64, "mixed_view", None, True, False),
        (64, "joined_view", None, True, False),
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


@pytest.mark.parametrize("width", [64, 96])
def test_dynamic_store_finds_later_adjacent_full_visits(ascend_backend, width):
    # At visit 0 only eight BF16 columns are valid. The old whole window
    # cannot be proved for 0 -> 1. Only the longer loop has 1 -> 2, where
    # both the old store and the next load touch full aligned rectangles.
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = _program(width, "fresh", initial_valid=8)
        fn = program.get_function("kernel")
        assert fn is not None
        edges = testing.recognize_dsa_reuse_penalties(fn, program=program)
        assert edges == testing.recognize_dsa_reuse_penalties(fn, reference_enumeration=True, program=program)
        decision = testing.get_dsa_allocation_decision(fn, program=program)
        assert decision["production_edges"] == edges
        dynamic = [p for p in decision["placement"]["penalties"] if p["strict_origin"] == "dynamic_store"]
        assert len(dynamic) == int(width == 96)
        if dynamic:
            assert dynamic[0]["windows"] == [(0, 64, 0, 64)]


@pytest.mark.parametrize("mode", ["alternating", "division", "same_window", "pitched", "fenced"])
def test_dynamic_store_keeps_paired_windows_from_each_visit(ascend_backend, mode):
    # A full-width row is 32B. Moving the store from row 0 to row 2
    # contributes a separate window without pricing the gap between them.
    columns = 32 if mode == "pitched" else 16
    window_rows = 2 if mode == "pitched" else 1
    row = {"same_window": "i * 0", "division": "((i + 1) // 2) * 2"}.get(mode, "(i % 2) * 2")
    fence = "        pl.system.barrier(pipe=pl.PipeType.ALL)\n" if mode == "fenced" else ""
    kernel = f"""\
@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: pl.Tensor[[12, {columns}], pl.FP16], out: pl.Out[pl.Tensor[[6, 16], pl.FP16]],
           scratch: pl.Out[pl.Tensor[[3, 16], pl.FP16]]):
    for i in pl.range(3):
        fill = pl.tile.full([1, 16], dtype=pl.FP16, value=2.0)
        scratch = pl.store(fill, [i, 0], scratch)
        data = pl.load(x, [i * 4, 0], [4, {columns}], target_memory=pl.Mem.Vec)
        result = pl.abs(data)
        row = {row}
        view = pl.tile.slice(result, [{window_rows}, 16], [row, 0])
        out = pl.store(view, [i * 2, 0], out)
{fence}"""
    launch = f"""\
@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, x: pl.Tensor[[12, {columns}], pl.FP16]):
    out = pl.create_tensor([6, 16], dtype=pl.FP16)
    scratch = pl.create_tensor([3, 16], dtype=pl.FP16)
    self.kernel(x, out, scratch)
"""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, fn, decision, edges, _, _ = _store_edges(kernel, launch)
        ids = {
            interval["name"].split("__ssa_v")[0]: idx
            for idx, interval in enumerate(testing.get_dsa_allocation_plan(fn)["intervals"])
        }
        pair = ids["fill"], ids["result"]
        proof = testing.explain_dsa_reuse_penalties(fn, pair[1], pair[0], program=program)
        assert proof["production_edges"] == edges
        penalties = [
            penalty
            for penalty in decision["placement"]["penalties"]
            if (penalty["first_interval"], penalty["second_interval"]) == pair
            and penalty["strict_origin"] == "dynamic_store"
        ]
        if mode in {"pitched", "fenced"}:
            assert not penalties
            return
        (penalty,) = penalties
        outgoing = [0, 64] if mode in {"alternating", "division"} else [0]
        assert penalty["weight"] == 1
        assert penalty["windows"] == [(0, 32, start, start + 32) for start in outgoing]
        assert proof["edge_origin"] == "dynamic_store"
        events = proof["activations"]
        assert [event["window"] for event in events] == [(start, start + 32, 0, 32) for start in outgoing]
        assert [event["window_group"] for event in events] == list(range(len(outgoing)))
        assert all(event["iteration"] == "next_iteration" for event in events)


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
        (5, 128, 16, True, "all_before", True),
        (5, 128, 16, True, "all_after", True),
        (5, 128, 16, True, "all_inside", False),
        (5, 128, 16, True, "many_before", True),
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
    # Crossing the loop backedge never crosses a preceding or following
    # barrier, even when the function exceeds the 32-fence index limit.
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    before = {
        "before": "pl.system.syncall()",
        "all_before": barrier,
        "many_before": "\n    ".join([barrier] * 33),
    }
    inside = {"inside": "pl.system.syncall()", "all_inside": barrier}
    kernel = f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: {src}, d: {denom}, out: pl.Out[{dst}]{scalar}):
    {before.get(mode, "")}
    {"worker = pl.tile.get_block_idx()" if distributed else ""}
    for i in pl.range({bounds}):
        {inside.get(mode, "")}
        data = pl.load(x, [i * 16, 0], [16, 128], target_memory=pl.Mem.Vec)
        divisor = pl.load(d, [i * 16, 0], [16, 1], target_memory=pl.Mem.Vec)
        computed = pl.tile.row_expand_div(data, divisor)
        converted = pl.cast(computed, target_type=pl.BF16, mode="rint")
        window = pl.tile.slice(converted, [{rows}, {cols}], [0, 0])
        flat = pl.tile.reshape(window, [1, {width}])
        out = pl.store(flat, [i, 0], out)
    {barrier if mode == "all_after" else ""}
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
        program, fn, decision, edges, bare, added = _store_edges(kernel, launch)
        assert len(added) == 2 * int(expected), (edges, bare, testing.get_dsa_allocation_plan(fn))
        if mode in ("block", "before", "all_before", "all_after", "many_before"):
            placement = decision["placement"]
            objective = placement["objective"]
            offsets = placement["selected_offsets"]
            assert objective is not None and offsets is not None
            assert objective["reuse_cost"] == 0
            peak = max(offsets[i] + b["size"] for i, b in placement["buffers"].items() if b["pool"] == "Vec")
            assert objective["peak_by_pool"]["Vec"] == peak <= placement["pools"]["Vec"]["capacity"]
        if expected:
            windows = {e["windows"][0] for e in added if "windows" in e}
            assert windows == {(0, n, 0, width * 2) for n in (8192, 64)}
            edge = added[0]
            assert "windows" in edge
            why = testing.explain_dsa_reuse_penalties(
                fn, edge["first_interval"], edge["second_interval"], program=program
            )
            assert why["edge_origin"] == "dynamic_store"
            (event,) = why["activations"]
            assert event["iteration"] == "next_iteration" and event["crossed_loop"] is not None
            assert why["accesses"][event["old_access"]]["op"] == "tile.store"
            assert why["accesses"][event["new_access"]]["op"] == "tile.load"
            assert event["window"] == (0, width * 2, 0, edge["windows"][0][1])
            assert why["production_edges"] == edges


def _store_edges(kernel, launch):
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
    return program, fn, decision, edges, bare, added


@pytest.mark.parametrize(
    "predicate, expected",
    [
        ("lane == 0", True),
        ("(lane == 0) and (lane == 1)", False),
        ("step == 1", True),
        ("step == 4", False),  # At most one iteration per worker.
        ("origin == 64", False),  # No store fits the output at this origin.
        ("(step == 1) and (origin == 0)", True),
        ("(origin == 0) and (step == 1)", True),
        ("(step == 4) and (origin == 0)", False),
        ("(step == 1) and (origin == 64)", False),
    ],
)
def test_distributed_store_with_invariant_origin_and_terminal_arms(ascend_backend, predicate, expected):
    kernel = """@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: pl.Tensor[[64, 96], pl.FP16], out: pl.Out[pl.Tensor[[64, 96], pl.FP16]],
           step: pl.Scalar[pl.INT32], origin: pl.Scalar[pl.INT32]):
    lane = pl.tile.get_subblock_idx()
    if CONDITION:
        worker = pl.tile.get_block_idx()
        for i in pl.range(worker, 4, step):
            row = pl.cast(origin, pl.INDEX) + i * 16
            data = pl.load(x, [i * 16, 0], [16, 96], target_memory=pl.Mem.Vec)
            positive = pl.abs(data)
            result = pl.mul(positive, positive)
            view = pl.tile.slice(result, [9, 96], [1, 0])
            out = pl.store(view, [row, 0], out)
        return out
    else:
        return out
"""
    launch = """@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, x: pl.Tensor[[64, 96], pl.FP16], step: pl.Scalar[pl.INT32], origin: pl.Scalar[pl.INT32]):
    tmp = pl.create_tensor([64, 96], dtype=pl.FP16)
    self.kernel(x, tmp, step, origin)
"""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, fn, _, _, _, added = _store_edges(kernel.replace("CONDITION", predicate), launch)
        # With another statement after the branch these returns are early.
        assert not added

        class TerminalBranches(ir.IRMutator):
            def visit_seq_stmts(self, op):
                # Auto-split functions end in the two subblock arms. Drop
                # the extra implicit return inserted by the DSL at top level.
                assert isinstance(op.stmts[-1], ir.ReturnStmt)
                assert isinstance(op.stmts[-2], ir.IfStmt)
                return ir.SeqStmts(op.stmts[:-1], op.span)

        changed = TerminalBranches().visit_function(fn)
        functions = [changed if f.name == fn.name else f for f in program.functions.values()]
        lowered = ir.Program(functions, program.name, program.span)
        edges = testing.recognize_dsa_reuse_penalties(changed, program=lowered)
        assert edges == testing.recognize_dsa_reuse_penalties(
            changed, reference_enumeration=True, program=lowered
        )
        assert sum("windows" in e for e in edges) == int(expected)
        # A full 16-row refill overlaps a nine-row store starting at row 1.
        assert [window for e in edges if "windows" in e for window in e["windows"]] == (
            [(0, 3072, 192, 1920)] if expected else []
        )


@pytest.mark.parametrize("segments", [(8,), (2, 6), (6, 2), (2, 4, 2), (2, 2, 4)])
def test_terminal_store_window_follows_root_coordinates(ascend_backend, segments):
    # The terminal read matters independently of earlier segment count or width.
    kernel = """@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: pl.Tensor[[64, 96], pl.FP16], out: pl.Out[pl.Tensor[[64, 96], pl.FP16]]):
    for i in pl.range(4):
        data = pl.load(x, [i * 16, 0], [16, 96], target_memory=pl.Mem.Vec)
        positive = pl.abs(data)
        result = pl.mul(positive, positive)
"""
    start = 0
    for j, rows in enumerate(segments):
        kernel += f"""        v{j} = pl.tile.slice(result, [{rows}, 96], [{start}, 0])
        out = pl.store(v{j}, [i * 16 + {start}, 0], out)
"""
        start += rows
    launch = """@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, x: pl.Tensor[[64, 96], pl.FP16]):
    tmp = pl.create_tensor([64, 96], dtype=pl.FP16)
    self.kernel(x, tmp)
"""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program, fn, _, edges, bare, added = _store_edges(kernel, launch)
        assert len(added) == 1, (edges, bare)
        edge = added[0]
        report = testing.explain_dsa_reuse_penalties(
            fn, edge["first_interval"], edge["second_interval"], program=program
        )
        assert report["edge_origin"] == "dynamic_store"
        (event,) = report["activations"]
        row_bytes = 96 * 2
        end = sum(segments) * row_bytes
        assert event["window"] == (end - segments[-1] * row_bytes, end, 0, 16 * row_bytes)


@pytest.mark.parametrize("widths", [(16,), (16, 32, 48), (48, 32, 16)])
@pytest.mark.parametrize("mode", ["distinct", "fence", "alias", "adjacent", "later"])
def test_staged_drain_uses_last_store_regardless_of_segmentation(ascend_backend, widths, mode):
    """Use FP32 payloads and an arbitrary number of output slices."""
    target = "x" if mode == "alias" else "out"
    body = ""
    column = 0
    for j, w in enumerate(widths):
        body += f"""
        p{j}: pl.Ptr = pl.tile.alloc(pl.Mem.Vec,{4 * w})
        v{j}: pl.Tile[[1,{w}],pl.FP32,pl.MemRef(p{j},0,{4 * w}),pl.Mem.Vec] = pl._dump.call(
            "tile.full", [[1,{w}], 1.0], pl.Tile[[1,{w}],pl.FP32,pl.Mem.Vec],
            kwargs={{"dtype":pl.FP32}}, attrs={{"pipeline_membership":"3:0"}})
        s{j} = pl.tile.store(v{j},[i,{column}],{target})"""
        column += w
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if mode == "fence" else ""
    loop_body = f"""        data: pl.Tile[[1,96],pl.FP32,pl.MemRef(src,0,384),pl.Mem.Vec,
                      pl.TileView(valid_shape=[rows,96])] = pl._dump.call(
            "tile.load",[x,[i,0],[1,96],[rows,96]],
            pl.Tile[[1,96],pl.FP32,pl.Mem.Vec,pl.TileView(valid_shape=[rows,96])],
            kwargs={{"target_memory":pl.Mem.Vec}},attrs={{"pipeline_membership":"3:0"}})
{body}
        {fence}"""
    # Both tagged endpoints run twice. Only 0→1 is a staged turnover.
    guard = {"adjacent": "i < 2", "later": "(i == 0) or (i == 2)"}.get(mode)
    if guard:
        loop_body = f"        if {guard}:\n" + indent(loop_body, "    ")
    fn = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(rows: pl.Scalar[pl.INDEX], x: pl.Tensor[[4,96],pl.FP32,pl.MemRef("in",0,1536)],
         out: pl.Tensor[[4,96],pl.FP32,pl.MemRef("out",0,1536)]):
    src: pl.Ptr = pl.tile.alloc(pl.Mem.Vec,384)
    for i in pl.range(4):
{loop_body}
""")
    assert isinstance(fn, ir.Function)
    edges = testing.recognize_dsa_reuse_penalties(fn)
    ids = {item["name"]: i for i, item in enumerate(testing.get_dsa_allocation_plan(fn)["intervals"])}
    found = {(edge["first_interval"], edge["second_interval"]) for edge in edges}
    pair = (ids["data"], ids[f"v{len(widths) - 1}"])
    assert (pair in found) == (mode in ("distinct", "adjacent"))
    if mode == "adjacent":
        proof = testing.explain_dsa_reuse_penalties(fn, *pair)
        assert proof["edge_origin"] == "dynamic_store"
        (event,) = proof["activations"]
        assert event["iteration"] == "next_iteration" and event["crossed_loop"] is not None
    assert edges == testing.recognize_dsa_reuse_penalties(fn, reference_enumeration=True)


@pytest.mark.parametrize(("start", "expect"), [(0, True), (1, True), (2, False), (3, False)])
def test_nested_store_uses_enclosing_visit(ascend_backend, start, expect):
    kernel = f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(self, x: pl.Tensor[[10,96],pl.FP16], out: pl.Out[pl.Tensor[[10,96],pl.FP16]]):
    for group in pl.range({start},3):
        row = group * 4
        height = pl.min(10-row,4)
        for col in pl.range(0,96,32):
            src = pl.load(x,[row,col],[4,32],valid_shape=[height,32],target_memory=pl.Mem.Vec)
            wide = pl.cast(src,target_type=pl.FP32)
            converted = pl.cast(wide,target_type=pl.FP16,mode="rint")
            out = pl.store(converted,[row,col],out)
"""
    launch = """@pl.function(type=pl.FunctionType.Orchestration)
def launch(self, x: pl.Tensor[[10,96],pl.FP16]):
    temporary = pl.create_tensor([10,96], dtype=pl.FP16)
    self.kernel(x,temporary)
"""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        _, _, _, _, _, added = _store_edges(kernel, launch)
        assert bool(added) is expect
