# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import gzip
from pathlib import Path
from textwrap import indent
from typing import TYPE_CHECKING

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, codegen, ir, passes, testing
from pypto.backend import BackendType
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import ir as core_ir
from pypto.tools.dsa_catalogue import inspect_program

if TYPE_CHECKING:
    from pypto.pypto_core.testing import DsaByteRows, DsaOperandAccess, DsaPairExplanation


def _parse_function(source: str) -> ir.Function:
    function = pl.parse(source)
    assert isinstance(function, ir.Function)
    return function


def _plan_with_dsa_rp(program, *, enable_buffer_ir=True):
    with passes.PassContext(
        [], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=enable_buffer_ir
    ):
        initialized = passes.init_mem_ref()(program)
        return passes.allocate_memory_addr()(initialized)


def _run_default_dsa_rp_to_allocation(program, *, enable_buffer_ir, allocate):
    with passes.PassContext(
        [], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=enable_buffer_ir
    ):
        manager = PassManager(OptimizationStrategy.Default)
        stop = manager.pass_names.index("AllocateMemoryAddr") + int(allocate)
        pipeline = passes.PassPipeline()
        for pass_obj in manager.passes[:stop]:
            pipeline.add_pass(pass_obj)
        return pipeline.run(program)


def _edge_set(function, reference_enumeration: bool) -> set[tuple[str, str, int]]:
    return {
        (edge["first_name"], edge["second_name"], edge["cost"])
        for edge in testing.recognize_dsa_reuse_penalties(
            function, reference_enumeration=reference_enumeration
        )
    }


def _explain_pair(program, first, second, *, enable_buffer_ir=False):
    with passes.PassContext(
        [], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=enable_buffer_ir
    ):
        initialized = passes.init_mem_ref()(program)
        if enable_buffer_ir:
            initialized = passes.select_buffer_ir_functions()(initialized)
        initialized = passes.materialize_semantic_aliases()(initialized)
    return _explain_function_pair(next(iter(initialized.functions.values())), first, second)


def _explain_function_pair(function, first, second):
    intervals = testing.get_dsa_allocation_plan(function)["intervals"]
    indices = {item["name"]: index for index, item in enumerate(intervals)}
    ids = (indices[first], indices[second])
    indexed = testing.explain_dsa_reuse_penalties(function, *ids)
    reference = testing.explain_dsa_reuse_penalties(function, *ids, reference_enumeration=True)
    assert indexed["production_edges"] == reference["production_edges"]
    assert indexed["activations"] == reference["activations"]
    assert bool(indexed["activations"]) == (indexed["edge_origin"] != "none")
    assert indexed["production_edges"] == testing.recognize_dsa_reuse_penalties(function)
    assert indexed["legacy_directions"] == reference["legacy_directions"]
    assert indexed["explicit_store_directions"] == reference["explicit_store_directions"]
    assert indexed["operand_role_direction"] == reference["operand_role_direction"]
    assert indexed["directional_proofs"] == reference["directional_proofs"]
    assert indexed["edge_origin"] == reference["edge_origin"]
    return indexed, ids


def _recognized_edges(program) -> set[tuple[str, str, int]]:
    """Inspect recognizer output before placement or solver tie-breaking.

    The compiler enumerates candidate pairs with a lifetime sweep indexed by
    access resource, which visits far fewer pairs than the all-pairs
    specification of the same promotion policy. Every case in this file checks
    that the two agree, so the optimization cannot silently drop a relation.
    """
    initialized = passes.init_mem_ref()(program)
    function = next(iter(initialized.functions.values()))
    edges = _edge_set(function, reference_enumeration=False)
    assert edges == _edge_set(function, reference_enumeration=True), (
        "indexed sweep and all-pairs enumeration disagree"
    )
    return edges


def _recognized_pairs(program) -> set[frozenset[str]]:
    return {frozenset((first, second)) for first, second, _cost in _recognized_edges(program)}


def _find_call(program, op_name: str) -> ir.Call:
    function = next(iter(program.functions.values()))
    calls: list[ir.Call] = []

    class _CallCollector(ir.IRVisitor):
        def visit_call(self, call):  # type: ignore[override]
            if call.op.name == op_name:
                calls.append(call)
            super().visit_call(call)

    _CallCollector().visit_stmt(function.body)
    assert len(calls) == 1
    return calls[0]


def _tile_ranges(program, *, roots_by_name=None) -> dict[str, tuple[int, int]]:
    function = next(iter(program.functions.values()))
    result: dict[str, tuple[int, int]] = {}

    def record(var):
        tile_type = var.type
        if isinstance(tile_type, ir.TileType) and tile_type.memref is not None:
            key = var.name_hint
            if roots_by_name is not None:
                key = tile_type.memref.base_.name_hint
                if (var.name_hint, key) not in roots_by_name:
                    return
            offset = tile_type.memref.byte_offset_
            assert isinstance(offset, ir.ConstInt)
            result[key] = (offset.value, tile_type.memref.size_)

    def visit(stmt):
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                visit(child)
        elif isinstance(stmt, ir.AssignStmt):
            record(stmt.var)
        elif isinstance(stmt, (ir.ForStmt, ir.WhileStmt)):
            visit(stmt.body.stmts)
        elif isinstance(stmt, ir.IfStmt):
            visit(stmt.then_body.stmts)
            if stmt.has_else():
                visit(stmt.else_body.stmts)

    for param in function.params:
        record(param)
    visit(function.body)
    return result


def _overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    first_offset, first_size = first
    second_offset, second_size = second
    return first_offset < second_offset + second_size and second_offset < first_offset + first_size


def test_dsa_rp_recognizes_cross_pipe_war(ascend_backend):
    """A terminal Vector read followed by an inbound-DMA write is penalized."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _consumed = pl.add(prior, prior)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    # `prior` and `_consumed` are the source and result of one add. `prior`'s
    # only maximal access is that add's own read, so overlapping the two is an
    # in-place aliasing question for the operation's contract, not an optional
    # reuse the allocator may price.
    assert _recognized_edges(Before) == {
        ("prior", "next_value", 1),
        ("_consumed", "next_value", 1),
    }
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["prior"], ranges["next_value"])


def test_dsa_rp_recognizes_cross_pipe_waw(ascend_backend):
    """A Vector write followed by an inbound-DMA write is penalized."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _prior = pl.tile.full([64, 64], dtype=pl.FP32, value=0.0)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    assert _recognized_edges(Before) == {("_prior", "next_value", 1)}
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["_prior"], ranges["next_value"])


def test_dsa_rp_does_not_penalize_same_pipe_handoff(ascend_backend):
    """Two Vector writes remain free to share one lifetime-compatible slot."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _prior = pl.tile.full([64, 64], dtype=pl.FP32, value=0.0)
            next_value = pl.tile.full([64, 64], dtype=pl.FP32, value=1.0)
            return pl.store(next_value, [0, 0], output)

    assert _recognized_edges(Before) == set()
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert ranges["_prior"] == ranges["next_value"]


def test_dsa_rp_preserves_not_inplace_safe_semantic_separation():
    """Correctness separations remain hard even at a read-before-write boundary."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[32, 32], pl.FP32],
            output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            source = pl.load(input_a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            result = pl.recip(source)
            return pl.store(result, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["source"], ranges["result"])
    explanation, _ = _explain_pair(Before, "source", "result")
    assert explanation["pair_gate"] == "hard_separation"
    assert "semantic_no_alias" in explanation["separations"]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_dsa_rp_narrowing_cast_respects_target_alias_contract(ascend_backend, enable_buffer_ir):
    """Permit A5 Tile narrowing without weakening A2/A3 or Buffer separation.

    The FP32 input plus BF16 result exceed the A2A3 Vec capacity when disjoint,
    so A2/A3 must reject this shape rather than silently alias an unread tail.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[128, 256], pl.FP32],
            output: pl.Tensor[[128, 256], pl.BF16],
        ) -> pl.Tensor[[128, 256], pl.BF16]:
            source = pl.load(input_a, [0, 0], [128, 256], target_memory=pl.Mem.Vec)
            result = pl.cast(source, target_type=pl.BF16)
            return pl.store(result, [0, 0], output)

    if ascend_backend == BackendType.Ascend910:
        with pytest.raises(ValueError, match=r"Vec buffer usage \(196608 bytes\) exceeds platform limit"):
            _plan_with_dsa_rp(Before, enable_buffer_ir=enable_buffer_ir)
        return

    ranges = _tile_ranges(_plan_with_dsa_rp(Before, enable_buffer_ir=enable_buffer_ir))
    if enable_buffer_ir:
        assert not _overlap(ranges["source"], ranges["result"])
    else:
        assert ranges["source"][0] == ranges["result"][0]
    assert ranges["result"][1] < ranges["source"][1]


@pytest.mark.parametrize(
    "first_row,second_row,may_alias",
    [(0, 0, True), (16, 16, False), (0, 16, False)],
    ids=["base-aligned", "shifted", "same-root-mixed-offsets"],
)
@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_dsa_rp_inplace_reuse_respects_operand_view_starts(
    ascend_backend, first_row, second_row, may_alias, enable_buffer_ir
):
    """Equal allocation bases do not make shifted views exact in-place operands."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            source_tensor: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Tensor[[48, 64], pl.FP32],
        ) -> pl.Tensor[[48, 64], pl.FP32]:
            source = pl.load(source_tensor, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            first = pl.tile.slice(source, [48, 64], [first_row, 0])
            second = pl.tile.slice(source, [48, 64], [second_row, 0])
            result = pl.add(first, second)
            return pl.store(result, [0, 0], output)

    # Buffer lowering guards the whole parent of every window, even at offset
    # zero: packed output geometry need not match the inherited input pitch.
    # Tile IR retains its established base-aligned in-place opportunity.
    may_alias = may_alias and not enable_buffer_ir
    with passes.PassContext(
        [], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=enable_buffer_ir
    ):
        initialized = passes.init_mem_ref()(Before)
        plan = testing.get_dsa_allocation_plan(next(iter(initialized.functions.values())))
        placed = passes.allocate_memory_addr()(initialized)
    assert bool(plan["same_base_or_disjoint"]) == may_alias
    ranges = _tile_ranges(placed)
    if may_alias:
        assert ranges["source"][0] == ranges["result"][0]
    else:
        assert not _overlap(ranges["source"], ranges["result"])


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize(
    "variant",
    ["owner", "chain", "dynamic", "live", "sibling", "prefix", "shifted", "int8_aligned", "int8_unaligned"],
)
def test_fillpad_exact_alias_scope(ascend_backend, planner, variant):
    """Only final-use, physically identical descriptors can use the native in-place form."""
    window = variant in ("prefix", "shifted")
    int8 = variant.startswith("int8_")
    result_cols = 64 if variant == "int8_aligned" else 48
    cols = 96 if window else result_cols
    dtype = "pl.INT8" if int8 else "pl.FP16" if variant in ("chain", "prefix", "shifted") else "pl.FP32"
    offset = 16 if variant == "shifted" else 0
    base = f"pl.tile.slice(source, [7,48], [0,{offset}])" if window else "pl.tile.set_validshape(source,7,47)"
    extent = "width" if variant == "dynamic" else "43"
    operand = "source" if variant == "owner" else "valid"
    live = variant in ("live", "sibling")
    later = "source" if variant == "live" else "view"
    program = pl.parse_program(f"""
@pl.program
class Case:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[7,{cols}],{dtype}], width: pl.Scalar[pl.INDEX],
             out: pl.Tensor[[7,{result_cols}],{dtype}]) -> pl.Tensor[[7,{result_cols}],{dtype}]:
        source = pl.load(a,[0,0],[7,{cols}],target_memory=pl.Mem.Vec)
        view = {base}
        valid = pl.tile.set_validshape(view,7,{extent})
        result = pl.tile.fillpad({operand},pad_value=pl.PadValue.min)
        {"final = pl.add(result," + later + ")" if live else ""}
        return pl.store({"final" if live else "result"},[0,0],out)
""")
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        initialized = passes.init_mem_ref()(program)
        function = initialized.get_function("main")
        assert function is not None
        plan = testing.get_dsa_allocation_plan(function)
        if planner == passes.MemoryPlanner.PYPTO:
            initialized = passes.memory_reuse()(passes.materialize_semantic_aliases()(initialized))
        ranges = _tile_ranges(passes.allocate_memory_addr()(initialized))
    # Both INT8 variants use a dense owner. Only 64 bytes per row is an
    # integral number of the native 32-byte blocks.
    exact = ascend_backend == BackendType.Ascend910 and not (window or live or variant == "int8_unaligned")
    assert any(set(pair) == {"source", "result"} for pair in plan["same_base_or_disjoint"]) == exact
    if live or (planner == passes.MemoryPlanner.DSA_RP and not exact):
        assert not _overlap(ranges["source"], ranges["result"])
    elif exact:
        assert ranges["source"] == ranges["result"]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("control", ["branch", "loop"])
def test_fillpad_declines_live_owner_through_control_flow(ascend_backend, planner, control):
    if control == "branch":
        fill = """if flag:
    selected = pl.yield_(source)
else:
    second = pl.tile.set_validshape(source, 7, 48)
    selected = pl.yield_(second)
view = pl.tile.set_validshape(selected, 7, 43)
result = pl.tile.fillpad(view, pad_value=pl.PadValue.min)
pl.store(result, [0,0], out)"""
    else:
        fill = """for i, (running,) in pl.range(2, init_values=(source,)):
    view = pl.tile.set_validshape(running, 7, 43)
    result = pl.tile.fillpad(view, pad_value=pl.PadValue.min)
    pl.store(result, [0,0], out)
    carried = pl.yield_(running)"""
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(x: pl.Tensor[[7,48],pl.FP32], out: pl.Out[pl.Tensor[[14,48],pl.FP32]], flag: pl.Scalar[pl.BOOL]):
    source = pl.load(x, [0,0], [7,48], target_memory=pl.Mem.Vec)
{indent(fill, "    ")}
    return pl.store(source, [7,0], out)
""")
    program = ir.Program([function], "main", function.span)
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        initialized = passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))
        if planner == passes.MemoryPlanner.PYPTO:
            initialized = passes.memory_reuse()(initialized)
        ranges = _tile_ranges(passes.allocate_memory_addr()(initialized))
    # The source survives the fillpad even when its operand comes through a
    # branch result or a loop carry. The output cannot reuse the source range.
    assert not _overlap(ranges["source"], ranges["result"])


def test_row_expand_add_matrix_reuse_under_capacity_pressure(ascend_backend):
    """Two 96-KiB matrix buffers would exceed the 184-KiB A2/A3 Vec capacity."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            a: pl.Tensor[[96, 256], pl.FP32],
            b: pl.Tensor[[96, 1], pl.FP32],
            out: pl.Tensor[[96, 256], pl.FP32],
        ) -> pl.Tensor[[96, 256], pl.FP32]:
            matrix = pl.load(a, [0, 0], [96, 256], target_memory=pl.Mem.Vec)
            column = pl.load(b, [0, 0], [96, 1], target_memory=pl.Mem.Vec)
            result = pl.row_expand_add(matrix, column)
            return pl.store(result, [0, 0], out)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before, enable_buffer_ir=False))
    assert ranges["matrix"] == ranges["result"]
    assert not _overlap(ranges["column"], ranges["result"])


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "variant", ["dense", "validity", "fp16", "scratch", "packed", "later_read", "origin_window", "shifted"]
)
def test_row_expand_add_exact_alias_scope(ascend_backend, variant):
    """Matrix overwrite requires a final read of native, matching matrix storage."""
    dtype = "pl.FP16" if variant == "fp16" else "pl.FP32"
    cols = 8 if variant == "packed" else 1
    matrix = "matrix = pl.tile.set_validshape(source, 64, 64)" if variant == "validity" else ""
    if variant in ("origin_window", "shifted"):
        offset = 0 if variant == "origin_window" else 8
        matrix = f"matrix = pl.tile.slice(source, [64, 64], [0, {offset}])"
    src_cols = 128 if variant in ("origin_window", "shifted") else 64
    scratch = "scratch = pl.load(a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)"
    operand = "matrix" if matrix else "source"
    operands = f"{operand}, column" + (", scratch" if variant == "scratch" else "")
    tail = "final = pl.add(result, source)" if variant == "later_read" else ""
    output = "final" if tail else "result"
    program = pl.parse_program(f"""
@pl.program
class Case:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[64, {src_cols}], {dtype}], b: pl.Tensor[[64, {cols}], {dtype}],
             out: pl.Tensor[[64, 64], {dtype}]) -> pl.Tensor[[64, 64], {dtype}]:
        source = pl.load(a, [0, 0], [64, {src_cols}], target_memory=pl.Mem.Vec)
        {matrix}
        column = pl.load(b, [0, 0], [64, {cols}], target_memory=pl.Mem.Vec)
        {scratch if variant == "scratch" else ""}
        result = pl.row_expand_add({operands})
        {tail}
        return pl.store({output}, [0, 0], out)
""")
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        initialized = passes.init_mem_ref()(program)
        function = initialized.get_function("main")
        assert function is not None
        plan = testing.get_dsa_allocation_plan(function)
        ranges = _tile_ranges(passes.allocate_memory_addr()(initialized))
    reusable = {name for pair in plan["same_base_or_disjoint"] if "result" in pair for name in pair}
    expected = ascend_backend == BackendType.Ascend910 and variant in ("dense", "validity")
    assert bool(reusable & {"source", "matrix"}) == expected
    assert not _overlap(ranges["column"], ranges["result"])
    if variant == "scratch":
        assert not _overlap(ranges["scratch"], ranges["result"])
    if not expected:
        assert not _overlap(ranges["source"], ranges["result"])


def test_dsa_rp_select_reuses_value_storage_under_capacity_pressure(ascend_backend):
    """A missing TSEL access contract must not add a sixth 32-KiB live tile."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[8, 1024], pl.FP32],
            input_b: pl.Tensor[[8, 1024], pl.FP32],
            output: pl.Tensor[[8, 1024], pl.FP32],
        ) -> pl.Tensor[[8, 1024], pl.FP32]:
            keep_a = pl.load(input_a, [0, 0], [8, 1024], target_memory=pl.Mem.Vec)
            keep_b = pl.load(input_a, [0, 0], [8, 1024], target_memory=pl.Mem.Vec)
            keep_c = pl.load(input_a, [0, 0], [8, 1024], target_memory=pl.Mem.Vec)
            left = pl.load(input_a, [0, 0], [8, 1024], target_memory=pl.Mem.Vec)
            right = pl.load(input_b, [0, 0], [8, 1024], target_memory=pl.Mem.Vec)
            mask = pl.tile.cmp(left, right, cmp_type=0)
            scratch = pl.tile.create([1, 16], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
            selected = pl.tile.sel(mask, left, right, scratch)
            result_a = pl.add(selected, keep_a)
            result_b = pl.add(result_a, keep_b)
            result = pl.add(result_b, keep_c)
            return pl.store(result, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert ranges["selected"][0] in (ranges["left"][0], ranges["right"][0])
    for forbidden in ("mask", "scratch"):
        assert not _overlap(ranges["selected"], ranges[forbidden])


def test_dsa_rp_select_written_workspace_keeps_prior_storage_separate(ascend_backend):
    """TSEL writes tmp independently of its SSA result, including in a loop."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[8, 64], pl.FP32],
            input_b: pl.Tensor[[8, 64], pl.FP32],
            output: pl.Tensor[[8, 64], pl.FP32],
        ) -> pl.Tensor[[8, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [8, 64], target_memory=pl.Mem.Vec)
            saved = pl.store(prior, [0, 0], output)
            for _ in pl.range(2):
                left = pl.load(input_a, [0, 0], [8, 64], target_memory=pl.Mem.Vec)
                right = pl.load(input_b, [0, 0], [8, 64], target_memory=pl.Mem.Vec)
                mask = pl.tile.cmp(left, right, cmp_type=0)
                scratch = pl.tile.create([1, 16], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
                selected = pl.tile.sel(mask, left, right, scratch)
                _loop_saved = pl.store(selected, [0, 0], saved)
            return saved

    initialized = passes.init_mem_ref()(Before)
    plan = testing.get_dsa_allocation_plan(next(iter(initialized.functions.values())))
    assert any(
        {first, second} == {"prior", "scratch"} and "target_hazard" in reasons
        for first, second, reasons in plan["separations"]
    )
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["prior"], ranges["scratch"])


def test_dsa_rp_preserves_tile_move_semantic_separation():
    """tile.move source and destination remain physically disjoint."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[32, 32], pl.FP32],
            output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            source = pl.load(input_a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            moved = pl.tile.move(source, target_memory=pl.Mem.Vec)
            return pl.store(moved, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["source"], ranges["moved"])


def test_dsa_rp_preserves_tuple_result_not_inplace_safe_separation():
    """Every physical result of a tuple op inherits its semantic no-alias inputs."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            source_tensor: pl.Tensor[[16, 64], pl.INT32],
            kvalue: pl.Scalar[pl.INT32],
            output: pl.Out[pl.Tensor[[16, 8], pl.INT32]],
        ) -> pl.Tensor[[16, 8], pl.INT32]:
            source = pl.load(source_tensor, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
            temporary = pl.tile.create([16, 64], pl.UINT8, target_memory=pl.Mem.Vec)
            destination, count = pl.tile.gather_compare(
                source,
                kvalue,
                temporary,
                cmp_mode="eq",
                out_cols=8,
            )
            _count_copy = pl.add(count, count)
            return pl.store(destination, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    for result in ("destination", "count"):
        for forbidden_input in ("source", "temporary"):
            assert not _overlap(ranges[result], ranges[forbidden_input])


def test_dsa_rp_does_not_promote_partial_handoff_endpoint(ascend_backend):
    """A consumer of only half an allocation does not create a whole-buffer edge."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            upper = prior[0:32, 0:64]
            _consumed = pl.add(upper, upper)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    assert frozenset(("prior", "next_value")) not in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["prior"], ranges["next_value"])


def test_dsa_rp_vec_to_vec_tile_move_uses_vector_resource(ascend_backend):
    """A materialized Vec-to-Vec move is a Vector access, not an unknown op."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[32, 32], pl.FP32],
            input_b: pl.Tensor[[32, 32], pl.FP32],
            output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            _moved = pl.tile.move(prior, target_memory=pl.Mem.Vec)
            next_value = pl.load(input_b, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    assert frozenset(("_moved", "next_value")) in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["_moved"], ranges["next_value"])


def test_dsa_rp_acc_to_acc_tile_move_uses_vector_resource(ascend_backend):
    """PTOAS executes a materialized same-L0 tmov on the Vector pipe."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            lhs_input: pl.Tensor[[16, 64], pl.BF16],
            rhs_input: pl.Tensor[[64, 64], pl.BF16],
            output: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ) -> pl.Tensor[[16, 64], pl.FP32]:
            lhs_l1 = pl.load(lhs_input, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            lhs_l0 = pl.tile.move(lhs_l1, target_memory=pl.Mem.Left)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            prior = pl.matmul(lhs_l0, rhs_l0)
            _moved: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.move(prior, target_memory=pl.Mem.Acc)
            next_value = pl.matmul(lhs_l0, rhs_l0)
            return pl.store(next_value, [0, 0], output)

    assert frozenset(("_moved", "next_value")) in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["_moved"], ranges["next_value"])


def test_dsa_rp_same_address_tile_move_remains_execution_access(ascend_backend):
    """A same-address tile.move is functional, never NoAccess."""
    span = ir.Span.unknown()
    shared_base = ir.Var("shared", ir.PtrType(), span)
    next_base = ir.Var("next", ir.PtrType(), span)
    input_a_base = ir.Var("input_a_base", ir.PtrType(), span)
    input_b_base = ir.Var("input_b_base", ir.PtrType(), span)

    input_a = ir.Var(
        "input_a",
        ir.TensorType([32, 32], DataType.FP32, ir.MemRef(input_a_base, 0, 4096, span)),
        span,
    )
    input_b = ir.Var(
        "input_b",
        ir.TensorType([32, 32], DataType.FP32, ir.MemRef(input_b_base, 0, 4096, span)),
        span,
    )
    source_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(shared_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    moved_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(shared_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    next_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(next_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    source = ir.Var("source", source_type, span)
    moved = ir.Var("moved", moved_type, span)
    next_value = ir.Var("next_value", next_type, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(source, ir.Call(ir.Op("tile.load"), [input_a], source_type, span), span),
            ir.AssignStmt(
                moved,
                ir.Call(
                    ir.Op("tile.move"),
                    [source],
                    {"target_memory": ir.MemorySpace.Vec},
                    moved_type,
                    span,
                ),
                span,
            ),
            ir.AssignStmt(next_value, ir.Call(ir.Op("tile.load"), [input_b], next_type, span), span),
            ir.ReturnStmt(span),
        ],
        span,
    )
    function = ir.Function("main", [input_a, input_b], [], body, span, type=ir.FunctionType.InCore)

    edges = {
        (edge["first_name"], edge["second_name"], edge["cost"])
        for edge in testing.recognize_dsa_reuse_penalties(function)
    }
    assert edges == {("source", "next_value", 1)}


def test_dsa_rp_same_base_different_offset_tile_move_is_not_elided():
    """Subview offsets differ, so the move remains an execution access."""
    span = ir.Span.unknown()
    shared_base = ir.Var("shared", ir.PtrType(), span)
    next_base = ir.Var("next", ir.PtrType(), span)
    input_base = ir.Var("input_base", ir.PtrType(), span)

    input_var = ir.Var(
        "input",
        ir.TensorType([32, 32], DataType.FP32, ir.MemRef(input_base, 0, 4096, span)),
        span,
    )
    source_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(shared_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    moved_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(shared_base, 32, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    next_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(next_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    source = ir.Var("source", source_type, span)
    moved = ir.Var("moved", moved_type, span)
    next_value = ir.Var("next_value", next_type, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(source, ir.Call(ir.Op("tile.load"), [input_var], source_type, span), span),
            ir.AssignStmt(
                moved,
                ir.Call(
                    ir.Op("tile.move"),
                    [source],
                    {"target_memory": ir.MemorySpace.Vec},
                    moved_type,
                    span,
                ),
                span,
            ),
            ir.AssignStmt(next_value, ir.Call(ir.Op("tile.full"), [], next_type, span), span),
            ir.ReturnStmt(span),
        ],
        span,
    )
    program = ir.Program(
        [ir.Function("main", [input_var], [], body, span, type=ir.FunctionType.InCore)],
        "same_base_different_offset",
        span,
    )

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
        allocated = passes.allocate_memory_addr()(program)
    ranges = _tile_ranges(allocated)

    assert ranges["source"][0] != ranges["moved"][0]
    assert _overlap(ranges["source"], ranges["next_value"])


def test_dsa_rp_tile_create_is_not_an_execution_write():
    """A storage declaration alone does not create a WAW penalty."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _declaration = pl.tile.create([64, 64], pl.FP32, target_memory=pl.Mem.Vec)
            actual = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(actual, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert ranges["_declaration"] == ranges["actual"]


def test_dsa_rp_tile_assemble_is_an_execution_write():
    """A whole-allocation assemble write is visible to hazard recognition."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            source_input: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            target = pl.tile.create([64, 64], pl.FP32, target_memory=pl.Mem.Vec)
            source = pl.load(source_input, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _assembled = pl.tile.assemble(target, source, [0, 0])
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["_assembled"], ranges["next_value"])


def test_dsa_rp_partial_assemble_poisons_touched_allocations():
    """A subrange assemble stays Unknown and cannot produce a whole-buffer edge."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            target_input: pl.Tensor[[64, 64], pl.FP32],
            source_input: pl.Tensor[[32, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            target = pl.load(target_input, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            source = pl.load(source_input, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
            _assembled = pl.tile.assemble(target, source, [0, 0])
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["_assembled"], ranges["next_value"])


def test_dsa_rp_unknown_tuple_operation_poisons_all_results():
    """Unknown tuple operations conservatively poison every physical result."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            source_tensor: pl.Tensor[[16, 64], pl.INT32],
            next_destination_tensor: pl.Tensor[[16, 8], pl.INT32],
            next_count_tensor: pl.Tensor[[1, 16], pl.INT32],
            kvalue: pl.Scalar[pl.INT32],
            output: pl.Out[pl.Tensor[[16, 8], pl.INT32]],
        ) -> pl.Tensor[[16, 8], pl.INT32]:
            source = pl.load(source_tensor, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
            temporary = pl.tile.create([16, 64], pl.UINT8, target_memory=pl.Mem.Vec)
            destination, _count = pl.tile.gather_compare(
                source,
                kvalue,
                temporary,
                cmp_mode="eq",
                out_cols=8,
            )
            _next_count = pl.load(next_count_tensor, [0, 0], [1, 16], target_memory=pl.Mem.Vec)
            next_destination = pl.load(next_destination_tensor, [0, 0], [16, 8], target_memory=pl.Mem.Vec)
            return pl.store(next_destination, [0, 0], output)

    recognized = _recognized_pairs(Before)
    assert frozenset(("destination", "next_destination")) not in recognized
    assert frozenset(("_count", "_next_count")) not in recognized


def test_dsa_rp_unknown_mutating_operand_stays_unpenalized():
    """A destination-passing write remains Unknown until its effects are modeled."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            value: pl.Scalar[pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _written = pl.tile.write(prior, [0, 0], value)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["prior"], ranges["next_value"])


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_dsa_rp_extract_into_unknown_access_poisons_source(ascend_backend):
    """An explicit L0 write must not masquerade as a modeled terminal L1 read."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            input_a: pl.Tensor[[16, 16], pl.BF16],
            input_b: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            left = pl.tile.create([16, 16], pl.BF16, target_memory=pl.Mem.Left)
            prior_l0 = pl.tile.extract_into(left, prior, 0, 0)
            _later = pl.load(input_b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            return pl.store(pl.matmul(prior_l0, rhs_l0), [0, 0], output)

    assert testing.get_execution_memory_access_evidence("tile.extract_into") == "unknown"
    # Unlike test_dsa_rp_recognizes_l1_to_l0_route's functional tile.move,
    # this caller-owned destination write has no exact endpoint evidence.
    assert frozenset(("prior", "_later")) not in _recognized_pairs(Before)


def test_dsa_rp_scalar_subrange_read_stays_unpenalized():
    """A scalar tile.read does not masquerade as a whole-allocation terminal read."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _scalar = pl.tile.read(prior, [0, 0])
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["prior"], ranges["next_value"])


def test_dsa_rp_recognizes_nested_cross_pipe_handoff(ascend_backend):
    """Nested loop accesses participate in distance-zero recognition."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            for _i in pl.range(1):
                prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
                _consumed = pl.add(prior, prior)
                _next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            result = pl.tile.full([64, 64], dtype=pl.FP32, value=2.0)
            return pl.store(result, [0, 0], output)

    assert frozenset(("prior", "_next_value")) in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["prior"], ranges["_next_value"])


def test_dsa_rp_recognizes_true_distance_one_handoff():
    """A later outbound read can gate an earlier Vector write next iteration."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            scratch: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            for _i in pl.range(2):
                _first = pl.tile.full([64, 64], dtype=pl.FP32, value=0.0)
                second = pl.tile.full([64, 64], dtype=pl.FP32, value=1.0)
                _stored = pl.store(second, [0, 0], scratch)
            result = pl.tile.full([64, 64], dtype=pl.FP32, value=2.0)
            return pl.store(result, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["_first"], ranges["second"])


def test_dsa_rp_rejects_mutually_exclusive_branch_handoff():
    """Opposite branches are not a realizable distance-zero handoff."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            condition: pl.Scalar[pl.INT64],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            if condition < 1:
                branch_prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
                _branch_consumed = pl.add(branch_prior, branch_prior)
            else:
                _branch_next = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            result = pl.tile.full([64, 64], dtype=pl.FP32, value=2.0)
            return pl.store(result, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["branch_prior"], ranges["_branch_next"])
    explanation, _ = _explain_pair(Before, "branch_prior", "_branch_next")
    forward = explanation["legacy_directions"][0]
    assert forward["reason"] == "no_handoff"
    assert any(witness["reason"] == "mutually_exclusive" for witness in forward["witnesses"])


def test_dsa_rp_keeps_logically_ordered_cross_pipe_handoff():
    """SSA reachability does not prove completion order across pipes."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            scratch: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            updated = pl.store(prior, [0, 0], scratch)
            next_value = pl.load(updated, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["prior"], ranges["next_value"])
    explanation, ids = _explain_pair(Before, "prior", "next_value")
    assert explanation["edge_origin"] == "legacy"
    forward = explanation["legacy_directions"][0]
    assert (forward["old_interval"], forward["new_interval"], forward["loop_carried"]) == (*ids, False)
    (witness,) = explanation["gm_dependencies"]
    assert witness["value_dependency"] == "proved_same_gm_raw"
    assert witness["completion"] == "unknown_async_release"
    assert witness["indexed_order"] == "ordered_in_index"
    assert explanation["accesses"][witness["old_access"]]["issue_pipe"] == "MTE3"
    assert explanation["accesses"][witness["new_access"]]["issue_pipe"] == "MTE2"


def test_dsa_rp_remote_store_source_release_remains_unknown(ascend_backend):
    # A separate local GM store/reload orders that GM value, but says nothing
    # about completion of the remote transfer's on-chip source operand.
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            src: pl.Tensor[[16, 16], pl.FP32],
            other: pl.Tensor[[16, 16], pl.FP32],
            scratch: pl.Tensor[[16, 16], pl.FP32],
            remote: pld.DistributedTensor[[16, 16], pl.FP32],
            peer: pl.Scalar[pl.INT32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            prior = pl.load(src, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            pld.tile.remote_store(prior, target=remote, peer=peer, offsets=[0, 0])
            independent = pl.load(other, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            updated = pl.store(independent, [0, 0], scratch)
            next_value = pl.load(updated, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    explanation, (old, new) = _explain_pair(Before, "prior", "next_value")
    (remote_access,) = [
        access
        for access in explanation["accesses"]
        if access["op"] == "pld.tile.remote_store" and access["interval"] == old
    ]
    assert remote_access["local_source_completion"] == "unknown_remote_release"
    assert remote_access["footprint"] == "unknown"
    assert all(
        {edge["first_interval"], edge["second_interval"]} != {old, new}
        for edge in explanation["production_edges"]
    )


@pytest.mark.parametrize(
    ("store_shape", "atomic", "dtype", "pitched", "expected"),
    [
        ("[1, 2, 1, 512]", 0, "BF16", False, "proved_whole_contiguous_nd_store"),
        ("[1, 2, 1, 512]", 1, "BF16", False, "atomic_store"),
        ("[1, 2, 1, 256]", 0, "BF16", False, "partition_shape_mismatch"),
        ("[1, 2, 1, 512]", 0, "FP4E2M1X2", False, "packed_or_mismatched_dtype"),
        ("[1, 2, 1, 64]", 0, "BF16", True, "unproved_dense_vec_provenance"),
    ],
)
def test_dsa_rp_explains_explicit_nd_store(ascend_backend, store_shape, atomic, dtype, pitched, expected):
    """A rank-N partition reads the full dense Tile root only if the shapes agree."""
    if dtype == "FP4E2M1X2":
        # Packed Tile types cannot be reshaped. Use a directly loaded tile.
        load_shape, view_definition, store_source = "[2, 512]", "", "prior"
    else:
        load_shape, store_source = "[8, 128]", "source_view"
        source_view = "prior[0:2, 0:64]" if pitched else "pl.tile.reshape(reshaped, [2, 512])"
        view_definition = f"reshaped = pl.tile.reshape(prior, [2, 512])\n        source_view = {source_view}"
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[8, 512], pl.{dtype}], dst: pl.Out[pl.Tensor[[1, 2, 1, 512], pl.{dtype}]],
             other: pl.Tensor[[8, 16], pl.BF16],
             output: pl.Out[pl.Tensor[[8, 16], pl.BF16]]) -> pl.Tensor[[8, 16], pl.BF16]:
        prior = pl.load(src, [0, 0], {load_shape}, target_memory=pl.Mem.Vec)
        {view_definition}
        updated: pl.Tensor[[1, 2, 1, 512], pl.{dtype}] = pl._dump.call(
            "tile.store", [{store_source}, [0, 0, 0, 0], dst, {store_shape}],
            pl.Tensor[[1, 2, 1, 512], pl.{dtype}], kwargs={{"atomic": {atomic}}})
        next_value = pl.load(other, [0, 0], [8, 16], target_memory=pl.Mem.Vec)
        return pl.store(next_value, [0, 0], output)
""")
    explanation, (old, new) = _explain_pair(program, "prior", "next_value", enable_buffer_ir=True)
    assert not explanation["buffer_ir_selected"]
    assert explanation["pair_gate"] == "eligible"
    (store,) = [a for a in explanation["accesses"] if a["op"] == "tile.store" and a["interval"] == old]
    assert (store["position"], store["index"], store["view"]) == ("argument", 0, store_source)
    physical = store["physical_footprint"]
    assert physical is not None and physical["reason"] == "unsupported_store_signature"
    assert physical["must"] is None and physical["may"] is None
    if pitched:
        assert (store["shape"], store["row_pitch_bytes"]) == ([2, 64], 256)
    assert store["store_proof"] == expected
    assert store["legacy_reason"] == "unclassified_access"
    forward = explanation["explicit_store_directions"][0]
    assert (forward["old_interval"], forward["new_interval"]) == (old, new)
    if expected != "proved_whole_contiguous_nd_store":
        assert explanation["production_edges"] == []
        assert explanation["edge_origin"] == "none"
        assert not explanation["visited_by_enumerator"]
        assert explanation["enumeration_reason"] == "incomplete_accesses"
        assert store["footprint"] == "unknown"
        assert forward["reason"] == "incomplete_old_accesses"
        return
    assert (store["shape"], store["valid_shape"], store["row_pitch_bytes"]) == ([2, 512], [2, 512], 1024)
    assert _recognized_edges(program) == {("prior", "next_value", 1)}
    assert explanation["edge_origin"] == "explicit_nd_store"
    ranges = _tile_ranges(_plan_with_dsa_rp(program, enable_buffer_ir=False))
    assert not _overlap(ranges["prior"], ranges["next_value"])
    assert (store["footprint"], store["byte_offset"], store["byte_size"]) == ("exact", 0, 2048)
    (witness,) = forward["witnesses"]
    assert witness["explicit_store_rule"] == "qualified"
    assert witness["value_dependency"] == "unknown_gm_alias"
    assert witness["local_intersection"] == "proved_at_equal_bases"
    reload = explanation["accesses"][witness["new_access"]]
    assert (reload["op"], reload["issue_pipe"], reload["byte_size"]) == ("tile.load", "MTE2", 256)
    assert reload["first_write_coverage"] == "proved"


@pytest.mark.parametrize(
    ("source", "expected"),
    [("updated", "placement_independent_store_reload"), ("original_view", "shared_gm_storage")],
)
def test_dsa_rp_excludes_explicit_store_reload_from_new_rule(ascend_backend, source, expected):
    """A reload can use the same GM bytes even if it bypasses the store's result."""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[2, 512], pl.BF16], scratch: pl.InOut[pl.Tensor[[1, 2, 1, 512], pl.BF16]],
             output: pl.Out[pl.Tensor[[2, 512], pl.BF16]]) -> pl.Tensor[[2, 512], pl.BF16]:
        original_view = pl.tensor.view(scratch, [1, 2, 1, 512])
        prior = pl.load(src, [0, 0], [2, 512], target_memory=pl.Mem.Vec)
        updated: pl.Tensor[[1, 2, 1, 512], pl.BF16] = pl._dump.call(
            "tile.store", [prior, [0, 0, 0, 0], scratch, [1, 2, 1, 512]], pl.Tensor[[1, 2, 1, 512], pl.BF16])
        next_value: pl.Tile[[2, 512], pl.BF16, pl.Mem.Vec] = pl._dump.call(
            "tile.load", [{source}, [0, 0, 0, 0], [1, 2, 1, 512], [1, 2, 1, 512]],
            pl.Tile[[2, 512], pl.BF16, pl.Mem.Vec], kwargs={{"target_memory": pl.Mem.Vec}})
        return pl.store(next_value, [0, 0], output)
""")
    explanation, _ = _explain_pair(program, "prior", "next_value")
    assert explanation["edge_origin"] == "none"
    assert explanation["production_edges"] == []
    forward = explanation["explicit_store_directions"][0]
    assert forward["reason"] == "no_qualified_handoff"
    (witness,) = forward["witnesses"]
    assert witness["explicit_store_rule"] == expected
    assert witness["value_dependency"] == (
        "proved_same_gm_raw" if source == "updated" else "proved_shared_gm_storage_unknown_window"
    )
    assert witness["completion"] == "unknown_async_release"
    ranges = _tile_ranges(_plan_with_dsa_rp(program, enable_buffer_ir=False))
    assert _overlap(ranges["prior"], ranges["next_value"])


@pytest.mark.parametrize("guarded", [False, True])
def test_dsa_rp_explicit_store_control_scope(ascend_backend, guarded):
    """The additional price requires a same-context forward witness."""
    load_old = "prior = pl.load(src, [0, 0], [2, 512], target_memory=pl.Mem.Vec)"
    store_old = (
        "updated: pl.Tensor[[1, 2, 1, 512], pl.BF16] = pl._dump.call("
        '"tile.store", [prior, [0, 0, 0, 0], dst, [1, 2, 1, 512]], pl.Tensor[[1, 2, 1, 512], pl.BF16])'
    )
    load_new = "next_value = pl.load(src, [0, 0], [2, 512], target_memory=pl.Mem.Vec)"
    consume_new = "result = pl.store(next_value, [0, 0], output)"
    if guarded:
        statements = [load_old, "if predicate > 0:", f"    {store_old}", load_new, consume_new]
    else:
        statements = [
            "for i in pl.range(2):",
            *(f"    {stmt}" for stmt in (load_new, consume_new, load_old, store_old)),
        ]
    body = "\n".join(f"        {stmt}" for stmt in statements)
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[2, 512], pl.BF16], dst: pl.Out[pl.Tensor[[1, 2, 1, 512], pl.BF16]],
             output: pl.Out[pl.Tensor[[2, 512], pl.BF16]], predicate: pl.Scalar[pl.INDEX]
             ) -> pl.Tensor[[2, 512], pl.BF16]:
{body}
        return output
""")
    explanation, (old, new) = _explain_pair(program, "prior", "next_value")
    assert explanation["edge_origin"] == "none"
    direction = next(item for item in explanation["explicit_store_directions"] if item["old_interval"] == old)
    assert direction["new_interval"] == new
    assert direction["loop_carried"] != guarded
    assert direction["reason"] == "no_qualified_handoff"
    reason = "different_control_context" if guarded else "unproved_next_iteration"
    (witness,) = [item for item in direction["witnesses"] if item["explicit_store_rule"] == reason]
    assert (witness["crossed_loop"] is None) == guarded


@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_dsa_rp_explains_partial_store_reload(ascend_backend, enable_buffer_ir):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            src: pl.Tensor[[8, 32], pl.BF16],
            scratch: pl.InOut[pl.Tensor[[8, 32], pl.BF16]],
            output: pl.Out[pl.Tensor[[8, 32], pl.BF16]],
            rows: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[8, 32], pl.BF16]:
            prior = pl.load(src, [0, 0], [8, 32], valid_shape=[rows, 32], target_memory=pl.Mem.Vec)
            updated = pl.store(prior, [0, 0], scratch)
            next_value = pl.load(updated, [0, 0], [8, 32], valid_shape=[rows, 32], target_memory=pl.Mem.Vec)
            result = pl.store(next_value, [0, 0], output)
            return result

    explanation, (old, _) = _explain_pair(Before, "prior", "next_value", enable_buffer_ir=enable_buffer_ir)
    assert explanation["buffer_ir_selected"] == enable_buffer_ir
    physical = _store_access(explanation, old)["physical_footprint"]
    assert physical is not None
    assert physical["reason"] == ("buffer_ir_selected" if enable_buffer_ir else "non_static_tile_extents")
    assert physical["must"] is None and physical["may"] is None
    assert explanation["production_edges"] == []
    (witness,) = explanation["gm_dependencies"]
    assert witness["value_dependency"] == "proved_same_gm_raw"
    assert witness["completion"] == "unknown_async_release"
    reload = explanation["accesses"][witness["new_access"]]
    assert reload["valid_shape"] == [None, 32]
    assert reload["footprint"] == "upper_bound"
    assert reload["first_write_coverage"] == "unknown"


def _directional_witness(explanation, direction, old_op, new_op):
    accesses = explanation["accesses"]
    return next(
        witness
        for witness in explanation["directional_proofs"][direction]["witnesses"]
        if (accesses[witness["old_access"]]["op"], accesses[witness["new_access"]]["op"]) == (old_op, new_op)
    )


def test_dsa_rp_separates_first_write_from_later_partial_use(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            first: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
            second: pl.Out[pl.Tensor[[8, 6], pl.INT32]],
        ) -> tuple[pl.Tensor[[8, 32], pl.FP32], pl.Tensor[[8, 6], pl.INT32]]:
            prior = pl.tile.full([8, 32], dtype=pl.FP32, value=0.0)
            stored = pl.store(prior, [0, 0], first)
            following = pl.tile.full([8, 8], dtype=pl.INT32, value=0)
            partial = pl.tile.set_validshape(following, 8, 6)
            return stored, pl.store(partial, [0, 0], second)

    function = next(
        iter(
            _run_default_dsa_rp_to_allocation(
                Before, enable_buffer_ir=False, allocate=False
            ).functions.values()
        )
    )
    proof, ids = _explain_function_pair(function, "prior__ssa_v0", "following__ssa_v0")
    witness = _directional_witness(proof, 0, "tile.store", "tile.full")
    assert witness["reason"] == "candidate"
    assert witness["first_definition"] == "proved_first_definition"
    assert witness["last_access"] == "proved_last_access"
    assert (witness["old_byte_offset"], witness["old_byte_size"]) == (0, 1024)
    assert (witness["new_byte_offset"], witness["new_byte_size"]) == (0, 256)
    assert proof["edge_origin"] == "directional_whole"
    assert [
        (edge["first_interval"], edge["second_interval"], edge["cost"]) for edge in proof["production_edges"]
    ] == [(*ids, 1)]
    placed = _tile_ranges(_run_default_dsa_rp_to_allocation(Before, enable_buffer_ir=False, allocate=True))
    assert not _overlap(placed["prior__ssa_v0"], placed["following__ssa_v0"])


@pytest.mark.parametrize("src,dst", [("FP32", "BF16"), ("BF16", "FP32"), ("FP32", "FP16"), ("FP16", "FP32")])
@pytest.mark.parametrize("mode", ["independent", "fenced", "late_input"])
def test_dsa_rp_direct_conversion_overwrite(ascend_backend, src, dst, mode):
    load = "    seed = pl.load(src, [0, 0], [7, 48], target_memory=pl.Mem.Vec)\n"
    before, after = ("", load) if mode == "late_input" else (load, "")
    if mode == "fenced":
        after = "    pl.system.barrier(pipe=pl.PipeType.ALL)\n"
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(src: pl.Tensor[[7, 48], pl.{src}], first: pl.Out[pl.Tensor[[7, 48], pl.{dst}]],
         second: pl.Out[pl.Tensor[[7, 32], pl.{dst}]]):
{before}    prior = pl.tile.full([7, 48], dtype=pl.{dst}, value=0.0)
    stored = pl.store(prior, [0, 0], first)
{after}    following = pl.tile.cast(seed, target_type=pl.{dst})
    partial = pl.tile.set_validshape(following, 7, 32)
    return stored, pl.store(partial, [0, 0], second)
""")
    program = ir.Program([function], "main", function.span)
    before_alloc = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    (lowered,) = before_alloc.functions.values()
    proof, _ = _explain_function_pair(lowered, "prior__ssa_v0", "following__ssa_v0")
    assert proof["edge_origin"] == ("directional_whole" if mode == "independent" else "none")
    if mode == "independent":
        witness = _directional_witness(proof, 0, "tile.store", "tile.cast")
        assert witness["reason"] == "candidate"
        assert witness["new_byte_size"] == 7 * 48 * (4 if dst == "FP32" else 2)


def _scalar_overwrite_program(
    rows: int, writer: str, *, fence: bool = False, validity: str = "", scalar: str = "2.0"
) -> ir.Program:
    barrier = "    pl.system.barrier(pipe=pl.PipeType.ALL)\n" if fence else ""
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    src: pl.Tensor[[{rows}, 8], pl.FP32],
    first: pl.Out[pl.Tensor[[{rows}, 8], pl.FP32]],
    second: pl.Out[pl.Tensor[[{rows}, 6], pl.FP32]],
    predicate: pl.Scalar[pl.BOOL],
) -> tuple[pl.Tensor[[{rows}, 8], pl.FP32], pl.Tensor[[{rows}, 6], pl.FP32]]:
    seed = pl.load(src, [0, 0], [{rows}, 8], target_memory=pl.Mem.Vec)
    prior = pl.tile.full([{rows}, 8], dtype=pl.FP32, value=0.0)
    stored = pl.store(prior, [0, 0], first)
{barrier}{validity}    following = pl.tile.{writer}(seed, {scalar})
    partial = pl.tile.set_validshape(following, {rows}, 6)
    return stored, pl.store(partial, [0, 0], second)
""")
    return ir.Program([function], "main", function.span)


@pytest.mark.parametrize("rows", [8, 13])
@pytest.mark.parametrize("writer", ["muls", "adds"])
@pytest.mark.parametrize("fence", [False, True])
def test_dsa_rp_scalar_overwrite_with_later_partial_use(ascend_backend, rows: int, writer: str, fence: bool):
    program = _scalar_overwrite_program(rows, writer, fence=fence)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    (function,) = before.functions.values()
    old_name, new_name = "prior__ssa_v0", "following__ssa_v0"
    proof, (old, new) = _explain_function_pair(function, old_name, new_name)
    witness = _directional_witness(proof, 0, "tile.store", f"tile.{writer}")
    assert witness["reason"] == ("ordered_completion" if fence else "candidate")
    assert witness["completion"] == ("proved_all_pipe_fence" if fence else "unknown_async_release")
    assert witness["first_definition"] == "proved_first_definition"
    assert witness["last_access"] == "proved_last_access"
    assert witness["crossed_loop"] is None
    assert proof["directional_proofs"][0]["old_interval"] == old
    assert proof["directional_proofs"][0]["new_interval"] == new
    assert not proof["directional_proofs"][0]["loop_carried"]
    assert (witness["old_byte_offset"], witness["old_byte_size"]) == (0, rows * 32)
    assert (witness["new_byte_offset"], witness["new_byte_size"]) == (0, rows * 32)
    assert _store_access(proof, new)["valid_shape"] == [rows, 6]

    # The partial validity is established after the full write. Only the
    # intervening fence completes this store before either writer can issue.
    priced = not fence
    assert proof["edge_origin"] == ("directional_whole" if priced else "none")
    pair_edges = [
        edge
        for edge in proof["production_edges"]
        if (edge["first_interval"], edge["second_interval"]) == (old, new)
    ]
    if priced:
        (edge,) = pair_edges
        assert edge["cost"] == 1 and "windows" not in edge
        (activation,) = proof["activations"]
        assert activation["iteration"] == "forward"
        assert activation["old_access"] == witness["old_access"]
        assert activation["new_access"] == witness["new_access"]
        assert activation["window"] is None
    else:
        assert not pair_edges and not proof["activations"]

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        decision = testing.get_dsa_allocation_decision(function, program=before)
    assert decision["production_edges"] == proof["production_edges"]
    placement = decision["placement"]
    assert placement["status"] == "feasible"
    assert not proof["separations"]
    assert all(item["intervals"] != (old, new) for item in placement["separations"])
    assert placement["address_preference"] is None
    assert placement["pipeline_turnovers"] == []
    pair_penalties = [
        penalty
        for penalty in placement["penalties"]
        if (penalty["first_interval"], penalty["second_interval"]) == (old, new)
    ]
    assert len(pair_penalties) == int(priced)
    if priced:
        (penalty,) = pair_penalties
        assert penalty["strict_origin"] == "directional_whole"
        assert penalty["strict_weight"] == penalty["weight"] == 1
        assert penalty["windows"] == [] and penalty["contribution"] == 0
    work = placement["recognition_work"]
    assert work["access_occurrences"] > 0 and work["bounded_analysis_fallbacks"] == 0
    objective = placement["objective"]
    offsets = placement["selected_offsets"]
    assert objective is not None and offsets is not None
    assert objective["reuse_cost"] == 0
    assert objective["peak_by_pool"] == {
        "Vec": max(offsets[interval] + buffer["size"] for interval, buffer in placement["buffers"].items())
    }
    placed = _tile_ranges(_run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=True))
    assert placed[old_name] == (offsets[old], rows * 32)
    assert placed[new_name] == (offsets[new], rows * 32)


@pytest.mark.parametrize("mode", ["independent", "reload", "mutation", "repeat"])
@pytest.mark.parametrize("writer", ["muls", "adds"])
def test_dsa_rp_scalar_overwrite_requires_pre_store_inputs_and_acyclic_execution(
    ascend_backend, mode, writer
):
    seed = "seed = pl.load(src, [0, 0], [8, 8], target_memory=pl.Mem.Vec)"
    old = [
        "prior = pl.tile.full([8, 8], dtype=pl.FP32, value=0.0)",
        "stored = pl.store(prior, [0, 0], first)",
    ]
    body = [*old, seed.replace("load(src,", "load(stored,")] if mode == "reload" else [seed, *old]
    if mode == "mutation":
        body.extend(
            [
                "value = pl.tensor.read(stored, [0, 0])",
                "pl.tile.write(seed, [0, 0], value)",
            ]
        )
    body.extend(
        [
            f"following = pl.tile.{writer}(seed, 2.0)",
            "partial = pl.tile.set_validshape(following, 8, 6)",
            "_final = pl.store(partial, [0, 0], second)",
        ]
    )
    if mode == "repeat":
        body = ["for i in pl.range(2):", *["    " + line for line in body]]
    body_text = "\n".join("    " + line for line in body)
    before = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    src: pl.Tensor[[8, 8], pl.FP32],
    first: pl.Tensor[[8, 8], pl.FP32],
    second: pl.Tensor[[8, 6], pl.FP32],
):
{body_text}
""")
    proof, _ = _explain_pair(ir.Program([before], "main", before.span), "prior", "following")
    witness = _directional_witness(proof, 0, "tile.store", f"tile.{writer}")
    assert witness["reason"] == "candidate"
    assert (witness["old_byte_size"], witness["new_byte_size"]) == (256, 256)
    assert (proof["edge_origin"] == "directional_whole") == (mode == "independent")


@pytest.mark.parametrize("writer", ["muls", "adds"])
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("narrowed", "unproved_descriptor_validity"),
        ("conditional", "unproved_descriptor_validity"),
        ("restored", "not_evaluated"),
        ("independent_guard", "not_evaluated"),
        ("unrelated_update", "not_evaluated"),
        ("late_scalar", "unproved_pre_store_operand_version"),
        ("dependent_extent", "unproved_pre_store_operand_version"),
        ("dependent_guard", "unproved_pre_store_operand_version"),
    ],
)
def test_dsa_rp_scalar_overwrite_checks_reaching_descriptor_and_scalar(
    ascend_backend, writer, case, expected
):
    # Keep the original SSA operand. Its static type stays full when a
    # sibling handle changes the native descriptor shared by both aliases.
    narrow = "pl.tile.set_validshape(seed, 8, 6)\n"
    restore = "    pl.tile.set_validshape(seed, 8, 8)\n"
    late_scalar = "    scalar = pl.tensor.read(stored, [0, 0])\n"
    late_extent = f"{late_scalar}    columns = pl.cast(scalar > 0.0, pl.INDEX) + 4\n"
    setup = {
        "narrowed": f"    {narrow}",
        "conditional": f"    if predicate:\n        {narrow}",
        "restored": "    alias = pl.tile.set_validshape(seed, 8, 6)\n"
        "    pl.tile.set_validshape(alias, 8, 8)\n",
        "independent_guard": f"    if predicate:\n        {narrow}{restore}",
        "unrelated_update": f"{late_extent}"
        "    other = pl.tile.full([8, 8], dtype=pl.FP32, value=1.0)\n"
        "    other_view = pl.tile.set_validshape(other, 8, columns)\n"
        "    pl.store(other_view, [0, 0], second)\n",
        "late_scalar": late_scalar,
        "dependent_extent": f"{late_extent}    pl.tile.set_validshape(seed, 8, columns)\n{restore}",
        "dependent_guard": f"{late_scalar}    if scalar > 0.0:\n        {narrow}{restore}",
    }
    program = _scalar_overwrite_program(
        8, writer, validity=setup[case], scalar="scalar" if case == "late_scalar" else "2.0"
    )
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    (function,) = before.functions.values()
    proof, _ = _explain_function_pair(function, "prior__ssa_v0", "following__ssa_v0")
    witness = _directional_witness(proof, 0, "tile.store", f"tile.{writer}")
    assert proof["edge_origin"] == ("directional_whole" if expected == "not_evaluated" else "none")
    assert witness["directional_policy"] == expected


def _windowed_overwrite_program(rows: int, start_row: int, writer: str) -> ir.Program:
    old_columns = 8 if rows == 1 else 16
    old_rows = start_row + rows + 1
    seed = f"    seed = pl.load(src, [0, 0], [{rows}, 8], target_memory=pl.Mem.Vec)\n"
    write = f"pl.tile.{writer}(seed, 2.0)"
    if writer == "full":
        seed = ""
        write = f"pl.tile.full([{rows}, 8], dtype=pl.FP32, value=2.0)"
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    src: pl.Tensor[[{rows}, 8], pl.FP32],
    dst: pl.Out[pl.Tensor[[{rows}, 8], pl.FP32]],
    output: pl.Out[pl.Tensor[[{rows}, 6], pl.FP32]],
):
{seed}    prior = pl.tile.full([{old_rows}, {old_columns}], dtype=pl.FP32, value=0.0)
    view = pl.tile.slice(prior, [{rows}, 8], [{start_row}, 0])
    pl.store(view, [0, 0], dst)
    following = {write}
    partial = pl.tile.set_validshape(following, {rows}, 6)
    pl.store(partial, [0, 0], output)
""")
    return ir.Program([function], "main", function.span)


@pytest.mark.parametrize("writer", ["full", "muls", "adds"])
def test_dsa_rp_overwrite_windows_preserve_shifted_outgoing_bytes(ascend_backend, writer):
    program = _windowed_overwrite_program(1, 2, writer)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    (function,) = before.functions.values()
    proof, ids = _explain_function_pair(function, "prior__ssa_v0", "following__ssa_v0")
    assert proof["edge_origin"] == "directional_windows"
    (event,) = proof["activations"]
    assert event["window"] == (64, 96, 0, 32)
    assert event["iteration"] == "forward"
    (edge,) = [e for e in proof["production_edges"] if (e["first_interval"], e["second_interval"]) == ids]
    assert edge.get("windows") == [(64, 96, 0, 32)]
    assert edge["cost"] == 1
    # Activation at equal and shifted bases follows the paired physical
    # windows even though the full old and new allocations can overlap.
    old_begin, old_end, new_begin, new_end = event["window"]
    assert not _overlap((old_begin, old_end - old_begin), (new_begin, new_end - new_begin))
    assert _overlap((old_begin, old_end - old_begin), (64 + new_begin, new_end - new_begin))


@pytest.mark.parametrize("writer", ["muls", "adds"])
@pytest.mark.parametrize("rows", [15, 16, 17])
def test_dsa_rp_scalar_overwrite_respects_complete_endpoint_pair_limit(ascend_backend, writer, rows):
    # Pitched stores contribute one endpoint per row. Both admission tiers
    # must decline the entire pair when the 17th endpoint exceeds the cap.
    program = _windowed_overwrite_program(rows, 0, writer)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    (function,) = before.functions.values()
    proof, _ = _explain_function_pair(function, "prior__ssa_v0", "following__ssa_v0")
    priced = rows <= 16
    assert proof["edge_origin"] == ("directional_windows" if priced else "none")
    assert [event["window"] for event in proof["activations"]] == (
        [(64 * row, 64 * row + 32, 0, rows * 32) for row in range(rows)] if priced else []
    )


@pytest.mark.parametrize(
    ("bounds", "execution"),
    [
        ("3, 3", "zero_trip"),
        ("n, n", "zero_trip"),
        ("3, 4", "single_trip"),
        ("3, 5", "proved_next_iteration"),
        ("0, n", "unknown_trip_count"),
        ("5, 3, -2", "single_trip"),
        ("5, 2, -2", "proved_next_iteration"),
    ],
)
def test_dsa_rp_proves_reverse_loop_execution(ascend_backend, bounds, execution):
    text = f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    scratch: pl.Tensor[[8, 32], pl.FP32],
    output: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
    n: pl.Scalar[pl.INDEX],
):
    for i in pl.range({bounds}):
        first = pl.tile.full([8, 32], dtype=pl.FP32, value=0.0)
        second = pl.tile.full([8, 32], dtype=pl.FP32, value=1.0)
        _stored = pl.store(second, [0, 0], scratch)
    result = pl.tile.full([8, 32], dtype=pl.FP32, value=2.0)
    return pl.store(result, [0, 0], output)
"""
    function = _parse_function(text)
    program = ir.Program([function], "main", function.span)
    proof, ids = _explain_pair(program, "first", "second")
    witness = _directional_witness(proof, 1, "tile.store", "tile.full")
    assert witness["execution_path"] == execution
    assert (witness["reason"] == "candidate") == (execution == "proved_next_iteration")

    # The directional proof needs a known successor. The whole-buffer rule
    # also prices a possible successor when the trip count is unknown.
    possible = execution in {"proved_next_iteration", "unknown_trip_count"}
    assert (
        any((e["first_interval"], e["second_interval"]) == ids for e in proof["production_edges"]) == possible
    )


@pytest.mark.parametrize(
    ("outer", "inner", "possible"), [(1, 1, False), (2, 1, True), (1, 2, True), (2, 0, False)]
)
def test_nested_reverse_handoff_needs_an_executable_backedge(ascend_backend, outer, inner, possible):
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(scratch: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
    for i in pl.range({outer}):
        for j in pl.range({inner}):
            first = pl.tile.full([8, 32], dtype=pl.FP32, value=0.0)
            second = pl.tile.full([8, 32], dtype=pl.FP32, value=1.0)
            _stored = pl.store(second, [0, 0], scratch)
""")
    proof, _ = _explain_pair(ir.Program([function], "main", function.span), "first", "second")
    assert (proof["edge_origin"] == "legacy") == possible


@pytest.mark.parametrize(
    ("guard", "origin"),
    [("unconditional", "none"), ("optional", "legacy"), ("same_arm", "none"), ("both_arms", "none")],
)
def test_terminal_frontier_retains_load_on_branch_bypass(ascend_backend, guard, origin):
    read = "used = pl.add(source, source)"
    write = "following = pl.tile.full([8, 32], dtype=pl.FP32, value=1.0)"
    if guard != "unconditional":
        read = "if predicate:\n        " + read
    if guard == "same_arm":
        write = "    " + write
    elif guard == "both_arms":
        read += "\n    else:\n        other = pl.add(source, source)"
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(inp: pl.Tensor[[8, 32], pl.FP32], predicate: pl.Scalar[pl.BOOL]):
    source = pl.load(inp, [0, 0], [8, 32], target_memory=pl.Mem.Vec)
    {read}
    {write}
""")
    proof, _ = _explain_pair(ir.Program([function], "main", function.span), "source", "following")
    # The vector read and fill share a resource. Only a path reaching the
    # fill without either read leaves the inbound DMA as a final access.
    assert proof["edge_origin"] == origin


@pytest.mark.parametrize("early_exit", ["break", "continue", None])
@pytest.mark.parametrize("conditional", [True, False], ids=["complementary_readers", "unconditional_reader"])
def test_terminal_survives_an_exit_before_its_readers(ascend_backend, early_exit, conditional):
    exit_stmt = f"if stop:\n            {early_exit}" if early_exit else ""
    readers = "x = pl.add(source, source)"
    if conditional:
        readers = (
            f"if predicate:\n            {readers}\n        else:\n            y = pl.add(source, source)"
        )
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(inp: pl.Tensor[[8, 32], pl.FP32], stop: pl.Scalar[pl.BOOL], predicate: pl.Scalar[pl.BOOL]):
    for i in pl.range(1):
        source = pl.load(inp, [0, 0], [8, 32], target_memory=pl.Mem.Vec)
        {exit_stmt}
        {readers}
    following = pl.tile.full([8, 32], dtype=pl.FP32, value=1.0)
""")
    proof, _ = _explain_pair(ir.Program([function], "main", function.span), "source", "following")
    assert proof["edge_origin"] == ("legacy" if early_exit else "none")


@pytest.mark.parametrize(
    "mode",
    [
        "all",
        "optional",
        "unknown_guard",
        "unmodeled",
        "sync_set",
        "sync_wait",
        "overflow",
        "guarded_overflow",
        "after",
    ],
)
def test_dsa_rp_proves_completion_only_when_fence_executes(ascend_backend, mode):
    barrier = "    pl.system.barrier(pipe=pl.PipeType.ALL)"
    fence = {
        "all": barrier,
        "optional": "    if predicate:\n    " + barrier,
        "unknown_guard": "    if n > 0:\n    " + barrier,
        "unmodeled": "    pl.system.fence()",
        "sync_set": "    pl.system.sync_set(4, pipe=pl.PipeType.MTE3, ffts_mode=2)",
        "sync_wait": "    pl.system.sync_wait(4, pipe=pl.PipeType.MTE3)",
        "overflow": "\n".join([barrier] * 33),
        "guarded_overflow": "    if predicate:\n" + "\n".join(["    " + barrier] * 33),
        "after": "",
    }[mode]
    text = f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    scratch: pl.Tensor[[8, 32], pl.FP32],
    dst: pl.Tensor[[8, 6], pl.INT32],
    predicate: pl.Scalar[pl.BOOL],
    n: pl.Scalar[pl.INDEX],
):
    prior = pl.tile.full([8, 32], dtype=pl.FP32, value=0.0)
    _stored = pl.store(prior, [0, 0], scratch)
{fence}
    following = pl.tile.full([8, 8], dtype=pl.INT32, value=0)
    partial = pl.tile.set_validshape(following, 8, 6)
    _followed = pl.store(partial, [0, 0], dst)
"""
    if mode == "after":
        text += (barrier + "\n") * 33
    function = _parse_function(text)
    proof, _ = _explain_pair(ir.Program([function], "main", function.span), "prior", "following")
    witness = _directional_witness(proof, 0, "tile.store", "tile.full")
    completed = mode in ("all", "overflow")
    assert witness["completion"] == ("proved_all_pipe_fence" if completed else "unknown_async_release")
    assert witness["reason"] == ("ordered_completion" if completed else "candidate")
    assert (proof["edge_origin"] == "directional_whole") == (mode in ("optional", "after"))
    if mode in {"unmodeled", "sync_set", "sync_wait"}:
        assert witness["directional_policy"] == "unmodelled_sync"

    if mode == "unknown_guard":
        assert witness["directional_policy"] == "unresolved_fence"
    if mode == "guarded_overflow":
        assert witness["directional_policy"] == "fence_analysis_limit"


@pytest.mark.parametrize("depth", [16, 17])
def test_dsa_rp_directional_control_depth_limit(ascend_backend, depth):
    # Repeating one boolean keeps the predicate space fixed while increasing lexical depth.
    branches = "\n".join("    " * level + "if predicate:" for level in range(1, depth + 1))
    body = "\n".join(
        "    " * (depth + 1) + line
        for line in (
            "prior = pl.tile.full([8, 32], dtype=pl.FP32, value=0.0)",
            "_stored = pl.store(prior, [0, 0], scratch)",
            "following = pl.tile.full([8, 8], dtype=pl.INT32, value=0)",
            "partial = pl.tile.set_validshape(following, 8, 6)",
            "_followed = pl.store(partial, [0, 0], dst)",
        )
    )
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    scratch: pl.Tensor[[8, 32], pl.FP32], dst: pl.Tensor[[8, 6], pl.INT32], predicate: pl.Scalar[pl.BOOL],
):
{branches}
{body}
""")
    proof, _ = _explain_pair(ir.Program([function], "main", function.span), "prior", "following")
    if depth == 16:
        assert proof["edge_origin"] == "directional_whole"
    else:
        assert proof["edge_origin"] == "none"
        assert all(item["reason"] == "control_depth_limit" for item in proof["directional_proofs"])


@pytest.mark.parametrize("guarded_writer", [False, True])
def test_dsa_rp_first_definition_checks_path_without_old_access(ascend_backend, guarded_writer):
    # Both following values share a root. On !predicate the root can be read
    # before the proposed full writer or bypass that writer entirely.
    writer = (
        "    following: pl.Tile[[8, 32], pl.FP32, pl.MemRef(new, pl.const(0, pl.INDEX), 1024), pl.Mem.Vec]"
        " = pl.tile.full([8, 32], dtype=pl.FP32, value=1.0)"
    )
    if guarded_writer:
        writer = "    if predicate:\n    " + writer
    before = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(scratch: pl.Tensor[[8, 32], pl.FP32], predicate: pl.Scalar[pl.BOOL]):
    old: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 1024)
    new: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 1024)
    prior: pl.Tile[
        [8, 32], pl.FP32, pl.MemRef(old, pl.const(0, pl.INDEX), 1024), pl.Mem.Vec
    ] = pl.tile.full([8, 32], dtype=pl.FP32, value=0.0)
    if predicate:
        _old_store = pl.store(prior, [0, 0], scratch)
    following_create: pl.Tile[
        [8, 32], pl.FP32, pl.MemRef(new, pl.const(0, pl.INDEX), 1024), pl.Mem.Vec
    ] = pl.tile.create([8, 32], pl.FP32, target_memory=pl.Mem.Vec)
    if not predicate:
        _premature_store = pl.store(following_create, [0, 0], scratch)
{writer}
""")
    proof, _ = _explain_function_pair(before, "prior", "following_create")
    witness = _directional_witness(proof, 0, "tile.store", "tile.full")
    assert witness["execution_path"] == "proved_same_iteration"
    assert witness["first_definition"] == (
        "read_before_first_write" if guarded_writer else "prior_access_touches_bytes"
    )
    assert proof["directional_proofs"][0]["reason"] == "no_exact_handoff"


@pytest.mark.parametrize("yield_lane", [False, True])
def test_dsa_rp_distinguishes_yielded_index_from_iter_arg_initializer(ascend_backend, yield_lane):
    yielded = "lane" if yield_lane else "initial"
    before = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(src: pl.Tensor[[16, 8], pl.INT32], initial: pl.Scalar[pl.INT32]):
    for i, (row,) in pl.range(3, 5, init_values=(initial,)):
        first = pl.load(src, [row, 0], [4, 8], target_memory=pl.Mem.Vec)
        second = pl.tile.full([4, 8], dtype=pl.INT32, value=1)
        lane = pl.tile.read(second, [0, 3])
        row_out = pl.yield_({yielded})
""")
    proof, _ = _explain_pair(ir.Program([before], "main", before.span), "first", "second")
    witness = _directional_witness(proof, 1, "tile.read", "tile.load")
    assert witness["execution_path"] == "proved_next_iteration"
    assert (witness["old_byte_offset"], witness["old_byte_size"]) == (12, 4)
    assert witness["value_dependency"] == ("proved_index_ssa" if yield_lane else "unknown_value_dependency")
    assert witness["completion"] == "unknown_async_release"


@pytest.mark.parametrize("early_exit", [False, True])
def test_dsa_rp_does_not_assume_dynamic_control_feasibility(ascend_backend, early_exit):
    body = (
        """\
        if i < limit:
            break
        _stored = pl.store(prior, [0, 0], dst)
        following = pl.tile.full([4, 8], dtype=pl.FP32, value=1.0)
"""
        if early_exit
        else """\
        if i < limit:
            _stored = pl.store(prior, [0, 0], dst)
        following = pl.tile.full([4, 8], dtype=pl.FP32, value=1.0)
"""
    )
    before = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(dst: pl.Tensor[[4, 8], pl.FP32], limit: pl.Scalar[pl.INDEX]):
    for i in pl.range(3, 5):
        prior = pl.tile.full([4, 8], dtype=pl.FP32, value=0.0)
{body}
""")
    proof, _ = _explain_pair(ir.Program([before], "main", before.span), "prior", "following")
    witness = _directional_witness(proof, 0, "tile.store", "tile.full")
    assert witness["execution_path"] == ("unknown_early_exit" if early_exit else "unknown_predicate")
    assert proof["directional_proofs"][0]["reason"] == "no_exact_handoff"


def test_dsa_rp_keeps_predicated_mad_initialization_unproved(ascend_backend):
    before = _parse_function("""\
@pl.function(type=pl.FunctionType.AIC)
def main(
    lhs: pl.Tile[[16, 16], pl.BF16, pl.Mem.Left],
    rhs: pl.Tile[[16, 16], pl.BF16, pl.Mem.Right],
    dst: pl.Tensor[[16, 16], pl.FP32],
    k: pl.Scalar[pl.INDEX],
):
    prior = pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Acc)
    updated = pl.tile.matmul_acc(prior, lhs, rhs, init_cond=(k == 3))
    _stored = pl.store(updated, [0, 0], dst)
    following = pl.matmul(lhs, rhs)
    return pl.store(following, [0, 0], dst)
""")
    proof, _ = _explain_pair(ir.Program([before], "main", before.span), "prior", "following")
    writes = [
        access
        for access in proof["accesses"]
        if access["op"] == "tile.matmul_acc" and access["effect"] == "write"
    ]
    assert writes and all(access["first_write_coverage"] == "unknown" for access in writes)
    assert proof["directional_proofs"][0]["reason"] == "no_exact_handoff"


@pytest.mark.parametrize("row", [0, 2, None])
def test_dsa_rp_places_with_root_relative_store_window(ascend_backend, row):
    # The same old allocation can leave either a prefix or suffix available.
    # Four rows of eight lanes retain the pitch of the 16-lane root, yielding
    # four disjoint segments and a free 32-byte gap after each one.
    first_shape = "[4, 8]" if row is None else "[1, 16]"
    view = (
        "pl.tile.set_validshape(prior, 4, 8)" if row is None else f"pl.tile.slice(prior, [1, 16], [{row}, 0])"
    )
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    first: pl.Out[pl.Tensor[{first_shape}, pl.FP32]],
    second: pl.Out[pl.Tensor[[1, 8], pl.FP32]],
) -> tuple[pl.Tensor[{first_shape}, pl.FP32], pl.Tensor[[1, 8], pl.FP32]]:
    prior = pl.tile.full([4, 16], dtype=pl.FP32, value=0.0)
    view = {view}
    stored = pl.store(view, [0, 0], first)
    following = pl.tile.full([1, 8], dtype=pl.FP32, value=1.0)
    return stored, pl.store(following, [0, 0], second)
""")
    program = ir.Program([function], "main", function.span)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    proof, ids = _explain_function_pair(
        next(iter(before.functions.values())), "prior__ssa_v0", "following__ssa_v0"
    )
    expected = (
        [(offset, offset + 32, 0, 32) for offset in range(0, 256, 64)]
        if row is None
        else [(64 * row, 64 * (row + 1), 0, 32)]
    )
    assert proof["edge_origin"] == "directional_windows"
    (edge,) = proof["production_edges"]
    assert (edge["first_interval"], edge["second_interval"], edge["cost"]) == (*ids, 1)
    assert "windows" in edge and edge["windows"] == expected
    events = proof["activations"]
    assert [event["window"] for event in events] == expected
    assert len({(event["old_access"], event["new_access"]) for event in events}) == 1
    assert all(event["iteration"] == "forward" for event in events)
    assert proof["accesses"][events[0]["old_access"]]["op"] == "tile.store"
    assert proof["accesses"][events[0]["new_access"]]["op"] == "tile.full"
    placed = _tile_ranges(_run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=True))
    old = placed["prior__ssa_v0"]
    following = placed["following__ssa_v0"]
    assert _overlap(old, following)
    assert all(not _overlap((old[0] + start, end - start), following) for start, end, _, _ in expected)
    assert (old, following) == ((0, 256), ({None: 32, 0: 64, 2: 0}[row], 32))


def _carried_fill_program(*, mode: str, store_first: bool = False, whole: bool = False) -> ir.Program:
    old_shape, old_valid = ("[4, 8]", "8") if whole else ("[4, 16]", "8")
    new_shape, new_valid = ("[4, 8]", "6") if whole else ("[1, 8]", "8")
    if mode == "unknown_window":
        old_valid = "columns"
    store = (
        f"prior = pl.tile.full({old_shape}, dtype=pl.FP32, value=0.0)",
        f"source = pl.tile.set_validshape(prior, 4, {old_valid})",
        "_old = pl.store(source, [0, 0], first)",
    )
    fill = (f"following = pl.tile.full({new_shape}, dtype=pl.FP32, value=1.0)",)
    if whole:
        fill += (f"result = pl.tile.set_validshape(following, 4, {new_valid})",)
    else:
        fill += ("result = following",)
    fill += ("_new = pl.store(result, [0, 0], second)",)
    store_guard = "i == limit" if mode == "unknown_store" else "i == 0"
    fill_guard = "i == 0" if mode in {"same_visit", "single_visit"} else "i == 1"
    store_block = (f"if {store_guard}:", *("    " + line for line in store))
    fill_block = (f"if {fill_guard}:", *("    " + line for line in fill))
    body = (*store_block, *fill_block) if store_first else (*fill_block, *store_block)
    barrier = "    pl.system.barrier(pipe=pl.PipeType.ALL)"
    if mode in {"fence_before_fill", "fence_after_store", "fence_bypassed", "unknown_fence"}:
        guard, before_fill = {
            "fence_before_fill": ("i == 1", True),
            "fence_after_store": ("i == 0", False),
            "fence_bypassed": ("i == 0", True),
            "unknown_fence": ("i < limit", False),
        }[mode]
        fence = (f"if {guard}:", barrier)
        body = (*fence, *body) if before_fill else (*body, *fence)
    bounds = {"single_visit": "1", "unknown_trip_count": "limit"}.get(mode, "2")
    body_text = "\n".join("        " + line for line in body)
    output_shape = "[4, 6]" if whole else new_shape
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(
    first: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
    second: pl.Out[pl.Tensor[{output_shape}, pl.FP32]],
    limit: pl.Scalar[pl.INDEX], columns: pl.Scalar[pl.INDEX],
):
    for i in pl.range({bounds}):
{body_text}
""")
    return ir.Program([function], "main", function.span)


@pytest.mark.parametrize(
    ("store_first", "whole", "mode"),
    [
        (False, False, "normal"),
        (True, False, "normal"),
        (False, True, "normal"),
        (False, False, "fence_bypassed"),
    ],
)
def test_dsa_rp_places_across_complementary_loop_guards(ascend_backend, store_first, whole, mode):
    program = _carried_fill_program(mode=mode, store_first=store_first, whole=whole)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    (function,) = before.functions.values()
    old_name, new_name = "prior__ssa_v0", "following__ssa_v0"
    proof, (old_id, new_id) = _explain_function_pair(function, old_name, new_name)
    assert proof["edge_origin"] == ("directional_whole" if whole else "directional_windows")
    (edge,) = proof["production_edges"]
    assert (edge["first_interval"], edge["second_interval"], edge["cost"]) == (
        min(old_id, new_id),
        max(old_id, new_id),
        1,
    )
    windows = [(offset, offset + 32, 0, 32) for offset in range(0, 256, 64)]
    if whole:
        assert "windows" not in edge
    else:
        expected = windows if old_id < new_id else [(c, d, a, b) for a, b, c, d in windows]
        assert "windows" in edge and edge["windows"] == expected
    events = proof["activations"]
    assert [event["window"] for event in events] == ([None] if whole else windows)
    for event in events:
        assert event["iteration"] == "next_iteration" and event["crossed_loop"] is not None
        assert proof["accesses"][event["old_access"]]["op"] == ir.get_op("tile.store").name
        assert proof["accesses"][event["new_access"]]["op"] == ir.get_op("tile.full").name
    placed = _tile_ranges(_run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=True))
    old, incoming = placed[old_name], placed[new_name]
    if whole:
        assert not _overlap(old, incoming)
    else:
        # The fill fits inside the old allocation's pitch gap.
        assert _overlap(old, incoming)
        assert all(not _overlap((old[0] + start, end - start), incoming) for start, end, _, _ in windows)


@pytest.mark.parametrize(
    "mode",
    [
        "single_visit",
        "same_visit",
        "fence_before_fill",
        "fence_after_store",
        "unknown_trip_count",
        "unknown_store",
        "unknown_fence",
        "unknown_window",
    ],
)
def test_dsa_rp_carried_store_needs_exact_feasible_unfinished_handoff(ascend_backend, mode):
    program = _carried_fill_program(mode=mode)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    (function,) = before.functions.values()
    proof, _ = _explain_function_pair(function, "prior__ssa_v0", "following__ssa_v0")
    if mode == "single_visit":
        # The earlier fill's store can still hand off to the next fill on the
        # same visit. A one-trip loop cannot carry the opposite handoff.
        (event,) = proof["activations"]
        assert event["iteration"] == "forward" and event["crossed_loop"] is None
    else:
        assert proof["edge_origin"] == "none"
        assert proof["activations"] == []


def test_dsa_rp_carried_stores_share_one_cost_in_both_directions(ascend_backend):
    function = _parse_function("""\
@pl.function(type=pl.FunctionType.AIV)
def main(first: pl.Out[pl.Tensor[[4, 8], pl.FP32]], second: pl.Out[pl.Tensor[[4, 8], pl.FP32]]):
    for i in pl.range(3):
        if i != 1:
            prior = pl.tile.full([4, 16], dtype=pl.FP32, value=0.0)
            prior_view = pl.tile.slice(prior, [4, 8], [0, 8])
            _first = pl.store(prior_view, [0, 0], first)
        if i == 1:
            following = pl.tile.full([4, 16], dtype=pl.FP32, value=1.0)
            following_view = pl.tile.slice(following, [4, 8], [0, 0])
            _second = pl.store(following_view, [0, 0], second)
""")
    program = ir.Program([function], "main", function.span)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    (lowered,) = before.functions.values()
    proof, (prior, following) = _explain_function_pair(lowered, "prior__ssa_v0", "following__ssa_v0")
    assert proof["edge_origin"] == "directional_windows"
    (edge,) = proof["production_edges"]
    assert edge["cost"] == 1
    events = proof["activations"]
    assert len(events) == 8
    expected_by_source = {
        prior: {(offset, offset + 32, 0, 256) for offset in range(32, 256, 64)},
        following: {(offset, offset + 32, 0, 256) for offset in range(0, 256, 64)},
    }
    normalized = []
    for event in events:
        assert event["iteration"] == "next_iteration" and event["crossed_loop"] is not None
        source = proof["accesses"][event["old_access"]]["interval"]
        target = proof["accesses"][event["new_access"]]["interval"]
        window = event["window"]
        assert window in expected_by_source[source]
        assert {source, target} == {prior, following}
        assert window is not None
        normalized.append(window if source < target else (*window[2:], *window[:2]))
    assert "windows" in edge and edge["windows"] == sorted(normalized)
    assert {
        (direction["old_interval"], direction["new_interval"])
        for direction in proof["directional_proofs"]
        if direction["loop_carried"] and direction["reason"] == "candidate"
    } == {(prior, following), (following, prior)}


def _reported_bytes(rows: "DsaByteRows") -> set[int]:
    # The oracle expands only the small shapes in these tests.
    assert rows["rows"] <= 8 and rows["width"] <= 1024
    return {
        byte
        for row in range(rows["rows"])
        for byte in range(
            rows["offset"] + row * rows["pitch"], rows["offset"] + row * rows["pitch"] + rows["width"]
        )
    }


def _fp32_bytes(columns: int, rows: range, valid_columns: range) -> set[int]:
    return {4 * (row * columns + col) + byte for row in rows for col in valid_columns for byte in range(4)}


def _pitched_store_program(
    view: str, *, physical_shape: str = "[4, 8]", output_shape: str = "[4, 8]", source_annotation: str = ""
) -> ir.Program:
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(first: pl.Out[pl.Tensor[{output_shape}, pl.FP32]],
         second: pl.Out[pl.Tensor[[4, 8], pl.FP32]], columns: pl.Scalar[pl.INDEX]):
    prior{source_annotation} = pl.tile.full({physical_shape}, dtype=pl.FP32, value=1.0)
    {view}
    stored = pl.store(view, [0, 0], first)
    following = pl.tile.full([4, 8], dtype=pl.FP32, value=2.0)
    return stored, pl.store(following, [0, 0], second)
""")
    assert isinstance(function, ir.Function)
    return ir.Program([function], "main", function.span)


def _store_access(trace: "DsaPairExplanation", interval: int) -> "DsaOperandAccess":
    (record,) = [
        access
        for access in trace["accesses"]
        if access["op"] == ir.get_op("tile.store").name and access["interval"] == interval
    ]
    return record


def test_dsa_rp_fillpad_unknown_source_does_not_label_result(ascend_backend):
    function = pl.parse("""\
@pl.function(type=pl.FunctionType.AIV)
def main(dst: pl.Out[pl.Tensor[[4, 8], pl.FP32]]):
    source = pl.tile.full([4, 8], dtype=pl.FP32, value=1.0)
    result = pl.tile.fillpad(source)
    return pl.store(result, [0, 0], dst)
""")
    assert isinstance(function, ir.Function)
    trace, (old, new) = _explain_pair(ir.Program([function], "main", function.span), "source", "result")
    accesses = [a for a in trace["accesses"] if a["op"] == "tile.fillpad"]
    (read,) = [a for a in accesses if a["interval"] == old and a["phase"] == "read"]
    (write,) = [a for a in accesses if a["interval"] == new and a["phase"] == "write"]
    read_footprint = read["physical_footprint"]
    assert read_footprint is not None
    assert read_footprint["reason"] == "fillpad_source_footprint_unproved"
    assert read_footprint["must"] is None
    assert write["physical_footprint"] is None


@pytest.mark.parametrize("rows", ["4", "n", "pl.min(pl.max(n, 0), 4)"])
def test_dsa_rp_fillpad_source_rows_bound(ascend_backend, rows):
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(src: pl.Tensor[[4, 8], pl.FP32], dst: pl.Out[pl.Tensor[[4, 8], pl.FP32]],
         n: pl.Scalar[pl.INDEX]):
    source = pl.load(src, [0, 0], [4, 8], valid_shape=[{rows}, 8], target_memory=pl.Mem.Vec)
    result = pl.tile.fillpad(source)
    return pl.store(result, [0, 0], dst)
""")
    assert isinstance(function, ir.Function)
    trace, (old, _) = _explain_pair(ir.Program([function], "main", function.span), "source", "result")
    (read,) = [a for a in trace["accesses"] if a["interval"] == old and a["op"] == "tile.fillpad"]
    footprint = read["physical_footprint"]
    assert footprint is not None
    if rows == "n":
        assert footprint["reason"] == "fillpad_source_footprint_unproved"
        assert footprint["must"] is None and footprint["may"] is None
        return
    assert footprint["reason"] == "proved_fillpad_source_rows"
    assert footprint["may"] is not None
    assert _reported_bytes(footprint["may"]) == set(range(128))
    # Either the source row count or destination validity can be zero.
    assert footprint["must"] is None


@pytest.mark.parametrize(
    ("rows", "columns", "proved"),
    [
        pytest.param(4, 512, True, id="within-row-fold"),
        pytest.param(8, 512, True, id="fill-and-process"),
        pytest.param(64, 128, False, id="specialization-64x128"),
        pytest.param(32, 256, False, id="specialization-32x256"),
        pytest.param(16, 512, False, id="specialization-16x512"),
        pytest.param(8, 1024, False, id="specialization-8x1024"),
        pytest.param(8, 256, True, id="shorter-repeat"),
    ],
)
def test_dsa_rp_row_max_scratch_footprint_is_geometry_specific(ascend_backend, rows, columns, proved):
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(dst: pl.Out[pl.Tensor[[{rows}, 1], pl.FP32]]):
    source = pl.tile.full([{rows}, {columns}], dtype=pl.FP32, value=1.0)
    scratch = pl.tile.create([{rows}, {columns}], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    result = pl.tile.row_max(source, scratch)
    return pl.store(result, [0, 0], dst)
""")
    assert isinstance(function, ir.Function)
    trace, (_, scratch) = _explain_pair(ir.Program([function], "main", function.span), "source", "scratch")
    (access,) = [a for a in trace["accesses"] if a["op"] == "tile.row_max" and a["interval"] == scratch]
    footprint = access["physical_footprint"]
    assert footprint is not None
    # Both generic traversals have one 256-byte scratch segment per physical
    # row. The specialized FP32 lowering can bypass that layout.
    if proved:
        assert footprint["reason"] == "proved_row_max_scratch_rows"
        assert footprint["must"] == footprint["may"]
        assert footprint["must"] is not None
        assert _reported_bytes(footprint["must"]) == {
            row * columns * 4 + byte for row in range(rows) for byte in range(256)
        }
    else:
        assert footprint["reason"] == "row_max_scratch_geometry_unproved"
        assert footprint["must"] is None and footprint["may"] is None
    assert trace["production_edges"] == []


@pytest.mark.parametrize("op", ["row_sum", "row_max", "row_min"])
@pytest.mark.parametrize("dtype,lanes", [("FP32", 64), ("FP16", 128)])
@pytest.mark.parametrize("blocks", [7, 8, 9])
def test_dsa_rp_row_reduction_scratch_tracks_repeat_width(ascend_backend, op, dtype, lanes, blocks):
    cols = blocks * lanes // 8
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(dst: pl.Out[pl.Tensor[[11, 1], pl.{dtype}]]):
    source = pl.tile.full([11, {cols}], dtype=pl.{dtype}, value=1.0)
    scratch = pl.tile.create([11, {cols}], dtype=pl.{dtype}, target_memory=pl.Mem.Vec)
    result = pl.tile.{op}(source, scratch)
    return pl.store(result, [0, 0], dst)
""")
    trace, (_, scratch) = _explain_pair(ir.Program([function], "main", function.span), "source", "scratch")
    (access,) = [a for a in trace["accesses"] if a["op"] == f"tile.{op}" and a["interval"] == scratch]
    assert (access["effect"] == "metadata") == (cols <= lanes)
    if cols <= lanes:
        footprint = access["physical_footprint"]
        assert footprint is not None and footprint["may"] is not None
        assert footprint["reason"] == "proved_unused_row_scratch"
        assert footprint["must"] == footprint["may"]
        assert _reported_bytes(footprint["may"]) == set()


def test_dsa_rp_row_max_scratch_rejects_slotted_source(ascend_backend):
    slots = pl.MemRef(slots=2)

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, inp: pl.Tensor[[8, 512], pl.FP32], dst: pl.Out[pl.Tensor[[8, 1], pl.FP32]]):
            source: pl.Tile[[8, 512], pl.FP32, slots[1], pl.Mem.Vec] = pl.load(
                inp, [0, 0], [8, 512], target_memory=pl.Mem.Vec
            )
            scratch = pl.tile.create([8, 512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            result = pl.tile.row_max(source, scratch)
            return pl.store(result, [0, 0], dst)

    trace, (_, scratch) = _explain_pair(Before, "source", "scratch")
    (access,) = [a for a in trace["accesses"] if a["op"] == "tile.row_max" and a["interval"] == scratch]
    footprint = access["physical_footprint"]
    assert footprint is not None and footprint["reason"] == "row_max_scratch_geometry_unproved"
    assert footprint["must"] is None and footprint["may"] is None


@pytest.mark.parametrize("mode", ["full", "partial", "prior_update"])
def test_dsa_rp_abs_physical_footprint_requires_full_valid_rectangle(ascend_backend, mode):
    # The full ABS rectangle has an exact footprint; a partial valid
    # rectangle does not establish the same full-allocation footprint.
    view = {
        "full": "view = source",
        "partial": "view = pl.tile.set_validshape(source, 1, 4)",
        "prior_update": "narrow = pl.tile.set_validshape(source, 1, 4)\n    view = source",
    }[mode]
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(dst: pl.Out[pl.Tensor[[1, 8], pl.FP32]]):
    source = pl.tile.full([1, 8], dtype=pl.FP32, value=-1.0)
    {view}
    result = pl.tile.abs(view)
    return pl.store(result, [0, 0], dst)
""")
    assert isinstance(function, ir.Function)
    trace, (old, new) = _explain_pair(ir.Program([function], "main", function.span), "source", "result")
    accesses = [a for a in trace["accesses"] if a["op"] == "tile.abs"]
    for interval, phase in ((old, "read"), (new, "write")):
        (access,) = [a for a in accesses if a["interval"] == interval and a["phase"] == phase]
        footprint = access["physical_footprint"]
        if mode != "full":
            assert footprint is None
        else:
            assert footprint is not None and footprint["reason"] == "proved_dense_abs"
            assert footprint["must"] == footprint["may"]
            assert footprint["must"] is not None
            assert _reported_bytes(footprint["must"]) == set(range(32))


@pytest.mark.parametrize("valid_columns", [6, 8])
def test_dsa_rp_store_footprint_distinguishes_logical_bytes_and_padding(ascend_backend, valid_columns):
    view = "view = prior" if valid_columns == 8 else "view = pl.tile.set_validshape(prior, 4, 6)"
    program = _pitched_store_program(view, output_shape=f"[4, {valid_columns}]")
    trace, (old, new) = _explain_pair(program, "prior", "following")
    store = _store_access(trace, old)
    footprint = store["physical_footprint"]
    assert footprint is not None
    logical, must, may = footprint["logical_valid_rows"], footprint["must"], footprint["may"]
    assert logical is not None and must is not None and may is not None
    expected = _fp32_bytes(8, range(4), range(valid_columns))
    assert _reported_bytes(logical) == _reported_bytes(must) == expected
    assert _reported_bytes(may) == _fp32_bytes(8, range(4), range(8))

    (fill,) = [
        access
        for access in trace["accesses"]
        if access["op"] == ir.get_op("tile.full").name and access["interval"] == new
    ]
    fill_bounds = fill["physical_footprint"]
    assert fill_bounds is not None and fill_bounds["reason"] == "proved_dense_fill"
    assert fill_bounds["must"] == fill_bounds["may"]
    assert fill_bounds["must"] is not None
    assert _reported_bytes(fill_bounds["must"]) == _fp32_bytes(8, range(4), range(8))

    if valid_columns == 6:
        assert footprint["reason"] == "conservative_storage_envelope"
        assert trace["production_edges"] == []
        assert logical == {"offset": 0, "rows": 4, "pitch": 32, "width": 24}
        padding = _fp32_bytes(8, range(4), range(6, 8))
        assert _reported_bytes(must).isdisjoint(padding)
        assert _reported_bytes(may) & padding == padding
        endpoint_contact = {byte + 128 for byte in _reported_bytes(fill_bounds["must"])}
        assert _reported_bytes(may).isdisjoint(endpoint_contact)
        relabels = [
            access for access in trace["accesses"] if access["op"] == ir.get_op("tile.set_validshape").name
        ]
        assert relabels and all(access["effect"] == "metadata" for access in relabels)
        assert all(access["physical_footprint"] is None for access in relabels)
        assert store["footprint"] == "unknown"
    else:
        assert footprint["reason"] == "proved_dense_store"


@pytest.mark.parametrize(
    "view",
    [
        "view = pl.tile.set_validshape(prior, 4, columns)",
        "narrow = pl.tile.set_validshape(prior, 4, 6)\n    view = pl.tile.set_validshape(prior, 4, 8)",
        "view = pl.tile.slice(prior, [4, 8], [0, 1])",
    ],
)
def test_dsa_rp_pitched_store_requires_exact_bounds(ascend_backend, view):
    program = _pitched_store_program(view, physical_shape="[4, 16]")
    trace, (old, _) = _explain_pair(program, "prior", "following")
    footprint = _store_access(trace, old)["physical_footprint"]
    assert footprint is not None and footprint["must"] is None and footprint["may"] is None
    assert not trace["production_edges"]


def test_dsa_rp_nested_store_footprint_uses_native_pitch_once(ascend_backend):
    program = _pitched_store_program(
        "mid = pl.tile.slice(prior, [5, 24], [1, 8])\n    view = pl.tile.slice(mid, [2, 8], [2, 8])",
        physical_shape="[8, 32]",
        output_shape="[2, 8]",
    )
    trace, (old, _) = _explain_pair(program, "prior", "following")
    store = _store_access(trace, old)
    footprint = store["physical_footprint"]
    assert footprint is not None
    assert store["memref_byte_offset"] == 384  # Auxiliary annotation uses the intermediate width of 24.
    assert footprint["logical_valid_rows"] == footprint["must"]
    assert footprint["must"] is not None
    assert footprint["must"] == {"offset": 448, "rows": 2, "pitch": 128, "width": 32}
    assert footprint["may"] is not None
    assert _reported_bytes(footprint["must"]) == _fp32_bytes(32, range(3, 5), range(16, 24))
    assert footprint["may"] == footprint["must"]
    (edge,) = trace["production_edges"]
    assert "windows" in edge and edge["windows"] == [(448, 480, 0, 128), (576, 608, 0, 128)]


@pytest.mark.parametrize(
    ("argument", "reason"),
    [
        (None, "conservative_storage_envelope"),
        (1, "inconsistent_subview_shape"),
        (3, "unproved_subview_validity"),
    ],
)
def test_dsa_rp_store_footprint_checks_explicit_subview_operands(
    ascend_backend, argument: int | None, reason: str
):
    program = _pitched_store_program(
        "view = pl.tile.slice(prior, [2, 8], [1, 8], valid_shape=[2, 6])",
        physical_shape="[4, 16]",
        output_shape="[2, 6]",
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = passes.init_mem_ref()(program)
        program = passes.materialize_semantic_aliases()(program)

    if argument is not None:
        # Keep the original types and MemRefs while changing the operands the
        # native emitter actually consumes.
        class ChangeSubviewOperand(ir.IRMutator):
            def visit_assign_stmt(self, op: ir.AssignStmt) -> ir.Stmt:
                call = op.value
                if not isinstance(call, ir.Call) or call.op.name != ir.get_op("tile.slice").name:
                    return super().visit_assign_stmt(op)
                args = list(call.args)
                args[argument] = ir.MakeTuple(
                    [ir.ConstInt(2, DataType.INDEX, op.span), ir.ConstInt(4, DataType.INDEX, op.span)],
                    op.span,
                )
                return ir.AssignStmt(op.var, ir.Call(call.op, args, call.type, call.span), op.span)

        program = ChangeSubviewOperand().visit_program(program)
    function = program.get_function("main")
    assert function is not None
    trace, (old, _) = _explain_function_pair(function, "prior", "following")
    footprint = _store_access(trace, old)["physical_footprint"]
    assert footprint is not None and footprint["reason"] == reason
    if argument is None:
        assert footprint["must"] is not None
        assert _reported_bytes(footprint["must"]) == _fp32_bytes(16, range(1, 3), range(8, 14))
    else:
        assert footprint["logical_valid_rows"] is None
        assert footprint["must"] is None and footprint["may"] is None


def test_dsa_rp_store_footprint_reports_static_elision(ascend_backend):
    program = _pitched_store_program("view = pl.tile.set_validshape(prior, 4, 0)")
    trace, (old, _) = _explain_pair(program, "prior", "following")
    footprint = _store_access(trace, old)["physical_footprint"]
    assert footprint is not None and footprint["reason"] == "statically_elided_store"
    logical, must, may = footprint["logical_valid_rows"], footprint["must"], footprint["may"]
    assert logical is not None and must is not None and may is not None
    assert _reported_bytes(logical) == _reported_bytes(must) == _reported_bytes(may) == set()

    allocated = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=True)
    pto = codegen.PTOCodegen().generate(allocated)
    assert pto.count("pto.tstore ") == 1


@pytest.mark.parametrize(
    ("view", "physical_shape", "output_shape", "reason"),
    [
        ("view = pl.tile.set_validshape(prior, 4, columns)", "[4, 8]", "[4, 8]", "non_static_tile_extents"),
        (
            "_narrow = pl.tile.set_validshape(prior, 4, 6)\n    view = prior",
            "[4, 8]",
            "[4, 8]",
            "ambiguous_validshape_update",
        ),
        ("view = prior", "[4096, 8]", "[4096, 8]", "store_descriptor_limit"),
        ("view = prior", "[4, 8]", "[4, 1073741824]", "store_descriptor_limit"),
    ],
)
def test_dsa_rp_store_footprint_records_unknown_bounds(
    ascend_backend, view, physical_shape, output_shape, reason
):
    program = _pitched_store_program(view, physical_shape=physical_shape, output_shape=output_shape)
    trace, (old, _) = _explain_pair(program, "prior", "following")
    footprint = _store_access(trace, old)["physical_footprint"]
    assert footprint is not None and footprint["reason"] == reason
    assert footprint["must"] is None and footprint["may"] is None


def test_dsa_rp_store_footprint_caps_slice_provenance(ascend_backend):
    prior = "prior"
    slices = []
    for depth in range(17):
        view = "view" if depth == 16 else f"slice_{depth}"
        slices.append(f"{view} = pl.tile.slice({prior}, [4, 8], [0, 0])")
        prior = view
    program = _pitched_store_program("\n    ".join(slices))
    trace, (old, _) = _explain_pair(program, "prior", "following")
    footprint = _store_access(trace, old)["physical_footprint"]
    assert footprint is not None and footprint["reason"] == "view_depth_limit"
    assert footprint["must"] is None and footprint["may"] is None


@pytest.mark.parametrize("empty", [False, True])
def test_dsa_rp_store_footprint_rejects_boxed_layout(ascend_backend, empty):
    program = _pitched_store_program(
        "view = pl.tile.set_validshape(prior, 16, 0)" if empty else "view = prior",
        physical_shape="[16, 16]",
        output_shape="[16, 16]",
        source_annotation=(
            ": pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec, "
            "pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)]"
        ),
    )
    trace, (old, _) = _explain_pair(program, "prior", "following")
    footprint = _store_access(trace, old)["physical_footprint"]
    assert footprint is not None and footprint["reason"] == "unsupported_tile_layout"
    assert footprint["must"] is None and footprint["may"] is None


@pytest.mark.parametrize(
    ("ascend_backend", "enable_buffer_ir", "reason"),
    [
        (BackendType.Ascend910, False, "proved_block_aligned_store"),
        (BackendType.Ascend910, True, "buffer_ir_selected"),
        (BackendType.Ascend950, False, "unsupported_target"),
    ],
    indirect=["ascend_backend"],
)
def test_dsa_rp_store_footprint_uses_a2a3_tile_contract(ascend_backend, enable_buffer_ir, reason):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, src: pl.Tensor[[4, 16], pl.FP32], dst: pl.InOut[pl.Tensor[[4, 8], pl.FP32]]
        ) -> pl.Tensor[[4, 8], pl.FP32]:
            prior = pl.load(src, [0, 0], [4, 16], target_memory=pl.Mem.Vec)
            view = pl.tile.slice(prior, [4, 8], [0, 0])
            a = pl.store(view, [0, 0], dst)
            following = pl.tile.full([4, 8], dtype=pl.FP32, value=1.0)
            return pl.store(following, [0, 0], a)

    before = _run_default_dsa_rp_to_allocation(Before, enable_buffer_ir=enable_buffer_ir, allocate=False)
    function = before.get_function("main")
    assert function is not None
    trace, (old, _) = _explain_function_pair(function, "prior__ssa_v0", "following__ssa_v0")
    assert trace["buffer_ir_selected"] == enable_buffer_ir
    footprint = _store_access(trace, old)["physical_footprint"]
    assert footprint is not None and footprint["reason"] == reason
    if reason == "proved_block_aligned_store":
        assert trace["edge_origin"] == "directional_windows"
    else:
        assert not trace["production_edges"]
        assert footprint["must"] is None and footprint["may"] is None


@pytest.mark.parametrize(
    ("rows", "buffer_ir", "priced", "fallbacks", "forward_reason"),
    [
        (4, True, False, 0, "no_exact_handoff"),
        (4, False, True, 0, "candidate"),
        (16, False, True, 0, "candidate"),
        (17, False, False, 1, "candidate"),
        (31, False, False, 1, "candidate"),
        (32, False, False, 1, "access_analysis_limit"),
    ],
)
def test_pitched_store_bounds_and_pricing_limits(
    ascend_backend, rows: int, buffer_ir: bool, priced: bool, fallbacks: int, forward_reason: str
):
    """An exact read can exceed the fragment-pair or per-root work limit."""
    function = _parse_function(f"""
@pl.function(type=pl.FunctionType.AIV)
def main(src: pl.Tensor[[32,16], pl.FP32], dst: pl.InOut[pl.Tensor[[32,8], pl.FP32]]):
    prior = pl.load(src, [0,0], [32,16], target_memory=pl.Mem.Vec)
    view = pl.tile.slice(prior, [{rows},8], [0,0])
    out = pl.store(view, [0,0], dst)
    following = pl.tile.full([32,8], dtype=pl.FP32, value=1.0)
    return pl.store(following, [0,0], out)
""")
    program = ir.Program([function], "main", function.span)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=buffer_ir, allocate=False)
    fn = before.get_function("main")
    assert fn is not None
    trace, (old, new) = _explain_function_pair(fn, "prior__ssa_v0", "following__ssa_v0")
    footprint = _store_access(trace, old)["physical_footprint"]
    assert footprint is not None
    bounds = None if buffer_ir else {"offset": 0, "rows": rows, "pitch": 64, "width": 32}
    assert footprint["must"] == footprint["may"] == bounds
    assert trace["directional_proofs"][0]["reason"] == forward_reason
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=buffer_ir):
        decision = testing.get_dsa_allocation_decision(fn, program=before)
    edges = decision["production_edges"]
    assert edges is not None and edges == trace["production_edges"]
    assert len(edges) == int(priced)
    placement = decision["placement"]
    work = placement["recognition_work"]
    assert work is not None and work["bounded_analysis_fallbacks"] == fallbacks
    offsets, objective = placement["selected_offsets"], placement["objective"]
    assert offsets is not None and objective is not None and objective["reuse_cost"] == 0
    # Compare the actual intervals, allowing the solver to break ties either way.
    overlaps = any(
        offsets[old] + 64 * row < offsets[new] + 1024 and offsets[new] < offsets[old] + 64 * row + 32
        for row in range(rows)
    )
    assert overlaps != priced


def _assert_operand_role_handoff(handoff, ids, old_op, new_op, expected):
    matching = [
        edge
        for edge in handoff["production_edges"]
        if (edge["first_interval"], edge["second_interval"]) == ids
    ]
    if not expected:
        assert not matching
        return
    assert [edge["cost"] for edge in matching] == [1]
    assert handoff["edge_origin"] == "operand_roles"
    direction = handoff["operand_role_direction"]
    assert direction is not None and direction["reason"] == "candidate"
    (witness,) = [w for w in direction["witnesses"] if w["reason"] == "candidate"]
    earlier, later = (handoff["accesses"][witness[key]] for key in ("old_access", "new_access"))
    assert (earlier["op"], later["op"]) == (ir.get_op(old_op).name, ir.get_op(new_op).name)
    assert (earlier["footprint"], later["footprint"]) == ("exact", "exact")
    assert witness["local_intersection"] == "proved_at_equal_bases"


@pytest.mark.parametrize("enable_buffer_ir", [False, True])
@pytest.mark.parametrize(("rows", "dst_cols", "src_cols"), [(8, 8, 8), (7, 8, 8), (8, 4, 8), (8, 8, 4)])
def test_dsa_rp_explains_column_broadcast_operands(
    ascend_backend, enable_buffer_ir, rows, dst_cols, src_cols
):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, inp: pl.Tensor[[8, 8], pl.FP32], values: pl.Tensor[[1, 8], pl.FP32],
             scratch: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
             out: pl.Out[pl.Tensor[[8, 8], pl.FP32]]
    ) -> tuple[pl.Tensor[[8, 8], pl.FP32], pl.Tensor[[8, 8], pl.FP32]]:
        prior = pl.load(inp, [0, 0], [8, 8], target_memory=pl.Mem.Vec)
        stored = pl.store(prior, [0, 0], scratch)
        descriptor = pl.load(inp, [0, 0], [8, 8], valid_shape=[{rows}, {dst_cols}], target_memory=pl.Mem.Vec)
        source = pl.load(values, [0, 0], [1, 8], valid_shape=[1, {src_cols}], target_memory=pl.Mem.Vec)
        expanded = pl.tile.col_expand(descriptor, source)
        return stored, pl.store(expanded, [0, 0], out)
""")
    by_shape, _ = _explain_pair(program, "descriptor", "expanded", enable_buffer_ir=enable_buffer_ir)
    by_source, _ = _explain_pair(program, "source", "expanded", enable_buffer_ir=enable_buffer_ir)
    handoff, ids = _explain_pair(program, "prior", "expanded", enable_buffer_ir=enable_buffer_ir)
    assert not by_shape["buffer_ir_selected"]
    assert by_source["pair_gate"] != "eligible"
    op = ir.get_op("tile.col_expand").name
    descriptor, expanded = [access for access in by_shape["accesses"] if access["op"] == op]
    assert (descriptor["operand_role"], descriptor["effect"], descriptor["footprint"]) == (
        "shape_descriptor",
        "metadata",
        "none",
    )
    assert descriptor["byte_size"] is None
    source, _ = [access for access in by_source["accesses"] if access["op"] == op]
    assert (source["index"], source["operand_role"], source["effect"]) == (1, "payload", "read")
    assert source["footprint"] == ("exact" if dst_cols == src_cols == 8 else "unknown")
    assert (expanded["position"], expanded["operand_role"], expanded["issue_pipe"]) == (
        "result",
        "result",
        "V",
    )
    full_write = rows == dst_cols == src_cols == 8
    assert expanded["first_write_coverage"] == ("proved" if full_write else "unknown")
    assert expanded["byte_size"] == (256 if full_write else None)
    _assert_operand_role_handoff(handoff, ids, "tile.store", "tile.col_expand", full_write)
    if full_write:
        # A metadata-only use leaves the storage lifetime established by the
        # allocation plan intact, including the broadcast's write point.
        assert by_shape["edge_origin"] == "none"
        assert by_shape["pair_gate"] == "overlapping_lifetimes"
        assert by_shape["operand_role_direction"] is None
        allocated = _run_default_dsa_rp_to_allocation(
            program, enable_buffer_ir=enable_buffer_ir, allocate=True
        )
        ranges = _tile_ranges(allocated)
        assert not _overlap(ranges["prior__ssa_v0"], ranges["expanded__ssa_v0"])


@pytest.mark.parametrize("mode", ["independent", "shared", "fence", "partial", "opposite", "all_lanes"])
def test_dsa_rp_gather_shadow_requires_independent_same_path(ascend_backend, mode):
    source = "prior" if mode == "shared" else "source"
    if mode == "partial":
        source = "view"
    setup = "view = pl.tile.set_validshape(source, 1, 32)" if mode == "partial" else ""
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)" if mode == "fence" else ""
    pattern = "P1111" if mode == "all_lanes" else "P1010"
    output_width = 64 if mode == "all_lanes" else 32
    if mode == "opposite":
        handoff = """if flag:
        stored = pl.store(prior, [0, 0], first)
    else:
        result = pl.tile.gather_mask(source, pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        _done = pl.store(result, [0, 0], second)"""
    else:
        handoff = f"""stored = pl.store(prior, [0, 0], first)
    {barrier}
    result = pl.tile.gather_mask({source}, pl.tile.MaskPattern.{pattern}, output_dtype=pl.INT32)
    _done = pl.store(result, [0, 0], second)"""
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(first: pl.Out[pl.Tensor[[1, 64], pl.FP32]], second: pl.Out[pl.Tensor[[1, {output_width}], pl.INT32]],
         flag: pl.Scalar[pl.BOOL]):
    source = pl.tile.full([1, 64], dtype=pl.FP32, value=1.0)
    prior = pl.tile.full([1, 64], dtype=pl.FP32, value=2.0)
    {setup}
    {handoff}
""")
    assert isinstance(function, ir.Function)
    proof, _ = _explain_pair(ir.Program([function], "main", function.span), "prior", "result")
    shadows = [
        witness["shadow_windows"]
        for direction in proof["directional_proofs"]
        for witness in direction["witnesses"]
        if not direction["loop_carried"]
    ]
    if mode == "independent":
        assert [(0, 256, 0, 128)] in shadows
    else:
        assert not any(shadows)


def test_sliced_gather_explanation_preserves_production_edges(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self, picked: pl.Out[pl.Tensor[[1, 32], pl.INT32]], out: pl.Out[pl.Tensor[[1, 32], pl.INT32]]
        ) -> tuple[pl.Tensor[[1, 32], pl.INT32], pl.Tensor[[1, 32], pl.INT32]]:
            source = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0)
            sliced = pl.tile.slice(source, [1, 64], [0, 0])
            gathered = pl.tile.gather_mask(sliced, pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
            stored = pl.store(gathered, [0, 0], picked)
            flags = pl.tile.full([1, 32], dtype=pl.INT32, value=1)
            return stored, pl.store(flags, [0, 0], out)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        initialized = passes.materialize_semantic_aliases()(passes.init_mem_ref()(Before))
    fn = next(iter(initialized.functions.values()))
    proof, (gathered, flags) = _explain_function_pair(fn, "gathered", "flags")
    batch = testing.explain_dsa_reuse_penalties_batch(fn, [(flags, gathered), (gathered, flags)])
    assert batch[0] == batch[1] == proof
    assert any(
        access["interval"] == gathered
        and access["physical_footprint"]
        and access["physical_footprint"]["reason"] == "proved_alternating_gather_result"
        for access in proof["accesses"]
    )


def test_loop_extended_lifetime_blocks_equal_point_reuse(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, dst: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
            source = pl.tile.full([8, 32], dtype=pl.FP32, value=1.0)
            for _i in pl.range(3):
                _stored = pl.store(source, [0, 0], dst)
                _following = pl.tile.full([8, 32], dtype=pl.FP32, value=2.0)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP):
        function = next(iter(passes.init_mem_ref()(Before).functions.values()))
    proof, (old, new) = _explain_function_pair(function, "source", "_following")
    intervals = testing.get_dsa_allocation_plan(function)["intervals"]
    assert intervals[old]["last_use_point"] == intervals[new]["def_point"]
    assert not intervals[old]["read_before_write_input"]
    assert proof["pair_gate"] == "overlapping_lifetimes"
    assert not proof["production_edges"]


@pytest.mark.parametrize("columns", [32, 64])
@pytest.mark.parametrize("narrow", [False, True])
def test_dsa_rp_gather_result_slice_footprint(ascend_backend, columns, narrow):
    view = f"view = pl.tile.set_validshape(sliced, 1, {columns // 2})" if narrow else "view = sliced"
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(dst: pl.Out[pl.Tensor[[1, {columns // 2}], pl.INT32]]):
    source = pl.tile.full([1, {columns * 2}], dtype=pl.FP32, value=1.0)
    sliced = pl.tile.slice(source, [1, {columns}], [0, 0])
    {view}
    result = pl.tile.gather_mask(view, pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
    return pl.store(result, [0, 0], dst)
""")
    assert isinstance(function, ir.Function)
    trace, (_, result) = _explain_pair(ir.Program([function], "main", function.span), "source", "result")
    (write,) = [a for a in trace["accesses"] if a["interval"] == result and a["op"] == "tile.gather_mask"]
    footprint = write["physical_footprint"]
    if narrow:
        assert footprint is None
    else:
        assert footprint is not None and footprint["reason"] == "proved_alternating_gather_result"
        assert footprint["must"] is not None
        assert _reported_bytes(footprint["must"]) == set(range(columns * 2))
        assert footprint["must"] == footprint["may"]


@pytest.mark.parametrize("enable_buffer_ir", [False, True])
@pytest.mark.parametrize(
    ("columns", "pattern", "width"), [(64, "P1010", 32), (32, "P1010", 32), (64, "P1111", 64)]
)
def test_dsa_rp_explains_fixed_mask_gather_operands(
    ascend_backend, enable_buffer_ir, columns, pattern, width
):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, inp: pl.Tensor[[1, 64], pl.FP32], picked: pl.Out[pl.Tensor[[1, {width}], pl.INT32]],
             out: pl.Out[pl.Tensor[[1, {width}], pl.INT32]]
    ) -> tuple[pl.Tensor[[1, {width}], pl.INT32], pl.Tensor[[1, {width}], pl.INT32]]:
        source = pl.load(inp, [0, 0], [1, 64], valid_shape=[1, {columns}], target_memory=pl.Mem.Vec)
        gathered = pl.tile.gather_mask(source, pl.tile.MaskPattern.{pattern}, output_dtype=pl.INT32)
        stored = pl.store(gathered, [0, 0], picked)
        flags = pl.tile.full([1, {width}], pl.INT32, 1)
        return stored, pl.store(flags, [0, 0], out)
""")
    explanation, _ = _explain_pair(program, "source", "gathered", enable_buffer_ir=enable_buffer_ir)
    handoff, ids = _explain_pair(program, "gathered", "flags", enable_buffer_ir=enable_buffer_ir)
    assert not explanation["buffer_ir_selected"]
    assert explanation["pair_gate"] == "hard_separation"
    op = ir.get_op("tile.gather_mask").name
    source, gathered = [a for a in explanation["accesses"] if a["op"] == op]
    assert (source["index"], source["operand_role"], source["effect"]) == (0, "payload", "read")
    assert source["footprint"] == ("upper_bound" if columns == 64 else "unknown")
    assert (gathered["position"], gathered["operand_role"], gathered["dtype"]) == (
        "result",
        "result",
        "INT32",
    )
    assert gathered["first_write_coverage"] == ("proved" if columns == 64 else "unknown")
    assert gathered["byte_size"] == (width * 4 if columns == 64 else None)
    _assert_operand_role_handoff(handoff, ids, "tile.store", "tile.full", columns == 64)
    if columns == 64:
        allocated = _run_default_dsa_rp_to_allocation(
            program, enable_buffer_ir=enable_buffer_ir, allocate=True
        )
        ranges = _tile_ranges(allocated)
        assert not _overlap(ranges["gathered__ssa_v0"], ranges["flags__ssa_v0"])


@pytest.mark.parametrize(
    ("columns", "atomic", "reload", "expected"),
    [(64, 0, False, True), (32, 0, False, False), (64, 1, False, False), (64, 0, True, False)],
)
def test_dsa_rp_composes_gather_and_explicit_store(ascend_backend, columns, atomic, reload, expected):
    """One root needs both proofs. Neither can qualify a missing proof or a dependent reload."""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, inp: pl.Tensor[[1, 64], pl.FP32], picked: pl.Out[pl.Tensor[[1, 1, 32], pl.INT32]],
             other: pl.Tensor[[1, 1, 32], pl.INT32], out: pl.Out[pl.Tensor[[1, 32], pl.INT32]]
    ) -> pl.Tensor[[1, 32], pl.INT32]:
        source = pl.load(inp, [0, 0], [1, 64], valid_shape=[1, {columns}], target_memory=pl.Mem.Vec)
        gathered = pl.tile.gather_mask(source, pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
        stored: pl.Tensor[[1, 1, 32], pl.INT32] = pl._dump.call(
            "tile.store", [gathered, [0, 0, 0], picked, [1, 1, 32]],
            pl.Tensor[[1, 1, 32], pl.INT32], kwargs={{"atomic": {atomic}}})
        following: pl.Tile[[1, 32], pl.INT32, pl.Mem.Vec] = pl._dump.call(
            "tile.load", [{"stored" if reload else "other"}, [0, 0, 0], [1, 1, 32], [1, 1, 32]],
            pl.Tile[[1, 32], pl.INT32, pl.Mem.Vec], kwargs={{"target_memory": pl.Mem.Vec}})
        return pl.store(following, [0, 0], out)
""")
    report, _ = _explain_pair(program, "gathered", "following")
    assert report["pair_gate"] == "eligible"
    assert report["edge_origin"] == ("explicit_nd_store" if expected else "none")
    forward = report["explicit_store_directions"][0]
    if reload:
        (witness,) = forward["witnesses"]
        assert witness["explicit_store_rule"] == "placement_independent_store_reload"
    if expected:
        assert forward["reason"] == "candidate"
        assert report["legacy_directions"][0]["reason"] == "incomplete_old_accesses"
        assert forward["witnesses"]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("op", ["col_expand", "gather_mask"])
def test_dsa_rp_operand_role_proof_requires_supported_target(ascend_backend, op):
    operation = (
        "pl.tile.col_expand(prior, row)"
        if op == "col_expand"
        else "pl.tile.gather_mask(prior, pl.tile.MaskPattern.P1111)"
    )
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, inp: pl.Tensor[[8, 8], pl.FP32], values: pl.Tensor[[1, 8], pl.FP32],
             out: pl.Out[pl.Tensor[[8, 8], pl.FP32]]) -> pl.Tensor[[8, 8], pl.FP32]:
        prior = pl.load(inp, [0, 0], [8, 8], target_memory=pl.Mem.Vec)
        row = pl.load(values, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
        value = {operation}
        return pl.store(value, [0, 0], out)
""")
    trace, _ = _explain_pair(program, "prior", "value", enable_buffer_ir=True)
    accesses = [a for a in trace["accesses"] if a["op"] == ir.get_op(f"tile.{op}").name]
    assert len(accesses) == 2
    assert {a["operand_role"] for a in accesses} == {"not_evaluated"}
    assert {a["footprint"] for a in accesses} == {"unknown"}
    assert trace["operand_role_direction"] is None


def test_dsa_rp_mask_gather_result_alias_lacks_fresh_write_proof(ascend_backend):
    """Same-base source and result must never be used as a fresh destination."""
    program = pl.parse_program("""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, inp: pl.Tensor[[1, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]) -> pl.Tensor[[1, 64], pl.FP32]:
        source: pl.Tile[[1, 64], pl.FP32, pl.MemRef("same"), pl.Mem.Vec] = pl.load(inp, [0, 0], [1, 64])
        value: pl.Tile[[1, 64], pl.FP32, pl.MemRef("same"), pl.Mem.Vec] = pl.tile.gather_mask(
            source, pl.tile.MaskPattern.P1111)
        flags = pl.tile.full([1, 64], pl.FP32, 1.0)
        return pl.store(pl.tile.add(value, flags), [0, 0], out)
""")
    initialized = passes.init_mem_ref()(program)
    function = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(function)["intervals"]
    same = next(index for index, item in enumerate(intervals) if item["name"] == "source")
    flags = next(index for index, item in enumerate(intervals) if item["name"] == "flags")
    trace = testing.explain_dsa_reuse_penalties(function, same, flags)
    source, value = [
        access for access in trace["accesses"] if access["op"] == ir.get_op("tile.gather_mask").name
    ]
    assert source["base"] == value["base"]
    assert value["first_write_coverage"] == "unknown"
    assert value["footprint"] == "unknown"
    assert trace["edge_origin"] == "none"


@pytest.mark.parametrize("enable_buffer_ir", [False, True])
def test_dsa_rp_indexed_gather_stays_unknown_on_tile_and_selected_buffer(ascend_backend, enable_buffer_ir):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            table: pl.Tensor[[8, 64], pl.FP32],
            idx: pl.Tensor[[4, 32], pl.INT32],
            out: pl.InOut[pl.Tensor[[12, 64], pl.FP32]],
        ) -> pl.Tensor[[12, 64], pl.FP32]:
            source = pl.load(table, [0, 0], [8, 64], target_memory=pl.Mem.Vec)
            indices = pl.load(idx, [0, 0], [4, 32], target_memory=pl.Mem.Vec)
            scratch = pl.tile.create([4, 32], pl.INT32, target_memory=pl.Mem.Vec)
            gathered = pl.tile.gather(source, indices, scratch)
            out = pl.store(gathered, [0, 0], out)
            return pl.store(source, [4, 0], out)

    pre_allocation = _run_default_dsa_rp_to_allocation(
        Before, enable_buffer_ir=enable_buffer_ir, allocate=False
    )
    function = pre_allocation.get_function("main")
    assert function is not None
    inputs, _ = _explain_function_pair(function, "source__ssa_v0", "indices__ssa_v0")
    outputs, _ = _explain_function_pair(function, "scratch__ssa_v0", "gathered__ssa_v0")
    assert inputs["buffer_ir_selected"] == enable_buffer_ir
    assert outputs["buffer_ir_selected"] == enable_buffer_ir
    op = ir.get_op("tile.gather").name
    accesses = [a for trace in (inputs, outputs) for a in trace["accesses"] if a["op"] == op]
    assert {a["view"] for a in accesses} == {
        "source__ssa_v0",
        "indices__ssa_v0",
        "scratch__ssa_v0",
        "gathered__ssa_v0",
    }
    assert {a["effect"] for a in accesses} == {"unknown"}
    assert {a["first_write_coverage"] for a in accesses} == {"unknown", "not_applicable"}
    assert {a["footprint"] for a in accesses} == {"unknown"}
    assert {a["operand_role"] for a in accesses} == {"not_evaluated"}


@pytest.mark.parametrize("op_name", ["tile.create", "tensor.view"])
def test_no_access_operation_has_no_exact_pipe(ascend_backend, op_name):
    """Declarations cannot acquire a synthetic execution resource."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            output: pl.Tensor[[16, 16], pl.FP32],
            destination: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            created = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            viewed = pl.tensor.view(output, [16, 16])
            return pl.assemble(destination, pl.store(created, [0, 0], viewed), [0, 0])

    call = _find_call(Before, op_name)
    assert testing.get_execution_memory_access_evidence(op_name) == "no_access"
    assert testing.try_infer_pipe(call) is None


@pytest.mark.parametrize(
    "op_name",
    [
        "tile.matmul_acc",
        "tile.gemv_acc",
        "tile.batch_matmul_acc",
        "tile.tquant_mx_raw",
        "tile.tmov_x2zz",
        "tile.sel",
    ],
)
def test_executable_ops_declare_functional_access(op_name):
    """Executable ops expose their complete read/write contract to the recognizer."""
    assert testing.get_execution_memory_access_evidence(op_name) == "functional"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_dsa_rp_tracks_tmov_x2zz_write_workspace(ascend_backend):
    """X-to-ZZ source reads and workspace writes both block an inbound reuse."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[1, 32], pl.UINT8],
            input_b: pl.Tensor[[1, 96], pl.UINT8],
            output: pl.Out[pl.Tensor[[16, 2], pl.UINT8]],
        ) -> pl.Tensor[[16, 2], pl.UINT8]:
            source = pl.load(input_a, [0, 0], [1, 32], target_memory=pl.Mem.Vec)
            temporary = pl.tile.create([1, 96], pl.UINT8, target_memory=pl.Mem.Vec)
            moved = pl.tmov_x2zz(source, temporary, group_axis=1, dst_rows=16, dst_cols=2)
            _later = pl.load(input_b, [0, 0], [1, 96], target_memory=pl.Mem.Vec)
            return pl.store(moved, [0, 0], output)

    pairs = _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    for prior in ("source", "temporary"):
        assert frozenset((prior, "_later")) in pairs
        assert not _overlap(ranges[prior], ranges["_later"])


@pytest.fixture
def packed_fixpipe_store_program() -> ir.Program:
    return pl.parse_program("""
@pl.program
class PackedFixpipe:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(
        self,
        lhs: pl.Tensor[[32,64],pl.INT8],
        rhs: pl.Tensor[[64,32],pl.INT8],
        scale: pl.Tensor[[1,32],pl.UINT64],
        out: pl.Out[pl.Tensor[[32,32],pl.FP16]],
    ):
        packed: pl.Tile[[1,32], pl.UINT64, pl.Mem.Mat,
                        pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box)
                        ] = pl.load(scale,[0,0],[1,32],target_memory=pl.Mem.Mat)
        controls = pl.tile.move(packed,target_memory=pl.Mem.Scaling)
        a = pl.load(lhs,[0,0],[32,64],target_memory=pl.Mem.Mat)
        b = pl.load(rhs,[0,0],[64,32],target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(pl.tile.move(a,pl.Mem.Left),pl.tile.move(b,pl.Mem.Right))
        return pl.tile.store(acc,[0,0],out,pre_quant=controls)
""")


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
def test_packed_fixpipe_store_lowers_with_either_address_planner(
    ascend_backend, packed_fixpipe_store_program: ir.Program, planner: passes.MemoryPlanner
):
    with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
        allocated = PassManager(OptimizationStrategy.Default).run_passes(packed_fixpipe_store_program)
        properties = passes.IRPropertySet()
        properties.insert(passes.IRProperty.AllocatedMemoryAddr)
        passes.verify_properties(properties, allocated, "packed_fixpipe_store")
        pto = codegen.PTOCodegen().generate(allocated)
    assert isinstance(pto, str)
    store = next(line for line in pto.splitlines() if "pto.tstore ins(" in line)
    assert "loc=acc, dtype=i32" in store and " fp " in store and "loc=scaling, dtype=ui64" in store
    assert "!pto.partition_tensor_view<32x32xf16>" in store

    if planner == passes.MemoryPlanner.DSA_RP:
        before = _run_default_dsa_rp_to_allocation(
            packed_fixpipe_store_program, enable_buffer_ir=False, allocate=False
        )
        function = before.get_function("kernel")
        assert function is not None
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            decision = testing.get_dsa_allocation_decision(function, program=before)
        assert decision["placement"]["status"] == "feasible"
        assert decision["placement"]["penalties"] == []
        assert (
            decision["production_edges"]
            == testing.recognize_dsa_reuse_penalties(function, reference_enumeration=True, program=before)
            == []
        )
        intervals = testing.get_dsa_allocation_plan(function)["intervals"]
        ids = {item["name"].split("__ssa")[0]: index for index, item in enumerate(intervals)}
        proof = testing.explain_dsa_reuse_penalties(function, ids["acc"], ids["controls"], program=before)
        # Both operations still lower to FIX even though the optional classifier
        # has no complete route for their Scaling operand.
        assert {
            (access["op"], access["issue_pipe"], access["resource"])
            for access in proof["accesses"]
            if access["op"] in {"tile.move", "tile.store"}
        } == {("tile.move", "FIX", "unknown"), ("tile.store", "FIX", "unknown")}


def test_matmul_acc_functional_access_does_not_poison_allocation(ascend_backend):
    """A full-access accumulator op preserves later edge recognition for its Acc allocation."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            target_input: pl.Tensor[[16, 16], pl.FP32],
            lhs_input: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            target = pl.load(target_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l1 = pl.load(lhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l0 = pl.tile.move(lhs_l1, target_memory=pl.Mem.Left)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            acc = pl.matmul(lhs_l0, rhs_l0)
            acc_updated = pl.matmul_acc(acc, lhs_l0, rhs_l0)
            _assembled = pl.tile.assemble(target, acc_updated, [0, 0])
            later_acc = pl.matmul(lhs_l0, rhs_l0)
            return pl.store(later_acc, [0, 0], output)

    assert frozenset(("acc", "later_acc")) in _recognized_pairs(Before)


def test_dsa_rp_places_on_chip_tile_parameter(ascend_backend):
    """Tile parameters are entry-live allocation identities, not body definitions."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            tile_param: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec],
        ) -> pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec]:
            result = pl.add(tile_param, tile_param)
            return result

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert set(ranges) >= {"tile_param", "result"}
    assert ranges["tile_param"][0] >= 0


def test_dsa_rp_recognizes_l1_to_l0_route(ascend_backend):
    """A Mat buffer drained to L0 is separated from a later inbound load."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            input_a: pl.Tensor[[16, 16], pl.BF16],
            input_b: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            prior_l0 = pl.tile.move(prior, target_memory=pl.Mem.Left)
            _later = pl.load(input_b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            result = pl.matmul(prior_l0, rhs_l0)
            return pl.store(result, [0, 0], output)

    assert frozenset(("prior", "_later")) in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["prior"], ranges["_later"])


def test_dsa_rp_recognizes_l0_to_l1_route(ascend_backend):
    """A full Acc-to-Mat assemble is separated from a later inbound load."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            target_input: pl.Tensor[[16, 16], pl.FP32],
            lhs_input: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            later_input: pl.Tensor[[16, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            target = pl.load(target_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l1 = pl.load(lhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l0 = pl.tile.move(lhs_l1, target_memory=pl.Mem.Left)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            source = pl.matmul(lhs_l0, rhs_l0)
            _assembled = pl.tile.assemble(target, source, [0, 0])
            _later = pl.load(later_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            return pl.store(source, [0, 0], output)

    # Assemble writes the target allocation in place, so the edge is keyed by
    # that allocation's representative rather than the SSA result name.
    assert frozenset(("target", "_later")) in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["_assembled"], ranges["_later"])


@pytest.mark.parametrize(
    ("ascend_backend", "expect_edge"),
    [(BackendType.Ascend910, False), (BackendType.Ascend950, True)],
    indirect=["ascend_backend"],
)
def test_dsa_rp_uses_backend_memory_graph_for_acc_to_vec_route(ascend_backend, expect_edge):
    """Acc-to-Vec is an A5 FIX route; A2/A3 must conservatively skip it.

    The probe is the later inbound load rather than the move's own consumer:
    `_moved`'s write is ordered before that consumer's read, so the read is its
    only maximal access. An unsupported route leaves `_moved` unpenalized
    entirely, which is what distinguishes the two targets.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            lhs_input: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            later_input: pl.Tensor[[16, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            lhs_l1 = pl.load(lhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l0 = pl.tile.move(lhs_l1, target_memory=pl.Mem.Left)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            product = pl.matmul(lhs_l0, rhs_l0)
            _moved = pl.tile.move(product, target_memory=pl.Mem.Vec)
            _consumed = pl.add(_moved, _moved)
            later = pl.load(later_input, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            return pl.store(later, [0, 0], output)

    pair = frozenset(("_moved", "later"))
    assert (pair in _recognized_pairs(Before)) is expect_edge


@pytest.mark.parametrize("consume_view", [False, True])
def test_dsa_rp_reinterpret_view_is_metadata_only(consume_view):
    """The view adds no access; an actual consumer still records the aliased base."""

    @pl.program
    class ConsumeView:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            viewed: pl.Tile[[64, 64], pl.INT32] = pl.tile.reinterpret_view(prior, dtype=pl.INT32)
            _consumed = pl.add(viewed, viewed)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    @pl.program
    class IgnoreView:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _viewed: pl.Tile[[64, 64], pl.INT32] = pl.tile.reinterpret_view(prior, dtype=pl.INT32)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    program = ConsumeView if consume_view else IgnoreView
    ranges = _tile_ranges(_plan_with_dsa_rp(program))
    assert ("_consumed" in ranges) is consume_view
    assert _overlap(ranges["prior"], ranges["next_value"]) is not consume_view


def test_dsa_rp_unit_edges_and_placement_are_deterministic():
    """Equivalent recognized relations receive equal priority deterministically."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            input_c: pl.Tensor[[64, 64], pl.FP32],
            input_d: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior_a = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _used_a = pl.add(prior_a, prior_a)
            prior_b = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _used_b = pl.add(prior_b, prior_b)
            _later_a = pl.load(input_c, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            later_b = pl.load(input_d, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(later_b, [0, 0], output)

    first = _plan_with_dsa_rp(Before)
    second = _plan_with_dsa_rp(Before)
    ir.assert_structural_equal(first, second)

    ranges = _tile_ranges(first)
    for prior in ("prior_a", "prior_b"):
        for later in ("_later_a", "later_b"):
            assert not _overlap(ranges[prior], ranges[later])


def _loop_placement_program(
    bounds: str = "0, 2",
    *,
    view: str = "pl.tile.set_validshape(ids, 4, 6)",
    before_loop: str = "",
    after_first_store: str = "",
    loop_kind: str = "range",
    extra_after_fills: str = "",
) -> ir.Program:
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(dense: pl.Out[pl.Tensor[[64, 16], pl.FP32]], indices: pl.Out[pl.Tensor[[64, 6], pl.INT32]],
         weights: pl.Out[pl.Tensor[[64, 6], pl.FP32]], step: pl.Scalar[pl.INDEX], pred: pl.Scalar[pl.BOOL]):
    {before_loop}
    for i in pl.{loop_kind}({bounds}):
        row = i * 4
        zeros = pl.tile.full([4, 16], dtype=pl.FP32, value=0.0)
        _zeros = pl.store(zeros, [row, 0], dense)
        {after_first_store}
        ids = pl.tile.full([4, 8], dtype=pl.INT32, value=0)
        ids_view = {view}
        _ids = pl.store(ids_view, [row, 0], indices)
        values = pl.tile.full([4, 8], dtype=pl.FP32, value=0.0)
        values_view = pl.tile.set_validshape(values, 4, 6)
        _values = pl.store(values_view, [row, 0], weights)
        {extra_after_fills}
""")
    assert isinstance(function, ir.Function)
    return ir.Program([function], "main", function.span)


def _loop_placement_input(program: ir.Program):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        initialized = passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))
    function = next(iter(initialized.functions.values()))
    intervals = testing.get_dsa_allocation_plan(function)["intervals"]
    ids = {record["name"]: index for index, record in enumerate(intervals)}
    return initialized, function, ids


def _bytes_in_spans(spans: list[tuple[int, int]] | None) -> set[int]:
    assert spans is not None
    return {byte for begin, end in spans for byte in range(begin, end)}


@pytest.mark.parametrize("bases", [(0, 0, 0), (0, 0, 32), (0, 0, 128), (0, 256, 384)])
def test_dsa_loop_placement_matches_per_byte_first_overwrite(ascend_backend, bases):
    _, function, ids = _loop_placement_input(_loop_placement_program())
    roots = [ids[name] for name in ("zeros", "ids", "values")]
    report = testing.explain_dsa_loop_placement(function, dict(zip(roots, bases, strict=True)))
    assert report["validation"] == "valid" and report["complete"]
    assert report["peak_vec_bytes"] == max(
        base + size for base, size in zip(bases, (256, 128, 128), strict=True)
    )
    assert report["loop"] is not None and report["loop"]["carried_status"] == "proved_same_worker_successor"
    assert len(report["local_data_flow"]) == 3

    # Independently assign each physical byte to the first later writer over
    # two iterations. Repeat for the guaranteed lanes and the allocation envelope.
    writes = [set(range(base, base + size)) for base, size in zip(bases, (256, 128, 128), strict=True)]
    reads = [writes[0], *[{base + byte for byte in _fp32_bytes(8, range(4), range(6))} for base in bases[1:]]]
    expected = {}
    for old, (must, may) in enumerate(zip(reads, writes, strict=True)):
        candidates = [("forward", new) for new in range(old + 1, len(roots))]
        candidates += [("carried", new) for new in range(len(roots))]
        for field, read in (("must", must), ("may", may)):
            first = {}
            for byte in read:
                for phase, new in candidates:
                    if byte in writes[new]:
                        first.setdefault((phase, new), set()).add(byte)
                        break
            for phase, new in candidates:
                expected[(old, phase, new, f"first_{field}")] = first.get((phase, new), set())
                expected[(old, phase, new, f"raw_{field}")] = read & writes[new]
    seen = set()
    for witness in report["witnesses"]:
        access = report["accesses"][witness["store_access"]]
        writer = report["accesses"][witness["write_access"]]
        key = (roots.index(access["interval"]), witness["phase"], roots.index(writer["interval"]))
        seen.add(key)
        for field in ("raw_must", "raw_may", "first_must", "first_may"):
            assert _bytes_in_spans(witness[field]) == expected[(*key, field)]
        if witness["first_overwrite"] == "excluded":
            assert witness["completion"] == "potentially_outstanding"
    assert seen == {key[:3] for key in expected}


@pytest.mark.parametrize(
    ("bounds", "status", "phases"),
    [
        ("0, 0", "zero_trip", set()),
        ("0, 1", "single_trip", {"forward"}),
        ("0, 2", "proved_same_worker_successor", {"forward", "carried"}),
        ("worker, 16, step", "conditional_same_worker_successor", {"forward", "carried"}),
    ],
)
def test_dsa_loop_placement_conditions_on_a_same_worker_successor(ascend_backend, bounds, status, phases):
    _, function, ids = _loop_placement_input(
        _loop_placement_program(bounds, before_loop="worker = pl.tile.get_block_idx()")
    )
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(ids.values(), 0))
    assert report["validation"] == "valid" and report["complete"]
    assert report["loop"] is not None and report["loop"]["carried_status"] == status
    assert {item["phase"] for item in report["witnesses"]} == phases
    if bounds == "worker, 16, step":
        assert report["loop"]["trip_count"] is None
        assert "step > 0" in report["loop"]["carried_condition"]
        assert "uint64(stop) - uint64(i)" in report["loop"]["carried_condition"]


def test_dsa_loop_placement_cannot_assume_parallel_iterations_share_a_worker(ascend_backend):
    _, function, ids = _loop_placement_input(_loop_placement_program(loop_kind="parallel"))
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(ids.values(), 0))
    assert not report["complete"] and report["reason"] == "unknown_loop_scope"
    assert not report["witnesses"]


def test_dsa_loop_placement_leaves_iteration_dependent_views_unresolved(ascend_backend):
    _, function, ids = _loop_placement_input(
        _loop_placement_program(view="pl.tile.set_validshape(ids, 4, i + 4)")
    )
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(ids.values(), 0))
    assert report["validation"] == "valid" and not report["complete"]
    (store,) = [
        index
        for index, access in enumerate(report["accesses"])
        if access["interval"] == ids["ids"] and access["op"] == "tile.store"
    ]
    assert report["accesses"][store]["translated_may"] is None
    from_store = [w for w in report["witnesses"] if w["store_access"] == store]
    assert from_store and all(w["overlap"] == "unresolved" and w["phase"] == "forward" for w in from_store)


@pytest.mark.parametrize(
    ("lane", "first_bytes"),
    [("0", set(range(4, 128))), ("i", None)],
)
def test_dsa_loop_placement_preserves_partial_and_possible_same_root_interposition(
    ascend_backend, lane, first_bytes
):
    _, function, ids = _loop_placement_input(
        _loop_placement_program(after_first_store=f"pl.tile.write(zeros, [{lane}, 0], 1.0)")
    )
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(ids.values(), 0))
    assert report["validation"] == "valid"
    (handoff,) = [
        w
        for w in report["witnesses"]
        if w["phase"] == "forward"
        and report["accesses"][w["store_access"]]["interval"] == ids["zeros"]
        and report["accesses"][w["write_access"]]["interval"] == ids["ids"]
    ]
    assert _bytes_in_spans(handoff["raw_must"]) == set(range(128))
    if first_bytes is None:
        assert not report["complete"]
        assert handoff["first_must"] == [] and _bytes_in_spans(handoff["first_may"]) == set(range(128))
    else:
        assert _bytes_in_spans(handoff["first_must"]) == _bytes_in_spans(handoff["first_may"]) == first_bytes
    assert handoff["completion"] == "potentially_outstanding"


@pytest.mark.parametrize(
    ("fence", "completion"),
    [
        ("pl.system.barrier(pipe=pl.PipeType.ALL)", "proved_all_pipe_fence"),
        ("if pred:\n            pl.system.barrier(pipe=pl.PipeType.ALL)", "unknown_fence_guard"),
        ("pl.system.fence()", "unmodelled_sync"),
    ],
)
def test_dsa_loop_placement_keeps_completion_separate_from_first_overwrite(ascend_backend, fence, completion):
    _, function, ids = _loop_placement_input(_loop_placement_program(after_first_store=fence))
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(ids.values(), 0))
    assert report["validation"] == "valid"
    assert report["complete"] is (completion == "proved_all_pipe_fence")
    (handoff,) = [
        w
        for w in report["witnesses"]
        if w["phase"] == "forward"
        and report["accesses"][w["store_access"]]["interval"] == ids["zeros"]
        and report["accesses"][w["write_access"]]["interval"] == ids["ids"]
    ]
    assert handoff["completion"] == completion
    assert _bytes_in_spans(handoff["first_must"]) == set(range(128))


@pytest.mark.parametrize(
    ("offset", "message"),
    [(0, "reserved range"), (257, "violates alignment"), (2**32, "exceeds pool capacity")],
)
def test_dsa_loop_placement_uses_allocator_reserve_alignment_and_capacity(ascend_backend, offset, message):
    initialized, function, ids = _loop_placement_input(
        _loop_placement_program(before_loop='_buf = pl.reserve_buffer(name="reserved", size=256)')
    )
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        addresses = _tile_ranges(passes.allocate_memory_addr()(initialized))
    native_bases = {index: addresses[name][0] for name, index in ids.items()}
    native = testing.explain_dsa_loop_placement(function, native_bases)
    assert native["validation"] == "valid"
    assert native["peak_vec_bytes"] == max(sum(addresses[name]) for name in ids)
    invalid = testing.explain_dsa_loop_placement(function, {**native_bases, ids["zeros"]: offset})
    assert invalid["validation"] == "invalid" and not invalid["witnesses"]
    assert any(message in error for error in invalid["validation_errors"])


def test_dsa_loop_placement_rejects_incomplete_unknown_and_conflicting_offsets(ascend_backend):
    _, function, ids = _loop_placement_input(
        _loop_placement_program(extra_after_fills="_live = pl.add(zeros, zeros)")
    )
    bases = dict.fromkeys(ids.values(), 0)
    for offsets, message in [
        ({}, "has no offset"),
        ({**bases, 999: 0}, "unknown interval"),
        ({**bases, ids["zeros"]: -1}, "nonnegative integers"),
        (bases, "hard-conflicting buffers"),
    ]:
        report = testing.explain_dsa_loop_placement(function, offsets)
        assert report["validation"] == "invalid" and not report["witnesses"]
        assert any(message in error for error in report["validation_errors"])


def test_dsa_loop_placement_caps_mapping_before_conversion(ascend_backend):
    _, function, _ = _loop_placement_input(_loop_placement_program())
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(range(33), 0))
    assert not report["complete"] and report["reason"] == "vec_root_limit"
    assert report["validation"] == "not_evaluated"


def _many_loop_accesses(roots: int, rows: int, *, repeats: int = 1) -> ir.Program:
    body = []
    for index in range(roots):
        body.append(f"tile_{index} = pl.tile.full([{rows}, 8], dtype=pl.FP32, value=0.0)")
        if rows != 1:
            body.append(f"view_{index} = pl.tile.set_validshape(tile_{index}, {rows}, 6)")
        value = f"tile_{index}" if rows == 1 else f"view_{index}"
        body.extend(f"pl.store({value}, [0, 0], dst)" for _ in range(repeats))
    statements = "\n        ".join(body)
    cols = 8 if rows == 1 else 6
    function = pl.parse(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(dst: pl.Out[pl.Tensor[[{rows}, {cols}], pl.FP32]]):
    for i in pl.range(2):
        {statements}
""")
    assert isinstance(function, ir.Function)
    return ir.Program([function], "main", function.span)


def test_dsa_loop_placement_records_exactly_64_accesses(ascend_backend):
    # One fill and 63 reads fit the recorder independently of MAT limits.
    _, function, ids = _loop_placement_input(_many_loop_accesses(1, 1, repeats=63))
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(ids.values(), 0))
    assert report["validation"] == "valid"
    assert len(report["accesses"]) == 64


@pytest.mark.parametrize(
    ("roots", "rows", "repeats", "reason", "validation"),
    [
        (33, 1, 1, "vec_root_limit", "not_evaluated"),
        (1, 1, 64, "loop_access_limit", "not_evaluated"),
        (2, 33, 1, "spans_per_access_limit", "valid"),
        (16, 1, 1, "witness_limit", "valid"),
        (10, 32, 1, "segment_comparison_limit", "valid"),
    ],
)
def test_dsa_loop_placement_reports_budget_exhaustion(
    ascend_backend, roots, rows, repeats, reason, validation
):
    _, function, ids = _loop_placement_input(_many_loop_accesses(roots, rows, repeats=repeats))
    # Pass at most 32 bases so the root-limit case exercises IR preflight.
    offsets = {index: 0 for index in list(ids.values())[:32]}
    report = testing.explain_dsa_loop_placement(function, offsets)
    assert report["validation"] == validation
    assert not report["complete"] and report["reason"] == reason
    if reason == "witness_limit":
        assert len(report["witnesses"]) == 256
    elif reason == "spans_per_access_limit":
        (store, _) = [access for access in report["accesses"] if access["op"] == "tile.store"]
        assert store["translated_must"] is None and store["translated_may"] == [(0, rows * 32)]


def test_dsa_loop_placement_rejects_staggered_in_place_alias(ascend_backend):
    # The add admits exact base reuse, but a staggered overwrite could corrupt
    # bytes its own operands still need. The loop roots are irrelevant
    # to this strict placement check.
    prelude = (
        "prior = pl.tile.full([4, 16], dtype=pl.FP32, value=1.0)\n"
        "    doubled = pl.add(prior, prior)\n"
        "    pl.store(doubled, [0, 0], dense)"
    )
    _, function, ids = _loop_placement_input(_loop_placement_program(before_loop=prelude))
    plan = testing.get_dsa_allocation_plan(function)
    assert ("prior", "doubled") in plan["same_base_or_disjoint"]
    report = testing.explain_dsa_loop_placement(
        function, {**dict.fromkeys(ids.values(), 0), ids["doubled"]: 32}
    )
    assert report["validation"] == "invalid"
    assert any("different base addresses" in error for error in report["validation_errors"])


def test_dsa_loop_placement_does_not_qualify_writes_around_unmodelled_effects(ascend_backend):
    # This nested call is outside the statement-level access inventory.
    program = _loop_placement_program(after_first_store="_scalar = pl.tile.read(zeros, [0, 0]) + 1.0")
    _, function, ids = _loop_placement_input(program)
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(ids.values(), 0))
    assert report["validation"] == "valid"
    assert report["reason"] == "unmodelled_loop_effect" and not report["complete"]
    assert not report["witnesses"]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_dsa_loop_placement_requires_a2a3_tile_lowering(ascend_backend):
    _, function, ids = _loop_placement_input(_loop_placement_program())
    report = testing.explain_dsa_loop_placement(function, dict.fromkeys(ids.values(), 0))
    assert report["reason"] == "unsupported_lowering" and not report["complete"]
    assert not report["witnesses"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("name", ["hc_head_rms", "qproj_dequant_rms_nope_rope"])
def test_dsa_rp_catalogue_pipeline_placements(ascend_backend, name):
    """Replay the pre-allocation A2/A3 Tile IR from the pypto-lib production kernels."""
    fixture = Path(__file__).parent / "fixtures" / "dsa" / f"{name}.msgpack.gz"
    function = core_ir.deserialize(gzip.decompress(fixture.read_bytes()))
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "capture", function.span)
    before = core_ir.serialize(program)
    report = inspect_program(program, function.name, explain_placement=True)
    assert core_ir.serialize(program) == before
    assert "placement" in report
    placement = report["placement"]
    offsets = placement["selected_offsets"]
    assert offsets is not None and offsets.keys() == placement["buffers"].keys()
    assert placement["status"] == "feasible"
    assert placement["objective"] is not None
    contributions = [edge["contribution"] for edge in placement["penalties"]]
    assert sum(cost for cost in contributions if cost is not None) == placement["objective"]["reuse_cost"]
    assert None not in contributions

    removed = {edge["intervals"] for edge in placement["separations"] if not edge["effective"]}
    assert all(
        edge["reasons"] == ["pipeline_stage"] for edge in placement["separations"] if not edge["effective"]
    )
    relaxations = {edge["intervals"]: edge for edge in placement["relaxations"]}
    turnovers = {
        frozenset((witness["terminal_interval"], witness["initial_interval"])): witness
        for witness in placement["pipeline_turnovers"]
    }
    eligible = set(placement["eligible_pipeline_pairs"])
    assert set(relaxations) == removed <= eligible
    assert placement["strict_attempt"] is not None
    if name == "hc_head_rms":
        assert placement["strict_attempt"]["status"] in ("no_fit", "search_exhausted")
        assert placement["relaxed_attempt"] is not None
        assert placement["relaxed_attempt"]["status"] == "feasible"
        assert len(eligible) == len(relaxations) == 512
        assert len(turnovers) == 2
        assert {witness["guard_value"] for witness in turnovers.values()} == {False, True}
        assert placement["active_pipeline_pairs"] == 20
        assert placement["objective"]["reuse_cost"] == 20
    else:
        assert placement["strict_attempt"]["status"] == "feasible"
        assert placement["relaxed_attempt"] is None
        assert len(eligible) == 360 and not removed
        assert not turnovers
        assert placement["active_pipeline_pairs"] == 0
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        intervals = testing.get_dsa_allocation_plan(function)["intervals"]
        pairs = [(1, 33), (6, 37)] if name == "hc_head_rms" else [(5, 28), (7, 48)]
        roots = {}
        for first, second in pairs:
            why = testing.explain_dsa_reuse_penalties(function, first, second, program=program)
            assert why["production_edges"] == report["production_edges"]
            edge = next(
                edge
                for edge in placement["penalties"]
                if (edge["first_interval"], edge["second_interval"]) == (first, second)
            )
            assert edge["windows"] == [] and edge["contribution"] == 0
            if name == "hc_head_rms":
                assert why["separations"] == ["pipeline_stage"]
                assert relaxations[first, second] == {
                    "intervals": (first, second),
                    "weight": 2,
                    "reason": "guarded_scratch_handoff",
                }
                assert edge["weight"] == 2 and edge["strict_origin"] is None and edge["strict_weight"] is None
                turnover = turnovers[frozenset((first, second))]
                assert turnover["stages"] == (3, 0)
                for role, op, position in (
                    ("terminal", ir.get_op("tile.row_sum").name, "argument"),
                    ("initial", ir.get_op("tile.load").name, "result"),
                ):
                    site = turnover["terminal_site"] if role == "terminal" else turnover["initial_site"]
                    interval = (
                        turnover["terminal_interval"] if role == "terminal" else turnover["initial_interval"]
                    )
                    assert any(
                        (access["statement"], access["expression"], access["index"]) == site
                        and access["interval"] == interval
                        and access["op"] == op
                        and access["position"] == position
                        and turnover["crossed_loop"] in access["loops"]
                        for access in why["accesses"]
                    )
            else:
                assert why["edge_origin"] == "dynamic_store"
                (event,) = why["activations"]
                assert event["iteration"] == "next_iteration" and event["window"] is None
                assert event["crossed_loop"] is not None
                outgoing = why["accesses"][event["old_access"]]
                incoming = why["accesses"][event["new_access"]]
                assert outgoing["op"] == "tile.store" and event["crossed_loop"] in outgoing["loops"]
                assert incoming["op"] == "tile.load" and event["crossed_loop"] in incoming["loops"]
                assert edge["strict_origin"] == "dynamic_store"
                assert edge["weight"] == edge["strict_weight"] == 1
                assert any(
                    (e["first_interval"], e["second_interval"], e["cost"]) == (first, second, 1)
                    for e in why["production_edges"]
                )
            for interval in (first, second):
                (roots[interval],) = {a["base"] for a in why["accesses"] if a["interval"] == interval}
        # Unrolled stages reuse SSA name hints. Follow each interval's own allocation root.
        assert all(intervals[i]["name"] == buffer["name"] for i, buffer in placement["buffers"].items())
        targets = {(intervals[i]["name"], root) for i, root in roots.items()}
        # Pair tracing borrows the finalized frontiers. A subsequent run without
        # a recorder must see exactly the same edges, work counts and placement.
        assert (
            testing.recognize_dsa_reuse_penalties(function, reference_enumeration=True, program=program)
            == report["production_edges"]
        )
        replay = testing.get_dsa_allocation_decision(function, program)
        assert replay["production_edges"] == report["production_edges"]
        assert replay["placement"] == placement
        assert core_ir.serialize(program) == before
        ranges = _tile_ranges(passes.allocate_memory_addr()(program), roots_by_name=targets)
        assert {i: ranges[root][0] for i, root in roots.items()} == {i: offsets[i] for i in roots}
        for first, second in pairs:
            assert not _overlap(ranges[roots[first]], ranges[roots[second]])


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize("mode", ["scratch", "payload"])
def test_dsa_rp_pipeline_turnover_uses_terminal_shared_workspace(ascend_backend, mode):
    tail = {
        "scratch": "",
        "payload": "        lane = pl.tile.read(workspace, [0, 0])\n"
        "        maximum = pl.tile.adds(maximum, lane)\n",
    }[mode]
    function = _parse_function(f"""\
@pl.function(type=pl.FunctionType.AIV)
def main(x: pl.Tensor[[32, 512], pl.FP32], out: pl.Out[pl.Tensor[[4, 1], pl.FP32]]):
    accum = pl.tile.full([4, 1], dtype=pl.FP32, value=0.0)
    for i, (running,) in pl.pipeline(8, stage=2, init_values=(accum,)):
        data = pl.load(x, [i * 4, 0], [4, 512], target_memory=pl.Mem.Vec)
        workspace = pl.tile.create([4, 512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        total = pl.tile.row_sum(data, workspace)
        alias = pl.tile.reshape(workspace, [4, 512])
        maximum = pl.tile.row_max(data, alias)
{tail}        accum = pl.yield_(pl.tile.add(running, pl.tile.add(total, maximum)))
    return pl.store(accum, [0, 0], out)
""")
    program = ir.Program([function], "main", function.span)
    before = _run_default_dsa_rp_to_allocation(program, enable_buffer_ir=False, allocate=False)
    fn = before.get_function("main")
    assert fn is not None
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        decision = testing.get_dsa_allocation_decision(fn, program=before)
    placement = decision["placement"]
    assert placement["status"] == "feasible"
    assert placement["strict_attempt"] is not None and placement["strict_attempt"]["status"] == "feasible"
    assert placement["relaxed_attempt"] is None and not placement["relaxations"]
    turnovers = placement["pipeline_turnovers"]
    assert bool(turnovers) == (mode == "scratch")
    for turnover in turnovers:
        old, new = turnover["terminal_interval"], turnover["initial_interval"]
        assert tuple(sorted((old, new))) in placement["eligible_pipeline_pairs"]
        trace = testing.explain_dsa_reuse_penalties(fn, old, new, program=before)
        assert trace["production_edges"] == decision["production_edges"]
        workspace_uses = [
            access
            for access in trace["accesses"]
            if access["position"] == "argument" and access["interval"] == old
        ]
        assert {use["op"] for use in workspace_uses} >= {"tile.row_sum", "tile.row_max"}
        (terminal,) = [
            use
            for use in workspace_uses
            if (use["statement"], use["expression"], use["index"]) == turnover["terminal_site"]
        ]
        assert terminal["op"] == "tile.row_max"
    assert decision["production_edges"] == testing.recognize_dsa_reuse_penalties(
        fn, reference_enumeration=True, program=before
    )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
@pytest.mark.parametrize(
    "mode",
    [
        "then_only",
        "else_only",
        "changing_guard",
        "equivalent_masks",
        "single_visit",
        "all_pipe_fence",
        "manual_sync",
        "later_scratch_payload",
        "nested_gm_write",
    ],
)
def test_dsa_rp_catalogue_requires_outstanding_recurrent_pipeline_scratch(ascend_backend, mode):
    fixture = Path(__file__).parent / "fixtures" / "dsa" / "hc_head_rms.msgpack.gz"
    function = core_ir.deserialize(gzip.decompress(fixture.read_bytes()))
    assert isinstance(function, ir.Function)
    sync = {
        "all_pipe_fence": "pl.system.barrier(pipe=pl.PipeType.ALL)",
        "manual_sync": "pl.system.fence()",
    }.get(mode)

    class ChangeStages(ir.IRMutator):
        changed = False

        def visit_for_stmt(self, op: ir.ForStmt) -> ir.Stmt:
            loop = op
            if loop.loop_var.name_hint != "kb__idx_v0":
                return super().visit_for_stmt(loop)
            self.changed = True
            zero = ir.ConstInt(0, DataType.INDEX, loop.span)
            stop = loop.stop
            body = loop.body
            if mode in {"then_only", "else_only", "changing_guard", "equivalent_masks"}:
                # At visits 0 and 4 the induction test flips. The exact-mask
                # case uses different predicates that select the same visits.
                stages = list(body.stmts.stmts)
                last_if = max(i for i, stmt in enumerate(stages) if isinstance(stmt, ir.IfStmt))
                for i, stmt in enumerate(stages):
                    if not isinstance(stmt, ir.IfStmt):
                        continue
                    if mode == "changing_guard":
                        condition = core_ir.Eq(loop.loop_var, zero, DataType.BOOL, loop.span)
                    elif mode == "equivalent_masks" and i == last_if:
                        condition = core_ir.Eq(loop.loop_var, loop.loop_var, DataType.BOOL, loop.span)
                    else:
                        condition = core_ir.ConstBool(mode != "else_only", loop.span)
                    stages[i] = ir.IfStmt(
                        condition, stmt.then_body, stmt.else_body, stmt.return_vars, stmt.span
                    )
                assert sum(isinstance(stmt, ir.IfStmt) for stmt in stages) == 4
                body = body.with_stmts(stages)
                stop = ir.ConstInt(8, DataType.INDEX, loop.span)
            elif mode == "single_visit":
                stop = ir.ConstInt(4, DataType.INDEX, loop.span)
            elif mode in {"later_scratch_payload", "nested_gm_write"}:
                # Preserve the stage pattern and insert an assignment after
                # the last reduction on only the true guard side.
                stages = list(body.stmts.stmts)
                last_if = max(i for i, stmt in enumerate(stages) if isinstance(stmt, ir.IfStmt))
                stage = stages[last_if]
                assert isinstance(stage, ir.IfStmt)
                indices = ir.MakeTuple([zero, zero], loop.span)
                assignments = [
                    stmt for stmt in stage.then_body.stmts.stmts if isinstance(stmt, ir.AssignStmt)
                ]
                if mode == "later_scratch_payload":
                    (reduction,) = [
                        stmt.value
                        for stmt in assignments
                        if isinstance(stmt.value, ir.Call)
                        and stmt.value.op.name == ir.get_op("tile.row_sum").name
                    ]
                    value = core_ir.create_op_call("tile.read", [reduction.args[1], indices], loop.span)
                else:
                    # The diagnostic API also accepts hand-written IR with
                    # a GM effect nested under an assignment expression.
                    (row,) = [
                        stmt.var
                        for stmt in assignments
                        if isinstance(stmt.value, ir.Call)
                        and stmt.value.op.name == ir.get_op("tile.reshape").name
                    ]
                    store = core_ir.create_op_call(
                        "tile.store", [row, indices, function.params[2]], loop.span
                    )
                    value = ir.MakeTuple([store], loop.span)
                late = ir.AssignStmt(ir.Var("late_value", value.type, loop.span), value, loop.span)
                stages[last_if] = ir.IfStmt(
                    stage.condition,
                    stage.then_body.append_stmt(late),
                    stage.else_body,
                    stage.return_vars,
                    stage.span,
                )
                body = body.with_stmts(stages)
            else:
                fence = _parse_function(
                    f"@pl.function(type=pl.FunctionType.AIV)\ndef main():\n    {sync}\n"
                ).body
                if isinstance(fence, ir.SeqStmts):
                    (fence,) = fence.stmts
                body = body.append_stmt(fence)
            return ir.ForStmt(
                loop.loop_var,
                loop.start,
                stop,
                loop.step,
                loop.iter_args,
                body,
                loop.return_vars,
                loop.span,
                loop.kind,
                loop.attrs,
                loop.hardware_loop_policy,
            )

    mutator = ChangeStages()
    changed = mutator.visit_function(function)
    assert mutator.changed
    program = ir.Program([changed], "capture", changed.span)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        placement = testing.get_dsa_allocation_decision(changed, program)["placement"]
    assert placement["status"] == "feasible"
    assert placement["strict_attempt"] is not None and placement["strict_attempt"]["status"] != "feasible"
    assert placement["relaxed_attempt"] is not None and placement["relaxed_attempt"]["status"] == "feasible"
    assert {(1, 33), (6, 37)} <= set(placement["eligible_pipeline_pairs"])
    expected = {
        "then_only": (1, 33),
        "else_only": (6, 37),
        "equivalent_masks": (1, 33),
        "later_scratch_payload": (6, 37),
        "nested_gm_write": (6, 37),
    }.get(mode)
    assert [(w["initial_interval"], w["terminal_interval"]) for w in placement["pipeline_turnovers"]] == (
        [expected] if expected else []
    )
    for edge in placement["relaxations"]:
        if edge["intervals"] == expected:
            assert edge["reason"] == "guarded_scratch_handoff" and edge["weight"] == 2
        else:
            assert edge["reason"] == "pipeline_stage" and edge["weight"] == 1
