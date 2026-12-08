# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the partial-attention table's two dispatch obligations together."""

import re
from graphlib import CycleError, TopologicalSorter

import pytest
from pypto import codegen, ir, passes
from pypto import language as pl
from pypto._function_attrs import AUTOSYNC_FALLBACK_REASON_ATTR, PYPTO_AUTOSYNC_ATTR
from pypto.ir.pass_manager import PassManager

from .test_autosync_switch import clone
from .test_ordinary_cached_gm_read import _context
from .test_scalar_tile_buffer_bridge import calls

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _table_program(case: str, visits: str) -> ir.Program:
    # One 512-byte table allocated outside the loop. An AIV overwrites it
    # and a mixed grid reads it on the AIC.
    compiler_managed = case.startswith("managed")
    scope = "manual_scope" if case == "managed-manual" or not compiler_managed else "scope"
    preordered = case == "managed-preordered"
    early = case == "early-publication" or (compiler_managed and not preordered)
    # Preserve write-after-write order even when reader completion is removed.
    writer_deps = "[last_writer]" if case == "no-reuse" else "[last_writer, last_reader]"
    if compiler_managed and not preordered:
        writer_deps = "[]"
    array_effect = (
        "task_ids = pl.array.create(2, pl.TASK_ID)\n"
        "            for i in pl.parallel(2):\n"
        "                unrelated = pl.system.task_dummy(deps=[])\n"
        "                pl.array.update_element(task_ids, i, unrelated)"
        if case == "parallel-array"
        else "pass"
    )
    reader_deps = "[writer_id, task_ids]" if case == "parallel-array" else "[writer_id]"
    if compiler_managed and not preordered:
        reader_deps = "[]"
    writer_argument = (
        "tag: pl.Scalar[pl.INDEX]" if compiler_managed else "tag_row: pl.Tensor[[1, 128], pl.INT32]"
    )
    tag_setup = "pass" if compiler_managed else "tag_row = pl.slice(tag_rows, [1, 128], [visit % 4, 0])"
    writer_value = "visit" if compiler_managed else "tag_row"
    writer_body = (
        "values = pl.tile.create([1, 128], pl.INT32, target_memory=pl.Mem.Vec)\n"
        "        for col in pl.range(128):\n"
        "            pl.tile.write(values, [0, col], pl.cast(tag, pl.INT32))"
        if compiler_managed
        else "values = pl.load(tag_row, [0, 0], [1, 128], target_memory=pl.Mem.Vec)"
    )
    if case == "managed-peer":
        writer_body += "\n        pl.system.sync_wait(1, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)"
    skipped_id = "pl.system.task_invalid()" if case == "forget-on-skip" else "last_reader"
    outer = "for parallel_visit in pl.parallel(2):" if case == "managed-shared" else "if True:"
    if case in ("managed-nested-persistent", "managed-nested-fresh"):
        outer = "for epoch in pl.range(2):"
    allocation = "table = pl.create_tensor([1, 128], pl.INT32)"
    fresh_each_epoch = case == "managed-nested-fresh"
    return pl.parse_program(f"""
@pl.program
class PartialAttentionTable:
    @pl.function(type=pl.FunctionType.AIV)
    def writer(
        self, {writer_argument}, table: pl.InOut[pl.Tensor[[1, 128], pl.INT32]],
    ) -> pl.Tensor[[1, 128], pl.INT32]:
        {writer_body}
        return pl.store(values, [0, 0], table)

    @pl.function(type=pl.FunctionType.AIC)
    def cube(
        self, table: pl.Tensor[[1, 128], pl.INT32], rhs: pl.Tensor[[16, 16], pl.FP16],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ) -> pl.Tensor[[32, 16], pl.FP32]:
        fifo = pl.reserve_buffer(name="inbox", size=2048, base=0)
        pl.aic_initialize_pipe(pl.const(0, pl.INT32), fifo, dir_mask=2, slot_size=1024, slot_num=2)
        tag = pl.tensor.read(table, [0, 0])
        matrix = pl.load(rhs, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        right = pl.move(matrix, target_memory=pl.Mem.Right)
        received: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tpop_from_aiv(split=0)
        left = pl.move(received, target_memory=pl.Mem.Left)
        pl.tfree_to_aiv(received)
        product = pl.matmul(left, right)
        if tag > pl.const(0, pl.INT32):
            pl.store(product, [pl.get_block_idx() * 16, 0], out)
        return out

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, x: pl.Tensor[[16, 16], pl.FP16]):
        peer = pl.import_peer_buffer(name="inbox", peer_func="cube")
        pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer, dir_mask=2, slot_size=1024, slot_num=2)
        data = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
        pl.tpush_to_aic(data, split=0)

    @pl.function(type=pl.FunctionType.Group)
    def reader(
        self, table: pl.Tensor[[1, 128], pl.INT32], rhs: pl.Tensor[[16, 16], pl.FP16],
        x: pl.Tensor[[16, 16], pl.FP16], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ) -> pl.Tensor[[32, 16], pl.FP32]:
        result = self.cube(table, rhs, out)
        self.vector(x)
        return result

    @pl.function(type=pl.FunctionType.Spmd)
    def grid(
        self, table: pl.Tensor[[1, 128], pl.INT32], rhs: pl.Tensor[[16, 16], pl.FP16],
        x: pl.Tensor[[16, 16], pl.FP16], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ) -> pl.Tensor[[32, 16], pl.FP32]:
        return self.reader(table, rhs, x, out)

    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(
        self, a: pl.Tensor[[16, 16], pl.FP16], b: pl.Tensor[[16, 16], pl.FP16],
        tag_rows: pl.Tensor[[4, 128], pl.INT32], trips: pl.Scalar[pl.INDEX], skip: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[32, 16], pl.FP32]:
        {"pass" if fresh_each_epoch else allocation}
        out = pl.create_tensor([32, 16], pl.FP32)
        with pl.{scope}():
            {array_effect}
            {outer}
                {allocation if fresh_each_epoch else "pass"}
                seed = pl.system.task_invalid()
                for visit, (last_writer, last_reader) in pl.range({visits}, init_values=(seed, seed)):
                    if visit != skip:
                        {tag_setup}
                        _written, writer_id = pl.submit(
                            self.writer, {writer_value}, table, deps={writer_deps},
                            allow_early_resolve={early},
                        )
                        _tile, reader_id = pl.spmd_submit(
                            self.grid, table, a, b, out, core_num=2, sync_start=True,
                            deps={reader_deps},
                        )
                        next_writer = writer_id
                        next_reader = reader_id
                    else:
                        next_writer = last_writer
                        next_reader = {skipped_id}
                    writer_exit, reader_exit = pl.yield_(next_writer, next_reader)
        return out
""")


def _realize_table_program(case: str, visits: str) -> tuple[ir.Program, ir.Program]:
    source = _table_program(case, visits)
    with passes.PassContext([], enable_buffer_ir=True, enable_pypto_autosync=False):
        placed = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(source)
    with _context(False):
        result = passes.realize_sync()(placed)
    return placed, result


@pytest.mark.parametrize(
    ("case", "visits", "refusal"),
    [
        ("parallel-array", "trips", "unsupported parallel task-ID array update"),
        ("early-publication", "trips", "GM publication before cached reader pickup"),
        ("no-reuse", "trips", "cached reader completion before overwrite"),
        ("forget-on-skip", "3", "cached reader completion before overwrite"),
        ("no-reuse", "0", None),
        ("no-reuse", "1", None),
        ("chained", "trips", None),
    ],
)
def test_partial_attention_table_dispatch_lifetimes(case: str, visits: str, refusal: str | None) -> None:
    placed, result = _realize_table_program(case, visits)
    ir.assert_structural_equal(placed["main"].body, result["main"].body, enable_auto_mapping=True)
    orchestration = codegen.generate_orchestration(result, result["main"]).code
    if visits == "0":
        # Folding the zero-trip loop removes the only launch of this MIX. Its
        # unreferenced leaf no longer has a qualified caller.
        assert "rt_submit" not in orchestration
        return

    assert calls(result, "buffer.gm_read")
    assert result["cube"].attrs[PYPTO_AUTOSYNC_ATTR] is (refusal is None), result["cube"].attrs
    if refusal:
        assert refusal in result["cube"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
    else:
        cube = ir.Program([result["cube"]], result.name, result.span)
        assert len(calls(cube, "buffer.gm_read")) == 1
        assert calls(cube, "system.set_flag")
        assert calls(cube, "system.wait_flag")
        pto = codegen.PTOCodegen().generate(cube)
        assert "pto.load " in pto
    assert "MixedKernels" in orchestration
    assert "set_require_sync_start(true)" in orchestration
    assert ("set_allow_early_resolve(true)" in orchestration) is (case == "early-publication")


@pytest.mark.parametrize("case", ["managed", "managed-manual", "managed-peer", "managed-shared"])
def test_only_private_auto_dispatches_supply_table_lifetimes(case: str) -> None:
    placed, result = _realize_table_program(case, "trips")
    emitted = codegen.generate_orchestration(result, result["main"]).code
    assert result["cube"].attrs[PYPTO_AUTOSYNC_ATTR] is (case == "managed"), result["cube"].attrs
    if case != "managed":
        ir.assert_structural_equal(placed["main"].body, result["main"].body, enable_auto_mapping=True)
        assert "set_allow_early_resolve(true)" in emitted
        return

    # Invalid entry carries produce no WAIT. The bypass copies the old
    # reader, so the next active overwrite waits across any skipped visits.
    writer = emitted[emitted.index("// Task 0: writer") : emitted.index("rt_submit_aiv_task(")]
    assert len(re.findall(r"is_valid\(\).*_deps\[", writer)) == 2
    assert "set_allow_early_resolve(true)" not in writer
    assert re.search(r"TaskId \w+ = .*\.task_id\(\);", emitted)
    assert "set_require_sync_start(true)" in emitted


@pytest.mark.parametrize("fresh", [True, False])
def test_managed_table_carry_covers_all_reuses(fresh: bool) -> None:
    case = "managed-nested-fresh" if fresh else "managed-nested-persistent"
    placed, result = _realize_table_program(case, "trips")
    if fresh:
        assert result["cube"].attrs[PYPTO_AUTOSYNC_ATTR], result["cube"].attrs
    else:
        assert not result["cube"].attrs[PYPTO_AUTOSYNC_ATTR]
        ir.assert_structural_equal(placed["main"].body, result["main"].body, enable_auto_mapping=True)


def test_managed_table_keeps_preordered_auto_scope() -> None:
    placed, result = _realize_table_program("managed-preordered", "trips")
    assert result["cube"].attrs[PYPTO_AUTOSYNC_ATTR], result["cube"].attrs
    ir.assert_structural_equal(placed["main"].body, result["main"].body, enable_auto_mapping=True)


def test_managed_table_refuses_rebound_allocation() -> None:
    placed, _ = _realize_table_program("managed", "trips")

    class DuplicateAllocation(ir.IRMutator):
        def visit_assign_stmt(self, stmt: ir.AssignStmt) -> ir.Stmt:
            if isinstance(stmt.value, ir.Call) and stmt.value.op.name == "tensor.create":
                if stmt.var.name_hint.startswith("table"):
                    return ir.SeqStmts([stmt, stmt], stmt.span)
            return super().visit_assign_stmt(stmt)

    main = placed["main"]
    changed = clone(main, body=DuplicateAllocation().visit_stmt(main.body))
    input_ir = ir.Program(
        [changed if function.name == main.name else function for function in placed.functions.values()],
        placed.name,
        placed.span,
    )
    with _context(False):
        refused = passes.realize_sync()(input_ir)
    ir.assert_structural_equal(input_ir["main"].body, refused["main"].body, enable_auto_mapping=True)


@pytest.mark.parametrize(
    ("removed", "refusal"),
    [
        ("publication", "GM publication before cached reader pickup"),
        ("reuse", "cached reader completion before overwrite"),
    ],
)
def test_remove_each_order_from_the_managed_lowering(removed: str, refusal: str) -> None:
    placed, lowered = _realize_table_program("managed", "trips")
    assert lowered["cube"].attrs[PYPTO_AUTOSYNC_ATTR], lowered["cube"].attrs

    class RemoveOrder(ir.IRMutator):
        def visit_submit(self, submit: ir.Submit) -> ir.Expr:
            if submit.op.name != "writer":
                return super().visit_submit(submit)
            assert not submit.allow_early_resolve and len(submit.deps) == 2
            dependencies = submit.deps[:1] if removed == "reuse" else submit.deps
            return ir.Submit(
                submit.op,
                submit.args,
                dependencies,
                submit.kwargs,
                submit.attrs,
                submit.type,
                submit.span,
                submit.core_num,
                submit.sync_start,
                allow_early_resolve=removed == "publication",
                predicate=submit.predicate,
            )

    main = lowered["main"]
    altered = clone(main, body=RemoveOrder().visit_stmt(main.body))
    input_ir = ir.Program(
        [altered if function.name == main.name else function for function in placed.functions.values()],
        placed.name,
        placed.span,
    )
    with _context(False):
        refused = passes.realize_sync()(input_ir)
    assert not refused["cube"].attrs[PYPTO_AUTOSYNC_ATTR]
    assert refusal in refused["cube"].attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


def _table_runtime_order(
    visits: int, skipped_reads: set[int], *, early_pickup: bool, retain_reader: bool
) -> dict[tuple[str, int], set[tuple[str, int]]]:
    """The TMR fanin gates execution and can independently gate pickup."""
    graph: dict[tuple[str, int], set[tuple[str, int]]] = {}
    last_reader = None
    for visit in range(visits):
        issue, publish = ("overwrite", visit), ("publish", visit)
        graph[issue] = {("publish", visit - 1)} if visit else set()
        if retain_reader and last_reader is not None:
            graph[issue].add(last_reader)
        graph[publish] = {issue}
        if visit in skipped_reads:
            continue
        pickup, read, done = ("pickup", visit), ("read", visit), ("complete", visit)
        graph[pickup] = {issue if early_pickup else publish}
        graph[read] = {pickup, publish}
        graph[done] = {read}
        last_reader = done
    return graph


@pytest.mark.parametrize("visits,skipped_reads", [(0, set()), (1, set()), (5, {1, 3}), (6, {0, 2, 3})])
@pytest.mark.parametrize("early_pickup,retain_reader", [(False, True), (True, True), (False, False)])
def test_partial_attention_table_delayed_generations(
    visits: int, skipped_reads: set[int], early_pickup: bool, retain_reader: bool
) -> None:
    graph = _table_runtime_order(
        visits, skipped_reads, early_pickup=early_pickup, retain_reader=retain_reader
    )
    assert len(tuple(TopologicalSorter(graph).static_order())) == len(graph)
    readers = [visit for visit in range(visits) if visit not in skipped_reads]
    if not readers:
        return
    first = readers[0]

    # Delay publication while a core picks up the reader. Its actual read
    # remains gated by publication on the early path.
    delayed_writer = {event: set(deps) for event, deps in graph.items()}
    delayed_writer["publish", first].add(("pickup", first))
    if early_pickup:
        order = tuple(TopologicalSorter(delayed_writer).static_order())
        assert order.index(("pickup", first)) < order.index(("publish", first))
        assert order.index(("publish", first)) < order.index(("read", first))
    else:
        with pytest.raises(CycleError):
            tuple(TopologicalSorter(delayed_writer).static_order())

    if first + 1 == visits:
        return
    # Delay a reader long enough for the next writer to publish its tag.
    # With the completion edge this interleaving cannot run. Without it,
    # the still-active earlier reader can observe a different generation.
    delayed_reader = {event: set(deps) for event, deps in graph.items()}
    delayed_reader["read", first].add(("publish", first + 1))
    if retain_reader:
        with pytest.raises(CycleError):
            tuple(TopologicalSorter(delayed_reader).static_order())
    else:
        tag = None
        for event, generation in TopologicalSorter(delayed_reader).static_order():
            if event == "publish":
                tag = generation
            elif event == "read" and generation == first:
                assert tag is not None and tag > first
                break
        else:
            pytest.fail("The delayed reader must eventually execute")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
