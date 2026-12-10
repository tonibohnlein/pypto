# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exact initialization and conservative slot release for a shared matrix operand."""

import pypto.language as pl
import pytest
import torch
from pypto import ir, passes, testing

from .test_regional_reader_boundary import replay
from .test_slot_sync_import import slot_fixture
from .test_tilelang_gemm_sync import aic_function, lower_jit, walk_stmts

pytestmark = pytest.mark.usefixtures("ascend_backend")


@pl.jit
def shared_rhs_gemm(
    a: pl.Tensor[[256, 5120], pl.FP16],
    b: pl.Tensor[[5120, 4352], pl.FP16],
    c: pl.Out[pl.Tensor[[256, 4352], pl.FP16]],
):
    with pl.spmd(20, name_hint="shared_rhs_gemm", sync_start=True):
        cid = pl.tile.get_block_idx()
        cnum = pl.tile.get_block_num()
        for task in pl.range(cid, 34, cnum):
            col = task * 128
            acc0 = pl.create_tile([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            acc1 = pl.create_tile([128, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            mat_slot = 1
            for k in pl.range(0, 20):
                mat_slot = (mat_slot + 1) % 2
                k0 = k * 256
                b_mat: pl.Tile[[256, 128], pl.FP16, pl.MemRef("b_l1_pool", slots=2)[mat_slot], pl.Mem.Mat] = (
                    pl.load(b, [k0, col], [256, 128], target_memory=pl.Mem.Mat)
                )
                a_mat0: pl.Tile[
                    [128, 256], pl.FP16, pl.MemRef("a0_l1_pool", slots=2)[mat_slot], pl.Mem.Mat
                ] = pl.load(a, [0, k0], [128, 256], target_memory=pl.Mem.Mat)
                a_mat1: pl.Tile[
                    [128, 256], pl.FP16, pl.MemRef("a1_l1_pool", slots=2)[mat_slot], pl.Mem.Mat
                ] = pl.load(a, [128, k0], [128, 256], target_memory=pl.Mem.Mat)
                l0_slot = 1
                for kk in pl.range(0, 4):
                    l0_slot = (l0_slot + 1) % 2
                    ko = kk * 64
                    b_l0: pl.Tile[
                        [64, 128], pl.FP16, pl.MemRef("b_l0_pool", slots=2)[l0_slot], pl.Mem.Right
                    ] = pl.tile.extract(b_mat, ko, 0, [64, 128], target_memory=pl.Mem.Right)
                    a0_l0: pl.Tile[
                        [128, 64], pl.FP16, pl.MemRef("a0_l0_pool", slots=2)[l0_slot], pl.Mem.Left
                    ] = pl.tile.extract(a_mat0, 0, ko, [128, 64], target_memory=pl.Mem.Left)
                    a1_l0: pl.Tile[
                        [128, 64], pl.FP16, pl.MemRef("a1_l0_pool", slots=2)[l0_slot], pl.Mem.Left
                    ] = pl.tile.extract(a_mat1, 0, ko, [128, 64], target_memory=pl.Mem.Left)
                    if k == 0 and kk == 0:
                        acc0 = pl.matmul(a0_l0, b_l0)
                        acc1 = pl.matmul(a1_l0, b_l0)
                    else:
                        acc0 = pl.matmul_acc(acc0, a0_l0, b_l0)
                        acc1 = pl.matmul_acc(acc1, a1_l0, b_l0)
            c = pl.store(acc0, [0, col], c)
            c = pl.store(acc1, [128, col], c)
    return c


@pytest.fixture(scope="module")
def placed_shared_rhs():
    return lower_jit(
        shared_rhs_gemm,
        [((256, 5120), torch.float16), ((5120, 4352), torch.float16), ((256, 4352), torch.float16)],
    )


def test_shared_rhs_exact_binds(placed_shared_rhs):
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="exact",
        autosync_disjoint_gm=True,
    ):
        result = aic_function(passes.realize_sync()(placed_shared_rhs))
        assert result.attrs.get("pypto_autosync"), result.attrs


def test_exact_binds_shared_arm_local_slot(placed_shared_rhs):
    class ShareRightSlot(ir.IRMutator):
        replacements = 0

        def __init__(self):
            super().__init__()
            self.first_right = {}

        def visit_call(self, op):
            if op.op.name in ("buffer.matmul", "buffer.matmul_acc"):
                left, right, acc = op.args
                earlier = self.first_right.setdefault(op.op.name, right)
                if earlier is not right:
                    self.replacements += 1
                    return ir.Call(op.op, [left, earlier, acc], op.kwargs, op.type, op.span)
            return super().visit_call(op)

    shared = ShareRightSlot()
    program = shared.visit_program(placed_shared_rhs)
    assert shared.replacements == 2
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="exact",
        autosync_disjoint_gm=True,
    ):
        assert aic_function(passes.realize_sync()(program)).attrs.get("pypto_autosync")


def test_overlapping_output_bands_refuse_store_projection(placed_shared_rhs):
    owner = aic_function(placed_shared_rhs)

    class OverlapRows(ir.IRMutator):
        def visit_call(self, op):
            if op.op.name == ir.get_op("buffer.store").name:
                src, offsets, extent, out = op.args
                overlapping = ir.MakeTuple(
                    [ir.ConstInt(0, ir.DataType.INDEX, op.span), offsets.elements[1]], op.span
                )
                return ir.Call(op.op, [src, overlapping, extent, out], op.kwargs, op.type, op.span)
            return super().visit_call(op)

    changed = OverlapRows().visit_program(placed_shared_rhs)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="exact",
        autosync_disjoint_gm=True,
    ):
        audit = testing.audit_ordinary_sync(changed, owner.name, bind_physical=True)
    assert any("moving GM writes" in attempt.get("reason", "") for attempt in audit["attempts"]), audit[
        "attempts"
    ]


def test_shared_rhs_primitive_prefix_uses_alternating_slots(placed_shared_rhs):
    with passes.PassContext(
        [], enable_buffer_ir=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        logical = testing.insert_conservative_prefixes(aic_function(placed_shared_rhs))
        assert logical.attrs["autosync_retained_child_count"] == 0
        physical = testing.lower_sync_schedule(logical, eligible_ids=list(range(8)))["function"]
    # Locate the cut by its weight input and its owning loop. A parity wait
    # elsewhere (or a second unconditional wait at this cut) cannot pass.
    [(k, load_index)] = [
        (loop, index)
        for loop in walk_stmts(physical.body)
        if isinstance(loop, ir.ForStmt)
        for index, stmt in enumerate(loop.body.stmts.stmts)
        if isinstance(stmt, ir.EvalStmt)
        and stmt.expr.op.name == "buffer.load"
        and [dim.value for dim in stmt.expr.args[0].type.shape] == [5120, 4352]
    ]
    before_load = k.body.stmts.stmts[:load_index]
    guard = before_load[-1]
    assert isinstance(guard, ir.IfStmt) and not guard.has_else()
    cond = guard.condition
    assert isinstance(cond, ir.Eq) and isinstance(cond.left, ir.FloorMod)
    assert cond.left.left.same_as(k.loop_var) and cond.left.right.value == 2
    assert cond.right.value == k.start.value % 2

    def release_wait(stmt):
        return (
            isinstance(stmt, ir.EvalStmt)
            and stmt.expr.op.name == "system.wait_flag"
            and ir.PipeType(stmt.expr.kwargs["src_pipe"]) == ir.PipeType.MTE1
            and ir.PipeType(stmt.expr.kwargs["dst_pipe"]) == ir.PipeType.MTE2
        )

    [guarded_wait] = [stmt for stmt in walk_stmts(guard.then_body.stmts) if release_wait(stmt)]
    [only_wait] = [stmt for top in before_load for stmt in walk_stmts(top) if release_wait(stmt)]
    assert only_wait.same_as(guarded_wait)


@pytest.mark.parametrize("stride", [0, 1])
def test_primitive_slot_overwrite_with_skipped_reader(stride):
    source = slot_fixture(count=5, slots=2, stride=stride)

    class SkipReader(ir.IRMutator):
        def visit_for_stmt(self, loop):
            select, alias, load, vector, store = loop.body.stmts.stmts
            # Visit one can skip its reader. The next overwrite of slot zero
            # still owes the earlier reader, on both fixed and rotating storage.
            cond = ir.Ne(
                loop.loop_var, ir.ConstInt(1, ir.DataType.INDEX, loop.span), ir.DataType.BOOL, loop.span
            )
            branch = ir.IfStmt(
                cond,
                ir.ControlFlowBody([vector, store], [], loop.span),
                ir.ControlFlowBody([], [], loop.span),
                [],
                loop.span,
            )
            return ir.ForStmt(
                loop.loop_var,
                loop.start,
                loop.stop,
                loop.step,
                [],
                loop.body.with_stmts([select, alias, load, branch]),
                [],
                loop.span,
            )

    source = SkipReader().visit_function(source)
    with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=True):
        logical = testing.insert_conservative_prefixes(source)
        physical = testing.lower_sync_schedule(logical, eligible_ids=list(range(8)))["function"]
    result = replay(source, physical, {})
    assert len(result.payloads) == 13
