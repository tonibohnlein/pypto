# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scalar GM cache consistency in the default lowering pipeline."""

from textwrap import indent

import pypto
import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType

from .buffer_test_utils import calls, statements


def _scalar_access_program(body: str) -> ir.Program:
    return pl.parse_program(
        """@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.Tensor[[64], pl.INT32], out: pl.Tensor[[1], pl.INT32], i: pl.Scalar[pl.INDEX]):
"""
        + indent(body, "        "),
        filename="scalar_access.py",
    )


@pytest.mark.parametrize("autosync", [False, True])
@pytest.mark.parametrize("dma", [False, True])
@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("maintenance", ["none", "elidable", "matching", "whole"])
def test_scalar_stale_read_reports_source_and_fix(autosync, dma, ascend_backend, maintenance):
    invalidation = {
        "none": "",
        "elidable": "pl.system.cacheinvalid(comm_acquire=True)\n",
        "matching": "pl.system.cacheinvalid(a, [1], [i])\n",
        "whole": "pl.system.cacheinvalid()\n",
    }[maintenance]
    program = _scalar_access_program(
        "old = pl.read(a, i)\n"
        "updated = pl.write(a, i, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        f"{invalidation}"
        "pl.system.fence()\n"
        "pl.write(out, 0, pl.read(updated, i))"
    )
    before, after = {}, {}
    instrument = passes.CallbackInstrument(
        before_pass=lambda transform, current: before.update({transform.get_name(): current}),
        after_pass=lambda transform, current: after.update({transform.get_name(): current}),
    )
    with passes.PassContext(
        [instrument], enable_buffer_ir=True, enable_pypto_autosync=autosync, enable_scalar_gm_dma=dma
    ):
        manager = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        order = manager.get_pass_names()
        assert order.index("SelectBufferIRFunctions") < order.index("InsertCommFence")
        assert order.index("InsertCommFence") < order.index("LowerTileToBuffer")
        assert ("RealizeSync" in order) is autosync
        if autosync:
            assert order.index("LowerTileToBuffer") < order.index("RealizeSync")
        if maintenance in ("none", "elidable"):
            with pytest.raises(pypto.Error, match="may read a stale value") as exc:
                manager.run_passes(program)
            assert list(before)[-1] == "InsertCommFence" and "InsertCommFence" not in after
            # Cached read, bypass write and final cached read are all source operations.
            for line in (5, 6, 8 + bool(invalidation)):
                assert f"scalar_access.py:{line}:" in str(exc.value)
            assert "DCACHE_BYPASS" in str(exc.value)
        else:
            result = manager.run_passes(program)
            # A covering invalidation clears the local diagnostic. The bypass
            # write still has no supported Buffer route on either target.
            assert result["kernel"].ir_stage == ir.FunctionIRStage.Functional
            assert not result["kernel"].attrs.get("pypto_autosync", False)
            assert "LowerTileToBuffer" in after

    for current in (after["SelectBufferIRFunctions"], before["InsertCommFence"]):
        # A failed whole-function admission must discard tentative DMA staging.
        assert len(calls(current, "tensor.read")) == 2
        assert len(calls(current, "tensor.write")) == 2
        assert not calls(current, "tile.read")
        assert not calls(current, "buffer.gm_read")


def test_flattened_while_reloads_at_each_backedge():
    program = _scalar_access_program(
        "while pl.read(a, 0) == 0:\n    pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)"
    )
    flattened = {}

    def capture(transform, current):
        if transform.get_name() == "FlattenCallExpr":
            flattened["program"] = current

    with passes.PassContext([passes.CallbackInstrument(after_pass=capture)]):
        manager = ir.PassManager.get_strategy(ir.OptimizationStrategy.Default)
        with pytest.raises(pypto.Error, match="may read a stale value"):
            manager.run_passes(program)
    order = list(statements(flattened["program"]))
    (loop_pos,) = [i for i, stmt in enumerate(order) if isinstance(stmt, ir.WhileStmt)]
    loop = order[loop_pos]
    assert isinstance(loop, ir.WhileStmt) and isinstance(loop.body.stmts, ir.SeqStmts)
    sites = {}
    for i, stmt in enumerate(order):
        if isinstance(stmt, ir.AssignStmt):
            call = stmt.value
        elif isinstance(stmt, ir.EvalStmt):
            call = stmt.expr
        else:
            continue
        if isinstance(call, ir.Call):
            sites.setdefault(call.op.name, []).append(i)
    # Both assignments can carry the same immutable Call object. The lexical
    # occurrence after the write is what makes the loop test observe the new value.
    initial_read, recurring_read = sites[ir.get_op("tensor.read").name]
    (write,) = sites[ir.get_op("tensor.write").name]
    assert initial_read < loop_pos < write < recurring_read
    body = loop.body.stmts.stmts
    assert any(order[write].same_as(stmt) for stmt in body)
    assert any(order[recurring_read].same_as(stmt) for stmt in body)


def test_scalar_stale_read_reports_only_unmaintained_element(default_pass_manager):
    # Both elements have the same access history until the targeted invalidation.
    program = _scalar_access_program(
        "x = pl.read(a, 0)\n"
        "y = pl.read(a, 16)\n"
        "pl.write(a, 0, x + x, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        "pl.write(a, 16, y + y, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        "pl.system.cacheinvalid(a, [32], [0])\n"
        "pl.system.fence()\n"
        "pl.write(out, 0, pl.read(a, 0) + pl.read(a, 16))"
    )
    with pytest.raises(pypto.Error, match="may read a stale value") as exc:
        default_pass_manager.run_passes(program)
    for line in (6, 8, 11):
        assert f"scalar_access.py:{line}:" in str(exc.value)


@pytest.mark.parametrize(
    "body, stale",
    [
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "v = pl.reshape(a, [8, 8])\n"
            "pl.write(v, [0, 0], 7)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="tile-store-does-not-update-gm",
        ),
        pytest.param(
            "v = pl.reshape(a, [8, 8])\n"
            "old = pl.read(v, [0, 0])\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="tile-load-does-not-cache-gm",
        ),
        pytest.param(
            "while pl.read(a, 0) == 0:\n    pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)\n    break",
            False,
            id="no-back-edge-after-break",
        ),
        pytest.param(
            "cond = i > 0\n"
            "if cond:\n"
            "    old = pl.read(a, 0)\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "if cond:\n"
            "    pl.system.cacheinvalid(a, [1], [0])\n"
            "    pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="same-ssa-guard",
        ),
        pytest.param(
            "cond = i > 0\n"
            "if cond:\n"
            "    old = pl.read(a, 0)\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "if not cond:\n"
            "    pl.write(out, 0, pl.read(a, 0))",
            False,
            id="opposite-ssa-guards",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "if i > 0:\n"
            "    v = pl.tensor.view(a, [1], offsets=[0])\n"
            "else:\n"
            "    v = pl.tensor.view(a, [1], offsets=[0])\n"
            "pl.system.cacheinvalid(v, [1], [0])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="same-window-in-both-branches",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    idx = i + 1\n"
            "    old = pl.read(a, idx)\n"
            "    pl.write(a, idx, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)",
            True,
            id="loop-local-invariant-index",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    idx = j + 1\n"
            "    old = pl.read(a, idx)\n"
            "    pl.write(a, idx, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)",
            False,
            id="loop-local-changing-index",
        ),
        pytest.param(
            "while pl.read(a, 0) == 0:\n"
            "    pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    break\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="read-after-break",
        ),
        pytest.param(
            "cond = i > 0\n"
            "if cond:\n"
            "    old = pl.read(a, 0)\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "if i > 1:\n"
            "    pl.system.cacheinvalid(a, [1], [0])\n"
            "    pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="independent-guards",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "if i > 0:\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="join",
        ),
        pytest.param(
            "if i > 0:\n"
            "    pl.write(out, 0, pl.read(a, 0))\n"
            "else:\n"
            "    pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="mutually-exclusive",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    old = pl.read(a, 0)\n"
            "    a = pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    pl.write(out, 0, pl.read(a, 0))",
            True,
            id="loop-carried-write",
        ),
        pytest.param(
            "while pl.read(a, 0) == 0:\n    a = pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)",
            True,
            id="while-condition-after-write",
        ),
        pytest.param(
            "while pl.read(a, 0) == 0:\n    a = pl.write(a, 0, 1)",
            False,
            id="while-condition-after-cached-write",
        ),
        pytest.param(
            "if i > 0:\n"
            "    v = pl.tensor.view(a, [1], offsets=[16])\n"
            "else:\n"
            "    v = pl.tensor.view(a, [1], offsets=[0])\n"
            "old = pl.read(v, 0)\n"
            "updated = pl.write(v, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(updated, 0))",
            True,
            id="write-to-selected-window",
        ),
        pytest.param(
            "while i > 0:\n"
            "    old = pl.read(a, 0)\n"
            "    a = pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    i = i - 1",
            True,
            id="while-back-edge",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "for j in pl.range(i):\n"
            "    if j > 0:\n"
            "        a = pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="after-loop-with-conditional-write",
        ),
        pytest.param(
            "v = pl.tensor.view(a, [8], offsets=[16])\n"
            "old = pl.read(a, 17)\n"
            "v = pl.write(v, 1, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(v, 1))",
            True,
            id="window-write-alias",
        ),
        pytest.param(
            "v = pl.tensor.view(a, [8], offsets=[16])\n"
            "old = pl.read(a, 1)\n"
            "v = pl.write(v, 1, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 1))",
            False,
            id="window-at-different-offset",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="invalidation-without-fence",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            False,
            id="final-read-bypasses-cache",
        ),
        pytest.param(
            "old = pl.read(a, 15)\n"
            "pl.write(a, 15, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.cacheinvalid(a, [1], [16])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 15))",
            True,
            id="adjacent-elements-across-line-boundary",
        ),
        pytest.param(
            "old = pl.read(a, i)\n"
            "pl.write(a, i, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.cacheinvalid(out, [1], [0])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, i))",
            True,
            id="invalidated-other-tensor",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    old = pl.read(a, 0)\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)",
            True,
            id="loop-back-edge",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    old = pl.read(a, j)\n"
            "    pl.write(a, j, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)",
            False,
            id="changing-element-at-loop-back-edge",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 1, old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="different-element-on-same-line",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.system.cacheinvalid(a, [1], [48])\n"
            "pl.system.fence()\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="maintained-another-cache-line",
        ),
    ],
)
def test_scalar_stale_read_paths(body, stale, default_pass_manager):
    program = _scalar_access_program(body)
    if stale:
        with pytest.raises(pypto.Error, match="may read a stale value"):
            default_pass_manager.run_passes(program)
    else:
        assert default_pass_manager.run_passes(program)["kernel"] is not None


@pytest.mark.parametrize(
    "invalidation",
    [
        "pl.system.cacheinvalid(a, [1], [i])",
        "pl.system.cacheinvalid()",
        "v = pl.tensor.view(a, [1], offsets=[i])\npl.system.cacheinvalid(v, [1], [0])",
    ],
    ids=["element", "whole-cache", "window-alias"],
)
def test_scalar_stale_read_after_cache_maintenance(invalidation, default_pass_manager):
    program = _scalar_access_program(
        "old = pl.read(a, i)\n"
        f"{invalidation}\n"
        "pl.system.fence()\n"
        "pl.write(a, i, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        "pl.system.fence()\n"
        "pl.write(out, 0, pl.read(a, i))"
    )
    assert default_pass_manager.run_passes(program)["kernel"] is not None


def test_scalar_stale_read_nested_dynamic_windows(default_pass_manager):
    # Each level extends the same dynamic byte displacement. The last read
    # must still find the deepest write when many addresses share a history.
    lines = []
    parent = "a"
    for depth in range(32):
        view = f"v{depth}"
        lines.extend(
            [
                f"{view} = pl.tensor.view({parent}, [{63 - depth}], offsets=[i])",
                f"old{depth} = pl.read({view}, 0)",
                f"pl.write({view}, 0, old{depth} + old{depth}, cache=pl.CachePolicy.DCACHE_BYPASS)",
            ]
        )
        parent = view
    lines.append(f"pl.write(out, 0, pl.read({parent}, 0))")
    with pytest.raises(pypto.Error, match="may read a stale value") as exc:
        default_pass_manager.run_passes(_scalar_access_program("\n".join(lines)))
    assert f"scalar_access.py:{len(lines) + 3}:" in str(exc.value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
