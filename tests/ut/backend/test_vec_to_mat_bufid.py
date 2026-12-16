# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Synchronization ownership for compiler-synthesized A5 Vec-to-Mat repacks."""

import re
import textwrap
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.backend._ptoas_config import PTOAS_BUFFER_ID_SYNC_MARKER
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend._sync_strategy import (
    read_sync_metadata,
    sync_flag,
    write_sync_metadata,
)
from pypto.runtime.debug.pto_rebuild import rebuild_kernel_cpp_from_pto

pytestmark = [
    pytest.mark.ptoas_compile,
    pytest.mark.skipif(find_ptoas_binary() is None, reason="PTOAS is required to check handoff ordering"),
]

_STRATEGIES = (ir.OptimizationStrategy.Default, ir.OptimizationStrategy.AutoLayout)
_MANUAL_REPACK = "pypto.manual_bufid_vec_to_mat_repack"
_MANUAL_REPACK_ERROR = "synthesized repack requires"
_EVENT_ORDER = re.compile(
    r"set_flag\(PIPE_V, PIPE_MTE3, (EVENT_ID\d+)\);.*?"
    r"wait_flag\(PIPE_V, PIPE_MTE3, \1\);",
    re.DOTALL,
)

_NZ_VIEW = "pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)"
_GET_TOKEN = "pl.system.get_buf(7, pipe=pl.PipeType.MTE3)"
_RELEASE_TOKEN = "pl.system.rls_buf(7, pipe=pl.PipeType.MTE3)"
_AUTHORED_REPACK = (
    "pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 1, core_type=pl.KernelType.AIV)\n"
    "pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 1, core_type=pl.KernelType.AIV)\n"
    "packed_source = pl.tile.move(source, target_memory=pl.Mem.Vec, "
    "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major)"
)
_AIV_FLAGS = (
    "pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0, core_type=pl.KernelType.AIV)\n"
    "pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0, core_type=pl.KernelType.AIV)"
)
_CUBE_FLAGS = (
    "for i in pl.range(1):\n"
    "    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)\n"
    "    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)"
)


def _insert_program(*, authored_nz: bool) -> ir.Program:
    source_view = f", {_NZ_VIEW}" if authored_nz else ""
    return pl.parse_program(f"""
@pl.program
class Insert:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self):
        target: pl.Tile[[32,64], pl.BF16, pl.Mem.Mat, {_NZ_VIEW}] = pl.tile.create(
            [32,64], pl.BF16, target_memory=pl.Mem.Mat)
        source: pl.Tile[[16,64], pl.BF16, pl.Mem.Vec{source_view}] = pl.tile.create(
            [16,64], pl.BF16, target_memory=pl.Mem.Vec)
        pl.system.get_buf(7, pipe=pl.PipeType.MTE3)
        first = pl.tile.assemble(target, source, [0,0])
        second = pl.tile.assemble(first, source, [16,0])
        pl.system.rls_buf(7, pipe=pl.PipeType.MTE3)
""")


def _mixed_program(
    *,
    peer_bufid: bool = False,
    setup: str = "",
    before: str = _GET_TOKEN,
    after: str = _RELEASE_TOKEN,
    handoff_source: str = "source",
) -> ir.Program:
    return pl.parse_program(f"""
@pl.program
class MixedMove:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32,64], pl.BF16], w: pl.Tensor[[64,16], pl.BF16],
               out: pl.Out[pl.Tensor[[32,16], pl.FP32]]) -> pl.Tensor[[32,16], pl.FP32]:
        pl.func_attr({{"ptoas_buffer_id_sync": {peer_bufid}}})
{textwrap.indent(setup, " " * 8)}
        rhs = pl.tile.load(w, [0,0], [64,16], target_memory=pl.Mem.Mat)
        source = pl.tile.load(x, [0,0], [32,64], target_memory=pl.Mem.Vec)
{textwrap.indent(before, " " * 8)}
        joined = pl.tile.move({handoff_source}, target_memory=pl.Mem.Mat)
{textwrap.indent(after, " " * 8)}
        return pl.store(pl.matmul(joined, rhs), [0,0], out)
""")


def _split_program(
    *, before: str = _GET_TOKEN, after: str = _RELEASE_TOKEN, handoff_source: str = "source"
) -> ir.Program:
    return pl.parse_program(f"""
@pl.program
class SplitGather:
    @pl.function
    def kernel(self, x: pl.Tensor[[32,64], pl.BF16], w: pl.Tensor[[64,16], pl.BF16],
               out: pl.Out[pl.Tensor[[32,16], pl.FP32]]) -> pl.Tensor[[32,16], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            rhs = pl.tile.load(w, [0,0], [64,16], target_memory=pl.Mem.Mat)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                source = pl.tile.load(x, [lane * 16,0], [16,64], target_memory=pl.Mem.Vec)
{textwrap.indent(before, " " * 16)}
                joined = pl.aic_gather({handoff_source})
{textwrap.indent(after, " " * 16)}
            out = pl.store(pl.matmul(joined, rhs), [0,0], out)
        return out
""")


def _handwritten_split_program(*, before: str, after: str = "", handoff_source: str = "source") -> ir.Program:
    return pl.parse_program(f"""
@pl.program
class HandwrittenSplit:
    @pl.function(type=pl.FunctionType.AIC)
    def consume(self, x: pl.Tensor[[16,64], pl.BF16]):
        slot = pl.system.reserve_buffer(name="kv", size=4096, base=-1)
        pl.system.aic_initialize_pipe(
            pl.const(0,pl.INT32), slot, dir_mask=2, slot_size=4096, slot_num=1, id=1)
        joined: pl.Tile[[32,64], pl.BF16, pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=1, id=1)
        pl.system.tfree_to_aiv(joined, split=1, id=1)

    @pl.function(type=pl.FunctionType.AIV)
    def produce(self, x: pl.Tensor[[16,64], pl.BF16]):
        pl.func_attr({{"dual_aiv_dispatch": True, "split_aiv": True}})
        peer = pl.system.import_peer_buffer(name="kv", peer_func="consume")
        pl.system.aiv_initialize_pipe(
            pl.const(0,pl.INT32), peer, dir_mask=2, slot_size=4096, slot_num=1, id=1)
        source = pl.tile.load(x, [0,0], [16,64], target_memory=pl.Mem.Vec)
{textwrap.indent(before, " " * 8)}
        pl.tile.tpush_to_aic({handoff_source}, split=1, id=1)
{textwrap.indent(after, " " * 8)}

    @pl.function(type=pl.FunctionType.Group)
    def group(self, x: pl.Tensor[[16,64], pl.BF16]):
        self.consume(x)
        self.produce(x)
""")


def _compile(
    program: ir.Program,
    output: Path,
    strategy: ir.OptimizationStrategy,
    sync_strategy: passes.AutoSyncStrategy,
) -> None:
    context = passes.PassContext.current()
    assert context is not None
    with passes.PassContext(context.get_instruments(), sync_strategy=sync_strategy):
        ir.compile(
            program,
            output_dir=str(output),
            backend_type=BackendType.Ascend950,
            strategy=strategy,
            dump_passes=False,
        )


def _check_event_order(cpp: str, transfer: str) -> None:
    before_transfer, operation, _ = cpp.partition(transfer)
    assert operation, cpp
    _, move, dependencies = before_transfer.rpartition("TMOV(")
    assert move and _EVENT_ORDER.search(dependencies), cpp


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_insert_repack_with_manual_tokens_requires_event(tmp_path, strategy):
    program = _insert_program(authored_nz=False)
    with pytest.raises(RuntimeError, match=_MANUAL_REPACK_ERROR):
        _compile(program, tmp_path / "bufid", strategy, passes.AutoSyncStrategy.BUFID)

    output = tmp_path / "event"
    _compile(program, output, strategy, passes.AutoSyncStrategy.EVENT)
    (pto,) = (output / "ptoas").glob("*.pto")
    assert pto.read_text().count(_MANUAL_REPACK) == 1
    cpp = pto.with_suffix(".cpp").read_text()
    assert cpp.count("TINSERT(") == 2
    if strategy == ir.OptimizationStrategy.AutoLayout:
        assert cpp.count("TMOV(") == 1
    _check_event_order(cpp, "TINSERT(")

    (wrapper,) = (output / "kernels/aiv").glob("*.cpp")
    original_wrapper = wrapper.read_bytes()
    event = sync_flag(passes.AutoSyncStrategy.EVENT)
    bufid = sync_flag(passes.AutoSyncStrategy.BUFID)
    flags = [bufid if flag == event else flag for flag in read_sync_metadata(pto, [])]
    write_sync_metadata(pto, passes.AutoSyncStrategy.BUFID, flags)
    pto.with_suffix(".cpp").unlink()
    with pytest.raises(ValueError, match=_MANUAL_REPACK_ERROR):
        rebuild_kernel_cpp_from_pto(output)
    assert wrapper.read_bytes() == original_wrapper


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_authored_nz_insert_accepts_manual_bufid_tokens(tmp_path, strategy):
    _compile(_insert_program(authored_nz=True), tmp_path, strategy, passes.AutoSyncStrategy.BUFID)
    (pto,) = (tmp_path / "ptoas").glob("*.pto")
    assert _MANUAL_REPACK not in pto.read_text()
    cpp = pto.with_suffix(".cpp").read_text()
    assert "TMOV(" not in cpp
    assert cpp.count("TINSERT(") == 2
    assert cpp.index("get_buf(PIPE_MTE3, 7, 0)") < cpp.index("TINSERT(")
    assert cpp.rindex("TINSERT(") < cpp.index("rls_buf(PIPE_MTE3, 7, 0)")


@pytest.mark.parametrize("strategy", _STRATEGIES)
@pytest.mark.parametrize("split", [False, True], ids=["grouped-override", "split-global"])
def test_fifo_synthesized_repack_checks_effective_bufid(tmp_path, strategy, split):
    bufid_program = _split_program() if split else _mixed_program(peer_bufid=True)
    bufid_sync = passes.AutoSyncStrategy.BUFID if split else passes.AutoSyncStrategy.EVENT
    bad = tmp_path / "bufid"
    with pytest.raises(RuntimeError, match=_MANUAL_REPACK_ERROR):
        _compile(bufid_program, bad, strategy, bufid_sync)
    (pto,) = (bad / "ptoas").glob("*.pto")
    assert (PTOAS_BUFFER_ID_SYNC_MARKER in pto.read_text().splitlines()) == (not split)

    event_program = _split_program() if split else _mixed_program(peer_bufid=False)
    good = tmp_path / "event"
    _compile(event_program, good, strategy, passes.AutoSyncStrategy.EVENT)
    (pto,) = (good / "ptoas").glob("*.pto")
    functions = [line for line in pto.read_text().splitlines() if line.lstrip().startswith("func.func")]
    marked = [line for line in functions if _MANUAL_REPACK in line]
    assert len(marked) == 1 and "#pto.kernel_kind<vector>" in marked[0]
    assert any("#pto.kernel_kind<cube>" in line for line in functions)

    cpp = pto.with_suffix(".cpp").read_text()
    assert ("TileSplitAxis::TILE_UP_DOWN" in cpp) == split
    _check_event_order(cpp, "TPUSH<")


@pytest.mark.parametrize("strategy", _STRATEGIES)
@pytest.mark.parametrize(
    "make_program",
    [_mixed_program, _split_program, _handwritten_split_program],
    ids=["ordinary", "split-gather", "split-tpush"],
)
def test_fifo_static_aiv_flags_require_an_authored_repack(tmp_path, strategy, make_program):
    bad = tmp_path / "synthesized"
    program = make_program(before=_AIV_FLAGS, after="")
    with pytest.raises(RuntimeError, match="explicit pipeline flags"):
        _compile(program, bad, strategy, passes.AutoSyncStrategy.EVENT)

    good = tmp_path / "authored"
    program = make_program(
        before=f"{_AUTHORED_REPACK}\n{_AIV_FLAGS}", after="", handoff_source="packed_source"
    )
    _compile(program, good, strategy, passes.AutoSyncStrategy.EVENT)
    (cpp,) = (good / "ptoas").glob("*.cpp")
    _check_event_order(cpp.read_text(), "TPUSH<")


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_fifo_cube_flags_preserve_automatic_vec_ordering(tmp_path, strategy):
    program = _mixed_program(setup=_CUBE_FLAGS, before="", after="")
    _compile(program, tmp_path, strategy, passes.AutoSyncStrategy.EVENT)
    (pto,) = (tmp_path / "ptoas").glob("*.pto")
    cube, vector = pto.read_text().split("func.func @kernel_aiv", 1)
    assert "pto.set_flag" in cube and "pto.set_flag" not in vector
    _check_event_order(pto.with_suffix(".cpp").read_text(), "TPUSH<")


def test_assigned_manual_tokens_preserve_effective_sync_policy(tmp_path):
    # The frontend can bind a void token call as an AssignStmt.
    program = _mixed_program(before=f"_acquire = {_GET_TOKEN}", after=f"_release = {_RELEASE_TOKEN}")
    strategy = ir.OptimizationStrategy.Default
    with pytest.raises(RuntimeError, match=_MANUAL_REPACK_ERROR):
        _compile(program, tmp_path / "bufid", strategy, passes.AutoSyncStrategy.BUFID)

    event = tmp_path / "event"
    _compile(program, event, strategy, passes.AutoSyncStrategy.EVENT)
    (pto,) = (event / "ptoas").glob("*.pto")
    source = pto.read_text()
    assert _MANUAL_REPACK in source
    assert 'pto.get_buf "TSTORE_VEC", 7, 0' in source
    assert 'pto.rls_buf "TSTORE_VEC", 7, 0' in source
    _check_event_order(pto.with_suffix(".cpp").read_text(), "TPUSH<")
