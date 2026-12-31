# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""DSA execution facts checked at the allocator boundary in the Default pipeline."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

from .test_dsa_reuse_dataflow_reference import _Access, _execute, _Issue, _native_order, _Wait, _witnesses

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _edge(
    args: str,
    body: str,
    pair: tuple[str, str],
    *,
    kind: str = "AIV",
    buffer: bool = False,
    inspect: Callable[[ir.Function], None] | None = None,
) -> tuple[bool, testing.DsaReusePenaltyEdge | None]:
    """Capture the real allocator input and finish placement in the same context."""
    function = pl.parse(
        f"@pl.function(type=pl.FunctionType.{kind})\ndef main({args}):\n" + indent(body, "    ")
    )
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "main", function.span)
    captured: list[tuple[bool, testing.DsaReusePenaltyEdge | None]] = []

    def before_pass(step: passes.Pass, candidate: ir.Program) -> None:
        if step.get_name() != "AllocateMemoryAddr":
            return
        fn = candidate.get_function("main")
        assert fn is not None
        if inspect is not None:
            inspect(fn)
        edges = testing.recognize_dsa_reuse_penalties(fn)
        assert all(edge["cost"] == 1 and edge["first_interval"] < edge["second_interval"] for edge in edges)
        assert len({(edge["first_interval"], edge["second_interval"]) for edge in edges}) == len(edges)
        matches = [
            edge
            for edge in edges
            if frozenset((edge["first_name"].split("__ssa")[0], edge["second_name"].split("__ssa")[0]))
            == frozenset(pair)
        ]
        assert len(matches) <= 1
        captured.append((bool(fn.attrs.get("buffer_ir_selected", False)), matches[0] if matches else None))

    with passes.PassContext(
        [passes.CallbackInstrument(before_pass=before_pass)],
        memory_planner=passes.MemoryPlanner.DSA_RP,
        enable_buffer_ir=buffer,
    ):
        PassManager(OptimizationStrategy.Default).run_passes(program)
    (result,) = captured
    return result


def _read_before_write(fn: ir.Function, reader: str, writer: str, result: str) -> str:
    sites = testing._collect_dsa_operation_sites(fn)
    (old,) = [site for site in sites if site["operation"].op.name == ir.get_op(reader).name]
    (new,) = [
        site
        for site in sites
        if site["operation"].op.name == ir.get_op(writer).name
        and site["result"] is not None
        and site["result"].name_hint.split("__ssa")[0] == result
    ]
    # The query takes positions in the effect list. Argument and result
    # indices are local to their respective lists and may both be zero.
    (read,) = [
        i
        for i, slot in enumerate(old["slots"])
        if slot["role"] == "payload" and not slot["is_result"] and slot["read"] == "always"
    ]
    (write,) = [
        i
        for i, slot in enumerate(new["slots"])
        if slot["role"] == "payload" and slot["is_result"] and slot["write"] == "always"
    ]
    (order,) = testing._compare_dsa_execution(fn, [(old["site"], read, False, new["site"], write)])
    return order


@pytest.mark.parametrize("fill", [False, True])
@pytest.mark.parametrize("fenced", [False, True])
def test_cast_read_before_refill(fill: bool, fenced: bool) -> None:
    args = "a: pl.Tensor[[8,32],pl.FP32], b: pl.Tensor[[8,32],pl.FP32]"
    payload = (
        "pl.tile.full([8,32],pl.FP32,1.0)" if fill else "pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)"
    )
    body = f"""payload = {payload}
used = pl.tile.cast(payload,pl.FP16)
{_FENCE if fenced else ""}
refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    # A fill can price the same pair through its own write. Require the
    # cast's read to have an independent witness before checking the edge.
    trace = (
        _Issue("payload", "V" if fill else "MTE2", (_Access("payload", "write", 0, 1024),)),
        _Issue("cast", "V", (_Access("payload", "read", 0, 1024), _Access("used", "write", 0, 512))),
        *((_Wait(),) if fenced else ()),
        _Issue("refill", "MTE2", (_Access("refill", "write", 0, 1024),)),
    )
    events: list[_Issue | _Wait] = []
    _execute(trace, {}, events)
    witnesses = _witnesses(events, "refill", bases={"used": 2048})
    cast_bytes = {byte for site, byte in witnesses if site == "cast"}
    assert cast_bytes == (set() if fenced else set(range(1024)))
    expected = "exposed" if cast_bytes else "excluded"
    assert expected == ("excluded" if fenced else "exposed")
    assert _native_order(body, "tile.cast", "tile.load", args=args) == expected

    def inspect(fn: ir.Function) -> None:
        assert _read_before_write(fn, "tile.cast", "tile.load", "refill") == expected

    selected, edge = _edge(args, body, ("payload", "refill"), inspect=inspect)
    assert not selected
    if fenced:
        assert edge is None
    else:
        assert edge is not None and edge["cost"] == 1 and edge["windows"] == []


def test_row_store_before_fill() -> None:
    def inspect(fn: ir.Function) -> None:
        assert _read_before_write(fn, "tile.store", "tile.full", "following") == "exposed"

    selected, edge = _edge(
        "dst: pl.Tensor[[1,16],pl.FP32]",
        """prior = pl.tile.full([4,16],dtype=pl.FP32,value=0.0)
view = pl.tile.slice(prior,[1,16],[2,0])
stored = pl.store(view,[0,0],dst)
following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)""",
        ("prior", "following"),
        inspect=inspect,
    )
    assert not selected
    assert edge is not None and edge["cost"] == 1 and edge["windows"] == [(128, 192, 0, 32)]


def _recognize(
    args: str, body: str, pair: tuple[str, str], *, kind: str = "AIV", buffer: bool = False
) -> tuple[bool, bool]:
    selected, edge = _edge(args, body, pair, kind=kind, buffer=buffer)
    return selected, edge is not None


def _windows(args: str, body: str, pair: tuple[str, str]) -> list[tuple[int, int, int, int]] | None:
    _, edge = _edge(args, body, pair)
    if edge is None:
        return None
    assert edge["first_name"].split("__ssa")[0] == pair[0]
    assert edge["second_name"].split("__ssa")[0] == pair[1]
    return edge["windows"]


@pytest.mark.parametrize("mode", ["direct", "reread", "index", "unrelated", "fenced", "partial"])
def test_vector_read_before_refill(mode: str) -> None:
    prelude = "other = pl.load(y,[0,0],[7,48],target_memory=pl.Mem.Vec)\n" if mode == "unrelated" else ""
    source = "a"
    if mode == "partial":
        source = "pl.tile.set_validshape(a,6,48)"
    between = {
        "reread": "late = pl.tile.cast(a,target_type=pl.FP32)\n",
        "fenced": "pl.system.barrier(pipe=pl.PipeType.ALL)\n",
    }.get(mode, "")
    row = "0"
    if mode in ("index", "unrelated"):
        payload = "b" if mode == "index" else "other"
        between = f"v = pl.tile.read({payload},[0,0])\nidx = pl.cast(v > 0.0,pl.INDEX)\n"
        row = "idx"
    value = "pl.add(b,late)" if mode == "reread" else "b"
    selected, hit = _recognize(
        "x: pl.Tensor[[7,48],pl.BF16], y: pl.Tensor[[8,48],pl.BF16], out: pl.Out[pl.Tensor[[7,48],pl.FP32]]",
        f"""{prelude}a = pl.load(x,[0,0],[7,48],target_memory=pl.Mem.Vec)
b = pl.tile.cast({source},target_type=pl.FP32)
{between}c = pl.load(y,[{row},0],[7,48],target_memory=pl.Mem.Vec)
d = pl.tile.cast(c,target_type=pl.FP32)
z = pl.add({value},d)
return pl.store(z,[0,0],out)""",
        ("a", "c"),
        buffer=mode == "direct",
    )
    assert not selected
    assert hit is (mode in ("direct", "reread", "unrelated"))


@pytest.mark.parametrize("initializer", [3, 5])
def test_fix_to_initializing_mad_on_common_visit(initializer: int) -> None:
    selected, hit = _recognize(
        "lhs: pl.Tensor[[16,16],pl.BF16], rhs: pl.Tensor[[16,16],pl.BF16], "
        "out: pl.InOut[pl.Tensor[[32,16],pl.FP32]]",
        f"""a = pl.load(lhs,[0,0],[16,16],target_memory=pl.Mem.Mat)
b = pl.load(rhs,[0,0],[16,16],target_memory=pl.Mem.Mat)
left = pl.move(a,target_memory=pl.Mem.Left)
right = pl.move(b,target_memory=pl.Mem.Right)
pl.system.syncall()
old = pl.tile.create([16,16],dtype=pl.FP32,target_memory=pl.Mem.Acc)
for z in pl.range(2):
    prior = pl.tile.matmul_acc(old,left,right,init_cond=z == 0)
    old = prior
pl.system.barrier(pipe=pl.PipeType.ALL)
drained = pl.store(old,[0,0],out)
seed = pl.tile.create([16,16],dtype=pl.FP32,target_memory=pl.Mem.Acc)
for k in pl.range(3,9,2):
    updated = pl.tile.matmul_acc(seed,left,right,init_cond=k == {initializer})
    result = pl.store(updated,[16,0],drained)
pl.system.syncall()""",
        ("old", "seed"),
        kind="AIC",
    )
    assert not selected
    assert hit is (initializer == 3)


@pytest.mark.parametrize("dtype", ["FP16", "BF16"])
@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("barrier", [False, True])
@pytest.mark.parametrize("buffer", [False, True])
def test_matrix_operand_refill_uses_actual_sites(dtype: str, side: str, barrier: bool, buffer: bool) -> None:
    # Both operands change, with different roots and different sizes.
    # An intervening transfer separates an extract from its consumer.
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if barrier else ""
    selected, hit = _recognize(
        f"x: pl.Tensor[[48,16],pl.{dtype}], w: pl.Tensor[[16,48],pl.{dtype}], "
        "out: pl.InOut[pl.Tensor[[48,48],pl.FP32]]",
        f"""a = pl.load(x,[0,0],[16,16],target_memory=pl.Mem.Mat)
b = pl.load(w,[0,0],[16,16],target_memory=pl.Mem.Mat)
c = pl.load(x,[16,0],[32,16],target_memory=pl.Mem.Mat)
d = pl.load(w,[0,16],[16,32],target_memory=pl.Mem.Mat)
r0 = pl.tile.extract(b,0,0,[16,16],target_memory=pl.Mem.Right)
l0 = pl.tile.extract(a,0,0,[16,16],target_memory=pl.Mem.Left)
p0 = pl.tile.matmul(l0,r0)
first = pl.tile.store(p0,[0,0],out)
{fence}
r1 = pl.tile.extract(d,0,0,[16,32],target_memory=pl.Mem.Right)
l1 = pl.tile.extract(c,0,0,[32,16],target_memory=pl.Mem.Left)
p1 = pl.tile.matmul(l1,r1)
return pl.tile.store(p1,[16,16],first)""",
        ("l0", "l1") if side == "Left" else ("r0", "r1"),
        kind="AIC",
        buffer=buffer,
    )
    # The explicit barrier also prevents selection of this function for Buffer IR.
    assert selected is (buffer and not barrier)
    assert hit is (not barrier and not buffer)


def _outstanding_at_write(trace: list[str]) -> bool:
    """Execute one concrete trace of the fixture's store and vector engines.

    The vector engine can read the original input without waiting for the
    outbound store. Consuming a reload of that store's result does wait.
    A fence ends all outstanding transfers. No compiler facts enter the trace.
    """
    pending = False
    for op in trace:
        if op == "store":
            pending = True
        elif op in {"fence", "consume_reload"}:
            pending = False
        elif op == "overwrite":
            if pending:
                return True
        else:
            assert op == "read_original"
    return False


@pytest.mark.parametrize("fence", ["none", "p", "q", "not p"])
@pytest.mark.parametrize("writer", ["p", "q", "not p"])
def test_guarded_store_matches_executed_paths(fence: str, writer: str) -> None:
    # Each if is a separate statement. Equal conditions correlate across
    # different control IDs, even when they select opposite paths.
    traces: list[list[str]] = []
    for p in (False, True):
        for q in (False, True):
            flags = {"none": False, "p": p, "q": q, "not p": not p}
            trace = ["store"] if p else []
            if flags[fence]:
                trace.append("fence")
            if flags[writer]:
                trace.append("overwrite")
            traces.append(trace)
    barrier = "" if fence == "none" else f"if {fence}:\n    pl.system.barrier(pipe=pl.PipeType.ALL)"
    _, hit = _recognize(
        "dst: pl.Tensor[[1,32],pl.FP32], out: pl.Tensor[[1,32],pl.FP32], "
        "p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL]",
        f"""prior = pl.tile.full([1,32],dtype=pl.FP32,value=0.0)
if p:
    a = pl.store(prior,[0,0],dst)
{barrier}
if {writer}:
    following = pl.tile.full([1,32],dtype=pl.FP32,value=1.0)
    b = pl.store(following,[0,0],out)""",
        ("prior", "following"),
    )
    assert hit == any(map(_outstanding_at_write, traces))


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("fenced", [False, True])
def test_correlated_boolean_guard(count: int, fenced: bool) -> None:
    flags = list("pqrs"[:count])
    args = ", ".join(f"{flag}: pl.Scalar[pl.BOOL]" for flag in flags)
    guard = " and ".join(flags)
    _, hit = _recognize(
        f"x: pl.Tensor[[8,32],pl.FP32], {args}",
        f"""prior = {_LOAD}
if {guard}:
    used = pl.tile.cast(prior,pl.FP16)
{_FENCE if fenced else ""}
if {guard}:
    incoming = {_LOAD}""",
        ("prior", "incoming"),
    )
    assert hit is not fenced


@pytest.mark.parametrize("trips", [2, 3, 4])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("fence_index", [0, 1, 2, 5])
def test_loop_store_matches_executed_visits(trips: int, fence_index: int, descending: bool) -> None:
    trace: list[str] = []
    bounds = f"{trips - 1}, -1, -1" if descending else str(trips)
    for i in reversed(range(trips)) if descending else range(trips):
        if i != 1:
            trace.extend(("overwrite", "store"))
        if i == fence_index:
            trace.append("fence")
    _, hit = _recognize(
        "a: pl.Tensor[[8,32],pl.FP32], b: pl.Tensor[[8,32],pl.FP32]",
        f"""for i in pl.range({bounds}):
    if i != 1:
        first = pl.tile.full([8,32],dtype=pl.FP32,value=0.0)
        used = pl.add(first,first)
        ax = pl.store(used,[0,0],a)
        second = pl.tile.full([8,32],dtype=pl.FP32,value=1.0)
        bx = pl.store(second,[0,0],b)
    if i == {fence_index}:
        pl.system.barrier(pipe=pl.PipeType.ALL)""",
        ("first", "second"),
    )
    assert hit == _outstanding_at_write(trace)


@pytest.mark.parametrize(("mode", "hit"), [("repeat", True), ("fence", False), ("once", False)])
def test_vec_payload_to_next_dma(mode: str, hit: bool) -> None:
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if mode == "fence" else ""
    _, found = _recognize(
        "x: pl.Tensor[[12,32],pl.FP16]",
        f"""for i in pl.range({1 if mode == "once" else 3}):
    incoming = pl.load(x,[i*4,0],[4,32],target_memory=pl.Mem.Vec)
    converted = pl.cast(incoming,target_type=pl.FP32)
    payload = pl.tile.full([4,96],dtype=pl.FP32,value=1.0)
    workspace = pl.tile.create([4,96],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    reduced = pl.tile.row_sum(payload,workspace)
    {fence}""",
        ("incoming", "payload"),
    )
    assert found is hit


@pytest.mark.parametrize("mode", ["repeat", "loop_head", "loop_tail", "fence"])
def test_vec_exit_reload(mode: str) -> None:
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    _, hit = _recognize(
        "x: pl.Tensor[[2,32],pl.FP16]",
        f"""for i in pl.range(3):
    {barrier if mode == "loop_head" else ""}
    payload = pl.tile.full([2,80],dtype=pl.FP32,value=1.0)
    workspace = pl.tile.create([2,80],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    reduced = pl.tile.row_sum(payload,workspace)
    {barrier if mode == "loop_tail" else ""}
{barrier if mode == "fence" else ""}
incoming = pl.load(x,[0,0],[2,32],target_memory=pl.Mem.Vec)
converted = pl.cast(incoming,target_type=pl.FP32)""",
        ("payload", "incoming"),
    )
    assert hit is (mode in ("repeat", "loop_head"))


@pytest.mark.parametrize("row", [0, 2])
def test_alternative_store_sites_share_one_charge(row: int) -> None:
    windows = _windows(
        "dst: pl.Tensor[[1,16],pl.FP32], out: pl.Out[pl.Tensor[[1,8],pl.FP32]], "
        "predicate: pl.Scalar[pl.BOOL]",
        f"""prior = pl.tile.full([4,16],dtype=pl.FP32,value=0.0)
if predicate:
    top = pl.tile.slice(prior,[1,16],[0,0])
    a = pl.store(top,[0,0],dst)
else:
    bottom = pl.tile.slice(prior,[1,16],[{row},0])
    b = pl.store(bottom,[0,0],dst)
following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)
return pl.store(following,[0,0],out)""",
        ("prior", "following"),
    )
    assert windows == sorted({(0, 64, 0, 32), (64 * row, 64 * (row + 1), 0, 32)})


def test_fragmented_terminal_store_keeps_both_sides_of_later_read() -> None:
    windows = _windows(
        "dst: pl.Tensor[[4,16],pl.FP32], out: pl.Out[pl.Tensor[[1,8],pl.FP32]]",
        """prior = pl.tile.full([4,16],dtype=pl.FP32,value=0.0)
a = pl.store(prior,[0,0],dst)
view = pl.tile.slice(prior,[1,16],[1,0])
b = pl.store(view,[0,0],a)
following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)
return pl.store(following,[0,0],out)""",
        ("prior", "following"),
    )
    # The full store independently covers all rows, including the later read.
    assert windows == []


@pytest.mark.parametrize("rows", [16, 17, 128])
def test_pitched_store_respects_work_limits_without_pricing_a_prefix(rows: int) -> None:
    windows = _windows(
        f"dst: pl.Tensor[[{rows},8],pl.FP32], out: pl.Out[pl.Tensor[[1,8],pl.FP32]]",
        f"""prior = pl.tile.full([{rows},16],dtype=pl.FP32,value=0.0)
view = pl.tile.slice(prior,[{rows},8],[0,0])
a = pl.store(view,[0,0],dst)
following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)
return pl.store(following,[0,0],out)""",
        ("prior", "following"),
    )
    expected = [(64 * i, 64 * i + 32, 0, 32) for i in range(rows)] if rows == 16 else None
    assert windows == expected


@pytest.mark.parametrize("cols", [32, 80])
def test_vec_refill_distinguishes_workspace_from_payload(cols: int) -> None:
    windows = _windows(
        "x: pl.Tensor[[8,16],pl.FP16]",
        f"""for row in pl.range(0,8,2):
    incoming = pl.load(x,[row,0],[2,16],target_memory=pl.Mem.Vec)
    wide = pl.cast(incoming,target_type=pl.FP32)
    payload = pl.tile.full([2,{cols}],dtype=pl.FP32,value=1.0)
    workspace = pl.tile.create([2,{cols}],dtype=pl.FP32,target_memory=pl.Mem.Vec)
    reduced = pl.tile.row_sum(payload,workspace)""",
        ("incoming", "workspace"),
    )
    assert windows == ([(0, 64, 0, 256), (0, 64, 320, 576)] if cols == 80 else None)


@pytest.mark.parametrize("fenced", [False, True])
def test_partial_windows_keep_the_same_guard(fenced: bool) -> None:
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if fenced else ""
    windows = _windows(
        "dst: pl.Tensor[[1,16],pl.FP32], p: pl.Scalar[pl.BOOL]",
        f"""prior = pl.tile.full([4,16],dtype=pl.FP32,value=0.0)
if p:
    top = pl.tile.slice(prior,[1,16],[0,0])
    a = pl.store(top,[0,0],dst)
    {fence}
else:
    bottom = pl.tile.slice(prior,[1,16],[2,0])
    b = pl.store(bottom,[0,0],dst)
payload = pl.tile.full([2,80],dtype=pl.FP32,value=1.0)
workspace = pl.tile.create([2,80],dtype=pl.FP32,target_memory=pl.Mem.Vec)
reduced = pl.tile.row_sum(payload,workspace)""",
        ("prior", "workspace"),
    )
    rows = [2] if fenced else [0, 2]
    assert windows == [(64 * r, 64 * (r + 1), x, x + 256) for r in rows for x in (0, 320)]


@pytest.mark.parametrize(
    ("row", "fenced", "expected"),
    [
        ("(i % 2) * 2", False, [(0, 32, 0, 32), (0, 32, 64, 96)]),
        ("((i + 1) // 2) * 2", False, [(0, 32, 0, 32), (0, 32, 64, 96)]),
        ("i * 0", False, [(0, 32, 0, 32)]),
        ("(i % 2) * 2", True, None),
    ],
)
def test_dynamic_store_keeps_paired_windows_from_each_visit(row: str, fenced: bool, expected) -> None:
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if fenced else ""
    windows = _windows(
        "x: pl.Tensor[[12,16],pl.FP16], out: pl.Out[pl.Tensor[[6,16],pl.FP16]], "
        "scratch: pl.Out[pl.Tensor[[3,16],pl.FP16]]",
        f"""for i in pl.range(3):
    fill = pl.tile.full([1,16],dtype=pl.FP16,value=2.0)
    scratch = pl.store(fill,[i,0],scratch)
    data = pl.load(x,[i*4,0],[4,16],target_memory=pl.Mem.Vec)
    result = pl.abs(data)
    row = {row}
    view = pl.tile.slice(result,[1,16],[row,0])
    out = pl.store(view,[i*2,0],out)
    {fence}""",
        ("fill", "result"),
    )
    assert windows == expected


_LOOP_ARGS = "x: pl.Tensor[[8,32],pl.FP32], n: pl.Scalar[pl.INDEX]"
_FENCE = "pl.system.barrier(pipe=pl.PipeType.ALL)"
# Both writes use MTE2. Only a pending V read can witness the handoff.
_LOAD = "pl.load(x,[0,0],[8,32],target_memory=pl.Mem.Vec)"


def _independent_suffix(prefix: str, buffer: bool, tail: str = "", extra_args: str = "") -> str:
    orders: list[str] = []

    def inspect(fn: ir.Function) -> None:
        orders.append(_read_before_write(fn, "tile.cast", "tile.load", "incoming"))

    args = f"{_LOOP_ARGS}, p: pl.Scalar[pl.BOOL]{extra_args}"
    body = f"""{prefix}
prior = {_LOAD}
used = pl.tile.cast(prior,pl.FP16)
incoming = {_LOAD}
{tail}"""
    direct = _native_order(body, "tile.cast", "tile.load", args=args)
    _, edge = _edge(args, body, ("prior", "incoming"), buffer=buffer, inspect=inspect)
    (order,) = orders
    assert direct == order
    assert (edge is not None) == (order == "exposed")
    return order


@pytest.mark.parametrize("buffer", [False, True])
@pytest.mark.parametrize("op", ["abs", "neg", "exp", "sqrt"])
@pytest.mark.parametrize("live", [False, True])
def test_independent_suffix_after_local_issue(buffer: bool, op: str, live: bool) -> None:
    # The prefix result may stay live. The independent cast read still
    # precedes the first write to the incoming allocation on another pipe.
    prefix = f"data = {_LOAD}\nresult = pl.tile.{op}(data)\n{_FENCE}"
    tail = "later = pl.tile.abs(result)" if live else ""
    assert _independent_suffix(prefix, buffer, tail) == "exposed"


@pytest.mark.parametrize("buffer", [False, True])
@pytest.mark.parametrize("trips", [9, 10, 17, 18])
@pytest.mark.parametrize("guard", [False, True])
def test_independent_suffix_after_ordering_issue(buffer: bool, trips: int, guard: bool) -> None:
    # Neither a dead guard nor saturation can establish first use.
    # The final root ALL covers every possible omission in the loop.
    prefix = f"if p:\n    {_FENCE}\n" if guard else ""
    prefix += f"""for i in pl.range({trips}):
    pl.system.syncall()
    if i*i == 4:
        {_FENCE}
{_FENCE}"""
    assert _independent_suffix(prefix, buffer) == "exposed"


@pytest.mark.parametrize("trips", [9, 10, 17, 18])
@pytest.mark.parametrize("event", ["set_flag", "wait_flag"])
def test_unsupported_loop_event_blocks_recovery(trips: int, event: str) -> None:
    # Loop-local events have no supported occurrence proof. A later ALL
    # cannot turn a missing token into a valid event or a bounded omission.
    prefix = f"""for i in pl.range({trips}):
    pl.system.{event}(pl.PipeType.V,pl.PipeType.MTE2,0)
    if i*i == 4:
        {_FENCE}
{_FENCE}"""
    assert _independent_suffix(prefix, False) == "unknown"


@pytest.mark.parametrize("buffer", [False, True])
@pytest.mark.parametrize("wait", ["", "pl.system.barrier(pipe=pl.PipeType.V)", f"if p:\n    {_FENCE}"])
def test_omitted_issue_needs_covering_wait(buffer: bool, wait: str) -> None:
    # A conditional wait is outside the root region. Neither it nor a
    # scoped wait can establish the covering proof for the suffix.
    prefix = f"data = {_LOAD}\nresult = pl.tile.neg(data)\n{wait}"
    assert _independent_suffix(prefix, buffer) == "unknown"


@pytest.mark.parametrize("trips", [0, 9, 18])
@pytest.mark.parametrize("count", [1, 9])
def test_skipped_store_history(trips: int, count: int) -> None:
    # A ninth store exhausts the bounded GM history. Skipping the loop
    # cannot prove that the same dynamic checks would have succeeded.
    stores = "\n".join(f"    out{j} = pl.store(data,[0,0],dst)" for j in range(count))
    prefix = f"""data = pl.tile.full([8,32],pl.FP32,1.0)
for i in pl.range({trips}):
{stores}
    if i*i == 4:
        {_FENCE}
{_FENCE}"""
    order = _independent_suffix(prefix, False, extra_args=", dst: pl.InOut[pl.Tensor[[8,32],pl.FP32]]")
    assert order == ("exposed" if trips == 0 or count == 1 and trips == 9 else "unknown")


@pytest.mark.parametrize("trips", [0, 9, 18])
@pytest.mark.parametrize("issue", ["pl.tile.abs(tmp)", "pl.tile.full([8,32],pl.FP32,1.0)"])
def test_skipped_dependency_failure(trips: int, issue: str) -> None:
    prefix = f"""data = {_LOAD}
tmp = pl.tile.neg(data)
{_FENCE}
for i in pl.range({trips}):
    item = {issue}
    if i*i == 4:
        {_FENCE}
{_FENCE}"""
    assert _independent_suffix(prefix, False) == ("exposed" if trips == 0 else "unknown")


@pytest.mark.parametrize("trips", [0, 18])
@pytest.mark.parametrize("inside", [False, True])
def test_recovery_keeps_signal_uncertainty(trips: int, inside: bool) -> None:
    signal = "pl.system.set_flag(pl.PipeType.V,pl.PipeType.MTE2,0)"
    wait = "pl.system.wait_flag(pl.PipeType.V,pl.PipeType.MTE2,0)"
    prefix = f"""{"" if inside else signal}
for i in pl.range({trips}):
    {signal if inside else _FENCE}
    if i*i == 4:
        {_FENCE}
{_FENCE}
{wait}"""
    # Only the exact bypass can use a matching preheader signal.
    # An ALL covers completion but cannot manufacture the matching token.
    assert _independent_suffix(prefix, False) == ("exposed" if trips == 0 and not inside else "unknown")


@pytest.mark.parametrize("trips", [0, 9, 18])
@pytest.mark.parametrize("row", [0, 8])
@pytest.mark.parametrize("inside", [False, True])
def test_recovery_store_reload(trips: int, row: int, inside: bool) -> None:
    store = "saved = pl.store(data,[0,0],dst)"
    prefix = f"""data = pl.tile.full([8,32],pl.FP32,1.0)
{"" if inside else store}
for i in pl.range({trips}):
    {store if inside else _FENCE}
    if i*i == 4:
        {_FENCE}
{_FENCE}
reload = pl.load(dst,[{row},0],[8,32],target_memory=pl.Mem.Vec)"""
    order = _independent_suffix(prefix, False, extra_args=", dst: pl.InOut[pl.Tensor[[16,32],pl.FP32]]")
    # A root wait covers the known preheader store. A skipped dynamic
    # store still needs an independent proof of its transfer checks.
    assert order == ("unknown" if inside and trips == 18 else "exposed")


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("wait", ["", _FENCE])
def test_nested_omission_needs_root_wait(nested: bool, wait: str) -> None:
    body = f"""pl.system.syncall()
if i*i == 4:
    {_FENCE}"""
    if nested:
        body = "for j in pl.range(2):\n" + indent(body, "    ")
    prefix = f"for i in pl.range(18):\n{indent(body, '    ')}\n{wait}"
    assert _independent_suffix(prefix, False) == ("exposed" if wait else "unknown")


@pytest.mark.parametrize("trips", [0, 18])
def test_empty_loop_and_bypass(trips: int) -> None:
    # An empty body cannot introduce an omission. A proven zero-trip
    # edge must also bypass an otherwise unsupported event.
    prefix = f"for i in pl.range({trips}):\n    pass"
    assert _independent_suffix(prefix, False) == "exposed"
    if trips == 0:
        prefix = "for i in pl.range(0):\n    pl.system.wait_flag(pl.PipeType.V,pl.PipeType.MTE2,0)"
        assert _independent_suffix(prefix, False) == "exposed"


def test_break_bypasses_covering_wait() -> None:
    prefix = f"""for i in pl.range(18):
    pl.system.syncall()
    if i == 0:
        break
    {_FENCE}"""
    assert _independent_suffix(prefix, False) == "unknown"


@pytest.mark.parametrize("guard", ["n > 0", "n % 2 == 0", "p and q and r and s", "p and q and r and s and t"])
@pytest.mark.parametrize("fenced", [False, True])
def test_independent_prefix_order_and_penalty(guard: str, fenced: bool) -> None:
    args = _LOOP_ARGS
    if guard.startswith("p"):
        args += "".join(f", {flag}: pl.Scalar[pl.BOOL]" for flag in guard.split(" and "))
    body = f"""if {guard}:
    {_FENCE}
prior = {_LOAD}
used = pl.tile.cast(prior,pl.FP16)
{_FENCE if fenced else ""}
incoming = {_LOAD}"""

    orders: list[str] = []

    def inspect(fn: ir.Function) -> None:
        sites = testing._collect_dsa_operation_sites(fn)
        (cast,) = [site for site in sites if site["operation"].op.name == ir.get_op("tile.cast").name]
        refill = [site for site in sites if site["operation"].op.name == ir.get_op("tile.load").name][-1]
        pair = (cast["site"], 0, False, refill["site"], len(refill["slots"]) - 1)
        orders.extend(testing._compare_dsa_execution(fn, [pair]))

    selected, edge = _edge(args, body, ("prior", "incoming"), inspect=inspect)
    assert not selected
    assert (orders, edge is not None) == (["excluded"] if fenced else ["exposed"], not fenced)


_EXTRA_FLAGS = "".join(f", {name}: pl.Scalar[pl.BOOL]" for name in "qrst")
_BOOL_ARGS = _LOOP_ARGS + ", p: pl.Scalar[pl.BOOL]" + _EXTRA_FLAGS
_READ_CAST = f"prior = {_LOAD}\nused = pl.tile.cast(prior,pl.FP16)"


@pytest.mark.parametrize("count", [4, 5])
def test_dead_boolean_guards_before_suffix(count: int) -> None:
    prefix = "".join(f"if {flag}:\n    {_FENCE}\n" for flag in "pqrst"[:count])
    assert _independent_suffix(prefix + _FENCE, False, extra_args=_EXTRA_FLAGS) == "exposed"


@pytest.mark.parametrize("delay", ["none", "then", "else"])
@pytest.mark.parametrize(
    ("outer", "inner", "other", "expected"),
    [
        ("p or (q and r and s and t)", "p or q", "not p", "unknown"),
        ("p or (q and r and s)", "p or q", "not p", "excluded"),
        ("p or (q and r and s)", "not (p or q)", "p", "exposed"),
        ("p or n % 2 == 3", "p", "not p", "unknown"),
        ("p or n % 2 == 3", "p", "q or not p", "unknown"),
    ],
)
def test_joined_guard_retains_arm_choices(
    delay: str, outer: str, inner: str, other: str, expected: str
) -> None:
    # Enumerate all 32 valuations independently of the compiler.
    # A missing fifth operand is equivalent to fixing t=True.
    if "n %" not in outer:
        bypasses = []
        for p, q, r, s, t in product((False, True), repeat=5):
            taken = p or (q and r and s and (t or "and t" not in outer))
            wait = (p or q) if taken else not p
            if inner.startswith("not"):
                wait = not wait
            bypasses.append(not wait)
        assert len(bypasses) == 32
        assert any(bypasses) == (expected == "exposed")

    # The five-input split exceeds the cap. The then arm binds q later,
    # and a bypass there requires p=False while the else bypass needs p=True.
    # An unmatched arm can reach the refill before the delayed arm joins.
    # For the modulo guard only the else arm introduces q.
    padding = "".join(f"    tmp{i} = n + {i}\n" for i in range(40))
    then_delay = padding if delay == "then" else ""
    else_delay = padding if delay == "else" else ""
    body = f"""{_READ_CAST}
if {outer}:
{then_delay}    if {inner}:
        {_FENCE}
else:
{else_delay}    if {other}:
        {_FENCE}
incoming = {_LOAD}"""
    assert _native_order(body, "tile.cast", "tile.load", args=_BOOL_ARGS) == expected


@pytest.mark.parametrize("stop", ["1", "2", "n"])
@pytest.mark.parametrize("guard", ["not p", "saved"])
def test_live_boolean_across_visits(stop: str, guard: str) -> None:
    # The only candidate read is under p. The refill requires the opposite
    # value even when the read and refill occur on different visits.
    body = f"""saved = not p
for i in pl.range({stop}):
    if p:
{indent(_READ_CAST, "        ")}
    if {guard}:
        incoming = {_LOAD}"""
    assert _native_order(body, "tile.cast", "tile.load", args=_BOOL_ARGS) == "excluded"


def test_live_boolean_in_dma_origin() -> None:
    # Full-height DMA requires row zero. The only path issuing the read
    # fixes p=True, so an invalid row cannot become a feasible witness.
    body = f"""offset = pl.cast(p,pl.INDEX)
if p:
{indent(_READ_CAST, "    ")}
incoming = pl.load(x,[offset,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load", args=_BOOL_ARGS) == "unknown"


@pytest.mark.parametrize("stop", ["n", "7", "64", "1000000"])
@pytest.mark.parametrize("wait", ["none", "head", "tail"])
def test_native_loop_exit(stop: str, wait: str) -> None:
    # A head wait covers the previous visit, leaving the last read pending.
    # For runtime n a single visit is a witness. Zero visits issue no read.
    selected, hit = _recognize(
        _LOOP_ARGS,
        f"""for i in pl.range({stop}):
    {_FENCE if wait == "head" else ""}
    payload = {_LOAD}
    used = pl.tile.cast(payload,pl.FP16)
    {_FENCE if wait == "tail" else ""}
incoming = {_LOAD}""",
        ("payload", "incoming"),
    )
    assert not selected
    assert hit is (wait != "tail")


@pytest.mark.parametrize("stop", ["n", "7", "64", "1000000"])
@pytest.mark.parametrize("fenced", [False, True])
def test_native_loop_independent_suffix(stop: str, fenced: bool) -> None:
    # Neither endpoint depends on the number of visits or on the loop body.
    selected, hit = _recognize(
        _LOOP_ARGS,
        f"""for i in pl.range({stop}):
    scratch = pl.tile.full([8,32],pl.FP32,1.0)
    other = pl.tile.cast(scratch,pl.FP16)
prior = {_LOAD}
used = pl.tile.cast(prior,pl.FP16)
{_FENCE if fenced else ""}
incoming = {_LOAD}""",
        ("prior", "incoming"),
    )
    assert not selected
    assert hit is not fenced


@pytest.mark.parametrize("delay_true", [False, True])
@pytest.mark.parametrize("early_exit", [False, True])
@pytest.mark.parametrize("mode", ["opposite", "paired", "fenced"])
def test_recovery_keeps_paired_windows(delay_true: bool, early_exit: bool, mode: str) -> None:
    # The independent delay changes when the joined guard reaches the
    # loop. Only the matching arm can connect the stored row to the write.
    delay = f"    {_FENCE}\n" * 160
    jump = "if i == 18:\n        break" if early_exit else ""
    prefix = f"""if {"p" if delay_true else "not p"}:
{delay}if n % 2 == 0:
    {_FENCE}
for i in pl.range(1000000):
    if i * i == 484:
        {_FENCE}
    {jump}"""
    read = """prior = pl.tile.full([4,16],dtype=pl.FP32,value=0.0)
view = pl.tile.slice(prior,[1,16],[2,0])
stored = pl.store(view,[0,0],dst)"""
    write = "following = pl.tile.full([1,8],dtype=pl.FP32,value=1.0)"
    if mode == "opposite":
        suffix = f"if p:\n{indent(read, '    ')}\nelse:\n    {write}"
    else:
        suffix = f"{read}\n{_FENCE if mode == 'fenced' else ''}\n{write}"
    orders: list[str] = []

    def inspect(fn: ir.Function) -> None:
        sites = testing._collect_dsa_operation_sites(fn)
        (store,) = [site for site in sites if site["operation"].op.name == ir.get_op("tile.store").name]
        fill = [site for site in sites if site["operation"].op.name == ir.get_op("tile.full").name][-1]
        orders.extend(testing._compare_dsa_execution(fn, [(store["site"], 0, False, fill["site"], 0)]))

    selected, edge = _edge(
        "dst: pl.Tensor[[1,16],pl.FP32], p: pl.Scalar[pl.BOOL], n: pl.Scalar[pl.INDEX]",
        f"{prefix}\n{suffix}",
        ("prior", "following"),
        inspect=inspect if mode == "paired" else None,
    )
    assert not selected
    if mode == "paired" and not early_exit:
        assert orders == ["exposed"]
        assert edge is not None and edge["windows"] == [(128, 192, 0, 32)]
    else:
        # Default lowering of the early exit leaves both endpoints
        # unresolved. Record the raw answer before lifetime selection.
        if mode == "paired":
            assert orders == ["unknown"]
        assert edge is None


@pytest.mark.parametrize("placement", ["direct", "after_loop", "delayed", "loop_suffix"])
@pytest.mark.parametrize("fenced", [False, True])
def test_native_loop_unresolved_guard_preserves_independent_suffix(placement: str, fenced: bool) -> None:
    # The nonlinear predicate defeats the induction partition. Every path
    # still reaches the end of this finite loop. Only the longer arm can
    # issue the pair when the same predicate guards the suffix.
    prefix = ""
    suffix = f"""prior = {_LOAD}
used = pl.tile.cast(prior,pl.FP16)
{_FENCE if fenced else ""}
incoming = {_LOAD}"""
    if placement == "after_loop":
        prefix = f"for j in pl.range(2):\n    {_FENCE}\n"
    elif placement == "delayed":
        prefix = f"if n > 0:\n    {_FENCE}\n"
        suffix = "if n > 0:\n" + indent(suffix, "    ")
    elif placement == "loop_suffix":
        # A tail wait isolates the two visits of this independent loop.
        suffix = "for j in pl.range(2):\n" + indent(f"{suffix}\n{_FENCE}", "    ")
    selected, hit = _recognize(
        _LOOP_ARGS,
        f"""{prefix}for i in pl.range(1000000):
    if i * i == 484:
        {_FENCE}
{suffix}""",
        ("prior", "incoming"),
    )
    assert not selected
    assert hit is not fenced


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("fenced", [False, True])
def test_native_loop_adjacent_visits_after_prior_loop(nested: bool, fenced: bool) -> None:
    # The conditional wait at i = 22 cannot cover the first backedge.
    prefix = f"for j in pl.range(2):\n    {_FENCE}\n"
    work = f"""payload = {_LOAD}
used = pl.tile.cast(payload,pl.FP16)"""
    if nested:
        prefix = ""
        work = "for j in pl.range(2):\n" + indent(work, "    ")
    selected, hit = _recognize(
        _LOOP_ARGS,
        f"""{prefix}for i in pl.range(1000000):
    incoming = {_LOAD}
    {_FENCE}
{indent(work, "    ")}
    if i * i == 484:
        {_FENCE}
    {_FENCE if fenced else ""}""",
        ("incoming", "payload"),
    )
    assert not selected
    assert hit is not fenced


@pytest.mark.parametrize("stop", ["n", "64"])
@pytest.mark.parametrize("mode", ["repeat", "fenced", "nested"])
def test_native_loop_carried_handoff(stop: str, mode: str) -> None:
    # The unconditional middle barrier leaves only the backedge direction.
    work = f"""payload = {_LOAD}
used = pl.tile.cast(payload,pl.FP16)"""
    if mode == "nested":
        work = "for j in pl.range(2):\n" + indent(work, "    ")
    selected, hit = _recognize(
        _LOOP_ARGS,
        f"""for i in pl.range({stop}):
    incoming = {_LOAD}
    {_FENCE}
{indent(work, "    ")}
    {_FENCE if mode == "fenced" else ""}""",
        ("incoming", "payload"),
    )
    assert not selected
    assert hit is (mode != "fenced")


@pytest.mark.parametrize(
    ("stop", "guard", "expected"),
    [
        ("n", "n < 2", False),
        ("n", "n >= 2", True),
        ("n", "i == n - 1", False),
        ("n", "i == n - 2", True),
        ("(n + 7) // 8", "n <= 8", False),
        ("(n + 7) // 8", "n >= 9", True),
        ("64", "i == 42", True),
        ("64", "i == 63", False),
    ],
)
def test_native_loop_guarded_backedge(stop: str, guard: str, expected: bool) -> None:
    # A visit issuing the read must also have a successor issuing the refill.
    selected, hit = _recognize(
        _LOOP_ARGS,
        f"""for i in pl.range({stop}):
    incoming = {_LOAD}
    {_FENCE}
    if {guard}:
        payload = {_LOAD}
        used = pl.tile.cast(payload,pl.FP16)""",
        ("incoming", "payload"),
    )
    assert not selected
    assert hit is expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
