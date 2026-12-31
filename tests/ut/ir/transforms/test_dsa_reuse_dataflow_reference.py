# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tiny executable reference for DSA-RP reuse.

Adapted from the production trace enumerator. Run concrete fixtures, then
scan every earlier issue for each byte. This oracle has no compiler input,
worklist, merged state, or assumption about waits inferred from an opcode.
"""

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum, auto
from itertools import product
from random import Random
from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing


@dataclass(frozen=True)
class _Access:
    root: str
    kind: str
    start: int
    end: int
    generation: int = 0


@dataclass(frozen=True)
class _Issue:
    site: str
    pipe: str
    slots: tuple[_Access, ...]


@dataclass(frozen=True)
class _Wait:
    producer: str | None = None
    receiver: str | None = None

    def covers(self, old: _Issue, new: _Issue) -> bool:
        return self.producer in (None, old.pipe) and self.receiver in (None, new.pipe)


@dataclass(frozen=True)
class _If:
    guard: Callable[[dict[str, int]], bool]
    body: tuple


@dataclass(frozen=True)
class _Loop:
    index: str
    visits: range
    body: tuple


class _Exit(Enum):
    BREAK = auto()
    CONTINUE = auto()
    RETURN = auto()


def _execute(program: tuple, env: dict[str, int], events: list[_Issue | _Wait]) -> _Exit | None:
    for node in program:
        if isinstance(node, _If):
            if node.guard(env):
                jump = _execute(node.body, env, events)
                if jump is not None:
                    return jump
        elif isinstance(node, _Loop):
            for value in node.visits:
                jump = _execute(node.body, {**env, node.index: value}, events)
                if jump == _Exit.BREAK:
                    break
                if jump == _Exit.RETURN:
                    return jump
        elif isinstance(node, _Exit):
            return node
        else:
            events.append(node)
    return None


def _paths(program: tuple, *guards: str) -> list[list[_Issue | _Wait]]:
    paths = []
    for values in product((False, True), repeat=len(guards)):
        events: list[_Issue | _Wait] = []
        _execute(program, dict(zip(guards, values, strict=True)), events)
        paths.append(events)
    return paths


def _witnesses(
    path: list[_Issue | _Wait], incoming: str, bases: dict[str, int] | None = None
) -> set[tuple[str, int]]:
    """Return each exposed old site and physical byte for a fresh incoming write."""
    offsets = bases or {}

    def touches(slot: _Access, byte: int) -> bool:
        base = offsets.get(slot.root, 0)
        return base + slot.start <= byte < base + slot.end

    witnesses = set()
    for j, new in enumerate(path):
        if not isinstance(new, _Issue) or new.site != incoming:
            continue
        for dst in new.slots:
            if dst.kind != "write":
                continue
            base = offsets.get(dst.root, 0)
            for byte in range(base + dst.start, base + dst.end):
                # All slots observe the same incoming state. A read of
                # this byte in the same issue prevents initialization.
                if any(
                    slot.root == dst.root
                    and slot.generation == dst.generation
                    and touches(slot, byte)
                    and (i < j or slot.kind == "read")
                    for i, event in enumerate(path[: j + 1])
                    if isinstance(event, _Issue)
                    for slot in event.slots
                ):
                    continue
                for i, old in enumerate(path[:j]):
                    if not isinstance(old, _Issue) or old.pipe == new.pipe:
                        continue
                    if any(isinstance(wait, _Wait) and wait.covers(old, new) for wait in path[i + 1 : j]):
                        continue
                    if any(slot.root != dst.root and touches(slot, byte) for slot in old.slots):
                        witnesses.add((old.site, byte))
    return witnesses


_READ = _Issue("read", "V", (_Access("a", "read", 0, 4),))
_REFILL = _Issue("refill", "MTE2", (_Access("b", "write", 0, 4),))
_FENCE = _Wait()


@pytest.mark.parametrize(
    ("trips", "wait_on", "exposed"),
    [(2, True, False), (2, False, True), (0, False, False), (1, False, False)],
)
def test_nested_singleton_and_outer_successor(trips: int, wait_on: bool, exposed: bool) -> None:
    program = (
        _Loop(
            "i",
            range(trips),
            (
                _Loop(
                    "j",
                    range(1),
                    (
                        _If(lambda env: env["i"] == 1, (_REFILL,)),
                        _If(lambda env: env["i"] == 0 and bool(env["p"]), (_READ,)),
                    ),
                ),
                _If(lambda env: env["p"] == wait_on, (_FENCE,)),
            ),
        ),
    )
    bypass, taken = _paths(program, "p")
    assert not _witnesses(bypass, "refill")
    assert bool(_witnesses(taken, "refill")) == exposed


def test_opposite_guards_and_conditional_wait() -> None:
    opposite = (_If(lambda env: bool(env["p"]), (_READ,)), _If(lambda env: not env["p"], (_REFILL,)))
    assert not any(_witnesses(path, "refill") for path in _paths(opposite, "p"))
    fenced = (_READ, _If(lambda env: bool(env["p"]), (_FENCE,)), _REFILL)
    assert [bool(_witnesses(path, "refill")) for path in _paths(fenced, "p")] == [True, False]
    # An opaque call that may wait has two possible completions. Neither
    # a definite exclusion nor a certified exposure follows from this.
    opaque = (
        _Loop(
            "i",
            range(2),
            (
                _Loop(
                    "j",
                    range(1),
                    (
                        _If(lambda env: env["i"] == 1, (_REFILL,)),
                        _If(lambda env: env["i"] == 0 and bool(env["p"]), (_READ,)),
                    ),
                ),
                _If(lambda env: bool(env["p"] and env["may_wait"]), (_FENCE,)),
            ),
        ),
    )
    assert [bool(_witnesses(path, "refill")) for path in _paths(opaque, "p", "may_wait")] == [
        False,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("jump", list(_Exit))
def test_early_exit_targets(jump: _Exit) -> None:
    program = (
        _Loop("i", range(2, 8, 2), (_If(lambda env: env["i"] == 4, (jump,)), _READ)),
        _REFILL,
    )
    (path,) = _paths(program)
    assert path.count(_READ) == (2 if jump == _Exit.CONTINUE else 1)
    assert bool(_witnesses(path, "refill")) == (jump != _Exit.RETURN)


def test_loop_head_wait_leaves_final_read_exposed() -> None:
    (path,) = _paths((_Loop("i", range(2), (_FENCE, _READ)), _REFILL))
    assert _witnesses(path, "refill") == {("read", byte) for byte in range(4)}


def test_two_readers_and_receiver_specific_waits() -> None:
    store = _Issue("store", "MTE3", _READ.slots)
    path: list[_Issue | _Wait] = [_READ, store, _REFILL]
    assert _witnesses(path, "refill") == {(site, byte) for site in ("read", "store") for byte in range(4)}
    path.insert(2, _Wait("V", "MTE3"))
    assert _witnesses(path, "refill") == {(site, byte) for site in ("read", "store") for byte in range(4)}
    path.insert(2, _Wait("V", "MTE2"))
    assert _witnesses(path, "refill") == {("store", byte) for byte in range(4)}
    path.insert(2, _FENCE)
    assert not _witnesses(path, "refill")


def test_write_only_and_partial_placement() -> None:
    old = _Issue("fill", "V", (_Access("a", "write", 0, 4),))
    assert _witnesses([old, _REFILL], "refill", {"b": 2}) == {("fill", 2), ("fill", 3)}
    assert not _witnesses([old, _REFILL], "refill", {"b": 4})
    assert not _witnesses([old, _Wait("V", "MTE2"), _REFILL], "refill")


def test_simultaneous_slots_and_fresh_generations() -> None:
    # A same-issue operand is not an earlier access. A read-modify-write
    # cannot initialize the consumed bytes, regardless of slot order.
    simultaneous = _Issue("refill", "MTE2", _READ.slots + _REFILL.slots)
    assert not _witnesses([simultaneous], "refill")
    for slots in ((_Access("b", "read", 0, 2), *_REFILL.slots), (*_REFILL.slots, _Access("b", "read", 0, 2))):
        update = _Issue("update", "MTE2", slots)
        assert _witnesses([_READ, update], "update") == {("read", 2), ("read", 3)}
        assert not _witnesses([_READ, update, _REFILL], "refill")
    fresh = _Issue("fresh", "MTE2", (_Access("b", "write", 0, 4, generation=1),))
    assert _witnesses([_READ, _REFILL, fresh], "fresh") == {("read", byte) for byte in range(4)}


def _store_witnesses(
    second: int | None,
    row: int,
    wait: _Wait | None = None,
    *,
    ordered_writes: bool = True,
    ordered_starts: bool = False,
) -> set[tuple[str, int]]:
    """Follow predecessors on one concrete layout with specified target guarantees."""
    cast = _Issue("cast", "V", (_Access("x", "read", 0, 8 * 32 * 2),))
    first = _Issue("first", "MTE3", (_Access("y", "read", 0, 8 * 32 * 4),))
    reload = _Issue("reload", "MTE2", (_Access("z", "write", 0, 8 * 32 * 4),))
    stores = {"first": set(range(8))}
    if second is not None:
        stores["second"] = set(range(second, second + 16))
    predecessors = {"first.issue": {"cast.done"}, "second.issue": set(), "reload.issue": set()}
    for site, rows in stores.items():
        predecessors[f"{site}.write"] = {f"{site}.issue"}
        predecessors[f"{site}.done"] = {f"{site}.write"}
        if not rows.isdisjoint(range(row, row + 8)):
            predecessors["reload.issue"].add(f"{site}.done")
    # WAW orders the observable writes. The first store can still be
    # outstanding when the second store starts.
    if ordered_writes and second is not None and not stores["first"].isdisjoint(stores["second"]):
        predecessors["second.write"].add("first.write")
    if ordered_starts and second is not None:
        predecessors["second.issue"].add("first.issue")
    for old in (cast, first):
        if wait and wait.covers(old, reload):
            predecessors["reload.issue"].add(f"{old.site}.done")

    before = set()
    pending = ["reload.issue"]
    while pending:
        event = pending.pop()
        if event not in before:
            before.add(event)
            pending.extend(predecessors.get(event, ()))
    new = reload.slots[0]
    return {
        (old.site, byte)
        for old in (cast, first)
        if f"{old.site}.done" not in before
        for slot in old.slots
        for byte in range(max(slot.start, new.start), min(slot.end, new.end))
    }


def test_store_completion_graph() -> None:
    first = {("first", byte) for byte in range(1024)}
    exposed = first | {("cast", byte) for byte in range(512)}
    assert not _store_witnesses(4, 0)
    assert _store_witnesses(4, 8) == first
    assert _store_witnesses(4, 8, ordered_writes=False) == exposed
    # A disjoint second store gives different answers for the cast
    # depending on start order. Without a target guarantee it is unknown.
    assert _store_witnesses(8, 8) == exposed
    assert _store_witnesses(8, 8, ordered_starts=True) == first
    assert _store_witnesses(None, 8) == exposed
    assert _store_witnesses(None, 8, _Wait("V", "MTE3")) == exposed
    assert not _store_witnesses(8, 8, _FENCE)


def test_unresolved_reload_alias_has_both_outcomes() -> None:
    # The reload descriptor may start eight rows before scratch, or
    # point to a separate allocation with no preceding writes.
    assert not _store_witnesses(8, 0)
    assert _store_witnesses(8, 24) == _store_witnesses(8, 8)
    assert ("cast", 0) in _store_witnesses(8, 24)


def _native_order(
    body: str,
    old: str,
    incoming: str,
    *,
    reverse: bool = False,
    old_last: bool = False,
    slot: int = 0,
    args: str = (
        "a: pl.Tensor[[8,32],pl.FP32], b: pl.Tensor[[8,32],pl.FP32], "
        "p: pl.Scalar[pl.BOOL], q: pl.Scalar[pl.BOOL], n: pl.Scalar[pl.INDEX]"
    ),
) -> str:
    """Keep the original conditions and zero trips through MemRef initialization."""
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.AIV)
def main({args}):
{indent(body, "    ")}
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = passes.init_mem_ref()(ir.Program([function], "main", function.span))
        lowered = next(iter(program.functions.values()))
        sites = testing._collect_dsa_operation_sites(lowered)
        first = next(
            site
            for site in (reversed(sites) if reverse or old_last else sites)
            if site["operation"].op.name == ir.get_op(old).name
        )
        second = next(
            site
            for site in (sites if reverse else reversed(sites))
            if site["operation"].op.name == ir.get_op(incoming).name
        )
        (order,) = testing._compare_dsa_execution(
            lowered, [(first["site"], slot, False, second["site"], len(second["slots"]) - 1)]
        )
    return order


@pytest.mark.parametrize("fence", ["none", "p", "q", "not p"])
@pytest.mark.parametrize("writer", ["p", "q", "not p"])
def test_native_guarded_store_matches_paths(ascend_backend, fence: str, writer: str) -> None:
    flags = {
        "none": lambda env: False,
        "p": lambda env: bool(env["p"]),
        "q": lambda env: bool(env["q"]),
        "not p": lambda env: not env["p"],
    }
    store = _Issue("store", "MTE3", _READ.slots)
    fill = _Issue("fill", "V", _REFILL.slots)
    paths = _paths(
        (_If(flags["p"], (store,)), _If(flags[fence], (_FENCE,)), _If(flags[writer], (fill,))), "p", "q"
    )
    expected = "exposed" if any(("store", 0) in _witnesses(path, "fill") for path in paths) else "excluded"
    barrier = "" if fence == "none" else f"if {fence}:\n    pl.system.barrier(pipe=pl.PipeType.ALL)"
    body = f"""prior = pl.tile.full([8,32], pl.FP32, 0.0)
if p:
    first = pl.store(prior,[0,0],a)
{barrier}
if {writer}:
    following = pl.tile.full([8,32], pl.FP32, 1.0)
    second = pl.store(following,[0,0],b)"""
    order = _native_order(body, "tile.store", "tile.full")
    # The incoming fill is the second full operation.
    assert order == expected


@pytest.mark.parametrize("trips", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("fence", [0, 1, 2, 5])
def test_native_loop_store_matches_visits(ascend_backend, trips: int, descending: bool, fence: int) -> None:
    visits = range(trips - 1, -1, -1) if descending else range(trips)
    events: list[_Issue | _Wait] = []
    for generation, i in enumerate(visits):
        if i != 1:
            events.append(_Issue("fill", "V", (_Access("b", "write", 0, 4, generation),)))
            events.append(_Issue("store", "MTE3", _READ.slots))
        if i == fence:
            events.append(_FENCE)
    expected = "exposed" if _witnesses(events, "fill") else "excluded"
    bounds = f"{trips - 1}, -1, -1" if descending else str(trips)
    body = f"""for i in pl.range({bounds}):
    if i != 1:
        x = pl.tile.full([8,32], pl.FP32, 0.0)
        y = pl.tile.add(x,x)
        first = pl.store(y,[0,0],a)
        z = pl.tile.full([8,32], pl.FP32, 1.0)
        second = pl.store(z,[0,0],b)
    if i == {fence}:
        pl.system.barrier(pipe=pl.PipeType.ALL)"""
    assert _native_order(body, "tile.store", "tile.full", reverse=True) == expected


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("n > 0", "n <= 0", "excluded"),
        ("n > 0", "n > 1", "exposed"),
        ("p and q", "not p", "excluded"),
        ("p and q", "q", "exposed"),
    ],
)
def test_native_correlated_guards(ascend_backend, left: str, right: str, expected: str) -> None:
    body = f"""prior = pl.tile.full([8,32], pl.FP32, 0.0)
if {left}:
    first = pl.store(prior,[0,0],a)
if {right}:
    following = pl.tile.full([8,32], pl.FP32, 1.0)
    second = pl.store(following,[0,0],b)"""
    assert _native_order(body, "tile.store", "tile.full") == expected


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("if n % 2 == 0:\n    return", "unknown"),
        ("if n % 2 == 0:\n    scratch = pl.tile.full([8,32],pl.FP32,0.0)", "unknown"),
        (
            "if n % 2 == 0:\n    scratch = pl.tile.full([8,32],pl.FP32,0.0)\n"
            "    padded = pl.tile.fillpad(scratch)",
            "unknown",
        ),
        ("if n % 2 == 0:\n    offset = pl.yield_(0)\nelse:\n    offset = pl.yield_(1)", "unknown"),
        (
            "if n % 2 == 0:\n    for i in pl.range(0,8,n):\n        pl.system.barrier(pipe=pl.PipeType.ALL)",
            "unknown",
        ),
        ("if n % 2 == 0:\n    pl.system.barrier(pipe=pl.PipeType.ALL)", "exposed"),
        (
            "scratch = pl.load(a,[n*n,0],[8,32],target_memory=pl.Mem.Vec)\n"
            "if n % 2 == 0:\n    pl.system.barrier(pipe=pl.PipeType.ALL)",
            "unknown",
        ),
    ],
)
def test_native_guard_join_requires_complete_agreement(ascend_backend, prefix: str, expected: str) -> None:
    body = f"""{prefix}
prior = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
used = pl.tile.cast(prior,pl.FP16)
incoming = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize(
    ("arm", "expected"),
    [("pl.system.barrier(pipe=pl.PipeType.ALL)", "exposed"), ("continue", "unknown"), ("break", "unknown")],
)
def test_native_guard_join_inside_loop(ascend_backend, arm: str, expected: str) -> None:
    body = f"""for i in pl.range(2):
    if n % 2 == 0:
        {arm}
    prior = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
    used = pl.tile.cast(prior,pl.FP16)
    incoming = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)
    pl.system.barrier(pipe=pl.PipeType.ALL)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


def test_native_unresolved_guard_separates_opposite_arms(ascend_backend) -> None:
    body = """if n % 2 == 0:
    prior = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
    used = pl.tile.cast(prior,pl.FP16)
else:
    incoming = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == "excluded"


@pytest.mark.parametrize("outer", [0, 1, 2, 3])
@pytest.mark.parametrize("barrier", ["p", "not p", "q"])
def test_native_nested_successor(ascend_backend, outer: int, barrier: str) -> None:
    body = f"""payload = pl.tile.full([8,32], pl.FP32, 0.0)
for i in pl.range({outer}):
    for j in pl.range(1):
        if i == 1:
            c = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)
        if i == 0 and p:
            used = pl.tile.cast(payload,pl.FP16)
    if {barrier}:
        pl.system.barrier(pipe=pl.PipeType.ALL)"""
    expected = "exposed" if outer >= 2 and barrier != "p" else "excluded"
    assert _native_order(body, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize("trips", [2, 1000, 1_000_000_000])
def test_native_first_successor_in_long_loop(ascend_backend, trips: int) -> None:
    body = f"""for i in pl.range({trips}):
    a0 = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
    b0 = pl.tile.full([8,32],pl.FP32,1.0)
    used = pl.tile.cast(b0,pl.FP16)"""
    assert _native_order(body, "tile.cast", "tile.load") == "exposed"


@pytest.mark.parametrize("stop", ["3", "n", "1000000000"])
@pytest.mark.parametrize("wait", ["none", "head", "tail"])
def test_native_wait_at_loop_exit(ascend_backend, stop: str, wait: str) -> None:
    # Every nonempty execution ends with a read unless the tail waits.
    # For n the one-visit path witnesses exposure. Bypassing the loop
    # contributes no reader and cannot defeat a wait on every issuing path.
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    body = f"""for i in pl.range({stop}):
    {barrier if wait == "head" else ""}
    payload = pl.tile.full([8,32],pl.FP32,1.0)
    used = pl.tile.cast(payload,pl.FP16)
    {barrier if wait == "tail" else ""}
refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == ("excluded" if wait == "tail" else "exposed")


@pytest.mark.parametrize(("step", "guard"), [("n", "n == 0"), ("n + 1", "n == -1")])
def test_native_unproved_step_cannot_certify_continuation(ascend_backend, step: str, guard: str) -> None:
    body = f"""for i in pl.range(0,8,{step}):
    scratch = pl.tile.full([8,32],pl.FP32,0.0)
if {guard}:
    payload = pl.tile.full([8,32],pl.FP32,1.0)
    used = pl.tile.cast(payload,pl.FP16)
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") != "exposed"


@pytest.mark.parametrize("bound", ["n", "n + 1", "(n + 7) // 8", "n // 8", "n * 2", "n - 2"])
@pytest.mark.parametrize("fenced", [False, True])
def test_native_invariant_loop_with_derived_stop(ascend_backend, bound: str, fenced: bool) -> None:
    # Each expression gives a positive trip count at n=2048. A single
    # invariant phase needs no residue mapping back to the parameter.
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    body = f"""for i in pl.range({bound}):
    {barrier}
    payload = pl.tile.full([8,32],pl.FP32,1.0)
    used = pl.tile.cast(payload,pl.FP16)
    {barrier if fenced else ""}
if n == 2048:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == ("excluded" if fenced else "exposed")


@pytest.mark.parametrize("step", [2, -2])
@pytest.mark.parametrize("mode", ["periodic", "wait", "break", "continue"])
@pytest.mark.parametrize("trips", [7, 8])
def test_native_cycle_matches_ordinary_transfer(ascend_backend, step: int, mode: str, trips: int) -> None:
    stop = step * trips
    cut = 6 * step
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    event = f"if i == {cut}:\n        {mode}" if mode in ("break", "continue") else ""
    wait = f"if i == {cut}:\n        {barrier}" if mode == "wait" else ""
    tail = "refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"
    loop = f"""for i in pl.range(0,n,{step}):
    {barrier}
    {event}
    if i % 4 == 0:
        payload = pl.tile.full([8,32],pl.FP32,1.0)
        used = pl.tile.cast(payload,pl.FP16)
    {wait}"""
    trace: list[_Issue | _Wait] = []
    for i in range(0, stop, step):
        trace.append(_FENCE)
        if i == cut and mode == "break":
            break
        if i == cut and mode == "continue":
            continue
        if i % 4 == 0:
            trace.append(_READ)
        if i == cut and mode == "wait":
            trace.append(_FENCE)
    expected = "exposed" if _witnesses([*trace, _REFILL], "refill") else "excluded"
    accelerated = f"{loop}\nif n == {stop}:\n    {tail}"
    # Pin the bound before traversal, and use an unreachable nonlinear
    # condition to disable the IV partition without changing the trace.
    ordinary = loop.replace(barrier, f"if i*i < 0:\n        {barrier}\n    {barrier}", 1)
    ordinary = f"if n == {stop}:\n" + indent(f"{ordinary}\n{tail}", "    ")
    assert _native_order(accelerated, "tile.cast", "tile.load") == expected
    assert _native_order(ordinary, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize("step", [3, -3])
@pytest.mark.parametrize("nested", [False, True])
def test_native_every_short_periodic_exit(ascend_backend, step: int, nested: bool) -> None:
    # Each skipped visit can exit at any of three consecutive stop
    # values. Reusing the same stop in a second loop clips the first
    # residue band again, including bands that wrap through zero.
    start = -2 if step > 0 else 2
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    loop = f"""for i in pl.range({start},n,{step}):
    {barrier}
    if i % 6 == {start % 6}:
        payload = pl.tile.full([8,32],pl.FP32,1.0)
        used = pl.tile.cast(payload,pl.FP16)"""
    # Pin the ordinary traversal's stop and prevent cycle detection
    # with a nonlinear predicate that is false for every visit here.
    ordinary = loop.replace(barrier, f"if i*i < 0:\n        {barrier}\n    {barrier}", 1)
    if nested:
        loop = "for outer in pl.range(2):\n" + indent(loop, "    ")
        ordinary = "for outer in pl.range(2):\n" + indent(ordinary, "    ")
    tail = "refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"
    for distance in range(25):
        stop = start + (distance if step > 0 else -distance)
        visits = range(start, stop, step)
        expected = "exposed" if visits and visits[-1] % 6 == start % 6 else "excluded"
        guarded = f"{loop}\nif n == {stop}:\n    {tail}"
        pinned = f"if n == {stop}:\n" + indent(f"{ordinary}\n{tail}", "    ")
        assert _native_order(pinned, "tile.cast", "tile.load") == expected, stop
        assert _native_order(guarded, "tile.cast", "tile.load") == expected, stop


@pytest.mark.parametrize(
    ("start", "step", "stop"),
    [(-2, 3, "9223372036854775807"), (7, -3, "(-9223372036854775807 - 1)")],
)
@pytest.mark.parametrize("matched", [False, True])
def test_native_periodic_exit_at_signed_limit(
    ascend_backend, start: int, step: int, stop: str, matched: bool
) -> None:
    # The final visit is exactly one stride before the limit. The
    # other phase has no admissible stop at that endpoint.
    residue = start % 6 if matched else (start + step) % 6
    body = f"""for i in pl.range({start},n,{step}):
    pl.system.barrier(pipe=pl.PipeType.ALL)
    if i % 6 == {residue}:
        payload = pl.tile.full([8,32],pl.FP32,1.0)
        used = pl.tile.cast(payload,pl.FP16)
if n == {stop}:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == ("exposed" if matched else "excluded")


@pytest.mark.parametrize(
    ("placement", "guard", "expected"),
    [
        ("body", 0, "excluded"),
        ("body", 1, "exposed"),
        ("before", 0, "exposed"),
        ("before", 1, "excluded"),
    ],
)
def test_native_while_body_and_exit_restrict_same_input(
    ascend_backend, placement: str, guard: int, expected: str
) -> None:
    # The first test sees both possible inputs. Only n == 1 issues
    # the body read or retires a read from before the loop.
    read = """payload = pl.tile.full([8,32],pl.FP32,1.0)
used = pl.tile.cast(payload,pl.FP16)"""
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    before = read if placement == "before" else ""
    inside = read if placement == "body" else barrier
    body = f"""if n >= 0:
    if n <= 1:
{indent(before, "        ")}
        for (i,) in pl.while_(init_values=(0,)):
            pl.cond(i < n)
{indent(inside, "            ")}
            final = pl.yield_(i + 1)
        if n == {guard}:
            refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected
    # The modulo preimage is unsupported. Neither arm can prove a
    # witness even when the concrete traces match the ordered test.
    unresolved = body.replace("pl.cond(i < n)", "pl.cond(i < n % 2)")
    assert _native_order(unresolved, "tile.cast", "tile.load") == "unknown"


@pytest.mark.parametrize(
    ("head", "tail", "expected"),
    [
        ("pl.system.barrier(pipe=pl.PipeType.ALL)", "", "exposed"),
        ("", "pl.system.barrier(pipe=pl.PipeType.ALL)", "excluded"),
        ("", "if p:\n        pl.system.barrier(pipe=pl.PipeType.ALL)", "exposed"),
    ],
)
def test_native_wait_between_successive_visits(ascend_backend, head: str, tail: str, expected: str) -> None:
    # The refill at 17 precedes its head wait. A tail wait at 16
    # completes the read only if every path through that visit takes it.
    body = f"""for i in pl.range(18):
    if i == 17:
        refill = pl.load(b, [0, 0], [8, 32], target_memory=pl.Mem.Vec)
    {head}
    if i == 16:
        payload = pl.tile.full([8, 32], pl.FP32, 1.0)
        used = pl.tile.cast(payload, pl.FP16)
    {tail}"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


def _seeded_loops() -> Iterator[tuple[int, int, int, int, int, int, str, str]]:
    """Keep the original draw order so case numbers identify stable inputs."""
    rng = Random(20261230)
    distances = [0, 1, 2, 6, 7, 9, 16, 19, 31, 32, 63, 64, 65, 112, 250, 1_000_003]
    for _ in range(600):
        step = rng.choice([-3, -2, -1, 1, 2, 3])
        lo = rng.randrange(8)
        stop = lo + rng.choice(distances) * (1 if step > 0 else -1)
        visits = range(lo, stop, step)
        cut = lo + step * rng.choice([0, 1, 2, 4, 8, 17, 30, 62, len(visits) - 1])
        period = rng.choice([2, 3, 4, 5, 7])
        residue = rng.randrange(period)
        bound = rng.choice(["n", str(stop)])
        # A head fence discards every earlier visit. The final read
        # survives only if its phase issues and the cut does not wait.
        exposed = bool(visits) and visits[-1] % period == residue and visits[-1] != cut
        yield lo, stop, step, cut, period, residue, bound, "exposed" if exposed else "excluded"


_ALL = "pl.system.barrier(pipe=pl.PipeType.ALL)"
_REFILL_IR = "refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"


def _cast_ir(suffix: str = "") -> str:
    return f"""payload{suffix} = pl.tile.full([8,32],pl.FP32,1.0)
used{suffix} = pl.tile.cast(payload{suffix},pl.FP16)"""


def _seeded_body(
    lo: int,
    stop: int,
    step: int,
    cut: int | None,
    period: int,
    residue: int,
    bound: str,
    *,
    fenced: bool,
    wait_first: bool = False,
    nested: bool = False,
) -> str:
    read = f"    if i % {period} == {residue}:\n{indent(_cast_ir(), '        ')}"
    if cut is not None:
        wait = f"    if i == {cut}:\n        {_ALL}"
        read = f"{wait}\n{read}" if wait_first else f"{read}\n{wait}"
    loop = f"for i in pl.range({lo},{bound},{step}):\n    {_ALL}\n{read}"
    if fenced:
        loop += f"\n{_ALL}"
    if nested:
        loop = f"for outer in pl.range(3):\n{indent(loop, '    ')}"
    return f"{loop}\nif n == {stop}:\n    {_REFILL_IR}"


def test_native_seeded_loop_traces(ascend_backend) -> None:
    counts = {"exposed": 0, "excluded": 0, "unknown": 0}
    for case, sample in enumerate(_seeded_loops()):
        expected = sample[-1]
        body = _seeded_body(*sample[:-1], fenced=False)
        actual = _native_order(body, "tile.cast", "tile.load")
        assert actual in (expected, "unknown"), (case, expected, actual, body)
        counts[actual] += 1
        fenced = _seeded_body(*sample[:-1], fenced=True)
        assert _native_order(fenced, "tile.cast", "tile.load") == "excluded", (case, fenced)
    assert counts["exposed"] >= 119
    assert counts["excluded"] >= 374


@pytest.mark.parametrize("trips", [3, 7, 8, 1_000_001, 1_000_002])
def test_native_periodic_exit_guard_after_loop(ascend_backend, trips: int) -> None:
    # The guard selects a runtime exit after the loop has converged. The
    # last head barrier retires every earlier read, leaving only i = n - 1.
    body = f"""for i in pl.range(n):
    pl.system.barrier(pipe=pl.PipeType.ALL)
    if i % 2 == 0:
        payload = pl.tile.full([8,32],pl.FP32,1.0)
        used = pl.tile.cast(payload,pl.FP16)
if n == {trips}:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    last_visit = [_FENCE, _READ] if (trips - 1) % 2 == 0 else [_FENCE]
    expected = "exposed" if ("read", 0) in _witnesses([*last_visit, _REFILL], "refill") else "excluded"
    assert _native_order(body, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize(
    ("start", "step", "stop", "residue"),
    [
        (3, 2, 25, 3),
        (0, 2, 21, 0),
        (0, 2, 22, 0),
        (0, 2, 23, 0),
        (0, 2, 24, 0),
        (0, -2, -21, 0),
        (0, -2, -22, 0),
        (0, -2, -23, 0),
        (0, -2, -24, 0),
    ],
)
def test_native_repeated_periodic_projection(
    ascend_backend, start: int, step: int, stop: int, residue: int
) -> None:
    # The second inner loop sees the stop residue from the first. Its
    # matching phase keeps both stop values, including the wrap at zero.
    # The head wait leaves only the last read in the second loop pending.
    body = f"""for outer in pl.range(2):
    for i in pl.range({start},n,{step}):
        pl.system.barrier(pipe=pl.PipeType.ALL)
        if i % 4 == {residue}:
            payload = pl.tile.full([8,32],pl.FP32,1.0)
            used = pl.tile.cast(payload,pl.FP16)
if n == {stop}:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    last = range(start, stop, step)[-1]
    expected = "exposed" if last % 4 == residue else "excluded"
    assert _native_order(body, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize("step", [2, -2])
@pytest.mark.parametrize(
    ("mode", "ordinary_order", "guarded_order"),
    [
        ("wait", "exposed", "exposed"),
        ("break", "excluded", "excluded"),
        ("continue", "exposed", "exposed"),
        ("tail_wait", "excluded", "unknown"),
        ("skip_last", "excluded", "unknown"),
    ],
)
def test_native_repeated_projection_cut(
    ascend_backend, step: int, mode: str, ordinary_order: str, guarded_order: str
) -> None:
    # A final wait completes the last read and a final continue skips it.
    # The unpinned traversal still loses precision on both paths.
    stop = 11 * step
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    before = {
        "break": f"if i == {10 * step}:\n            break",
        "wait": f"if i == {2 * step}:\n            {barrier}",
        "continue": "",
        "tail_wait": "",
        "skip_last": f"if i == {10 * step}:\n            continue",
    }[mode]
    after = {
        "continue": f"if i == {2 * step}:\n            continue",
        "tail_wait": f"if i == {10 * step}:\n            {barrier}",
    }.get(mode, "")
    loop = f"""for outer in pl.range(2):
    for i in pl.range(0,n,{step}):
        {barrier}
        {before}
        if i % 4 == 0:
            payload = pl.tile.full([8,32],pl.FP32,1.0)
            used = pl.tile.cast(payload,pl.FP16)
        {after}"""
    tail = "refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"
    guarded = f"{loop}\nif n == {stop}:\n    {tail}"
    # The unreachable nonlinear condition disables acceleration in the
    # ordinary control without changing which visits issue a read.
    ordinary = loop.replace(barrier, f"if i*i < 0:\n            {barrier}\n        {barrier}", 1)
    ordinary = f"if n == {stop}:\n" + indent(f"{ordinary}\n{tail}", "    ")
    assert _native_order(ordinary, "tile.cast", "tile.load") == ordinary_order
    assert _native_order(guarded, "tile.cast", "tile.load") == guarded_order


@pytest.mark.parametrize(("start", "period"), [(1, 4), (0, 6)])
def test_native_incompatible_repeated_projection(ascend_backend, start: int, period: int) -> None:
    # The second projection either overlaps only part of each old
    # residue or changes its period. Neither can publish a partial batch.
    body = f"""for i in pl.range(0,n,2):
    pl.system.barrier(pipe=pl.PipeType.ALL)
    if i % 4 == 0:
        first = pl.tile.full([8,32],pl.FP32,1.0)
        unused = pl.tile.cast(first,pl.FP16)
for j in pl.range({start},n,2):
    pl.system.barrier(pipe=pl.PipeType.ALL)
    if j % {period} == {start}:
        payload = pl.tile.full([8,32],pl.FP32,1.0)
        used = pl.tile.cast(payload,pl.FP16)
if n == 101:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load", old_last=True) == "unknown"


def test_native_repeated_projection_carried_offset(ascend_backend) -> None:
    # Both the carried count and the stop selected after exit are needed
    # to prove the full-height DMA starts at row zero.
    body = """for outer, (count,) in pl.range(2, init_values=(1,)):
    for i in pl.range(0,n,2):
        pl.system.barrier(pipe=pl.PipeType.ALL)
        if i % 4 == 0:
            payload = pl.tile.full([8,32],pl.FP32,1.0)
            used = pl.tile.cast(payload,pl.FP16)
    final = pl.yield_(count + 1)
if n == 21:
    refill = pl.load(b,[n + final + (-24),0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == "exposed"


@pytest.mark.parametrize("step", [2, -2])
@pytest.mark.parametrize("distance", [63, 64, 65, 66, 1_000_001, 1_000_003])
def test_native_periodic_exit_between_strides(ascend_backend, step: int, distance: int) -> None:
    # Each pair of adjacent bounds has the same final visit. The head
    # barrier leaves only that visit capable of exposing the cast read.
    stop = distance if step > 0 else -distance
    last = range(0, stop, step)[-1]
    events = [_FENCE, _READ, _REFILL] if last % 4 == 0 else [_FENCE, _REFILL]
    expected = "exposed" if ("read", 0) in _witnesses(events, "refill") else "excluded"
    body = f"""for i in pl.range(0,n,{step}):
    pl.system.barrier(pipe=pl.PipeType.ALL)
    if i % 4 == 0:
        payload = pl.tile.full([8,32],pl.FP32,1.0)
        used = pl.tile.cast(payload,pl.FP16)
if n == {stop}:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize("step", [2, -2])
@pytest.mark.parametrize("distance", [63, 65, 69, 73])
def test_native_periodic_exit_across_wait(ascend_backend, step: int, distance: int) -> None:
    # The first periodic segment ends at a one-off tail wait. Later
    # visits can issue a new read, even when the previous one was covered.
    sign = 1 if step > 0 else -1
    stop = 1 + sign * distance
    cut = 1 + sign * 64
    last = range(1, stop, step)[-1]
    expected = "exposed" if last % 4 == 1 and last != cut else "excluded"
    body = f"""for i in pl.range(1,n,{step}):
    pl.system.barrier(pipe=pl.PipeType.ALL)
    if i % 4 == 1:
        payload = pl.tile.full([8,32],pl.FP32,1.0)
        used = pl.tile.cast(payload,pl.FP16)
    if i == {cut}:
        pl.system.barrier(pipe=pl.PipeType.ALL)
if n == {stop}:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize("delay_true", [False, True])
@pytest.mark.parametrize("trips", [19, 1_000_000])
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("opposite", "excluded"),
        ("reissue", "exposed"),
        ("MTE2", "unknown"),
        ("MTE3", "exposed"),
    ],
)
def test_native_recovery_after_joined_guard(
    ascend_backend, delay_true: bool, trips: int, mode: str, expected: str
) -> None:
    # Delay the binding before the unresolved diamond, so the same p
    # value can reach the preheader before or after recovery activates.
    barrier = "pl.system.barrier(pipe=pl.PipeType.ALL)"
    delay = f"    {barrier}\n" * 160
    prefix = f"""if {"p" if delay_true else "not p"}:
{delay}if n % 2 == 0:
    {barrier}
for i in pl.range({trips}):
    if i * i == 484:
        {barrier}"""
    read = """payload = pl.tile.full([8,32],pl.FP32,1.0)
used = pl.tile.cast(payload,pl.FP16)"""
    refill = "refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"
    if mode == "opposite":
        suffix = f"if p:\n{indent(read, '    ')}\nelse:\n    {refill}"
    elif mode == "reissue":
        # A wait after the first visit cannot retire the second read.
        suffix = f"for j in pl.range(2):\n{indent(read, '    ')}\n    if j == 0:\n        {barrier}\n{refill}"
    else:
        # A scoped signal orders the known producer for its receiver.
        # After recovery the producer prefix cannot clear the general
        # uncertainty mask. A full wait can still establish exclusion.
        signal = f"""{read}
pl.system.set_flag(pl.PipeType.V,pl.PipeType.{mode},0)
pl.system.wait_flag(pl.PipeType.V,pl.PipeType.{mode},0)"""
        suffix = f"{signal}\n{refill}"
        direct = "excluded" if mode == "MTE2" else "exposed"
        assert _native_order(suffix, "tile.cast", "tile.load") == direct
        fenced = f"{prefix}\n{signal}\n{barrier}\n{refill}"
        assert _native_order(fenced, "tile.cast", "tile.load") == "excluded"
    assert _native_order(f"{prefix}\n{suffix}", "tile.cast", "tile.load") == expected


def test_native_late_preheader_after_loss(ascend_backend) -> None:
    # Let the bypass saturate the header before the only path that can
    # take the suffix arrives. Each barrier is a separate control point.
    delay = "    pl.system.barrier(pipe=pl.PipeType.ALL)\n" * 160
    body = f"""if p:
{delay}for i in pl.range(1000000):
    if i * i == 484:
        pl.system.barrier(pipe=pl.PipeType.ALL)
if p:
    payload = pl.tile.full([8,32],pl.FP32,1.0)
    used = pl.tile.cast(payload,pl.FP16)
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == "exposed"


@pytest.mark.parametrize("trips", [0, 1, 2])
@pytest.mark.parametrize("at_exit", [False, True])
def test_native_runtime_bound_matches_guarded_trace(ascend_backend, trips: int, at_exit: bool) -> None:
    # The guard pins n, so these concrete traces exhaust all paths reaching
    # the refill. A backedge needs two visits. A normal exit needs one.
    events: list[_Issue | _Wait] = []
    for generation in range(trips):
        if not at_exit:
            events.append(_Issue("refill", "MTE2", (_Access("b", "write", 0, 4, generation),)))
        events.extend((_FENCE, _READ))
    if at_exit:
        events.append(_REFILL)
    expected = "exposed" if ("read", 0) in _witnesses(events, "refill") else "excluded"
    refill = "refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"
    body = f"""for i in pl.range(n):
    {"" if at_exit else refill}
    pl.system.barrier(pipe=pl.PipeType.ALL)
    payload = pl.tile.full([8,32],pl.FP32,1.0)
    used = pl.tile.cast(payload,pl.FP16)
{refill if at_exit else ""}"""
    guarded = f"if n == {trips}:\n" + indent(body, "    ")
    assert _native_order(guarded, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize(
    ("guard", "expected"), [("n > 0", "unknown"), ("n < 0", "unknown"), ("n == 0", "exposed")]
)
def test_native_bound_must_fit_the_same_dma_visit(ascend_backend, guard: str, expected: str) -> None:
    body = f"""x = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
y = pl.tile.cast(x,pl.FP16)
if {guard}:
    refill = pl.load(b,[n,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize(("guard", "expected"), [("n > 0", "excluded"), ("n == 0", "exposed")])
def test_native_dma_constrains_later_guards(ascend_backend, guard: str, expected: str) -> None:
    body = f"""x = pl.load(a,[n,0],[8,32],target_memory=pl.Mem.Vec)
y = pl.tile.cast(x,pl.FP16)
if {guard}:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


@pytest.mark.parametrize(
    ("origin", "guard"),
    [("i", "n == 2"), ("n + 1", "n == 1"), ("n % 2", "n == 1"), ("pl.cast(p,pl.INDEX)", "p")],
)
@pytest.mark.parametrize("rows", [4, 8])
def test_native_loop_dma_must_fit_on_the_guarded_path(
    ascend_backend, origin: str, guard: str, rows: int
) -> None:
    # A full-height DMA requires row 0 on every visit. The first case
    # violates this only on visit two. Four rows fit in every witness.
    body = f"""for i in pl.range(n):
    x = pl.load(a,[{origin},0],[{rows},32],target_memory=pl.Mem.Vec)
    payload = pl.tile.full([8,32],pl.FP32,1.0)
    used = pl.tile.cast(payload,pl.FP16)
if {guard}:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    order = _native_order(body, "tile.cast", "tile.load")
    if rows == 4:
        assert order == "exposed"
    else:
        assert order in ("excluded", "unknown")


def test_native_invalid_second_dma_axis_preserves_uncertainty(ascend_backend) -> None:
    # Row zero alone would rule out the refill. No column can fit
    # simultaneously, so the failed transfer cannot justify that exclusion.
    body = """payload = pl.tile.full([8,32],pl.FP32,1.0)
used = pl.tile.cast(payload,pl.FP16)
invalid = pl.load(a,[n,n + 1],[8,32],target_memory=pl.Mem.Vec)
if n == 1:
    refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == "unknown"


def test_native_dma_constrains_only_the_valid_partition(ascend_backend) -> None:
    body = """x = pl.load(a,[n,0],[8,32],valid_shape=[4,32],target_memory=pl.Mem.Vec)
payload = pl.tile.full([8,32],pl.FP32,0.0)
if n == 4:
    stored = pl.store(payload,[0,0],b)
    next_tile = pl.tile.full([8,32],pl.FP32,1.0)"""
    assert _native_order(body, "tile.store", "tile.full") != "excluded"


@pytest.mark.parametrize(
    ("mode", "expected"), [("stale", "exposed"), ("war", "unknown"), ("flag", "excluded")]
)
def test_native_repeated_site_waits(ascend_backend, mode: str, expected: str) -> None:
    body = {
        "stale": """x = pl.tile.full([8,32],pl.FP16,1.0)
for i in pl.range(2):
    y = pl.tile.cast(x,pl.FP32)
    if i == 0:
        stored = pl.store(y,[0,0],b)
refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)""",
        "war": """for i in pl.range(2):
    x = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
    if i == 0:
        y = pl.tile.cast(x,pl.FP16)
refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)""",
        "flag": """x = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
for i in pl.range(2):
    if i == 1:
        early = pl.tile.cast(x,pl.FP16)
    if i == 0:
        late = pl.tile.cast(x,pl.FP16)
pl.system.set_flag(pl.PipeType.V,pl.PipeType.MTE2,0)
pl.system.wait_flag(pl.PipeType.V,pl.PipeType.MTE2,0)
refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)""",
    }[mode]
    assert _native_order(body, "tile.cast", "tile.load", old_last=mode == "flag") == expected


def test_native_repeated_site_war_orders_overwrite_only(ascend_backend) -> None:
    # The next x load must wait for the add to finish reading x. Query
    # its distinct aux read so same-root exclusion cannot settle the pair.
    body = """aux = pl.tile.full([8,32],pl.FP32,1.0)
for i in pl.range(2):
    x = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
    if i == 0:
        y = pl.tile.add(x,aux)
refill = pl.load(b,[0,0],[8,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.add", "tile.load", reverse=True, slot=1) == "excluded"
    # The independent refill has no proved start order relative to x.
    assert _native_order(body, "tile.add", "tile.load", slot=1) == "unknown"


@pytest.mark.parametrize(("trips", "expected"), [(1, "excluded"), (2, "exposed")])
def test_native_store_relay_keeps_cast_occurrence(ascend_backend, trips: int, expected: str) -> None:
    # Only the first cast feeds the overlapping write. A subsequent
    # occurrence at the same site can still be active at the reload.
    body = f"""x = pl.tile.full([4,32],pl.FP16,1.0)
other = pl.tile.full([4,32],pl.FP32,0.0)
for i in pl.range({trips}):
    y = pl.tile.cast(x,pl.FP32)
    if i == 0:
        first = pl.store(y,[0,0],b)
        second = pl.store(other,[2,0],b)
refill = pl.load(b,[4,0],[4,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


def test_native_store_relay_needs_common_bytes(ascend_backend) -> None:
    # The middle store's row 1 must follow the first store. Row 2 has
    # no such guarantee, and the relative starts are unproved.
    body = """x = pl.tile.full([2,32],pl.FP16,1.0)
other = pl.tile.full([2,32],pl.FP32,0.0)
y = pl.tile.cast(x,pl.FP32)
first = pl.store(y,[0,0],b)
second = pl.store(other,[1,0],first)
third = pl.store(other,[2,0],second)
refill = pl.load(third,[3,0],[2,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == "unknown"


@pytest.mark.parametrize(("count", "expected"), [(8, "excluded"), (9, "unknown")])
def test_native_store_history_overflow(ascend_backend, count: int, expected: str) -> None:
    stores = "\n".join(f"store_{i} = pl.store(other,[2,0],b)" for i in range(count - 1))
    body = f"""x = pl.tile.full([4,32],pl.FP16,1.0)
other = pl.tile.full([4,32],pl.FP32,0.0)
y = pl.tile.cast(x,pl.FP32)
first = pl.store(y,[0,0],b)
{stores}
refill = pl.load(b,[4,0],[4,32],target_memory=pl.Mem.Vec)"""
    assert _native_order(body, "tile.cast", "tile.load") == expected


def _phase(suffix: str, step: int, period: int, start: int = 0) -> str:
    return f"""for i{suffix} in pl.range({start},n,{step}):
    {_ALL}
    if i{suffix} % {period} == {start}:
{indent(_cast_ir(suffix), "        ")}"""


def _width_cases() -> Iterator[tuple[tuple[str, int, int], str, str]]:
    modes = ("twice", "single", "repeat", "partial", "period", "width", "cut")
    distances = (0, 1, 2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30, 31, 32, 63, 10000)
    for mode, step, distance in product(modes, (2, -2, 3, -3), distances):
        stop = distance if step > 0 else -distance
        period = 2 * abs(step)
        loop = _phase("2", step, period)
        if mode == "cut":
            loop += f"\n    if i2 == {13 * step}:\n        {_ALL}"
        if mode in ("twice", "cut"):
            loop = f"for outer in pl.range(2):\n{indent(loop, '    ')}"
        elif mode != "single":
            first_step = step // abs(step) if mode == "width" else step
            first_period = 3 * abs(step) if mode == "period" else period
            first = _phase("1", first_step, first_period, int(mode == "partial"))
            loop = f"{first}\n{loop}"
        # The first fence of the queried loop retires any earlier read.
        # Only the last ordinal matters, and the extra cut is on an odd visit.
        last = len(range(0, stop, step)) - 1
        expected = "exposed" if last % 2 == 0 else "excluded"
        yield (mode, step, distance), f"{loop}\nif n == {stop}:\n    {_REFILL_IR}", expected


def _jump_cases() -> Iterator[tuple[tuple[str, bool, int, int, int], str, str]]:
    trips = (0, 1, 6, 9, 10, 11, 12, 68, 124)
    for jump, nested, step, count, position in product(
        ("break", "continue"), (False, True), (2, -3), trips, (0, 1, 2)
    ):
        head, fence, read = _phase("", step, 2 * abs(step)).split("\n", 2)
        actions = [fence, read]
        actions.insert((0, 2, 1)[position], f"    if i == {10 * step}:\n        {jump}")
        loop = "\n".join([head, *actions])
        if nested:
            loop = f"for outer in pl.range(2):\n{indent(loop, '    ')}"
        # At ordinal ten only a jump after the read preserves it.
        # A jump before the fence leaves ordinal nine, which issued no read.
        last = (min(count, 11) if jump == "break" else count) - 1
        exposed = last % 2 == 0 and (last != 10 or position == 1)
        body = f"{loop}\nif n == {count * step}:\n    {_REFILL_IR}"
        yield (jump, nested, step, count, position), body, "exposed" if exposed else "excluded"


def _delay_cases() -> Iterator[tuple[tuple[str, int, int | None, str, str], str, str]]:
    guards = ("p", "not p")
    delay = f"    {_ALL}\n" * 160
    for guard, trips, cut, suffix, mode in product(
        guards, (17, 18, 19, 1_000_000), (None, 8, 24), guards, ("unconditional", "opposite", "fenced")
    ):
        body = f"""if {guard}:
{delay}if n % 2 == 0:
    {_ALL}
for i in pl.range({trips}):
    if i*i == 484:
        {_ALL}"""
        if cut is not None:
            body += f"\n    if i == {cut}:\n        break"
        body += f"\nif {suffix}:\n{indent(_cast_ir(), '    ')}"
        if mode == "opposite":
            body += "\nelse:"
        elif mode == "fenced":
            body += f"\n    {_ALL}"
        # The prefix always terminates. Only the suffix controls whether
        # the two issues can occur together without an intervening wait.
        expected = "exposed" if mode == "unconditional" else "excluded"
        yield (guard, trips, cut, suffix, mode), f"{body}\n    {_REFILL_IR}", expected


@pytest.mark.parametrize(
    ("cases", "size", "minimum_exposed", "minimum_excluded"),
    [(_width_cases, 476, 126, 102), (_jump_cases, 216, 54, 108), (_delay_cases, 144, 48, 96)],
)
def test_native_loop_matrices(
    ascend_backend, cases: Callable, size: int, minimum_exposed: int, minimum_excluded: int
) -> None:
    # Keep the full Cartesian products available for differential runs.
    full = os.getenv("PYPTO_DSA_FULL_MATRICES") == "1"
    samples = {
        ("twice", 2, 0),
        ("single", -3, 25),
        ("repeat", 3, 28),
        ("partial", -2, 21),
        ("period", 2, 22),
        ("width", -3, 63),
        ("cut", 2, 27),
        ("break", False, 2, 11, 0),
        ("break", True, -3, 12, 1),
        ("continue", False, 2, 11, 2),
        ("continue", True, -3, 68, 1),
        ("p", 17, None, "p", "unconditional"),
        ("not p", 19, 8, "p", "opposite"),
        ("p", 1_000_000, 24, "not p", "fenced"),
    }
    counts = {"exposed": 0, "excluded": 0, "unknown": 0}
    for case, body, expected in cases():
        if full or case in samples:
            actual = _native_order(body, "tile.cast", "tile.load", old_last=True)
            assert actual in (expected, "unknown"), (case, expected, actual, body)
            counts[actual] += 1
    if full:
        assert sum(counts.values()) == size
        assert counts["exposed"] >= minimum_exposed
        assert counts["excluded"] >= minimum_excluded
    else:
        assert counts["exposed"] and counts["excluded"], counts


@pytest.mark.parametrize(
    ("before", "arm"),
    [
        ("", _ALL),
        ("", "scratch = pl.tile.full([8,32],pl.FP32,1.0)"),
        (_cast_ir("0"), _ALL),
    ],
)
@pytest.mark.parametrize("fenced", [False, True])
def test_native_nonlinear_loop_preserves_exposure(
    ascend_backend, before: str, arm: str, fenced: bool
) -> None:
    # The prefix can leave different pending histories. The only issuing
    # visit (i=10) clears them before the cast. A later wait cannot hide it.
    wait = _ALL if fenced else ""
    body = f"""{before}
if n == 0:
    {arm}
for i in pl.range(13):
    if i*i == 100:
        {_ALL}
        prior = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
        used = pl.tile.cast(prior,pl.FP16)
        {wait}
        incoming = pl.load(a,[0,0],[8,32],target_memory=pl.Mem.Vec)
if n < 0:
    {_ALL}"""
    assert _native_order(body, "tile.cast", "tile.load", old_last=True) == (
        "excluded" if fenced else "exposed"
    )


@pytest.mark.parametrize("case", [305, 552])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("trailing", [False, True])
def test_native_residual_loop_waits(ascend_backend, case: int, nested: bool, trailing: bool) -> None:
    lo, stop, step, late, period, residue, bound, _ = list(_seeded_loops())[case]
    last = range(lo, stop, step)[-1]
    # The late wait is unreachable at the guarded stop. Pinning the stop
    # before entry can recover the witness even with the late wait intact.
    for mode in ("late", "final", "first", "fenced", "removed", "pinned"):
        cut = last if mode in ("final", "first") else late
        body = _seeded_body(
            lo,
            stop,
            step,
            None if mode == "removed" else cut,
            period,
            residue,
            bound,
            fenced=mode == "fenced",
            wait_first=mode == "first",
            nested=nested,
        )
        if mode == "pinned":
            body = f"if n == {stop}:\n{indent(body, '    ')}"
        if trailing:
            body += f"\nif n == 87:\n    {_ALL}"
        actual = _native_order(body, "tile.cast", "tile.load")
        expected = "excluded" if mode in ("final", "fenced") else "exposed"
        assert actual in (expected, "unknown"), (case, mode, body)
        if mode in ("fenced", "pinned") or (mode == "removed" and not nested):
            assert actual == expected, (case, mode, body)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
