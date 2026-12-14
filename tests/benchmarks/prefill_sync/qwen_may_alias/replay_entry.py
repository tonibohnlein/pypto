# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.

"""Replay entry preparation with real overlapping views and independently scheduled task bodies."""

import json
from collections import Counter
from functools import cache
from itertools import product

import pypto.language as pl
import torch
from pypto import backend
from pypto.debug import torch_codegen
from pypto.ir._entry_values import prepare_entry_values


def compile_entry(snapshot: bool, writer_first: bool):
    """Capture the actual descriptors passed to each task by the lowered entry."""
    calls = ["self.reader(pages, log)", "self.writer(cache)"]
    if writer_first:
        calls.reverse()
    attr = 'pl.func_attr({"entry_value_params": "pages"})' if snapshot else ""
    program = pl.parse_program(f"""
@pl.program
class PageLookup:
    @pl.function(type=pl.FunctionType.AIV)
    def reader(self, pages: pl.Tensor[[2], pl.INT32], log: pl.Out[pl.Tensor[[1], pl.INT32]]):
        pl.tensor.write(log, [0], pl.tensor.read(pages, [1]))

    @pl.function(type=pl.FunctionType.AIV)
    def writer(self, cache: pl.InOut[pl.Tensor[[2], pl.INT32]]):
        pl.tensor.write(cache, [0], pl.cast(17, pl.INT32))
        pl.tensor.write(cache, [1], pl.cast(17, pl.INT32))

    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def entry(self, pages: pl.Tensor[[2], pl.INT32], cache: pl.InOut[pl.Tensor[[2], pl.INT32]],
              log: pl.Out[pl.Tensor[[1], pl.INT32]], trips: pl.Scalar[pl.INDEX]):
        {attr}
        for k in pl.range(trips):
            if k != 1:
                {calls[0]}
                {calls[1]}
""")
    prepared = prepare_entry_values(program, backend.get_backend_instance(backend.BackendType.Ascend910))
    namespace = {}
    exec(torch_codegen(prepared["entry"]), namespace)  # noqa: S102
    return namespace


def dispatch(namespace, layout, trips):
    """Return the physical word touched by each reader and the two words in each store."""
    storage = torch.tensor([11, 12, 13, 14], dtype=torch.int32)
    pages = storage[:2]
    target = {
        "exact": storage[:2],
        "partial": storage[1:3],
        "shared_disjoint": storage[2:],
        "separate": storage[2:].clone(),
    }[layout]
    tasks = []
    namespace["reader"] = lambda source, log: tasks.append(("read", source))
    namespace["writer"] = lambda dest: tasks.append(("write", dest))
    namespace["entry"](pages, target, torch.zeros(1, dtype=torch.int32), trips)
    assert len(tasks) == 2 * (trips - int(trips > 1))
    assert all(t.data_ptr() == target.data_ptr() for kind, t in tasks if kind == "write")
    readers = [t for kind, t in tasks if kind == "read"]
    assert all(t.tolist() == [11, 12] for t in readers)
    # Keep the backing alive until all addresses have been compared. Compare
    # byte ranges including the view offset, even for shared storage.
    start = target.data_ptr()
    hit = any(start <= t.data_ptr() + 4 < start + target.nbytes for t in readers)
    return tuple(kind for kind, _ in tasks), hit


def schedules(tasks, hit, *, invalidate=True):
    """Count all submit/pickup/body interleavings, including pickup before an intervening store.

    Each read uses one cached word. Each store publishes 17 to both words. The
    read word is aligned, so only its own store matters. Start with a stale 99
    from a prior invocation. Pickup invalidates it. A later GM write is visible
    to a cold read, while a cached word persists until the next pickup.
    """

    @cache
    def walk(submitted, pending, active, word, stale, wrong):
        if submitted == len(tasks) and not pending and not active:
            return Counter({(wrong, word): 1})
        counts = Counter()
        if submitted < len(tasks):
            counts.update(walk(submitted + 1, pending | (1 << submitted), active, word, stale, wrong))
        for index, kind in enumerate(tasks):
            bit = 1 << index
            if pending & bit:
                cold = stale & ~bit if invalidate else stale
                counts.update(walk(submitted, pending ^ bit, active | bit, word, cold, wrong))
            if active & bit:
                observed = 99 if stale & bit else word
                bad = wrong or (kind == "read" and observed != 12)
                value = 17 if kind == "write" and hit else word
                counts.update(walk(submitted, pending, active ^ bit, value, stale & ~bit, bad))
        return counts

    return walk(0, 0, 0, 12, (1 << len(tasks)) - 1, False)


def main():
    torch.set_num_threads(1)
    totals = Counter()
    layouts = ("exact", "partial", "shared_disjoint", "separate")
    for writer_first in (False, True):
        snapshot = compile_entry(True, writer_first)
        ordinary = compile_entry(False, writer_first)
        for layout, trips in product(layouts, (0, 1, 3)):
            tasks, hit = dispatch(snapshot, layout, trips)
            live, live_hit = dispatch(ordinary, layout, trips)
            assert tasks == live and not hit
            if tasks:
                assert (tasks[0] == "write") == writer_first
                assert live_hit == (layout in {"exact", "partial"})
            result = schedules(tasks, hit)
            assert set(result) == {(False, 12)}
            control = schedules(live, live_hit)
            assert result.total() == control.total()
            if live_hit:
                assert set(control) == {(True, 17), (False, 17)}
            else:
                assert control == result
            if tasks:
                assert set(schedules(tasks, hit, invalidate=False)) == {(True, 12)}
            totals["cases"] += 1
            totals["snapshot_schedules"] += result.total()
            totals["live_value_mismatches"] += control[True, 17]
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
