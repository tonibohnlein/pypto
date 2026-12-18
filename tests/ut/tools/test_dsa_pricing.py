# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from dataclasses import replace
from hashlib import sha256

import pypto.language as pl
import pytest
from pypto import backend, ir, passes, testing
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.tools import dsa_pricing
from pypto.tools.dsa_catalogue import inspect_program
from pypto.tools.dsa_pricing import (
    EventKey,
    OperandSite,
    PricingCatalogue,
    PricingEvent,
    TimingModel,
    collect_pricing_events,
    evaluate_pricing,
)


def _prepare(source: str):
    function = pl.parse(source)
    assert isinstance(function, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        manager = PassManager(OptimizationStrategy.Default)
        pipeline = passes.PassPipeline()
        for step in manager.passes[: manager.pass_names.index("AllocateMemoryAddr")]:
            pipeline.add_pass(step)
        program = pipeline.run(ir.Program([function], "main", function.span))
    (lowered,) = program.functions.values()
    roots = testing.get_dsa_allocation_plan(lowered)["intervals"]
    return program, lowered, {root["name"].split("__ssa")[0]: i for i, root in enumerate(roots)}


def test_pricing_keeps_both_carried_event_directions(ascend_backend):
    program, function, ids = _prepare("""\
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
    before = ir.serialize(program)
    a, b = ids["prior"], ids["following"]
    catalogue = collect_pricing_events(function, program, pairs=[(b, a), (a, b)], pair_limit=1)
    assert catalogue == collect_pricing_events(function, program, pairs=[(a, b)])
    events = {event.key.terminal.interval: event for event in catalogue.events}
    assert set(events) == {a, b}
    assert events[a].key.initial.interval == b and events[b].key.initial.interval == a
    assert events[a].key.crossed_loop is not None
    assert events[a].key.crossed_loop == events[b].key.crossed_loop
    assert all(event.key.iteration == "next_iteration" for event in events.values())
    assert events[a].windows == tuple((lo, lo + 32, 0, 256) for lo in range(32, 256, 64))
    assert events[b].windows == tuple((lo, lo + 32, 0, 256) for lo in range(0, 256, 64))
    counts = {events[a].key: 3, events[b].key: 5}
    result = evaluate_pricing(catalogue, {a: 0, b: 0}, counts, timing=TimingModel({"work": 4}, [], {}))
    assert result.frequency_score == 8
    assert {score.key: score.frequency for score in result.events} == counts
    separated = evaluate_pricing(catalogue, {a: 0, b: 256}, counts)
    assert separated.frequency_score == 0
    assert {score.key: score.occurrences for score in separated.events} == counts
    assert result.critical_path is not None and result.critical_path.delta == 0
    assert set(result.critical_path.unscored_carried_events) == set(counts)
    assert ir.serialize(program) == before

    with pytest.raises(ValueError, match="exceeding pair_limit"):
        collect_pricing_events(function, program, pair_limit=0)
    with pytest.raises(ValueError, match="No production activation coverage"):
        collect_pricing_events(function, program, pairs=[(a, len(catalogue.interval_sizes))])


def test_pricing_uses_selected_offsets_and_skips_pitch_holes(ascend_backend):
    program, function, ids = _prepare("""\
@pl.function(type=pl.FunctionType.AIV)
def main(first: pl.Out[pl.Tensor[[4, 8], pl.FP32]], second: pl.Out[pl.Tensor[[1, 8], pl.FP32]]):
    prior = pl.tile.full([4, 16], dtype=pl.FP32, value=0.0)
    view = pl.tile.set_validshape(prior, 4, 8)
    _first = pl.store(view, [0, 0], first)
    following = pl.tile.full([1, 8], dtype=pl.FP32, value=1.0)
    _second = pl.store(following, [0, 0], second)
""")
    a, b = ids["prior"], ids["following"]
    catalogue = collect_pricing_events(function, program)
    (event,) = catalogue.events
    assert event.key.terminal.interval == a and event.key.initial.interval == b
    assert event.windows == tuple((lo, lo + 32, 0, 32) for lo in range(0, 256, 64))
    report = inspect_program(program, "main", explain_placement=True)
    assert "placement" in report
    offsets = report["placement"]["selected_offsets"]
    assert offsets is not None
    assert offsets == {a: 0, b: 32}
    assert evaluate_pricing(catalogue, offsets, {}).frequency_score == 0
    assert evaluate_pricing(catalogue, {a: 0, b: 64}, {event.key: 7}).frequency_score == 7


def _sequential_store_source() -> str:
    return """@pl.function(type=pl.FunctionType.AIV)
def main(first: pl.Out[pl.Tensor[[1, 8], pl.FP32]], second: pl.Out[pl.Tensor[[1, 8], pl.FP32]]):
    prior = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
    _first = pl.store(prior, [0, 0], first)
    following = pl.tile.full([1, 8], dtype=pl.FP32, value=1.0)
    _second = pl.store(following, [0, 0], second)
"""


def test_pricing_rejects_unversioned_profile_after_reparse(ascend_backend):
    source = _sequential_store_source()
    program, function, ids = _prepare(source)
    catalogue = collect_pricing_events(function, program)
    (event,) = catalogue.events
    legacy = sha256(ir.serialize(program))
    legacy.update(str((function.name, backend.get_backend_type())).encode())
    legacy.update(repr(event.windows).encode())
    stale = replace(event.key, owner=legacy.hexdigest())

    reparsed, reloaded, _ = _prepare(source)
    assert collect_pricing_events(reloaded, reparsed) == catalogue
    assert ir.serialize(reparsed) == ir.serialize(program)
    offsets = {ids["prior"]: 0, ids["following"]: 0}
    assert evaluate_pricing(catalogue, offsets, {event.key: 7}).frequency_score == 7
    with pytest.raises(ValueError, match="known event keys"):
        evaluate_pricing(catalogue, offsets, {stale: 7})


@pytest.mark.parametrize("version", ["_EVENT_SCHEMA_VERSION", "_ANALYSIS_SEMANTICS_VERSION"])
def test_pricing_versions_invalidate_otherwise_identical_events(ascend_backend, monkeypatch, version: str):
    program, function, ids = _prepare(_sequential_store_source())
    (original,) = collect_pricing_events(function, program).events

    monkeypatch.setattr(dsa_pricing, version, getattr(dsa_pricing, version) + 1)
    updated_catalogue = collect_pricing_events(function, program)
    (updated,) = updated_catalogue.events
    assert updated == replace(original, key=replace(original.key, owner=updated.key.owner))
    assert updated.key.owner != original.key.owner

    offsets = {ids["prior"]: 0, ids["following"]: 0}
    with pytest.raises(ValueError, match="known event keys"):
        evaluate_pricing(updated_catalogue, offsets, {original.key: 7})
    assert evaluate_pricing(updated_catalogue, offsets, {updated.key: 7}).frequency_score == 7


def _event(index: int, *, window: tuple[int, int, int, int] | None = None) -> PricingEvent:
    terminal = OperandSite(0, index * 2, index * 2, "argument", 0, "read")
    initial = OperandSite(1, index * 2 + 1, index * 2 + 1, "result", 0, "write")
    return PricingEvent(EventKey(terminal, initial, "forward", None), (window, window))


def test_critical_path_recomputes_all_activated_constraints_together():
    first, second, dependent = (_event(i) for i in range(3))
    catalogue = PricingCatalogue((32, 32), (first, second, dependent))
    counts = {first.key: 2, second.key: 1, dependent.key: 1}
    durations = {"a": 3, "b": 5, "c": 7, "x": 9, "y": 1, "q": 1, "r": 1}
    mandatory = [("x", "y")]
    mapped = {
        first.key: [("a", "b"), ("q", "r")],
        second.key: [("b", "c")],
        dependent.key: [("x", "y")],
    }
    result = evaluate_pricing(
        catalogue, {0: 0, 1: 0}, counts, timing=TimingModel(durations, mandatory, mapped)
    )
    # Duplicated windows count once, distinct events with the same root pair add.
    assert result.frequency_score == 4
    assert result.critical_path is not None
    assert (result.critical_path.baseline, result.critical_path.constrained, result.critical_path.delta) == (
        10,
        15,
        5,
    )
    # Neither the noncritical a→b path nor the existing dependency changes the baseline alone.
    partial = PricingCatalogue(catalogue.interval_sizes, (first, dependent))
    timing = TimingModel(
        durations, mandatory, {first.key: mapped[first.key], dependent.key: mapped[dependent.key]}
    )
    score = evaluate_pricing(partial, {0: 0, 1: 0}, {first.key: 2, dependent.key: 1}, timing=timing)
    assert score.critical_path is not None and score.critical_path.delta == 0
    assert mandatory == [("x", "y")] and mapped[first.key] == [("a", "b"), ("q", "r")]


def test_critical_path_preserves_large_integer_deltas():
    event = _event(0)
    timing = TimingModel({"transfer": 2**53, "write": 1}, [], {event.key: [("transfer", "write")]})
    result = evaluate_pricing(
        PricingCatalogue((32, 32), (event,)), {0: 0, 1: 0}, {event.key: 1}, timing=timing
    )
    assert result.critical_path is not None and result.critical_path.delta == 1


def test_inactive_constraint_is_not_added_to_the_dag():
    event = _event(0, window=(0, 16, 0, 16))
    timing = TimingModel({"a": 1, "b": 2}, [("b", "a")], {event.key: [("a", "b")]})
    catalogue = PricingCatalogue((32, 32), (event,))
    offsets = {0: 0, 1: 16}
    score = evaluate_pricing(catalogue, offsets, {event.key: 1}, timing=timing)
    assert score.frequency_score == 0
    assert score.critical_path is not None and score.critical_path.delta == 0
    with pytest.raises(ValueError, match="cycle"):
        evaluate_pricing(catalogue, {0: 0, 1: 0}, {event.key: 1}, timing=timing)


@pytest.mark.parametrize("pair", [(True, 0), (0, 0), (0.0, 1), (-1, 1)])
def test_collect_rejects_invalid_pair_identity(ascend_backend, pair):
    program, function, _ = _prepare("""\
@pl.function(type=pl.FunctionType.AIV)
def main(out: pl.Tensor[[1, 8], pl.FP32]):
    _tile = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
    _stored = pl.store(_tile, [0, 0], out)
""")
    with pytest.raises(ValueError, match="distinct nonnegative interval IDs"):
        collect_pricing_events(function, program, pairs=[pair])


@pytest.mark.parametrize("offset", [-1, True, float("nan")])
def test_pricing_rejects_invalid_addresses(offset):
    event = _event(0)
    with pytest.raises(ValueError, match="nonnegative integer addresses"):
        evaluate_pricing(PricingCatalogue((32, 32), (event,)), {0: 0, 1: offset}, {event.key: 1})


def test_pricing_requires_offsets_and_counts_for_active_events():
    event = _event(0)
    catalogue = PricingCatalogue((32, 32), (event,))
    with pytest.raises(ValueError, match="Missing placement offset"):
        evaluate_pricing(catalogue, {0: 0}, {event.key: 1})
    with pytest.raises(ValueError, match="Missing occurrence count"):
        evaluate_pricing(catalogue, {0: 0, 1: 0}, {})
    with pytest.raises(ValueError, match="nonnegative integers"):
        evaluate_pricing(catalogue, {0: 0, 1: 0}, {event.key: -1})


@pytest.mark.parametrize("duration", [-1, True, float("nan"), float("inf")])
def test_pricing_rejects_invalid_durations(duration):
    with pytest.raises(ValueError, match="finite nonnegative duration"):
        evaluate_pricing(PricingCatalogue((), ()), {}, {}, timing=TimingModel({"a": duration}, [], {}))


@pytest.mark.parametrize(
    ("mandatory", "mapped", "message"),
    [
        ([("a", "b"), ("b", "a")], [], "cycle"),
        ([("a", "missing")], [], "unknown operation"),
        ([], [], "Missing timing occurrences"),
        ([], [("a", "b"), ("a", "b")], "cardinality"),
        ([], [("a", "missing")], "unknown operation"),
    ],
)
def test_pricing_rejects_incomplete_or_inconsistent_timing(mandatory, mapped, message):
    event = _event(0)
    timing = TimingModel({"a": 2, "b": 5}, mandatory, {event.key: mapped} if mapped else {})
    with pytest.raises(ValueError, match=message):
        evaluate_pricing(PricingCatalogue((32, 32), (event,)), {0: 0, 1: 0}, {event.key: 1}, timing=timing)


@pytest.mark.parametrize("columns", [16, 32])
@pytest.mark.parametrize("taken", [False, True])
def test_pricing_separates_conditional_terminal_bytes(ascend_backend, columns: int, taken: bool):
    def source(predicate: str) -> str:
        return f"""@pl.function(type=pl.FunctionType.AIV)
def main(flag: pl.Scalar[pl.BOOL], before: pl.Out[pl.Tensor[[1,16],pl.FP32]],
         side: pl.Out[pl.Tensor[[1,8],pl.FP32]], out: pl.Out[pl.Tensor[[1,8],pl.FP32]]):
    prior = pl.tile.full([1,{columns}],dtype=pl.FP32,value=1.0)
    view = pl.tile.slice(prior,[1,16],[0,0])
    prev = pl.store(view,[0,0],before)
    if {predicate}:
        prefix = pl.tile.slice(prior,[1,8],[0,0])
        opt = pl.store(prefix,[0,0],side)
    following = pl.tile.full([1,8],dtype=pl.FP32,value=2.0)
    return pl.store(following,[0,0],out)
"""

    program, fn, ids = _prepare(source("flag"))
    catalogue = collect_pricing_events(fn, program)
    assert catalogue == collect_pricing_events(fn, program)
    # The first store has a bypass and a residual suffix. Only the suffix
    # remains outstanding when the optional prefix store executes.
    assert len(catalogue.events) == 3
    # At width 16 the bypass covers the entire root. Even then, its
    # production cost must not hide the prefix event on the taken path.
    bypass = (None,) if columns == 16 else ((0, 64, 0, 32),)
    assert {e.windows for e in catalogue.events} == {bypass, ((32, 64, 0, 32),), ((0, 32, 0, 32),)}
    counts = {e.key: int((e.windows != bypass) == taken) for e in catalogue.events}
    assert len(counts) == 3 and sum(counts.values()) == (2 if taken else 1)
    specialized, fixed, _ = _prepare(source(str(taken)))
    control = collect_pricing_events(fixed, specialized)
    control_counts = {e.key: 1 for e in control.events}
    for offset, expected in ((0, 1), (32, 1), (64, 0)):
        offsets = {ids["prior"]: 0, ids["following"]: offset}
        assert evaluate_pricing(catalogue, offsets, counts).frequency_score == expected
        assert evaluate_pricing(control, offsets, control_counts).frequency_score == expected
        with pytest.raises(ValueError, match="known event keys"):
            evaluate_pricing(catalogue, offsets, control_counts)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
