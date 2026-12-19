# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Evaluate DSA-RP activation frequency and dependency path length offline."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING, Literal

from pypto.pypto_core import backend, ir, testing

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from pypto.pypto_core.ir import Function, Program
    from pypto.pypto_core.testing import DsaOperandAccess


Window = tuple[int, int, int, int]
OperationEdge = tuple[str, str]
Iteration = Literal["forward", "later_visit", "next_iteration"]


# Bump the schema for changes to event keys or group encoding, and the
# semantics version for changes to what an activation and its count mean.
_EVENT_SCHEMA_VERSION = 1
_ANALYSIS_SEMANTICS_VERSION = 20


@dataclass(frozen=True)
class OperandSite:
    """One operand in the pre-allocation function, independent of pair-query order."""

    interval: int
    statement: int
    expression: int
    position: str
    operand: int
    phase: Literal["read", "write"]


@dataclass(frozen=True)
class EventKey:
    terminal: OperandSite
    initial: OperandSite
    iteration: Iteration
    crossed_loop: int | None
    window_group: int = 0
    owner: str = ""


@dataclass(frozen=True)
class PricingEvent:
    key: EventKey
    # Old/new byte spans in issue order. None denotes both whole allocations.
    windows: tuple[Window | None, ...]


@dataclass(frozen=True)
class PricingCatalogue:
    interval_sizes: tuple[int, ...]
    events: tuple[PricingEvent, ...]


@dataclass(frozen=True)
class TimingModel:
    """One node per timed operation occurrence, with caller-supplied duration units."""

    durations: Mapping[str, int | float]
    dependencies: Sequence[OperationEdge]
    # Explicit before/after operation occurrences for each forward activation.
    occurrences: Mapping[EventKey, Sequence[OperationEdge]]


@dataclass(frozen=True)
class EventScore:
    key: EventKey
    overlaps: bool
    occurrences: int | None
    frequency: int


@dataclass(frozen=True)
class CriticalPathScore:
    baseline: int | float
    constrained: int | float
    delta: int | float
    unscored_carried_events: tuple[EventKey, ...]


@dataclass(frozen=True)
class PricingEvaluation:
    frequency_score: int
    events: tuple[EventScore, ...]
    critical_path: CriticalPathScore | None


def _site(access: DsaOperandAccess) -> OperandSite:
    return OperandSite(
        access["interval"],
        access["statement"],
        access["expression"],
        access["position"],
        access["index"],
        access["phase"],
    )


def collect_pricing_events(
    function: Function,
    program: Program | None = None,
    *,
    pairs: Iterable[tuple[int, int]] | None = None,
    pair_limit: int = 64,
) -> PricingCatalogue:
    """Collect accepted strict-graph activations without running placement.

    Set `pairs` to an explicit subset of production edges or leave it unset to
    require coverage of every edge. Check the pair limit before gathering
    operand details, then explain all requested pairs in a single batch.
    Inferred MAT stream pairs have no activation counts. Exclude them via
    `pairs` when pricing the witnessed subset. Demoted pipeline separations
    are priced separately during fallback.
    """
    if type(pair_limit) is not int or pair_limit < 0:
        raise ValueError("pair_limit must be a nonnegative integer")
    sizes = tuple(root["size"] for root in testing.get_dsa_allocation_plan(function)["intervals"])
    edges = {
        (edge["first_interval"], edge["second_interval"]): edge
        for edge in testing.recognize_dsa_reuse_penalties(function, program=program)
    }
    requested = set(edges)
    if pairs is not None:
        requested.clear()
        for a, b in pairs:
            if not _is_nonnegative_integer(a) or not _is_nonnegative_integer(b) or a == b:
                raise ValueError(f"Expected distinct nonnegative interval IDs, got {(a, b)}")
            requested.add((min(a, b), max(a, b)))
    if missing := requested.difference(edges):
        raise ValueError(f"No production activation coverage for interval pairs {sorted(missing)}")
    if len(requested) > pair_limit:
        raise ValueError(
            f"Pricing requires {len(requested)} pair explanations, exceeding pair_limit={pair_limit}"
        )

    # Operand numbering and group IDs are local to one input and target.
    # Include the pricing contract as well as the simultaneous windows.
    # Analysis can change the meaning of a count while emitting the same sites.
    identity = sha256(f"pypto.dsa_pricing/{_EVENT_SCHEMA_VERSION}/{_ANALYSIS_SEMANTICS_VERSION}\n".encode())
    identity.update(ir.serialize(program if program is not None else function))
    identity.update(str((function.name, backend.get_backend_type())).encode())
    grouped: dict[EventKey, set[Window | None]] = defaultdict(set)
    ordered = sorted(requested)
    explanations = testing.explain_dsa_reuse_penalties_batch(function, ordered, program=program)
    inferred = [
        pair
        for pair, explanation in zip(ordered, explanations, strict=True)
        if explanation["edge_origin"] == "mat_stream_overlap"
    ]
    if inferred:
        raise ValueError(
            f"Inferred mat_stream_overlap pairs {inferred} have no execution events. "
            "Pass pairs= with only witnessed interval pairs to price that subset."
        )
    for (a, b), explanation in zip(ordered, explanations, strict=True):
        windows: set[Window | None] = set()
        for event in explanation["activations"]:
            accesses = explanation["accesses"]
            terminal = _site(accesses[event["old_access"]])
            initial = _site(accesses[event["new_access"]])
            if {terminal.interval, initial.interval} != {a, b}:
                raise ValueError(
                    f"Production activation has inconsistent operand sites for interval pair {(a, b)}"
                )
            key = EventKey(
                terminal, initial, event["iteration"], event["crossed_loop"], event["window_group"]
            )
            window = event["window"]
            grouped[key].add(window)
            # The solver's edge is in canonical interval order, while each
            # activation is in terminal-to-initial order.
            if window is not None and terminal.interval == b:
                lo, hi, begin, end = window
                window = (begin, end, lo, hi)
            windows.add(window)
        expected = set(edges[a, b].get("windows", []))
        if not windows or (set() if None in windows else windows) != expected:
            raise ValueError(f"Incomplete production activation evidence for interval pair {(a, b)}")

    def make_event(key: EventKey, alternatives: set[Window | None]) -> PricingEvent:
        simultaneous = tuple(sorted(alternatives, key=lambda window: window or ()))
        digest = identity.copy()
        digest.update(repr(simultaneous).encode())
        return PricingEvent(replace(key, owner=digest.hexdigest()), simultaneous)

    events = tuple(make_event(key, windows) for key, windows in grouped.items())
    return PricingCatalogue(sizes, events)


def _longest_path(durations: Mapping[str, int | float], edges: set[OperationEdge]) -> int | float:
    successors: dict[str, list[str]] = defaultdict(list)
    incoming = dict.fromkeys(durations, 0)
    for old, new in edges:
        if old not in durations or new not in durations:
            raise ValueError(f"Dependency names an unknown operation: {(old, new)}")
        successors[old].append(new)
        incoming[new] += 1
    ready = deque(node for node in durations if incoming[node] == 0)
    elapsed: dict[str, int | float] = dict.fromkeys(durations, 0)
    critical: int | float = 0
    visited = 0
    while ready:
        node = ready.popleft()
        finish = elapsed[node] + durations[node]
        if isinstance(finish, float) and not isfinite(finish):
            raise ValueError("Critical path duration exceeds the finite numeric range")
        critical = max(critical, finish)
        visited += 1
        for successor in successors[node]:
            elapsed[successor] = max(elapsed[successor], finish)
            incoming[successor] -= 1
            if incoming[successor] == 0:
                ready.append(successor)
    if visited != len(durations):
        raise ValueError("Timed dependencies contain a cycle")
    return critical


def _is_nonnegative_integer(value: object) -> bool:
    return type(value) is int and value >= 0


def _valid_duration(name: object, duration: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and isinstance(duration, (int, float))
        and not isinstance(duration, bool)
        and duration >= 0
        and (not isinstance(duration, float) or isfinite(duration))
    )


def _critical_path(scores: tuple[EventScore, ...], timing: TimingModel) -> CriticalPathScore:
    for node, duration in timing.durations.items():
        if not _valid_duration(node, duration):
            raise ValueError(f"Operation {node!r} needs a finite nonnegative duration and a nonempty name")
    mandatory = set(timing.dependencies)
    baseline = _longest_path(timing.durations, mandatory)
    scored = {score.key: score for score in scores}
    constraints: set[OperationEdge] = set()
    for key, occurrences in timing.occurrences.items():
        if key not in scored or key.iteration != "forward":
            raise ValueError(f"Timing occurrences require a known forward handoff: {key}")
        unique = set(occurrences)
        count = scored[key].occurrences
        if len(unique) != len(occurrences) or count is None or len(unique) != count:
            raise ValueError(f"Timing occurrence cardinality differs from the supplied count for {key}")
        if any(old not in timing.durations or new not in timing.durations for old, new in unique):
            raise ValueError(f"Timing occurrence names an unknown operation for {key}")
        if scored[key].frequency:
            constraints.update(unique)
    unscored: list[EventKey] = []
    for score in scores:
        if not score.frequency:
            continue
        if score.key.iteration != "forward":
            unscored.append(score.key)
        elif score.key not in timing.occurrences:
            raise ValueError(f"Missing timing occurrences for active forward handoff: {score.key}")
    constrained = _longest_path(timing.durations, mandatory | constraints)
    return CriticalPathScore(baseline, constrained, constrained - baseline, tuple(unscored))


def evaluate_pricing(
    catalogue: PricingCatalogue,
    offsets: Mapping[int, int],
    occurrence_counts: Mapping[EventKey, int],
    *,
    timing: TimingModel | None = None,
) -> PricingEvaluation:
    """Count overlapping event occurrences and optionally recompute the critical path.

    A count describes executions of the given terminal-to-initial event, not
    visits to an enclosing loop. One event counts once per occurrence if any
    of its windows overlap. Distinct events add, even for the same root pair.
    Counts are required for overlapping events. Offsets are hypothetical
    byte addresses and may also come from the catalogue placement report.
    """
    sizes = catalogue.interval_sizes
    if any(not _is_nonnegative_integer(size) for size in sizes):
        raise ValueError("Interval sizes must be nonnegative integers")
    if any(
        not _is_nonnegative_integer(interval) or interval >= len(sizes) or not _is_nonnegative_integer(offset)
        for interval, offset in offsets.items()
    ):
        raise ValueError("Offsets need valid interval IDs and nonnegative integer addresses")
    keys = {event.key for event in catalogue.events}
    if len(keys) != len(catalogue.events):
        raise ValueError("Each event must group all its alternative windows under one key")
    if any(key not in keys or not _is_nonnegative_integer(count) for key, count in occurrence_counts.items()):
        raise ValueError("Occurrence counts need known event keys and nonnegative integers")

    scores: list[EventScore] = []
    for event in catalogue.events:
        old, new = event.key.terminal.interval, event.key.initial.interval
        if old not in offsets or new not in offsets:
            raise ValueError(f"Missing placement offset for event using intervals {(old, new)}")
        if old == new or not event.windows:
            raise ValueError(f"Invalid event between intervals {(old, new)}")
        overlaps = False
        for window in event.windows:
            lo, hi, begin, end = (0, sizes[old], 0, sizes[new]) if window is None else window
            if not all(_is_nonnegative_integer(bound) for bound in (lo, hi, begin, end)) or not (
                lo < hi <= sizes[old] and begin < end <= sizes[new]
            ):
                raise ValueError(f"Invalid byte window {window} for intervals {(old, new)}")
            overlaps |= max(offsets[old] + lo, offsets[new] + begin) < min(
                offsets[old] + hi, offsets[new] + end
            )
        count = occurrence_counts.get(event.key)
        if overlaps and count is None:
            raise ValueError(f"Missing occurrence count for overlapping handoff: {event.key}")
        scores.append(EventScore(event.key, overlaps, count, (count or 0) if overlaps else 0))

    result = tuple(scores)
    return PricingEvaluation(
        sum(score.frequency for score in result),
        result,
        _critical_path(result, timing) if timing is not None else None,
    )
