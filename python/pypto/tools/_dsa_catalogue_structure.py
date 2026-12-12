# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Structural catalogue diagnostics for pre-allocation Vec Tile IR."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from pypto.pypto_core import ir

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from pypto.pypto_core.testing import DsaAllocationPlan


def _op(name: str) -> str:
    return ir.get_op("tile." + name).name


_VIEWS = {_op(n) for n in ("reshape", "slice", "reinterpret_view", "set_validshape")}
_REDUCTIONS = {
    _op(n)
    for n in (
        "row_sum",
        "row_max",
        "row_min",
        "row_prod",
        "row_argmin",
        "row_argmax",
        "col_sum",
        "col_argmin",
        "col_argmax",
    )
}
_PRODUCTS = {_op("mul"), _op("col_expand_mul")}
# A metadata/create result does not write payload. Keep the writer whitelist conservative.
_WRITERS = _PRODUCTS | {_op(n) for n in ("load", "cast", "extract", "add", "sub", "full")}
_FORWARD = _VIEWS | {_op("extract"), _op("concat"), _op("cast")}


def _integer(expr: ir.Expr) -> int | None:
    return expr.value if isinstance(expr, ir.ConstInt) else None


def _shape(var: ir.Expr) -> tuple[int, ...]:
    if not isinstance(var.type, ir.TileType):
        return ()
    return (
        tuple(cast(ir.ConstInt, dim).value for dim in var.type.shape)
        if all(isinstance(d, ir.ConstInt) for d in var.type.shape)
        else ()
    )


def _mem(var: ir.Expr | None) -> ir.MemRef | None:
    if (
        isinstance(var, ir.Var)
        and isinstance(var.type, ir.TileType)
        and var.type.memory_space == ir.MemorySpace.Vec
    ):
        return var.type.memref
    return None


_Loop = ir.ForStmt | ir.WhileStmt
_Loops = tuple[tuple[_Loop, int], ...]
_Guards = tuple[tuple[ir.Stmt, int], ...]


@dataclass
class _Site:
    call: ir.Call
    result: ir.Var | None
    loops: _Loops
    guards: _Guards
    index: int


class _Sites:
    """Collect calls with exact nested loop and branch context in this AIV function."""

    def __init__(self) -> None:
        self.calls: list[_Site] = []
        self.defs: dict[ir.Expr, _Site] = {}
        self.interrupted: set[_Loop] = set()

    def walk(self, stmt: ir.Stmt, loops: _Loops = (), guards: _Guards = ()) -> bool:
        """Return whether the following statement can execute on this path."""
        if isinstance(stmt, ir.SeqStmts):
            return all(self.walk(child, loops, guards) for child in stmt.stmts)
        if isinstance(stmt, ir.ForStmt | ir.WhileStmt):
            if isinstance(stmt, ir.ForStmt) and _trip_count(stmt) == 0:
                return True
            if (
                isinstance(stmt, ir.WhileStmt)
                and isinstance(stmt.condition, ir.ConstBool)
                and not stmt.condition.value
            ):
                return True
            self.walk(stmt.body.stmts, (*loops, (stmt, len(guards))), guards)
        elif isinstance(stmt, ir.IfStmt):
            if isinstance(stmt.condition, ir.ConstBool):
                body = stmt.then_body if stmt.condition.value else stmt.else_body
                return self.walk(body.stmts, loops, guards)
            then = self.walk(stmt.then_body.stmts, loops, (*guards, (stmt, 0)))
            otherwise = self.walk(stmt.else_body.stmts, loops, (*guards, (stmt, 1)))
            return then or otherwise
        elif isinstance(stmt, ir.BreakStmt | ir.ContinueStmt | ir.ReturnStmt):
            self.interrupted.update(loop for loop, _ in loops)
            return False
        elif isinstance(stmt, ir.ScopeStmt):
            if isinstance(stmt, ir.SpmdScopeStmt | ir.SplitAivScopeStmt):
                return self.walk(stmt.body, (), (*guards, (stmt, 0)))
            return self.walk(stmt.body, loops, guards)
        elif isinstance(stmt, ir.AssignStmt | ir.EvalStmt):
            expr = stmt.value if isinstance(stmt, ir.AssignStmt) else stmt.expr
            if isinstance(expr, ir.Call):
                result = stmt.var if isinstance(stmt, ir.AssignStmt) else None
                site = _Site(expr, result, loops, guards, len(self.calls))
                self.calls.append(site)
                if result is not None:
                    self.defs[result] = site
        return True


def _trip_count(loop: _Loop) -> int | None:
    if not isinstance(loop, ir.ForStmt):
        return None
    start, stop, step = (_integer(i) for i in (loop.start, loop.stop, loop.step))
    if start is None or stop is None or step is None or step == 0:
        return None
    return max(0, -((start - stop) // step))


def _projection(var: ir.Expr, defs: dict[ir.Expr, _Site]) -> tuple[ir.Expr, ir.Expr, int | None] | None:
    """Return SSA source, row and constant start column of an explicit 2-D projection."""
    site = defs.get(var)
    if site is None:
        return None
    args = site.call.args
    op = site.call.op.name
    if op in {_op("slice"), _op("load")}:
        offset = args[2 if op == _op("slice") else 1]
        if not isinstance(offset, ir.MakeTuple) or len(offset.elements) != 2:
            return None
        row, col = offset.elements
    elif op == _op("extract"):
        row, col = args[1:3]
    else:
        return None
    return args[0], row, _integer(col)


def _adjacent(low: ir.Expr, high: ir.Expr, defs: dict[ir.Expr, _Site]) -> bool:
    shape = _shape(low)
    if len(shape) != 2 or min(shape) <= 0 or shape != _shape(high):
        return False
    a, b = _projection(low, defs), _projection(high, defs)
    return bool(
        a
        and b
        and a[0].same_as(b[0])
        and ir.structural_equal(a[1], b[1])
        and a[2] is not None
        and b[2] == a[2] + shape[1]
    )


def _coefficient_pair(low: ir.Expr, high: ir.Expr, defs: dict[ir.Expr, _Site]) -> ir.Expr | None:
    low_projection = _projection(low, defs)
    if low_projection and _adjacent(low, high, defs):
        return low_projection[0]
    # Per-token extracts of two separately loaded coefficient halves.
    a, b = _projection(low, defs), _projection(high, defs)
    if (
        a
        and b
        and a[2] == b[2] == 0
        and ir.structural_equal(a[1], b[1])
        and _shape(low) == _shape(high)
        and _adjacent(a[0], b[0], defs)
    ):
        origin = _projection(a[0], defs)
        return origin[0] if origin else None
    return None


def _store_sinks(sites: _Sites) -> dict[ir.Expr, _Site | None]:
    # Propagate only staged views/conversions/concat to a real output DMA store.
    stored: dict[ir.Expr, _Site | None] = {}

    def reaches(value: ir.Expr, sink: _Site | None) -> None:
        if value in stored and stored[value] is not sink:
            # Several distinct stores from one stage: do not guess which pair to match.
            stored[value] = None
        else:
            stored[value] = sink

    for site in reversed(sites.calls):
        op, args = site.call.op.name, site.call.args
        if op == _op("store") and _mem(args[0]) is not None:
            reaches(args[0], site)
        elif op in _FORWARD and site.result is not None and site.result in stored:
            for x in args[:2] if op == _op("concat") else args[:1]:
                if _mem(x) is not None:
                    reaches(x, stored[site.result])

    return stored


def _payload_loads(value: ir.Expr, defs: dict[ir.Expr, _Site]) -> list[_Site]:
    """The actual loads feeding the split payload, excluding the separate rotation coefficients."""
    pending = [value]
    visited: set[ir.Expr] = set()
    loads: list[_Site] = []
    while pending:
        var = pending.pop()
        if var in visited:
            continue
        visited.add(var)
        definition = defs.get(var)
        if definition is None:
            continue
        if definition.call.op.name == _op("load"):
            if _mem(definition.result) is not None:
                loads.append(definition)
        else:
            pending.extend(arg for arg in definition.call.args if _mem(arg) is not None)
    return sorted(loads, key=lambda x: x.index)


def _loop_context(site: _Site) -> list[dict[str, object]]:
    return [
        {"loop": loop.loop_var.name_hint, "kind": loop.kind.name, "trip_count": _trip_count(loop)}
        for loop, _ in site.loops
        if isinstance(loop, ir.ForStmt)
    ]


def _rotation_sites(sites: _Sites) -> Iterator[tuple[_Site, _Site, ir.Expr, ir.Expr, int, int]]:
    """Match lo*c0-hi*s0 and hi*c1+lo*s1 with corresponding staged sources."""
    defs = sites.defs
    stored = _store_sinks(sites)
    pending: dict[tuple[ir.Expr, ir.Expr, _Loops, _Guards], tuple[_Site, ir.Expr, ir.Expr] | None] = {}
    for site in sites.calls:
        op = site.call.op.name
        if (
            site.result is None
            or _mem(site.result) is None
            or stored.get(site.result) is None
            or op not in {_op("add"), _op("sub")}
        ):
            continue
        left, right = (defs.get(arg) for arg in site.call.args[:2])
        if (
            not left
            or not right
            or left.call.op.name != right.call.op.name
            or left.call.op.name not in _PRODUCTS
        ):
            continue
        a, coeff_a = left.call.args[:2]
        b, coeff_b = right.call.args[:2]
        if op == _op("sub"):
            if _adjacent(a, b, defs) and _shape(site.result) == _shape(a):
                key = (a, b, site.loops, site.guards)
                pending[key] = None if key in pending else (site, coeff_a, coeff_b)
            continue
        for low, high, cos, sin in [(b, a, coeff_a, coeff_b), (a, b, coeff_b, coeff_a)]:
            matched = pending.get((low, high, site.loops, site.guards))
            if matched is None or _shape(site.result) != _shape(low):
                continue
            prev, cos_low, sin_low = matched
            assert prev.result is not None
            lo_store, hi_store = stored[prev.result], stored[site.result]
            assert lo_store is not None and hi_store is not None
            if (
                lo_store.guards != hi_store.guards
                or lo_store.loops != hi_store.loops
                or any(loop in sites.interrupted for loop, _ in lo_store.loops)
            ):
                continue
            lo_type, hi_type = lo_store.call.args[2].type, hi_store.call.args[2].type
            if not isinstance(lo_type, ir.TensorType) or not isinstance(hi_type, ir.TensorType):
                continue
            lo_dest, hi_dest = lo_type.memref, hi_type.memref
            if lo_dest is None or hi_dest is None or not lo_dest.base_.same_as(hi_dest.base_):
                continue
            cos_src = _coefficient_pair(cos_low, cos, defs)
            sin_src = _coefficient_pair(sin_low, sin, defs)
            if cos_src is not None and sin_src is not None and not cos_src.same_as(sin_src):
                yield prev, site, low, high, lo_store.index, hi_store.index


def _root_indices(sites: _Sites, plan: DsaAllocationPlan) -> tuple[dict[ir.Var, int], dict[int, set[int]]]:
    # A name may be reused by unrolling; join to plan labels only if each side is unambiguous.
    root_ids: dict[ir.Var, int] = {}
    labels: dict[tuple[str, int], set[int]] = defaultdict(set)
    interval_ids: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, interval in enumerate(plan["intervals"]):
        interval_ids[interval["name"], interval["size"]].append(index)
    for site in sites.calls:
        for var in [site.result, *site.call.args]:
            m = _mem(var)
            if m is not None and isinstance(var, ir.Var):
                root_ids.setdefault(m.base_, len(root_ids))
                labels[var.name_hint, m.size_].add(root_ids[m.base_])
    plan_ids: dict[int, set[int]] = defaultdict(set)
    for label, roots in labels.items():
        ids = interval_ids.get(label, [])
        if len(roots) == len(ids) == 1:
            plan_ids[next(iter(roots))].add(ids[0])

    return root_ids, plan_ids


def analyze_structure(function: ir.Function, plan: DsaAllocationPlan) -> list[dict[str, object]]:
    """Report structural witnesses. Storage IDs refer to native memref bases within this function."""
    sites = _Sites()
    sites.walk(function.body)
    root_ids, plan_ids = _root_indices(sites, plan)
    findings: list[dict[str, object]] = []

    def emit(pattern: str, reason: str, variables: Sequence[ir.Expr], **evidence: object) -> None:
        roots: list[int] = []
        for value in variables:
            memref = _mem(value)
            assert memref is not None
            if root_ids[memref.base_] not in roots:
                roots.append(root_ids[memref.base_])
        findings.append(
            dict(
                pattern=pattern,
                status="structural_witness",
                reason=reason,
                roots=roots,
                root_namespace="function_memref_base",
                interval_ids=[i for r in roots for i in sorted(plan_ids[r])],
                **evidence,
            )
        )

    for site in sites.calls:
        op, args, var = site.call.op.name, site.call.args, site.result
        mem = _mem(var)
        if op in _VIEWS and mem is not None and isinstance(var, ir.Var) and isinstance(args[0], ir.Var):
            source_mem = _mem(args[0])
            if source_mem is not None and mem.base_.same_as(source_mem.base_):
                emit(
                    "ALIASED_STORAGE",
                    "view_shares_source_allocation",
                    [var],
                    op=op,
                    statement=site.index,
                    source_view=args[0].name_hint,
                    result_view=var.name_hint,
                    byte_offset=_integer(mem.byte_offset_),
                    byte_size=mem.size_,
                    source_offset=_integer(source_mem.byte_offset_),
                    source_size=source_mem.size_,
                )
        if op in _REDUCTIONS and len(args) == 2 and _mem(args[1]) is not None:
            emit(
                "REDUCTION_SCRATCH",
                "registered_reduction_scratch_operand",
                [args[1]],
                op=op,
                operand=1,
                statement=site.index,
                scratch_shape=list(_shape(args[1])),
                dtype=str(cast(ir.TileType, args[1].type).dtype),
                write_coverage="unproven",
                scratch_bytes=cast(ir.MemRef, _mem(args[1])).size_,
            )
        if op != _op("store") or not site.loops or _mem(args[0]) is None:
            continue
        loop, guard_depth = site.loops[-1]
        trips = _trip_count(loop)
        if (
            not isinstance(loop, ir.ForStmt)
            or trips is None
            or trips < 2
            or loop.kind != ir.ForKind.Sequential
            or loop in sites.interrupted
            or len(site.guards) != guard_depth
        ):
            continue
        src = args[0]
        store_mem = _mem(src)
        assert store_mem is not None
        producer = sites.defs.get(src)
        while producer and producer.call.op.name in _VIEWS and _mem(producer.call.args[0]) is not None:
            view = producer.call.args[0]
            view_mem = _mem(view)
            if view_mem is None or not store_mem.base_.same_as(view_mem.base_):
                break
            src = view
            producer = sites.defs.get(src)
        src_mem = _mem(src)
        if (
            producer
            and src_mem is not None
            and producer.call.op.name in _WRITERS
            and producer.loops == site.loops
            and producer.guards == site.guards
            and src_mem.base_.same_as(store_mem.base_)
            and _integer(src_mem.byte_offset_) == _integer(store_mem.byte_offset_) == 0
            and cast(ir.TileType, src.type).dtype == cast(ir.TileType, args[0].type).dtype
            and _shape(src)
            and min(_shape(src)) > 0
            and _shape(src) == _shape(args[0])
        ):
            emit(
                "SELF_REUSE",
                "same_store_buffer_defined_on_successor_iteration",
                [src],
                store_statement=site.index,
                writer_statement=producer.index,
                writer_op=producer.call.op.name,
                loop=loop.loop_var.name_hint,
                trip_count=trips,
                footprint="declared_same_view",
            )

    for low, high, first, second, lo_sink, hi_sink in _rotation_sites(sites):
        assert low.result is not None and high.result is not None
        incoming = _payload_loads(first, sites.defs)
        if not incoming:
            continue
        source_roots = [root_ids[cast(ir.MemRef, _mem(x.result)).base_] for x in incoming]
        sink_roots = [
            root_ids[cast(ir.MemRef, _mem(sites.calls[i].call.args[0])).base_] for i in (lo_sink, hi_sink)
        ]
        emit(
            "ROTARY_STAGING",
            "complementary_products_on_adjacent_halves_feed_stores",
            [low.result, high.result],
            low_statement=low.index,
            high_statement=high.index,
            store_statements=[lo_sink, hi_sink],
            payload_load_statements=[x.index for x in incoming],
            compute_loops=_loop_context(low),
            store_loops=_loop_context(sites.calls[lo_sink]),
            ingress_roots=source_roots,
            egress_roots=sink_roots,
            staging_pairs=sorted(
                {(source, sink) for source in source_roots for sink in sink_roots if source != sink}
            ),
            pair_evidence="dataflow_endpoints_only_order_overlap_and_cost_unproven",
            half_shape=list(_shape(first)),
            inputs=[cast(ir.Var, first).name_hint, cast(ir.Var, second).name_hint],
        )
    return findings
