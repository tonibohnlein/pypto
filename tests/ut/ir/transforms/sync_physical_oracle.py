# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent consuming-flag execution; never add reuse edges to make it pass.

Accesses are interpreted from the original payload IR, not from compiler cells
or demand families. Physical matching is read from actual commands. The graph
implements the draft's SET/WAIT/barrier table, including nonblocking SETs.
"""

from collections import defaultdict
from itertools import combinations

from pypto import ir

from .sync_closed_command_oracle import LOCAL_BARRIER_PIPES
from .sync_logical_oracle import CommandExecution, same_payload
from .sync_matmul_oracle import hardware_reference, interpret
from .test_finite_sync_analysis import closure

_PHYSICAL_COMMANDS = {
    *LOCAL_BARRIER_PIPES,
    ir.get_op("system.bar_all").name,
    ir.get_op("system.set_flag").name,
    ir.get_op("system.wait_flag").name,
}


class PhysicalExecution(CommandExecution):
    original_calls: list
    required_reference: tuple

    def __init__(self, calls, vertices, eligible):
        super().__init__(calls, vertices)
        self.eligible = set(eligible)
        self.commands = defaultdict(list)
        self.live = {}
        self.last_consumption = {}
        self.reuses = []
        self.handoffs = []
        self.ids = defaultdict(set)
        self.barriers = []
        self.exits = []
        self.last_completion = None

    def complete_all_pipes(self):
        # Existing target ALL-pipe contract. Unlike a WAIT, completion is
        # established for every preceding payload, including a final store.
        node = ("all_completion", len(self.barriers))
        self.vertices.add(node)
        for payload in self.latest_payload.values():
            self.edges.add(((payload, True), node))
        for commands in self.commands.values():
            self.edges.update((command, node) for command in commands)
        for pipe in self.latest_payload:
            self.commands[pipe].append(node)
            self.gate[pipe] = node
        self.barriers.append(node)
        self.last_completion = node

    def command(self, call):
        name = call.op.name
        if name == ir.get_op("system.bar_all").name:
            self.complete_all_pipes()
            return
        is_set = name == ir.get_op("system.set_flag").name
        is_wait = name == ir.get_op("system.wait_flag").name
        if is_set or is_wait:
            assert not call.args, "prototype must bind literal IDs"
            src, dst = ir.PipeType(call.kwargs["src_pipe"]), ir.PipeType(call.kwargs["dst_pipe"])
            key = (src, dst, call.kwargs["event_id"])
            assert src != dst and key[2] in self.eligible, "ineligible directional ID"
            self.ids[src, dst].add(key[2])
            pipe = src if is_set else dst
        else:
            pipe = LOCAL_BARRIER_PIPES[name]
        node = ("physical", sum(map(len, self.commands.values())))
        self.vertices.add(node)
        if pipe in self.latest_payload:
            self.edges.add(((self.latest_payload[pipe], False), node))
        if pipe in self.gate:
            self.edges.add((self.gate[pipe], node))
        if not is_wait:
            for previous in self.commands[pipe]:
                self.edges.add((previous, node))
            if pipe in self.latest_payload:
                self.edges.add(((self.latest_payload[pipe], True), node))
        if is_set:
            assert key not in self.live, "publication overwrites an unconsumed flag"
            assert pipe in self.latest_payload, "publication has no source payload"
            self.live[key] = (node, self.latest_payload[pipe])
            if key in self.last_consumption:
                self.reuses.append((self.last_consumption[key], node))
            self.records.append(node)
        elif is_wait:
            assert key in self.live, "wait without a matching publication"
            publication, source = self.live.pop(key)
            self.edges.add((publication, node))
            self.last_consumption[key] = node
            self.pending.setdefault(pipe, []).append(source)
            self.waits.append(publication)
            self.handoffs.append((key[:2], publication, node))
        else:
            self.barriers.append(node)
        if not is_set:
            self.gate[pipe] = node
        self.commands[pipe].append(node)

    def execute(self, stmt, env):
        if isinstance(stmt, ir.ReturnStmt):
            node = ("return", len(self.exits))
            self.vertices.add(node)
            self.exits.append(node)
            if self.last_completion is not None:
                self.edges.add((self.last_completion, node))
            return ()
        if isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call):
            if stmt.expr.op.name in _PHYSICAL_COMMANDS:
                self.command(stmt.expr)
                return None
        return super().execute(stmt, env)


def checked_payload_calls(original, emitted, parameters=None, *, block_index=None, enumerate_effects=True):
    """Validate each executed operand independently across schedule cloning."""
    parameters = parameters or {}
    original_signatures, emitted_signatures = [], []
    _, calls = interpret(
        original,
        parameters,
        block_index=block_index,
        operand_signatures=original_signatures,
        enumerate_effects=enumerate_effects,
    )

    class PayloadOnly(ir.IRMutator):
        def visit_eval_stmt(self, op):
            stmt = op
            if isinstance(stmt.expr, ir.Call) and stmt.expr.op.name in _PHYSICAL_COMMANDS:
                return ir.SeqStmts([], stmt.span)
            return stmt

    payload_program = PayloadOnly().visit_function(emitted)
    _, emitted_calls = interpret(
        payload_program,
        parameters,
        block_index=block_index,
        operand_signatures=emitted_signatures,
        enumerate_effects=False,
    )

    def same_signature(a, b):
        if isinstance(a, ir.Type) or isinstance(b, ir.Type):
            return isinstance(a, ir.Type) and isinstance(b, ir.Type) and ir.structural_equal(a, b)
        if isinstance(a, (tuple, list)):
            return (
                isinstance(b, type(a))
                and len(a) == len(b)
                and all(same_signature(x, y) for x, y in zip(a, b, strict=True))
            )
        return a == b

    assert same_signature(original_signatures, emitted_signatures), "changed executed payload operands"
    # Equal operation/attributes and each operand's evaluated physical geometry
    # establish equal effects under this interpreter. Do not construct the same
    # potentially huge byte sets a second time merely to compare them.
    assert [c[2] for c in calls] == [c[2] for c in emitted_calls], "changed payload pipe"
    return calls, emitted_calls


def run_physical(
    original, emitted, eligible=range(8), parameters=None, *, block_index=None, consumer_barriers=False
):
    parameters = parameters or {}
    calls, emitted_calls = checked_payload_calls(original, emitted, parameters, block_index=block_index)
    ref = hardware_reference(original, calls)
    state = PhysicalExecution(emitted_calls, ref[0], eligible)
    # Reporters must use original Call identities for hardware exemptions and
    # original byte effects. Candidate calls only drive transformed execution.
    state.original_calls = calls
    state.required_reference = ref

    class CoreOwnership(ir.IRVisitor):
        def visit_call(self, op):
            call = op
            if call.op.name in {
                ir.get_op("system.set_flag").name,
                ir.get_op("system.wait_flag").name,
                ir.get_op("system.bar_all").name,
            }:
                expected = "aiv" if original.func_type == ir.FunctionType.AIV else "aic"
                assert call.kwargs["core_type"] == expected, "flag has the wrong owning core"

    CoreOwnership().visit_function(emitted)
    environment = {emitted.params[i]: value for i, value in parameters.items()}
    if block_index is not None:
        environment["__block_index__"] = block_index
    state.execute(emitted.body, dict(environment))
    assert state.payload_count == len(calls), "missing payload"
    assert not state.live, "outstanding notifications at invocation exit"
    assert not any(state.pending.values()), "wait has no payload consumer"
    # Run the original descriptor statements under their original loops.
    # This checks per-visit slot selection, including zero/short invocations;
    # a static assignment count cannot establish that preservation.
    descriptor_reference = CommandExecution(calls, ref[0])
    descriptor_reference.execute(original.body, dict(environment))
    assert len(descriptor_reference.actual_allocations) == len(state.actual_allocations)
    for a, b in zip(descriptor_reference.actual_allocations, state.actual_allocations, strict=True):
        same_payload(a, b)
    assert len(descriptor_reference.actual_slots) == len(state.actual_slots)
    for (before, selected), (after, actual) in zip(
        descriptor_reference.actual_slots, state.actual_slots, strict=True
    ):
        # SSA result names and coordinate expressions may change when the
        # schedule clones visits. The allocation root and evaluated slot do not.
        same_payload(before.value.args[0], after.value.args[0])
        ir.assert_structural_equal(before.var.type, after.var.type)
        assert selected == actual, "changed original slot selection"
    order = closure(state.vertices, state.edges)
    assert not any(a == b for a, b in order), "cyclic physical command graph"
    assert all(pair in order for pair in state.reuses), "consumption does not causally precede republication"
    vertices = set(ref[0])
    projected = {(a, b) for a, b in order if a in vertices and b in vertices}
    assert ref[2] <= projected, ("missing physical coverage", ref[2] - projected)
    expected_order = ref[2]
    if consumer_barriers:
        # Price each demanded same-pipe barrier at its consumer. Include only
        # the extra prefix ordered by those cuts, even for a nested loop.
        consumers = {j for i, j in ref[3] if calls[i][2] == calls[j][2]}
        prefix_edges, previous = set(), {}
        for j, (_, _, pipe, _, _) in enumerate(calls):
            if j in consumers:
                prefix_edges.add(((previous[pipe], True), (j, False)))
            previous[pipe] = j
        expected_order = closure(vertices, expected_order | prefix_edges)
    assert projected == expected_order, ("unexpected physical payload order", projected ^ expected_order)
    expected = {(a, b) for a, b in ref[3] if calls[a][2] != calls[b][2]}
    assert state.matched == expected, ("wrong handoff identities", state.matched ^ expected)
    assert len(state.waits) == len(expected), "duplicate physical handoff"
    return state, order, projected


def directional_widths(state, order):
    """Independent finite poset width by maximum bipartite matching (test only).

    Premises were checked by run_physical: acyclic, complete matching, fresh
    entry and closed notification exit. No schedule timestamps are used.
    """
    directions = defaultdict(list)
    for direction, publication, consumption in state.handoffs:
        directions[direction].append((publication, consumption))
    widths = {}
    for direction, handoffs in directions.items():
        edges = {
            i: [j for j, (s, _) in enumerate(handoffs) if (w, s) in order]
            for i, (_, w) in enumerate(handoffs)
        }
        matched = {}

        def augment(i, seen):
            for j in edges[i]:
                if j in seen:
                    continue
                seen.add(j)
                if j not in matched or augment(matched[j], seen):
                    matched[j] = i
                    return True
            return False

        for i in range(len(handoffs)):
            augment(i, set())
        widths[direction] = len(handoffs) - len(matched)
        # Tiny graphs additionally check width directly without matching.
        if len(handoffs) <= 12:
            brute = max(
                (
                    len(subset)
                    for n in range(len(handoffs) + 1)
                    for subset in combinations(range(len(handoffs)), n)
                    if all(j not in edges[i] and i not in edges[j] for i, j in combinations(subset, 2))
                ),
                default=0,
            )
            assert widths[direction] == brute
    return widths


def assert_same_family_maps(left, right):
    """Compare separate token preparations without equating frame object IDs."""
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert {k: v for k, v in a.items() if k != "axes"} == {k: v for k, v in b.items() if k != "axes"}
        axes_a, axes_b = a.get("axes", []), b.get("axes", [])
        assert len(axes_a) == len(axes_b)
        for x, y in zip(axes_a, axes_b, strict=True):
            assert x[1:] == y[1:]
            ir.assert_structural_equal(x[0], y[0])
