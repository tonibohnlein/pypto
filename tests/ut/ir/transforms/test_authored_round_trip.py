# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check mode-2 authored transfers against two vector lanes and one cube."""

import pytest
from pypto import ir, passes
from pypto import language as pl
from pypto.ir.pass_manager import PassManager
from pypto.pypto_core import testing

from .sync_closed_command_oracle import ClosedCommands, opname
from .test_finite_sync_analysis import closure

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _pair(control, *, external_workspace=False, disjoint_gm=False):
    reply = "pl.system.sync_set(4, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)"
    if control == "wrong-id":
        reply = reply.replace("sync_set(4", "sync_set(5")
    if control == "one-way":
        reply = "pass"
    if control == "duplicate":
        reply += "\n        " + reply
    if control == "guard":
        reply = "if pl.tile.get_block_idx() == 0:\n            " + reply
    gap = "out = pl.store(value, [lane, 0], out)" if control == "new-source" else "pass"
    dual = control != "one-lane"
    workspace_parameter = ", ws: pl.Tensor[[256], pl.INT64]" if external_workspace else ""
    allocate_workspace = "pass" if external_workspace else "ws = pl.create_tensor([256], dtype=pl.INT64)"
    source = pl.parse_program(f"""
@pl.program
class RoundTrip:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, ws: pl.Tensor[[256], pl.INT64], x: pl.Tensor[[16, 16], pl.BF16],
             tmp: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        pl.system.set_ffts(ws)
        lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        a = pl.move(lhs, target_memory=pl.Mem.Left)
        b = pl.move(lhs, target_memory=pl.Mem.Right)
        c = pl.matmul(a, b)
        tmp = pl.store(c, [0, 0], tmp)
        pl.system.sync_wait(3, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
        {reply}
        return tmp

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, ws: pl.Tensor[[256], pl.INT64], data: pl.Tensor[[2, 8], pl.INT32],
            out: pl.InOut[pl.Tensor[[2, 8], pl.INT32]]) -> pl.Tensor[[2, 8], pl.INT32]:
        pl.func_attr({{"dual_aiv_dispatch": {dual}}})
        pl.system.set_ffts(ws)
        lane = pl.tile.get_subblock_idx()
        value = pl.load(data, [lane, 0], [1, 8], target_memory=pl.Mem.Vec)
        out = pl.store(value, [lane, 0], out)
        pl.system.sync_set(3, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
        {gap}
        pl.system.sync_wait(4, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        after = pl.load(out, [lane, 0], [1, 8], target_memory=pl.Mem.Vec)
        total = pl.add(value, after)
        return pl.store(total, [lane, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def unit(self, ws: pl.Tensor[[256], pl.INT64], x: pl.Tensor[[16, 16], pl.BF16],
             data: pl.Tensor[[2, 8], pl.INT32], tmp: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
             out: pl.InOut[pl.Tensor[[2, 8], pl.INT32]]):
        self.cube(ws, x, tmp)
        self.vec(ws, data, out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16, 16], pl.BF16], data: pl.Tensor[[2, 8], pl.INT32],
             out: pl.InOut[pl.Tensor[[2, 8], pl.INT32]]{workspace_parameter}):
        {allocate_workspace}
        tmp = pl.create_tensor([16, 16], dtype=pl.FP32)
        self.unit(ws, x, data, tmp, out)
""")
    placed = []

    def capture(transform, program):
        if transform.get_name() == "RealizeSync":
            placed.append(program)

    with passes.PassContext(
        [passes.CallbackInstrument(before_pass=capture)],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=disjoint_gm,
    ):
        compiled = PassManager(ir.OptimizationStrategy.Default).run_passes(source)
    return placed[0], compiled


@pytest.mark.parametrize("disjoint", [False, True])
def test_authored_event_only_external_workspace_checks_caller_separation(disjoint):
    _, compiled = _pair("matched", external_workspace=True, disjoint_gm=disjoint)
    for name in ("vec", "cube"):
        leaf = compiled.get_function(name)
        assert leaf.attrs["pypto_autosync"] is disjoint, str(leaf.attrs)
    if disjoint:
        # Proved workspace separation still supplies no initial semaphore counts.
        vec = _Lane(compiled.get_function("vec"))
        order = vec.run()
        assert vec.conflict() in order


class _Lane(ClosedCommands):
    def __init__(self, owner, lane=0):
        super().__init__(owner, {}, range(6), block_index=0)
        self.lane = lane
        self.events = {}
        self.markers = []

    def assign(self, statement, env):
        value = statement.value
        if isinstance(value, ir.Call) and value.op.name == opname("buffer.get_subblock_idx"):
            env[statement.var] = self.lane
            return
        super().assign(statement, env)

    def evaluate(self, statement, env):
        call = statement.expr
        if call.op.name == opname("system.set_ffts"):
            self.markers.append((len(self.payloads), call.op.name, None))
            return
        publish = call.op.name == opname("system.sync_set")
        if publish or call.op.name == opname("system.sync_wait"):
            event = call.args[0].value if call.args else call.kwargs["event_id"]
            self.markers.append((len(self.payloads), call.op.name, event))
            node = ("peer", len(self.markers))
            self.vertices.add(node)
            self.edge(self.control_gate, node)
            if publish:
                pipe = ir.PipeType(call.kwargs["pipe"])
                self.edge(self.last_payload.get(pipe), node)
                for command in self.commands[pipe]:
                    self.edge(command, node)
            else:
                # A2/A3 wait_flag_dev stalls subsequent SU issue on this lane.
                self.control_gate = node
            self.events[publish, event] = node
            return
        super().evaluate(statement, env)

    def conflict(self):
        pipes = [pipe for _, pipe, _, _ in self.payloads]
        read = pipes.index(ir.PipeType.MTE2, pipes.index(ir.PipeType.MTE3) + 1)
        write = max(i for i in range(read) if pipes[i] == ir.PipeType.MTE3)
        return ("payload", write, "C"), ("payload", read, "I")


@pytest.mark.parametrize(
    "control", ["matched", "new-source", "wrong-id", "duplicate", "one-way", "one-lane", "guard"]
)
def test_authored_return_credits_only_the_complete_qualified_round_trip(control):
    placed, compiled = _pair(control)
    endpoint = compiled.get_function("vec")
    assert endpoint.attrs["pypto_autosync"], str(endpoint.attrs)
    original = _Lane(placed.get_function("vec"))
    original.run()
    # Production has no launch receipt for the initial cross-core counters.
    ordinary = _Lane(endpoint)
    order = ordinary.run()
    assert ordinary.conflict() in order
    assert ordinary.markers == original.markers
    assumed = testing.test_authored_round_trip_plan(placed, {3, 4})
    candidate = _Lane(assumed["vec"])
    order = candidate.run()
    assert candidate.markers == original.markers
    assert candidate.payloads == original.payloads
    assert (candidate.conflict() in order) == (control != "matched")
    if control != "matched":
        return
    for partial in ({3}, {4}):
        partial_lane = _Lane(testing.test_authored_round_trip_plan(placed, partial)["vec"])
        partial_order = partial_lane.run()
        assert partial_lane.conflict() in partial_order
    # Compose the three independent original lane traces for a clean epoch.
    # Two MTE3 signals form the reduction and one FIX reply reaches both SUs.
    cube, other = _Lane(assumed["cube"]), _Lane(assumed["vec"], 1)
    cube.run()
    other.run()
    traces = [cube, candidate, other]
    vertices = {(lane, node) for lane, trace in enumerate(traces) for node in trace.vertices}
    edges = {((lane, a), (lane, b)) for lane, trace in enumerate(traces) for a, b in trace.edges}
    for lane, vec in enumerate(traces[1:], 1):
        edges.add(((lane, vec.events[True, 3]), (0, cube.events[False, 3])))
        edges.add(((0, cube.events[True, 4]), (lane, vec.events[False, 4])))
    joint = closure(vertices, edges)
    assert all(a != b for a, b in joint)
    for lane, vec in enumerate(traces[1:], 1):
        if vec.payloads:
            write, read = vec.conflict()
            assert ((lane, write), (lane, read)) in joint
        # The zero-valid second AIV lane still sends and consumes both events.
        assert ((lane, vec.events[True, 3]), (lane, vec.events[False, 4])) in joint
