# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Retain A3 programmer-authored GM protocol at its native cuts."""

from textwrap import indent

import pytest
from pypto import codegen, ir, passes
from pypto import language as pl
from pypto.ir.pass_manager import PassManager
from pypto.pypto_core import testing

from .sync_closed_command_oracle import ClosedCommands, opname
from .test_autosync_switch import clone

pytestmark = pytest.mark.usefixtures("ascend_backend")


def _program(read_index="position", workspace_use="pl.system.set_ffts(workspace)"):
    return pl.parse_program(f"""
columns = pl.dynamic("columns")

@pl.program
class AuthoredGM:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, workspace: pl.Tensor[[256], pl.INT64],
               table: pl.Tensor[[4, columns], pl.INT32], src: pl.Tensor[[1, 8], pl.INT32],
               out: pl.Out[pl.Tensor[[1, 8], pl.INT32]],
               position: pl.Scalar[pl.INDEX]) -> pl.Tensor[[1, 8], pl.INT32]:
        {workspace_use}
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.MIX)
        pl.system.cacheinvalid()
        pl.system.sync_wait(1, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        value = pl.load(src, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
        place = pl.tensor.read(table, [1, {read_index}])
        pl.tile.write(value, [0, 0], place)
        result = pl.store(value, [0, 0], out)
        pl.system.sync_set(2, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
        return result
""")


def _lower(program, *, autosync=False, via_graph=False):
    runtime = (
        passes.RuntimeKind.HOST_BUILD_GRAPH if via_graph else passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
    )
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=autosync,
        runtime=runtime,
        autosync_policy="conservative_prefix",
    ):
        return PassManager(ir.OptimizationStrategy.Default).run_passes(program)


def test_authored_gm_protocol_and_dynamic_point_keep_native_order():
    lowered = _lower(_program(), autosync=True)
    leaf = lowered.get_function("kernel")
    assert leaf is not None
    assert leaf.ir_stage == ir.FunctionIRStage.Buffer
    # A raw A3 flag has no local set/wait contract or proof of a matching peer.
    assert not leaf.attrs["pypto_autosync"]
    native = codegen.PTOCodegen().generate(lowered)
    cursor = 0
    for step in (
        "pto.set_ffts",
        "pto.cmo.cacheinvalid",
        "pto.fence.barrier_all",
        "pto.syncall",
        "pto.cmo.cacheinvalid",
        "pto.sync.wait",
        "pto.tload",
        "pto.load ",
        "pto.tsetval",
        "pto.tstore",
        "pto.sync.set",
    ):
        cursor = native.index(step, cursor) + len(step)
    assert native.count("pto.set_ffts") == 1
    assert native.count("pto.sync.set") == 1
    assert native.count("pto.sync.wait") == 1


def test_i64_tensor_type_exception_does_not_admit_gm_scalar_payload():
    lowered = _lower(_program(workspace_use="pl.system.set_ffts(workspace)\n        pl.read(workspace, [0])"))
    leaf = lowered.get_function("kernel")
    assert leaf is not None
    assert leaf.ir_stage == ir.FunctionIRStage.Functional
    assert leaf.attrs["buffer_admission_property"] in {"type_layout", "operation_recipe"}


def _mixed_program(
    *,
    writer="fresh",
    publish_table=False,
    acquire="pl.system.cacheinvalid()",
    rendezvous="pl.system.syncall(core_type=pl.KernelType.MIX)",
    prefetch=False,
    consume_latest=False,
    cube_preload=False,
    dma_launches=None,
    via_graph=False,
):
    vec_actual = {"fresh": "vec_scratch", "different_formal": "vec_out", "same_formal": "table"}[writer]
    publication = (
        "early = pl.load(data, [0, 0], [1, 8], target_memory=pl.Mem.Vec)\n"
        "        pl.store(early, [0, 0], table)"
        if publish_table
        else "pass"
    )
    lookahead = (
        "next_lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)\n"
        "        next_rhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)"
        if prefetch
        else "pass"
    )
    next_rhs = "rhs" if consume_latest else "next_rhs"
    later_work = (
        "next_a = pl.move(next_lhs, target_memory=pl.Mem.Left)\n"
        f"        next_b = pl.move({next_rhs}, target_memory=pl.Mem.Right)\n"
        "        next_acc = pl.matmul(next_a, next_b)\n"
        "        result = pl.store(next_acc, [0, 0], result)"
        if prefetch
        else "pass"
    )
    first_rhs = "next_rhs" if consume_latest else "rhs"
    if dma_launches is None:
        vec_work = """item = pl.tensor.read(table, [0, 0])
value = pl.load(data, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
pl.tile.write(value, [0, 0], item)
return pl.store(value, [0, 0], out)"""
        entry = "graph" if via_graph else "unit"
        launches = f"self.{entry}(workspace, x, table, data, cube_scratch, {vec_actual})"
    else:
        # Keep value live across the second load so both use distinct UB bytes.
        vec_work = """value = pl.load(data, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
out = pl.store(value, [0, 0], out)
later = pl.load(table, [0, 0], [1, 8], target_memory=pl.Mem.Vec)
total = pl.add(value, later)
return pl.store(total, [0, 0], out)"""
        launches = dma_launches
    cube_loads = (
        "lhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)\n"
        "        rhs = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)"
    )
    graph = (
        """
    @pl.function(type=pl.FunctionType.Graph)
    def graph(self, workspace: pl.Tensor[[256], pl.INT64], x: pl.Tensor[[16, 16], pl.BF16],
              table: pl.InOut[pl.Tensor[[1, 8], pl.INT32]], data: pl.Tensor[[1, 8], pl.INT32],
              cube_out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], vec_out: pl.Out[pl.Tensor[[1, 8], pl.INT32]]):
        self.unit(workspace, x, table, data, cube_out, vec_out)
"""
        if via_graph
        else ""
    )
    return pl.parse_program(f"""
@pl.program
class AuthoredMixedGM:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, workspace: pl.Tensor[[256], pl.INT64], x: pl.Tensor[[16, 16], pl.BF16],
             out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
        pl.system.set_ffts(workspace)
        {cube_loads if cube_preload else "pass"}
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.MIX)
        pl.system.cacheinvalid()
        {"pass" if cube_preload else cube_loads}
        {lookahead}
        a = pl.move(lhs, target_memory=pl.Mem.Left)
        b = pl.move({first_rhs}, target_memory=pl.Mem.Right)
        acc = pl.matmul(a, b)
        result = pl.store(acc, [0, 0], out)
        {later_work}
        pl.system.sync_set(1, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
        return result

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, workspace: pl.Tensor[[256], pl.INT64], table: pl.InOut[pl.Tensor[[1, 8], pl.INT32]],
            data: pl.Tensor[[1, 8], pl.INT32],
            out: pl.Out[pl.Tensor[[1, 8], pl.INT32]]) -> pl.Tensor[[1, 8], pl.INT32]:
        pl.system.set_ffts(workspace)
        {publication}
        pl.system.cacheinvalid()
        pl.system.fence()
        {rendezvous}
        {acquire}
        pl.system.sync_wait(1, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
{indent(vec_work, "        ")}

    @pl.function(type=pl.FunctionType.Group)
    def unit(self, workspace: pl.Tensor[[256], pl.INT64], x: pl.Tensor[[16, 16], pl.BF16],
             table: pl.InOut[pl.Tensor[[1, 8], pl.INT32]], data: pl.Tensor[[1, 8], pl.INT32],
             cube_out: pl.Out[pl.Tensor[[16, 16], pl.FP32]], vec_out: pl.Out[pl.Tensor[[1, 8], pl.INT32]]):
        self.cube(workspace, x, cube_out)
        self.vec(workspace, table, data, vec_out)

{graph}    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[16, 16], pl.BF16], table: pl.InOut[pl.Tensor[[1, 8], pl.INT32]],
             data: pl.Tensor[[1, 8], pl.INT32], vec_out: pl.Out[pl.Tensor[[1, 8], pl.INT32]]):
        workspace = pl.create_tensor([256], dtype=pl.INT64)
        cube_scratch = pl.create_tensor([16, 16], dtype=pl.FP32)
        vec_scratch = pl.create_tensor([1, 8], dtype=pl.INT32)
{indent(launches, "        ")}
""")


@pytest.mark.parametrize(
    "options,reason",
    [
        ({}, None),
        ({"publish_table": True}, None),
        ({"writer": "same_formal"}, "aliases a GM write"),
        ({"writer": "different_formal"}, "may alias a GM write"),
        ({"acquire": "pass"}, "publication seam"),
        ({"rendezvous": "pass"}, "publication seam"),
    ],
)
@pytest.mark.parametrize("via_graph", [False, True], ids=["direct", "graph"])
def test_authored_gm_pair_requires_original_publication_and_readonly_storage(options, reason, via_graph):
    lowered = _lower(_mixed_program(**options, via_graph=via_graph), autosync=True, via_graph=via_graph)
    if via_graph:
        assert lowered["graph"].func_type == ir.FunctionType.Graph
    leaves: list[ir.Function] = []
    for name in ("cube", "vec"):
        leaf = lowered.get_function(name)
        assert leaf is not None, name
        leaves.append(leaf)
        assert leaf.ir_stage == ir.FunctionIRStage.Buffer, leaf.attrs
        assert leaf.attrs["pypto_autosync"] == (reason is None), leaf.attrs
        if reason is not None:
            assert reason in leaf.attrs["autosync_fallback_reason"]
    if reason is None:
        native = codegen.PTOCodegen().generate(ir.Program(leaves, "unit", ir.Span.unknown()))
        assert native.count("pto.set_ffts") == 2
        assert native.count("pto.fence.barrier_all") == 2
        assert native.count("pto.syncall") == 2
        assert native.count("pto.cmo.cacheinvalid") == 4
        assert native.count("pto.sync.set") == 1
        assert native.count("pto.sync.wait") == 1


class _AuthoredCommands(ClosedCommands):
    """Replay local storage and event lifetimes while recording authored cuts."""

    def __init__(self, function, *, scalar_memory=None, model_fence=False, tensor_bases=None):
        super().__init__(function, {}, range(6), tensor_bases=tensor_bases, scalar_memory=scalar_memory)
        self.authored = []
        self.local_flags = []
        self.model_fence = model_fence

    def assign(self, statement, env):
        call = statement.value
        if isinstance(call, ir.Call) and call.op.name == opname("buffer.gm_read"):
            # Both scalar reads use the same independent byte map and S
            # issue/completion model for this in-bounds rank-two coordinate.
            call = ir.Call(ir.get_op("buffer.read"), call.args, call.type, call.span)
            statement = ir.AssignStmt(statement.var, call, statement.span)
        super().assign(statement, env)

    def evaluate(self, statement, env):
        call = statement.expr
        if call.op.name in {
            opname("system.set_ffts"),
            opname("system.cacheinvalid"),
            opname("system.fence"),
            opname("system.syncall"),
            opname("system.sync_set"),
            opname("system.sync_wait"),
        }:
            self.authored.append((len(self.payloads), call.op.name, call.kwargs))
            if call.op.name == opname("system.syncall") or (
                self.model_fence and call.op.name == opname("system.fence")
            ):
                self.complete_all()
            return
        if call.op.name in (opname("system.set_flag"), opname("system.wait_flag")):
            self.local_flags.append(
                (
                    len(self.payloads),
                    call.op.name,
                    ir.PipeType(call.kwargs["src_pipe"]),
                    ir.PipeType(call.kwargs["dst_pipe"]),
                    call.kwargs["event_id"],
                )
            )
        super().evaluate(statement, env)


@pytest.mark.parametrize(
    "launches,may_alias",
    [
        pytest.param("self.unit(workspace, x, table, data, cube_scratch, vec_scratch)", False, id="fresh"),
        pytest.param("self.unit(workspace, x, table, data, cube_scratch, vec_out)", True, id="external"),
        pytest.param(
            "self.unit(workspace, x, vec_scratch, data, cube_scratch, vec_scratch)",
            True,
            id="same-allocation",
        ),
        pytest.param(
            "self.unit(workspace, x, table, data, cube_scratch, vec_scratch)\n"
            "other_cube = pl.create_tensor([16, 16], dtype=pl.FP32)\n"
            "aliased = pl.create_tensor([1, 8], dtype=pl.INT32)\n"
            "self.unit(workspace, x, aliased, data, other_cube, aliased)",
            True,
            id="second-call-aliases",
        ),
        pytest.param(
            "allocation = pl.create_tensor([1, 16], dtype=pl.INT32)\n"
            "a = pl.tensor.slice(allocation, [1, 8], [0, 0])\n"
            "b = pl.tensor.slice(allocation, [1, 8], [0, 4])\n"
            "self.unit(workspace, x, a, data, cube_scratch, b)",
            True,
            id="overlapping-views",
        ),
    ],
)
def test_authored_gm_store_completion_uses_all_callers(launches, may_alias):
    source = _mixed_program(dma_launches=launches)
    original = _AuthoredCommands(_lower(source).get_function("vec"))
    leaf = _lower(source, autosync=True).get_function("vec")
    assert leaf is not None and leaf.attrs["pypto_autosync"], leaf
    candidate = _AuthoredCommands(leaf)
    original.run()
    order = candidate.run()
    assert candidate.authored == original.authored
    assert candidate.payloads == original.payloads
    pipes = [pipe for _, pipe, _, _ in candidate.payloads]
    store = pipes.index(ir.PipeType.MTE3)
    load = pipes.index(ir.PipeType.MTE2, store + 1)
    assert ((("payload", store, "C"), ("payload", load, "I")) in order) == may_alias


@pytest.mark.parametrize("endpoint", ["cube", "vec"])
def test_ordinary_and_mixed_endpoints_cover_identical_placed_accesses(endpoint):
    source = _mixed_program(
        prefetch=True, dma_launches="self.unit(workspace, x, table, data, cube_scratch, vec_scratch)"
    )
    program = _lower(source)
    mixed = program.get_function(endpoint)
    # The protocol precedes the local payloads or follows their last issue.
    # Keep their actual selected descriptors, operation order and placement.
    protocol = {
        opname("system." + n)
        for n in ("set_ffts", "cacheinvalid", "fence", "syncall", "sync_set", "sync_wait")
    }
    statements = [
        stmt
        for stmt in mixed.body.stmts
        if not (isinstance(stmt, ir.EvalStmt) and stmt.expr.op.name in protocol)
    ]
    plain = ir.Function(
        mixed.name,
        list(zip(mixed.params, mixed.param_directions, strict=True)),
        mixed.return_types,
        ir.SeqStmts(statements, mixed.span),
        mixed.span,
        mixed.func_type,
        mixed.level,
        mixed.role,
        mixed.attrs,
        mixed.requires_runtime_binding,
        mixed.ir_stage,
    )
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=True,
    ):
        pair = passes.realize_sync()(program).get_function(endpoint)
        single = passes.realize_sync()(ir.Program([plain], "Standalone", program.span)).get_function(endpoint)
    before = _AuthoredCommands(mixed)
    before.run()
    obligations = set()
    for i, (_, pipe, reads, writes) in enumerate(before.payloads):
        for j, (_, earlier, old_reads, old_writes) in enumerate(before.payloads[:i]):
            if earlier == pipe == ir.PipeType.M:
                continue  # Native matrix accumulator chaining in this fixture.
            if old_writes & (reads | writes) or old_reads & writes:
                obligations.add((("payload", j, "C"), ("payload", i, "I")))
    assert obligations
    for candidate in (single, pair):
        assert candidate.attrs["pypto_autosync"], candidate.attrs
        actual = _AuthoredCommands(candidate)
        order = actual.run()  # Includes original-name event consumption, rearm and invocation closure.
        assert actual.payloads == before.payloads
        assert obligations <= order
        assert actual.authored == (before.authored if candidate is pair else [])


def _event_boundary_mixed_program(events, *, interleaved=False, launches=(), gm_alias_control=None):
    # The authored workspace is a nontrailing formal in the mixed ABI.
    publish = "\n".join(
        f"pl.system.sync_set({n}, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)"
        for n in range(1, events + 1)
    )
    acquire = "\n".join(
        f"pl.system.sync_wait({n}, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)"
        for n in range(1, events + 1)
    )
    row = "pl.tile.get_block_idx() * 16" if launches else "0"
    input_row = "pl.tile.get_block_num() * 16" if launches else "0"
    load = "x = pl.load(product, [row, 0], [16, 16], target_memory=pl.Mem.Vec)"
    dispatch = "self.unit(workspace, a, bias, product, out)"
    wrapper = ""
    if launches:
        wrapper = """
    @pl.function(type=pl.FunctionType.Spmd)
    def grid(self, workspace: pl.Tensor[[256], pl.INT64], a: pl.Tensor[[64, 16], pl.BF16],
             bias: pl.Tensor[[64, 16], pl.FP32], product: pl.InOut[pl.Tensor[[64, 16], pl.FP32]],
             out: pl.Out[pl.Tensor[[64, 16], pl.FP32]]
    ) -> tuple[pl.Tensor[[64, 16], pl.FP32], pl.Tensor[[64, 16], pl.FP32]]:
        self.unit(workspace, a, bias, product, out)
        return product, out
"""
        dispatch = "\n".join(
            f"""workspace = pl.create_tensor([256], dtype=pl.INT64)
product = pl.create_tensor([64, 16], dtype=pl.FP32)
out = pl.create_tensor([64, 16], dtype=pl.FP32)
with pl.manual_scope():
    (product, out), _ = pl.spmd_submit(self.grid, workspace, a, bias, product, out, core_num={count})"""
            for count in launches
        )
    else:
        dispatch = (
            """workspace = pl.create_tensor([256], dtype=pl.INT64)
product = pl.create_tensor([64, 16], dtype=pl.FP32)
out = pl.create_tensor([64, 16], dtype=pl.FP32)
"""
            + dispatch
        )
        if gm_alias_control:
            dispatch += """
workspace = pl.create_tensor([256], dtype=pl.INT64)
product = pl.create_tensor([64, 16], dtype=pl.FP32)
out = pl.create_tensor([64, 16], dtype=pl.FP32)
self.unit(workspace, a, out, product, out)"""
    early_store = "pl.store(x, [row, 0], out)" if gm_alias_control is not None else ""
    vec = "\n".join((load, acquire) if interleaved else (acquire, load))
    return pl.parse_program(f"""
@pl.program
class EventBoundaryMixed:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, workspace: pl.Tensor[[256], pl.INT64], a: pl.Tensor[[64, 16], pl.BF16],
             product: pl.InOut[pl.Tensor[[64, 16], pl.FP32]]) -> pl.Tensor[[64, 16], pl.FP32]:
        pl.system.set_ffts(workspace)
        row = {row}
        input_row = {input_row}
        lhs = pl.load(a, [input_row, 0], [16, 16], target_memory=pl.Mem.Mat)
        rhs = pl.load(a, [input_row, 0], [16, 16], target_memory=pl.Mem.Mat)
        left = pl.move(lhs, target_memory=pl.Mem.Left)
        right = pl.move(rhs, target_memory=pl.Mem.Right)
        acc = pl.matmul(left, right)
        result = pl.store(acc, [row, 0], product)
{indent(publish, "        ")}
        return result

    @pl.function(type=pl.FunctionType.AIV)
    def vec(self, product: pl.Tensor[[64, 16], pl.FP32], workspace: pl.Tensor[[256], pl.INT64],
            bias: pl.Tensor[[64, 16], pl.FP32],
            out: pl.Out[pl.Tensor[[64, 16], pl.FP32]]) -> pl.Tensor[[64, 16], pl.FP32]:
        pl.system.set_ffts(workspace)
        row = {row}
{indent(vec, "        ")}
        {early_store}
        y = pl.load(bias, [row, 0], [16, 16], target_memory=pl.Mem.Vec)
        return pl.store(pl.add(x, y), [row, 0], out)

    @pl.function(type=pl.FunctionType.Group)
    def unit(self, workspace: pl.Tensor[[256], pl.INT64], a: pl.Tensor[[64, 16], pl.BF16],
             bias: pl.Tensor[[64, 16], pl.FP32], product: pl.InOut[pl.Tensor[[64, 16], pl.FP32]],
             out: pl.Out[pl.Tensor[[64, 16], pl.FP32]]):
        self.cube(workspace, a, product)
        self.vec(product, workspace, bias, out)

{wrapper}    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[64, 16], pl.BF16], bias: pl.Tensor[[64, 16], pl.FP32]):
{indent(dispatch, "        ")}
""")


@pytest.mark.parametrize("events,interleaved", [(1, False), (2, False), (0, False), (1, True)])
def test_exact_authored_boundary_composition_preserves_original_mixed_unit(events, interleaved):
    placed = _lower(_event_boundary_mixed_program(events, interleaved=interleaved))
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="exact",
    ):
        candidate = passes.realize_sync()(placed)
    for endpoint in ("cube", "vec"):
        original = placed.get_function(endpoint)
        realized = candidate.get_function(endpoint)
        assert original.ir_stage == ir.FunctionIRStage.Buffer
        assert realized.param_directions == original.param_directions
        assert all(a.same_as(b) for a, b in zip(realized.params, original.params, strict=True))
        if events and not interleaved:
            assert realized.attrs["pypto_autosync"] and realized.attrs["autosync_whole_module"]
            assert realized.attrs["autosync_access_precision"] == "exact_local_demands"
            before = _AuthoredCommands(original)
            before.run()
            after = _AuthoredCommands(realized)
            order = after.run()
            assert after.payloads == before.payloads
            assert len(after.authored) == events + 1
            assert after.authored == before.authored
            assert after.local_flags
            for i, (_, _, reads, writes) in enumerate(before.payloads):
                for j, (_, _, earlier_reads, earlier_writes) in enumerate(before.payloads[:i]):
                    if earlier_writes & (reads | writes) or earlier_reads & writes:
                        assert (("payload", j, "C"), ("payload", i, "I")) in order
        else:
            assert not realized.attrs["pypto_autosync"]
            ir.assert_structural_equal(original.body, realized.body)


def test_authored_entry_prefix_accepts_rebuilt_definitions_with_the_same_bindings():
    span = ir.Span.unknown()
    index = ir.DataType.INDEX
    source = ir.Var("source", ir.ScalarType(index), span)
    same_name = ir.Var("source", source.type, span)
    offset = ir.Var("offset", source.type, span)
    length = ir.Var("length", source.type, span)

    def definition(operand):
        return ir.AssignStmt(offset, ir.Add(operand, ir.ConstInt(1, index, span), index, span), span)

    original = definition(source)
    second = ir.AssignStmt(length, ir.ConstInt(16, index, span), span)
    rebuilt = definition(source)
    assert not original.same_as(rebuilt)
    prefix = [original, second]
    assert testing.retains_authored_peer_prefix(prefix, [rebuilt, second], 2)
    assert not testing.retains_authored_peer_prefix(prefix, [second, rebuilt], 2)
    assert not testing.retains_authored_peer_prefix(prefix, [definition(same_name), second], 2)
    assert not testing.retains_authored_peer_prefix(prefix, [rebuilt], 2)


@pytest.mark.parametrize(
    ("edit", "refusal"),
    [("drop-setup", "setup must precede"), ("wrong-pipe", "qualified native pipe")],
)
def test_authored_boundary_requires_setup_and_endpoint_pipe(edit, refusal):
    placed = _lower(_event_boundary_mixed_program(1))
    cube = placed.get_function("cube")

    class ChangeBoundary(ir.IRMutator):
        def visit_eval_stmt(self, stmt: ir.EvalStmt) -> ir.Stmt:
            call = stmt.expr
            if edit == "drop-setup" and call.op.name == opname("system.set_ffts"):
                return ir.SeqStmts([], stmt.span)
            if edit == "wrong-pipe" and call.op.name == opname("system.sync_set"):
                kwargs = {**call.kwargs, "pipe": int(ir.PipeType.MTE3)}
                changed = ir.Call(call.op, call.args, kwargs, call.attrs, call.type, call.span)
                return ir.EvalStmt(changed, stmt.span)
            return super().visit_eval_stmt(stmt)

    changed_cube = clone(cube, body=ChangeBoundary().visit_stmt(cube.body))
    program = ir.Program(
        [changed_cube if fn.name == "cube" else fn for fn in placed.functions.values()],
        placed.name,
        placed.span,
    )
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="exact",
    ):
        realized = passes.realize_sync()(program)
    for endpoint in ("cube", "vec"):
        function = realized.get_function(endpoint)
        assert not function.attrs["pypto_autosync"]
        assert refusal in function.attrs["autosync_fallback_reason"]
        ir.assert_structural_equal(program.get_function(endpoint).body, function.body)


@pytest.mark.parametrize("setup", ["conditional", "zero-trip", "repeated"])
def test_authored_cache_publication_requires_dominating_ffts_setup(setup):
    placed = _lower(_mixed_program())
    vector = placed.get_function("vec")
    assert isinstance(vector.body, ir.SeqStmts)
    statements = list(vector.body.stmts)
    at = next(
        i
        for i, statement in enumerate(statements)
        if isinstance(statement, ir.EvalStmt) and statement.expr.op.name == opname("system.set_ffts")
    )
    original = statements[at]
    span = original.span
    if setup == "conditional":
        statements[at] = ir.IfStmt(
            ir.ConstBool(False, span),
            ir.ControlFlowBody([original], [], span),
            ir.ControlFlowBody(span),
            [],
            span,
        )
    elif setup == "zero-trip":
        index = ir.DataType.INDEX
        iv = ir.Var("empty", ir.ScalarType(index), span)
        zero, one = (ir.ConstInt(value, index, span) for value in (0, 1))
        body = ir.ControlFlowBody([original], [], span)
        statements[at] = ir.ForStmt(iv, zero, zero, one, [], body, [], span)
    else:
        statements.insert(at, original)
    changed = clone(vector, body=ir.SeqStmts(statements, vector.body.span))
    program = ir.Program(
        [changed if fn.name == vector.name else fn for fn in placed.functions.values()],
        placed.name,
        placed.span,
    )
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
    ):
        candidate = passes.realize_sync()(program)
    result = candidate.get_function("vec")
    if setup == "repeated":
        assert result.attrs["pypto_autosync"]
        assert ir.python_print(result, format=False).count('"system.set_ffts"') == 2
    else:
        assert not result.attrs["pypto_autosync"]
        assert "after FFTS setup" in result.attrs["autosync_fallback_reason"]


@pytest.mark.parametrize("launches", [(2,), (1, 2)])
def test_mixed_exact_launch_count_is_valid_for_every_group_caller(launches):
    placed = _lower(_event_boundary_mixed_program(1, launches=launches))
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="exact",
    ):
        candidate = passes.realize_sync()(placed)
    for endpoint in ("cube", "vec"):
        assert candidate.get_function(endpoint).attrs["pypto_autosync"]
    # The wider worker-index interval is still usable in both launches.
    # Coordinate-valued load offsets must use the original width query.
    cube = candidate.get_function("cube")
    assert ('"buffer.get_block_num"' in ir.python_print(cube)) == (len(launches) > 1)


@pytest.mark.parametrize("may_alias", [False, True])
def test_second_mixed_caller_retains_gm_hazard_between_distinct_formals(may_alias):
    placed = _lower(_event_boundary_mixed_program(1, gm_alias_control=may_alias))
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="exact",
        autosync_disjoint_gm=True,
    ):
        candidate = passes.realize_sync()(placed)
    vec = candidate.get_function("vec")
    assert vec.attrs["pypto_autosync"], vec.attrs
    original = placed.get_function("vec")
    bases = {
        i: 65536
        for i, param in enumerate(original.params)
        if may_alias and param.name_hint.startswith(("bias__", "out__"))
    }
    before = _AuthoredCommands(original, tensor_bases=bases)
    after = _AuthoredCommands(vec, tensor_bases=bases)
    before.run()
    after.run()
    assert before.payloads == after.payloads
    first_store, later_load = before.payloads[1:3]
    assert bool(first_store[3] & later_load[2]) == may_alias
    assert ((("payload", 1, "C"), ("payload", 2, "I")) in after.order) == may_alias


@pytest.mark.parametrize("preload", [True, False])
def test_hard_mix_drains_only_preceding_aic_payloads(preload):
    program = _mixed_program(cube_preload=preload)
    original = _AuthoredCommands(_lower(program).get_function("cube"))
    endpoint = _lower(program, autosync=True).get_function("cube")
    assert endpoint.attrs["pypto_autosync"], endpoint.attrs
    actual = _AuthoredCommands(endpoint)
    original.run()
    order = actual.run()
    assert actual.payloads == original.payloads
    assert actual.authored == original.authored
    assert [cut for cut, name, _ in actual.authored if name == opname("system.syncall")] == [
        2 if preload else 0
    ]
    moves = [i for i, (_, pipe, _, _) in enumerate(actual.payloads) if pipe == ir.PipeType.MTE1]
    assert len(moves) == 2
    for load, move in enumerate(moves):
        assert (("payload", load, "C"), ("payload", move, "I")) in order
    waits = [
        cut
        for cut, op, src, dst, _ in actual.local_flags
        if op == opname("system.wait_flag") and (src, dst) == (ir.PipeType.MTE2, ir.PipeType.MTE1)
    ]
    assert bool(waits) == (not preload)


@pytest.mark.parametrize("consume_latest", [False, True])
def test_authored_gm_prefix_capture_skips_only_independent_prefetches(consume_latest):
    program = _mixed_program(prefetch=True, consume_latest=consume_latest)
    baseline = _AuthoredCommands(_lower(program).get_function("cube"))
    actual_leaf = _lower(program, autosync=True).get_function("cube")
    assert actual_leaf is not None
    assert actual_leaf.attrs["pypto_autosync"], actual_leaf.attrs
    actual = _AuthoredCommands(actual_leaf)
    baseline.run()
    order = actual.run()
    assert baseline.authored == actual.authored
    assert baseline.payloads == actual.payloads
    # Both lookahead loads are issued before the first multiply. Its first
    # pair of moves needs the latest load only in the dependence control.
    cube = ("payload", 6, "I")
    assert actual.payloads[6][1] == ir.PipeType.M
    assert (("payload", 0, "C"), cube) in order
    for prefetch in (2, 3):
        assert ((("payload", prefetch, "C"), cube) in order) == consume_latest
    # A later consumer still needs both lookahead prefixes. Check all
    # overlapping physical bytes independently of the compiler's domains.
    for index, (_, _, reads, writes) in enumerate(actual.payloads):
        for earlier, (_, pipe, old_reads, old_writes) in enumerate(actual.payloads[:index]):
            if pipe == ir.PipeType.M and actual.payloads[index][1] == ir.PipeType.M:
                continue
            if old_writes & (reads | writes) or old_reads & writes:
                assert (("payload", earlier, "C"), ("payload", index, "I")) in order


def _guarded_vec_prefix_program(alias_tail, *, boundary=None, alias_displaced=False):
    program = _lower(_mixed_program())
    vec = program.get_function("vec")
    assert vec is not None and isinstance(vec.body, ir.SeqStmts)
    span = vec.span
    statements = vec.body.stmts
    load_index, load = next(
        (i, statement)
        for i, statement in enumerate(statements)
        if isinstance(statement, ir.EvalStmt)
        and isinstance(statement.expr, ir.Call)
        and statement.expr.op.name == opname("buffer.load")
    )
    read_index, read = next(
        (i, statement)
        for i, statement in enumerate(statements)
        if isinstance(statement, ir.AssignStmt)
        and isinstance(statement.value, ir.Call)
        and statement.value.op.name == opname("buffer.gm_read")
    )
    assert isinstance(load.expr, ir.Call)
    carrier = load.expr.args[3]
    scratch = ir.Var("scratch", carrier.type, span)
    index_type = ir.DataType.INDEX

    def ci(value):
        return ir.ConstInt(value, index_type, span)

    def fill(buffer):
        call = ir.Call(
            ir.get_op("buffer.full"), [ir.ConstInt(0, ir.DataType.INT32, span), buffer], ir.VoidType(), span
        )
        return ir.EvalStmt(call, span)

    carrier_alloc = next(
        statement
        for statement in statements[:load_index]
        if isinstance(statement, ir.AssignStmt) and statement.var.same_as(carrier)
    )
    assert isinstance(carrier_alloc.value, ir.Call)
    address = carrier_alloc.value.args[1] if alias_tail else ci(256)
    alloc_call = ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), address], carrier.type, span)
    scratch_alloc = ir.AssignStmt(scratch, alloc_call, span)
    visits = ir.Var("visits", ir.ScalarType(index_type), span)
    define_visits = ir.AssignStmt(visits, ir.Cast(read.var, index_type, span), span)
    induction = ir.Var("visit", ir.ScalarType(index_type), span)
    during_work = ir.Lt(induction, visits, ir.DataType.BOOL, span)
    payloads: list[ir.Stmt] = [load, fill(carrier)]
    if boundary is not None:
        authored = next(
            statement.expr
            for statement in statements[:read_index]
            if isinstance(statement, ir.EvalStmt)
            and isinstance(statement.expr, ir.Call)
            and statement.expr.op.name == opname("system.sync_wait")
        )
        wait = ir.Call(authored.op, authored.args, authored.kwargs, authored.type, span)
        payloads.insert(0, ir.EvalStmt(wait, span))
    step = ir.IfStmt(during_work, ir.ControlFlowBody(payloads, [], span), ir.ControlFlowBody(span), [], span)
    loop_body = [step]
    if boundary is not None:
        displaced = carrier if alias_displaced else scratch
        if boundary == "latch":
            loop_body = [step, fill(displaced)]
        else:
            scalar_write = next(
                statement.expr
                for statement in statements[load_index:]
                if isinstance(statement, ir.EvalStmt)
                and isinstance(statement.expr, ir.Call)
                and statement.expr.op.name == opname("buffer.write")
            )

            def producer_arm():
                # The scalar store makes the vector pipe acquire an incoming
                # wait before the last scratch write. It limits how far the
                # new publication can cross these independent operations.
                write = ir.Call(scalar_write.op, [scratch, *scalar_write.args[1:]], scalar_write.type, span)
                arm: list[ir.Stmt] = [fill(carrier), fill(scratch), ir.EvalStmt(write, span), fill(scratch)]
                if alias_displaced:
                    arm.append(fill(displaced))
                return ir.ControlFlowBody(arm, [], span)

            prior = ir.IfStmt(
                ir.Eq(induction, ci(0), ir.DataType.BOOL, span),
                producer_arm(),
                producer_arm(),
                [],
                span,
            )
            loop_body = [prior, step]
    loop = ir.ForStmt(
        induction,
        ci(0),
        ir.Add(visits, ci(1), index_type, span),
        ci(1),
        [],
        ir.ControlFlowBody(loop_body, [], span),
        [],
        span,
    )
    store = next(
        statement
        for statement in statements[load_index:]
        if isinstance(statement, ir.EvalStmt)
        and isinstance(statement.expr, ir.Call)
        and statement.expr.op.name == opname("buffer.store")
    )
    patched = ir.Function(
        vec.name,
        list(zip(vec.params, vec.param_directions, strict=True)),
        vec.return_types,
        ir.SeqStmts(
            [
                *statements[:read_index],
                scratch_alloc,
                read,
                define_visits,
                fill(carrier),
                fill(scratch),
                loop,
                store,
                statements[-1],
            ],
            span,
        ),
        span,
        vec.func_type,
        vec.level,
        vec.role,
        vec.attrs,
        vec.requires_runtime_binding,
        vec.ir_stage,
    )
    return ir.Program(
        [patched if f.name == vec.name else f for f in program.functions.values()], program.name, program.span
    )


@pytest.mark.parametrize("alias_tail", [False, True])
def test_authored_gm_first_loop_wait_keeps_only_the_needed_prefix(alias_tail):
    program = _guarded_vec_prefix_program(alias_tail)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
    ):
        actual_leaf = passes.realize_sync()(program).get_function("vec")
    assert actual_leaf is not None
    assert actual_leaf.attrs["pypto_autosync"], actual_leaf.attrs
    table = next(i for i, var in enumerate(actual_leaf.params) if var.name_hint.startswith("table"))
    for trips in (-1, 0, 1, 3):
        memory = {("gm", table * 4096 + byte): trips for byte in range(4)}
        before = _AuthoredCommands(program.get_function("vec"), scalar_memory=memory)
        actual = _AuthoredCommands(actual_leaf, scalar_memory=memory)
        before.run()
        order = actual.run()
        assert before.authored == actual.authored
        assert before.payloads == actual.payloads
        loads = [i for i, (_, pipe, _, _) in enumerate(actual.payloads) if pipe == ir.PipeType.MTE2]
        assert len(loads) == max(0, trips)
        if loads:
            assert (("payload", 1, "C"), ("payload", loads[0], "I")) in order
            assert ((("payload", 2, "C"), ("payload", loads[0], "I")) in order) == alias_tail
            for previous, current in zip(loads, loads[1:], strict=False):
                assert (("payload", previous + 1, "C"), ("payload", current, "I")) in order
        else:
            assert ("acquire", ir.PipeType.V, ir.PipeType.MTE2) not in actual.trace


def _drained_work_loop_program(boundary):
    program = _lower(_mixed_program())
    vec = program.get_function("vec")
    assert isinstance(vec.body, ir.SeqStmts)
    span = vec.span
    index = ir.DataType.INDEX
    setup, seam, definitions, payloads = [], [], [], {}
    for statement in vec.body.stmts[:-1]:
        if isinstance(statement, ir.EvalStmt):
            name = statement.expr.op.name
            if name == opname("system.set_ffts"):
                setup.append(statement)
            elif name in (opname("system.cacheinvalid"), opname("system.fence"), opname("system.syncall")):
                seam.append(statement)
            else:
                payloads[name] = statement
        else:
            definitions.append(statement)
    read = next(
        statement
        for statement in definitions
        if isinstance(statement.value, ir.Call) and statement.value.op.name == opname("buffer.gm_read")
    )
    load, store, peer_wait = (
        payloads[opname(name)] for name in ("buffer.load", "buffer.store", "system.sync_wait")
    )
    visits = ir.Var("visits", ir.ScalarType(index), span)
    visit = ir.Var("visit", visits.type, span)
    child = ir.Var("child", visits.type, span)
    zero, one, two = (ir.ConstInt(n, index, span) for n in range(3))
    nested = ir.ForStmt(
        child,
        zero,
        ir.FloorMod(visit, two, index, span),
        one,
        [],
        ir.ControlFlowBody([store], [], span),
        [],
        span,
    )
    work = ir.ForStmt(visit, zero, visits, one, [], ir.ControlFlowBody([load, nested], [], span), [], span)
    define_visits = ir.AssignStmt(visits, ir.Cast(read.var, index, span), span)
    if boundary == "before-fence":
        cuts = [load, store, work, *seam]
    elif boundary == "cache-only":
        assert seam[0].expr.op.name == opname("system.cacheinvalid")
        opaque = ir.EvalStmt(ir.Call(ir.get_op("system.cacheinvalid"), [], ir.VoidType(), span), span)
        cuts = [load, store, opaque, work, *seam]
    elif boundary == "intervening":
        cuts = [load, store, *seam, store, work]
    else:
        cuts = [load, store, *seam, work]
    patched = ir.Function(
        vec.name,
        list(zip(vec.params, vec.param_directions, strict=True)),
        vec.return_types,
        ir.SeqStmts([*setup, *definitions, define_visits, *cuts, peer_wait, vec.body.stmts[-1]], span),
        span,
        vec.func_type,
        vec.level,
        vec.role,
        vec.attrs,
        vec.requires_runtime_binding,
        vec.ir_stage,
    )
    return ir.Program(
        [patched if f.name == vec.name else f for f in program.functions.values()], program.name, program.span
    )


@pytest.mark.parametrize("boundary", ["drained", "before-fence", "cache-only", "intervening"])
def test_authored_fence_completes_only_the_first_work_entry(boundary):
    program = _drained_work_loop_program(boundary)
    unqualified = _drained_work_loop_program("before-fence") if boundary == "drained" else None
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
    ):
        vec = passes.realize_sync()(program).get_function("vec")
        allocated_baseline = passes.realize_sync()(unqualified).get_function("vec") if unqualified else None
    assert vec.attrs["pypto_autosync"], vec.attrs
    table = next(i for i, var in enumerate(vec.params) if var.name_hint.startswith("table"))
    for trips in (0, 1, 6):
        memory = {("gm", table * 4096 + byte): trips for byte in range(4)}
        original = _AuthoredCommands(program.get_function("vec"), scalar_memory=memory, model_fence=True)
        actual = _AuthoredCommands(vec, scalar_memory=memory, model_fence=True)
        original.run()
        order = actual.run()
        assert actual.authored == original.authored
        assert actual.payloads == original.payloads
        loads = [i for i, (_, pipe, _, _) in enumerate(actual.payloads) if pipe == ir.PipeType.MTE2][1:]
        assert len(loads) == trips
        waits = {
            cut
            for cut, op, source, destination, _ in actual.local_flags
            if op == opname("system.wait_flag")
            and source == ir.PipeType.MTE3
            and destination == ir.PipeType.MTE2
        }
        if loads:
            assert (loads[0] in waits) == (boundary != "drained")
            assert all(load in waits for load in loads[1:])
        if allocated_baseline is not None:
            baseline = _AuthoredCommands(allocated_baseline, scalar_memory=memory, model_fence=True)
            baseline.run()
            omitted = [
                command
                for command in baseline.local_flags
                if loads and command[0] == loads[0] and command[2:4] == (ir.PipeType.MTE3, ir.PipeType.MTE2)
            ]
            assert len(omitted) == (2 if loads else 0)
            assert actual.local_flags == [c for c in baseline.local_flags if c not in omitted]
        if trips == 6:
            assert actual.reuses
        for index, (_, _, reads, writes) in enumerate(actual.payloads):
            for earlier, (_, _, old_reads, old_writes) in enumerate(actual.payloads[:index]):
                if old_writes & (reads | writes) or old_reads & writes:
                    assert (("payload", earlier, "C"), ("payload", index, "I")) in order


@pytest.mark.parametrize("boundary", ["sibling", "latch"])
@pytest.mark.parametrize("alias_displaced", [False, True])
def test_authored_gm_earlier_publication_keeps_wait_and_storage_order(boundary, alias_displaced):
    program = _guarded_vec_prefix_program(False, boundary=boundary, alias_displaced=alias_displaced)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
    ):
        vec = passes.realize_sync()(program).get_function("vec")
    assert vec is not None
    assert vec.attrs["pypto_autosync"], vec.attrs
    table = next(i for i, var in enumerate(vec.params) if var.name_hint.startswith("table"))
    for trips in (-1, 0, 1, 4):
        memory = {("gm", table * 4096 + byte): trips for byte in range(4)}
        before = _AuthoredCommands(program.get_function("vec"), scalar_memory=memory)
        actual = _AuthoredCommands(vec, scalar_memory=memory)
        before.run()
        order = actual.run()
        assert before.authored == actual.authored
        assert before.payloads == actual.payloads
        loads = [index for index, (_, pipe, _, _) in enumerate(actual.payloads) if pipe == ir.PipeType.MTE2]
        assert len(loads) == max(0, trips)
        pairs_per_visit = 2 if boundary == "latch" else 1
        assert actual.trace.count(("acquire", ir.PipeType.V, ir.PipeType.MTE2)) == pairs_per_visit * len(
            loads
        )
        if trips == 4:
            assert actual.reuses
        for load in loads[1:] if boundary == "latch" else loads:
            required = load - (2 if boundary == "latch" else 4 + alias_displaced)
            assert (("payload", required, "C"), ("payload", load, "I")) in order
            assert ((("payload", load - 1, "C"), ("payload", load, "I")) in order) == alias_displaced
            receive_wait = [
                command
                for command in actual.local_flags
                if command[:4] == (load, opname("system.wait_flag"), ir.PipeType.V, ir.PipeType.MTE2)
            ]
            assert len(receive_wait) == 1
            publish_cut = load if alias_displaced else load - 1
            assert (publish_cut, opname("system.set_flag"), *receive_wait[0][2:]) in actual.local_flags
            if boundary == "sibling" and not alias_displaced:
                commands = [command[1:4] for command in actual.local_flags if command[0] == load - 1]
                arriving = (opname("system.wait_flag"), ir.PipeType.S, ir.PipeType.V)
                moved = (opname("system.set_flag"), ir.PipeType.V, ir.PipeType.MTE2)
                assert commands.index(arriving) < commands.index(moved)


@pytest.mark.parametrize("requested_extent,upper", [("pl.min(length, 16)", 16), ("signed_extent", 2**32 - 1)])
def test_host_tensor_dim_uses_only_representable_requested_slice_bounds(requested_extent, upper):
    program = pl.parse_program(f"""
length = pl.dynamic("length")

@pl.program
class HostViewExtent:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, extent: pl.Scalar[pl.INDEX]):
        pass

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, source: pl.Tensor[[length, 16], pl.FP32], signed_extent: pl.Scalar[pl.INDEX]):
        view = pl.tensor.slice(source, [{requested_extent}, 16], [0, 0])
        observed = pl.tensor.dim(view, 0)
        self.kernel(observed)
""")
    assert testing.sync_invocation_evidence(program)["parameters"]["kernel"][0] == (0, upper)
