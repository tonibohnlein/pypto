# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay a guarded nested reader boundary using concrete bytes and flags."""

from itertools import combinations

import pytest
from pypto import codegen, ir, passes, testing
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas

from .sync_closed_command_oracle import ClosedCommands, opname
from .sync_logical_oracle import value
from .test_authored_gm_protocol_buffer import _event_boundary_mixed_program, _lower
from .test_conservative_sync_storage import fixture
from .test_finite_sync_analysis import closure

pytestmark = pytest.mark.usefixtures("ascend_backend")

OPTIONS = dict(enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True)


def family(
    *,
    incoming_arm=True,
    alias=False,
    unsupported=False,
    gm_conflict=False,
    sibling=False,
    two_readers=False,
    conditional_reader=None,
    extra_outer_at=None,
    extra_reads_slot=False,
    scoped_tail=None,
):
    original = fixture((0, 128, 0 if alias else 64))
    span = original.span
    definitions = original.body.stmts[:3]
    load_x, read_x, load_y, store, _ = original.body.stmts[3:]
    x, z, y = (definition.var for definition in definitions)
    index = ir.DataType.INDEX
    boolean = ir.DataType.BOOL
    outer, inner, repeat = (ir.Var(name, ir.ScalarType(index), span) for name in ("outer", "inner", "repeat"))
    enabled, incoming = (ir.Var(name, ir.ScalarType(boolean), span) for name in ("enabled", "incoming"))
    zero, one, two = (ir.ConstInt(number, index, span) for number in range(3))

    def payload(name, args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), span), span)

    def loop(iv, stop, statements):
        return ir.ForStmt(iv, zero, stop, one, [], ir.ControlFlowBody(statements, [], span), [], span)

    def when(condition, statement):
        return ir.IfStmt(
            condition, ir.ControlFlowBody([statement], [], span), ir.ControlFlowBody(span), [], span
        )

    activation = (
        ir.Lt(inner, two, boolean, span)
        if unsupported
        else ir.Eq(ir.FloorMod(inner, two, index, span), zero, boolean, span)
    )
    # The same original slot is read by both the optional incoming arm and
    # the guarded child. An independently placed descriptor can alias it.
    first = payload("buffer.abs", [x, z])
    last = read_x
    tail = (
        payload("buffer.abs", [y, y])
        if alias
        else payload("buffer.full", [ir.ConstFloat(1.0, ir.DataType.FP32, span), y])
    )
    if gm_conflict:
        first = payload("buffer.store", [x, *store.expr.args[1:]])
        last = payload("buffer.store", [x, *store.expr.args[1:]])
        tail = payload("buffer.store", [y, *store.expr.args[1:3], original.params[0]])
    condition = ir.And(enabled, activation, boolean, span)
    if two_readers:
        # Only the first two issues in the taken arm read x. Work on y
        # follows them on either arm and continues across the child exit.
        independent = payload("buffer.abs", [y, y])
        alternative = payload("buffer.abs", [y, y])
        readers = [first, last]
        if conditional_reader == "overlap":
            readers[1] = when(incoming, last)
        elif conditional_reader == "disjoint":
            readers.append(when(incoming, payload("buffer.abs", [y, y])))
        guarded = ir.IfStmt(
            condition,
            ir.ControlFlowBody([*readers, independent], [], span),
            ir.ControlFlowBody([alternative], [], span),
            [],
            span,
        )
        first = payload("buffer.abs", [x, z])
        tail = payload("buffer.abs", [y, y])
    else:
        guarded = when(condition, last)
    child_suffix = [tail]
    if scoped_tail is not None:
        # The finite scope rotates two slots and reads them on MTE3. Its
        # conditional partial overwrite is disjoint from the primary V
        # reader, except in the control that aliases the primary slot.
        partial_type = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
        partial_slot = ir.Var("partial_slot", partial_type, span)
        address = ir.ConstInt(32 if scoped_tail == "alias" else 288, index, span)
        definitions.append(
            ir.AssignStmt(
                partial_slot,
                ir.Call(ir.get_op("buffer.alloc"), [ir.MakeTuple([], span), address], partial_type, span),
                span,
            )
        )
        slot_type = ir.BufferType([1, 32], ir.DataType.FP32, ir.MemorySpace.Vec)
        ring_type = ir.MultiBufferType(slot_type, 2)
        ring = ir.Var("tail_ring", ring_type, span)
        definitions.append(
            ir.AssignStmt(
                ring,
                ir.Call(
                    ir.get_op("buffer.alloc_multi"),
                    [ir.MakeTuple([], span), ir.ConstInt(256, index, span)],
                    ring_type,
                    span,
                ),
                span,
            )
        )
        tail_iv = ir.Var("finite_tail", ir.ScalarType(index), span)
        slot = ir.Var("tail_slot", slot_type, span)
        select_slot = ir.AssignStmt(
            slot,
            ir.Call(
                ir.get_op("buffer.slot"), [ring, ir.FloorMod(tail_iv, two, index, span)], slot_type, span
            ),
            span,
        )
        row = ir.Var("tail_row", partial_type, span)
        origin = ir.MakeTuple([zero, zero], span)
        extent = ir.MakeTuple([one, ir.ConstInt(8, index, span)], span)
        view = ir.AssignStmt(
            row, ir.Call(ir.get_op("buffer.subview"), [slot, origin, extent], partial_type, span), span
        )
        fill_slot = payload("buffer.full", [ir.ConstFloat(1.0, ir.DataType.FP32, span), slot])
        other_read = payload("buffer.store", [row, origin, extent, store.expr.args[-1]])
        partial = payload("buffer.full", [ir.ConstFloat(2.0, ir.DataType.FP32, span), partial_slot])
        one_visit = ir.Eq(tail_iv, one, boolean, span)
        child_suffix.insert(
            0, loop(tail_iv, two, [select_slot, view, fill_slot, other_read, when(one_visit, partial)])
        )
    child = loop(inner, outer, [guarded, *child_suffix])
    overwrite = payload("buffer.load", list(load_x.expr.args))
    body = [*definitions, load_x]
    if gm_conflict or two_readers:
        body.append(load_y)
    parent = [*([when(incoming, first)] if incoming_arm else []), child, overwrite]
    if extra_outer_at is not None:
        extra = (
            payload("buffer.abs", [x, z])
            if extra_reads_slot
            else payload("buffer.full", [ir.ConstFloat(3.0, ir.DataType.FP32, span), y])
        )
        parent.insert(extra_outer_at, extra)
    body.append(loop(outer, repeat, parent))
    if sibling:
        sibling_iv = ir.Var("sibling", ir.ScalarType(index), span)
        sibling_work = payload("buffer.full", [ir.ConstFloat(2.0, ir.DataType.FP32, span), y])
        body.append(loop(sibling_iv, two, [sibling_work]))
    body.append(ir.ReturnStmt([], span))
    return ir.Function(
        "regional_readers",
        [*zip(original.params, original.param_directions, strict=True), repeat, enabled, incoming],
        [],
        ir.SeqStmts(body, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def compile_family(function):
    program = ir.Program([function], "ReaderBoundary", function.span)
    with passes.PassContext([], **OPTIONS):
        report = testing.audit_ordinary_sync(program, function.name, bind_physical=True)
        logical = passes.insert_sync()(program)
        lowered = passes.lower_sync()(passes.optimize_sync()(ir.deserialize(ir.serialize(logical))))
        fused = passes.realize_sync()(program)
    return (
        logical.get_function(function.name),
        lowered.get_function(function.name),
        fused.get_function(function.name),
        report,
    )


class FlagCuts(ClosedCommands):
    def __init__(self, function, parameters, tensor_bases=None, *, scalar_memory=None):
        super().__init__(function, parameters, range(8), tensor_bases, scalar_memory=scalar_memory)
        self.flag_cuts = []
        self.authored = []

    def evaluate(self, statement, env):
        call = statement.expr
        if isinstance(call, ir.Call) and call.op.name in {
            opname("system.set_ffts"),
            opname("system.sync_wait"),
            opname("system.sync_set"),
        }:
            self.authored.append((call, len(self.payloads)))
            return
        super().evaluate(statement, env)

    def assign(self, statement, env):
        call = statement.value
        if isinstance(call, ir.Call) and call.op.name == opname("buffer.subview"):
            source, offsets, extent = call.args
            space, address, rows, columns, item_bytes = self.storage[source]
            row, column = (value(expr, env) for expr in offsets.elements)
            view_rows, view_columns = (value(expr, env) for expr in extent.elements)
            assert view_rows == 1 and row + view_rows <= rows and column + view_columns <= columns
            result = statement.var
            self.storage[result] = (
                space,
                address + (row * columns + column) * item_bytes,
                view_rows,
                view_columns,
                item_bytes,
            )
            self.layouts[result] = result.type
            self.descriptors.append(self.signature(result))
            return
        super().assign(statement, env)

    def physical(self, call):
        if call.op.name in (opname("system.set_flag"), opname("system.wait_flag")):
            kwargs = call.kwargs
            self.flag_cuts.append(
                (call.op.name, kwargs["src_pipe"], kwargs["dst_pipe"], kwargs["event_id"], len(self.payloads))
            )
        super().physical(call)


def replay(original, physical, parameters):
    baseline = FlagCuts(original, parameters)
    baseline.run()
    result = FlagCuts(physical, parameters)
    order = result.run()
    assert baseline.payloads == result.payloads
    assert len(baseline.authored) == len(result.authored)
    for (before, before_cut), (after, after_cut) in zip(baseline.authored, result.authored, strict=True):
        assert before_cut == after_cut
        assert before.same_as(after)
    assert baseline.descriptors == result.descriptors
    for a, b in combinations(range(len(result.payloads)), 2):
        _, _, ar, aw = result.payloads[a]
        _, _, br, bw = result.payloads[b]
        if aw & (br | bw) or ar & bw:
            assert (("payload", a, "C"), ("payload", b, "I")) in order, (a, b)
    return result


@pytest.mark.parametrize("incoming_arm", [False, True])
@pytest.mark.parametrize("sibling", [False, True])
def test_regional_reader_selects_the_last_taken_visit_and_keeps_entry_identity(incoming_arm, sibling):
    original = family(incoming_arm=incoming_arm, sibling=sibling)
    staged, lowered, fused, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "regional last reader", report["attempts"]
    assert staged.attrs["autosync_regional_reader_boundary"]
    ir.assert_structural_equal(lowered, fused)
    with passes.PassContext([], **OPTIONS):
        physical = testing.lower_sync_schedule(staged, complete_invocation=True)
    receipt = next(
        attempt
        for attempt in physical["physical_cases"][0]["allocation_attempts"]
        if attempt["status"] == "regional_reader_boundary"
        and attempt["direction"] == (ir.PipeType.V, ir.PipeType.MTE2)
    )
    selected_id = int(receipt["reason"].split()[-1])

    for repeats, enabled, incoming in [
        (0, True, True),
        (1, True, False),
        (5, False, False),
        (5, False, True),
        (5, True, False),
        (6, True, True),
    ]:
        result = replay(original, fused, {3: repeats, 4: enabled, 5: incoming})
        flags = [
            (op, cut)
            for op, src, dst, flag, cut in result.flag_cuts
            if (src, dst, flag) == (int(ir.PipeType.V), int(ir.PipeType.MTE2), selected_id)
        ]
        expected = []
        cursor = 1
        for outer in range(repeats):
            read = None
            if incoming_arm and incoming:
                read, cursor = cursor, cursor + 1
            for visit in range(outer):
                if enabled and visit % 2 == 0:
                    read, cursor = cursor, cursor + 1
                cursor += 1  # Disjoint trailing work runs on V at every visit.
            if read is not None:
                expected.extend([(opname("system.set_flag"), read + 1), (opname("system.wait_flag"), cursor)])
                assert (("payload", read, "C"), ("payload", cursor, "I")) in result.order
                for tail in range(read + 1, cursor):
                    assert (("payload", tail, "C"), ("payload", cursor, "I")) not in result.order
            cursor += 1
        assert flags == expected
        assert cursor + (2 if sibling else 0) == len(result.payloads)


def test_shared_reader_transfer_keeps_both_reads_when_the_last_visit_skips_the_slot():
    original = family(incoming_arm=False, two_readers=True)
    staged, lowered, fused, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "regional last reader", report["attempts"]
    ir.assert_structural_equal(lowered, fused)
    with passes.PassContext([], **OPTIONS):
        physical = testing.lower_sync_schedule(staged, complete_invocation=True)
    receipt = next(
        row
        for row in physical["physical_cases"][0]["allocation_attempts"]
        if row["status"] == "regional_reader_boundary"
        and row["direction"] == (ir.PipeType.V, ir.PipeType.MTE2)
    )
    allocated = int(receipt["reason"].split()[-1])
    for repeats, enabled in [(0, True), (1, True), (2, True), (3, True), (6, True), (6, False)]:
        actual = replay(original, fused, {3: repeats, 4: enabled, 5: False})
        expected = []
        cursor = 2
        for outer in range(repeats):
            reads = ()
            for visit in range(outer):
                if enabled and visit % 2 == 0:
                    reads = (cursor, cursor + 1)
                    cursor += 2
                cursor += 2  # One issue on the selected arm and one outside it.
            if reads:
                for read in reads:
                    assert (("payload", read, "C"), ("payload", cursor, "I")) in actual.order
                disjoint_reader = actual.payloads[cursor - 1]
                assert disjoint_reader[2]
                assert not (disjoint_reader[2] & actual.payloads[cursor][3])
                assert (("payload", cursor - 1, "C"), ("payload", cursor, "I")) not in actual.order
                expected.extend(
                    [(opname("system.set_flag"), reads[-1] + 1), (opname("system.wait_flag"), cursor)]
                )
            cursor += 1
        assert [
            (op, cut)
            for op, src, dst, flag, cut in actual.flag_cuts
            if (src, dst, flag) == (int(ir.PipeType.V), int(ir.PipeType.MTE2), allocated)
        ] == expected
        assert len(actual.payloads) == cursor

    class DropSelectedWait(ir.IRMutator):
        def visit_eval_stmt(self, op):
            call = op.expr
            if isinstance(call, ir.Call) and call.op.name == opname("system.wait_flag"):
                kw = call.kwargs
                if (kw["src_pipe"], kw["dst_pipe"], kw["event_id"]) == (
                    int(ir.PipeType.V),
                    int(ir.PipeType.MTE2),
                    allocated,
                ):
                    return ir.SeqStmts([], op.span)
            return super().visit_eval_stmt(op)

    mutant = DropSelectedWait().visit_function(fused)
    hazard = FlagCuts(mutant, {3: 2, 4: True, 5: False})
    hazard.execute(mutant.body, dict(hazard.env))
    # The second outer visit produced two reads of x. The overwrite can now
    # issue before those reads finish, even before checking consuming reuse.
    assert (("payload", 4, "C"), ("payload", 7, "I")) not in closure(hazard.vertices, hazard.edges)
    with pytest.raises(AssertionError, match="outstanding flags"):
        FlagCuts(mutant, {3: 2, 4: True, 5: False}).run()
    with pytest.raises(AssertionError, match="publication overwrites an unconsumed flag"):
        FlagCuts(mutant, {3: 6, 4: True, 5: False}).run()

    class WaitOnBypass(ir.IRMutator):
        def visit_if_stmt(self, op):
            then_body = op.then_body.stmts.stmts
            first = then_body[0].expr if then_body and isinstance(then_body[0], ir.EvalStmt) else None
            if isinstance(first, ir.Call) and first.op.name == opname("system.wait_flag"):
                kw = first.kwargs
                if (kw["src_pipe"], kw["dst_pipe"], kw["event_id"]) == (
                    int(ir.PipeType.V),
                    int(ir.PipeType.MTE2),
                    allocated,
                ):
                    return ir.IfStmt(
                        ir.Not(op.condition, ir.DataType.BOOL, op.span),
                        op.then_body,
                        op.else_body,
                        op.return_vars,
                        op.span,
                    )
            return super().visit_if_stmt(op)

    wrong_arm = WaitOnBypass().visit_function(fused)
    with pytest.raises(AssertionError, match="wait without a matching publication"):
        FlagCuts(wrong_arm, {3: 1, 4: True, 5: False}).run()


def _mixed_reader_program(original, *, tensor_indices=(2, 3, 4)):
    """Use the same placed reader and writer cuts with an authored peer ABI."""
    placed = _lower(_event_boundary_mixed_program(1))
    vec = placed.get_function("vec")
    span = vec.span
    roots = {
        old: new
        for old, new in zip(
            original.params[: len(tensor_indices)], (vec.params[i] for i in tensor_indices), strict=True
        )
    }

    class BindRoots(ir.IRMutator):
        def visit_var(self, op):
            return roots.get(op, op)

    class ForwardScalars(ir.IRMutator):
        def __init__(self, controls):
            super().__init__()
            self.controls = controls

        def visit_call(self, op):
            if isinstance(op.op, ir.GlobalVar) and op.op.name in ("unit", "vec", "cube"):
                return ir.Call(op.op, [*op.args, *self.controls], op.type, op.span)
            return super().visit_call(op)

    owners = []
    for owner in placed.functions.values():
        controls = [
            ir.Var(parameter.name_hint, parameter.type, owner.span)
            for parameter in original.params[len(tensor_indices) :]
        ]
        if owner.name == "vec":
            controls = original.params[len(tensor_indices) :]
            authored = [
                site
                for site in owner.body.stmts
                if isinstance(site, ir.EvalStmt)
                and site.expr.op.name in (opname("system.set_ffts"), opname("system.sync_wait"))
            ]
            body = ir.SeqStmts(
                [
                    *authored,
                    *(BindRoots().visit_stmt(s) for s in original.body.stmts[:-1]),
                    owner.body.stmts[-1],
                ],
                span,
            )
        else:
            body = ForwardScalars(controls).visit_stmt(owner.body)
        owners.append(
            ir.Function(
                owner.name,
                [*zip(owner.params, owner.param_directions, strict=True), *controls],
                owner.return_types,
                body,
                owner.span,
                owner.func_type,
                owner.level,
                owner.role,
                owner.attrs,
                owner.requires_runtime_binding,
                owner.ir_stage,
            )
        )
    return ir.Program(owners, placed.name, placed.span)


def test_peer_and_ordinary_select_the_same_nested_reader_prefix():
    original = family(incoming_arm=False, two_readers=True)
    _, _, ordinary, _ = compile_family(original)
    peer = _mixed_reader_program(original)
    vec = peer.get_function("vec")
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO, **OPTIONS):
        owned = passes.realize_sync()(peer)
    result = owned.get_function("vec")
    assert result.attrs["autosync_realization_order"] == "regional_last_reader", result.attrs
    assert result.attrs["autosync_whole_module"]
    assert owned.get_function("cube").attrs["autosync_whole_module"]

    def payload_frontier(trace):
        return {(a, b) for a, b in trace.order if a[0] == b[0] == "payload"}

    for repeats, enabled in [(0, True), (1, True), (2, True), (3, True), (6, True), (6, False)]:
        standalone = replay(original, ordinary, {3: repeats, 4: enabled, 5: False})
        peer_trace = replay(vec, result, {5: repeats, 6: enabled, 7: False})
        assert payload_frontier(standalone) == payload_frontier(peer_trace)
        assert [cut for _, cut in peer_trace.authored] == [0, 0]
        if repeats > 2 and enabled:
            assert standalone.reuses and peer_trace.reuses


@pytest.mark.parametrize("outer_cut", range(4))
def test_disjoint_fourth_payload_leaves_the_same_reader_capture_in_both_entrypoints(outer_cut):
    original = family(extra_outer_at=outer_cut)
    staged, lowered, ordinary, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "regional last reader", report["attempts"]
    assert staged.attrs["autosync_regional_reader_boundary"]
    ir.assert_structural_equal(lowered, ordinary)
    peer = _mixed_reader_program(original)
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO, **OPTIONS):
        owned = passes.realize_sync()(peer)
    mixed = owned.get_function("vec")
    assert mixed.attrs["autosync_realization_order"] == "regional_last_reader", mixed.attrs

    for repeats, enabled, incoming in [
        (0, True, True),
        (1, True, True),
        (2, True, False),
        (5, False, True),
        (6, True, True),
    ]:
        left = replay(original, ordinary, {3: repeats, 4: enabled, 5: incoming})
        right = replay(peer.get_function("vec"), mixed, {5: repeats, 6: enabled, 7: incoming})
        assert {(a, b) for a, b in left.order if a[0] == b[0] == "payload"} == {
            (a, b) for a, b in right.order if a[0] == b[0] == "payload"
        }
        assert [cut for _, cut in right.authored] == [0, 0]


@pytest.mark.parametrize("scoped_tail", ["disjoint", "alias"])
def test_finite_two_pipe_tail_composes_at_the_real_parent_cut(scoped_tail):
    original = family(incoming_arm=False, scoped_tail=scoped_tail)
    staged, _, ordinary, _ = compile_family(original)
    peer = _mixed_reader_program(original)
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO, **OPTIONS):
        owned = passes.realize_sync()(peer)
    mixed = owned.get_function("vec")
    assert ordinary.attrs["pypto_autosync"]
    assert mixed.attrs["autosync_whole_module"]
    selected = scoped_tail == "disjoint"
    assert bool(staged.attrs.get("autosync_regional_reader_boundary")) == selected
    assert (mixed.attrs["autosync_realization_order"] == "regional_last_reader") == selected

    def local_payloads(trace):
        return [
            (name[0], pipe, {b for b in reads if b[0] != "gm"}, {b for b in writes if b[0] != "gm"})
            for name, pipe, reads, writes in trace.payloads
        ]

    for repeats, enabled in [(0, True), (1, True), (2, True), (5, False), (6, True)]:
        left = replay(original, ordinary, {3: repeats, 4: enabled, 5: False})
        right = replay(peer.get_function("vec"), mixed, {5: repeats, 6: enabled, 7: False})
        assert local_payloads(left) == local_payloads(right)
        assert [cut for _, cut in right.authored] == [0, 0]
        if repeats >= 2:
            assert {pipe for _, pipe, _, _ in left.payloads} >= {ir.PipeType.V, ir.PipeType.MTE3}
        if repeats > 2 and enabled and selected:
            assert left.reuses and right.reuses

    if selected:
        with passes.PassContext([], **OPTIONS):
            physical = testing.lower_sync_schedule(staged, complete_invocation=True)
        receipt = next(
            row
            for row in physical["physical_cases"][0]["allocation_attempts"]
            if row["status"] == "regional_reader_boundary"
            and row["direction"] == (ir.PipeType.V, ir.PipeType.MTE2)
        )
        allocated = int(receipt["reason"].split()[-1])
        direction = int(ir.PipeType.V), int(ir.PipeType.MTE2), allocated

        class DropParentWait(ir.IRMutator):
            def visit_eval_stmt(self, op):
                call = op.expr
                if isinstance(call, ir.Call) and call.op.name == opname("system.wait_flag"):
                    if tuple(call.kwargs[key] for key in ("src_pipe", "dst_pipe", "event_id")) == direction:
                        return ir.SeqStmts([], op.span)
                return super().visit_eval_stmt(op)

        mutant = DropParentWait().visit_function(ordinary)
        parameters = {3: 2, 4: True, 5: False}
        positive = replay(original, ordinary, parameters)
        overwrite = len(positive.payloads) - 1
        readers = [
            index
            for index, (_, pipe, reads, _) in enumerate(positive.payloads[:overwrite])
            if pipe == ir.PipeType.V and reads & positive.payloads[overwrite][3]
        ]
        assert readers
        hazard = FlagCuts(mutant, parameters)
        hazard.execute(mutant.body, dict(hazard.env))
        assert (("payload", readers[-1], "C"), ("payload", overwrite, "I")) not in closure(
            hazard.vertices, hazard.edges
        )
        with pytest.raises(AssertionError, match="outstanding flags"):
            FlagCuts(mutant, parameters).run()
        with pytest.raises(AssertionError, match="publication overwrites an unconsumed flag"):
            FlagCuts(mutant, {3: 6, 4: True, 5: False}).run()


def test_fourth_payload_reading_the_slot_keeps_its_required_completion():
    original = family(extra_outer_at=2, extra_reads_slot=True)
    staged, _, ordinary, report = compile_family(original)
    assert "autosync_regional_reader_boundary" not in staged.attrs
    assert all(row["candidate"] != "regional last reader" for row in report["attempts"])
    peer = _mixed_reader_program(original)
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO, **OPTIONS):
        owned = passes.realize_sync()(peer)
    mixed = owned.get_function("vec")
    assert mixed.attrs["autosync_realization_order"] != "regional_last_reader"
    traces = (
        replay(original, ordinary, {3: 2, 4: True, 5: False}),
        replay(peer.get_function("vec"), mixed, {5: 2, 6: True, 7: False}),
    )
    for trace in traces:
        overwrite = len(trace.payloads) - 1
        assert trace.payloads[overwrite - 1][2] & trace.payloads[overwrite][3]
        assert (("payload", overwrite - 1, "C"), ("payload", overwrite, "I")) in trace.order


@pytest.mark.parametrize("conditional_reader", ["overlap", "disjoint"])
def test_taken_reader_joins_with_an_optional_second_read(conditional_reader):
    original = family(incoming_arm=False, two_readers=True, conditional_reader=conditional_reader)
    staged, lowered, ordinary, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "regional last reader", report["attempts"]
    assert staged.attrs["autosync_regional_reader_boundary"]
    ir.assert_structural_equal(lowered, ordinary)
    peer = _mixed_reader_program(original)
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO, **OPTIONS):
        owned = passes.realize_sync()(peer)
    mixed = owned.get_function("vec")
    assert mixed.attrs["autosync_realization_order"] == "regional_last_reader", mixed.attrs
    for repeats, enabled, incoming in [
        (0, True, True),
        (1, True, True),
        (2, True, False),
        (3, True, True),
        (6, True, True),
        (6, False, False),
    ]:
        trace = replay(original, ordinary, {3: repeats, 4: enabled, 5: incoming})
        other = replay(peer.get_function("vec"), mixed, {5: repeats, 6: enabled, 7: incoming})
        assert {(a, b) for a, b in trace.order if a[0] == b[0] == "payload"} == {
            (a, b) for a, b in other.order if a[0] == b[0] == "payload"
        }
        for a, b in combinations(range(len(trace.payloads)), 2):
            _, apipe, reads, writes = trace.payloads[a]
            _, bpipe, _, overwritten = trace.payloads[b]
            if (apipe, bpipe) == (ir.PipeType.V, ir.PipeType.MTE2) and reads and overwritten:
                if reads.isdisjoint(overwritten) and writes.isdisjoint(overwritten):
                    # The last independent issue before the overwrite stays
                    # outside the prefix, even on a path taking the extra arm.
                    if a + 1 == b:
                        assert (("payload", a, "C"), ("payload", b, "I")) not in trace.order


@pytest.mark.parametrize("reason", ["alias", "unsupported", "gm_conflict"])
def test_unproved_reader_boundary_keeps_conservative_prefix_and_byte_order(reason):
    original = family(**{reason: True})
    staged, _, fused, report = compile_family(original)
    assert "autosync_regional_reader_boundary" not in staged.attrs
    assert all(attempt["candidate"] != "regional last reader" for attempt in report["attempts"])
    assert fused.attrs["pypto_autosync"]
    outcome = replay(original, fused, {3: 5, 4: True, 5: True})
    # On the last visit the trailing payload is a true storage hazard in the
    # alias and GM variants, and the coarse prefix includes it in all cases.
    assert (
        ("payload", len(outcome.payloads) - 2, "C"),
        ("payload", len(outcome.payloads) - 1, "I"),
    ) in outcome.order


def test_archived_reader_capture_binds_the_supplied_protocol_and_refuses_event_scarcity():
    original = family()
    program = ir.Program([original], "ScarceReaderBoundary", original.span)
    with passes.PassContext([], **OPTIONS):
        logical = passes.insert_sync()(program)
        owner = logical.get_function(original.name)
        assert owner.attrs["autosync_regional_reader_boundary"]
        report = testing.audit_ordinary_sync(program, original.name, eligible_ids=[])
        assert report["function"] is not None
        ir.assert_structural_equal(owner, report["function"])
        with pytest.raises(ValueError, match="No eligible directional event ID for the regional reader"):
            testing.lower_sync_schedule(owner, eligible_ids=[])
        reservation = [(ir.PipeType.V, ir.PipeType.MTE2, 0)]
        with pytest.raises(ValueError, match="No eligible directional event ID for the regional reader"):
            testing.lower_sync_schedule(owner, eligible_ids=[0], native_reserved_ids=reservation)
        rerouted = testing.lower_sync_schedule(owner, native_reserved_ids=reservation)
        reserved = [
            row
            for row in rerouted["physical_cases"][0]["allocation_attempts"]
            if row["status"] == "regional_reader_boundary"
            and row["direction"] == (ir.PipeType.V, ir.PipeType.MTE2)
        ]
        assert reserved and all(row["reason"] == "Directional ID 1" for row in reserved)
        failed = testing.audit_ordinary_sync(program, original.name, bind_physical=True, eligible_ids=[])
        boundary = next(row for row in failed["attempts"] if row["candidate"] == "regional last reader")
        assert boundary["stage"] == "physical binding"
        assert boundary["logical"] is not None
        ir.assert_structural_equal(owner, boundary["logical"])

        class ReplaceGuard(ir.IRMutator):
            def __init__(self, invariant):
                super().__init__()
                self.invariant = invariant

            def visit_if_stmt(self, op):
                if isinstance(op.condition, ir.And):
                    # The original reader and its capture share this branch.
                    # The edited payload program therefore changes as well.
                    original_iv = op.condition.right.left.left
                    condition = (
                        ir.ConstBool(True, op.span)
                        if self.invariant
                        else ir.Lt(
                            original_iv, ir.ConstInt(2, ir.DataType.INDEX, op.span), ir.DataType.BOOL, op.span
                        )
                    )
                    return ir.IfStmt(condition, op.then_body, op.else_body, op.return_vars, op.span)
                return super().visit_if_stmt(op)

        archived = ir.deserialize(ir.serialize(owner))
        invariant = ReplaceGuard(True).visit_function(archived)
        updated = ir.Program([invariant], program.name, program.span)
        realized = passes.lower_sync()(updated).get_function(original.name)
        for trips in (0, 1, 5):
            replay(ReplaceGuard(True).visit_function(original), realized, {3: trips, 4: False, 5: True})

        # A runtime-length loop with an arbitrary visit predicate still
        # needs an activation certificate from the stored token recipe.
        edited = ReplaceGuard(False).visit_function(archived)
        edited_program = ir.Program([edited], program.name, program.span)
        with pytest.raises(
            ValueError, match="Regional reader tokens do not prove matched conditional capture"
        ):
            passes.lower_sync()(edited_program)


def test_regional_reader_transport_can_close_its_own_lifetime():
    original = family(incoming_arm=False)
    owner, _, _, _ = compile_family(original)

    class ReverseAcquires(ir.IRVisitor):
        tokens = set()

        def visit_eval_stmt(self, op):
            if (
                isinstance(op.expr, ir.Call)
                and op.expr.op.name == opname("sync.wait")
                and op.expr.kwargs["dst_pipe"] == int(ir.PipeType.V)
                and op.expr.args[0].type.pipe == ir.PipeType.MTE2
            ):
                self.tokens.add(op.expr.args[0].name_hint)

    discover = ReverseAcquires()
    discover.visit_function(owner)
    assert discover.tokens

    class WithoutReverseAcquire(ir.IRMutator):
        def visit_assign_stmt(self, op):
            if op.var.name_hint in discover.tokens:
                return ir.SeqStmts([], op.span)
            return super().visit_assign_stmt(op)

        def visit_eval_stmt(self, op):
            if (
                isinstance(op.expr, ir.Call)
                and op.expr.op.name == opname("sync.wait")
                and op.expr.args[0].name_hint in discover.tokens
            ):
                return ir.SeqStmts([], op.span)
            return super().visit_eval_stmt(op)

    # Intentional user supplying only the forward dependency. LowerSync must
    # close its flags even without a reverse payload order to prove reuse.
    edited = WithoutReverseAcquire().visit_function(owner)
    with passes.PassContext([], **OPTIONS):
        bound = testing.lower_sync_schedule(edited)["physical_cases"][0]
    assert {
        row["direction"]
        for row in bound["allocation_attempts"]
        if row["status"] == "regional_reader_boundary"
    } == {(ir.PipeType.V, ir.PipeType.MTE2), (ir.PipeType.MTE2, ir.PipeType.V)}
    commands = FlagCuts(bound["function"], {3: 6, 4: True, 5: False})
    commands.run()
    assert commands.reuses


@pytest.mark.ptoas_compile
def test_regional_reader_selected_witness_compiles_with_ptoas(tmp_path):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS compiler is unavailable")
    original = family()
    _, _, selected, report = compile_family(original)
    assert report["attempts"][-1]["candidate"] == "regional last reader"
    program = ir.Program([selected], "ReaderTranslation", selected.span)
    pto = codegen.PTOCodegen().generate(program)
    assert 'pto.set_flag["PIPE_V", "PIPE_MTE2",' in pto
    assert 'pto.wait_flag["PIPE_V", "PIPE_MTE2",' in pto
    source, target = tmp_path / "reader.pto", tmp_path / "reader.cpp"
    source.write_text(pto)
    _run_ptoas(str(source), str(target), ["--pto-level=level3", "--pto-arch=a2"])
    translated = target.read_text()
    assert "set_flag(PIPE_V, PIPE_MTE2," in translated
    assert "wait_flag(PIPE_V, PIPE_MTE2," in translated


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
