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
from .test_conservative_sync_storage import fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")

OPTIONS = dict(enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True)


def family(*, incoming_arm=True, alias=False, unsupported=False, gm_conflict=False, sibling=False):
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
        return ir.ForStmt(
            iv, zero, stop, one, [], ir.SeqStmts([*statements, ir.YieldStmt([], span)], span), [], span
        )

    def when(condition, statement):
        return ir.IfStmt(condition, ir.SeqStmts([statement], span), None, [], span)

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
    child = loop(inner, outer, [when(ir.And(enabled, activation, boolean, span), last), tail])
    overwrite = payload("buffer.load", list(load_x.expr.args))
    body = [*definitions, load_x]
    if gm_conflict:
        body.append(load_y)
    body.append(loop(outer, repeat, [*([when(incoming, first)] if incoming_arm else []), child, overwrite]))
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
    def __init__(self, function, parameters):
        super().__init__(function, parameters, range(8))
        self.flag_cuts = []

    def physical(self, call):
        if call.op.name in (opname("system.set_flag"), opname("system.wait_flag")):
            kwargs = call.kwargs
            self.flag_cuts.append(
                (call.op.name, kwargs["src_pipe"], kwargs["dst_pipe"], kwargs["event_id"], len(self.payloads))
            )
        super().physical(call)


def replay(original, physical, parameters):
    baseline = ClosedCommands(original, parameters, range(8))
    baseline.run()
    result = FlagCuts(physical, parameters)
    order = result.run()
    assert baseline.payloads == result.payloads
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
        failed = testing.audit_ordinary_sync(program, original.name, bind_physical=True, eligible_ids=[])
        boundary = next(row for row in failed["attempts"] if row["candidate"] == "regional last reader")
        assert boundary["stage"] == "physical binding"
        assert boundary["logical"] is not None
        ir.assert_structural_equal(owner, boundary["logical"])

        class ReplaceGuard(ir.IRMutator):
            def visit_if_stmt(self, op):
                if isinstance(op.condition, ir.And):
                    return ir.IfStmt(
                        ir.ConstBool(True, op.span), op.then_body, op.else_body, op.return_vars, op.span
                    )
                return super().visit_if_stmt(op)

        edited = ReplaceGuard().visit_function(ir.deserialize(ir.serialize(owner)))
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
