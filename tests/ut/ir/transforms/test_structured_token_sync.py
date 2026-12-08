# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent original-frame checks for canonical structured token transport."""

import pytest
from pypto import codegen, ir, passes, testing
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.ir.op import sync

from .sync_matmul_cases import capture, staged_fixture
from .test_autosync_switch import clone
from .test_token_sync_lowering import _apply, _check_actual_tokens
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


@pytest.mark.parametrize("count", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("visits", [1, 2, 3])
def test_original_loop_frames_and_resets(count, visits):
    original = staged_fixture(count, visits=visits)
    logical = _apply(passes.insert_sync, original)
    physical = _apply(passes.lower_sync, logical)
    _check_actual_tokens(original, logical, physical)


@pytest.mark.parametrize("start,step", [(0, 2), (5, 3), (3, 1)])
def test_original_nonunit_loop_coordinates(start, step):
    original = staged_fixture(3, visits=2, start=start, step=step)
    logical = _apply(passes.insert_sync, original)
    physical = _apply(passes.lower_sync, logical)
    _check_actual_tokens(original, logical, physical)


@pytest.mark.parametrize(
    "count,start,step",
    [(0, 5, 3), (1, 5, 3), (3, 0, 1), (3, 5, 3)],
)
def test_structured_lower_sync_after_simplify(count, start, step):
    original = staged_fixture(count, visits=2, start=start, step=step)
    logical = _apply(passes.optimize_sync, _apply(passes.insert_sync, original))
    simplified = _apply(passes.simplify, logical)
    reference = _apply(passes.lower_sync, logical)
    emitted = _apply(passes.lower_sync, simplified)
    expected_order, expected_required, _ = _check_actual_tokens(original, logical, reference)
    actual_order, actual_required, _ = _check_actual_tokens(original, logical, emitted)
    assert actual_order == expected_order and actual_required == expected_required


def _wait_statement(stmt):
    if isinstance(stmt, ir.SeqStmts):
        return bool(stmt.stmts) and all(_wait_statement(child) for child in stmt.stmts)
    return (
        isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call) and stmt.expr.op.name == "sync.wait"
    )


@pytest.mark.parametrize("comparison", ["inclusive", "not_first", "too_late", "hole"])
def test_structured_guards_use_exact_reachable_coordinates(comparison):
    original = staged_fixture(3, visits=2, start=5, step=3)
    logical = _apply(passes.insert_sync, original)
    index, bool_type = ir.DataType.INDEX, ir.DataType.BOOL

    class RewriteGuard(ir.IRMutator):
        changed = False

        def visit_if_stmt(self, op):
            if not _wait_statement(op.then_body.stmts):
                return super().visit_if_stmt(op)
            cond = op.condition
            if isinstance(cond, ir.Gt):
                iv, threshold = cond.left, cond.right
                if comparison == "inclusive":
                    cond = ir.Le(ir.ConstInt(threshold.value + 1, index, op.span), iv, bool_type, op.span)
                elif comparison == "not_first":
                    cond = ir.Ne(threshold, iv, bool_type, op.span)
                elif comparison == "too_late":
                    cond = ir.Ge(iv, ir.ConstInt(threshold.value + 4, index, op.span), bool_type, op.span)
                else:
                    cond = ir.Ne(iv, ir.ConstInt(threshold.value + 3, index, op.span), bool_type, op.span)
                self.changed = True
            elif isinstance(cond, ir.Eq):
                cond = ir.Eq(cond.right, cond.left, bool_type, op.span)
            return ir.IfStmt(cond, op.then_body, op.else_body, op.return_vars, op.span)

    rewrite = RewriteGuard()
    edited = rewrite.visit_function(logical)
    assert rewrite.changed
    if comparison in ("too_late", "hole"):
        with pytest.raises(ValueError, match="Unsupported token (activation|guard)"):
            _apply(passes.lower_sync, edited)
    else:
        emitted = _apply(passes.lower_sync, edited)
        _check_actual_tokens(original, logical, emitted)


@pytest.mark.parametrize(("start", "comparison", "threshold"), [(5, ir.Gt, -(2**63)), (0, ir.Le, 2**63 - 1)])
def test_structured_guard_handles_signed_extremes(start, comparison, threshold):
    original = staged_fixture(3, visits=2, start=start)
    logical = _apply(passes.insert_sync, original)

    class MakeFullDomainExplicit(ir.IRMutator):
        changed = False

        def visit_for_stmt(self, op):
            body = list(op.body.stmts.stmts)
            if not self.changed:
                for pos, stmt in enumerate(body):
                    if _wait_statement(stmt):
                        literal = ir.ConstInt(threshold, ir.DataType.INDEX, stmt.span)
                        cond = comparison(op.loop_var, literal, ir.DataType.BOOL, stmt.span)
                        body[pos] = ir.IfStmt(
                            cond,
                            ir.ControlFlowBody([stmt], [], stmt.span),
                            ir.ControlFlowBody(stmt.span),
                            [],
                            stmt.span,
                        )
                        self.changed = True
                        break
            return ir.ForStmt(
                op.loop_var,
                op.start,
                op.stop,
                op.step,
                op.iter_args,
                op.body.with_stmts(body),
                op.return_vars,
                op.span,
                op.kind,
                op.attrs,
                op.hardware_loop_policy,
            )

    rewrite = MakeFullDomainExplicit()
    edited = rewrite.visit_function(logical)
    assert rewrite.changed
    emitted = _apply(passes.lower_sync, edited)
    _check_actual_tokens(original, logical, emitted)


@pytest.mark.parametrize("placement", ["before_record", "after_wait"])
@pytest.mark.parametrize("definition", ["pure", "gm_read"])
def test_structured_token_cuts_only_cross_pure_scalar_definitions(placement, definition):
    original = staged_fixture(3, visits=2)
    logical = _apply(passes.insert_sync, original)
    span = logical.span
    index = ir.DataType.INDEX

    class AddDefinition(ir.IRMutator):
        changed = False

        def visit_for_stmt(self, op):
            if self.changed:
                return op
            body = list(op.body.stmts.stmts)
            for pos, stmt in enumerate(body):
                is_record = (
                    isinstance(stmt, ir.AssignStmt)
                    and isinstance(stmt.value, ir.Call)
                    and stmt.value.op.name == "sync.record"
                )
                before_record = placement == "before_record" and is_record
                after_wait = placement == "after_wait" and _wait_statement(stmt)
                if before_record or after_wait:
                    if definition == "pure":
                        expr = ir.Add(op.loop_var, ir.ConstInt(1, index, span), index, span)
                    else:
                        src = original.params[0]
                        coordinate = ir.MakeTuple([ir.ConstInt(0, index, span)] * 2, span)
                        expr = ir.Call(
                            ir.get_op("buffer.gm_read"),
                            [src, coordinate],
                            ir.ScalarType(ir.DataType.FP32),
                            span,
                        )
                    scalar = ir.Var("scalar_at_token_cut", expr.type, span)
                    at = pos + (placement == "after_wait")
                    body.insert(at, ir.AssignStmt(scalar, expr, span))
                    self.changed = True
                    break
            return ir.ForStmt(
                op.loop_var,
                op.start,
                op.stop,
                op.step,
                op.iter_args,
                op.body.with_stmts(body),
                op.return_vars,
                op.span,
                op.kind,
                op.attrs,
                op.hardware_loop_policy,
            )

    rewrite = AddDefinition()
    edited = rewrite.visit_function(logical)
    assert rewrite.changed
    if definition == "gm_read":
        with pytest.raises(ValueError, match="scalar|Scalar|direct payload"):
            _apply(passes.lower_sync, edited)
    else:
        emitted = _apply(passes.lower_sync, edited)
        assert "scalar_at_token_cut" in ir.python_print(emitted, format=False)
        _check_actual_tokens(original, logical, emitted)


def test_structured_capture_keeps_the_same_record_across_a_scalar_definition():
    original = staged_fixture(3, start=5, step=3)
    logical = _apply(passes.insert_sync, original)
    statements = list(logical.body.stmts)
    pos = next(i for i, stmt in enumerate(statements) if isinstance(stmt, ir.ForStmt))
    loop, wait = statements[pos : pos + 2]
    previous_result = wait.expr.args[0]
    slot = next(i for i, value in enumerate(loop.return_vars) if value.same_as(previous_result))
    body = list(loop.body.stmts.stmts)
    yielded = loop.body.yield_values
    captured = yielded[slot]
    span = loop.span
    initial = ir.Var("capture_initial", captured.type, span)
    previous = ir.IterArg("capture_previous", captured.type, initial, span)
    selected = ir.Var("capture_selected", captured.type, span)
    result = ir.Var("capture_result", captured.type, span)
    value = ir.Add(loop.loop_var, ir.ConstInt(1, ir.DataType.INDEX, span), ir.DataType.INDEX, span)
    addition = ir.AssignStmt(ir.Var("scalar_before_capture_record", value.type, span), value, span)
    producer = next(
        i for i, stmt in enumerate(body) if isinstance(stmt, ir.AssignStmt) and stmt.var.same_as(captured)
    )
    body.insert(producer, addition)
    # Coordinate 11 is the original final visit. The reversed inclusive
    # comparison selects that visit on the original {5, 8, 11} lattice.
    phase = ir.Le(ir.ConstInt(10, ir.DataType.INDEX, span), loop.loop_var, ir.DataType.BOOL, span)
    capture = ir.IfStmt(
        phase,
        ir.ControlFlowBody([], [captured], span),
        ir.ControlFlowBody([], [previous], span),
        [selected],
        span,
    )
    body.append(capture)
    statements[pos : pos + 2] = [
        ir.AssignStmt(initial, sync.completed(captured.type.pipe), span),
        ir.ForStmt(
            loop.loop_var,
            loop.start,
            loop.stop,
            loop.step,
            [*loop.iter_args, previous],
            ir.ControlFlowBody(body, [*yielded, selected], span),
            [*loop.return_vars, result],
            span,
        ),
        ir.EvalStmt(sync.wait(result, ir.PipeType.FIX), span),
    ]
    edited = clone(logical, body=ir.SeqStmts(statements, span))
    physical = _apply(passes.lower_sync, edited)
    assert "scalar_before_capture_record" in ir.python_print(physical, format=False)
    _check_actual_tokens(original, logical, physical)


@pytest.mark.parametrize("gap", ["source_wait", "destination_wait", "different_producer"])
def test_structured_scalar_pipe_cuts_reject_intervening_evaluation(gap):
    base = vec_fixture()
    span = base.span
    index = ir.DataType.INDEX
    zero, one, three = (ir.ConstInt(number, index, span) for number in (0, 1, 3))
    iv = ir.Var("scalar_pipe_visit", one.type, span)
    original = list(base.body.stmts)
    src, dst = (original[pos].var for pos in (0, 2))
    scalar, vector, dma = ir.PipeType.S, ir.PipeType.V, ir.PipeType.MTE2

    def payload(name, args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), span), span)

    compute = payload("buffer.abs", [src, dst])
    load = original[3]
    token = ir.Var("dma_pipe_token", ir.SyncTokenType(dma), span)
    record = ir.AssignStmt(token, sync.record(dma), span)
    wait = ir.EvalStmt(sync.wait(token, vector), span)
    value = ir.Add(iv, one, index, span)
    addition = ir.AssignStmt(ir.Var("scalar_pipe_addition", one.type, span), value, span)

    def program(window):
        loop = ir.ForStmt(iv, zero, three, one, [], ir.ControlFlowBody([*window], [], span), [], span)
        return clone(base, body=ir.SeqStmts([*original[:3], loop, *original[7:]], span))

    original_window = [load, record, wait, compute]
    assert _apply(passes.lower_sync, program(original_window)).attrs["pypto_autosync"]
    if gap == "different_producer":
        # An intervening V payload cannot become the source of an MTE2 record.
        window = [load, compute, record, wait, payload("buffer.abs", [src, dst])]
        message = "Record pipe differs from its direct payload"
    elif gap == "source_wait":
        # Completed S tokens exercise the source-side gate without adding an
        # S payload to the supported structured import subset.
        already_complete = ir.Var("scalar_pipe_token", ir.SyncTokenType(scalar), span)
        completed = ir.AssignStmt(already_complete, sync.completed(scalar), span)
        wait_scalar_source = ir.EvalStmt(sync.wait(already_complete, vector), span)
        next_compute = payload("buffer.abs", [src, dst])
        adjacent = [*original_window, completed, wait_scalar_source, next_compute]
        assert _apply(passes.lower_sync, program(adjacent)).attrs["pypto_autosync"]
        window = [*original_window, completed, wait_scalar_source, addition, next_compute]
        message = "Scalar operation separates"
    else:
        # The scalar definition cannot hide a pending wait on S, even though
        # the later V payload would independently fail the destination check.
        wait_scalar_destination = ir.EvalStmt(sync.wait(token, scalar), span)
        window = [load, record, wait_scalar_destination, addition, compute]
        message = "Scalar operation separates"
    with pytest.raises(ValueError, match=message):
        _apply(passes.lower_sync, program(window))


def test_split_k_uses_standalone_token_program():
    original = capture("ddr_split_k")
    logical = _apply(passes.insert_sync, original)
    logical = _apply(passes.optimize_sync, logical)
    physical = _apply(passes.lower_sync, logical)
    _check_actual_tokens(original, logical, physical)
    text = str(physical)
    assert text.count("system.set_flag") == 13
    assert text.count("system.wait_flag") == 13
    assert sum(1 for line in text.splitlines() if line.lstrip().startswith("if ")) == 7
    assert (
        "if c__tile_t1_l0_ko_sync_boundary_1 < 64:\n            pl.system.wait_flag(src_pipe=pl.PipeType.FIX"
        not in text
    )


def test_structured_serialization_without_sidecar(tmp_path):
    original = staged_fixture(3, visits=2)
    logical = _apply(passes.insert_sync, original)
    path = tmp_path / "loop-tokens.msgpack"
    ir.serialize_to_file(logical, str(path))
    restored = ir.deserialize_from_file(str(path))
    assert isinstance(restored, ir.Function)
    physical = _apply(passes.lower_sync, restored)
    _check_actual_tokens(original, restored, physical)


def _guarded_plan_fixture(count=3, *, store=True):
    class UnconditionalMatmul(ir.IRMutator):
        def visit_if_stmt(self, stmt):
            return stmt.then_body.stmts

    flat = UnconditionalMatmul().visit_function(staged_fixture(count, stages=1))
    span = flat.span
    index = ir.DataType.INDEX
    iv = ir.Var("outer_visit", ir.ScalarType(index), span)
    assert isinstance(flat.body, ir.SeqStmts)
    inner = next(stmt for stmt in flat.body.stmts if isinstance(stmt, ir.ForStmt))
    body = ir.SeqStmts([inner], span)
    one_visit = ir.ForStmt(
        iv,
        ir.ConstInt(0, index, span),
        ir.ConstInt(1, index, span),
        ir.ConstInt(1, index, span),
        [],
        ir.ControlFlowBody([body], [], span),
        [],
        span,
    )
    statements = [one_visit if stmt.same_as(inner) else stmt for stmt in flat.body.stmts]
    if not store:
        statements = [
            stmt
            for stmt in statements
            if not isinstance(stmt, ir.EvalStmt) or stmt.expr.op.name != "buffer.store"
        ]
    original = clone(flat, body=ir.SeqStmts(statements, span))
    logical = _apply(passes.insert_sync, original)
    return original, logical


def test_nested_structured_guards_accept_swapped_original_iv():
    original, logical = _guarded_plan_fixture()

    class SwapComparisons(ir.IRMutator):
        changed = False

        def visit_if_stmt(self, op):
            result = super().visit_if_stmt(op)
            guard = result.condition
            if isinstance(guard, ir.Gt):
                guard = ir.Lt(guard.right, guard.left, ir.DataType.BOOL, guard.span)
            elif isinstance(guard, ir.Eq):
                guard = ir.Eq(guard.right, guard.left, ir.DataType.BOOL, guard.span)
            else:
                return result
            self.changed = True
            return ir.IfStmt(guard, result.then_body, result.else_body, result.return_vars, result.span)

    rewrite = SwapComparisons()
    swapped = rewrite.visit_function(logical)
    assert rewrite.changed
    emitted = _apply(passes.lower_sync, swapped)
    _check_actual_tokens(original, logical, emitted)


@pytest.mark.parametrize("count", [0, 3])
def test_guarded_physical_plan_rebinds_supplied_original(tmp_path, count):
    original, logical = _guarded_plan_fixture(count)
    archive, baseline = testing.freeze_guarded_sync_plan(logical)
    archive_path = tmp_path / "guarded.msgpack"
    archive_path.write_bytes(archive)
    supplied = ir.deserialize(ir.serialize(logical))
    assert isinstance(supplied, ir.Function)
    physical = testing.emit_guarded_sync_plan(supplied, archive_path.read_bytes())
    assert physical.params[0].same_as(supplied.params[0])
    ir.assert_structural_equal(baseline, physical)
    _check_actual_tokens(original, supplied, physical)


def test_guarded_physical_plan_public_schedule_reuses_verifier():
    original, logical = _guarded_plan_fixture(store=False)
    result = testing.lower_sync_schedule(logical)
    selected = [row for row in result["schedule"]["choices"] if row["selected"]]
    reason = next(
        row["reason"] for row in selected if "Bounded guarded recipe replay verified" in row["reason"]
    )
    checked = int(reason.rsplit("(", 1)[1].split(" ", 1)[0])
    assert 0 < checked <= 5 * 4096
    _check_actual_tokens(original, logical, result["function"])


@pytest.mark.parametrize(
    "mutation",
    [
        "omit_guard",
        "omit_wait",
        "inactive_payload",
        "bool_overflow",
        "modify_author",
        "target",
        "archived_target",
    ],
)
def test_guarded_physical_plan_rejects_changed_recipe_or_original(mutation):
    _, logical = _guarded_plan_fixture()
    saved, _ = testing.freeze_guarded_sync_plan(logical)
    if mutation == "target":
        with pytest.raises(ValueError, match="Unsupported physical target 'a5'"):
            testing.emit_guarded_sync_plan(logical, saved, "a5")
        return
    archive = ir.deserialize(saved)
    assert isinstance(archive, ir.Program)
    if mutation == "archived_target":
        # Use the qualified target at entry so rebinding reaches the archive's
        # independent target check.
        owners = [
            clone(fn, attrs={**fn.attrs, "pypto.flat_sync_plan_target": "a5"})
            if fn.name == logical.name
            else fn
            for fn in archive.functions.values()
        ]
        malformed = ir.serialize(ir.Program(owners, archive.name, archive.span))
        with pytest.raises(ValueError, match="plan target differs from lowering"):
            testing.emit_guarded_sync_plan(logical, malformed, "a2a3")
        return
    recipe_name = "pypto_guarded_sync_recipes"
    name = recipe_name if mutation != "modify_author" else logical.name

    class Corrupt(ir.IRMutator):
        changed = False

        def visit_stmt(self, stmt):
            if mutation == "modify_author":
                return super().visit_stmt(stmt)
            return self.rewrite_recipe(stmt)

        def rewrite_recipe(self, stmt):
            if isinstance(stmt, ir.SeqStmts):
                return ir.SeqStmts([self.rewrite_recipe(child) for child in stmt.stmts], stmt.span)
            if isinstance(stmt, ir.IfStmt):
                if self.changed or mutation not in ("omit_guard", "inactive_payload", "bool_overflow"):
                    then_body = stmt.then_body.with_stmts([self.rewrite_recipe(stmt.then_body.stmts)])
                    else_body = stmt.else_body.with_stmts([self.rewrite_recipe(stmt.else_body.stmts)])
                    return ir.IfStmt(stmt.condition, then_body, else_body, [], stmt.span)
                self.changed = True
                if mutation == "omit_guard":
                    return stmt.then_body.stmts
                if mutation == "inactive_payload":
                    branch = ir.IfStmt(
                        ir.ConstBool(False, stmt.span),
                        ir.ControlFlowBody([ir.ReturnStmt([], stmt.span)], [], stmt.span),
                        ir.ControlFlowBody(stmt.span),
                        [],
                        stmt.span,
                    )
                    return ir.SeqStmts([branch, stmt], stmt.span)
                one = ir.ConstBool(True, stmt.span)
                condition = ir.Add(one, one, ir.DataType.BOOL, stmt.span)
                return ir.IfStmt(condition, stmt.then_body, stmt.else_body, [], stmt.span)
            if isinstance(stmt, ir.EvalStmt):
                return self.visit_eval_stmt(stmt)
            return stmt

        def visit_eval_stmt(self, stmt):
            if mutation == "omit_wait" and not self.changed and stmt.expr.op.name == "system.wait_flag":
                self.changed = True
                return ir.SeqStmts([], stmt.span)
            if mutation == "modify_author" and stmt.expr.op.name == "buffer.matmul":
                self.changed = True
                call = ir.Call(ir.get_op("buffer.matmul_acc"), stmt.expr.args, stmt.expr.type, stmt.span)
                return ir.EvalStmt(call, stmt.span)
            return stmt

    edit = Corrupt()
    owners = [edit.visit_function(fn) if fn.name == name else fn for fn in archive.functions.values()]
    assert edit.changed
    malformed = ir.serialize(ir.Program(owners, archive.name, archive.span))
    if mutation == "modify_author":
        message = "different original function"
    elif mutation in ("inactive_payload", "bool_overflow"):
        message = "Invalid guarded physical plan recipe"
    else:
        message = "fails original-cut or event replay"
    with pytest.raises(ValueError, match=message):
        testing.emit_guarded_sync_plan(logical, malformed)


def test_actual_repeated_waits_are_distinct_consuming_handoffs():
    original = staged_fixture(3, visits=2)
    logical = _apply(passes.insert_sync, original)

    class RepeatWait(ir.IRMutator):
        done = False

        def visit_eval_stmt(self, op):
            if (
                not self.done
                and isinstance(op.expr, ir.Call)
                and op.expr.op.name == ir.get_op("sync.wait").name
            ):
                self.done = True
                return ir.SeqStmts([op, op], op.span)
            return op

    doubled = RepeatWait().visit_function(logical)
    physical = _apply(passes.lower_sync, doubled)
    _, _, state = _check_actual_tokens(original, doubled, physical)
    baseline = _apply(passes.lower_sync, logical)
    _, _, before = _check_actual_tokens(original, logical, baseline)
    assert len(state.records) == len(before.records) + 2


def test_trip_counts_do_not_expand_physical_or_token_schemas():
    sizes = []
    for count in [2, 1024, 1000000]:
        original = staged_fixture(count, visits=2)
        logical = _apply(passes.insert_sync, original)
        physical = _apply(passes.lower_sync, logical)
        token_text = ir.python_print(logical, format=False)
        flag_text = ir.python_print(physical, format=False)
        sizes.append(
            (token_text.count("pl.sync."), flag_text.count("set_flag("), flag_text.count("wait_flag("))
        )
    assert all(s[0] == sizes[0][0] for s in sizes)  # Same retained token schema.
    assert sizes[1] == sizes[2]  # Bounded steady-state physical schema.
    assert all(short <= steady for short, steady in zip(sizes[0][1:], sizes[1][1:], strict=True))


def test_previous_record_yield_is_not_assumed_to_be_current():
    original = staged_fixture(3)
    logical = _apply(passes.insert_sync, original)

    class PreviousYield(ir.IRMutator):
        def visit_for_stmt(self, op):
            rewritten = super().visit_for_stmt(op)
            return ir.ForStmt(
                rewritten.loop_var,
                rewritten.start,
                rewritten.stop,
                rewritten.step,
                rewritten.iter_args,
                rewritten.body.with_yield_values(list(rewritten.iter_args)),
                rewritten.return_vars,
                rewritten.span,
                rewritten.kind,
                rewritten.attrs,
                rewritten.hardware_loop_policy,
            )

    invalid = PreviousYield().visit_function(logical)
    before = str(invalid)
    with pytest.raises(
        ValueError, match="structured token binding|unconditional current record|Cyclic token history"
    ):
        _apply(passes.lower_sync, invalid)
    assert str(invalid) == before


def test_noncompleted_entry_carry_remains_unavailable():
    original = staged_fixture(3, visits=2)
    logical = _apply(passes.insert_sync, original)
    assert isinstance(logical.body, ir.SeqStmts)
    loops = [s for s in logical.body.stmts if isinstance(s, ir.ForStmt)]
    incoming = loops[1].iter_args[0].initValue
    previous = loops[0].return_vars[0]

    class ChangeInit(ir.IRMutator):
        def visit_assign_stmt(self, op):
            return ir.AssignStmt(op.var, previous, op.span) if op.var.same_as(incoming) else op

    invalid = ChangeInit().visit_function(logical)
    before = str(invalid)
    with pytest.raises(ValueError, match="completed entry"):
        _apply(passes.lower_sync, invalid)
    assert str(invalid) == before


def test_zero_trip_export_is_completed_before_a_live_region():
    original = vec_fixture()
    logical = _apply(passes.insert_sync, original)
    span = original.span
    token_type = ir.SyncTokenType(ir.PipeType.MTE2)
    incoming = ir.Var("zero_initial", token_type, span)
    carry = ir.IterArg("zero_carry", token_type, incoming, span)
    recorded = ir.Var("zero_record", token_type, span)
    final = ir.Var("zero_result", token_type, span)
    iv = ir.Var("zero_iv", ir.ScalarType(ir.DataType.INDEX), span)
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    one = ir.ConstInt(1, ir.DataType.INDEX, span)
    empty_loop = ir.ForStmt(iv, zero, zero, one, [], ir.ControlFlowBody(span), [], span)
    token_loop = ir.ForStmt(
        iv,
        zero,
        zero,
        one,
        [carry],
        ir.ControlFlowBody([ir.AssignStmt(recorded, sync.record(ir.PipeType.MTE2), span)], [recorded], span),
        [final],
        span,
    )

    def inject(function, commands):
        assert isinstance(function.body, ir.SeqStmts)
        statements = list(function.body.stmts)
        index = next(i for i, s in enumerate(statements) if isinstance(s, ir.EvalStmt))
        return clone(function, body=ir.SeqStmts(statements[:index] + commands + statements[index:], span))

    original = inject(original, [empty_loop])
    logical = inject(
        logical,
        [
            ir.AssignStmt(incoming, sync.completed(ir.PipeType.MTE2), span),
            token_loop,
            ir.EvalStmt(sync.wait(final, ir.PipeType.MTE2), span),
        ],
    )
    physical = _apply(passes.lower_sync, logical)
    _check_actual_tokens(original, logical, physical)


def test_nested_sequences_do_not_expand_structured_transport():
    original = staged_fixture(3)
    logical = _apply(passes.insert_sync, original)
    body = logical.body
    for i in range(64):
        empty = ir.Var(f"empty_nested_{i}", ir.SyncTokenType(ir.PipeType.MTE2), logical.span)
        body = ir.SeqStmts(
            [ir.AssignStmt(empty, sync.completed(ir.PipeType.MTE2), logical.span), body], logical.span
        )
    logical = clone(logical, body=body)
    physical = _apply(passes.lower_sync, logical)
    _check_actual_tokens(original, logical, physical)


def test_record_displaced_after_a_pending_wait_refuses():
    original = staged_fixture(3)
    logical = _apply(passes.insert_sync, original)

    class MoveRecord(ir.IRMutator):
        changed = False

        def visit_for_stmt(self, op):
            body = list(op.body.stmts.stmts)
            for i, stmt in enumerate(body[:-1]):
                if (
                    not self.changed
                    and isinstance(stmt, ir.AssignStmt)
                    and isinstance(stmt.value, ir.Call)
                    and stmt.value.op.name == ir.get_op("sync.record").name
                    and isinstance(body[i + 1], ir.IfStmt)
                ):
                    body[i], body[i + 1] = body[i + 1], body[i]
                    self.changed = True
                    break
            return ir.ForStmt(
                op.loop_var,
                op.start,
                op.stop,
                op.step,
                op.iter_args,
                op.body.with_stmts(body),
                op.return_vars,
                op.span,
            )

    mutation = MoveRecord()
    invalid = mutation.visit_function(logical)
    assert mutation.changed
    before = str(invalid)
    with pytest.raises(ValueError, match="direct payload cut"):
        _apply(passes.lower_sync, invalid)
    assert str(invalid) == before


@pytest.mark.ptoas_compile
def test_split_k_cpp(tmp_path):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    original = capture("ddr_split_k")
    logical = _apply(passes.insert_sync, original)
    physical = _apply(passes.lower_sync, logical)
    _check_actual_tokens(original, logical, physical)
    source, output = tmp_path / "split.pto", tmp_path / "split.cpp"
    source.write_text(
        codegen.PTOCodegen().generate(
            ir.Program([physical], "Split", physical.span), emit_tile_addr=True, emit_source_loc=False
        )
    )
    _run_ptoas(str(source), str(output), ["--pto-level=level3", "--pto-arch=a2", "--enable-insert-sync=true"])
    kernel_body = output.read_text().split("AICORE void ", 1)[1]
    assert "ptoas_auto_sync_tail(" not in kernel_body
    assert "set_flag(" in kernel_body and "wait_flag(" in kernel_body


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
