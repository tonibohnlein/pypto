# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Qualified direct physical commands, compact reuse and refusal contracts."""

import re

import pytest
from pypto import codegen, ir, passes, testing
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas

from .sync_closed_command_oracle import without_local_barriers
from .sync_logical_oracle import CommandExecution
from .sync_matmul_cases import CASES, capture, capture_mat_split_k, staged_fixture
from .sync_matmul_oracle import hardware_reference, interpret, validate
from .sync_order_metrics import completion_start_pairs
from .sync_physical_oracle import directional_widths, run_physical
from .test_collective_sync_interface import wrapped_collective
from .test_finite_sync_analysis import closure
from .test_logical_sync_realization import verify

pytestmark = pytest.mark.usefixtures("ascend_backend")


def check(function, eligible=None):
    retained = testing.analyze_placed_sync(function, True)
    before = retained.describe()
    result = retained.realize_physical("a2a3", eligible)
    verify(result["function"])
    state, order, projected = run_physical(
        function, result["function"], range(8) if eligible is None else eligible
    )
    # Compare the actual two emitted representations, not only their counters.
    _, calls = interpret(function)
    ref = hardware_reference(function, calls)
    logical = CommandExecution(calls, ref[0])
    logical.execute(retained.realize()["function"].body, {})
    logical_order = closure(logical.vertices, logical.edges)
    assert projected == {(a, b) for a, b in logical_order if a in set(ref[0]) and b in set(ref[0])}
    widths = directional_widths(state, order)
    if result["finite_minimum"]:
        assert widths == {d: len(ids) for d, ids in state.ids.items()}
    assert retained.describe() == before
    ir.assert_structural_equal(result["function"], retained.realize_physical("a2a3", eligible)["function"])
    program = ir.Program([result["function"]], "PhysicalMatmul", function.span)
    text = codegen.PTOCodegen().generate(program)
    assert "sync.record" not in text and "!pto.sync_token" not in text
    return result, state, widths, text


@pytest.mark.parametrize("name", CASES)
def test_original_matmuls(name):
    result, state, _, text = check(capture(name), list(range(6)))
    assert state.records and result["set_sites"] == result["wait_sites"]
    assert result["set_sites"] == text.count("pto.set_flag[") > 0
    assert result["wait_sites"] == text.count("pto.wait_flag[")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910], indirect=True)
def test_autotile_mat_split_k_orders_each_operand_pair_at_its_consumer():
    function = capture_mat_split_k()
    program = ir.Program([function], "MatSplitKOverlap", function.span)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=True,
    ):
        emitted = passes.realize_sync()(program).get_function(function.name)
    assert emitted is not None and emitted.attrs["pypto_autosync"]
    assert "autosync_analysis_policy" not in emitted.attrs
    state, _, projected = run_physical(function, emitted, range(6))
    assert len(state.original_calls) == 36
    pairs = completion_start_pairs(projected)
    assert len(pairs) == 554
    # The first cube op requires its two extracts. The next pair of extracts
    # can still be in flight. The next reload of the first pair's slots only
    # needs the cube op that consumed those slots.
    assert {(2, 6), (3, 6), (6, 8), (6, 9)} <= pairs
    assert pairs.isdisjoint({(4, 6), (5, 6), (7, 8), (7, 9)})


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("name", CASES)
def test_downstream_manual_sync_preserves_flags(name, tmp_path):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    function = capture(name)
    result, _, _, _ = check(function, list(range(6)))
    program = ir.Program([result["function"]], "PhysicalMatmul", function.span)
    source = tmp_path / "physical.pto"
    source.write_text(codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False))
    outputs = []
    for auto in [False, True]:
        output = tmp_path / f"physical-{auto}.cpp"
        _run_ptoas(
            str(source),
            str(output),
            ["--pto-level=level3", "--pto-arch=a2", f"--enable-insert-sync={'true' if auto else 'false'}"],
        )
        outputs.append(output.read_text())
    # Literal flags establish manual ownership in the pinned downstream compiler.
    assert outputs[0] == outputs[1]
    # PTOAS emits an unused generic tail helper containing flags/barriers.
    # Count the kernel body and also ensure it does not call that helper.
    body = outputs[0].split("AICORE void ", 1)[1]
    assert "ptoas_auto_sync_tail(" not in body
    assert body.count("set_flag(") == result["set_sites"]
    assert body.count("wait_flag(") == result["wait_sites"]
    assert body.count("pipe_barrier(") == result["barrier_sites"]
    pto_flags = re.findall(
        r'pto\.(set_flag|wait_flag)\["(PIPE_\w+)", "(PIPE_\w+)", "(EVENT_ID\d+)"\]', source.read_text()
    )
    cpp_flags = re.findall(r"(set_flag|wait_flag)\((PIPE_\w+), (PIPE_\w+), (EVENT_ID\d+)\)", body)
    assert pto_flags == cpp_flags
    assert "__PTO_AUTO__" not in outputs[0] and "PTO_FLAG_TEST" not in outputs[0]


@pytest.mark.parametrize("count", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("visits", [1, 2, 3])
def test_zero_tail_repeated_visits_and_resets(count, visits):
    result, state, _, _ = check(staged_fixture(count, visits=visits), list(range(6)))
    assert bool(state.records) == bool(count)
    assert result["set_sites"] == result["wait_sites"]


@pytest.mark.parametrize("start,step", [(0, 2), (3, 1), (3, 2)])
def test_original_occurrence_coordinates(start, step):
    check(staged_fixture(3, visits=2, start=start, step=step))


@pytest.mark.parametrize("stages", [1, 2, 3, 4])
def test_fanout_and_same_pipe_barriers(stages):
    check(staged_fixture(3, stages=stages))


def test_large_trip_counts_do_not_unfold():
    signatures = []
    for count in [4, 8, 16, 64, 1024, 1000000]:
        r = testing.analyze_placed_sync(staged_fixture(count, visits=2), True).realize_physical("a2a3")
        signatures.append(
            tuple(
                r[key]
                for key in [
                    "set_sites",
                    "wait_sites",
                    "barrier_sites",
                    "guard_sites",
                    "reserved_lanes",
                    "reuse_queries",
                ]
            )
        )
    assert all(s == signatures[0] for s in signatures)


def test_sparse_directional_pool():
    _, state, _, _ = check(staged_fixture(3), [2, 4, 6, 7])
    assert all(ids <= {2, 4, 6, 7} for ids in state.ids.values())


def test_refusal_keeps_original_mathematics():
    f = capture("matmul_64")
    retained = testing.analyze_placed_sync(f, True)
    before = retained.describe()
    with pytest.raises(ValueError, match="Fixed-plan scarcity"):
        retained.realize_physical("a2a3", [])
    with pytest.raises(ValueError, match="hardware contract differs from lowering target"):
        retained.realize_physical("a5")
    with pytest.raises(ValueError, match="Invalid/duplicate"):
        retained.realize_physical("a2a3", [0, 0])
    with pytest.raises(ValueError, match="outside the legal"):
        retained.realize_physical("a2a3", [8])
    assert before == retained.describe()
    verify(retained.realize()["function"])


def test_oracle_rejects_missing_consumer():
    f = staged_fixture(2)
    r = testing.analyze_placed_sync(f, True).realize_physical("a2a3")

    class Drop(ir.IRMutator):
        dropped = False

        def visit_eval_stmt(self, op: ir.EvalStmt) -> ir.Stmt:
            stmt = op
            if (
                not self.dropped
                and isinstance(stmt.expr, ir.Call)
                and stmt.expr.op.name == ir.get_op("system.wait_flag").name
            ):
                self.dropped = True
                return ir.SeqStmts([], stmt.span)
            return stmt

    with pytest.raises(AssertionError):
        run_physical(f, Drop().visit_function(r["function"]))


def test_nonempty_finite_scarcity_has_independent_width():
    function = capture("matmul_64")
    _, _, widths, _ = check(function)
    assert max(widths.values()) == 2
    retained = testing.analyze_placed_sync(function, True)
    with pytest.raises(ValueError, match="Fixed-plan scarcity.*required_at_least=2.*eligible=1"):
        retained.realize_physical("a2a3", [0])


def test_compact_insufficient_construction_is_not_infeasibility():
    retained = testing.analyze_placed_sync(staged_fixture(4), True)
    with pytest.raises(ValueError, match="Allocation unproved"):
        retained.realize_physical("a2a3", [0])
    # Refusal has not replaced or invalidated the retained mathematical owner.
    verify(retained.realize()["function"])


def test_oracle_rejects_wrong_wait_id():
    function = staged_fixture(2)
    emitted = testing.analyze_placed_sync(function, True).realize_physical("a2a3")["function"]

    class WrongId(ir.IRMutator):
        changed = False

        def visit_call(self, op: ir.Call) -> ir.Expr:
            call = op
            if not self.changed and call.op.name == ir.get_op("system.wait_flag").name:
                self.changed = True
                attrs = dict(call.kwargs)
                attrs["event_id"] = 7
                return ir.Call(call.op, call.args, attrs, None, call.type, call.span)
            return call

    with pytest.raises(AssertionError, match="wait without a matching publication"):
        run_physical(function, WrongId().visit_function(emitted))


def test_textually_matched_reuse_still_needs_causal_order():
    class Interleave(ir.IRMutator):
        def visit_for_stmt(self, op):
            stmts = list(op.body.stmts.stmts)
            # load A, copy A, load B, copy B: flag uses alternate textually,
            # but MTE1's first WAIT does not reach MTE2's second publication.
            stmts[:4] = [stmts[0], stmts[2], stmts[1], stmts[3]]
            return ir.ForStmt(
                op.loop_var,
                op.start,
                op.stop,
                op.step,
                op.iter_args,
                op.body.with_stmts(stmts),
                op.return_vars,
                op.span,
            )

    function = Interleave().visit_function(staged_fixture(1, stages=1))
    result, _, _, _ = check(function)

    class Collapse(ir.IRMutator):
        def visit_call(self, op: ir.Call) -> ir.Expr:
            call = op
            if call.op.name in {ir.get_op(n).name for n in ["system.set_flag", "system.wait_flag"]}:
                attrs = dict(call.kwargs)
                if attrs["src_pipe"] == int(ir.PipeType.MTE2) and attrs["dst_pipe"] == int(ir.PipeType.MTE1):
                    attrs["event_id"] = 0
                    return ir.Call(call.op, call.args, attrs, None, call.type, call.span)
            return call

    with pytest.raises(AssertionError, match="consumption does not causally precede republication"):
        run_physical(function, Collapse().visit_function(result["function"]))


def test_physical_round_trip_preserves_ids_and_guards(tmp_path):
    function = staged_fixture(3, visits=2, start=3, step=2)
    result, _, _, _ = check(function)
    path = tmp_path / "physical.msgpack"
    ir.serialize_to_file(result["function"], str(path))
    decoded = ir.deserialize_from_file(str(path))
    assert isinstance(decoded, ir.Function)
    ir.assert_structural_equal(result["function"], decoded)
    run_physical(function, decoded)


@pytest.mark.parametrize("shape", [(48, 48), (32, 80), (64, 64)])
@pytest.mark.parametrize("count", [0, 1, 3])
def test_matrix_threshold_across_visits(shape, count):
    m, n = shape
    function = staged_fixture(count, visits=2, m=m, n=n)
    analysis = testing.analyze_placed_sync(function, True)
    validate(function, analysis)
    result, state, _, _ = check(function, list(range(6)))
    # There are two M operations per iteration and two separate invocations.
    # Scheduling can duplicate static sites into bounded phase bodies; the
    # hardware exemption and executed adjacent barriers must stay unchanged.
    expected = 0 if count == 0 or (m // 16) * (n // 16) >= 10 else 2 * (2 * count - 1)
    assert len(state.barriers) == expected
    assert bool(result["barrier_sites"]) == bool(expected)
    # Reset crossings and FIX reads still require cross-pipe handoffs.
    if count:
        assert result["set_sites"] > 0
    assert "PIPE_S" not in str(result["function"])


def test_matrix_protection_is_not_completion_before_start():
    function = staged_fixture(3, stages=2, m=32, n=80)
    analysis = testing.analyze_placed_sync(function, True)
    # The two M sites can overlap. A following FIX read must nevertheless wait.
    assert not analysis.precedes((0, 0, 4), True, (0, 0, 9), False)
    assert analysis.precedes((0, 0, 4), True, (0, 0, 9), True)
    assert analysis.precedes((0, 2, 9), True, (1, 0, 0), False)


def test_missing_matrix_barrier_exposes_small_accumulator_reuse():
    # 48x48 covers nine 16x16 blocks. Its first continuation needs explicit
    # completion of the initializer even though the issue order is FIFO.
    original = staged_fixture(1, m=48, n=48)
    result, state, _, _ = check(original, list(range(6)))
    assert len(state.barriers) == 1

    mutant = without_local_barriers(result["function"], ir.PipeType.M)
    with pytest.raises(AssertionError, match="missing physical coverage"):
        run_physical(original, mutant, list(range(6)))


def test_matrix_protection_retains_compact_trip_counts():
    sizes = []
    for count in [2, 4, 64, 1000000]:
        analysis = testing.analyze_placed_sync(staged_fixture(count, m=32, n=80), True)
        d = analysis.describe()
        p = analysis.realize_physical("a2a3", list(range(6)))
        sizes.append(
            (
                d["analyzed_occurrences"],
                d["cells"],
                d["boundary_graph_edges"],
                len(d["crossing_demands"]),
                p["set_sites"],
                p["wait_sites"],
                p["barrier_sites"],
            )
        )
    assert all(s == sizes[1] for s in sizes[1:])
    assert all(s[-1] == 0 for s in sizes)


def test_unknown_target_does_not_claim_matrix_protection():
    function = staged_fixture(2, m=32, n=80)
    analysis = testing.analyze_placed_sync(function, True, target="unknown")
    validate(function, analysis)
    assert any(a == 4 and b == 9 for a, b, _ in analysis.describe()["regions"][0]["demands"])
    with pytest.raises(ValueError, match="hardware contract differs"):
        analysis.realize_physical("a2a3", list(range(6)))


@pytest.mark.parametrize("kind", ["reset", "fix_read", "physical_alias", "other_accumulator"])
def test_matrix_chain_interference_and_aliases(kind):
    original = staged_fixture(2, m=32, n=80)
    span = original.span
    assert isinstance(original.body, ir.SeqStmts)
    definitions = [s for s in original.body.stmts if isinstance(s, ir.AssignStmt)]
    acc = next(s.var for s in definitions if s.var.name_hint == "acc")
    alias = ir.Var("acc_alias", acc.type, span)
    output = original.params[2]

    class Change(ir.IRMutator):
        def visit_for_stmt(self, op):
            stmts = list(op.body.stmts.stmts)
            second = stmts[9]
            assert isinstance(second, ir.EvalStmt) and isinstance(second.expr, ir.Call)
            args = list(second.expr.args)
            if kind in {"physical_alias", "other_accumulator"}:
                args[2] = alias
            name = "buffer.matmul" if kind in {"reset", "other_accumulator"} else "buffer.matmul_acc"
            stmts[9] = ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), span), span)
            if kind == "fix_read":

                def tup(xs):
                    return ir.MakeTuple([ir.ConstInt(x, ir.DataType.INDEX, span) for x in xs], span)

                store = ir.Call(
                    ir.get_op("buffer.store"), [acc, tup([0, 0]), tup([32, 80]), output], ir.VoidType(), span
                )
                stmts.insert(5, ir.EvalStmt(store, span))
            return ir.ForStmt(
                op.loop_var, op.start, op.stop, op.step, [], op.body.with_stmts(stmts), [], span
            )

    function = Change().visit_function(original)
    if kind in {"physical_alias", "other_accumulator"}:
        assert isinstance(function.body, ir.SeqStmts)
        shape = ir.MakeTuple([], span)
        address = ir.ConstInt(0 if kind == "physical_alias" else 32 * 80 * 4, ir.DataType.INDEX, span)
        allocation = ir.AssignStmt(
            alias, ir.Call(ir.get_op("buffer.alloc"), [shape, address], acc.type, span), span
        )
        function = ir.Function(
            function.name,
            list(zip(function.params, function.param_directions)),
            function.return_types,
            ir.SeqStmts([allocation, *function.body.stmts], span),
            span,
            ir.FunctionType.AIC,
            ir_stage=ir.FunctionIRStage.Buffer,
        )
    analysis = testing.analyze_placed_sync(function, True)
    validate(function, analysis)
    if kind == "other_accumulator":
        # The other M operation interrupts the qualified accumulator chain.
        assert analysis.precedes((0, 0, 4), True, (0, 1, 4), False)
        check(function, list(range(6)))
    else:
        result, _, _, _ = check(function, list(range(6)))
        if kind == "reset":
            assert result["barrier_sites"] > 0
        elif kind == "physical_alias":
            # Same physical accumulator despite a different SSA name.
            assert result["barrier_sites"] == 0
        else:
            assert analysis.precedes((0, 0, 4), True, (0, 0, 10), False)


@pytest.mark.parametrize("count", [1, 3])
def test_accumulator_protection_crosses_composed_regions(count):
    original = staged_fixture(count, visits=2, m=32, n=80)
    assert isinstance(original.body, ir.SeqStmts)

    class ContinueAccumulation(ir.IRMutator):
        def visit_if_stmt(self, op):
            assert op.has_else()
            return op.else_body.stmts

    stmts = list(original.body.stmts)
    loops = [i for i, s in enumerate(stmts) if isinstance(s, ir.ForStmt)]
    stmts[loops[1]] = ContinueAccumulation().visit_stmt(stmts[loops[1]])
    # Remove the intermediate FIX read: the second complete loop continues
    # the same accumulator while its original K coordinate resets.
    del stmts[loops[0] + 1]
    function = ir.Function(
        original.name,
        list(zip(original.params, original.param_directions)),
        original.return_types,
        ir.SeqStmts(stmts, original.span),
        original.span,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    analysis = testing.analyze_placed_sync(function, True)
    validate(function, analysis)
    result, _, _, _ = check(function, list(range(6)))
    assert result["barrier_sites"] == 0


def test_nonleading_conditional_initializer_stays_conservative():
    original = staged_fixture(3, m=32, n=80)

    class LaterInitialization(ir.IRMutator):
        def visit_for_stmt(self, op):
            stmts = list(op.body.stmts.stmts)
            later = stmts[9]
            assert isinstance(later, ir.EvalStmt) and isinstance(later.expr, ir.Call)
            init = ir.EvalStmt(
                ir.Call(ir.get_op("buffer.matmul"), later.expr.args, ir.VoidType(), op.span), op.span
            )
            stmts[9] = ir.IfStmt(
                ir.Eq(op.loop_var, op.start, ir.DataType.BOOL, op.span),
                ir.ControlFlowBody([init], [], op.span),
                ir.ControlFlowBody([later], [], op.span),
                [],
                op.span,
            )
            return ir.ForStmt(
                op.loop_var, op.start, op.stop, op.step, [], op.body.with_stmts(stmts), [], op.span
            )

    function = LaterInitialization().visit_function(original)
    analysis = testing.analyze_placed_sync(function, True)
    validate(function, analysis)
    result, _, _, _ = check(function, list(range(6)))
    assert result["barrier_sites"] > 0


def test_disjoint_publication_phases_cannot_share_live_event_id():
    original = wrapped_collective(2)
    logical = testing.analyze_placed_sync(original, True).realize()["function"]
    order = testing.analyze_scoped_token_order(logical)
    restricted = [2, 4]
    result = order.realize_legacy(restricted)
    first, second = sorted(
        (family for family in result["families"] if family["count"] == 2),
        key=lambda family: family["source"],
    )
    # Rows 1 and 4 publish at one loop site. The first store has not consumed
    # its event when row 4 publishes, although the row phases are disjoint.
    assert first["source"] == (0, 1, 0)
    assert second["source"] == (0, 4, 0)
    assert not order.prove_transition(first["target"], second["source"], [])
    raw = first["protocol_uses"] + second["protocol_uses"]
    proved, work = order.verify_fixed_bank(raw)
    assert not proved and 0 < work <= 32768
    assert {first["ids"][0], second["ids"][0]} == set(restricted)
    assert not result["fixed_recolor_merges"]
    run_physical(original, result["function"], restricted)
    with pytest.raises(ValueError, match="Allocation unproved"):
        order.realize_legacy(restricted[:1])
    reservation = [(ir.PipeType.MTE2, ir.PipeType.MTE3, 2)]
    reserved = order.realize_legacy([2, 4, 6], native_reserved_ids=reservation)
    assert reserved["native_reserved_ids"] == reservation
    assert not reserved["fixed_recolor_merges"]
    state, _, _ = run_physical(original, reserved["function"], [2, 4, 6])
    assert state.ids[ir.PipeType.MTE2, ir.PipeType.MTE3] == {4, 6}


def test_scoped_assignment_rejects_untracked_authored_flags():
    logical = testing.analyze_placed_sync(wrapped_collective(2), True).realize()["function"]
    seq = logical.body
    span = seq.span
    authored = [
        ir.EvalStmt(
            ir.Call(
                ir.get_op(f"system.{name}"),
                [],
                {
                    "src_pipe": int(ir.PipeType.MTE2),
                    "dst_pipe": int(ir.PipeType.MTE3),
                    "event_id": 0,
                    "core_type": "aiv",
                },
                ir.UnknownType(),
                span,
            ),
            span,
        )
        for name in ("set_flag", "wait_flag")
    ]
    mixed = ir.Function(
        logical.name,
        list(zip(logical.params, logical.param_directions, strict=True)),
        logical.return_types,
        ir.SeqStmts([*seq.stmts[:-1], *authored, seq.stmts[-1]], span),
        logical.span,
        logical.func_type,
        attrs=logical.attrs,
        ir_stage=logical.ir_stage,
    )
    with pytest.raises(ValueError, match=r"system\.set_flag|manual|authored"):
        testing.lower_sync_schedule(mixed)


def test_assigned_family_storage_is_shared_read_only():
    result = testing.check_sync_assignment_contract(wrapped_collective(2))
    assert result["shared_family_storage"]
    assert result["families"] > 0


@pytest.mark.parametrize(
    "change,message",
    [
        ("foreign_input", "different input case"),
        ("owner", "different input case"),
        ("target", "target differs"),
        ("domain", "different input case"),
        ("frame", "different input case"),
        ("preassigned_ids", "Protocol handoff, domain or identity changed"),
    ],
)
def test_assignment_rejects_uncertified_context(change, message):
    function = wrapped_collective(2)
    before = ir.serialize(function)
    with pytest.raises(ValueError, match=message):
        testing.check_sync_assignment_contract(function, change)
    assert ir.serialize(function) == before


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
