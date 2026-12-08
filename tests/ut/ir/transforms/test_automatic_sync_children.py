# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Production prefix requests select whole closed invocations through existing providers."""

import random

import pytest
from pypto import ir, passes, testing

from .qualify_captured_child_commands import execution_case, logical_plan, parse_arguments
from .sync_closed_command_oracle import check_closed_commands
from .sync_matmul_oracle import sequence_stmts, validate
from .sync_qwen_prefill_cases import capture_qwen_projection
from .test_autosync_switch import clone
from .test_eventful_sync_children import BASES, eventful_fixture, readonly_external_fixture
from .test_logical_sync_realization import verify
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")


def inspect(function):
    with passes.PassContext([], autosync_policy="conservative_prefix"):
        return testing.analyze_conservative_sync(
            function, automatic_children=True, retain_incoming_diagnostics=False
        )


def construct(function):
    program = ir.Program([function], "AutomaticChildren", function.span)
    before = ir.serialize(program)
    with passes.PassContext([], autosync_policy="conservative_prefix"):
        logical_program = passes.insert_sync()(program)
        physical_program = passes.lower_sync()(logical_program)
    assert ir.serialize(program) == before
    logical = next(iter(logical_program.functions.values()))
    physical = next(iter(physical_program.functions.values()))
    verify(logical)
    verify(physical)
    return logical, physical


@pytest.mark.parametrize("count", [0, 1, 3])
def test_public_prefix_retains_original_whole_readonly_invocation(count):
    original, scope, oracle = readonly_external_fixture(count)
    analysis = inspect(original)
    attempts = analysis["child_attempts"]
    ready = [attempt for attempt in attempts if attempt["stage"] == "logical_export_ready"]
    assert len(ready) == 1 and ready[0]["scope"] is scope
    assert ready[0]["physical_qualification"] == "pending_whole_plan"
    retained = ready[0]["mathematics"]
    unavailable = [
        index
        for index, domain in enumerate(retained.describe()["storage"])
        if domain["space"] == ir.MemorySpace.DDR
    ]
    assert unavailable and all(retained.boundary(index, 0, 0) is None for index in unavailable)
    # Actual retained covers, four-kind queries and local selectors are checked
    # independently; projected GM selectors remain unavailable, never empty.
    validate(
        oracle,
        retained,
        parameters={3: 1, 4: True, 5: 0},
        unavailable_boundaries=unavailable,
        readonly_external_projection=True,
    )
    logical, physical = construct(original)
    assert dict(logical.attrs)["autosync_retained_child_count"] == 1
    assert dict(physical.attrs)["pypto_autosync"] is True
    for visits in (0, 1, 3):
        for execute in (False, True):
            for bases in (BASES, {0: 0, 1: 0, 2: 2 << 20}):
                check_closed_commands(
                    logical,
                    physical,
                    {3: visits, 4: execute},
                    range(6),
                    tensor_bases=bases,
                    compare_commands=False,
                    hardware_source=original,
                )


def vector_child(count, operation="buffer.abs"):
    original = vec_fixture()
    statements = list(sequence_stmts(original.body))
    span = original.span
    # Keep initialization and output outside the whole child. Its optional GM
    # load is read-only, while all reused destination storage remains local.
    original_load = statements[3]
    assert isinstance(original_load, ir.EvalStmt) and isinstance(original_load.expr, ir.Call)
    call = original_load.expr
    load = ir.EvalStmt(ir.Call(call.op, call.args, dict(call.kwargs), None, call.type, call.span), span)
    first_compute = statements[5]
    assert isinstance(first_compute, ir.EvalStmt) and isinstance(first_compute.expr, ir.Call)
    source, _, destination = first_compute.expr.args
    compute = ir.EvalStmt(ir.Call(ir.get_op(operation), [source, destination], ir.VoidType(), span), span)
    index = ir.DataType.INDEX
    loop = ir.ForStmt(
        ir.Var("repeat", ir.ScalarType(index), span),
        ir.ConstInt(0, index, span),
        ir.ConstInt(count, index, span),
        ir.ConstInt(1, index, span),
        [],
        ir.ControlFlowBody([load, compute], [], span),
        [],
        span,
    )
    return clone(original, body=ir.SeqStmts([*statements[:6], loop, *statements[6:]], span)), loop


@pytest.mark.parametrize("count", [0, 1, 3])
def test_vector_child_uses_the_same_automatic_provider(count):
    original, loop = vector_child(count)
    analysis = inspect(original)
    assert analysis["child_attempts"][0]["scope"] is loop
    assert analysis["child_attempts"][0]["stage"] == "logical_export_ready"
    logical, physical = construct(original)
    check_closed_commands(logical, physical, {}, range(6), tensor_bases=BASES, compare_commands=False)


def test_failed_native_export_retains_successful_mathematics():
    original, loop = vector_child(3, "buffer.recip")
    attempt = inspect(original)["child_attempts"][0]
    assert attempt["scope"] is loop
    assert attempt["stage"] == "qualification"
    assert "owns flags" in attempt["reason"]
    assert attempt["child"] is None
    assert attempt["mathematics"].describe()["regions"]
    # Refusing the child export still permits exact analysis of its enclosing function.
    logical, physical = construct(original)
    assert "autosync_analysis_policy" not in logical.attrs
    check_closed_commands(logical, physical, {}, range(6), tensor_bases=BASES, compare_commands=False)


def test_retained_child_with_gm_writes_models_overlapping_arguments():
    original = vec_fixture(count=2)
    (attempt,) = inspect(original)["child_attempts"]
    assert attempt["stage"] == "logical_export_ready"
    child = attempt["child"]
    assert child is not None
    program = ir.Program([original], "WithWrites", original.span)
    with passes.PassContext([], autosync_policy="conservative_prefix", autosync_disjoint_gm=False):
        logical = passes.insert_sync(eventful_children=[child])(program)
        physical = passes.lower_sync()(logical)
    for bases in (BASES, {0: 0, 1: 32, 2: 0}, {0: 0, 1: 32, 2: 32}):
        check_closed_commands(
            logical.get_function(original.name),
            physical.get_function(original.name),
            {},
            range(8),
            tensor_bases=bases,
            compare_commands=False,
            hardware_source=original,
        )


def test_automatic_preparation_does_not_unfold_count():
    signatures = []
    for count in (2, 16, 1024):
        original, scope = eventful_fixture(count)
        analysis = inspect(original)
        attempts = analysis["child_attempts"]
        ready = [attempt for attempt in attempts if attempt["stage"] == "logical_export_ready"]
        assert len(ready) == 1 and ready[0]["scope"] is scope
        assert analysis["cost"]["child_recipe_binding_builds"] >= 1
        description = ready[0]["mathematics"].describe()
        signatures.append(
            (
                analysis["cost"]["child_discovery_nodes"],
                analysis["cost"]["child_index_nodes"],
                description["analyzed_occurrences"],
                description["cells"],
                [(len(r["sites"]), len(r["demands"])) for r in description["regions"]],
            )
        )
    assert all(signature == signatures[0] for signature in signatures)


def test_indexed_discovery_preserves_legacy_lexical_escape_cuts():
    base = vec_fixture()
    span = base.span
    index = ir.DataType.INDEX
    zero = ir.ConstInt(0, index, span)
    scalar = ir.ScalarType(index)
    a, b, same_name = (ir.Var(name, scalar, span) for name in ("a", "b", "a"))
    payload = ir.EvalStmt(zero, span)
    use_a = ir.EvalStmt(a, span)
    nested = ir.IfStmt(
        ir.ConstBool(True, span),
        ir.ControlFlowBody([ir.EvalStmt(b, span)], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    def_a = ir.AssignStmt(a, zero, span)
    def_b = ir.AssignStmt(b, a, span)

    # The rightmost escape makes b's definition a suffix use of a. The
    # original first-escape recursion must discover the newly exposed cut.
    inner = ir.SeqStmts([payload, def_a, payload, def_b, payload, nested], span)
    owner = clone(base, body=ir.SeqStmts([inner, use_a], span))
    cuts = testing.compare_retained_sync_child_slices(owner, inner, 0, 5, [1, 3])
    assert cuts["indexed"] == cuts["legacy"] == [(0, 1), (2, 3), (4, 5)]

    # Trailing pure definitions are peeled before testing escapes. An
    # occurrence after an enclosing sequence has closed cannot affect it.
    trimmed = ir.SeqStmts([payload, def_a, payload, def_b], span)
    owner = clone(base, body=ir.SeqStmts([trimmed, use_a], span))
    cuts = testing.compare_retained_sync_child_slices(owner, trimmed, 0, 4, [1, 3])
    assert cuts["indexed"] == cuts["legacy"] == [(0, 1), (2, 3)]
    scoped = ir.SeqStmts([payload, def_a, payload, ir.EvalStmt(same_name, span)], span)
    owner = clone(base, body=ir.SeqStmts([scoped, use_a], span))
    cuts = testing.compare_retained_sync_child_slices(owner, scoped, 0, 3, [1])
    assert cuts["indexed"] == cuts["legacy"] == [(0, 3)]

    # The very same statement object occurs within the window and beneath
    # a later sibling. Reuse of its pointer cannot hide the later occurrence.
    later = ir.IfStmt(
        ir.ConstBool(True, span), ir.ControlFlowBody([use_a], [], span), ir.ControlFlowBody(span), [], span
    )
    repeated = ir.SeqStmts([payload, def_a, use_a, later], span)
    owner = clone(base, body=repeated)
    cuts = testing.compare_retained_sync_child_slices(owner, repeated, 0, 3, [1])
    assert cuts["indexed"] == cuts["legacy"] == [(0, 1), (2, 3)]


def test_indexed_discovery_matches_legacy_on_generated_slices():
    rng = random.Random(406)
    base = vec_fixture()
    span = base.span
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    for _ in range(20):
        statements = []
        definitions = []
        ready = [zero]
        for pos in range(rng.randrange(8, 36)):
            value = rng.choice(ready)
            if rng.choice([False, True]):
                var = ir.Var("local", zero.type, span)
                statements.append(ir.AssignStmt(var, value, span))
                definitions.append(pos)
                ready.append(var)
            else:
                use = ir.EvalStmt(value, span)
                if rng.choice([False, True]):
                    use = ir.IfStmt(
                        ir.ConstBool(True, span),
                        ir.ControlFlowBody([use], [], span),
                        ir.ControlFlowBody(span),
                        [],
                        span,
                    )
                statements.append(use)
        sequence = ir.SeqStmts(statements, span)
        owner = clone(base, body=sequence)
        for _ in range(12):
            a, b = sorted(rng.sample(range(len(statements) + 1), 2))
            cuts = testing.compare_retained_sync_child_slices(owner, sequence, a, b, definitions)
            assert cuts["indexed"] == cuts["legacy"]


def _discovery_window(count, escaping):
    base = vec_fixture()
    span = base.span
    original = list(sequence_stmts(base.body))
    payload = original[6].expr

    def new_payload():
        return ir.EvalStmt(ir.Call(payload.op, payload.args, payload.type, span), span)

    statements = original[:7]
    pure = []
    zero = ir.ConstInt(0, ir.DataType.INDEX, span)
    value = zero
    for i in range(count):
        definition = ir.Var(f"escape_{i}", value.type, span)
        pure.append(len(statements))
        statements.extend((ir.AssignStmt(definition, value, span), new_payload(), new_payload()))
        if escaping:
            value = definition
    end = len(statements)
    condition = ir.Lt(value, ir.ConstInt(1, ir.DataType.INDEX, span), ir.DataType.BOOL, span)

    def nested_suffix():
        suffix = new_payload()
        for _ in range(8):
            suffix = ir.IfStmt(
                condition, ir.ControlFlowBody([suffix], [], span), ir.ControlFlowBody(span), [], span
            )
        return suffix

    # The unused-definitions control has a long suffix and no recursive cuts.
    statements.extend(nested_suffix() for _ in range(1 if escaping else count))
    statements.extend(original[7:])
    sequence = ir.SeqStmts(statements, span)
    return clone(base, body=sequence), sequence, end, pure


@pytest.mark.parametrize("escaping", [True, False], ids=["recursive-escapes", "unused-definitions"])
def test_indexed_discovery_work_includes_recursive_split_and_provider_attempts(escaping):
    measurements = []
    for count in (16, 32, 64):
        owner, sequence, end, pure = _discovery_window(count, escaping)
        cost = inspect(owner)["cost"]
        assert cost["child_use_index_builds"] == cost["child_owner_binding_builds"] == 1
        assert cost["child_use_index_statements"] == cost["child_prescreen_statements"]
        assert cost["child_use_queries"] == count
        assert cost["child_slice_splits"] == (count if escaping else 0)
        assert cost["child_preparation_attempts"] == cost["child_imports"] == (count + 1 if escaping else 1)
        assert cost["child_compact_analyses"] <= cost["child_imports"]
        assert cost["child_recipe_binding_builds"] == 0
        cuts = testing.compare_retained_sync_child_slices(owner, sequence, 3, end, pure)
        assert cuts["indexed"] == cuts["legacy"]
        work = sum(
            cost[f"child_{key}"]
            for key in (
                "prescreen_statements",
                "eligibility_checks",
                "discovery_nodes",
                "slice_statement_visits",
                "use_index_statements",
                "use_index_expressions",
                "use_index_occurrences",
                "use_index_boundaries",
                "use_queries",
                "use_search_steps",
            )
        )
        measurements.append((work, cuts["legacy_suffix_statements"]))
    for (old_work, old_legacy), (new_work, new_legacy) in zip(measurements, measurements[1:]):
        assert old_work < new_work <= 2 * old_work
        assert 3 * old_legacy < new_legacy


def test_disjoint_children_share_one_signature_index():
    observations = []
    for repetitions in (2, 8, 32):
        original, template = vector_child(2)
        span = original.span
        loops = []
        for number in range(repetitions):
            body = []
            assert not template.body.yield_values
            for statement in template.body.stmts.stmts:
                assert isinstance(statement, ir.EvalStmt)
                call = statement.expr
                assert isinstance(call, ir.Call)
                body.append(
                    ir.EvalStmt(
                        ir.Call(call.op, call.args, dict(call.kwargs), None, call.type, call.span), span
                    )
                )
            loops.append(
                ir.ForStmt(
                    ir.Var(f"child_{number}", template.loop_var.type, span),
                    template.start,
                    template.stop,
                    template.step,
                    [],
                    ir.ControlFlowBody(body, [], span),
                    [],
                    span,
                )
            )
        body = []
        for statement in sequence_stmts(original.body):
            body.extend(loops if statement is template else [statement])
        parameters = list(zip(original.params, original.param_directions))
        parameters.extend(
            (ir.Var(f"unused_{number}", ir.ScalarType(ir.DataType.INDEX), span), ir.ParamDirection.In)
            for number in range(32)
        )
        function = ir.Function(
            original.name,
            parameters,
            original.return_types,
            ir.SeqStmts(body, span),
            span,
            type=original.func_type,
            level=original.level,
            role=original.role,
            attrs=dict(original.attrs),
            ir_stage=original.ir_stage,
        )
        analysis = inspect(function)
        attempts = analysis["child_attempts"]
        assert len(attempts) == repetitions
        assert all(attempt["stage"] == "logical_export_ready" for attempt in attempts)
        assert analysis["cost"]["child_parameter_nodes"] == len(parameters)
        observations.append(
            (
                repetitions,
                analysis["cost"]["child_index_nodes"],
                sum(attempt["binding_definitions"] for attempt in attempts),
            )
        )
    # Shared owner indexing is linear in original statements; per-child work
    # accounts for the descriptors actually exported, not all unused formals.
    assert len({(nodes - observations[0][1]) // (count - 2) for count, nodes, _ in observations[1:]}) == 1
    assert len({definitions // count for count, _, definitions in observations}) == 1


def test_automatic_child_physical_refusal_does_not_mutate_logical_program():
    original, _ = eventful_fixture(3)
    logical, _ = construct(original)
    before = ir.serialize(logical)
    original_before = ir.serialize(original)
    # A bounded resource derivative: the primitive parent protocol fits two
    # IDs, but its reserved roles leave no private palette for this child.
    # That refusal is not a lower bound for other plans or the six-ID pool.
    baseline = testing.insert_conservative_prefixes(original)
    baseline_physical = testing.lower_sync_schedule(baseline, eligible_ids=[0, 1])["function"]
    check_closed_commands(
        baseline,
        baseline_physical,
        {3: 2, 4: True},
        range(2),
        tensor_bases=BASES,
        compare_commands=False,
        hardware_source=original,
    )
    with pytest.raises(ValueError):
        testing.lower_sync_schedule(logical, eligible_ids=[0, 1])
    assert ir.serialize(logical) == before
    assert ir.serialize(original) == original_before


def test_original_qwen_projection_uses_original_leaf_loop_boundaries():
    program = capture_qwen_projection("output", layers=2, band=3, hidden=512)
    original = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC)
    analysis = inspect(original)
    assert analysis["child_attempts"]
    assert any(attempt["stage"] == "logical_export_ready" for attempt in analysis["child_attempts"])
    logical, physical = construct(original)
    assert dict(logical.attrs)["autosync_retained_child_count"] > 0
    assert dict(physical.attrs)["pypto_autosync"] is True


@pytest.mark.parametrize("extra", [["--automatic", "--scope", "k"], ["--automatic", "--check-retained"], []])
def test_command_audit_refuses_ambiguous_mode_before_output(tmp_path, extra):
    output = tmp_path / "not_created"
    argv = [
        "--input",
        str(tmp_path / "not_read"),
        "--function",
        "kernel",
        "--parameters",
        "{}",
        "--shape-values",
        "{}",
        "--block-index",
        "0",
        "--output",
        str(output),
        *extra,
    ]
    with pytest.raises(SystemExit) as error:
        parse_arguments(argv)
    assert error.value.code == 2 and not output.exists()


@pytest.mark.parametrize("automatic", [False, True])
def test_command_audit_mode_is_explicit_and_does_not_create_output(tmp_path, automatic):
    output = tmp_path / "not_created"
    argv = [
        "--input",
        str(tmp_path / "not_read"),
        "--function",
        "kernel",
        "--parameters",
        "{}",
        "--shape-values",
        "{}",
        "--block-index",
        "0",
        "--output",
        str(output),
    ]
    argv += ["--automatic"] if automatic else ["--scope", "k"]
    args = parse_arguments(argv)
    assert args.automatic == automatic and args.check_retained is False
    assert not output.exists()


def test_historical_physical_audit_does_not_fabricate_a_logical_baseline():
    original, _ = eventful_fixture(1)
    baseline = logical_plan(original)
    candidate = logical_plan(original, automatic=True)
    with passes.PassContext([]):
        old = passes.lower_sync()(baseline)
        new = passes.lower_sync()(candidate)
    summary = execution_case(
        original,
        [
            (None, next(iter(old.functions.values()))),
            (next(iter(candidate.functions.values())), next(iter(new.functions.values()))),
        ],
        {3: 1, 4: True},
        {},
        BASES,
        0,
    )
    assert summary["actual_token_all_event_order_preserved"] is None
    assert summary["actual_token_order_checked_by_arm"] == [False, True]
    payloads = summary["payloads"]
    assert isinstance(payloads, int) and payloads > 0


def test_top_down_region_discovery_and_guarded_exact_if():
    span = ir.Span.unknown()

    def ci(number):
        return ir.ConstInt(number, ir.DataType.INDEX, span)

    def tup(values):
        return ir.MakeTuple([ci(v) for v in values], span)

    def call(name, args, result=None):
        return ir.Call(ir.get_op(name), args, result or ir.VoidType(), span)

    def payload(name, args):
        return ir.EvalStmt(call(name, args), span)

    # 1. Nested 2-level sequential ForStmt nest inside a dynamic WhileStmt:
    #    top-down discovery must promote the enclosing 2-level ForStmt nest once,
    #    retiring the leaf-only heuristic.
    gm = ir.TensorType([2, 8], ir.DataType.FP32)
    src = ir.Var("src", gm, span)
    out = ir.Var("out", gm, span)
    ub = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    x = ir.Var("x", ub, span)
    y = ir.Var("y", ub, span)
    cond_flag = ir.Var("flag", ir.ScalarType(ir.DataType.BOOL), span)
    i_var = ir.Var("outer_i", ir.ScalarType(ir.DataType.INDEX), span)
    j_var = ir.Var("inner_j", ir.ScalarType(ir.DataType.INDEX), span)
    inner_loop = ir.ForStmt(
        j_var,
        ci(0),
        ci(2),
        ci(1),
        [],
        ir.ControlFlowBody([payload("buffer.abs", [x, y])], [], span),
        [],
        span,
    )
    outer_exact_nest = ir.ForStmt(
        i_var,
        ci(0),
        ci(2),
        ci(1),
        [],
        ir.ControlFlowBody([inner_loop], [], span),
        [],
        span,
    )
    while_wrapper = ir.WhileStmt(
        cond_flag,
        [],
        ir.ControlFlowBody([outer_exact_nest], [], span),
        [],
        span,
    )
    mixed_fn = ir.Function(
        "nested_exact_in_while",
        [src, cond_flag, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(x, call("buffer.alloc", [tup([]), ci(0)], ub), span),
                ir.AssignStmt(y, call("buffer.alloc", [tup([]), ci(128)], ub), span),
                payload("buffer.load", [src, tup([0, 0]), tup([2, 8]), x]),
                while_wrapper,
                payload("buffer.store", [y, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    analysis = inspect(mixed_fn)
    ready = [a for a in analysis["child_attempts"] if a["stage"] == "logical_export_ready"]
    assert len(ready) == 1 and ready[0]["scope"] is outer_exact_nest
    assert [c["scope"] for c in analysis["children"]] == [outer_exact_nest]
    mixed_prog = ir.Program([mixed_fn], "MixedNestedWhile", span)
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        mixed_logical = passes.insert_sync()(mixed_prog)
        mixed_physical = passes.lower_sync()(mixed_logical)
    assert dict(next(iter(mixed_logical.functions.values())).attrs)["autosync_retained_child_count"] == 1
    assert dict(next(iter(mixed_physical.functions.values())).attrs)["pypto_autosync"] is True

    # 2. Guarded statically-resolved IfStmt inside Exact (`autosync_policy="exact"`):
    #    provably true branch (`i_var < 4` in loop 0..2) must remain 100% Exact and lower cleanly.
    dead_store = payload("buffer.load", [src, tup([0, 0]), tup([2, 8]), y])
    guarded_fn = ir.Function(
        "guarded_exact_if",
        [src, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(x, call("buffer.alloc", [tup([]), ci(0)], ub), span),
                ir.AssignStmt(y, call("buffer.alloc", [tup([]), ci(128)], ub), span),
                payload("buffer.load", [src, tup([0, 0]), tup([2, 8]), x]),
                ir.ForStmt(
                    i_var,
                    ci(0),
                    ci(2),
                    ci(1),
                    [],
                    ir.ControlFlowBody(
                        [
                            ir.IfStmt(
                                ir.Lt(i_var, ci(4), ir.DataType.BOOL, span),
                                ir.ControlFlowBody([payload("buffer.abs", [x, y])], [], span),
                                ir.ControlFlowBody([dead_store], [], span),
                                [],
                                span,
                            ),
                        ],
                        [],
                        span,
                    ),
                    [],
                    span,
                ),
                payload("buffer.store", [y, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    program = ir.Program([guarded_fn], "GuardedExactIf", span)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_disjoint_gm=True, autosync_policy="exact"
    ):
        physical = next(iter(passes.realize_sync()(program).functions.values()))
    assert dict(physical.attrs)["pypto_autosync"] is True
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_disjoint_gm=True, autosync_policy="conservative_prefix"
    ):
        unified_physical = next(iter(passes.realize_sync()(program).functions.values()))
    assert dict(unified_physical.attrs)["pypto_autosync"] is True


def _ddr_store_child_program(caller_kind, *, alias=False):
    span = ir.Span.unknown()
    idx = ir.DataType.INDEX

    def ci(v):
        return ir.ConstInt(v, idx, span)

    def tup(vals):
        return ir.MakeTuple([ci(v) for v in vals], span)

    vec_t = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    gm_t = ir.TensorType([2, 8], ir.DataType.FP32)

    src = ir.Var("src", gm_t, span)
    out = ir.Var("out", gm_t, span)
    cond = ir.Var("cond", ir.ScalarType(ir.DataType.BOOL), span)
    n = ir.Var("n", ir.ScalarType(idx), span)
    n_alias = ir.Var("n_alias", ir.ScalarType(idx), span)
    k = ir.Var("k", ir.ScalarType(idx), span)
    x = ir.Var("x", vec_t, span)
    y = ir.Var("y", vec_t, span)

    # Sequential child loop using parent scalar param `n`, `Var`-to-`Var` alias `n_alias = n`,
    # and performing a DDR store.
    child = ir.ForStmt(
        k,
        n,
        ci(4),
        ci(1),
        [],
        ir.ControlFlowBody(
            [
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.load"), [src, tup([0, 0]), tup([2, 8]), x], ir.VoidType(), span
                    ),
                    span,
                ),
                ir.IfStmt(
                    ir.Gt(n_alias, ci(0), ir.DataType.BOOL, span),
                    ir.ControlFlowBody(
                        [ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [x, y], ir.VoidType(), span), span)],
                        [],
                        span,
                    ),
                    ir.ControlFlowBody(span),
                    [],
                    span,
                ),
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.store"), [y, tup([0, 0]), tup([2, 8]), out], ir.VoidType(), span
                    ),
                    span,
                ),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    # WhileStmt forces MixedCompose + automatic child discovery instead of whole-function Exact.
    while_stmt = ir.WhileStmt(
        cond,
        [],
        ir.ControlFlowBody(
            [
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.load"), [src, tup([0, 0]), tup([2, 8]), x], ir.VoidType(), span
                    ),
                    span,
                ),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    worker = ir.Function(
        "worker_ddr_store_child",
        [src, (out, ir.ParamDirection.InOut), cond, n],
        [out.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(n_alias, n, span),
                ir.AssignStmt(x, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(0)], vec_t, span), span),
                ir.AssignStmt(y, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(128)], vec_t, span), span),
                while_stmt,
                child,
                ir.ReturnStmt([out], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.AIV,
        level=ir.Level.AIV,
        role=ir.Role.SubWorker,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    gv_worker = ir.GlobalVar(worker.name)
    entry_src = ir.Var("e_src", gm_t, span)
    entry_out = ir.Var("e_out", gm_t, span)
    called_res = ir.Var("called_res", out.type, span)
    entry = ir.Function(
        "entry_caller",
        [entry_src, (entry_out, ir.ParamDirection.InOut)],
        [entry_out.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(
                    called_res,
                    ir.Call(
                        gv_worker,
                        [entry_src, entry_src if alias else entry_out, ir.ConstBool(False, span), ci(2)],
                        out.type,
                        span,
                    ),
                    span,
                ),
                ir.ReturnStmt([called_res], span),
            ],
            span,
        ),
        span,
        type=caller_kind,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return worker, entry, ir.Program([worker, entry], "DdrStoreChild", span)


def test_parent_scalar_parameter_and_var_alias_promote_disjoint_gm_ddr_store_child():
    worker, _, prog = _ddr_store_child_program(ir.FunctionType.Opaque)
    name = worker.name
    with passes.PassContext([], autosync_disjoint_gm=True, autosync_policy="conservative_prefix"):
        logical = passes.insert_sync()(prog)
        optimized = passes.optimize_sync()(logical)
    with passes.PassContext([], autosync_disjoint_gm=True):
        physical_3pass = passes.lower_sync()(optimized)
        archived = ir.deserialize(ir.serialize(optimized))
        physical_standalone = passes.lower_sync()(archived)
    with passes.PassContext([], autosync_disjoint_gm=False):
        physical_may_alias = passes.lower_sync()(archived)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_disjoint_gm=True, autosync_policy="conservative_prefix"
    ):
        physical_1pass = passes.realize_sync()(prog)

    log_fn = optimized.get_function(name)
    assert "autosync_required_isolated_gm_formals" not in log_fn.attrs
    for result in (physical_standalone, physical_may_alias, physical_1pass):
        ir.assert_structural_equal(physical_3pass[name].body, result[name].body, enable_auto_mapping=True)
    for result in (physical_3pass, physical_may_alias, physical_1pass):
        phys = result[name]
        assert phys.attrs["pypto_autosync"]
        for out_base in (0, 32, 64, 1 << 20):
            check_closed_commands(
                log_fn,
                phys,
                {2: False, 3: 2},
                range(6),
                tensor_bases={0: 0, 1: out_base},
                compare_commands=False,
                hardware_source=worker,
            )


def test_retained_ddr_child_revalidates_disjoint_geometry_after_serialization():
    worker, _, program = _ddr_store_child_program(ir.FunctionType.Orchestration)
    _, aliased, _ = _ddr_store_child_program(ir.FunctionType.Orchestration, alias=True)
    name = worker.name
    isolated_attr = "autosync_required_isolated_gm_formals"
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_disjoint_gm=True, autosync_policy="conservative_prefix"
    ):
        logical = passes.optimize_sync()(passes.insert_sync()(program))
        archived = ir.deserialize(ir.serialize(logical))
        staged = passes.lower_sync()(archived)
        one_pass = passes.realize_sync()(program)

    token_fn = archived[name]
    assert token_fn.attrs["autosync_retained_child_count"] == 1
    assert token_fn.attrs[isolated_attr] == [0, 1]
    for result in (staged, one_pass):
        assert result[name].attrs["pypto_autosync"]
        check_closed_commands(
            token_fn,
            result[name],
            {2: False, 3: 2},
            range(6),
            tensor_bases={0: 0, 1: 1 << 20},
            compare_commands=False,
            hardware_source=worker,
        )
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_disjoint_gm=True, autosync_policy="conservative_prefix"
    ):
        aliased_program = ir.Program([worker, aliased], "AliasedNewPlan", worker.span)
        aliased_logical = passes.optimize_sync()(passes.insert_sync()(aliased_program))[name]
        aliased_one_pass = passes.realize_sync()(aliased_program)[name]
    assert aliased_one_pass.attrs["pypto_autosync"]
    check_closed_commands(
        aliased_logical,
        aliased_one_pass,
        {2: False, 3: 2},
        range(6),
        tensor_bases={0: 0, 1: 0},
        compare_commands=False,
        hardware_source=worker,
    )
    with passes.PassContext([], autosync_disjoint_gm=False), pytest.raises(ValueError, match="GM separation"):
        passes.lower_sync()(archived)
    rebound = ir.Program([token_fn, aliased], "AliasedCaller", worker.span)
    with passes.PassContext([], autosync_disjoint_gm=True), pytest.raises(ValueError, match="GM separation"):
        passes.lower_sync()(rebound)

    # Older child recipes could say "geometry" without recording independent
    # formal requirements. Current actuals must prove that legacy premise too.
    legacy_attrs = dict(token_fn.attrs)
    del legacy_attrs[isolated_attr]
    legacy = clone(token_fn, attrs=legacy_attrs)
    caller = archived.get_function("entry_caller")
    legacy_good = ir.Program([legacy, caller], "LegacyGeometry", worker.span)
    legacy_bad = ir.Program([legacy, aliased], "AliasedLegacyGeometry", worker.span)
    with passes.PassContext([], autosync_disjoint_gm=True):
        ir.assert_structural_equal(staged[name].body, passes.lower_sync()(legacy_good)[name].body)
        with pytest.raises(ValueError, match="rebuild the logical sync plan"):
            passes.lower_sync()(legacy_bad)


def test_prescreen_skips_outer_loop_with_while_without_losing_inner_promotion():
    span = ir.Span.unknown()
    idx = ir.DataType.INDEX
    ci = lambda v: ir.ConstInt(v, idx, span)
    tup = lambda vals: ir.MakeTuple([ci(v) for v in vals], span)
    vec_t = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    gm_t = ir.TensorType([2, 8], ir.DataType.FP32)

    src = ir.Var("src", gm_t, span)
    out = ir.Var("out", gm_t, span)
    cond = ir.Var("cond", ir.ScalarType(ir.DataType.BOOL), span)
    x = ir.Var("x", vec_t, span)
    y = ir.Var("y", vec_t, span)
    outer_i = ir.Var("outer_i", ir.ScalarType(idx), span)
    inner_k = ir.Var("inner_k", ir.ScalarType(idx), span)

    # Eligible inner ForStmt inside a WhileStmt wrapped in an outer ForStmt.
    inner_child = ir.ForStmt(
        inner_k,
        ci(0),
        ci(2),
        ci(1),
        [],
        ir.ControlFlowBody(
            [
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.load"), [src, tup([0, 0]), tup([2, 8]), x], ir.VoidType(), span
                    ),
                    span,
                ),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [x, y], ir.VoidType(), span), span),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    outer_for = ir.ForStmt(
        outer_i,
        ci(0),
        ci(2),
        ci(1),
        [],
        ir.ControlFlowBody(
            [
                ir.WhileStmt(cond, [], ir.ControlFlowBody([inner_child], [], span), [], span),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    fn = ir.Function(
        "outer_for_wrapping_while",
        [src, (out, ir.ParamDirection.InOut), cond],
        [out.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(x, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(0)], vec_t, span), span),
                ir.AssignStmt(y, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(128)], vec_t, span), span),
                outer_for,
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.store"), [y, tup([0, 0]), tup([2, 8]), out], ir.VoidType(), span
                    ),
                    span,
                ),
                ir.ReturnStmt([out], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    analysis = inspect(fn)
    attempts = analysis["child_attempts"]
    # Outer loop containing WhileStmt must be skipped by pre-screen without attempting Bind/Analysis,
    # while inner eligible ForStmt inside WhileStmt is promoted cleanly.
    assert len(attempts) == 1
    assert attempts[0]["scope"] is inner_child
    assert attempts[0]["stage"] == "logical_export_ready"

    # Outer loop containing only WhileStmt with no inner ForStmt builds zero SyncRegionBindings index.
    empty_outer = ir.ForStmt(
        outer_i,
        ci(0),
        ci(2),
        ci(1),
        [],
        ir.ControlFlowBody(
            [
                ir.WhileStmt(
                    cond,
                    [],
                    ir.ControlFlowBody(
                        [
                            ir.EvalStmt(
                                ir.Call(
                                    ir.get_op("buffer.load"),
                                    [src, tup([0, 0]), tup([2, 8]), x],
                                    ir.VoidType(),
                                    span,
                                ),
                                span,
                            ),
                        ],
                        [],
                        span,
                    ),
                    [],
                    span,
                ),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    no_inner_fn = clone(
        fn,
        body=ir.SeqStmts(
            [
                ir.AssignStmt(x, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(0)], vec_t, span), span),
                ir.AssignStmt(y, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(128)], vec_t, span), span),
                empty_outer,
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.store"), [y, tup([0, 0]), tup([2, 8]), out], ir.VoidType(), span
                    ),
                    span,
                ),
                ir.ReturnStmt([out], span),
            ],
            span,
        ),
    )
    no_inner_analysis = inspect(no_inner_fn)
    assert no_inner_analysis["child_attempts"] == []
    assert no_inner_analysis["cost"]["child_index_nodes"] == 0


def test_local_only_and_readonly_children_receive_caller_bounds_without_disjoint_gm():
    span = ir.Span.unknown()
    idx = ir.DataType.INDEX
    ci = lambda v: ir.ConstInt(v, idx, span)
    tup = lambda vals: ir.MakeTuple([ci(v) for v in vals], span)
    vec_t = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    gm_t = ir.TensorType([2, 8], ir.DataType.FP32)

    src = ir.Var("src", gm_t, span)
    out = ir.Var("out", gm_t, span)
    n = ir.Var("n", ir.ScalarType(idx), span)
    x = ir.Var("x", vec_t, span)
    y = ir.Var("y", vec_t, span)
    k = ir.Var("k", ir.ScalarType(idx), span)

    # Child loop uses caller-bounded `n` in [2, 2] (`range(n, 4)`) and reads GM `src` (readonly external effect).
    child = ir.ForStmt(
        k,
        n,
        ci(4),
        ci(1),
        [],
        ir.ControlFlowBody(
            [
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.load"), [src, tup([0, 0]), tup([2, 8]), x], ir.VoidType(), span
                    ),
                    span,
                ),
                ir.EvalStmt(ir.Call(ir.get_op("buffer.abs"), [x, y], ir.VoidType(), span), span),
            ],
            [],
            span,
        ),
        [],
        span,
    )
    worker = ir.Function(
        "worker_caller_bounds_no_disjoint",
        [src, (out, ir.ParamDirection.InOut), n],
        [out.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(x, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(0)], vec_t, span), span),
                ir.AssignStmt(y, ir.Call(ir.get_op("buffer.alloc"), [tup([]), ci(128)], vec_t, span), span),
                child,
                ir.EvalStmt(
                    ir.Call(
                        ir.get_op("buffer.store"), [y, tup([0, 0]), tup([2, 8]), out], ir.VoidType(), span
                    ),
                    span,
                ),
                ir.ReturnStmt([out], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.AIV,
        level=ir.Level.AIV,
        role=ir.Role.SubWorker,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    gv_worker = ir.GlobalVar(worker.name)
    e_src = ir.Var("e_src", gm_t, span)
    e_out = ir.Var("e_out", gm_t, span)
    e_res = ir.Var("e_res", out.type, span)
    caller = ir.Function(
        "caller_entry",
        [e_src, (e_out, ir.ParamDirection.InOut)],
        [e_out.type],
        ir.SeqStmts(
            [
                ir.AssignStmt(e_res, ir.Call(gv_worker, [e_src, e_out, ci(2)], out.type, span), span),
                ir.ReturnStmt([e_res], span),
            ],
            span,
        ),
        span,
        type=ir.FunctionType.Opaque,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    prog = ir.Program([worker, caller], "CallerBoundsNoDisjointGm", span)

    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=False
    ):
        opt = passes.optimize_sync()(passes.insert_sync()(prog))
        p3 = passes.lower_sync()(opt)
        p1 = passes.realize_sync()(prog)

    log_fn = next(f for g, f in opt.functions.items() if g.name == "worker_caller_bounds_no_disjoint")
    # The caller bound now qualifies the complete exact region.
    assert "autosync_analysis_policy" not in log_fn.attrs
    for phys_prog in (p3, p1):
        pf = next(f for g, f in phys_prog.functions.items() if g.name == "worker_caller_bounds_no_disjoint")
        assert dict(pf.attrs)["pypto_autosync"] is True
        check_closed_commands(log_fn, pf, {2: 2}, range(6), compare_commands=False, hardware_source=worker)


@pytest.mark.parametrize("count", [None, 3], ids=["straight-line", "loop"])
def test_inline_entry_reuses_delivered_completions(count):
    # A GM store can occur inside a finite exact region. Repeated children
    # must still carry its completion into the next region.
    fn = vec_fixture(count=count, visits=2, view="overlap")
    analysis = inspect(fn)
    if count is None:
        (child,) = analysis["children"]
        assert child["scope"] is None and not child["services"]
    else:
        assert len(analysis["children"]) == 2
        assert any(len(c["services"]) < len(c["required_services"]) for c in analysis["children"])
    logical, physical = construct(fn)
    for output in (0, 1 << 20, 2 << 20):
        check_closed_commands(
            logical,
            physical,
            {},
            range(8),
            tensor_bases={0: 0, 1: 1 << 20, 2: output},
            compare_commands=False,
        )


@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint-loads", "aliased-loads"])
def test_inline_first_use_orders_prefetch_across_guarded_visits(overlap):
    # The first vector consumer of prefetched runs after the slice's internal
    # load-to-vector wait. The first load itself needs an entry barrier only
    # when its destination overlaps the prefetch.
    original = vec_fixture(view="overlap")
    span = original.span
    *allocs, load_x, abs_x, load_y, add, abs_z, store, ret = original.body.stmts
    root = load_x.expr.args[-1]
    idx = ir.DataType.INDEX

    def ci(value):
        return ir.ConstInt(value, idx, span)

    def payload(name, args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), args, ir.VoidType(), span), span)

    prefetched = ir.Var("prefetched", root.type, span)
    alloc = ir.AssignStmt(
        prefetched,
        ir.Call(
            ir.get_op("buffer.alloc"), [allocs[0].value.args[0], ci(0 if overlap else 3072)], root.type, span
        ),
        span,
    )
    prefetch = payload("buffer.load", [*load_x.expr.args[:-1], prefetched])
    consume = payload("buffer.add", [prefetched, *abs_z.expr.args])
    active = ir.Var("active", ir.ScalarType(ir.DataType.BOOL), span)
    trips = ir.Var("trips", ir.ScalarType(idx), span)
    branch = ir.IfStmt(
        active,
        ir.ControlFlowBody([load_x, abs_x, load_y, add, consume, store], [], span),
        ir.ControlFlowBody(span),
        [],
        span,
    )
    loop = ir.ForStmt(
        ir.Var("i", trips.type, span),
        ci(0),
        trips,
        ci(1),
        [],
        ir.ControlFlowBody([prefetch, branch], [], span),
        [],
        span,
    )
    fn = ir.Function(
        "guarded_prefetch",
        [*zip(original.params, original.param_directions, strict=True), active, trips],
        original.return_types,
        ir.SeqStmts([*allocs, alloc, loop, ret], span),
        span,
        type=original.func_type,
        ir_stage=original.ir_stage,
    )

    (child,) = inspect(fn)["children"]
    dma = ir.PipeType.MTE2
    assert (dma, dma) in child["required_services"] and (dma, ir.PipeType.V) in child["required_services"]
    assert ((dma, dma) in child["services"]) == overlap
    assert (dma, ir.PipeType.V) not in child["services"]
    logical, physical = construct(fn)
    for taken, count in ((True, 0), (False, 3), (True, 1), (True, 3)):
        _, commands = check_closed_commands(
            logical,
            physical,
            {3: taken, 4: count},
            range(8),
            tensor_bases={0: 0, 1: 1 << 20, 2: 2 << 20},
            compare_commands=False,
        )
        if taken:
            for start in range(0, len(commands.payloads), 7):
                complete = ("payload", start, "C")
                assert ((complete, ("payload", start + 1, "I")) in commands.order) == overlap
                assert (complete, ("payload", start + 5, "I")) in commands.order
