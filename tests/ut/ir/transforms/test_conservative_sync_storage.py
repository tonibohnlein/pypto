# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Storage-domain refinement is independent of structured may-dataflow."""

from itertools import product
from textwrap import indent

import pypto.language as pl
import pytest
from pypto import ir, passes, testing
from pypto._function_attrs import AUTOSYNC_FALLBACK_REASON_ATTR, PYPTO_AUTOSYNC_ATTR
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

from .sync_closed_command_oracle import (
    ClosedCommands,
    assert_payload_hazards,
    check_closed_commands,
    opname,
    without_local_barriers,
)
from .sync_logical_oracle import value
from .sync_matmul_oracle import hardware_reference, validate
from .sync_physical_oracle import checked_payload_calls
from .test_closed_prefix_sync import lower
from .test_conservative_sync_dataflow import conservative_fixture
from .test_implicit_sync_effects import independent_broadcasts
from .test_logical_sync_realization import verify
from .test_slot_sync_import import matrix_insert_fixture
from .test_vec_sync_analysis import vec_fixture

pytestmark = pytest.mark.usefixtures("ascend_backend")
SPAN = ir.Span.unknown()


def vec_insert_row_fixture(
    read_row, visits, *, partial=False, scalar_scan=False, source_kind="static", column=8
):
    fp32 = ir.DataType.FP32
    index = ir.DataType.INDEX

    def ci(number):
        return ir.ConstInt(number, index, SPAN)

    def tup(*values):
        return ir.MakeTuple([ci(v) for v in values], SPAN)

    def payload(name, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), SPAN), SPAN)

    def alloc(name, rows, address, *, cols=8, valid_columns=None):
        valid = cols if valid_columns is None else valid_columns
        ty = ir.BufferType([rows, cols], fp32, ir.MemorySpace.Vec, valid_shape=[rows, valid])
        var = ir.Var(name, ty, SPAN)
        allocation = ir.Call(ir.get_op("buffer.alloc"), [tup(), ci(address)], ty, SPAN)
        return var, ir.AssignStmt(var, allocation, SPAN)

    source_columns = 8 if source_kind == "static" else 16
    input_type = ir.TensorType([1, source_columns], fp32)
    input_row = ir.Var("input_row", input_type, SPAN)
    source, source_alloc = alloc("source", 1, 0, cols=source_columns, valid_columns=7 if partial else 8)
    # A wider table makes a missing origin, row-pitch term or column term
    # observable. Insertion (1, 8) touches bytes [192, 224); the next 32
    # bytes are in the table's enclosure but are independent.
    table, table_alloc = alloc("table", 3, 64, cols=24)
    row, row_alloc = alloc("row", 1, 192 + read_row * 32)
    result, result_alloc = alloc("result", 1, 384)
    definitions = [source_alloc, table_alloc, row_alloc, result_alloc]
    full_source = source
    view_setup = []
    if partial:
        full_source, definition = alloc("source_full_view", 1, 0)
        definitions.append(definition)
    if source_kind != "static":
        # A load initializes the physical row. A metadata command shrinks
        # the parent before the original TINSERT cut. The explicitly typed
        # view still denotes its own immutable eight valid columns.
        parent_type = ir.BufferType([1, source_columns], fp32, ir.MemorySpace.Vec, valid_shape=[-1, -1])
        parent = ir.Var("parent", parent_type, SPAN)
        allocation = ir.Call(ir.get_op("buffer.alloc"), [tup(1, source_columns), ci(0)], parent_type, SPAN)
        definitions[0] = ir.AssignStmt(parent, allocation, SPAN)
        full_source = parent
        view_setup.append(payload("buffer.set_validshape", parent, tup(1, 7)))
        if source_kind in ("static_view", "mutated_view"):
            subview = ir.Call(ir.get_op("buffer.subview"), [parent, tup(0, 0), tup(1, 8)], source.type, SPAN)
            view_setup.append(ir.AssignStmt(source, subview, SPAN))
            if source_kind == "mutated_view":
                view_setup.append(payload("buffer.set_validshape", source, tup(1, 7)))
        elif source_kind == "implicit_alias":
            view_setup.append(ir.AssignStmt(source, parent, SPAN))
        else:
            source = parent
    load = payload("buffer.load", input_row, tup(0, 0), tup(1, 8), row)
    load_source = payload("buffer.load", input_row, tup(0, 0), tup(1, source_columns), full_source)
    statements = [
        load,
        load_source,
        *view_setup,
        payload("buffer.insert", source, ci(1), ci(column), table),
        payload("buffer.adds", row, ir.ConstFloat(1.0, fp32, SPAN), result)
        if scalar_scan
        else payload("buffer.abs", row, result),
    ]
    if scalar_scan:
        ty = ir.ScalarType(fp32)
        scalar = ir.Var("scalar", ty, SPAN)
        read = ir.Call(ir.get_op("buffer.read"), [row, tup(0, 0)], ty, SPAN)
        statements.append(ir.AssignStmt(scalar, read, SPAN))
    if visits is not None:
        loop = ir.ForStmt(
            ir.Var("visit", ir.ScalarType(index), SPAN),
            ci(0),
            ci(visits),
            ci(1),
            [],
            ir.ControlFlowBody([*statements], [], SPAN),
            [],
            SPAN,
        )
        statements = [loop]
    return ir.Function(
        "insert_row",
        [input_row],
        [],
        ir.SeqStmts(
            [*definitions, *statements, ir.ReturnStmt([], SPAN)],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def insert_vector_barrier_after_row_write(function):
    class InsertBarrier(ir.IRMutator):
        def visit_eval_stmt(self, op):
            call = op.expr
            if isinstance(call, ir.Call) and call.op.name == opname("buffer.insert"):
                barrier = ir.Call(ir.get_op("system.bar_v"), [], {"core_type": "aiv"}, ir.VoidType(), op.span)
                return ir.SeqStmts([op, ir.EvalStmt(barrier, op.span)], op.span)
            return op

    return InsertBarrier().visit_function(function)


@pytest.mark.parametrize("read_row", [0, 1])
@pytest.mark.parametrize("visits", [None, 0, 1, 3])
def test_vec_insert_row_demands_follow_placed_bytes(read_row, visits):
    original = vec_insert_row_fixture(read_row, visits)
    with passes.PassContext(
        [], autosync_disjoint_gm=False, enable_pypto_autosync=True, autosync_policy="conservative_prefix"
    ):
        logical = testing.insert_conservative_prefixes(original)
        physical = lower(logical)
        program = ir.Program([original], "VecInsertRow", SPAN)
        production = passes.realize_sync()(program).get_function(original.name)
    assert production.attrs[PYPTO_AUTOSYNC_ATTR]
    original_commands = ClosedCommands(original, {}, range(8))
    original_commands.run()
    for emitted in (physical, production):
        before, after = check_closed_commands(logical, emitted, {}, compare_commands=False)
        assert before.payloads == original_commands.payloads
        if visits == 3:
            assert after.reuses  # The oracle checked consumption before republication.
        order = after.order
        for i in range(2, len(before.payloads), 4):
            _, _, _, written = before.payloads[i]
            _, _, read, _ = before.payloads[i + 1]
            assert bool(written & read) == (read_row == 0)
            assert ((("payload", i, "C"), ("payload", i + 1, "I")) in order) == (read_row == 0)
    if visits is None and read_row == 0:
        mutant = ClosedCommands(without_local_barriers(physical, ir.PipeType.V), {}, range(8))
        broken_order = mutant.run()
        assert mutant.payloads == original_commands.payloads
        with pytest.raises(AssertionError, match="unordered physical-byte conflict"):
            assert_payload_hazards(original_commands.payloads, broken_order)
    if visits is None and read_row == 1:
        # Restore the incumbent barrier at the same cut and compare both
        # directions of the completion delta on identical payloads and views.
        mutant = ClosedCommands(insert_vector_barrier_after_row_write(physical), {}, range(8))
        baseline = mutant.run()
        assert mutant.payloads == after.payloads == original_commands.payloads
        assert mutant.descriptors == after.descriptors == original_commands.descriptors

        def completion_pairs(relations):
            return {
                (a, b)
                for a, b in relations
                if a[0] == "payload" and a[2] == "C" and b[0] == "payload" and b[2] == "I"
            }

        assert completion_pairs(baseline) - completion_pairs(order) == {
            (("payload", 2, "C"), ("payload", 3, "I"))
        }
        assert not completion_pairs(order) - completion_pairs(baseline)


def test_unaligned_vec_insert_keeps_conservative_destination():
    original = vec_insert_row_fixture(1, None, partial=True)
    with passes.PassContext([], autosync_disjoint_gm=False):
        physical = lower(testing.insert_conservative_prefixes(original))
    # A seven-element source uses the masked native variant. The aligned
    # one-row contract cannot certify this cut.
    commands = ClosedCommands(physical, {}, range(8))
    assert (("payload", 2, "C"), ("payload", 3, "I")) in commands.run()
    assert commands.barriers == 1


def test_unaligned_vec_insert_column_declines_ownership():
    original = vec_insert_row_fixture(1, None, scalar_scan=True, column=1)
    program = ir.Program([original], "UnalignedColumn", SPAN)
    with passes.PassContext(
        [], autosync_disjoint_gm=False, enable_pypto_autosync=True, autosync_policy="conservative_prefix"
    ):
        emitted = passes.realize_sync()(program).get_function(original.name)
    assert emitted.attrs[PYPTO_AUTOSYNC_ATTR] is False
    assert "ND Vec insertion geometry" in emitted.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("read_row", [0, 1])
def test_exact_finite_vec_insert_shares_the_placed_row_contract(read_row):
    original = vec_insert_row_fixture(read_row, None, scalar_scan=True)
    program = ir.Program([original], "FiniteVecInsertRow", SPAN)
    with passes.PassContext(
        [], autosync_disjoint_gm=False, enable_pypto_autosync=True, autosync_policy="conservative_prefix"
    ):
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
        finite = next(attempt for attempt in report["attempts"] if attempt["candidate"] == "exact finite Vec")
        assert finite["stage"] == "ready", finite
        physical = lower(finite["logical"])
    memory = {("gm", byte): 0.0 for byte in range(32)}
    source = ClosedCommands(original, {}, range(8), scalar_memory=memory)
    source.run()
    commands = ClosedCommands(physical, {}, range(8), scalar_memory=memory)
    order = commands.run()
    assert commands.payloads == source.payloads
    assert_payload_hazards(source.payloads, order)
    assert ((("payload", 2, "C"), ("payload", 3, "I")) in order) == (read_row == 0)


@pytest.mark.parametrize(
    "source_kind,refusal",
    [
        ("static_view", None),
        ("dynamic", "static-valid"),
        ("mutated_view", "cannot change static valid dimension"),
        ("implicit_alias", "implicit alias"),
    ],
)
def test_vec_insert_validity_follows_its_descriptor_at_the_cut(source_kind, refusal):
    original = vec_insert_row_fixture(1, None, scalar_scan=True, source_kind=source_kind)
    program = ir.Program([original], "VecInsertValidity", SPAN)
    with passes.PassContext(
        [], autosync_disjoint_gm=False, enable_pypto_autosync=True, autosync_policy="conservative_prefix"
    ):
        report = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
    finite = next(attempt for attempt in report["attempts"] if attempt["candidate"] == "exact finite Vec")
    if refusal is None:
        assert finite["stage"] == "ready", finite
        # The source view's eight valid columns, rather than the 16-column
        # physical capacity, end immediately before the following TADDS input.
        assert all((2, 3) not in case["demands"] for case in finite["mathematics"]["cases"])
    else:
        assert finite["stage"] == "analysis"
        assert refusal in finite["reason"]


def fixture(addresses=(0, 128, 64), *, unknown=False, same_gm_root=False, shared_gm_formals=()):
    def ci(number):
        return ir.ConstInt(number, ir.DataType.INDEX, SPAN)

    def tup(values):
        return ir.MakeTuple([ci(v) for v in values], SPAN)

    def call(name, args, result=None):
        return ir.Call(ir.get_op(name), args, result or ir.VoidType(), SPAN)

    def payload(name, args):
        return ir.EvalStmt(call(name, args), SPAN)

    shared = ir.MemRef(ir.Var("shared_gm_base", ir.PtrType(), SPAN), 0, 64, SPAN)
    a, b, out = [
        ir.Var(
            name, ir.TensorType([2, 8], ir.DataType.FP32, shared if i in shared_gm_formals else None), SPAN
        )
        for i, name in enumerate(("a", "b", "out"))
    ]
    local = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    x, z, y = [ir.Var(name, local, SPAN) for name in ("x", "z", "y")]
    definitions = [
        ir.AssignStmt(v, call("buffer.alloc", [tup([]), ci(address)], local), SPAN)
        for v, address in zip((x, z, y), addresses, strict=True)
    ]
    if unknown:
        definitions[-1] = ir.AssignStmt(y, call("buffer.alloc", [tup([])], local), SPAN)
    return ir.Function(
        "storage_domains",
        [a, b, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                *definitions,
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                payload("buffer.abs", [x, z]),
                payload("buffer.load", [b, tup([0, 0]), tup([2, 8]), y]),
                payload("buffer.store", [z, tup([0, 0]), tup([2, 8]), a if same_gm_root else out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def analyze(function, disjoint=False):
    with passes.PassContext([], autosync_disjoint_gm=disjoint):
        return testing.analyze_conservative_sync(function)


def domains_for(summary, space):
    return [domain for domain in summary["storage_domains"] if domain["space"] == space]


@pytest.mark.parametrize("address,conflict", [(64, False), (96, True), (128, True), (192, False)])
def test_half_open_local_enclosures_preserve_only_possible_overlap(address, conflict):
    original = fixture((0, 128, address))
    verify(original)
    summary = analyze(original)
    # The earlier V write occupies bytes [128,192); a new MTE2 destination
    # overlaps exactly when its independent 64-byte enclosure intersects it.
    assert (ir.PipeType.V in summary["sites"][2]["source_pipes"]) == conflict
    assert all(not domain["exact_selector"] for domain in summary["storage_domains"])


def test_transitive_enclosure_overlap_is_coarsened_soundly():
    summary = analyze(fixture((0, 64, 32)))
    local = domains_for(summary, "Vec")
    assert len(local) == 1 and tuple(local[0]["enclosure"]) == (0, 128)
    assert ir.PipeType.V in summary["sites"][2]["source_pipes"]


def test_unknown_local_geometry_remains_a_space_wildcard():
    summary = analyze(fixture(unknown=True))
    assert any(
        effect["space"] == "Vec" and effect["domain"] == 0 for effect in summary["sites"][2]["effects"]
    )
    assert ir.PipeType.V in summary["sites"][2]["source_pipes"]


@pytest.mark.parametrize("disjoint", [False, True])
@pytest.mark.parametrize("same_root", [False, True])
def test_gm_root_independence_requires_the_supplied_contract(disjoint, same_root):
    summary = analyze(fixture(same_gm_root=same_root), disjoint)
    # Local source z is separate from both MTE2 destinations. Thus the MTE2
    # prerequisite at the final store is solely the GM read/write possibility.
    # When disjoint=True and same_root=True, Site 1 (MTE2->V) already completed
    # Site 0's read of GM `a` and Site 2 only touches disjoint GM `b`, so V->MTE3
    # transitively covers Site 0 without re-emitting MTE2->MTE3.
    assert (ir.PipeType.MTE2 in summary["sites"][3]["required_source_pipes"]) == (not disjoint or same_root)
    assert (ir.PipeType.MTE2 in summary["sites"][3]["source_pipes"]) == (not disjoint)
    assert bool(domains_for(summary, "DDR")) == disjoint


def test_static_storage_classification_does_not_change_original_input():
    original = fixture()
    before = ir.serialize(original)
    first, second = analyze(original), analyze(original)
    assert ir.serialize(original) == before
    assert first["storage_domains"] == second["storage_domains"]
    assert first["cost"]["conflict_queries"] > 0


def test_distinct_gm_parameters_with_shared_allocation_do_not_become_disjoint():
    summary = analyze(fixture(shared_gm_formals=(0, 1, 2)), disjoint=True)
    assert len(domains_for(summary, "DDR")) == 1
    assert ir.PipeType.MTE2 in summary["sites"][3]["source_pipes"]


@pytest.mark.parametrize(
    "shared_formals",
    [
        pytest.param((), id="distinct-placed-roots"),
        pytest.param((1, 2), id="reader-and-writer-share-base"),
        pytest.param((0, 1), id="shared-base-also-conflicts-with-other-roots"),
    ],
)
def test_caller_proved_gm_classes_respect_placed_bases(shared_formals):
    leaf = fixture(shared_gm_formals=shared_formals)
    tensor = ir.TensorType([2, 8], ir.DataType.FP32)
    first, second, output = [ir.Var(name, tensor, SPAN) for name in ("first", "second", "output")]
    shape = ir.MakeTuple(list(tensor.shape), SPAN)
    create = ir.get_op("tensor.create")
    call = ir.Call(ir.GlobalVar(leaf.name), [first, second, output], tensor, SPAN)
    dispatch = ir.Function(
        "dispatch",
        [(output, ir.ParamDirection.InOut)],
        [],
        ir.SeqStmts(
            [
                ir.AssignStmt(first, ir.Call(create, [shape], tensor, SPAN), SPAN),
                ir.AssignStmt(second, ir.Call(create, [shape], tensor, SPAN), SPAN),
                ir.EvalStmt(call, SPAN),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.Orchestration,
    )
    program = ir.Program([leaf, dispatch], "PlacedGmBases", SPAN)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=False,
    ):
        realized = passes.realize_sync()(program).get_function(leaf.name)

    assert realized.attrs[PYPTO_AUTOSYNC_ATTR]
    # The second load has no local dependency on the store. Once two
    # caller-proved classes share one placed base, loads from that base
    # must conservatively conflict with the store even at a different base.
    bases = dict.fromkeys(shared_formals, 0x8000)
    before = ClosedCommands(leaf, {}, range(8), tensor_bases=bases)
    before.run()
    after = ClosedCommands(realized, {}, range(8), tensor_bases=bases)
    order = after.run()
    assert after.payloads == before.payloads
    assert (("payload", 0, "C"), ("payload", 1, "I")) in order
    assert (("payload", 1, "C"), ("payload", 3, "I")) in order
    assert ((("payload", 2, "C"), ("payload", 3, "I")) in order) == bool(shared_formals)


def paired_gm_stores(
    column_delta,
    *,
    distinct_formals=False,
    repeated=False,
    nested_moduli=(),
    partitioned=False,
    worker_translation=None,
):
    fp, idx = ir.DataType.FP32, ir.DataType.INDEX
    columns = 320 if partitioned or worker_translation else 64 if repeated else 128
    tensor = ir.TensorType([8 if nested_moduli or worker_translation else 2, columns], fp)
    out = ir.Var("out", tensor, SPAN)
    other = ir.Var("other", tensor, SPAN) if distinct_formals else out
    local = ir.BufferType([2, 16], fp, ir.MemorySpace.Vec)
    x, y = [ir.Var(name, local, SPAN) for name in ("x", "y")]
    i = ir.Var("i", ir.ScalarType(idx), SPAN)

    def ci(n):
        return ir.ConstInt(n, idx, SPAN)

    def tup(*values):
        return ir.MakeTuple([ci(v) if isinstance(v, int) else v for v in values], SPAN)

    def call(op, args, result=None):
        return ir.Call(ir.get_op(op), args, result or ir.VoidType(), SPAN)

    def payload(op, *args):
        return ir.EvalStmt(call(op, list(args)), SPAN)

    params = [(out, ir.ParamDirection.InOut)]
    if distinct_formals:
        params.append((other, ir.ParamDirection.InOut))
    definitions = [
        ir.AssignStmt(v, call("buffer.alloc", [tup(), ci(addr)], local), SPAN)
        for v, addr in [(x, 0), (y, 128)]
    ]
    first_col = ir.Mul(i, ci(16), idx, SPAN) if repeated else ci(0)
    if partitioned:
        block = ir.Var("block", ir.ScalarType(idx), SPAN)
        definitions.append(ir.AssignStmt(block, call("buffer.get_block_idx", [], block.type), SPAN))
        first_col = ir.Add(ir.Mul(block, ci(64), idx, SPAN), first_col, idx, SPAN)
    second_col = ir.Add(first_col, ci(column_delta), idx, SPAN) if repeated else ci(column_delta)
    row = ci(0)
    if worker_translation:
        block = ir.Var("worker", ir.ScalarType(idx), SPAN)
        definitions.append(ir.AssignStmt(block, call("buffer.get_block_idx", [], block.type), SPAN))

        def translated(offset, divisor, source):
            # Build separate but structurally equal expressions for shared translations.
            digit = ir.FloorMod(ir.Add(source, ci(1), idx, SPAN), ci(divisor), idx, SPAN)
            return ir.Add(ir.Mul(digit, ci(64), idx, SPAN), offset, idx, SPAN)

        row = ir.Mul(ir.FloorDiv(block, ci(2), idx, SPAN), ci(2), idx, SPAN)
        first_col = translated(first_col, 4, block)
        second_source = ir.Add(block, i, idx, SPAN) if worker_translation == "mixed" else block
        second_divisor = 3 if worker_translation == "different" else 4
        second_col = translated(second_col, second_divisor, second_source)
    first_offset = tup(i, 0) if nested_moduli else tup(row, first_col)
    second_offset = tup(1, 0) if nested_moduli else tup(row, second_col)
    steps = [
        payload("buffer.full", ir.ConstFloat(1.0, fp, SPAN), x),
        payload("buffer.full", ir.ConstFloat(2.0, fp, SPAN), y),
        payload("buffer.store", x, first_offset, tup(2, 16), out),
        payload("buffer.store", y, second_offset, tup(2, 16), other),
    ]
    if repeated or nested_moduli:
        for modulus in reversed(nested_moduli):
            guard = ir.Eq(ir.FloorMod(i, ci(modulus), idx, SPAN), ci(1), ir.DataType.BOOL, SPAN)
            arm = ir.SeqStmts([*steps], SPAN)
            steps = [
                ir.IfStmt(guard, ir.ControlFlowBody([arm], [], SPAN), ir.ControlFlowBody(SPAN), [], SPAN)
            ]
        body = ir.SeqStmts([*steps], SPAN)
        steps = [
            ir.ForStmt(
                i,
                ci(0),
                ci(4),
                ci(1 if nested_moduli else 2),
                [],
                ir.ControlFlowBody([body], [], SPAN),
                [],
                SPAN,
            )
        ]
    return ir.Function(
        "paired_gm_stores",
        params,
        [],
        ir.SeqStmts([*definitions, *steps, ir.ReturnStmt([], SPAN)], SPAN),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("block_index", [1, 2, 3, 4])
def test_common_nonlinear_worker_translation_preserves_original_gm_boundaries(block_index):
    source = paired_gm_stores(16, repeated=True, worker_translation="shared")
    result = testing.analyze_placed_sync(source, False, block_bounds=(1, 4))
    description = result.describe()
    output = next(i for i, domain in enumerate(description["storage"]) if domain["name"] == "out")
    translation = description["storage"][output]["invocation_translation"]
    assert translation["column_terms"] and translation["row_terms"]
    for region in description["regions"]:
        for site in region["sites"]:
            for access, interval in zip(site["accesses"], site["physical_intervals"], strict=True):
                if access[0] == output:
                    assert interval is None
    assert validate(source, result, block_index=block_index)["boundary_checks"]
    row = (block_index // 2) * 2
    column = ((block_index + 1) % 4) * 64
    assert result.boundary(output, row, column, block_index=block_index)["first_writer"] == (0, 0, 2)
    assert result.boundary(output, row, column, block_index=0) is None
    assert result.boundary(output, row, column) is None


@pytest.mark.parametrize(
    "translation,reason",
    [
        ("different", "common invocation translation"),
        ("mixed", "cannot mix with external coordinate geometry"),
    ],
)
def test_nonlinear_worker_translation_requires_one_form_for_all_accesses(translation, reason):
    source = paired_gm_stores(16, repeated=True, worker_translation=translation)
    with pytest.raises(ValueError, match=reason):
        testing.analyze_placed_sync(source, False, block_bounds=(1, 4))


def test_worker_translation_preserves_unknown_cross_formal_alias_hazards():
    source = paired_gm_stores(16, distinct_formals=True, worker_translation="shared")
    may_alias = testing.analyze_placed_sync(source, False, block_bounds=(1, 4))
    disjoint = testing.analyze_placed_sync(source, True, block_bounds=(1, 4))
    assert may_alias.precedes((0, 0, 2), True, (0, 0, 3), False)
    assert not disjoint.precedes((0, 0, 2), True, (0, 0, 3), False)
    assert may_alias.boundary(0, 0, 128, block_index=1) is None
    assert disjoint.boundary(0, 0, 128, block_index=1)["first_writer"] == (0, 0, 2)
    description = disjoint.describe()
    for region in description["regions"]:
        for site in region["sites"]:
            for access, interval in zip(site["accesses"], site["physical_intervals"], strict=True):
                if description["storage"][access[0]]["invocation_translation"] is not None:
                    assert interval is None


def _check_caller_gm_store_order(program, leaf, *, may_alias):
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=False,
    ):
        physical = passes.realize_sync()(program).get_function(leaf.name)

    assert physical.attrs[PYPTO_AUTOSYNC_ATTR]
    bases = {0: 0, 1: 0} if may_alias else None
    commands = ClosedCommands(physical, {}, range(8), tensor_bases=bases)
    order = commands.run()
    assert [pipe for _, pipe, _, _ in commands.payloads] == [ir.PipeType.V] * 2 + [ir.PipeType.MTE3] * 2
    assert ((("payload", 2, "C"), ("payload", 3, "I")) in order) == may_alias


@pytest.mark.parametrize(
    "scenario,may_alias",
    [
        ("distinct", False),
        ("shared-branch", True),
        ("shared-zero-trip", True),
        ("mixed-branch", False),
        ("opaque-branch", True),
        ("eight-roots", False),
        ("nine-roots", True),
    ],
)
def test_caller_gm_proof_requires_separation_from_every_loop_and_branch_origin(scenario, may_alias):
    leaf = paired_gm_stores(0, distinct_formals=True)
    tensor = leaf.params[0].type
    output, independent, alternative, opaque, joined, selected = [
        ir.Var(name, tensor, SPAN)
        for name in ("output", "independent", "alternative", "opaque", "joined", "selected")
    ]
    flag = ir.Var("flag", ir.ScalarType(ir.DataType.BOOL), SPAN)
    trip_count = ir.Var("trip_count", ir.ScalarType(ir.DataType.INDEX), SPAN)
    i = ir.Var("i", trip_count.type, SPAN)
    create = ir.Call(ir.get_op("tensor.create"), [ir.MakeTuple(list(tensor.shape), SPAN)], tensor, SPAN)
    opaque_function = ir.Function(
        "opaque_result",
        [opaque],
        [tensor],
        ir.ReturnStmt([opaque], SPAN),
        SPAN,
        ir.FunctionType.Opaque,
    )
    actual = ir.Var("actual", tensor, SPAN)
    extra_count = {"eight-roots": 6, "nine-roots": 7}.get(scenario, 0)
    extra_roots = [ir.Var(f"root_{j}", tensor, SPAN) for j in range(extra_count)]
    extra_carries = [ir.IterArg(f"carry_{j}", tensor, root, SPAN) for j, root in enumerate(extra_roots)]
    extra_results = [ir.Var(f"result_{j}", tensor, SPAN) for j in range(extra_count)]
    left = output if scenario == "shared-branch" else independent
    if extra_carries:
        left = extra_carries[0]
    right = {
        "mixed-branch": actual,
        "opaque-branch": ir.Call(ir.GlobalVar(opaque_function.name), [output], tensor, SPAN),
    }.get(scenario, alternative)
    # The first operand may be any known root yielded by the branch or the
    # zero-trip initializer. The second operand is always the fresh output.
    init = output if scenario == "shared-zero-trip" else independent
    carry = ir.IterArg("carry", tensor, init, SPAN)
    branch = ir.IfStmt(
        flag, ir.ControlFlowBody([], [left], SPAN), ir.ControlFlowBody([], [right], SPAN), [joined], SPAN
    )
    # Additional roots reach the first carry over successive backedges.
    shifted = extra_carries[1:] + extra_carries[-1:]
    loop = ir.ForStmt(
        i,
        ir.ConstInt(0, ir.DataType.INDEX, SPAN),
        trip_count,
        ir.ConstInt(1, ir.DataType.INDEX, SPAN),
        [carry, *extra_carries],
        ir.ControlFlowBody([branch], [joined, *shifted], SPAN),
        [selected, *extra_results],
        SPAN,
    )
    launch = ir.Call(ir.GlobalVar(leaf.name), [selected, output], ir.VoidType(), SPAN)
    allocations = [
        ir.AssignStmt(root, create, SPAN) for root in (output, independent, alternative, *extra_roots)
    ]
    dispatch = ir.Function(
        "dispatch",
        [actual, flag, trip_count],
        [],
        ir.SeqStmts(
            [
                *allocations,
                loop,
                ir.EvalStmt(launch, SPAN),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.Orchestration,
    )
    program = ir.Program([leaf, opaque_function, dispatch], "BranchAndLoopOrigins", SPAN)
    _check_caller_gm_store_order(program, leaf, may_alias=may_alias)


@pytest.mark.parametrize("returns_agree", [True, False])
def test_caller_gm_proof_requires_consistent_returns(returns_agree):
    leaf = paired_gm_stores(0, distinct_formals=True)
    tensor = leaf.params[0].type
    boolean = ir.ScalarType(ir.DataType.BOOL)
    left, right = [ir.Var(name, tensor, SPAN) for name in ("left", "right")]
    condition = ir.Var("condition", boolean, SPAN)
    first_return = ir.ReturnStmt([left if returns_agree else right], SPAN)
    choose = ir.Function(
        "choose",
        [left, right, condition],
        [tensor],
        ir.SeqStmts(
            [
                ir.IfStmt(
                    condition,
                    ir.ControlFlowBody([first_return], [], SPAN),
                    ir.ControlFlowBody(SPAN),
                    [],
                    SPAN,
                ),
                ir.ReturnStmt([left], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.Orchestration,
    )

    output, fresh, selected = [ir.Var(name, tensor, SPAN) for name in ("output", "fresh", "selected")]
    flag = ir.Var("flag", boolean, SPAN)
    shape = ir.MakeTuple(list(tensor.shape), SPAN)
    create = ir.Call(ir.get_op("tensor.create"), [shape], tensor, SPAN)
    selection = ir.Call(ir.GlobalVar(choose.name), [fresh, output, flag], tensor, SPAN)
    launch = ir.Call(ir.GlobalVar(leaf.name), [selected, output], ir.VoidType(), SPAN)
    dispatch = ir.Function(
        "dispatch",
        [(output, ir.ParamDirection.InOut), flag],
        [],
        ir.SeqStmts(
            [
                ir.AssignStmt(fresh, create, SPAN),
                ir.AssignStmt(selected, selection, SPAN),
                ir.EvalStmt(launch, SPAN),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.Orchestration,
    )
    # Exercise the public pass directly on IR with an early return. Selecting
    # the trailing return alone would incorrectly prove that both stores use
    # separate allocations even on the branch that returns the output itself.
    program = ir.Program([leaf, choose, dispatch], "UnnormalizedReturnOrigins", SPAN)
    _check_caller_gm_store_order(program, leaf, may_alias=not returns_agree)


@pytest.mark.parametrize("use_submit", [False, True], ids=["call", "submit"])
@pytest.mark.parametrize("complete_binding", [True, False], ids=["complete", "partial"])
def test_caller_gm_proof_requires_complete_tuple_tensor_bindings(complete_binding, use_submit):
    leaf = paired_gm_stores(0, distinct_formals=True)
    tensor = leaf.params[0].type
    shape = ir.MakeTuple(list(tensor.shape), SPAN)
    create = ir.get_op("tensor.create")
    left, right, local = [ir.Var(name, tensor, SPAN) for name in ("left", "right", "local")]
    values = [ir.ReturnStmt([right, left if complete_binding else local], SPAN)]
    if not complete_binding:
        values.insert(0, ir.AssignStmt(local, ir.Call(create, [shape], tensor, SPAN), SPAN))
    producer = ir.Function(
        "produce",
        [(left, ir.ParamDirection.InOut), (right, ir.ParamDirection.InOut)],
        [tensor, tensor],
        ir.SeqStmts(values, SPAN),
        SPAN,
        ir.FunctionType.AIV,
    )

    output, fresh, selected = [ir.Var(name, tensor, SPAN) for name in ("output", "fresh", "selected")]
    result_types = [tensor, tensor]
    if use_submit:
        result_types.append(ir.ScalarType(ir.DataType.TASK_ID))
    result_type = ir.TupleType(result_types)
    result = ir.Var("result", result_type, SPAN)
    callee = ir.GlobalVar(producer.name)
    actuals = [output, fresh]
    production = (
        ir.Submit(callee, actuals, [], result_type, SPAN)
        if use_submit
        else ir.Call(callee, actuals, result_type, SPAN)
    )
    launch = ir.Call(ir.GlobalVar(leaf.name), [selected, output], ir.VoidType(), SPAN)
    dispatch = ir.Function(
        "dispatch",
        [(output, ir.ParamDirection.InOut)],
        [],
        ir.SeqStmts(
            [
                ir.AssignStmt(fresh, ir.Call(create, [shape], tensor, SPAN), SPAN),
                ir.AssignStmt(result, production, SPAN),
                ir.AssignStmt(selected, ir.TupleGetItemExpr(result, 0, SPAN), SPAN),
                ir.EvalStmt(launch, SPAN),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.Orchestration,
    )
    # A complete map identifies the first result as the second input. A
    # partial map lets the host use positional output binding for the tuple,
    # in which case the first result can be the first input instead.
    program = ir.Program([leaf, producer, dispatch], "TupleReturnOrigins", SPAN)
    _check_caller_gm_store_order(program, leaf, may_alias=not complete_binding)


@pytest.mark.parametrize("column_delta,conflict", [(8, True), (16, False)])
def test_same_root_pitched_transfers_preserve_only_overlapping_store_order(column_delta, conflict):
    original = paired_gm_stores(column_delta)
    summary = analyze(original)
    assert not domains_for(summary, "DDR")
    assert (ir.PipeType.MTE3 in summary["sites"][3]["required_source_pipes"]) == conflict
    assert (ir.PipeType.MTE3 in summary["sites"][3]["source_pipes"]) == conflict
    # The finite route already uses each transfer's rectangle when the caller
    # supplies its required disjoint-formal contract. There is only one formal.
    exact = testing.analyze_placed_sync(original, True)
    assert exact.precedes((0, 0, 2), True, (0, 0, 3), False) == conflict


def test_disjoint_relative_windows_of_distinct_gm_formals_still_may_alias():
    original = paired_gm_stores(16, distinct_formals=True)
    assert ir.PipeType.MTE3 in analyze(original)["sites"][3]["source_pipes"]
    assert ir.PipeType.MTE3 not in analyze(original, disjoint=True)["sites"][3]["source_pipes"]


@pytest.mark.parametrize(
    "calls,ordered_ab,ordered_bc",
    [
        pytest.param("self.grid(view, x, y)", False, True, id="fresh-view"),
        pytest.param("self.grid(x, y, x)", True, True, id="external-formals"),
        pytest.param("self.grid(view, alias, y)", True, None, id="views-of-one-allocation"),
        pytest.param(
            "self.grid(view, x, y)\nother = pl.create_tensor([8, 8], dtype=pl.FP32)\n"
            "same_bc = pl.create_tensor([8, 8], dtype=pl.FP32)\n"
            "self.grid(other, same_bc, same_bc)",
            False,
            True,
            id="different-fresh-allocations-across-invocations",
        ),
        pytest.param(
            "self.grid(view, x, y)\nother = pl.create_tensor([8, 8], dtype=pl.FP32)\n"
            "self.grid(other, other, other)",
            True,
            True,
            id="one-conflicting-invocation",
        ),
        pytest.param(
            "if flag:\n    selected = alias\nelse:\n    selected = x\nself.grid(view, selected, y)",
            True,
            True,
            id="unknown-origin-can-alias-fresh",
        ),
    ],
)
def test_ordinary_leaf_replays_caller_proved_gm_separation(calls, ordered_ab, ordered_bc):
    program = pl.parse_program(f"""
@pl.program
class CallerStorage:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.Out[pl.Tensor[[8, 8], pl.FP32]], b: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
               c: pl.Out[pl.Tensor[[8, 8], pl.FP32]]):
        data = pl.tile.full([8, 8], pl.FP32, 1.0)
        a = pl.store(data, [0, 0], a)
        b = pl.store(data, [0, 0], b)
        c = pl.store(data, [0, 0], c)

    @pl.function(type=pl.FunctionType.Spmd)
    def grid(self, a: pl.Out[pl.Tensor[[8, 8], pl.FP32]], b: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
             c: pl.Out[pl.Tensor[[8, 8], pl.FP32]]):
        self.kernel(a, b, c)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Out[pl.Tensor[[8, 8], pl.FP32]], y: pl.Out[pl.Tensor[[8, 8], pl.FP32]],
             flag: pl.Scalar[pl.BOOL]):
        fresh = pl.create_tensor([16, 8], dtype=pl.FP32)
        view = pl.slice(fresh, [8, 8], [0, 0])
        alias = pl.slice(fresh, [8, 8], [1, 0])
{indent(calls, "        ")}
""")
    placed = []

    def capture(transform, before):
        if transform.get_name() == "RealizeSync":
            placed.append(before)

    with passes.PassContext(
        [passes.CallbackInstrument(before_pass=capture)],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=False,
    ):
        realized = PassManager(OptimizationStrategy.Default).run_passes(program)
        (original,) = placed
        leaf = original.get_function("kernel")
        assert leaf.ir_stage == ir.FunctionIRStage.Buffer
        logical = passes.optimize_sync()(ir.deserialize(ir.serialize(passes.insert_sync()(original))))
        if calls == "self.grid(x, y, x)":
            with pytest.raises(ValueError, match="same-pipe barrier mechanism"):
                passes.lower_sync()(logical)
            assert (
                "exact geometry physical binding"
                in realized.get_function("kernel").attrs["autosync_recovery"]
            )
            report = testing.audit_ordinary_sync(original, "kernel", bind_physical=True)
            winner = report["attempts"][-1]
            assert winner["stage"] == "ready" and winner["logical"] is not None
            functions = [winner["logical"] if f.name == "kernel" else f for f in original.functions.values()]
            rebound = ir.Program(functions, original.name, original.span)
            staged = passes.lower_sync()(passes.optimize_sync()(rebound))
        else:
            staged = passes.lower_sync()(logical)
        if not ordered_ab:
            # This logical plan omitted a store dependency. Lowering the same
            # archived tokens requires proof from the program that now owns them.
            specialized = logical.get_function("kernel")
            detached = ir.Program([specialized], "Detached", SPAN)
            shared = ir.Var("shared", specialized.params[0].type, SPAN)
            invoke = ir.Call(ir.GlobalVar("kernel"), [shared] * 3, ir.VoidType(), SPAN)
            aliasing_root = ir.Function(
                "main",
                [(shared, ir.ParamDirection.InOut)],
                [],
                ir.SeqStmts([ir.EvalStmt(invoke, SPAN), ir.ReturnStmt([], SPAN)], SPAN),
                SPAN,
                ir.FunctionType.Orchestration,
            )
            rebound = ir.Program([specialized, aliasing_root], "Rebound", SPAN)
            for changed in (detached, rebound):
                with pytest.raises(ValueError, match="caller-proved GM separation"):
                    passes.lower_sync()(changed)
        standalone = passes.realize_sync()(ir.Program([leaf], "Standalone", SPAN))

    before = ClosedCommands(leaf, {}, range(8))
    before.run()
    assert [p for _, p, _, _ in before.payloads] == [ir.PipeType.V, *[ir.PipeType.MTE3] * 3]
    for lowered, ab, bc in (
        (realized, ordered_ab, ordered_bc),
        (staged, ordered_ab, ordered_bc),
        (standalone, True, True),
    ):
        function = lowered.get_function("kernel")
        assert function.attrs[PYPTO_AUTOSYNC_ATTR]
        commands = ClosedCommands(function, {}, range(8))
        order = commands.run()
        assert commands.payloads == before.payloads
        assert (("payload", 0, "C"), ("payload", 1, "I")) in order
        assert ((("payload", 1, "C"), ("payload", 2, "I")) in order) == ab
        if bc is not None:
            assert ((("payload", 2, "C"), ("payload", 3, "I")) in order) == bc


@pytest.mark.parametrize(
    "columns,second_row,ordered",
    [((0, 32), 2, False), ((0, 4, 32), 2, True), ((0, 32), 0, True), ((32,), 0, False)],
    ids=["all-callers-aligned", "misaligned-caller", "overlapping-stores", "singleton-bound"],
)
@pytest.mark.parametrize("shift,scale", [(0, 1), (8, 1), (8, 2)], ids=["formal", "local-offset", "quotient"])
def test_caller_alignment_controls_dense_gm_store_order(columns, second_row, ordered, shift, scale):
    def source(columns):
        tensor = "pl.Out[pl.Tensor[[4, 64], pl.FP32]]"
        formals = ", ".join(f"out{i}: {tensor}" for i in range(len(columns)))
        calls = "\n".join(f"        self.grid(out{i}, {column})" for i, column in enumerate(columns))
        offset = "column" if not shift else "offset"
        definition = "" if not shift else f"        offset = column // {scale} + {shift}\n"
        return pl.parse_program(f"""
@pl.program
class PitchedStores:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, out: pl.Out[pl.Tensor[[4, 64], pl.FP32]], column: pl.Scalar[pl.INDEX]):
        tile = pl.tile.full([2, 8], pl.FP32, 1.0)
{definition}        out = pl.store(tile, [0, {offset}], out)
        out = pl.store(tile, [{second_row}, {shift}], out)

    @pl.function(type=pl.FunctionType.Spmd)
    def grid(self, out: pl.Out[pl.Tensor[[4, 64], pl.FP32]], column: pl.Scalar[pl.INDEX]):
        self.kernel(out, column)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, {formals}):
{calls}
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
        autosync_disjoint_gm=False,
    ):
        realized = PassManager(OptimizationStrategy.Default).run_passes(source(columns))
        (original,) = placed
        logical = passes.optimize_sync()(ir.deserialize(ir.serialize(passes.insert_sync()(original))))
        verify(logical.get_function("kernel"))
        staged = passes.lower_sync()(logical)
        if not ordered:
            specialized = logical.get_function("kernel")
            # Recheck the required divisor of the formal, including the stronger
            # divisor for a quotient, independently of its recorded interval.
            rebindings = [
                ((0, 4 * scale, 32), False),
                ((0, 48), False),
                ((8 * scale, 16 * scale), True),
            ]
            if len(columns) == 1:
                # Column zero would overwrite the first store's bytes. Its
                # alignment is fine, but the original singleton bound is lost.
                rebindings = [((0,), False), (columns, True)]
            for args, valid in rebindings:
                PassManager(OptimizationStrategy.Default).run_passes(source(args))
                changed = placed[-1]
                rebound = ir.Program(
                    [specialized if fn.name == "kernel" else fn for fn in changed.functions.values()],
                    "Rebound",
                    SPAN,
                )
                if valid:
                    assert passes.lower_sync()(rebound).get_function("kernel").attrs[PYPTO_AUTOSYNC_ATTR]
                else:
                    with pytest.raises(ValueError, match="LowerSync requires the established caller"):
                        passes.lower_sync()(rebound)

    for column in columns:
        before = ClosedCommands(original.get_function("kernel"), {1: column}, range(8))
        before.run()
        assert [p for _, p, _, _ in before.payloads] == [ir.PipeType.V, ir.PipeType.MTE3, ir.PipeType.MTE3]
        for lowered in (realized, staged):
            leaf = lowered.get_function("kernel")
            assert leaf.attrs[PYPTO_AUTOSYNC_ATTR]
            after = ClosedCommands(leaf, {1: column}, range(8))
            order = after.run()
            assert before.payloads == after.payloads
            assert ((("payload", 1, "C"), ("payload", 2, "I")) in order) == ordered


@pytest.mark.parametrize("column_delta,conflict", [(8, True), (16, False)])
def test_pitched_transfer_congruence_controls_emitted_store_order(column_delta, conflict):
    original = paired_gm_stores(column_delta, repeated=True)
    with passes.PassContext([], autosync_disjoint_gm=False):
        logical = testing.insert_conservative_prefixes(original)
        physical = lower(logical)
    original_commands = ClosedCommands(original, {}, range(6))
    actual_commands = ClosedCommands(physical, {}, range(6))
    original_commands.run()
    order = actual_commands.run()
    assert actual_commands.payloads == original_commands.payloads
    # The ranges of the two columns overlap across visits even in the disjoint
    # case. The loop's step distinguishes the two 16-column residues.
    for first in (2, 6):
        assert ((("payload", first, "C"), ("payload", first + 1, "I")) in order) == conflict


@pytest.mark.parametrize("revisit", [False, True])
def test_ordinary_fix_rows_preserve_only_conflicting_store_completion(revisit):
    last = 0 if revisit else 32
    program = pl.parse_program(f"""
@pl.program
class OrdinaryRows:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, src: pl.Tensor[[16, 16], pl.FP16], out: pl.Out[pl.Tensor[[144, 16], pl.FP32]]):
        matrix = pl.load(src, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        left = pl.move(matrix, target_memory=pl.Mem.Left)
        right = pl.move(matrix, target_memory=pl.Mem.Right)
        total = pl.matmul(left, right)
        for work in pl.range(3):
            half = work // 2
            base = half * 96 + (work - half * 2) * 48
            pl.store(total, [base, 0], out)
            pl.store(total, [base + 16, 0], out)
            pl.store(total, [base + {last}, 0], out)
""")

    # Explicitly exercise the ordinary conservative consumer on the same
    # placed source, even when the ordinary driver can select an exact plan.
    original, _ = _compile_matrix_fixture(program)
    with passes.PassContext([], autosync_disjoint_gm=False):
        physical = lower(testing.insert_conservative_prefixes(original))
    calls, order = _replay_matrix_commands(original, physical)
    stores = [i for i, (call, *_) in enumerate(calls) if call.op.name == opname("buffer.store")]
    assert len(stores) == 9
    for at in range(0, len(stores), 3):
        first, middle, last = stores[at : at + 3]
        assert (("payload", first, "C"), ("payload", middle, "I")) not in order
        assert ((("payload", first, "C"), ("payload", last, "I")) in order) == revisit
        if at + 3 < len(stores):
            assert (("payload", last, "C"), ("payload", stores[at + 3], "I")) not in order


def test_unrepresentable_nested_gm_congruence_preserves_overlapping_store_order():
    original = paired_gm_stores(0, nested_moduli=(4_000_000_001, 4_000_000_003))
    with passes.PassContext([], autosync_disjoint_gm=False):
        logical = testing.insert_conservative_prefixes(original)
        physical = lower(logical)
    before = ClosedCommands(original, {}, range(6))
    after = ClosedCommands(physical, {}, range(6))
    before.run()
    order = after.run()
    assert after.payloads == before.payloads
    assert len(after.payloads) == 4
    # Both guards hold at i=1, where the two stores write the same GM bytes.
    assert after.payloads[2][3] == after.payloads[3][3]
    assert (("payload", 2, "C"), ("payload", 3, "I")) in order


def test_pitched_worker_stripes_use_the_original_launch_range():
    worker = paired_gm_stores(16, repeated=True, partitioned=True)
    assert ir.PipeType.MTE3 in analyze(worker)["sites"][3]["required_source_pipes"]
    operators = (
        ("wrapper", ir.FunctionType.Spmd, worker.name),
        ("dispatch", ir.FunctionType.Orchestration, "wrapper"),
    )
    functions = [worker]
    for name, kind, callee in operators:
        out = ir.Var(f"{name}_out", worker.params[0].type, SPAN)
        invoke = ir.Call(ir.GlobalVar(callee), [out], ir.VoidType(), SPAN)
        attrs = {"core_num": ir.ConstInt(5, ir.DataType.INDEX, SPAN)} if kind == ir.FunctionType.Spmd else {}
        functions.append(
            ir.Function(
                name,
                [(out, ir.ParamDirection.InOut)],
                [],
                ir.SeqStmts([ir.EvalStmt(invoke, SPAN), ir.ReturnStmt([], SPAN)], SPAN),
                SPAN,
                kind,
                attrs=attrs,
            )
        )
    program = ir.Program(functions, "PitchedWorkerStripes", SPAN)
    assert testing.sync_invocation_evidence(program)["block_indices"][worker.name] == (0, 4)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        autosync_disjoint_gm=False,
        autosync_policy="conservative_prefix",
    ):
        logical = passes.insert_sync()(program)
        physical = passes.lower_sync()(passes.optimize_sync()(logical)).get_function(worker.name)
    assert physical is not None
    for block in (0, 4):
        oracle = ClosedCommands(physical, {}, range(6), block_index=block)
        order = oracle.run()
        assert len(oracle.payloads) == 8
        assert (("payload", 2, "C"), ("payload", 3, "I")) not in order


def test_selected_native_workspace_effects_share_the_ordinary_class_universe():
    function, _, _ = independent_broadcasts(("sub", "div"))
    summary = analyze(function)
    scratch = next(
        domain
        for domain in domains_for(summary, "Vec")
        if tuple(domain["enclosure"]) == (184 * 1024, 184 * 1024 + 256)
    )
    computations = [
        site
        for site in summary["sites"]
        if site["operation"].op.name
        in {
            ir.get_op("buffer.row_expand_sub").name,
            ir.get_op("buffer.row_expand_div").name,
        }
    ]
    assert len(computations) == 2
    for site in computations:
        assert any(effect["domain"] == scratch["id"] for effect in site["effects"])
    assert ir.PipeType.V in computations[1]["source_pipes"]


def many_independent_windows(count):
    def ci(number):
        return ir.ConstInt(number, ir.DataType.INDEX, SPAN)

    def tup(values):
        return ir.MakeTuple([ci(v) for v in values], SPAN)

    def call(name, args, result=None):
        return ir.Call(ir.get_op(name), args, result or ir.VoidType(), SPAN)

    gm = ir.Var("source", ir.TensorType([2, 8], ir.DataType.FP32), SPAN)
    local = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    statements = []
    for index in range(count):
        source, target = [ir.Var(f"{name}_{index}", local, SPAN) for name in ("x", "z")]
        for variable, address in ((source, 128 * index), (target, 128 * index + 64)):
            statements.append(
                ir.AssignStmt(variable, call("buffer.alloc", [tup([]), ci(address)], local), SPAN)
            )
        statements.append(ir.EvalStmt(call("buffer.load", [gm, tup([0, 0]), tup([2, 8]), source]), SPAN))
        statements.append(ir.EvalStmt(call("buffer.abs", [source, target]), SPAN))
    statements.append(ir.ReturnStmt([], SPAN))
    return ir.Function(
        "independent_windows",
        [gm],
        [],
        ir.SeqStmts(statements, SPAN),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("count", [0, 1, 8, 32])
def test_class_recovery_and_queries_charge_static_effects_without_pairwise_geometry(count):
    summary = analyze(many_independent_windows(count))
    assert len(summary["sites"]) == 2 * count
    assert len(domains_for(summary, "Vec")) == 2 * count
    assert summary["cost"]["enclosure_lookups"] == 3 * count
    assert summary["cost"]["conflict_queries"] == 4 * count
    for index, site in enumerate(summary["sites"]):
        assert set(site["source_pipes"]) == ({ir.PipeType.MTE2} if index % 2 else set())
    # No-KILL history is explicitly allowed to depend on J growing with the
    # class universe. These assertions concern recovery/query work, not a
    # false global-linear retained-state bound.


def clone_with_body(function, body):
    return ir.Function(
        function.name,
        list(zip(function.params, function.param_directions, strict=True)),
        function.return_types,
        body,
        function.span,
        type=function.func_type,
        ir_stage=function.ir_stage,
    )


def test_plain_tensor_alias_preserves_its_established_original_root():
    original = fixture()
    out = original.params[2]
    alias = ir.Var("output_alias", out.type, SPAN)
    assert isinstance(original.body, ir.SeqStmts)
    statements = list(original.body.stmts)
    store = statements[-2]
    assert isinstance(store, ir.EvalStmt) and isinstance(store.expr, ir.Call)
    rewritten = ir.Call(store.expr.op, [*store.expr.args[:3], alias], store.expr.type, SPAN)
    body = ir.SeqStmts(
        [
            *statements[:-2],
            ir.AssignStmt(alias, out, SPAN),
            ir.EvalStmt(rewritten, SPAN),
            statements[-1],
        ],
        SPAN,
    )
    summary = analyze(clone_with_body(original, body), disjoint=True)
    assert ir.PipeType.MTE2 not in summary["sites"][-1]["source_pipes"]
    assert all(effect["domain"] != 0 for effect in summary["sites"][-1]["effects"])


@pytest.mark.parametrize("kind", ["carried", "branch"])
def test_unqualified_tensor_result_origins_remain_gm_wildcards(kind):
    original = fixture()
    out = original.params[2]
    assert isinstance(original.body, ir.SeqStmts)
    statements = list(original.body.stmts)
    store = statements[-2]
    assert isinstance(store, ir.EvalStmt) and isinstance(store.expr, ir.Call)
    if kind == "carried":
        target = ir.IterArg("carried_output", out.type, out, SPAN)
        final = ir.Var("final_output", out.type, SPAN)
        rewritten = ir.Call(store.expr.op, [*store.expr.args[:3], target], store.expr.type, SPAN)
        loop_body = ir.ControlFlowBody([ir.EvalStmt(rewritten, SPAN)], [target], SPAN)
        zero, one = [ir.ConstInt(i, ir.DataType.INDEX, SPAN) for i in (0, 1)]
        wrapper = ir.ForStmt(
            ir.Var("visit", ir.ScalarType(ir.DataType.INDEX), SPAN),
            zero,
            one,
            one,
            [target],
            loop_body,
            [final],
            SPAN,
        )
        ending = [wrapper, statements[-1]]
    else:
        target = ir.Var("selected_output", out.type, SPAN)
        branch = ir.IfStmt(
            ir.ConstBool(True, SPAN),
            ir.ControlFlowBody([], [out], SPAN),
            ir.ControlFlowBody([], [out], SPAN),
            [target],
            SPAN,
        )
        rewritten = ir.Call(store.expr.op, [*store.expr.args[:3], target], store.expr.type, SPAN)
        ending = [branch, ir.EvalStmt(rewritten, SPAN), statements[-1]]
    candidate = clone_with_body(original, ir.SeqStmts([*statements[:-2], *ending], SPAN))
    verify(candidate)
    summary = analyze(candidate, disjoint=True)
    final_store = summary["sites"][-1]
    assert any(effect["space"] == "DDR" and effect["domain"] == 0 for effect in final_store["effects"])
    assert ir.PipeType.MTE2 in final_store["source_pipes"]


def test_explicit_scratch_alias_and_implicit_effect_use_one_physical_domain():
    function, _, _ = independent_broadcasts(("sub", "div"), explicit_alias=True)
    summary = analyze(function)
    scratch = next(
        domain
        for domain in domains_for(summary, "Vec")
        if tuple(domain["enclosure"]) == (184 * 1024, 184 * 1024 + 256)
    )
    effects = [
        (site["pipe"], effect["write"])
        for site in summary["sites"]
        for effect in site["effects"]
        if effect["domain"] == scratch["id"]
    ]
    assert (ir.PipeType.MTE2, True) in effects
    assert (ir.PipeType.V, True) in effects


@pytest.mark.parametrize("disjoint", [False, True])
def test_refined_plan_preserves_actual_payload_order_coverage_and_physical_reuse(disjoint):
    original = conservative_fixture()
    with passes.PassContext([], autosync_disjoint_gm=disjoint):
        logical = testing.insert_conservative_prefixes(original)
        physical = lower(logical, eligible=list(range(6)))
    for visits, count, choice in product((0, 1, 2), (0, 1, 3), (0, 1)):
        parameters = {3: count, 4: visits, 5: choice}
        baseline = ClosedCommands(original, parameters, range(6))
        baseline.run()
        actual, _ = check_closed_commands(logical, physical, parameters, range(6), compare_commands=False)
        assert baseline.payloads == actual.payloads


def test_registered_local_alias_retains_the_parent_physical_domain():
    original = fixture()
    assert isinstance(original.body, ir.SeqStmts)
    statements = list(original.body.stmts)
    first_allocation = statements[0]
    assert isinstance(first_allocation, ir.AssignStmt)
    source = first_allocation.var
    alias = ir.Var("physical_alias", source.type, SPAN)
    offsets = ir.MakeTuple([ir.ConstInt(0, ir.DataType.INDEX, SPAN)] * 2, SPAN)
    alias_call = ir.Call(ir.get_op("buffer.subview"), [source, offsets], source.type, SPAN)
    load = statements[-3]
    assert isinstance(load, ir.EvalStmt) and isinstance(load.expr, ir.Call)
    replacement = ir.EvalStmt(
        ir.Call(load.expr.op, [*load.expr.args[:3], alias], load.expr.type, SPAN),
        SPAN,
    )
    body = ir.SeqStmts(
        [
            *statements[:-3],
            ir.AssignStmt(alias, alias_call, SPAN),
            replacement,
            *statements[-2:],
        ],
        SPAN,
    )
    candidate = clone_with_body(original, body)
    verify(candidate)
    summary = analyze(candidate)
    assert ir.PipeType.V in summary["sites"][2]["source_pipes"]
    first_local = {effect["domain"] for effect in summary["sites"][0]["effects"] if effect["space"] == "Vec"}
    alias_local = {effect["domain"] for effect in summary["sites"][2]["effects"] if effect["space"] == "Vec"}
    assert first_local == alias_local and 0 not in alias_local


class _RowSubviewCommands(ClosedCommands):
    def assign(self, statement, env):
        call = statement.value
        if not isinstance(call, ir.Call) or call.op.name != opname("buffer.subview"):
            super().assign(statement, env)
            return

        parent, offsets = call.args[:2]
        space, base, parent_rows, parent_cols, element_bytes = self.storage[parent]
        assert isinstance(offsets, ir.MakeTuple)
        row, col = (value(offset, env) for offset in offsets.elements)
        rows, cols = statement.var.type.shape
        assert isinstance(row, int)
        assert col == 0 and cols == parent_cols
        assert 0 <= row <= parent_rows - rows
        self.storage[statement.var] = (
            space,
            base + row * parent_cols * element_bytes,
            rows,
            cols,
            element_bytes,
        )
        self.layouts[statement.var] = statement.var.type


def _vector_reader_between_tiles(geometry, fresh, epilogue):
    """One asynchronous store per active tile plus an optional new inner reader."""
    seed = fixture()
    input_, _, _ = seed.params
    input_def, output_def, _, load, *_ = seed.body.stmts
    src, written = input_def.var, output_def.var
    fp, idx = ir.DataType.FP32, ir.DataType.INDEX
    condition = ir.Var("initialize", ir.ScalarType(ir.DataType.BOOL), SPAN)
    outer, inner = (ir.Var(name, ir.ScalarType(idx), SPAN) for name in ("tile", "fragment"))
    out = ir.Var("out", ir.TensorType([16, 8], fp), SPAN)
    row_ty = ir.BufferType([1, 8], fp, ir.MemorySpace.Vec)
    definitions = [input_def, output_def]

    def ci(n):
        return ir.ConstInt(n, idx, SPAN)

    def tup(*items):
        return ir.MakeTuple([ci(item) if isinstance(item, int) else item for item in items], SPAN)

    def payload(op, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(op), list(args), ir.VoidType(), SPAN), SPAN)

    def view(name, root, row):
        var = ir.Var(name, row_ty, SPAN)
        call = ir.Call(ir.get_op("buffer.subview"), [root, tup(row, 0), tup(1, 8)], row_ty, SPAN)
        definitions.append(ir.AssignStmt(var, call, SPAN))
        return var

    initial_src, initial_dst = src, written
    if geometry == "partial":
        initial_src, initial_dst = view("src_row", src, 0), view("dst_row", written, 0)
    elif geometry == "aliased":
        initial_dst = ir.Var("other_root", written.type, SPAN)
        definitions.append(ir.AssignStmt(initial_dst, output_def.value, SPAN))

    def block(*statements):
        return ir.SeqStmts([*statements], SPAN)

    def loop(iv, trips, *statements):
        return ir.ForStmt(
            iv, ci(0), ci(trips), ci(1), [], ir.ControlFlowBody([block(*statements)], [], SPAN), [], SPAN
        )

    def branch(test, yes, no=None):
        return ir.IfStmt(
            test,
            ir.ControlFlowBody([yes], [], SPAN),
            ir.ControlFlowBody([no] if no is not None else [], [], SPAN),
            [],
            SPAN,
        )

    def test_eq(iv, n):
        return ir.Eq(iv, ci(n), ir.DataType.BOOL, SPAN)

    row = ir.Mul(outer, ci(4), idx, SPAN)

    def store(offset):
        return payload("buffer.store", written, tup(offset, 0), tup(2, 8), out)

    later = [payload("buffer.abs", src, written)]
    if fresh:
        later.insert(0, branch(test_eq(inner, 1), block(store(ir.Add(row, ci(2), idx, SPAN)))))
    overwrite = branch(
        ir.And(test_eq(inner, 0), condition, ir.DataType.BOOL, SPAN),
        block(payload("buffer.abs", initial_src, initial_dst)),
        block(*later),
    )
    skip = 2 if epilogue else 1
    work = branch(
        ir.Ne(outer, ci(skip), ir.DataType.BOOL, SPAN), block(loop(inner, 3, overwrite), store(row))
    )
    tail = [payload("buffer.abs", src, written)] if epilogue else []
    body = ir.SeqStmts([*definitions, load, loop(outer, 3, work), *tail, ir.ReturnStmt([out], SPAN)], SPAN)
    return ir.Function(
        "vector_reader",
        [input_, condition, (out, ir.ParamDirection.Out)],
        [out.type],
        body,
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize(
    ("fresh", "epilogue"),
    [(False, False), (True, False), (False, True)],
    ids=["incoming-only", "fresh-inner-reader", "skipped-last-before-epilogue"],
)
@pytest.mark.parametrize("geometry", ["direct", "partial", "aliased"])
def test_vector_first_overwrite_keeps_async_store_order(geometry, fresh, epilogue):
    original = _vector_reader_between_tiles(geometry, fresh, epilogue)
    program = ir.Program([original], original.name, original.span)
    options = {
        "enable_buffer_ir": True,
        "memory_planner": passes.MemoryPlanner.PYPTO,
        "enable_pypto_autosync": True,
        "autosync_policy": "conservative_prefix",
        "autosync_disjoint_gm": True,
    }
    with passes.PassContext([], **options):
        logical = passes.insert_sync()(program)
        realized = passes.realize_sync()(program)[original.name]
    with passes.PassContext([], **options):
        lowered = passes.lower_sync()(passes.optimize_sync()(logical))[original.name]
    assert realized.attrs[PYPTO_AUTOSYNC_ATTR]
    for initialize in (False, True):
        ref = _RowSubviewCommands(original, {1: initialize}, range(8))
        ref.execute(original.body, dict(ref.env))
        ln = _RowSubviewCommands(logical[original.name], {1: initialize}, range(8))
        logical_order = ln.run()
        assert ref.payloads == ln.payloads
        direct_wait = ("acquire", ir.PipeType.MTE3, ir.PipeType.V)
        # Skipped work preserves pending debt. Each next active tile acquires
        # once, even when its first write is partial; the epilogue also
        # acquires from the most recent store if the last tile was skipped.
        if not fresh:
            assert ln.trace.count(direct_wait) == (2 if epilogue else 1)

        for physical in (lowered, realized):
            commands = _RowSubviewCommands(physical, {1: initialize}, range(8))
            physical_order = commands.run()
            assert commands.payloads == ref.payloads
            for i, (_, destination, _, writes) in enumerate(ref.payloads):
                if destination != ir.PipeType.V:
                    continue
                for j, (_, source, reads, _) in enumerate(ref.payloads[:i]):
                    if source == ir.PipeType.MTE3 and reads & writes:
                        edge = (("payload", j, "C"), ("payload", i, "I"))
                        assert edge in logical_order and edge in physical_order


@pytest.mark.parametrize("view", ["direct", "nested_store", "nested_write", "disjoint"])
def test_affine_row_slice_uses_physical_origin_for_store_before_scalar_write(view: str) -> None:
    # Store odd rows. The nested view reaches those same physical rows through
    # a one-row shift, while the disjoint variant writes even rows.
    direct = "pl.tile.slice(root, [1, 8], [2 * i + 1, 0])"
    nested = "pl.tile.slice(window, [1, 8], [2 * i, 0])"
    stored = nested if view == "nested_store" else direct
    overwritten = nested if view == "nested_write" else direct
    if view == "disjoint":
        overwritten = "pl.tile.slice(root, [1, 8], [2 * i, 0])"
    program = pl.parse_program(f"""
@pl.program
class StoreBeforeScalarWrite:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 8], pl.FP32],
               out: pl.Out[pl.Tensor[[8, 8], pl.FP32]]) -> pl.Tensor[[8, 8], pl.FP32]:
        root = pl.load(x, [0, 0], [16, 8])
        replacement = pl.const(7.0, pl.FP32)
        for i in pl.range(8):
            window = pl.tile.slice(root, [15, 8], [1, 0])
            stored = {stored}
            out = pl.store(stored, [i, 0], out)
            overwritten = {overwritten}
            pl.tile.write(overwritten, [0, 0], replacement)
        return out
""")
    placed = []

    def capture(transform, before):
        if transform.get_name() == "RealizeSync":
            placed.append(before.get_function("kernel"))

    with passes.PassContext(
        [passes.CallbackInstrument(before_pass=capture, name="capture_placed_fibers")],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        autosync_disjoint_gm=False,
    ):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
        (original,) = placed
        assert original.ir_stage == ir.FunctionIRStage.Buffer, dict(original.attrs)
        summary = testing.analyze_conservative_sync(original)
    function = lowered.get_function("kernel")
    assert function is not None and function.attrs[PYPTO_AUTOSYNC_ATTR]
    execution = _RowSubviewCommands(function, {}, range(8))
    order = execution.run()
    conflicts = set()
    for store_index, (_, pipe, reads, _) in enumerate(execution.payloads):
        if pipe != ir.PipeType.MTE3:
            continue
        for write_index, (_, later_pipe, _, writes) in enumerate(
            execution.payloads[store_index + 1 :], start=store_index + 1
        ):
            if later_pipe == ir.PipeType.S and reads & writes:
                conflicts.add((("payload", store_index, "C"), ("payload", write_index, "I")))
    assert len(conflicts) == (0 if view == "disjoint" else 8)
    unordered = conflicts - order
    assert not unordered, f"store completion must precede scalar overwrite issue: {unordered}"
    (write,) = [site for site in summary["sites"] if site["pipe"] == ir.PipeType.S]
    assert (ir.PipeType.MTE3 in write["required_source_pipes"]) == (view != "disjoint")


def _compile_matrix_fixture(program, *, disjoint_gm=False, policy="conservative_prefix"):
    placed = []

    def capture(transform, before):
        if transform.get_name() == "RealizeSync":
            placed.append(before.get_function("kernel"))

    with passes.PassContext(
        [passes.CallbackInstrument(before_pass=capture, name="capture_placed_matrices")],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy=policy,
        autosync_disjoint_gm=disjoint_gm,
    ):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
    (original,) = placed
    function = lowered.get_function("kernel")
    assert function is not None and function.attrs[PYPTO_AUTOSYNC_ATTR]
    return original, function


def _replay_matrix_commands(original, function, parameters=None):
    calls, emitted_calls = checked_payload_calls(original, function, parameters)

    class MatrixCommands(ClosedCommands):
        def assign(self, statement, env):
            if isinstance(statement.var.type, ir.ScalarType):
                super().assign(statement, env)

        def memory_footprint(self, call, env):
            # The geometry interpreter above has already compared the source
            # and emitted operands, including the NZ/ZN descriptor alias.
            index = len(self.payloads)
            assert emitted_calls[index][0].op.name == call.op.name
            _, _, pipe, reads, writes = calls[index]
            return pipe, reads, writes, call.op.name, None

    execution = MatrixCommands(function, parameters or {}, range(8))
    order = execution.run()
    assert len(execution.payloads) == len(calls)
    # Check every required completion-to-issue edge from the original payload
    # geometry, including prior visits and accesses outside Mat. The command
    # interpreter separately checks flag closure and consumption before reuse.
    required = hardware_reference(original, calls)[2]
    for (producer, completed), (consumer, issued_as_completion) in required:
        if completed and not issued_as_completion:
            assert (("payload", producer, "C"), ("payload", consumer, "I")) in order
    return calls, order


@pytest.mark.parametrize("route", ["exact", "conservative"])
@pytest.mark.parametrize("overlaps", [False, True])
@pytest.mark.parametrize("pre_relu", [False, True])
def test_matrix_reader_survives_partial_insert_until_full_overwrite(route, overlaps, pre_relu):
    original, _, _, _ = matrix_insert_fixture(overlaps=overlaps, pre_relu=pre_relu)
    *prefix, load, read, insert, ret = original.body.stmts
    # Reload the entire Mat slot after the partial FIX write. The earlier MTE1
    # reader still matters even when it touched only the other 16x16 block.
    reload = ir.EvalStmt(ir.Call(ir.get_op("buffer.load"), load.expr.args, ir.VoidType(), SPAN), SPAN)
    original = ir.Function(
        original.name,
        original.params,
        [],
        ir.SeqStmts([*prefix, load, read, insert, reload, ret], SPAN),
        SPAN,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    if route == "exact":
        demand = testing.analyze_placed_sync(original, True)
        physical = demand.realize_physical("a2a3", list(range(8)))["function"]
    else:
        with passes.PassContext([], autosync_disjoint_gm=True):
            logical = testing.insert_conservative_prefixes(original)
            physical = testing.lower_sync_schedule(logical, eligible_ids=list(range(8)))["function"]
    calls, order = _replay_matrix_commands(original, physical)
    reader, part, whole = range(len(calls) - 3, len(calls))
    assert bool(calls[reader][3] & calls[part][4]) == overlaps
    assert calls[reader][3] & calls[whole][4]
    assert (("payload", reader, "C"), ("payload", whole, "I")) in order
    if overlaps or route == "exact":
        assert ((("payload", reader, "C"), ("payload", part, "I")) in order) == overlaps


@pytest.mark.parametrize(
    ("rows", "trips", "reverse", "shared_elements"),
    [
        (32, 2, False, 512),
        (48, 2, False, 0),
        (64, 2, False, 256),
        (80, 2, False, 0),
        (96, 2, False, 0),
        (48, 2, True, 0),
        (192, 8, False, 0),
        (208, 9, False, 0),
    ],
)
def test_affine_matrix_slices_depend_on_the_native_layout(
    rows: int, trips: int, reverse: bool, shared_elements: int
) -> None:
    # Memory reuse places source and replacement at the same Mat address. A
    # 64-row NZ tile's bottom rows share a fractal with the 32-row tile's top
    # rows because their column-block strides differ. Row indices alone would
    # declare those accesses disjoint and let FIX overwrite an active MTE1 read.
    height = trips * 16
    # Reverse the direction and use a nonzero loop origin in the control.
    start = 3 if reverse else 0
    row = f"16 * ({start + trips - 1} - i)" if reverse else "16 * i"
    program = pl.parse_program(f"""
@pl.program
class MatrixFiberReuse:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[{rows}, 32], pl.FP16],
               seed_a: pl.Tensor[[16, 32], pl.FP16],
               seed_b: pl.Tensor[[32, 32], pl.FP16],
               out: pl.Out[pl.Tensor[[{height}, 16], pl.FP32]]) -> pl.Tensor[[{height}, 16], pl.FP32]:
        seed_l1 = pl.tile.load(seed_a, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
        seed_r1 = pl.tile.load(seed_b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        seed_l0 = pl.tile.move(seed_l1, target_memory=pl.Mem.Left)
        seed_r0 = pl.tile.move(seed_r1, target_memory=pl.Mem.Right)
        seed = pl.tile.matmul(seed_l0, seed_r0)
        for i in pl.range({start}, {start + trips}):
            source = pl.tile.load(a, [0, 0], [{rows}, 32], target_memory=pl.Mem.Mat)
            left = pl.tile.extract(source, {rows - height} + {row}, 0, [16, 32], target_memory=pl.Mem.Left)
            replacement = pl.tile.create([{height}, 32], pl.FP16, target_memory=pl.Mem.Mat)
            replacement = pl.tile.assemble(replacement, seed, [{row}, 0])
            transposed = pl.tile.transpose_view(replacement)
            right = pl.tile.extract(transposed, 0, {row}, [32, 16], target_memory=pl.Mem.Right)
            result = pl.tile.matmul(left, right)
            out = pl.tile.store(result, [{row}, 0], out)
        return out
""")
    original, function = _compile_matrix_fixture(program)
    calls, order = _replay_matrix_commands(original, function)
    checked = 0
    for index, (read, write) in enumerate(zip(calls[:-1], calls[1:], strict=True)):
        if read[0].op.name != opname("buffer.extract") or write[0].op.name != opname("buffer.insert"):
            continue
        assert read[2] == ir.PipeType.MTE1 and write[2] == ir.PipeType.FIX
        shared = {address for space, address in read[3] & write[4] if space == ir.MemorySpace.Mat}
        assert len(shared) == shared_elements
        edge = (("payload", index, "C"), ("payload", index + 1, "I"))
        if shared or trips <= 8:
            assert (edge in order) == bool(shared)
        checked += 1
    assert checked == trips
    if rows == 96:
        summary = testing.analyze_conservative_sync(original)
        sites = summary["sites"]
        insert_op = opname("buffer.insert")
        insert = next(i for i, site in enumerate(sites) if site["operation"].op.name == insert_op)

        def mat_domains(site):
            return {effect["domain"] for effect in site["effects"] if effect["space"] == "Mat"}

        cover, read, write = (mat_domains(site) for site in sites[insert - 2 : insert + 1])
        assert read and write and read.isdisjoint(write)
        assert cover >= read | write
        assert sites[insert]["refreshed_domains"] == []


def test_matrix_readers_survive_conditional_visits_and_nested_loop_exits():
    program = pl.parse_program("""
@pl.program
class LoopExit:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[64, 32], pl.FP16],
               replacement_input: pl.Tensor[[16, 32], pl.FP16],
               rhs: pl.Tensor[[32, 32], pl.FP16],
               visits: pl.Scalar[pl.INDEX],
               out: pl.Out[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
        right_mat = pl.tile.load(rhs, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        right = pl.tile.move(right_mat, target_memory=pl.Mem.Right)
        source = pl.tile.load(a, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        for outer in pl.range(2):
            for i in pl.range(2):
                if 2 * outer + i < visits:
                    left = pl.tile.extract(source, 32 * i, 0, [16, 32], target_memory=pl.Mem.Left)
                    partial = pl.tile.matmul(left, right)
                    out = pl.tile.store(partial, [0, 0], out)
        replacement = pl.tile.load(replacement_input, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
        final_left = pl.tile.move(replacement, target_memory=pl.Mem.Left)
        result = pl.tile.matmul(final_left, right)
        return pl.tile.store(result, [0, 0], out)
""")
    original, function = _compile_matrix_fixture(program, disjoint_gm=True)
    # Reuse the same physical Mat storage across different NZ pitches. The
    # first extract in each inner loop reads a fractal the replacement writes.
    # The second extract skips that fractal entirely.
    for visits in range(5):
        calls, order = _replay_matrix_commands(original, function, {3: visits})
        overwrite = next(
            i
            for i, (call, *_) in enumerate(calls)
            if call.op.name == opname("buffer.load") and call.args[0] is original.params[1]
        )
        readers = [i for i, (call, *_) in enumerate(calls) if call.op.name == opname("buffer.extract")]
        assert len(readers) == visits
        for visit, reader in enumerate(readers):
            assert reader < overwrite
            shared = calls[reader][3] & calls[overwrite][4]
            # Each common 16x16 FP16 fractal occupies 512 physical bytes.
            assert len(shared) == (256 if visit % 2 == 0 else 0)
            if shared:
                assert (("payload", reader, "C"), ("payload", overwrite, "I")) in order


@pytest.mark.parametrize("count", [8, 32, 128])
def test_flat_production_state_avoids_copied_prefix_histories(count):
    function = many_independent_windows(count)
    production = testing.analyze_conservative_sync(function, retain_incoming_diagnostics=False)
    diagnostic = testing.analyze_conservative_sync(function, retain_incoming_diagnostics=True)
    assert not production["incoming_diagnostics_available"]
    assert all(site["incoming"] is None for site in production["sites"])
    assert diagnostic["incoming_diagnostics_available"]
    assert production["cost"]["incoming_diagnostic_facts"] == 0
    assert diagnostic["cost"]["incoming_diagnostic_facts"] > count * count
    assert production["cost"]["retained_facts"] <= 8 * count
    assert production["cost"]["conflict_summary_facts"] <= 4 * count
    assert production["cost"]["control_snapshot_facts"] == 0
    assert production["cost"]["control_merge_facts"] == 0
    assert [site["source_pipes"] for site in production["sites"]] == [
        site["source_pipes"] for site in diagnostic["sites"]
    ]
    assert production["exit_effects"] is None


@pytest.mark.parametrize("disjoint", [False, True])
def test_alias_premise_is_retained_even_when_no_domain_needs_it(disjoint):
    function = many_independent_windows(0)
    summary = analyze(function, disjoint)
    assert not summary["storage_domains"]
    assert summary["disjoint_gm"] == disjoint
    assert summary["gm_alias_contract"] == ("supplied_disjoint_roots" if disjoint else "may_alias")
    # Leaving/replacing PassContext cannot change the published premise.
    with passes.PassContext([], autosync_disjoint_gm=not disjoint):
        assert summary["disjoint_gm"] == disjoint


def test_repeated_native_fixed_claims_remain_reserved_after_storage_refinement():
    original = vec_fixture(count=3, visits=2, operation="buffer.recip")
    with passes.PassContext([], autosync_disjoint_gm=True):
        logical = testing.insert_conservative_prefixes(original)
        result = testing.lower_sync_schedule(logical, eligible_ids=list(range(6)))
    assert result["physical_cases"]
    for case in result["physical_cases"]:
        assert set(case["native_reserved_ids"]) == {
            (ir.PipeType.V, ir.PipeType.S, 0),
            (ir.PipeType.S, ir.PipeType.V, 0),
        }
    check_closed_commands(logical, result["function"], {}, range(6), compare_commands=False)


def test_certified_full_overwrite_kill_and_unsafe_refusals():
    def ci(number):
        return ir.ConstInt(number, ir.DataType.INDEX, SPAN)

    def tup(values):
        return ir.MakeTuple([ci(v) for v in values], SPAN)

    def call(name, args, result=None):
        return ir.Call(ir.get_op(name), args, result or ir.VoidType(), SPAN)

    def payload(name, args):
        return ir.EvalStmt(call(name, args), SPAN)

    gm = ir.TensorType([2, 8], ir.DataType.FP32)
    a, out = ir.Var("a", gm, SPAN), ir.Var("out", gm, SPAN)
    ub2d = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    x = ir.Var("x", ub2d, SPAN)
    y = ir.Var("y", ub2d, SPAN)
    alloc_x = ir.AssignStmt(x, call("buffer.alloc", [tup([]), ci(0)], ub2d), SPAN)
    alloc_y = ir.AssignStmt(y, call("buffer.alloc", [tup([]), ci(128)], ub2d), SPAN)

    # Full overwrite of x on V (`buffer.abs(y, x)`) after MTE2 load kills MTE2 obligation for later store.
    full_fn = ir.Function(
        "full_kill",
        [a, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                alloc_x,
                alloc_y,
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                payload("buffer.abs", [y, x]),
                payload("buffer.store", [x, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        with_kill = testing.analyze_conservative_sync(full_fn, enable_refresh_kill=True)
        no_kill = testing.analyze_conservative_sync(full_fn, enable_refresh_kill=False)
    assert with_kill["precision"] == "storage_domain_refresh_kill"
    assert no_kill["precision"] == "storage_domain_no_kill"
    assert with_kill["cost"]["killed_facts"] > 0
    assert no_kill["cost"]["killed_facts"] == 0
    assert len(with_kill["sites"][1]["refreshed_domains"]) == 1
    assert ir.PipeType.MTE2 in no_kill["sites"][2]["required_source_pipes"]
    assert ir.PipeType.MTE2 not in with_kill["sites"][2]["required_source_pipes"]

    # Conditional full overwrite without else must NOT kill MTE2 before post-branch store.
    cond_fn = ir.Function(
        "cond_no_kill",
        [a, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                alloc_x,
                alloc_y,
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                ir.IfStmt(
                    ir.ConstBool(True, SPAN),
                    ir.ControlFlowBody([payload("buffer.abs", [y, x])], [], SPAN),
                    ir.ControlFlowBody(SPAN),
                    [],
                    SPAN,
                ),
                payload("buffer.store", [x, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        cond_summary = testing.analyze_conservative_sync(cond_fn, enable_refresh_kill=True)
    assert ir.PipeType.MTE2 in cond_summary["sites"][2]["required_source_pipes"]

    # Subview partial overwrite must refuse KILL.
    sub_type = ir.BufferType([1, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    sx = ir.Var("sx", sub_type, SPAN)
    sub_src = ir.Var("sub_src", sub_type, SPAN)
    sub_fn = ir.Function(
        "subview_no_kill",
        [a, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                alloc_x,
                ir.AssignStmt(sx, call("buffer.subview", [x, tup([0, 0])], sub_type), SPAN),
                ir.AssignStmt(sub_src, call("buffer.alloc", [tup([]), ci(256)], sub_type), SPAN),
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                payload("buffer.abs", [sub_src, sx]),
                payload("buffer.store", [x, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        sub_summary = testing.analyze_conservative_sync(sub_fn, enable_refresh_kill=True)
    assert not sub_summary["sites"][1]["refreshed_domains"]
    assert ir.PipeType.MTE2 in sub_summary["sites"][2]["required_source_pipes"]

    # set_validshape / dynamic valid_shape view must refuse KILL.
    dyn_ub = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec, valid_shape=[-1, -1])
    vx = ir.Var("vx", dyn_ub, SPAN)
    vy = ir.Var("vy", dyn_ub, SPAN)
    alloc_vx = ir.AssignStmt(vx, call("buffer.alloc", [tup([1, 8]), ci(0)], dyn_ub), SPAN)
    alloc_vy = ir.AssignStmt(vy, call("buffer.alloc", [tup([1, 8]), ci(128)], dyn_ub), SPAN)
    valid_fn = ir.Function(
        "set_validshape_no_kill",
        [a, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                alloc_vx,
                alloc_vy,
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), vx]),
                payload("buffer.set_validshape", [vx, tup([2, 8])]),
                payload("buffer.abs", [vy, vx]),
                payload("buffer.store", [vx, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        valid_summary = testing.analyze_conservative_sync(valid_fn, enable_refresh_kill=True)
    assert not valid_summary["sites"][1]["refreshed_domains"]
    assert ir.PipeType.MTE2 in valid_summary["sites"][2]["required_source_pipes"]

    # Scalar point store (`buffer.write`) must refuse KILL.
    scalar_fn = ir.Function(
        "scalar_write_no_kill",
        [a, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                alloc_x,
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                payload("buffer.write", [x, tup([0, 0]), ir.ConstFloat(1.0, ir.DataType.FP32, SPAN)]),
                payload("buffer.store", [x, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        scalar_summary = testing.analyze_conservative_sync(scalar_fn, enable_refresh_kill=True)
    assert not scalar_summary["sites"][1]["refreshed_domains"]
    assert ir.PipeType.MTE2 in scalar_summary["sites"][2]["required_source_pipes"]


def test_disjoint_domain_delivery_and_loop_invariant_pruning():
    def ci(number):
        return ir.ConstInt(number, ir.DataType.INDEX, SPAN)

    def tup(values):
        return ir.MakeTuple([ci(v) for v in values], SPAN)

    def call(name, args, result=None):
        return ir.Call(ir.get_op(name), args, result or ir.VoidType(), SPAN)

    def payload(name, args):
        return ir.EvalStmt(call(name, args), SPAN)

    gm = ir.TensorType([2, 8], ir.DataType.FP32)
    a, b, out = ir.Var("a", gm, SPAN), ir.Var("b", gm, SPAN), ir.Var("out", gm, SPAN)
    ub = ir.BufferType([2, 8], ir.DataType.FP32, ir.MemorySpace.Vec)
    x, y, z1, z2 = [ir.Var(n, ub, SPAN) for n in ("x", "y", "z1", "z2")]
    allocs = [
        ir.AssignStmt(v, call("buffer.alloc", [tup([]), ci(addr)], ub), SPAN)
        for v, addr in ((x, 0), (y, 128), (z1, 256), (z2, 384))
    ]

    # Intervening MTE2 load to disjoint `y`/`b` must not wipe already-delivered MTE2->V completion on `x`.
    disjoint_fn = ir.Function(
        "disjoint_delivery",
        [a, b, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                *allocs,
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                payload("buffer.abs", [x, z1]),
                payload("buffer.load", [b, tup([0, 0]), tup([2, 8]), y]),
                payload("buffer.abs", [x, z2]),
                payload("buffer.store", [z2, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        summary = testing.analyze_conservative_sync(disjoint_fn)
    assert ir.PipeType.MTE2 in summary["sites"][3]["required_source_pipes"]
    assert ir.PipeType.MTE2 not in summary["sites"][3]["source_pipes"]
    assert summary["cost"]["suppressed_services"] >= 1
    assert summary["cost"]["certificate_omissions"] == summary["cost"]["suppressed_services"]

    # Loop-invariant delivery: x is synced MTE2->V before the loop and only read inside the loop.
    idx = ir.Var("i", ir.ScalarType(ir.DataType.INDEX), SPAN)
    loop_clean = ir.Function(
        "loop_invariant_delivery",
        [a, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                *allocs,
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                payload("buffer.abs", [x, z1]),
                ir.ForStmt(
                    idx,
                    ci(0),
                    ci(4),
                    ci(1),
                    [],
                    ir.ControlFlowBody([payload("buffer.abs", [x, z2])], [], SPAN),
                    [],
                    SPAN,
                ),
                payload("buffer.store", [z2, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        clean_summary = testing.analyze_conservative_sync(loop_clean)
    assert ir.PipeType.MTE2 in clean_summary["sites"][2]["required_source_pipes"]
    assert ir.PipeType.MTE2 not in clean_summary["sites"][2]["source_pipes"]
    assert clean_summary["cost"]["suppressed_services"] >= 1
    assert clean_summary["cost"]["certificate_omissions"] == clean_summary["cost"]["suppressed_services"]

    # Back-edge re-dirtied loop: x is overwritten on MTE2 after loop consumer, forcing MTE2->V to remain.
    loop_dirty = ir.Function(
        "loop_dirty_delivery",
        [a, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(
            [
                *allocs,
                payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                payload("buffer.abs", [x, z1]),
                ir.ForStmt(
                    idx,
                    ci(0),
                    ci(4),
                    ci(1),
                    [],
                    ir.ControlFlowBody(
                        [
                            payload("buffer.abs", [x, z2]),
                            payload("buffer.load", [a, tup([0, 0]), tup([2, 8]), x]),
                        ],
                        [],
                        SPAN,
                    ),
                    [],
                    SPAN,
                ),
                payload("buffer.store", [z2, tup([0, 0]), tup([2, 8]), out]),
                ir.ReturnStmt([out], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        type=ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    with passes.PassContext([], autosync_disjoint_gm=True):
        dirty_summary = testing.analyze_conservative_sync(loop_dirty)
    assert ir.PipeType.MTE2 in dirty_summary["sites"][2]["required_source_pipes"]
    assert ir.PipeType.MTE2 in dirty_summary["sites"][2]["source_pipes"]
    assert dirty_summary["cost"]["certificate_omissions"] == dirty_summary["cost"]["suppressed_services"]
