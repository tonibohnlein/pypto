# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exact demand across point DMA, scalar control, and optional neighboring payloads."""

from itertools import combinations

import pytest
from pypto import ir, passes, testing

from .sync_closed_command_oracle import ClosedCommands
from .test_compact_sync_analysis import placed_tile

pytestmark = pytest.mark.usefixtures("ascend_backend")


def point_chain(shape, *, disjoint=False, extra_reader=False):
    span = ir.Span.unknown()
    index, integer = ir.DataType.INDEX, ir.DataType.INT32

    def literal(n):
        return ir.ConstInt(n, index, span)

    def coord(*entries):
        return ir.MakeTuple([literal(n) if isinstance(n, int) else n for n in entries], span)

    def payload(op, *args):
        return ir.EvalStmt(ir.Call(ir.get_op(op), list(args), ir.VoidType(), span), span)

    def sequence(*statements):
        return ir.SeqStmts([*statements, ir.YieldStmt([], span)], span)

    def guard(left, right, *statements):
        return ir.IfStmt(ir.Lt(left, right, ir.DataType.BOOL, span), sequence(*statements), None, [], span)

    def read(name):
        scalar = ir.Var(name, ir.ScalarType(integer), span)
        operation = ir.Call(ir.get_op("buffer.read"), [point, coord(0, 0)], scalar.type, span)
        return scalar, ir.AssignStmt(scalar, operation, span)

    ids = ir.Var("indices", ir.TensorType([8], integer), span)
    rows = ir.Var("rows", ir.TensorType([8, 8], integer), span)
    output = ir.Var("output", ir.TensorType([8, 8], integer), span)
    limit = ir.Var("limit", ir.ScalarType(index), span)
    visit = ir.Var("visit", ir.ScalarType(index), span)
    point_ty = ir.BufferType([1, 8], integer, ir.MemorySpace.Vec, valid_shape=[1, 1])
    row_ty = ir.BufferType([1, 8], integer, ir.MemorySpace.Vec)
    point, point_alloc = placed_tile("point", point_ty, 0, span)
    row, row_alloc = placed_tile("row", row_ty, 32 if disjoint else 0, span)

    def loop(*body):
        return ir.ForStmt(visit, literal(0), literal(4), literal(1), [], sequence(*body), [], span)

    def load_id(position):
        return payload("buffer.load", ids, coord(position), coord(1), point)

    def copy_row(source_row, dest_row):
        return [
            payload("buffer.load", rows, coord(ir.Cast(source_row, index, span), 0), coord(1, 8), row),
            payload("buffer.store", row, coord(dest_row, 0), coord(1, 8), output),
        ]

    params = [ids, rows, (output, ir.ParamDirection.Out), limit]
    body = [point_alloc, row_alloc]
    if shape == "guarded_sequence":
        # An unrolled work-list builder. A skipped middle block can give the
        # following scalar write a different preceding active payload.
        for position in (0, 2, 1):
            current, get = read(f"value_{position}")
            write = payload("buffer.write", point, coord(0, 0), ir.ConstInt(position, integer, span))
            store = payload("buffer.store", point, coord(ir.Cast(current, index, span)), coord(1), ids)
            body.append(guard(literal(position), limit, load_id(position), get, write, store))
        params[0] = (ids, ir.ParamDirection.InOut)
    else:
        source_row, get_row = read("row_index")
        transfer = copy_row(ir.ConstInt(0, integer, span) if disjoint else source_row, visit)
        if extra_reader:
            # A scalar read and a store both read the local point. This store
            # uses a constant address and has no dependence on the read.
            transfer.insert(0, payload("buffer.store", point, coord(0), coord(1), ids))
            params[0] = (ids, ir.ParamDirection.InOut)
        if shape == "lookup_then_loop":
            body.extend([load_id(0), get_row, loop(*transfer)])
        elif shape == "expired_scalar_expression":
            # Reuse the identical IR node once within and once after the scope
            # of its input. A new outer binding cannot revive that input.
            shared = ir.Cast(source_row, index, span)
            active = guard(shared, limit, *transfer)
            body.append(loop(load_id(visit), get_row, active))
            shadow = ir.Var("shadow", ir.ScalarType(index), span)
            body.extend([ir.AssignStmt(shadow, literal(0), span), guard(shared, limit, load_id(0))])
        elif shape == "guarded_lookup":
            body.append(loop(guard(visit, limit, load_id(visit), get_row, *transfer)))
        elif shape == "holey_lookup":
            parity = ir.FloorMod(visit, literal(2), index, span)
            body.append(loop(guard(parity, limit, load_id(visit), get_row, *transfer)))
        elif shape == "data_guarded_lookup":
            length, get_length = read("length")
            active = guard(literal(0), ir.Cast(length, index, span), load_id(visit), get_row, *transfer)
            body.append(loop(guard(visit, limit, load_id(visit), get_length, active)))
        else:
            raise AssertionError(shape)
    body.append(ir.ReturnStmt([], span))
    function = ir.Function(
        "worker",
        params,
        [],
        ir.SeqStmts(body, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([function], "PointChain", span)


def row_inputs():
    memory = {("gm", byte): (byte // 4) % 2 for byte in range(32)}
    memory.update({("gm", 4096 + byte): (byte // 32) % 2 for byte in range(256)})
    return memory


def attempts(program):
    with passes.PassContext([], enable_pypto_autosync=True):
        return testing.audit_ordinary_sync(program, "worker", bind_physical=True)


@pytest.mark.parametrize(
    "shape", ["guarded_sequence", "lookup_then_loop", "guarded_lookup", "data_guarded_lookup"]
)
def test_exact_demand_for_optional_point_dma_chains(shape):
    program = point_chain(shape)
    report = attempts(program)
    selected = report["attempts"][-1]
    assert selected["candidate"] == "exact structured chain", report["attempts"]
    assert selected["stage"] == "ready", report["attempts"]
    mathematics = selected["mathematics"]
    assert mathematics["adjacencies"] and mathematics["demands"]
    assert all(edge["source_pipe"] != edge["target_pipe"] for edge in mathematics["demands"])
    if shape == "guarded_sequence":
        assert any(edge["source_pipe"] == edge["target_pipe"] for edge in mathematics["adjacencies"])
    assert report["function"].attrs["pypto_autosync"]
    original = program.get_function("worker")
    for limit in (0, 2, 4):
        for output_base in (4096, 8192):
            # Alternate selected/skipped visits in the payload-controlled case.
            # Comparing against the original checks scalar-dependent addresses as well as control.
            env = dict(tensor_bases={0: 0, 1: 4096, 2: output_base}, scalar_memory=row_inputs())
            before = ClosedCommands(original, {3: limit}, range(8), **env)
            before.run()
            after = ClosedCommands(report["function"], {3: limit}, range(8), **env)
            observed = after.run()  # Includes consumption-before-republication and final event closure.
            assert before.payloads == after.payloads
            assert before.scalar_memory == after.scalar_memory
            payload_count = len(before.payloads)
            if shape == "guarded_sequence":
                assert payload_count == 4 * sum(i < limit for i in (0, 2, 1))
            elif shape == "lookup_then_loop":
                assert payload_count == 10
            elif shape == "guarded_lookup":
                assert payload_count == 4 * limit
            elif shape == "data_guarded_lookup":
                assert payload_count == 2 * limit + 4 * (limit // 2)
            for source, target in combinations(range(payload_count), 2):
                assert (("payload", source, "C"), ("payload", target, "I")) in observed


class OrderedPhysicalCommands(ClosedCommands):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tape = []

    def physical(self, call):
        name = call.op.name
        # The archived emitter leaves the terminal drain to its caller.
        if name != "system.bar_all":
            self.tape.append((name, tuple(sorted(call.kwargs.items()))))
        super().physical(call)

    def payload(self, call, env):
        previous = len(self.payloads)
        super().payload(call, env)
        self.tape.extend(self.payloads[previous:])


@pytest.mark.parametrize(
    ("shape", "compact"),
    [
        ("lookup_then_loop", True),
        ("guarded_lookup", True),
        ("data_guarded_lookup", True),
        ("holey_lookup", False),
    ],
)
def test_physical_chain_compaction_preserves_the_ordered_tape(shape, compact):
    program = point_chain(shape)
    with passes.PassContext([], enable_pypto_autosync=True):
        logical = passes.insert_sync()(program).get_function("worker")
        bound = testing.audit_ordinary_sync(program, "worker", bind_physical=True, eligible_ids=[2])
    assert bound["attempts"][-1]["candidate"] == "exact structured chain", bound["attempts"]
    assert bound["attempts"][-1]["stage"] == "ready", bound["attempts"]
    original = testing.emit_closed_prefix_sync_plan(
        logical,
        testing.freeze_closed_prefix_sync_plan(logical, eligible_ids=[2], complete_invocation=True),
        eligible_ids=[2],
        complete_invocation=True,
    )
    assert "sync_history_" in ir.python_print(original)
    assert ("sync_history_" not in ir.python_print(bound["function"])) == compact
    for limit in (-1, 0, 1, 2, 4, (1 << 63) - 1):
        for invert in (False, True) if shape == "data_guarded_lookup" else (False,):
            memory = row_inputs()
            if invert:
                # Flip which chunks end in a scalar read or a store, including the final chunk.
                for byte in range(32):
                    memory["gm", byte] ^= 1
            before = OrderedPhysicalCommands(original, {3: limit}, [2], scalar_memory=memory)
            after = OrderedPhysicalCommands(bound["function"], {3: limit}, [2], scalar_memory=memory)
            before.run()
            after.run()
            assert before.tape == after.tape
            assert before.scalar_memory == after.scalar_memory


def test_shared_operand_cannot_outlive_lexical_binding():
    report = attempts(point_chain("expired_scalar_expression"))
    attempt = next(item for item in report["attempts"] if item["candidate"] == "exact structured chain")
    assert attempt["stage"] == "analysis" and attempt["mathematics"] is None
    reason = attempt["reason"]
    assert "outside its defining scope" in reason or "lacks a ready definition" in reason


@pytest.mark.parametrize("options", [{"disjoint": True}, {"extra_reader": True}])
def test_structured_chain_requires_written_common_bytes_at_every_transition(options):
    program = point_chain("guarded_lookup", **options)
    report = attempts(program)
    attempt = next(item for item in report["attempts"] if item["candidate"] == "exact structured chain")
    assert attempt["stage"] == "analysis" and attempt["mathematics"] is None, attempt
    assert "mandatory local storage conflict" in attempt["reason"]


def test_structured_chain_binds_one_bank_per_direction_and_retains_unbound_demand():
    program = point_chain("guarded_lookup")
    with passes.PassContext([], enable_pypto_autosync=True):
        one = testing.audit_ordinary_sync(program, "worker", bind_physical=True, eligible_ids=[2])
        none = testing.audit_ordinary_sync(program, "worker", bind_physical=True, eligible_ids=[])
    selected = one["attempts"][-1]
    assert (selected["candidate"], selected["stage"]) == ("exact structured chain", "ready")
    refused = next(item for item in none["attempts"] if item["candidate"] == "exact structured chain")
    assert refused["stage"] == "physical binding" and refused["logical"] is not None
    assert refused["mathematics"]["demands"] == selected["mathematics"]["demands"]
    actual = ClosedCommands(one["function"], {3: 4}, [2], scalar_memory=row_inputs())
    actual.run()
    assert actual.reuses and all(ids == {2} for ids in actual.ids.values())
    assert len(actual.acquisitions) == len(actual.payloads) - 1


def test_serialized_structured_chain_rechecks_consumption_after_history_is_damaged():
    program = point_chain("lookup_then_loop")
    with passes.PassContext([], enable_pypto_autosync=True):
        owner = ir.deserialize(ir.serialize(passes.insert_sync()(program))).get_function("worker")

    class DisableReverse(ir.IRMutator):
        changed = 0

        def visit_for_stmt(self, loop):
            *body, terminal = loop.body.stmts
            # The preceding pipe is either S or MTE3, so one branch decides
            # which pair to execute at the first load of each visit.
            assert isinstance(body[0], ir.IfStmt) and body[0].else_body is not None
            assert isinstance(terminal, ir.YieldStmt)
            *original_results, history = terminal.value
            assert isinstance(history, ir.ConstInt) and history.value == int(ir.PipeType.MTE3)
            # Pretend that the previous visit ended on S. This suppresses the
            # true MTE3 -> MTE2 relay between consecutive row transfers.
            wrong = ir.ConstInt(int(ir.PipeType.S), ir.DataType.INDEX, terminal.span)
            self.changed += 1
            body.append(ir.YieldStmt([*original_results, wrong], terminal.span))
            return ir.ForStmt(
                loop.loop_var,
                loop.start,
                loop.stop,
                loop.step,
                loop.iter_args,
                ir.SeqStmts(body, loop.span),
                loop.return_vars,
                loop.span,
            )

    mutation = DisableReverse()
    damaged = mutation.visit_function(owner)
    assert mutation.changed == 1
    assert damaged.attrs["autosync_analysis_policy"] == "exact_structured_chain"
    arguments = dict(eligible_ids=[2], complete_invocation=True)
    try:
        archive = testing.freeze_closed_prefix_sync_plan(damaged, **arguments)
    except ValueError as error:
        # The general binder may need a reverse ACK on an occupied bank.
        assert "role reservation unavailable" in str(error) or "consuming-event reuse" in str(error)
    else:
        repaired = testing.emit_closed_prefix_sync_plan(damaged, archive, **arguments)
        actual = ClosedCommands(repaired, {3: 4}, [2], scalar_memory=row_inputs())
        actual.run()
        assert actual.reuses
        assert ("acquire", ir.PipeType.MTE3, ir.PipeType.MTE2) in actual.trace


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
