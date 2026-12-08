# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Gate 5 acceptance controls: fused vs staged reload agreement and versioned transport rejections."""

import pytest
from pypto import ir, passes

from .test_autosync_op_generalization import _alloc, _gm_tensor, _load, _store, _vec_type
from .test_rotating_prefix_capture import OPTIONS, _vector_streams
from .test_tilelang_gemm_sync import check_multislot_closed_commands, walk_stmts

pytestmark = pytest.mark.usefixtures("ascend_backend")

SPAN = ir.Span("gate5.py", 1, 1)


def _make_simple_placed_program() -> ir.Program:
    vec_t = _vec_type(8, 8, ir.DataType.FP32)
    gm_in = _gm_tensor("in0", 8, 8, ir.DataType.FP32)
    gm_out = _gm_tensor("out0", 8, 8, ir.DataType.FP32)
    x, alloc_x = _alloc("x", vec_t, 0)
    y, alloc_y = _alloc("y", vec_t, 256)
    add_xy = ir.EvalStmt(ir.Call(ir.get_op("buffer.add"), [y, x, x], ir.VoidType(), SPAN), SPAN)
    fn = ir.Function(
        "worker",
        [gm_in, gm_out],
        [],
        ir.SeqStmts(
            [
                alloc_x,
                alloc_y,
                _load(gm_in, x, 8, 8),
                add_xy,
                _store(y, gm_out, 8, 8),
                ir.ReturnStmt([], SPAN),
            ],
            SPAN,
        ),
        SPAN,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
    return ir.Program([fn], "Gate5Simple", SPAN)


def _sync_command_signature(fn: ir.Function) -> list[str]:
    ops: list[str] = []

    def walk(stmt: ir.Stmt) -> None:
        if isinstance(stmt, ir.SeqStmts):
            for s in stmt.stmts:
                walk(s)
        elif isinstance(stmt, ir.ForStmt):
            walk(stmt.body.stmts)
        elif isinstance(stmt, ir.IfStmt):
            walk(stmt.then_body.stmts)
            if stmt.else_body is not None:
                walk(stmt.else_body.stmts)
        elif isinstance(stmt, ir.EvalStmt) and isinstance(stmt.expr, ir.Call):
            name = stmt.expr.op.name
            if "flag" in name or "barrier" in name or name.startswith("sync."):
                ops.append(str(stmt))

    walk(fn.body)
    return ops


def _get_worker(prog: ir.Program) -> ir.Function:
    return next(fn for fn in prog.functions.values() if fn.name == "worker")


def _with_worker_attr(prog: ir.Program, key: str, value) -> ir.Program:
    (fn,) = prog.functions.values()
    attrs = dict(fn.attrs)
    if value is None:
        del attrs[key]
    else:
        attrs[key] = value
    updated = ir.Function(
        fn.name,
        list(zip(fn.params, fn.param_directions, strict=True)),
        list(fn.return_types),
        fn.body,
        fn.span,
        fn.func_type,
        attrs=attrs,
        ir_stage=fn.ir_stage,
    )
    return ir.Program([updated], prog.name, prog.span)


def test_gate5_fused_and_serialized_staged_plans_agree():
    """Fused and serialized staged lowering emit identical commands."""
    program = _make_simple_placed_program()

    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        fused = passes.realize_sync()(program)

    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        inserted = passes.insert_sync()(program)
        worker_staged = _get_worker(inserted)
        assert worker_staged.attrs.get("autosync_staged_schema_version") == 1
        assert worker_staged.attrs.get("autosync_staged_target") == "a2a3"

        reloaded = ir.deserialize(ir.serialize(inserted))
        optimized = passes.optimize_sync()(reloaded)
        lowered = passes.lower_sync()(optimized)

    fused_fn = _get_worker(fused)
    lowered_fn = _get_worker(lowered)
    assert fused_fn.attrs.get("pypto_autosync") is True
    assert lowered_fn.attrs.get("pypto_autosync") is True
    assert "autosync_staged_schema_version" not in lowered_fn.attrs
    assert "autosync_staged_target" not in lowered_fn.attrs
    assert _sync_command_signature(fused_fn) == _sync_command_signature(lowered_fn)
    assert len(_sync_command_signature(lowered_fn)) > 0
    assert str(fused_fn.body) == str(lowered_fn.body)


def test_gate5_staged_transport_rejects_bad_schema_and_target():
    """LowerSync fails closed on unsupported staged schema version or target mismatch."""
    program = _make_simple_placed_program()
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        inserted = passes.insert_sync()(program)

    # 1. Tamper schema version -> must be rejected.
    bad_schema_prog = _with_worker_attr(
        ir.deserialize(ir.serialize(inserted)), "autosync_staged_schema_version", 99
    )
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        with pytest.raises(ValueError, match="schema version"):
            passes.lower_sync()(bad_schema_prog)

    # 2. Tamper staged target -> must be rejected.
    bad_target_prog = _with_worker_attr(
        ir.deserialize(ir.serialize(inserted)), "autosync_staged_target", "a5"
    )
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        with pytest.raises(ValueError, match="target mismatch"):
            passes.lower_sync()(bad_target_prog)


@pytest.mark.parametrize("key", ["autosync_staged_schema_version", "autosync_staged_target"])
def test_incomplete_staged_metadata(key):
    with passes.PassContext([], enable_pypto_autosync=True, autosync_policy="conservative_prefix"):
        inserted = passes.insert_sync()(_make_simple_placed_program())
        with pytest.raises(ValueError, match="Incomplete staged"):
            passes.lower_sync()(_with_worker_attr(inserted, key, None))


def test_rotating_plan_survives_reload_and_rejects_wrong_bank():
    with passes.PassContext([], **OPTIONS):
        source = _vector_streams(1)
        staged = passes.insert_sync()(source)
        optimized = passes.optimize_sync()(ir.deserialize(ir.serialize(staged)))
        owner = next(iter(optimized.functions.values()))
        wire = owner.attrs["autosync_staged_resources"]
        assert "\nphase " in wire
        realized = passes.realize_sync()(source)
        lowered = passes.lower_sync()(ir.deserialize(ir.serialize(optimized)))
        assert str(next(iter(lowered.functions.values())).body) == str(
            next(iter(realized.functions.values())).body
        )

        lines = wire.splitlines()
        i = next(idx for idx, line in enumerate(lines) if line.startswith("phase "))
        lines[i] = lines[i].rsplit(" ", 1)[0] + " 99"
        bad = "\n".join(lines) + "\n"
        for changed, reason in (
            (bad, "literal ID"),
            (wire.replace("owner_digest=", "owner_digest=wrong"), "Stale rotating"),
            (wire.replace("assumptions_digest=", "assumptions_digest=wrong"), "Stale rotating"),
            (None, "Missing staged"),
        ):
            corrupt = _with_worker_attr(optimized, "autosync_staged_resources", changed)
            with pytest.raises(ValueError, match=reason):
                passes.lower_sync()(corrupt)


def test_retained_sibling_after_rotating_loop_on_outer_backedge():
    source = _vector_streams(1, retained_sibling=True)
    owner = next(iter(source.functions.values()))
    loop = next(
        s
        for s in walk_stmts(owner.body)
        if isinstance(s, ir.ForStmt) and s.loop_var.name_hint == "child_visit"
    )
    with passes.PassContext([], **OPTIONS):
        (child,) = passes.prepare_eventful_sync_children(owner, [loop])
        inserted = passes.insert_sync(eventful_children=[child])(source)
        staged = next(iter(inserted.functions.values()))
        assert "autosync_staged_resources" in staged.attrs
        assert staged.attrs["autosync_retained_child_count"] == 1
        automatic = passes.insert_sync()(source)
        (auto_owner,) = automatic.functions.values()
        assert auto_owner.attrs["autosync_retained_child_count"] == 1
        wire = auto_owner.attrs["autosync_staged_resources"]
        lines = wire.splitlines()
        i = next(i for i, line in enumerate(lines) if line.startswith("command "))
        moved = lines.copy()
        command = moved[i].split()
        command[1] = str(int(command[1]) + 1)
        moved[i] = " ".join(command)
        for changed in (moved, [line for line in lines if not line.startswith("command ")]):
            corrupted = _with_worker_attr(automatic, "autosync_staged_resources", "\n".join(changed) + "\n")
            with pytest.raises(ValueError, match="composed sync placement"):
                passes.lower_sync()(corrupted)
        automatic = passes.optimize_sync()(ir.deserialize(ir.serialize(automatic)))
        (auto_physical,) = passes.lower_sync()(ir.deserialize(ir.serialize(automatic))).functions.values()
        (fused,) = passes.realize_sync()(source).functions.values()
        assert fused.attrs["pypto_autosync"] is True
        assert str(fused.body) == str(auto_physical.body)
        optimized = passes.optimize_sync()(ir.deserialize(ir.serialize(inserted)))
        physical = next(iter(passes.lower_sync()(optimized).functions.values()))
        assert physical.attrs.get("pypto_autosync") is True
        check_multislot_closed_commands(
            next(iter(optimized.functions.values())), physical, {}, hardware_source=owner, tensor_bases={0: 0}
        )
        check_multislot_closed_commands(
            next(iter(automatic.functions.values())), fused, {}, hardware_source=owner, tensor_bases={0: 0}
        )


def test_retained_sibling_with_overlapping_storage_keeps_parent_protocol():
    source = _vector_streams(1, retained_sibling=True, share_child_storage=True)
    (owner,) = source.functions.values()
    child_scope = next(
        s
        for s in walk_stmts(owner.body)
        if isinstance(s, ir.ForStmt) and s.loop_var.name_hint == "child_visit"
    )
    with passes.PassContext([], **OPTIONS):
        (child,) = passes.prepare_eventful_sync_children(owner, [child_scope])
        staged = passes.insert_sync(eventful_children=[child])(source)
        (logical,) = staged.functions.values()
        assert logical.attrs["autosync_retained_child_count"] == 1
        assert "autosync_staged_resources" not in logical.attrs
        (physical,) = passes.lower_sync()(passes.optimize_sync()(staged)).functions.values()
        assert physical.attrs["pypto_autosync"] is True
