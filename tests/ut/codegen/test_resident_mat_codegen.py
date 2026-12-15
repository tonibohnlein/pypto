# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The NZ insert and cube read must refer to the same reserved L1 storage."""

import json
import re

import pypto
import pypto.language as pl
import pytest
from pypto import backend, ir
from pypto.backend import BackendType, pto_backend
from pypto.backend.driver import PartialCodegenError
from pypto.pypto_core import passes
from pypto.runtime.debug import pto_rebuild


def _tile_update(target_memory=None, mat_dtype=pl.FP32, mode="round"):
    patch_dtype = pl.FP32 if mat_dtype == pl.BF16 else pl.BF16

    @pl.jit
    def _update(
        base: pl.Tensor[[32, 32], mat_dtype],
        patch: pl.Tensor[[16, 32], patch_dtype],
        weight: pl.Tensor[[32, 32], mat_dtype],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="resident"):
            mat = pl.load(base, [0, 0], [32, 32], target_memory=target_memory)
            for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                src = pl.cast(pl.load(patch, [0, 0], [16, 32]), mat_dtype, mode=mode)
                mat = pl.assemble(mat, src, [16, 0])
            rhs = pl.load(weight, [0, 0], [32, 32])
            out = pl.store(pl.matmul(mat, rhs), [0, 0], out)
        return out

    return _update


def _compile(tmp_path, planner, program):
    with passes.PassContext([], memory_planner=planner):
        ir.compile(
            program.specialize(),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
            skip_ptoas=True,
        )


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("mat_dtype", [pl.BF16, pl.FP32])
def test_partial_insert_shares_cube_reservation(tmp_path, planner, mat_dtype):
    _compile(tmp_path, planner, _tile_update(mat_dtype=mat_dtype))
    files = list(tmp_path.rglob("*.pto"))
    text = "\n".join(path.read_text() for path in files)
    cube, vec = text.split("func.func @resident_aiv", 1)
    size = 32 * 32 * mat_dtype.get_byte()
    reservation = re.search(rf'pto.reserve_buffer \{{name = "([^"]+)", size = {size}\b', cube)
    assert reservation and f'name = "{reservation[1]}", peer_func = @resident_aic' in vec
    for peer, operation in ((cube, "reserve_buffer"), (vec, "import_reserved_buffer")):
        addr = re.search(rf"(%\w+) = pto\.{operation}\b", peer)
        assert addr
        wide = re.search(rf"(%\w+) = arith.extui {addr[1]} :", peer)
        assert wide
        handle = re.search(rf"(%\w+) = pto.alloc_tile addr = {wide[1]}\b", peer)
        assert handle
        if operation == "import_reserved_buffer":
            assert re.search(rf"pto.tinsert .*outs\({handle[1]} :", peer)
        else:
            assert re.search(rf"pto.(?:subview|treshape|tmov).*{handle[1]}\b", peer)
    vec_events = re.search(
        r"pto.wait_intra_block <PIPE_MTE3>, (\d+).*?pto.tinsert\b.*?pto.set_intra_block <PIPE_MTE3>, (\d+)",
        vec,
        re.DOTALL,
    )
    assert vec_events
    ready, done = map(int, vec_events.groups())
    cube_events = re.findall(r"pto.(set|wait)_intra_block <PIPE_MTE1>, (\d+)", cube)
    assert [(op, int(event)) for op, event in cube_events] == [
        ("set", ready),
        ("wait", done),
        ("set", ready + 16),
        ("wait", done + 16),
    ]
    assert "pto.tstore" not in vec
    assert "pto.tmatmul" in cube


def test_shared_l1_mixed_unit_keeps_both_endpoints_with_ptoas(tmp_path):
    if pto_backend._find_ptoas_binary() is None:
        pytest.skip("PTOAS is not installed")
    with passes.PassContext([], enable_buffer_ir=True, enable_pypto_autosync=True):
        ir.compile(
            _tile_update().specialize(),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
        )
    (receipt_path,) = (tmp_path / "ptoas").glob("*.receipt.json")
    receipt = json.loads(receipt_path.read_text())
    assert {row["function"]: row["owner"] for row in receipt["domains"]} == {
        "resident_aic": "ptoas",
        "resident_aiv": "ptoas",
    }
    assert "--enable-insert-sync" in receipt["effective_flags"]
    native = (receipt_path.parent / "resident.cpp").read_text()
    assert "set_intra_block" in native and "wait_intra_block" in native


@pytest.mark.parametrize("mat_dtype", [pl.BF16, pl.FP32])
def test_resident_update_reports_address_planner_requirement(tmp_path, mat_dtype):
    with pytest.raises(PartialCodegenError, match="resident L1 update requires the PyPTO or DSA_RP"):
        _compile(tmp_path, passes.MemoryPlanner.PTOAS, _tile_update(mat_dtype=mat_dtype))


def test_explicit_vec_target_keeps_its_placement(tmp_path):
    with pytest.raises(pypto.Error, match="crosses the AIV -> AIC boundary implicitly"):
        _compile(tmp_path, passes.MemoryPlanner.PYPTO, _tile_update(pl.Mem.Vec))


@pl.jit
def _two_updates(
    base: pl.Tensor[[48, 32], pl.FP32],
    patch: pl.Tensor[[16, 32], pl.BF16],
    weight: pl.Tensor[[32, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[48, 32], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="two_updates"):
        mat = pl.slice(base, [48, 32], [0, 0])
        for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            src = pl.cast(patch, pl.FP32)
            mat = pl.assemble(mat, src, [16, 0])
            mat = pl.assemble(mat, src, [32, 0])
        out[:, :] = pl.matmul(mat, weight, out_dtype=pl.FP32)
    return out


def test_tensor_updates_reuse_one_reservation(tmp_path):
    _compile(tmp_path, passes.MemoryPlanner.PYPTO, _two_updates)
    text = next(tmp_path.rglob("two_updates.pto")).read_text()
    cube, vec = text.split("func.func @two_updates_aiv", 1)
    assert cube.count("pto.reserve_buffer ") == vec.count("pto.import_reserved_buffer ") == 1
    writes = re.findall(r"pto.tinsert .*outs\((%\w+) :", vec)
    assert len(writes) == 2 and writes[0] == writes[1]
    assert "pto.tstore" not in vec
    assert "pto.tmatmul" in cube


@pl.jit
def _loop_updates(
    base: pl.Tensor[[48, 32], pl.FP32],
    patch: pl.Tensor[[16, 32], pl.BF16],
    weight: pl.Tensor[[32, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[48, 32], pl.FP32]],
    steps: pl.Scalar[pl.INDEX],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="loop_updates"):
        mat = pl.slice(base, [48, 32], [0, 0])
        for _, (carry, row) in pl.range(steps, init_values=(mat, pl.const(16, pl.INDEX))):
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                carry = pl.assemble(carry, pl.cast(patch, pl.FP32), [row, 0])
            updated, _next_row = pl.yield_(carry, row + 16)
        out[:, :] = pl.matmul(updated, weight, out_dtype=pl.FP32)
    return out


def test_loop_carried_mat_keeps_its_reservation(tmp_path):
    _compile(tmp_path, passes.MemoryPlanner.PYPTO, _loop_updates)
    text = next(tmp_path.rglob("loop_updates.pto")).read_text()
    cube, vec = text.split("func.func @loop_updates_aiv", 1)
    cube_init, cube_loop = cube.split("scf.for", 1)
    vec_init, vec_loop = vec.split("scf.for", 1)
    cube_body, cube_final = cube_loop.split("\n  }", 1)
    vec_body, _ = vec_loop.split("\n  }", 1)
    assert cube_init.count("pto.reserve_buffer ") == vec_init.count("pto.import_reserved_buffer ") == 1
    assert cube_body.count("pto.set_intra_block") == cube_body.count("pto.wait_intra_block") == 2
    assert "pto.tmatmul" in cube_final
    assert (
        vec_body.index("pto.wait_intra_block")
        < vec_body.index("pto.tinsert")
        < vec_body.index("pto.set_intra_block")
    )
    assert re.search(r"iter_args\([^)]*\) -> \(index\)", vec_body)
    assert "scf.yield" in vec_body
    assert "pto.tpush_to_aic" not in vec


def test_shared_update_cannot_overwrite_another_loops_seed(tmp_path):
    @pl.jit
    def update(
        base: pl.Tensor[[32, 32], pl.FP32],
        patch: pl.Tensor[[16, 32], pl.BF16],
        weight: pl.Tensor[[32, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        steps: pl.Scalar[pl.INDEX],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="two_consumers"):
            mat = pl.load(base, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                src = pl.cast(pl.load(patch, [0, 0], [16, 32]), pl.FP32)
                updated = pl.assemble(mat, src, [16, 0])
            for i, _original in pl.while_(init_values=(0, mat)):
                pl.cond(i < steps)
                replacement = pl.load(weight, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
                _next, rhs = pl.yield_(i + 1, replacement)
            out = pl.store(pl.matmul(updated, rhs), [0, 0], out)
        return out

    with pytest.raises(ValueError, match="exclusive use of the overwritten SSA value"):
        _compile(tmp_path, passes.MemoryPlanner.PYPTO, update)


def _loop_patch(step_rows, row_bias=0):
    @pl.jit
    def _bf16_patch(
        base: pl.Tensor[[48, 64], pl.BF16],
        patch: pl.Tensor[[64, 16], pl.BF16],
        weight: pl.Tensor[[64, 64], pl.BF16],
        out: pl.Out[pl.Tensor[[96, 64], pl.FP32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="bf16_patch"):
            mat = pl.slice(base, [48, 64], [0, 0])
            for step, (carry,) in pl.range(2, init_values=(mat,)):
                for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    row = lane * 16
                    window = pl.slice(patch, [16, 16], [step * 32 + row, 0])
                    carry = pl.assemble(carry, window, [row_bias + step * step_rows + row, 16])
                snapshot = pl.matmul(carry, weight, out_dtype=pl.FP32)
                out = pl.assemble(out, snapshot, [step * 48, 0])
                _updated = pl.yield_(carry)
        return out

    return _bf16_patch


_bf16_patch = _loop_patch(0, 16)
_iv_patch = _loop_patch(16)


@pl.jit
def _repeated_patch(
    base: pl.Tensor[[48, 32], pl.FP32],
    patch: pl.Tensor[[16, 32], pl.BF16],
    weight: pl.Tensor[[32, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[48, 32], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="repeated_patch"):
        mat = pl.slice(base, [48, 32], [0, 0])
        for _, (carry,) in pl.range(2, init_values=(mat,)):
            for _lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                carry = pl.assemble(carry, pl.cast(patch, pl.FP32), [16, 0])
            updated = pl.yield_(carry)
        out[:, :] = pl.matmul(updated, weight, out_dtype=pl.FP32)
    return out


@pytest.mark.parametrize(
    "fixture,owned,updates,runtime",
    [
        (fixture, owned, updates, passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER)
        for fixture, owned, updates in [
            (_tile_update(), True, 1),
            (_tile_update(mode="rint"), False, 1),
            (_bf16_patch, True, 1),
            (_iv_patch, True, 1),
            (_two_updates, True, 2),
            (_repeated_patch, True, 1),
            (_tile_update(mat_dtype=pl.BF16), False, 1),
            (_loop_updates, False, 1),
        ]
    ]
    + [
        pytest.param(_tile_update(), True, 1, passes.RuntimeKind.HOST_BUILD_GRAPH, id="hbg-owned"),
        pytest.param(
            _tile_update(mode="rint"), False, 1, passes.RuntimeKind.HOST_BUILD_GRAPH, id="hbg-delegated"
        ),
    ],
)
def test_resident_event_protocol_and_local_ownership(tmp_path, fixture, owned, updates, runtime):
    if pto_backend._find_ptoas_binary() is None:
        pytest.skip("PTOAS is not installed")
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_policy="conservative_prefix",
        runtime=runtime,
    ):
        ir.compile(
            fixture.specialize(),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=False,
        )
    (receipt_file,) = (tmp_path / "ptoas").glob("*.receipt.json")
    receipt = json.loads(receipt_file.read_text())
    text = next(tmp_path.rglob("*.pto")).read_text()
    (main_source,) = (tmp_path / "orchestration").glob("*.cpp")
    orchestration = main_source.read_text()
    # The intra-block handshakes belong to this mixed dispatch. They carry no
    # remote-signal launch requirement on either runtime.
    assert "set_may_defer" not in orchestration and "set_phase_anchor" not in orchestration
    prefix = receipt_file.name.removesuffix(".receipt.json")
    cube, vector = text.split("func.func @" + prefix + "_aiv", 1)
    assert {row["function"]: row["owner"] for row in receipt["domains"]} == {
        prefix + suffix: "pypto" if owned else "ptoas" for suffix in ("_aic", "_aiv")
    }
    assert ("--enable-insert-sync=false" if owned else "--enable-insert-sync") in receipt["effective_flags"]
    cube_protocol = re.findall(r"pto\.(barrier\s+<PIPE_ALL>|(?:set|wait)_intra_block <PIPE_MTE1>, \d+)", cube)
    # Keep the three fences around the two handshakes at each update.
    vec_protocol = re.findall(
        r"pto\.(wait_intra_block <PIPE_MTE3>, \d+|tinsert\b|set_intra_block <PIPE_MTE3>, \d+)", vector
    )
    assert len(vec_protocol) == 3 * updates
    for j in range(updates):
        wait, insert, ack = vec_protocol[3 * j : 3 * j + 3]
        assert insert == "tinsert"
        ready, done = int(wait.split(", ")[1]), int(ack.split(", ")[1])
        assert cube_protocol[7 * j : 7 * j + 7] == [
            "barrier <PIPE_ALL>",
            f"set_intra_block <PIPE_MTE1>, {ready}",
            f"wait_intra_block <PIPE_MTE1>, {done}",
            "barrier <PIPE_ALL>",
            f"set_intra_block <PIPE_MTE1>, {ready + 16}",
            f"wait_intra_block <PIPE_MTE1>, {done + 16}",
            "barrier <PIPE_ALL>",
        ]
    assert cube.index("pto.reserve_buffer") < cube.index("pto.tmatmul")
    assert vector.index("pto.import_reserved_buffer") < vector.index("pto.tinsert")
    if fixture in (_repeated_patch, _bf16_patch, _iv_patch):
        for endpoint in (cube, vector):
            assert (
                endpoint.index("scf.for")
                < endpoint.index("intra_block")
                < endpoint.index("\n  }", endpoint.index("scf.for"))
            )
    if owned:
        cpp = receipt_file.parent / (prefix + ".cpp")
        native = cpp.read_text()
        report = json.loads((tmp_path / "report" / "autosync.json").read_text())
        assert {row["autosync_access_precision"] for row in report["kernels"]} == {"enclosure"}
        assert "TINSERT(" in native and "TMATMUL(" in native
        assert "set_flag(PIPE_V, PIPE_MTE3," in native and "wait_flag(PIPE_M, PIPE_FIX," in native
        vec_native = native.split(f"void {prefix}_aiv(", 1)[1]
        assert (
            re.findall(r"\b(wait_intra_block|TINSERT|set_intra_block)\(", vec_native)
            == ["wait_intra_block", "TINSERT", "set_intra_block"] * updates
        )
        if fixture is _bf16_patch:
            cpp.unlink()
            assert pto_rebuild.rebuild_kernel_cpp_from_pto(tmp_path)
            assert cpp.read_text() == native


@pytest.mark.parametrize("damage", ["system.bar_all", "buffer.load", "overlapping_mat", "short_ub_tail"])
def test_resident_pair_refuses_missing_proofs(tmp_path, damage):
    binding = ir.get_op_buffer_result_spec("buffer.bind_reserved_mat")
    assert binding.behavior == ir.BufferResultBehavior.Borrow and binding.alias_arg == 0
    with passes.PassContext(
        [], enable_buffer_ir=True, enable_pypto_autosync=True, autosync_policy="conservative_prefix"
    ):
        ir.compile(
            _tile_update().specialize(),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            dump_passes=True,
            skip_ptoas=True,
        )
    dumped = next((tmp_path / "passes_dump").glob("*_after_LowerTileToBuffer.msgpack"))
    before = ir.deserialize_from_file(str(dumped))
    endpoint = before.get_function("resident_aiv" if damage == "short_ub_tail" else "resident_aic")
    statements = list(endpoint.body.stmts)
    if damage in ("overlapping_mat", "short_ub_tail"):
        space = ir.MemorySpace.Mat if damage == "overlapping_mat" else ir.MemorySpace.Vec
        index, alloc = next(
            (i, stmt)
            for i, stmt in enumerate(statements)
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == "buffer.alloc"
            and stmt.var.type.memory_space == space
            and (space == ir.MemorySpace.Mat or stmt.var.type.dtype == ir.DataType.BF16)
        )
        # The cube reservation starts at zero. On AIV the logical BF16 buffer
        # fits at UB's end but the last native 256-byte vector read does not.
        capacity = backend.get_backend_instance(BackendType.Ascend950).get_mem_size(space)
        offset = 512 if damage == "overlapping_mat" else capacity - 16 * 32 * 2
        address = ir.ConstInt(offset, alloc.value.args[1].type.dtype, alloc.span)
        call = ir.Call(alloc.value.op, [alloc.value.args[0], address], alloc.var.type, alloc.span)
        statements[index] = ir.AssignStmt(alloc.var, call, alloc.span)
    else:
        index = next(
            i
            for i, s in enumerate(statements)
            if isinstance(s, ir.EvalStmt) and isinstance(s.expr, ir.Call) and s.expr.op.name == damage
        )
        del statements[index]
    damaged = ir.Function(
        endpoint.name,
        list(zip(endpoint.params, endpoint.param_directions, strict=True)),
        endpoint.return_types,
        ir.SeqStmts(statements, endpoint.span),
        endpoint.span,
        endpoint.func_type,
        endpoint.level,
        endpoint.role,
        attrs=endpoint.attrs,
        ir_stage=endpoint.ir_stage,
    )
    changed = ir.Program(
        [damaged if fn.name == endpoint.name else fn for fn in before.functions.values()],
        before.name,
        before.span,
    )
    with passes.PassContext(
        [], enable_buffer_ir=True, enable_pypto_autosync=True, autosync_policy="conservative_prefix"
    ):
        backend.set_backend_type(BackendType.Ascend950)
        for source, expected in ((before, True), (changed, False)):
            result = passes.realize_sync(require_whole_module=False)(source)
            for suffix in ("aic", "aiv"):
                assert bool(result.get_function(f"resident_{suffix}").attrs.get("pypto_autosync")) == expected


def test_last_visit_lane_one_outside_shared_mat_delegates_pair(tmp_path):
    with passes.PassContext(
        [], enable_buffer_ir=True, enable_pypto_autosync=True, autosync_policy="conservative_prefix"
    ):
        ir.compile(
            _loop_patch(32).specialize(),
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=True,
        )
    report = json.loads((tmp_path / "report" / "autosync.json").read_text())
    assert {k["function"]: k["selected_route"] for k in report["kernels"]} == {
        "bf16_patch_aic": "ptoas",
        "bf16_patch_aiv": "ptoas",
    }
