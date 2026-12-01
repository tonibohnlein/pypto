# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Row recipes through production autosync, under declared scratch enclosures."""

import importlib.util
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto import codegen, ir, passes, testing
from pypto._function_attrs import AUTOSYNC_FALLBACK_REASON_ATTR, PYPTO_AUTOSYNC_ATTR
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _run_ptoas
from pypto.debug import torch_codegen
from pypto.ir.pass_manager import PassManager
from pypto.runtime import RunConfig

from .sync_matmul_oracle import interpret, validate
from .sync_physical_oracle import run_physical
from .test_autosync_switch import apply_hybrid
from .test_physical_sync_realization import check

pytestmark = pytest.mark.usefixtures("ascend_backend")


def row_fixture(count=None, visits=1, scratch_io=False, scratch_alias=False):
    """Small softmax structure with shared scratch, repeated visits and resets.

    Optional DMA consumers make scratch ownership observable outside V. The
    enclosing workspace is the declared model, not an exact native footprint.
    """
    span = ir.Span.unknown()
    fp, index = ir.DataType.FP32, ir.DataType.INDEX

    def ci(x):
        return ir.ConstInt(x, index, span)

    def tup(xs):
        return ir.MakeTuple([ci(x) for x in xs], span)

    def call(name, args, ty=None):
        return ir.Call(ir.get_op(name), args, ty or ir.VoidType(), span)

    def payload(name, args):
        return ir.EvalStmt(call(name, args), span)

    definitions = []

    def alloc(name, address, column=False):
        ty = ir.BufferType(
            [8, 1] if column else [8, 8],
            fp,
            ir.MemorySpace.Vec,
            blayout=ir.TileLayout.col_major if column else ir.TileLayout.row_major,
        )
        var = ir.Var(name, ty, span)
        definitions.append(ir.AssignStmt(var, call("buffer.alloc", [tup([]), ci(address)], ty), span))
        return var

    a, out, workspace_out = [
        ir.Var(n, ir.TensorType([8, 8], fp), span) for n in ["a", "out", "workspace_out"]
    ]
    x = alloc("x", 0)
    scratch = alloc("scratch", 0 if scratch_alias else 512)
    column = alloc("column", 1024, column=True)
    z = alloc("z", 1536)
    body = list(definitions)
    for visit in range(visits):
        statements = [payload("buffer.load", [a, tup([0, 0]), tup([8, 8]), x])]
        if scratch_io:
            statements.append(payload("buffer.load", [a, tup([0, 0]), tup([8, 8]), scratch]))
        statements.extend(
            [
                payload("buffer.row_max", [x, scratch, column]),
                payload("buffer.row_expand_sub", [x, column, z]),
                payload("buffer.exp", [z, z]),
                payload("buffer.row_sum", [z, scratch, column]),
                payload("buffer.row_expand_div", [z, column, z]),
                payload("buffer.store", [z, tup([0, 0]), tup([8, 8]), out]),
            ]
        )
        if scratch_io:
            statements.append(payload("buffer.store", [scratch, tup([0, 0]), tup([8, 8]), workspace_out]))
        if count is None:
            body.extend(statements)
        else:
            iv = ir.Var(f"i{visit}", ir.ScalarType(index), span)
            body.append(
                ir.ForStmt(
                    iv,
                    ci(0),
                    ci(count),
                    ci(1),
                    [],
                    ir.SeqStmts([*statements, ir.YieldStmt([], span)], span),
                    [],
                    span,
                )
            )
    body.append(ir.ReturnStmt([out, workspace_out], span))
    return ir.Function(
        "row_pipeline",
        [a, (out, ir.ParamDirection.InOut), (workspace_out, ir.ParamDirection.InOut)],
        [out.type, workspace_out.type],
        ir.SeqStmts(body, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("count", [None, 0, 1, 3])
@pytest.mark.parametrize("scratch_io", [False, True])
def test_row_access_covers_selectors_and_commands(count, scratch_io):
    original = row_fixture(count, visits=2, scratch_io=scratch_io)
    retained = testing.analyze_placed_sync(original, True)
    # Expands original effects independently of the compiler's storage atoms,
    # and checks actual retained covers, four event queries and selectors.
    validate(original, retained)
    physical, _, _, _ = check(original, list(range(6)))
    # The FP32 reductions use the generic vector implementation. The macro
    # catalog also covers integer overloads with private V/S events.
    assert not physical["native_reserved_ids"]
    emitted = apply_hybrid([original])[original.name]
    assert dict(emitted.attrs)[PYPTO_AUTOSYNC_ATTR] == (count != 0)
    run_physical(original, emitted, range(6))


def test_scratch_alias_refuses_without_mutating_input():
    original = row_fixture(scratch_alias=True)
    with pytest.raises(ValueError, match="requires disjoint placed"):
        testing.analyze_placed_sync(original, True)
    emitted = apply_hybrid([original])[original.name]
    assert not dict(emitted.attrs)[PYPTO_AUTOSYNC_ATTR]
    ir.assert_structural_equal(original.body, emitted.body)


def test_repeated_row_pipeline_is_compact():
    sizes = []
    for count in [4, 16, 1024, 1000000]:
        retained = testing.analyze_placed_sync(row_fixture(count, visits=2), True)
        d = retained.describe()
        physical = retained.realize_physical("a2a3", list(range(6)))
        sizes.append(
            (
                d["cells"],
                d["analyzed_occurrences"],
                tuple(len(r["demands"]) for r in d["regions"]),
                physical["set_sites"],
                physical["wait_sites"],
                physical["barrier_sites"],
            )
        )
    assert all(size == sizes[0] for size in sizes)


def load_example(file, name):
    path = Path(__file__).resolve().parents[4] / "examples/intermediate" / file
    spec = importlib.util.spec_from_file_location("row_sync_" + name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def softmax_original_and_emitted():
    kernel = load_example("02_softmax.py", "tile_softmax")
    args = [torch.empty(64, 64), torch.empty(64, 64)]
    config = RunConfig(arch=BackendType.Ascend910)
    functions = []
    for enabled in [False, True]:
        with passes.PassContext(
            [],
            enable_buffer_ir=True,
            memory_planner=passes.MemoryPlanner.PYPTO,
            enable_pypto_autosync=enabled,
            autosync_disjoint_gm=True,
        ):
            program = kernel.lower(*args, config=config)
        functions.append(next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIV))
    return functions


def test_original_softmax_selects_pypto_and_preserves_payloads():
    original, emitted = softmax_original_and_emitted()
    assert dict(emitted.attrs)[PYPTO_AUTOSYNC_ATTR]
    validate(original, testing.analyze_placed_sync(original, True))
    _, _, order = run_physical(original, emitted, range(6))
    # The first row broadcast reads the preceding reduction, and the later
    # reduction reads the result of the exponential.
    assert ((1, True), (2, False)) in order
    assert ((3, True), (4, False)) in order
    # Payload data/control are unchanged; modeled scratch writes remain visible.
    assert len(interpret(original)[1]) == 7


@pytest.mark.parametrize("rows,columns", [(8, 8), (16, 64), (32, 128)])
@pytest.mark.parametrize("visits", [1, 3])
def test_column_broadcast_uses_shared_buffer_contract_and_exact_order(rows, columns, visits, tmp_path):
    # This family repeats a row carrier across matrix rows. It is deliberately
    # distinct from row_expand's column-major carrier and implicit scratch.
    program = pl.parse_program(f"""
@pl.program
class ColumnBroadcast:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[{rows}, {columns}], pl.FP32],
               scale: pl.Tensor[[1, {columns}], pl.FP32],
               out: pl.InOut[pl.Tensor[[{rows}, {columns}], pl.FP32]]
    ) -> pl.Tensor[[{rows}, {columns}], pl.FP32]:
        for visit in pl.range({visits}):
            x = pl.load(a, [0, 0], [{rows}, {columns}])
            carrier = pl.load(scale, [0, 0], [1, {columns}])
            result = pl.col_expand_mul(x, carrier)
            out = pl.store(result, [0, 0], out)
        return out
""")
    functions = []
    for enabled in [False, True]:
        with passes.PassContext([], enable_pypto_autosync=enabled, autosync_disjoint_gm=True):
            lowered = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(program)
        function = lowered.get_function("kernel")
        assert function is not None
        functions.append(function)
    original, emitted = functions
    assert original.ir_stage == ir.FunctionIRStage.Buffer
    assert dict(emitted.attrs)[PYPTO_AUTOSYNC_ATTR]
    retained = testing.analyze_placed_sync(original, True)
    validate(original, retained)
    run_physical(original, emitted, range(6))
    text = codegen.PTOCodegen().generate(ir.Program([emitted], "ColumnBroadcast", emitted.span))
    assert "pto.tcolexpandmul" in text
    if find_ptoas_binary() is not None:
        source, target = tmp_path / "column.pto", tmp_path / "column.cpp"
        source.write_text(text)
        _run_ptoas(str(source), str(target), ["--pto-level=level3", "--pto-arch=a2"])
        assert "TCOLEXPANDMUL" in target.read_text()


@pytest.mark.parametrize("original_example", [False, True])
def test_row_cpp_generation_and_ptoas_delegation(original_example, tmp_path):
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    if original_example:
        original, emitted = softmax_original_and_emitted()
    else:
        original = row_fixture(3, visits=2, scratch_io=True)
        emitted = apply_hybrid([original])[original.name]
    assert dict(emitted.attrs)[PYPTO_AUTOSYNC_ATTR]
    source = tmp_path / "row.pto"
    source.write_text(
        codegen.PTOCodegen().generate(
            ir.Program([emitted], "row", original.span),
            emit_tile_addr=True,
            emit_source_loc=False,
        )
    )
    outputs = []
    for enabled in [False, True]:
        target = tmp_path / f"row-{enabled}.cpp"
        _run_ptoas(
            str(source),
            str(target),
            [
                "--pto-level=level3",
                "--pto-arch=a2",
                f"--enable-insert-sync={'true' if enabled else 'false'}",
            ],
        )
        outputs.append(target.read_text())
    assert outputs[0] == outputs[1]
    assert "TROWSUM" in outputs[0] and "TROWMAX" in outputs[0]


@pytest.mark.parametrize("name,inputs", [("rms_norm", 3), ("layer_norm", 4)])
def test_normalization_frontend_uses_qualified_recipe_or_explicit_refusal(name, inputs):
    kernel = load_example("03_normalization.py", name)
    args = [torch.empty(32, 64), *[torch.empty(1, 64) for _ in range(inputs - 2)], torch.empty(32, 64)]
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_disjoint_gm=True,
    ):
        program = kernel.lower(*args, config=RunConfig(arch=BackendType.Ascend910))
    function = next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIV)
    if name == "rms_norm":
        assert dict(function.attrs)[PYPTO_AUTOSYNC_ATTR]
        with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO):
            original_program = kernel.lower(*args, config=RunConfig(arch=BackendType.Ascend910))
        original = next(f for f in original_program.functions.values() if f.func_type == ir.FunctionType.AIV)
        validate(original, testing.analyze_placed_sync(original, True))
        run_physical(original, function, range(6))
    else:
        assert not dict(function.attrs)[PYPTO_AUTOSYNC_ATTR]
        assert "physically placed Buffer IR" in dict(function.attrs)[AUTOSYNC_FALLBACK_REASON_ATTR]


@pytest.mark.parametrize("op", ["row_sum", "row_max"])
def test_explicit_col_major_preserves_default_autosync_plan(op):
    """Spelling the default layout must neither delegate nor change physical synchronization.

    Consume the column locally in the supported broadcast recipe; a direct
    column-vector GM store has a separate, unavailable Buffer transfer contract.
    """
    emitted = []
    for layout in ["", ", out_layout=pl.TileLayout.col_major"]:
        program = pl.parse_program(f"""
@pl.program
class ColumnReduction:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[8, 64], pl.FP32],
               out: pl.InOut[pl.Tensor[[8, 64], pl.FP32]]) -> pl.Tensor[[8, 64], pl.FP32]:
        x = pl.load(a, [0, 0], [8, 64])
        scratch = pl.create_tile([8, 64], dtype=pl.FP32)
        reduced = pl.tile.{op}(x, scratch{layout})
        result = pl.tile.row_expand_sub(x, reduced)
        return pl.store(result, [0, 0], out)
""")
        functions = []
        for enabled in [False, True]:
            with passes.PassContext([], enable_pypto_autosync=enabled, autosync_disjoint_gm=True):
                lowered = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(program)
            function = lowered.get_function("kernel")
            assert function is not None
            functions.append(function)
        original, synchronized = functions
        assert dict(synchronized.attrs)[PYPTO_AUTOSYNC_ATTR], dict(synchronized.attrs)
        retained = testing.analyze_placed_sync(original, True)
        validate(original, retained)
        run_physical(original, synchronized, range(6))
        emitted.append(synchronized)
    ir.assert_structural_equal(emitted[0], emitted[1])


def test_padded_row_major_reduction_remains_delegated():
    program = pl.parse_program("""
@pl.program
class RowMajor:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, a: pl.Tensor[[4, 64], pl.FP32],
               out: pl.InOut[pl.Tensor[[4, 8], pl.FP32]]) -> pl.Tensor[[4, 8], pl.FP32]:
        x = pl.load(a, [0, 0], [4, 64])
        scratch = pl.create_tile([4, 64], dtype=pl.FP32)
        reduced = pl.tile.row_sum(x, scratch, out_layout=pl.TileLayout.row_major)
        return pl.store(reduced, [0, 0], out)
""")
    with passes.PassContext([], enable_pypto_autosync=True, autosync_disjoint_gm=True):
        lowered = PassManager.get_strategy(ir.OptimizationStrategy.Default).run_passes(program)
    function = lowered.get_function("kernel")
    assert function is not None
    assert not dict(function.attrs)[PYPTO_AUTOSYNC_ATTR]
    assert "physically placed Buffer IR" in dict(function.attrs)[AUTOSYNC_FALLBACK_REASON_ATTR]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def independent_broadcast_fixture(
    *,
    alias=False,
    pressure=False,
    first_only=False,
    raw_workspace=None,
    dynamic=False,
    repeat=False,
    gap=False,
    attributed=False,
):
    span = ir.Span.unknown()
    fp = ir.DataType.FP32
    statements = []

    def ci(value):
        return ir.ConstInt(value, ir.DataType.INDEX, span)

    def tup(values):
        return ir.MakeTuple([ci(value) for value in values], span)

    def stmt(name, *args):
        statements.append(ir.EvalStmt(ir.Call(ir.get_op(name), list(args), ir.VoidType(), span), span))

    def alloc(name, shape, address, column=False, runtime=False):
        ty = ir.BufferType(
            shape,
            fp,
            ir.MemorySpace.Vec,
            valid_shape=[-1, -1] if runtime else shape,
            blayout=ir.TileLayout.col_major if column else ir.TileLayout.row_major,
        )
        var = ir.Var(name, ty, span)
        args = [tup(shape if runtime else [])]
        if address is not None:
            args.append(ci(address))
        statements.append(ir.AssignStmt(var, ir.Call(ir.get_op("buffer.alloc"), args, ty, span), span))
        return var

    matrix = [8, 8]
    tensor = ir.TensorType(matrix, fp)
    a, b, out_a, out_b = [ir.Var(name, tensor, span) for name in ("a", "b", "out_a", "out_b")]
    column = ir.TensorType([8, 1], fp)
    cx, cy = [ir.Var(name, column, span) for name in ("cx", "cy")]
    x = alloc("x", matrix, 0)
    y = alloc("y", matrix, 0 if alias else 256, runtime=dynamic)
    scale_x = alloc("scale_x", [8, 1], 512, column=True)
    scale_y = alloc("scale_y", [8, 1], 544, column=True)
    if pressure:
        # Fully occupy ordinary Vec. The nominal 8 KiB beyond it belongs to the
        # implicit ABI, and is therefore unavailable even when no operand uses it.
        alloc("occupied", [1, (184 * 1024 - 576) // 4], 576)
    if gap:
        alloc("after_first_gap", [1, 8], 832)
    scratch = None
    if raw_workspace:
        shape, address = raw_workspace
        scratch = alloc("manual_workspace", shape, address)
    stmt("buffer.load", a, tup([0, 0]), tup(matrix), x)
    stmt("buffer.load", b, tup([0, 0]), tup(matrix), y)
    stmt("buffer.load", cx, tup([0, 0]), tup([8, 1]), scale_x)
    stmt("buffer.load", cy, tup([0, 0]), tup([8, 1]), scale_y)
    stmt("buffer.row_expand_mul", x, scale_x, x)
    if attributed:
        broadcast = ir.Call(
            ir.get_op("buffer.row_expand_mul"), [y, scale_y, y], {}, {"worker": ci(0)}, ir.VoidType(), span
        )
        statements.append(ir.EvalStmt(broadcast, span))
    elif scratch is None:
        stmt("buffer.row_expand_mul", y, scale_y, y)
    else:
        stmt("buffer.row_expand_mul_workspace", y, scale_y, scratch, y)
    second_broadcast = statements[-1]
    if first_only:
        stmt("buffer.neg", x, x)
    elif not dynamic:
        stmt("buffer.add", y, x, y)
    if repeat:
        statements.append(second_broadcast)
    stmt("buffer.store", x, tup([0, 0]), tup(matrix), out_a)
    stmt("buffer.store", y, tup([0, 0]), tup(matrix), out_b)
    statements.append(ir.ReturnStmt([out_a, out_b], span))
    return ir.Function(
        "independent_broadcasts",
        [a, b, cx, cy, (out_a, ir.ParamDirection.InOut), (out_b, ir.ParamDirection.InOut)],
        [tensor, tensor],
        ir.SeqStmts(statements, span),
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


def broadcast_schedule(original):
    function = apply_hybrid([original], autosync_policy="conservative_prefix")[original.name]
    assert dict(function.attrs)[PYPTO_AUTOSYNC_ATTR], dict(function.attrs).get(AUTOSYNC_FALLBACK_REASON_ATTR)
    text = codegen.PTOCodegen().generate(ir.Program([function], "BroadcastWorkspace", function.span))
    lines = text.splitlines()
    broadcasts = [index for index, line in enumerate(lines) if "pto.trowexpandmul " in line]
    assert len(broadcasts) == 2
    first, second = broadcasts
    return function, text, lines[second], lines[first + 1 : second]


def test_independent_broadcasts_select_the_explicit_native_workspace(tmp_path):
    original = independent_broadcast_fixture()
    function, pto, second, gap = broadcast_schedule(original)
    assert "row_broadcast_workspace_" in second
    assert all("pto.barrier <PIPE_V>" not in line for line in gap)
    program = ir.Program([original], "BroadcastWorkspace", original.span)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_policy="conservative_prefix", autosync_disjoint_gm=True
    ):
        logical = passes.insert_sync()(program)
        staged = passes.lower_sync()(passes.optimize_sync()(logical)).get_function(original.name)
        fused = passes.realize_sync()(program).get_function(original.name)
    assert "row_expand_mul_workspace" in str(logical.get_function(original.name))
    ir.assert_structural_equal(staged, fused)
    # PyPTO and debug compilation consume the same operand placement. The
    # four-argument native overload adds temporary storage only.
    a = torch.arange(1.0, 65.0).reshape(8, 8)
    b = torch.arange(101.0, 165.0).reshape(8, 8)
    namespace = {}
    exec(torch_codegen(function), namespace)  # noqa: S102
    cx, cy = a.sum(dim=1, keepdim=True), b.sum(dim=1, keepdim=True)
    out_a, out_b = namespace[function.name](a, b, cx, cy, torch.empty_like(a), torch.empty_like(b))
    torch.testing.assert_close(out_a, a * cx)
    torch.testing.assert_close(out_b, b * cy + a * cx)
    if find_ptoas_binary() is not None:
        source, target = tmp_path / "explicit_broadcast.pto", tmp_path / "explicit_broadcast.cpp"
        source.write_text(pto)
        _run_ptoas(str(source), str(target), ["--pto-level=level3", "--pto-arch=a2"])
        overloads = [line for line in target.read_text().splitlines() if "TROWEXPANDMUL(" in line]
        assert [line.count(",") for line in overloads] == [2, 3]


@pytest.mark.parametrize("limitation", ["alias", "pressure", "first_only"])
def test_row_broadcast_workspace_preserves_the_shared_barrier(limitation):
    original = independent_broadcast_fixture(**{limitation: True})
    _, text, _, gap = broadcast_schedule(original)
    assert "row_broadcast_workspace_" not in text
    assert any("pto.barrier <PIPE_V>" in line for line in gap)


@pytest.mark.parametrize(
    "shape,address,error",
    [
        ([1, 32], 832, "full-valid Mode1 workspace"),
        ([1, 64], 256, "disjoint placed source and destination ranges"),
        ([1, 64], 184 * 1024, "placed ordinary Vec window"),
        ([1, 64], None, "requires provably disjoint constant addresses"),
    ],
)
def test_direct_codegen_refuses_an_invalid_explicit_broadcast_workspace(shape, address, error):
    # Deliberately bypass RealizeSync. The native emission preflight must apply
    # the same operand qualification to a directly supplied Buffer function.
    function = independent_broadcast_fixture(raw_workspace=(shape, address))
    program = ir.Program([function], "InvalidWorkspace", function.span)
    with pytest.raises((ValueError, RuntimeError), match=error):
        codegen.PTOCodegen().generate(program)


def test_explicit_workspace_uses_the_first_fitting_gap():
    _, text, second, _ = broadcast_schedule(independent_broadcast_fixture(gap=True))
    workspace = next(
        line for line in text.splitlines() if "row_broadcast_workspace_" in line and "alloc_tile" in line
    )
    assert "row_broadcast_workspace_" in second
    address = workspace.split("addr = ")[1].split()[0]
    assert f"{address} = arith.constant 576 : i64" in text


def test_shared_broadcast_occurrence_keeps_implicit_scratch():
    original = independent_broadcast_fixture(repeat=True)
    function = apply_hybrid([original], autosync_policy="conservative_prefix")[original.name]
    assert "row_expand_mul_workspace" not in str(function)


@pytest.mark.parametrize("columns", [64, 2048])
def test_dynamic_row_workspace_meets_ptoas_capacity(columns, tmp_path):
    original = independent_broadcast_fixture(dynamic=True, raw_workspace=([1, columns], 832))
    program = ir.Program([original], "DynamicWorkspace", original.span)
    if columns == 64:
        with pytest.raises((ValueError, RuntimeError), match="full-valid Mode1 workspace"):
            codegen.PTOCodegen().generate(program)
        return
    pto = codegen.PTOCodegen().generate(program)
    assert "pto.trowexpandmul " in pto
    if find_ptoas_binary() is not None:
        source, target = tmp_path / "dynamic_broadcast.pto", tmp_path / "dynamic_broadcast.cpp"
        source.write_text(pto)
        _run_ptoas(str(source), str(target), ["--pto-level=level3", "--pto-arch=a2"])


def test_row_broadcast_workspace_preserves_attributed_calls_on_refusal():
    original = independent_broadcast_fixture(attributed=True)
    program = ir.Program([original], "AttributedWorkspace", original.span)
    with passes.PassContext(
        [], enable_pypto_autosync=True, autosync_disjoint_gm=False, autosync_policy="conservative_prefix"
    ):
        result = passes.realize_sync()(program).get_function(original.name)
        audit = testing.audit_ordinary_sync(program, original.name, bind_physical=True)
    attrs = dict(result.attrs)
    assert not attrs[PYPTO_AUTOSYNC_ATTR]
    first, *remaining = audit["attempts"]
    assert first["stage"] == "physical binding"
    assert first["reason"] in attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
    assert any("operation attributes require an execution contract" in row["reason"] for row in remaining)
    ir.assert_structural_equal(result.body, original.body)
