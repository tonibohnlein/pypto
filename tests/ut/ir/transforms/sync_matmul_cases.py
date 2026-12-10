# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pinned example capture helpers for the read-only synchronization prototype."""

import importlib.util
from pathlib import Path

import torch
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.jit.decorator import JITFunction
from pypto.runtime import RunConfig

ROOT = Path(__file__).resolve().parents[4]
CASES = {
    "matmul_64": ("examples/basics/05_matmul.py", (64, 64, 64)),
    "matmul_acc_64": ("examples/kernels/04_matmul_acc.py", (64, 64, 64)),
    "ddr_split_k": ("examples/kernels/08_auto_tile_matmul.py", (256, 128, 256)),
}


def _load_example_kernel(path: str, name: str) -> JITFunction:
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def load_case(name: str) -> JITFunction:
    """Load an original example without executing its main block."""
    path, _ = CASES[name]
    return _load_example_kernel(path, name)


def capture(name: str, shape: tuple[int, int, int] | None = None) -> ir.Function:
    """Run the real frontend and placement; never run PTOAS or a device."""
    _, default_shape = CASES[name]
    m, k, n = shape or default_shape
    kernel = load_case(name)
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO):
        program = kernel.lower(
            torch.empty(m, k),
            torch.empty(k, n),
            torch.empty(m, n),
            config=RunConfig(arch=BackendType.Ascend910),
        )
    return next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC)


def capture_mat_split_k() -> ir.Function:
    """Capture the placed two-GEMM chain from the published AutoTile example."""
    path, _ = CASES["ddr_split_k"]
    kernel = _load_example_kernel(path, "mat_split_k")
    with passes.PassContext([], enable_buffer_ir=True, memory_planner=passes.MemoryPlanner.PYPTO):
        program = kernel.lower(
            torch.empty(256, 192, dtype=torch.bfloat16, device="meta"),
            torch.empty(192, 256, dtype=torch.bfloat16, device="meta"),
            torch.empty(256, 64, dtype=torch.bfloat16, device="meta"),
            torch.empty(256, 64, dtype=torch.float32, device="meta"),
            config=RunConfig(arch=BackendType.Ascend910),
        )
    return next(f for f in program.functions.values() if f.func_type == ir.FunctionType.AIC)


def staged_fixture(
    count: int,
    stages: int = 2,
    visits: int = 1,
    start: int = 0,
    step: int = 1,
    m: int = 16,
    n: int = 16,
    *,
    accumulators: int = 1,
    mismatch: str | None = None,
) -> ir.Function:
    """Explicit placed derivative: fixed local slots, streamed GM operand chunks.

    This is not a different AutoTile choice. GM K grows with count, while
    local placement and per-body operations stay fixed. A zero-trip visit
    leaves the caller-initialized output untouched (no uninitialized store).
    """
    span = ir.Span.unknown()
    fp, index = ir.DataType.FP32, ir.DataType.INDEX

    def ci(value):
        return ir.ConstInt(value, index, span)

    def tup(values):
        return ir.MakeTuple([ci(x) if isinstance(x, int) else x for x in values], span)

    def call(name, args, result=None):
        return ir.Call(ir.get_op(name), args, result or ir.VoidType(), span)

    def payload(name, args):
        return ir.EvalStmt(call(name, args), span)

    k = 32 * stages * max(1, start + count * step)
    a = ir.Var("a", ir.TensorType([m, k], fp), span)
    b = ir.Var("b", ir.TensorType([k, n], fp), span)
    out = ir.Var("out", ir.TensorType([m, n], fp), span)
    allocations, left, right, mat_a, mat_b = [], [], [], [], []

    def alloc(name, shape, space, address):
        ty = ir.BufferType(
            shape,
            fp,
            space,
            blayout=ir.TileLayout.col_major,
            slayout=ir.TileLayout.row_major,
            fractal=1024 if space == ir.MemorySpace.Acc else 512,
        )
        var = ir.Var(name, ty, span)
        allocations.append(ir.AssignStmt(var, call("buffer.alloc", [tup([]), ci(address)], ty), span))
        return var

    for stage in range(stages):
        mat_a.append(alloc(f"a{stage}", [m, 32], ir.MemorySpace.Mat, stage * (m + n) * 128))
        mat_b.append(alloc(f"b{stage}", [32, n], ir.MemorySpace.Mat, stage * (m + n) * 128 + m * 128))
        left.append(alloc(f"l{stage}", [m, 32], ir.MemorySpace.Left, stage * m * 128))
        right.append(alloc(f"r{stage}", [32, n], ir.MemorySpace.Right, stage * n * 128))
    acc = alloc("acc", [m, n], ir.MemorySpace.Acc, 0)
    destinations = [
        acc,
        *(alloc(f"acc{i}", [m, n], ir.MemorySpace.Acc, i * m * n * 4) for i in range(1, accumulators)),
    ]
    body = list(allocations)
    for invocation in range(visits):
        iv = ir.Var(f"k{invocation}", ir.ScalarType(index), span)
        loop_body = []
        for stage in range(stages):
            offset = ir.Add(ir.Mul(iv, ci(32 * stages), index, span), ci(stage * 32), index, span)
            loop_body += [
                payload("buffer.load", [a, tup([0, offset]), tup([m, 32]), mat_a[stage]]),
                payload("buffer.load", [b, tup([offset, 0]), tup([32, n]), mat_b[stage]]),
                payload("buffer.copy", [mat_a[stage], left[stage]]),
                payload("buffer.copy", [mat_b[stage], right[stage]]),
            ]
            args = [left[stage], right[stage], acc]
            if stage == 0:
                first = [payload("buffer.matmul", [*args[:2], dst]) for dst in destinations]
                order = destinations[::-1] if mismatch == "destinations" else destinations
                later = [
                    payload("buffer.matmul_acc", [left[1] if mismatch == "slot" else args[0], args[1], dst])
                    for dst in order
                ]
                if mismatch == "effect":
                    later.insert(1, payload("buffer.copy", [mat_a[stage], left[stage]]))
                loop_body.append(
                    ir.IfStmt(
                        ir.Eq(iv, ci(start), ir.DataType.BOOL, span),
                        ir.ControlFlowBody(first, [], span),
                        ir.ControlFlowBody(later, [], span),
                        [],
                        span,
                    )
                )
            else:
                loop_body.append(payload("buffer.matmul_acc", args))
        body.append(
            ir.ForStmt(
                iv,
                ci(start),
                ci(start + count * step),
                ci(step),
                [],
                ir.ControlFlowBody(loop_body, [], span),
                [],
                span,
            )
        )
        if count:
            body.append(payload("buffer.store", [acc, tup([0, 0]), tup([m, n]), out]))
    body.append(ir.ReturnStmt([out], span))
    return ir.Function(
        "staged_matmul_derivative",
        [a, b, (out, ir.ParamDirection.InOut)],
        [out.type],
        ir.SeqStmts(body, span),
        span,
        ir.FunctionType.AIC,
        ir_stage=ir.FunctionIRStage.Buffer,
    )
