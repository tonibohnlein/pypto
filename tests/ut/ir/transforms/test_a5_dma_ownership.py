# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 ownership must qualify the placed Buffer body on every planning route."""

import pytest
from pypto import ir, passes
from pypto._function_attrs import AUTOSYNC_FALLBACK_REASON_ATTR, PYPTO_AUTOSYNC_ATTR
from pypto.backend import BackendType


def dma_copy(address):
    span = ir.Span.unknown()

    def integer(value):
        return ir.ConstInt(value, ir.DataType.INDEX, span)

    def pair(value):
        return ir.MakeTuple([integer(value), integer(value)], span)

    def call(name, arguments, result=None):
        return ir.Call(ir.get_op(name), arguments, result or ir.VoidType(), span)

    tensor_type = ir.TensorType([32, 32], ir.DataType.FP32)
    buffer_type = ir.BufferType([32, 32], ir.DataType.FP32, ir.MemorySpace.Vec)
    src = ir.Var("src", tensor_type, span)
    dst = ir.Var("dst", tensor_type, span)
    buffer = ir.Var("buffer", buffer_type, span)
    alloc = call("buffer.alloc", [ir.MakeTuple([], span), integer(address)], buffer_type)
    load = call("buffer.load", [src, pair(0), pair(32), buffer])
    store = call("buffer.store", [buffer, pair(0), pair(32), dst])
    body = ir.SeqStmts(
        [
            ir.AssignStmt(buffer, alloc, span),
            ir.EvalStmt(load, span),
            ir.EvalStmt(store, span),
            ir.ReturnStmt([dst], span),
        ],
        span,
    )
    return ir.Function(
        "dma_copy",
        [src, (dst, ir.ParamDirection.InOut)],
        [tensor_type],
        body,
        span,
        ir.FunctionType.AIV,
        ir_stage=ir.FunctionIRStage.Buffer,
    )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("policy", ["exact", "conservative_prefix"])
@pytest.mark.parametrize("address", [0, 1, 65536])
@pytest.mark.parametrize("whole_module", [False, True])
def test_direct_buffer_allocation_qualified_before_ownership(ascend_backend, policy, address, whole_module):
    function = dma_copy(address)
    program = ir.Program([function], "DirectDmaCopy", function.span)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        autosync_disjoint_gm=True,
        autosync_policy=policy,
    ):
        realize = passes.realize_sync(require_whole_module=whole_module)
        if whole_module and address != 0:
            with pytest.raises(ValueError, match="placed full-valid FP32 Vec descriptor"):
                realize(program)
            return
        result = realize(program).get_function(function.name)
    assert result is not None
    assert result.attrs[PYPTO_AUTOSYNC_ATTR] is (address == 0)
    if address != 0:
        assert "placed full-valid FP32 Vec descriptor" in result.attrs[AUTOSYNC_FALLBACK_REASON_ATTR]
        ir.assert_structural_equal(result.body, function.body)
