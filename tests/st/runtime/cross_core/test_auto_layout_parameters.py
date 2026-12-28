# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 DN transfer regressions under the ordinary and AutoLayout pipelines."""

import pypto.language as pl
import pytest
import torch
from harness import st
from pypto import ir, passes


def _tensor(rows, cols, dtype, *, dn=False):
    view = f", pl.TensorView(stride=[1, {rows}], layout=pl.DN)" if dn else ""
    return f"pl.Tensor[[{rows}, {cols}], pl.{dtype}{view}]"


def _program(inputs, output, body, *, guarded=False):
    # JIT specialization cannot preserve an explicit TensorView in a
    # parameter annotation. These cases exercise native DN GM signatures.
    direction = "InOut" if guarded else "Out"
    parameters = ", ".join(
        [*(f"{name}: {type_}" for name, type_ in inputs), f"out: pl.{direction}[{output}]"]
    )
    arguments = ", ".join([*(name for name, _ in inputs), "out"])
    statements = "\n        ".join(body)
    return pl.parse_program(f"""
@pl.program
class DnTransfer:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, {parameters}) -> {output}:
        {statements}

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, {parameters}) -> {output}:
        return self.kernel({arguments})
""")


def _dn_bytes(logical):
    return logical.T.contiguous().reshape_as(logical)


def _logical_dn(physical):
    rows, cols = physical.shape
    return physical.reshape(cols, rows).T


_DTYPES = {
    "FP16": torch.float16,
    "BF16": torch.bfloat16,
    "FP32": torch.float32,
    "INT16": torch.int16,
    "INT32": torch.int32,
}


def _random(rows, cols, dtype, generator):
    return torch.randint(-3, 4, (rows, cols), generator=generator).to(_DTYPES[dtype])


def _store_case(dtype, rows, cols, seed, strategy):
    # The guard surrounds the write on both axes. The comparison includes
    # every physical element in GM, including the original sentinel bytes.
    output = _tensor(rows + 32, cols + 16, dtype, dn=True)
    program = _program(
        [("x", _tensor(cols, rows, dtype))],
        output,
        [
            f"a = pl.tile.load(x, [0, 0], [{cols}, {rows}], target_memory=pl.Mem.Vec)",
            "b = pl.tile.transpose(a, axis1=0, axis2=1)",
            "return pl.tile.store(b, [16, 8], out)",
        ],
        guarded=True,
    )

    def inputs():
        generator = torch.Generator().manual_seed(seed)
        return {
            "x": _random(cols, rows, dtype, generator),
            "out": torch.full((rows + 32, cols + 16), -71, dtype=_DTYPES[dtype]),
        }

    def golden(tensors):
        expected = _logical_dn(tensors["out"]).clone()
        expected[16 : 16 + rows, 8 : 8 + cols] = tensors["x"].T
        return {"out": _dn_bytes(expected)}

    return _case(program, inputs, golden, f"store_{dtype}_{rows}x{cols}_{seed}", strategy)


def _matmul_case(transfer, dtype, rows, inner, cols, offset, seed, strategy):
    dn_input = transfer in ("load", "direct")
    dn_output = transfer == "receipt"
    x_rows = rows + 2 * offset
    output = _tensor(rows, cols, "FP32", dn=dn_output)
    target = "Vec" if transfer == "load" else "Mat"
    statements = [
        f"a = pl.tile.load(x, [{offset}, 0], [{rows}, {inner}], target_memory=pl.Mem.{target})",
        f"b = pl.tile.load(y, [0, 0], [{inner}, {cols}], target_memory=pl.Mem.Mat)",
    ]
    if transfer == "load":
        statements.append("mat = pl.tile.move(a, pl.Mem.Mat)")
    lhs = "mat" if transfer == "load" else "a"
    statements.append(f"z = pl.tile.matmul({lhs}, b)")
    if dn_output:
        statements.append("vec = pl.tile.move(z, pl.Mem.Vec)")
    result = "vec" if dn_output else "z"
    program = _program(
        [("x", _tensor(x_rows, inner, dtype, dn=dn_input)), ("y", _tensor(inner, cols, dtype))],
        output,
        [*statements, f"return pl.tile.store({result}, [0, 0], out)"],
    )

    def inputs():
        generator = torch.Generator().manual_seed(seed)
        x = _random(x_rows, inner, dtype, generator)
        if offset:
            x[:offset] = 19
            x[offset + rows :] = -23
        return {"x": _dn_bytes(x) if dn_input else x, "y": _random(inner, cols, dtype, generator)}

    def golden(tensors):
        x = _logical_dn(tensors["x"]) if dn_input else tensors["x"]
        result = x[offset : offset + rows].float() @ tensors["y"].float()
        return {"out": _dn_bytes(result) if dn_output else result}

    return _case(program, inputs, golden, f"{transfer}_{dtype}_{rows}x{inner}x{cols}_{seed}", strategy)


def _case(program, inputs, golden, name, strategy):
    case = st.case(program, inputs=inputs, golden=golden, name=f"{name}_{strategy.name}", rtol=0, atol=0)
    return pytest.param(case, marks=pytest.mark.compile(strategy=strategy))


@pytest.mark.platforms("a5")
@pytest.mark.compile(memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False)
@st.cases(
    *(
        _store_case(dtype, rows, cols, seed, strategy)
        for strategy in (ir.OptimizationStrategy.Default, ir.OptimizationStrategy.AutoLayout)
        for dtype, rows, cols in (
            ("BF16", 32, 128),
            ("INT16", 32, 128),
            ("INT32", 32, 128),
            ("BF16", 48, 128),
        )
        for seed in (119, 150)
    ),
    *(
        _matmul_case(transfer, dtype, rows, inner, cols, offset, seed, strategy)
        for strategy in (ir.OptimizationStrategy.Default, ir.OptimizationStrategy.AutoLayout)
        for transfer, dtype, rows, inner, cols, offset in (
            ("receipt", "BF16", 32, 64, 64, 0),
            ("receipt", "FP32", 32, 64, 64, 0),
            ("receipt", "BF16", 64, 64, 128, 0),
            ("load", "BF16", 32, 64, 64, 0),
            ("load", "FP32", 32, 64, 64, 0),
            # These windows exercise a short final issue after a full register.
            ("load", "BF16", 32, 144, 64, 16),
            ("load", "FP32", 32, 80, 64, 8),
            ("direct", "BF16", 32, 64, 64, 0),
            ("direct", "FP32", 32, 64, 64, 0),
        )
        for seed in (119, 150)
    ),
)
def test_dn_transfers(case_run):
    case_run.assert_passed()


def _pointwise_program(dtype, operation, order, authored):
    # Use different arithmetic to provide the two inputs. On the authored
    # path their descriptors force opposite read strides in the final writer.
    plain = pl.CompactMode.null
    padded = pl.CompactMode.row_plus_one
    lhs_pitch = padded if order == "yx" else plain
    rhs_pitch = plain if order == "yx" else padded

    @pl.jit.incore
    def kernel(
        x: pl.Tensor[[32, 128], dtype],
        y: pl.Tensor[[32, 128], dtype],
        w: pl.Tensor[[128, 64], dtype],
        out: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
        authored_mode: pl.constexpr,
        variant: pl.constexpr,
        ordering: pl.constexpr,
    ) -> pl.Tensor[[32, 64], pl.FP32]:
        a = pl.tile.load(x, [0, 0], [32, 128], target_memory=pl.Mem.Vec)
        b = pl.tile.load(y, [0, 0], [32, 128], target_memory=pl.Mem.Vec)
        if authored_mode:
            left: pl.Tile[
                [32, 128],
                dtype,
                pl.Mem.Vec,
                pl.TileView(
                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=lhs_pitch
                ),
            ] = pl.tile.abs(a)
            right: pl.Tile[
                [32, 128],
                dtype,
                pl.Mem.Vec,
                pl.TileView(
                    blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=rhs_pitch
                ),
            ] = pl.tile.mul(b, b)
            result: pl.Tile[
                [32, 128],
                dtype,
                pl.Mem.Vec,
                pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, compact=padded),
            ] = pl.tile.mul(left, right)
        elif variant == "mul":
            left = pl.tile.abs(a)
            right = pl.tile.mul(b, b)
            if ordering == "yx":
                result = pl.tile.mul(right, left)
            else:
                result = pl.tile.mul(left, right)
        elif variant == "maximum":
            if ordering == "yx":
                result = pl.tile.maximum(b, a)
            elif ordering == "xx":
                result = pl.tile.maximum(a, a)
            else:
                result = pl.tile.maximum(a, b)
        elif ordering == "yx":
            result = pl.tile.minimum(b, a)
        elif ordering == "xx":
            result = pl.tile.minimum(a, a)
        else:
            result = pl.tile.minimum(a, b)
        weights = pl.tile.load(w, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
        return pl.tile.store(pl.tile.matmul(result, weights), [0, 0], out)

    @pl.jit
    def main(
        x: pl.Tensor[[32, 128], dtype],
        y: pl.Tensor[[32, 128], dtype],
        w: pl.Tensor[[128, 64], dtype],
        out: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
    ) -> pl.Tensor[[32, 64], pl.FP32]:
        return kernel(x, y, w, out, authored, operation, order)

    return main


def _pointwise_case(dtype, operation, order, authored, strategy):
    program = _pointwise_program(getattr(pl, dtype), operation, order, authored)

    def inputs():
        generator = torch.Generator().manual_seed(119)
        return {
            "x": _random(32, 128, dtype, generator),
            "y": _random(32, 128, dtype, generator),
            "w": _random(128, 64, dtype, generator),
        }

    def golden(tensors):
        x, y = tensors["x"].float(), tensors["y"].float()
        if operation == "mul":
            result = x.abs() * (y * y)
        else:
            left = y if order == "yx" else x
            right = x if order != "xy" else y
            result = getattr(torch, operation)(left, right)
        return {"out": result @ tensors["w"].float()}

    return _case(program, inputs, golden, f"{operation}_{dtype}_{order}_authored{authored}", strategy)


@pytest.mark.platforms("a5")
@pytest.mark.compile(memory_planner=passes.MemoryPlanner.PYPTO, enable_buffer_ir=False)
@st.cases(
    *(
        _pointwise_case(dtype, "mul", order, authored, strategy)
        for dtype in ("FP16", "FP32")
        for order in ("xy", "yx")
        for authored, strategy in (
            (True, ir.OptimizationStrategy.Default),
            (False, ir.OptimizationStrategy.AutoLayout),
        )
    ),
    *(
        _pointwise_case("FP32", operation, order, False, strategy)
        for operation in ("maximum", "minimum")
        for order in ("xy", "yx", "xx")
        for strategy in (ir.OptimizationStrategy.Default, ir.OptimizationStrategy.AutoLayout)
    ),
)
def test_pointwise_matmul(case_run):
    case_run.assert_passed()


def _extrema_bits_program(maximum):
    @pl.jit.incore
    def native(
        x: pl.Tensor[[16, 64], pl.FP32],
        y: pl.Tensor[[16, 64], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        use_max: pl.constexpr,
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        a = pl.tile.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
        b = pl.tile.load(y, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
        if use_max:
            result = pl.tile.maximum(a, b)
        else:
            result = pl.tile.minimum(a, b)
        return pl.tile.store(result, [0, 0], out)

    @pl.jit.incore
    def configured(
        x: pl.Tensor[[16, 64], pl.FP32],
        y: pl.Tensor[[16, 64], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        use_max: pl.constexpr,
    ) -> pl.Tensor[[16, 64], pl.FP32]:
        a = pl.tile.load(x, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
        b = pl.tile.load(y, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
        result = pl.tile.create([16, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=64)
            for row in pl.hardware_loop(16):
                first = pl.reg.load(a, row * 64, lanes=64)
                second = pl.reg.load(b, row * 64, lanes=64)
                if use_max:
                    value = pl.reg.maximum(first, second, mask)
                else:
                    value = pl.reg.minimum(first, second, mask)
                _stored = pl.reg.store(result, offset=row * 64, value=value, mask=mask)
        return pl.tile.store(result, [0, 0], out)

    @pl.jit
    def main(
        x: pl.Tensor[[16, 64], pl.FP32],
        y: pl.Tensor[[16, 64], pl.FP32],
        ordinary: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        register: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
    ) -> tuple[pl.Tensor[[16, 64], pl.FP32], pl.Tensor[[16, 64], pl.FP32]]:
        return native(x, y, ordinary, maximum), configured(x, y, register, maximum)

    return main


def _extrema_bits_case(operation, reverse):
    def inputs():
        values = torch.tensor(
            [
                0.0,
                -0.0,
                float("inf"),
                -float("inf"),
                float("nan"),
                -3.0,
                2.0,
                torch.finfo(torch.float32).tiny / 2,
            ]
        )
        a = values[:, None].expand(8, 8).repeat(2, 8).contiguous()
        b = values[None, :].expand(8, 8).repeat(2, 8).contiguous()
        return {"x": b if reverse else a, "y": a if reverse else b}

    def golden(tensors):
        reference = getattr(torch, operation)(tensors["x"], tensors["y"])
        return {"ordinary": reference, "register": reference}

    def compare(actual, expected):
        native = actual["ordinary"].reshape(16, 64)
        configured = actual["register"].reshape_as(native)
        torch.testing.assert_close(native.view(torch.int32), configured.view(torch.int32), rtol=0, atol=0)
        reference = expected["ordinary"].reshape_as(native)
        finite_values = reference.abs() >= 1
        torch.testing.assert_close(native[finite_values], reference[finite_values], rtol=0, atol=0)

    return st.case(
        _extrema_bits_program(operation == "maximum"),
        inputs=inputs,
        golden=golden,
        compare=compare,
        name=f"{operation}_fp32_bits_{'yx' if reverse else 'xy'}",
    )


@pytest.mark.platforms("a5")
@pytest.mark.compile(
    strategy=ir.OptimizationStrategy.Default,
    memory_planner=passes.MemoryPlanner.PYPTO,
    enable_buffer_ir=False,
)
@st.cases(
    *(
        _extrema_bits_case(operation, reverse)
        for operation in ("maximum", "minimum")
        for reverse in (False, True)
    )
)
def test_extrema_match_native_bits(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
