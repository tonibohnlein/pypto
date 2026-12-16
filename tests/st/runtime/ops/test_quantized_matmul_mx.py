# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 numerical coverage for staged and mixed-kernel MX quantization and matmul."""

from typing import Any

import pypto.language as pl
import pytest
import torch
from harness import st
from harness.core.harness import DataType, PTOTestCase, TensorSpec
from pypto.ir import OptimizationStrategy
from pypto.runtime.runner import RunConfig

M, K, N = 64, 256, 64
GROUPS = K // 32


def _exact_scale_source(rows: int) -> torch.Tensor:
    """Build values that are represented exactly by MX exponent scales."""
    source = torch.zeros((rows, K), dtype=torch.float32)
    for row in range(rows):
        box = row // 16
        row_in_box = row % 16
        for group in range(GROUPS):
            code = 100 + (box * 13 + row_in_box * 7 + group * 3) % 64
            source[row, group * 32 : (group + 1) * 32] = float(2.0 ** (code - 127))
    return source


def _mx_matmul_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a = _exact_scale_source(M)
    b = torch.zeros((K, N), dtype=torch.float32)
    for group in range(GROUPS):
        b[group * 32 : (group + 1) * 32, group] = 1.0
    unit_scale = torch.full((1, GROUPS * N), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return a, b.to(torch.float8_e4m3fn), unit_scale


def _compute_expected(tensors, params=None):
    tensors["out"][:] = torch.matmul(tensors["a"], tensors["b"].to(torch.float32))


def _mx_rhs_matmul_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct independent lhs and exact-scale RHS inputs for B-side quantization."""
    b_source = _exact_scale_source(N)
    lhs = torch.zeros((M, K), dtype=torch.float32)
    for group in range(min(M, GROUPS)):
        lhs[group, group * 32 : (group + 1) * 32] = 1.0
    lhs_scale = torch.full((1, M * GROUPS), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return lhs.to(torch.float8_e4m3fn), lhs_scale, b_source


def _compute_expected_rhs(tensors, params=None):
    tensors["out"][:] = torch.matmul(tensors["a"].to(torch.float32), tensors["b"].transpose(0, 1))


@pl.jit.incore
def staged_vector_quantize(
    a: pl.Tensor[[M, K], pl.FP32],
    a_quant: pl.Out[pl.Tensor[[M, K], pl.FP8E4M3FN]],
    a_scale: pl.Out[pl.Tensor[[1, M * GROUPS], pl.FP8E8M0]],
) -> tuple[pl.Tensor[[M, K], pl.FP8E4M3FN], pl.Tensor[[1, M * GROUPS], pl.FP8E8M0]]:
    """Run quant_mx on AIV and store its outputs in GM."""
    quant, scale = pl.quant_mx(pl.load(a, [0, 0], [M, K]), group_axis=1)
    a_quant = pl.store(quant, [0, 0], a_quant)
    a_scale = pl.store(pl.reshape(scale, [1, M * GROUPS]), [0, 0], a_scale)
    return a_quant, a_scale


@pl.jit.incore
def staged_cube_matmul(
    a_quant: pl.Tensor[[M, K], pl.FP8E4M3FN],
    a_scale: pl.Tensor[[1, M * GROUPS], pl.FP8E8M0],
    b: pl.Tensor[[K, N], pl.FP8E4M3FN],
    b_scale: pl.Tensor[[1, GROUPS * N], pl.FP8E8M0],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """Run matmul_mx on AIC using the GM-staged quantization outputs."""
    a_scale_mx = pl.tensor.view(a_scale, [M, GROUPS], layout=pl.MX_A_ZZ)
    lhs = pl.load(a_quant, [0, 0], [M, K])
    lhs_scale = pl.load(a_scale_mx, [0, 0], [M, GROUPS])
    b_scale_mx = pl.tensor.view(b_scale, [GROUPS, N], layout=pl.MX_B_NN)
    rhs = pl.load(b, [0, 0], [K, N])
    rhs_scale = pl.load(b_scale_mx, [0, 0], [GROUPS, N])
    return pl.store(pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)


@pl.jit
def staged_quant_matmul_mx(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP8E4M3FN],
    b_scale: pl.Tensor[[1, GROUPS * N], pl.FP8E8M0],
    a_quant: pl.Out[pl.Tensor[[M, K], pl.FP8E4M3FN]],
    a_scale: pl.Out[pl.Tensor[[1, M * GROUPS], pl.FP8E8M0]],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> None:
    """Run quant_mx on AIV and matmul_mx on AIC with GM staging."""
    a_quant, a_scale = staged_vector_quantize(a, a_quant, a_scale)
    staged_cube_matmul(a_quant, a_scale, b, b_scale, out)


class GmCase(PTOTestCase):
    __test__ = False

    def __init__(self, *, platform=None):
        super().__init__(RunConfig(rtol=1e-3, atol=1e-3), platform=platform)

    def get_name(self) -> str:
        return "quantized_matmul_mx_gm_64x256x64"

    def get_program(self) -> Any:
        return staged_quant_matmul_mx.specialize()

    def define_tensors(self) -> list[TensorSpec]:
        a, b, b_scale = _mx_matmul_inputs()
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=a),
            TensorSpec("b", [K, N], DataType.FP8E4M3FN, init_value=b),
            TensorSpec("b_scale", [1, GROUPS * N], DataType.FP8E8M0, init_value=b_scale),
            TensorSpec(
                "a_quant",
                [M, K],
                DataType.FP8E4M3FN,
                init_value=torch.zeros((M, K), dtype=torch.float8_e4m3fn),
            ),
            TensorSpec(
                "a_scale",
                [1, M * GROUPS],
                DataType.FP8E8M0,
                init_value=torch.zeros((1, M * GROUPS), dtype=torch.uint8).view(torch.float8_e8m0fnu),
            ),
            TensorSpec("out", [M, N], DataType.FP32, is_output=True),
        ]

    compute_expected = staticmethod(_compute_expected)


@pl.jit.incore
def mixed_quant_matmul_mx_kernel(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP8E4M3FN],
    b_scale: pl.Tensor[[1, GROUPS * N], pl.FP8E8M0],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """Carry quantized A data and its scale directly from AIV to AIC."""
    lhs, lhs_scale = pl.quant_mx(pl.load(a, [0, 0], [M, K]), group_axis=1)

    b_scale_mx = pl.tensor.view(b_scale, [GROUPS, N], layout=pl.MX_B_NN)
    rhs = pl.load(b, [0, 0], [K, N])
    rhs_scale = pl.load(b_scale_mx, [0, 0], [GROUPS, N])
    out = pl.store(pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)
    return out


@pl.jit
def mixed_quant_matmul_mx(
    a: pl.Tensor[[M, K], pl.FP32],
    b: pl.Tensor[[K, N], pl.FP8E4M3FN],
    b_scale: pl.Tensor[[1, GROUPS * N], pl.FP8E8M0],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    return mixed_quant_matmul_mx_kernel(a, b, b_scale, out)


class MixCase(PTOTestCase):
    __test__ = False

    def __init__(self, *, platform=None):
        super().__init__(RunConfig(rtol=1e-3, atol=1e-3), platform=platform)

    def get_name(self) -> str:
        return "quantized_matmul_mx_mix_64x256x64"

    def get_program(self) -> Any:
        return mixed_quant_matmul_mx.specialize()

    def define_tensors(self) -> list[TensorSpec]:
        scale_boxes = (M // 16, GROUPS // 2)
        assert scale_boxes == (4, 4)
        a, b, b_scale = _mx_matmul_inputs()
        return [
            TensorSpec("a", [M, K], DataType.FP32, init_value=a),
            TensorSpec("b", [K, N], DataType.FP8E4M3FN, init_value=b),
            TensorSpec("b_scale", [1, GROUPS * N], DataType.FP8E8M0, init_value=b_scale),
            TensorSpec("out", [M, N], DataType.FP32, is_output=True),
        ]

    compute_expected = staticmethod(_compute_expected)


@pl.jit.incore
def mixed_quant_rhs_matmul_mx_kernel(
    a: pl.Tensor[[M, K], pl.FP8E4M3FN],
    a_scale: pl.Tensor[[1, M * GROUPS], pl.FP8E8M0],
    b: pl.Tensor[[N, K], pl.FP32],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    """Carry group_axis=0 quantized B data and col/col scale from AIV to AIC."""
    rhs, rhs_scale = pl.quant_mx(pl.load(b, [0, 0], [N, K]), group_axis=0)

    a_scale_mx = pl.tensor.view(a_scale, [M, GROUPS], layout=pl.MX_A_ZZ)
    lhs = pl.load(a, [0, 0], [M, K])
    lhs_scale = pl.load(a_scale_mx, [0, 0], [M, GROUPS])
    return pl.store(pl.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)


@pl.jit
def mixed_quant_rhs_matmul_mx(
    a: pl.Tensor[[M, K], pl.FP8E4M3FN],
    a_scale: pl.Tensor[[1, M * GROUPS], pl.FP8E8M0],
    b: pl.Tensor[[N, K], pl.FP32],
    out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
) -> pl.Tensor[[M, N], pl.FP32]:
    return mixed_quant_rhs_matmul_mx_kernel(a, a_scale, b, out)


class MixRhsCase(PTOTestCase):
    __test__ = False

    def __init__(self, *, platform=None):
        super().__init__(RunConfig(rtol=1e-3, atol=1e-3), platform=platform)

    def get_name(self) -> str:
        return "quantized_matmul_mx_mix_rhs_64x256x64"

    def get_program(self) -> Any:
        return mixed_quant_rhs_matmul_mx.specialize()

    def define_tensors(self) -> list[TensorSpec]:
        a, a_scale, b = _mx_rhs_matmul_inputs()
        return [
            TensorSpec("a", [M, K], DataType.FP8E4M3FN, init_value=a),
            TensorSpec("a_scale", [1, M * GROUPS], DataType.FP8E8M0, init_value=a_scale),
            TensorSpec("b", [N, K], DataType.FP32, init_value=b),
            TensorSpec("out", [M, N], DataType.FP32, is_output=True),
        ]

    compute_expected = staticmethod(_compute_expected_rhs)


@pytest.mark.platforms("a5")
class TestQuantizedMatmulMx:
    @pytest.mark.parametrize("platform", [pytest.param("a5", id="a5")])
    def test_mix(self, test_runner, platform):
        result = test_runner.run(MixCase(platform=platform))
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", [pytest.param("a5", id="a5")])
    def test_mix_rhs(self, test_runner, platform):
        result = test_runner.run(MixRhsCase(platform=platform))
        assert result.passed, f"Test failed: {result.error}"

    @pytest.mark.parametrize("platform", [pytest.param("a5", id="a5")])
    def test_gm(self, test_runner, platform):
        result = test_runner.run(GmCase(platform=platform))
        assert result.passed, f"Test failed: {result.error}"


def _staged_quant_inputs():
    a, b, b_scale = _mx_matmul_inputs()
    row = torch.arange(M).reshape(-1, 1)
    col = torch.arange(K)
    a *= torch.where((row + col) % 3 == 0, -1.0, 1.0)
    a[:, 1::2] *= 0.5
    return {"a": a, "b": b, "b_scale": b_scale}


def _staged_quant_golden(tensors):
    a = tensors["a"]
    rows, cols = a.shape
    groups = a.reshape(rows, cols // 32, 32)
    exponent = torch.log2(groups.abs().amax(dim=2)).floor().int() - 8
    quant = torch.ldexp(groups, -exponent.unsqueeze(2)).to(torch.float8_e4m3fn)
    scale_codes = (exponent + 127).to(torch.uint8)
    packed_scales = scale_codes.reshape(rows // 16, 16, cols // 64, 2).permute(0, 2, 1, 3)
    return {
        "a_quant": quant.reshape_as(a),
        "a_scale": packed_scales.reshape(1, -1).view(torch.float8_e8m0fnu),
        "out": torch.matmul(a, tensors["b"].to(torch.float32)),
    }


def _compare_staged_quant(actual, expected):
    for name in ("a_quant", "a_scale"):
        assert torch.equal(actual[name].view(torch.uint8), expected[name].view(torch.uint8)), name
    torch.testing.assert_close(actual["out"], expected["out"], rtol=0, atol=0)


def _staged_quant_case(name):
    return st.case(
        staged_quant_matmul_mx,
        name=name,
        inputs=_staged_quant_inputs,
        golden=_staged_quant_golden,
        compare=_compare_staged_quant,
    )


@pytest.mark.platforms("a5")
@pytest.mark.compile(strategy=OptimizationStrategy.Default)
@st.cases(_staged_quant_case("staged_mx_gm_exact_default"))
def test_staged_mx_default(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a5")
@pytest.mark.compile(strategy=OptimizationStrategy.AutoLayout)
@st.cases(_staged_quant_case("staged_mx_gm_exact_autolayout"))
def test_staged_mx_autolayout(case_run):
    case_run.assert_passed()


@pl.program
class MxRightTranspose:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[32, 128], pl.FP8E4M3FN],
        a_scale: pl.Tensor[[1, 128], pl.FP8E8M0],
        b: pl.Tensor[[64, 128], pl.FP8E4M3FN],
        b_scale: pl.Tensor[[1, 256], pl.FP8E8M0],
        out: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
    ) -> pl.Tensor[[32, 64], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="mx_right"):
            a_mx = pl.tensor.view(a_scale, [32, 4], layout=pl.MX_A_ZZ)
            b_mx = pl.tensor.view(b_scale, [4, 64], layout=pl.MX_B_NN)
            a_tile = pl.load(a, [0, 0], [32, 128], target_memory=pl.Mem.Mat)
            sa = pl.load(a_mx, [0, 0], [32, 4], target_memory=pl.Mem.Mat)
            sb = pl.load(b_mx, [0, 0], [4, 64], target_memory=pl.Mem.Mat)
            lhs = pl.move(a_tile, pl.Mem.Left)
            lhs_scale = pl.move(sa, pl.Mem.LeftScale)
            rhs_scale = pl.move(sb, pl.Mem.RightScale)
            keys = pl.load(b, [0, 0], [64, 128], target_memory=pl.Mem.Vec)
            carrier = pl.tile.reinterpret_view(keys, dtype=pl.INT8)
            transposed = pl.tile.transpose(carrier, 0, 1)
            keys_kn = pl.tile.reinterpret_view(transposed, dtype=pl.FP8E4M3FN)
            rhs = pl.move(keys_kn, pl.Mem.Right)
            out = pl.tile.store(pl.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale), [0, 0], out)
        return out


def _mx_right_exponents():
    group = torch.arange(4)
    row = torch.arange(32).reshape(-1, 1)
    col = torch.arange(64)
    lhs_exponent = (row + 2 * group) % 5 - 2
    rhs_exponent = (3 * col + 2 * group.reshape(-1, 1) + col // 16) % 7 - 3
    return lhs_exponent, rhs_exponent


def _mx_right_inputs():
    k = torch.arange(128)
    group = k // 32
    row = torch.arange(32).reshape(-1, 1)
    col = torch.arange(64).reshape(-1, 1)
    lhs = ((row * 3 + k * (group + 1)) % 9 - 4) * 0.5
    rhs = ((col * (k % 3 + 1) + k * 3 + group * 5) % 11 - 5) * 0.25
    lhs_exponent, rhs_exponent = _mx_right_exponents()
    lhs_codes = (lhs_exponent + 127).to(torch.uint8)
    rhs_codes = (rhs_exponent + 127).to(torch.uint8)
    packed_lhs = lhs_codes.reshape(2, 16, 2, 2).permute(0, 2, 1, 3).reshape(1, -1)
    packed_rhs = rhs_codes.reshape(2, 2, 4, 16).permute(2, 0, 3, 1).reshape(1, -1)
    return {
        "a": lhs.to(torch.float8_e4m3fn),
        "a_scale": packed_lhs.view(torch.float8_e8m0fnu),
        "b": rhs.to(torch.float8_e4m3fn),
        "b_scale": packed_rhs.view(torch.float8_e8m0fnu),
    }


def _mx_right_golden(tensors):
    lhs_exponent, rhs_exponent = _mx_right_exponents()
    lhs_scale = lhs_exponent.repeat_interleave(32, dim=1)
    rhs_scale = rhs_exponent.T.repeat_interleave(32, dim=1)
    lhs = torch.ldexp(tensors["a"].float(), lhs_scale)
    rhs = torch.ldexp(tensors["b"].float(), rhs_scale)
    return {"out": lhs @ rhs.T}


def _compare_mx_right(actual, expected):
    torch.testing.assert_close(actual["out"], expected["out"], rtol=0, atol=0)


def _mx_right_case(name):
    return st.case(
        MxRightTranspose,
        name=name,
        inputs=_mx_right_inputs,
        golden=_mx_right_golden,
        compare=_compare_mx_right,
    )


@pytest.mark.platforms("a5")
@pytest.mark.compile(strategy=OptimizationStrategy.Default)
@st.cases(_mx_right_case("mx_right_int8_carrier_default"))
def test_mx_right_int8_carrier_default(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a5")
@pytest.mark.compile(strategy=OptimizationStrategy.AutoLayout)
@st.cases(_mx_right_case("mx_right_int8_carrier_autolayout"))
def test_mx_right_int8_carrier_autolayout(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--platform", "a5"])
