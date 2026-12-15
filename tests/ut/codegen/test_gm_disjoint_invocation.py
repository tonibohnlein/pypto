# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Execute the selective GM contract at the Python and native entry boundaries."""

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pypto.runtime._gm_disjoint as gm_check
import pytest
import torch
from _orchestration_codegen_common import _assert_orchestration_compiles, _runtime_include_args
from pypto import codegen, ir
from pypto import language as pl
from pypto.ir.compiled_program import CompiledProgram
from pypto.runtime import DeviceTensor
from pypto.runtime._gm_disjoint import require_gm_disjoint_arguments


@pl.program
class _SelectiveCopy:
    @pl.function(type=pl.FunctionType.InCore)
    def copy(self, x: pl.Tensor[[1, 32], pl.FP32], out: pl.Out[pl.Tensor[[1, 32], pl.FP32]]):
        pl.store(pl.load(x, [0, 0], [1, 32]), [0, 0], out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[1, 32], pl.FP32],
        offset: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
    ) -> pl.Tensor[[1, 32], pl.FP32]:
        pl.func_attr({"gm_disjoint_pairs": [0, 2]})
        self.copy(x, out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def permissive(
        self,
        x: pl.Tensor[[1, 32], pl.FP32],
        offset: pl.Scalar[pl.INDEX],
        out: pl.Out[pl.Tensor[[1, 32], pl.FP32]],
    ) -> pl.Tensor[[1, 32], pl.FP32]:
        self.copy(x, out)
        return out


_COPY_ROWS = pl.dynamic("COPY_ROWS")


@pl.program
class _DynamicSelectiveCopy:
    @pl.function(type=pl.FunctionType.InCore)
    def copy(
        self,
        x: pl.Tensor[[_COPY_ROWS, 32], pl.FP32],
        peer: pl.Tensor[[_COPY_ROWS, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[_COPY_ROWS, 32], pl.FP32]],
    ):
        value = pl.add(pl.load(peer, [0, 0], [1, 32]), pl.load(x, [0, 0], [1, 32]))
        pl.store(value, [0, 0], out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: pl.Tensor[[_COPY_ROWS, 32], pl.FP32],
        offset: pl.Scalar[pl.INDEX],
        peer: pl.Tensor[[_COPY_ROWS, 32], pl.FP32],
        out: pl.Out[pl.Tensor[[_COPY_ROWS, 32], pl.FP32]],
    ) -> pl.Tensor[[_COPY_ROWS, 32], pl.FP32]:
        pl.func_attr({"gm_disjoint_pairs": [0, 3]})
        self.copy(x, peer, out)
        return out


@pytest.fixture
def compile_guard(tmp_path, ascend_backend, monkeypatch):
    monkeypatch.setattr(
        "pypto.backend.pto_backend._compile_pto_module",
        lambda *_args, **_kwargs: (
            '#include "pto/pto-inst.hpp"\n__global__ AICORE void stub_kernel(__gm__ float* v1) {}\n'
        ),
    )

    def compile_program(*, multi_entry=False, dynamic=False):
        source = _DynamicSelectiveCopy if dynamic else _SelectiveCopy
        if not multi_entry:
            source = ir.Program(
                [func for func in source.functions.values() if func.name != "permissive"],
                source.name,
                source.span,
            )
        return ir.compile(source, output_dir=str(tmp_path), skip_ptoas=False, dump_passes=False)

    return compile_program


@pytest.mark.parametrize("multi_entry", [False, True])
def test_extraction_checks_output_storage_before_packing(compile_guard, monkeypatch, multi_entry):
    compiled = compile_guard(multi_entry=multi_entry)
    entry = compiled["main"] if multi_entry else compiled
    reloaded = CompiledProgram.from_dir(entry.output_dir)
    pack = Mock()
    task_interface = ModuleType("simpler.task_interface")
    task_interface.ArgDirection = SimpleNamespace(IN="IN", OUT="OUT")
    monkeypatch.setitem(sys.modules, "simpler.task_interface", task_interface)
    monkeypatch.setattr("pypto.runtime.tensor_arg.make_tensor_arg", pack)
    storage = torch.zeros(65, dtype=torch.float32)
    source = storage[:32].view(1, 32)
    overlapping = storage[31:63].view(1, 32)
    for program in (entry, reloaded):
        with pytest.raises(ValueError, match="gm_disjoint_pairs formals 0 and 2 have overlapping"):
            program._build_orch_args(source, 0, overlapping, worker=object())
    pack.assert_not_called()

    # Stop at the packing boundary to verify that an admitted caller reaches it.
    wire_interface = ModuleType("pypto.runtime.task_interface")
    wire_interface.TaskArgs = Mock
    wire_interface.scalar_to_uint64 = Mock()
    monkeypatch.setitem(sys.modules, "pypto.runtime.task_interface", wire_interface)
    pack.side_effect = RuntimeError("packing admitted input")
    adjacent = storage[32:64].view(1, 32)
    with pytest.raises(RuntimeError, match="packing admitted input"):
        reloaded._build_orch_args(source, 0, adjacent, worker=object())
    if multi_entry:
        with pytest.raises(RuntimeError, match="packing admitted input"):
            compiled["permissive"]._build_orch_args(source, 0, overlapping, worker=object())


def test_host_comparison_covers_stride_and_offsets():
    storage = torch.zeros(64, dtype=torch.float32)
    require_gm_disjoint_arguments([storage[:16], ctypes.c_int64(0), storage[16:32]], [0, 2])
    with pytest.raises(ValueError, match="overlapping byte ranges"):
        require_gm_disjoint_arguments([storage[:32:2], storage[30:32]], [0, 1])
    with pytest.raises(ValueError, match="nonempty tensor geometry"):
        require_gm_disjoint_arguments([storage[:0], storage[16:32]], [0, 1])


@pytest.mark.parametrize("positions", [(0,), (0, 0), (-1, 1), (0, 2), (False, 1)])
def test_malformed_disjoint_positions(positions):
    with pytest.raises(ValueError, match="gm_disjoint_pairs"):
        require_gm_disjoint_arguments([torch.zeros(1), torch.zeros(1)], positions)


def test_disjoint_ranges_require_positive_stride_and_tensor_operands():
    scalar = torch.zeros(1)
    with pytest.raises(ValueError, match="positive strides"):
        require_gm_disjoint_arguments([scalar.expand(4), torch.zeros(4)], (0, 1))
    with pytest.raises(ValueError, match="expected a tensor argument"):
        require_gm_disjoint_arguments([scalar, ctypes.c_int32(0)], (0, 1))


def test_resident_views_require_a_live_identified_worker(monkeypatch):
    owner = object()
    verify_owner = Mock()
    monkeypatch.setattr(gm_check, "_require_device_tensor_owner", verify_owner)
    buffer = SimpleNamespace(base=4096, nbytes=256, owner_worker_id=0, tensor=Mock())
    left = DeviceTensor(4096, [16], torch.float32, buffer=buffer)
    adjacent = DeviceTensor(4160, [16], torch.float32, buffer=buffer, byte_offset=64)
    overlapping = DeviceTensor(4156, [16], torch.float32, buffer=buffer, byte_offset=60)
    require_gm_disjoint_arguments([left, adjacent], [0, 1], owner)
    verify_owner.assert_any_call(owner, left)
    with pytest.raises(ValueError, match="overlapping byte ranges"):
        require_gm_disjoint_arguments([left, overlapping], [0, 1], owner)
    host = torch.zeros(16)
    resident = DeviceTensor(
        host.data_ptr(),
        [16],
        torch.float32,
        buffer=SimpleNamespace(base=host.data_ptr(), nbytes=64, owner_worker_id=1, tensor=Mock()),
    )
    # Identical numeric addresses in CPU and resident storage can pass this
    # pre-staging check. The native check resolves their final address space.
    require_gm_disjoint_arguments([host, resident], [0, 1], owner)
    with pytest.raises(ValueError, match="different workers"):
        require_gm_disjoint_arguments([left, resident], [0, 1], owner)
    buffer.owner_worker_id = None
    with pytest.raises(ValueError, match="identified worker"):
        require_gm_disjoint_arguments([left, adjacent], [0, 1], owner)


@pytest.mark.parametrize(
    "shape,dtype,layout",
    [([2, 32], pl.FP4E2M1X2, ir.TensorLayout.ND), ([1, 2, 3, 16, 16], pl.FP16, ir.TensorLayout.NZ)],
)
def test_unverified_carrier_cannot_supply_disjoint_range(ascend_backend, shape, dtype, layout):
    span = ir.Span.unknown()
    carrier = ir.TensorType(shape, dtype, tensor_view=ir.TensorView(layout=layout))
    source = ir.Var("source", carrier, span)
    other = ir.Var("other", ir.TensorType([1, 32], pl.FP32), span)
    entry = ir.Function(
        "main",
        [source, other],
        [],
        ir.ReturnStmt(span),
        span,
        type=ir.FunctionType.Orchestration,
        attrs={"gm_disjoint_pairs": [0, 1], "auto_scope": False},
    )
    program = ir.Program([entry], "unsupported_carrier", span)
    with pytest.raises(ValueError, match="gm_disjoint_pairs: unsupported descriptor ABI for formal 0"):
        codegen.generate_orchestration(program, entry)


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_native_entry_rejects_before_task_submission(compile_guard, dynamic):
    compiled_guard = compile_guard(dynamic=dynamic)
    emitted = Path(compiled_guard.output_dir) / "orchestration" / "main.cpp"
    _assert_orchestration_compiles(emitted, runtime_name="host_build_graph")
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    repo = Path(__file__).resolve().parents[3]
    source = emitted.with_name("binding_test.cpp")
    source.write_text(
        emitted.read_text()
        + r"""
#include <cassert>

static RuntimeContext context{};
static int submitted = 0;
static int error = 0;

static void record_error(RuntimeContext*, int32_t code, const char*, const char*, ...) {
    error = code;
}

extern "C" RuntimeContext* framework_current_runtime() { return &context; }

static Tensor view(uint64_t offset, uint32_t rows = 1) {
    const uint32_t shape[] = {rows, 32};
    const auto external =
        make_tensor_external(reinterpret_cast<void*>(4096), shape, 2,
                             DataType::FLOAT32, AddressSpace::DEVICE);
    Tensor result = Tensor::from_boundary(external);
    result.buffer.size = 1024;
    result.start_offset = offset;
    return result;
}

int main() {
    RuntimeOps ops{};
    ops.is_fatal = [](RuntimeContext*) { return error != 0; };
    ops.report_fatal = record_error;
    ops.scope_begin = [](RuntimeContext*) {};
    ops.scope_end = [](RuntimeContext*) {};
    ops.submit_task = [](RuntimeContext*, const MixedKernels&, const CoreTaskArgs&) {
        ++submitted;
        return TaskOutputTensors{};
    };
    context.ops = &ops;

    const auto invoke = [&](const Tensor& left, const Tensor& right, bool allowed,
                            const Tensor* peer = nullptr) {
        const int before = submitted;
        error = 0;
        ChipTaskArgs args;
#if PYPTO_TEST_DYNAMIC_GM_ABI
        args.add_input(left, peer == nullptr ? left : *peer, right);
#else
        args.add_input(left, right);
#endif
        args.add_scalar(uint64_t{0});
        aicpu_orchestration_entry(args);
        if (error != (allowed ? 0 : SIMPLER_ERROR_INVALID_ARGS)) {
            fprintf(stderr, "unexpected error %d for view offset %llu with expected admission %d\n",
                    error, static_cast<unsigned long long>(right.start_offset), allowed);
            return false;
        }
        assert(submitted == before + allowed);
        return true;
    };
    const Tensor left = view(4);
    const auto call = [&](const Tensor& right, bool allowed) { return invoke(left, right, allowed); };
    assert(call(view(36), true));   // Two adjacent views of the same backing.
    assert(call(view(35), false));  // One overlapping element, including the base offset.
    Tensor compact = view(0);
    compact.buffer.addr += 144;
    assert(call(compact, true));
    compact.buffer.addr -= 4;
    assert(call(compact, false));
    Tensor different_base = view(0);
    different_base.buffer.addr += 32;
    assert(call(different_base, false));
    Tensor strided = view(36);
    strided.is_contiguous = false;
    strided.strides[1] = 2;
    // These byte ranges are separated, but the compiled formal requires unit inner stride.
    assert(call(strided, false));
    strided.is_contiguous = true;
    assert(call(strided, false));  // A cached contiguity claim cannot hide an invalid stride.
    strided.strides[1] = 0;
    assert(call(strided, false));
    Tensor invalid = view(36);
    invalid.address_space = AddressSpace::HOST;
    assert(call(invalid, false));
    invalid = view(36);
    invalid.buffer.addr += 1024;
    invalid.dtype = DataType::FLOAT16;
    assert(call(invalid, false));
    invalid = view(0);
    invalid.ndims = 1;
    invalid.strides[0] = 1;
    assert(call(invalid, false));
    invalid = view(0);
    invalid.shapes[1] = 4;
    // The claimed four elements end at the left view, but the compiled 32 overlap it.
    assert(call(invalid, false));
    invalid = view(36);
    invalid.shapes[1] = 33;
    assert(call(invalid, false));
    invalid = view(UINT64_MAX);
    assert(call(invalid, false));
    invalid = view(0);
    invalid.buffer.addr = UINT64_MAX - 10;
    assert(call(invalid, false));
    invalid = view(0);
    invalid.shapes[0] = 0;
    assert(call(invalid, false));
    invalid = view(0);
    invalid.buffer.size = 10;
    assert(call(invalid, false));
#if PYPTO_TEST_DYNAMIC_GM_ABI
    const Tensor wide_left = view(32, 2);
    // The short descriptor would look adjacent, but both formals share COPY_ROWS.
    assert(invoke(wide_left, view(0), false));
    const Tensor wide_right = view(96, 2);
    assert(invoke(wide_left, wide_right, true));
    // An unselected tensor can also supply the shared dynamic extent to the kernel.
    const Tensor oversized_peer = view(0, 3);
    assert(invoke(wide_left, wide_right, false, &oversized_peer));
#else
    invalid = view(36);
    invalid.shapes[0] = 2;
    assert(call(invalid, false));
#endif
}
"""
    )
    binary = source.with_suffix("")
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-DPYPTO_TEST_DYNAMIC_GM_ABI={int(dynamic)}",
            *_runtime_include_args(repo, runtime_name="tensormap_and_ringbuffer"),
            str(source),
            str(repo / "runtime/src/common/task_interface/assert_compat.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False, timeout=10)
    assert result.returncode == 0, result.stderr
