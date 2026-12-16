# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the shared IR pass pipeline."""

import json
import os
import re
import warnings
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pypto.language as pl
import pytest
from pypto import DataType, LogLevel, get_log_level, ir, set_log_level
from pypto.compile_profiling import CompileProfiler
from pypto.ir.compile import _run_pass_pipeline
from pypto.pypto_core import backend, passes
from pypto.runtime import ExecutionMode, RunConfig


def _scalar_program() -> ir.Program:
    span = ir.Span.unknown()
    dtype = ir.ScalarType(DataType.INT64)
    x = ir.Var("x", dtype, span)
    y = ir.Var("y", dtype, span)
    body = ir.SeqStmts([ir.AssignStmt(y, x, span), ir.ReturnStmt(span)], span)
    fn = ir.Function("main", [x], [], body, span)
    return ir.Program([fn], "lower_test", span)


@pytest.fixture
def backend_selection(monkeypatch):
    set_backend_type = backend.set_backend_type
    lookup = Mock(wraps=backend.get_backend_instance)
    configure = Mock(wraps=set_backend_type)
    monkeypatch.setattr(backend, "get_backend_instance", lookup)
    monkeypatch.setattr(backend, "set_backend_type", configure)
    return lookup, configure, set_backend_type


def _probe_backend_binding(backend_type, set_backend_type, *, pass_name=None):
    target = backend.get_backend_instance(backend_type)
    nested = passes.PassContext([])
    inspected: list[bool] = []

    def observe(pass_obj, _program):
        if inspected or (pass_name is not None and pass_obj.get_name() != pass_name):
            return
        active = passes.PassContext.current()
        assert active is not None
        # Clear the process setting only during inspection. This distinguishes
        # a native handle carried by the pipeline from a fresh global lookup.
        backend.reset_for_testing()
        try:
            assert active.try_get_backend() is active.get_backend() is target
            with nested:
                assert nested.try_get_backend() is nested.get_backend() is target
            assert nested.try_get_backend() is None
        finally:
            set_backend_type(backend_type)
        inspected.append(True)

    return passes.CallbackInstrument(before_pass=observe, name="ObserveBackend"), inspected


@pytest.mark.parametrize(
    ("dump_passes", "profiling", "platform", "backend_type"),
    [
        (False, False, None, backend.BackendType.Ascend910),
        (True, False, "a5sim", backend.BackendType.Ascend950),
        (False, True, "a5", backend.BackendType.Ascend950),
        (True, True, None, backend.BackendType.Ascend910),
    ],
)
def test_compile_binds_one_native_backend(
    tmp_path, backend_selection, dump_passes, profiling, platform, backend_type
):
    lookup, configure, set_backend_type = backend_selection
    instrument, inspected = _probe_backend_binding(backend_type, set_backend_type)
    lookup.reset_mock()
    warning = pytest.warns(DeprecationWarning, match=r"ir.compile\(platform=") if platform else nullcontext()
    with passes.PassContext([instrument]), warning:
        compiled = ir.compile(
            _scalar_program(),
            output_dir=str(tmp_path),
            dump_passes=dump_passes,
            profiling=profiling,
            platform=platform,
            skip_ptoas=True,
        )
    assert inspected
    assert compiled.platform == (platform or "a2a3sim")
    configure.assert_called_once_with(backend_type)
    lookup.assert_called_once_with(backend_type)


@pytest.mark.parametrize("backend_type", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
def test_dumped_auto_layout_binds_one_backend_for_shared_weight(tmp_path, backend_selection, backend_type):
    @pl.program
    class SharedWeight:
        @pl.function(type=pl.FunctionType.InCore)
        def mm(
            self,
            x: pl.Tensor[[64, 64], pl.FP32],
            w: pl.Tensor[[64, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            lhs = pl.load(x, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            rhs = pl.load(w, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            return pl.store(pl.matmul(lhs, rhs), [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            x: pl.Tensor[[64, 64], pl.FP32],
            w: pl.Tensor[[64, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            out = self.mm(x, w, out)
            return self.mm(x, w, out)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            x: pl.Tensor[[64, 64], pl.FP32],
            w: pl.Tensor[[64, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            return self.chip(x, w, out)

    lookup, configure, set_backend_type = backend_selection
    instrument, inspected = _probe_backend_binding(backend_type, set_backend_type, pass_name="AutoLayout")
    lookup.reset_mock()
    with passes.PassContext([instrument]):
        compiled = ir.compile(
            SharedWeight,
            output_dir=str(tmp_path),
            strategy=ir.OptimizationStrategy.AutoLayout,
            backend_type=backend_type,
            input_layout_policy=ir.InputLayoutPolicy(("w",), ("w",), expected_uses=100),
            dump_passes=True,
            skip_ptoas=True,
        )
    assert isinstance(compiled, ir.DistributedCompiledProgram)
    assert compiled.input_layouts[1].layout == "NZ"
    assert inspected
    assert len(list((tmp_path / "passes_dump").glob("*_after_AutoLayout.py"))) == 1
    configure.assert_called_once_with(backend_type)
    lookup.assert_called_once_with(backend_type)


@pytest.mark.parametrize("dump", [False, True])
def test_pass_manager_pins_process_fallback_in_unbound_context(tmp_path, ascend_backend, dump):
    instrument, observed = _probe_backend_binding(ascend_backend, backend.set_backend_type)
    with passes.PassContext([instrument], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        manager = ir.PassManager.get_strategy(ir.OptimizationStrategy.AutoLayout)
        result = manager.run_passes(_scalar_program(), dump_ir=dump, output_dir=str(tmp_path))
    assert isinstance(result, ir.Program)
    assert observed


def test_jit_lower_binds_one_native_backend(backend_selection):
    @pl.jit
    def double(x: pl.Tensor[[32, 32], pl.FP32]) -> pl.Tensor[[32, 32], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            result = pl.add(x, x)
        return result

    lookup, configure, set_backend_type = backend_selection
    backend_type = backend.BackendType.Ascend950
    config = RunConfig(backend_type=backend_type, execution_mode=ExecutionMode.ONBOARD)
    instrument, inspected = _probe_backend_binding(backend_type, set_backend_type)
    lookup.reset_mock()
    with passes.PassContext([instrument]):
        lowered = double.lower(config=config)
    assert isinstance(lowered, ir.Program)
    assert inspected
    configure.assert_called_once_with(backend_type)
    lookup.assert_called_once_with(backend_type)


def test_run_pass_pipeline_resolves_legacy_platform_directly(backend_selection):
    lookup, configure, set_backend_type = backend_selection
    backend_type = backend.BackendType.Ascend950
    instrument, inspected = _probe_backend_binding(backend_type, set_backend_type)
    lookup.reset_mock()
    result = _run_pass_pipeline(
        _scalar_program(), operation="lower", platform="a5sim", extra_instruments=(instrument,)
    )
    assert result.backend_type == backend_type
    assert inspected
    configure.assert_called_once_with(backend_type)
    lookup.assert_called_once_with(backend_type)


def test_run_pass_pipeline_orders_outer_before_extra_instruments():
    seen: list[tuple[str, str]] = []
    outer_instrument = passes.CallbackInstrument(
        before_pass=lambda pass_obj, _program: seen.append(("outer", pass_obj.get_name())),
        name="outer",
    )
    extra_instrument = passes.CallbackInstrument(
        before_pass=lambda pass_obj, _program: seen.append(("extra", pass_obj.get_name())),
        name="extra",
    )
    with passes.PassContext([outer_instrument]):
        result = _run_pass_pipeline(
            _scalar_program(),
            operation="lower",
            extra_instruments=(extra_instrument,),
        )
    assert isinstance(result.transformed_program, ir.Program)
    assert seen
    assert len(seen) % 2 == 0
    for outer_event, extra_event in zip(seen[::2], seen[1::2], strict=True):
        assert outer_event[0] == "outer"
        assert extra_event == ("extra", outer_event[1])


@pytest.mark.parametrize("mode", ["plain", "dump", "profiling", "dump_and_profiling"])
@pytest.mark.parametrize("enabled", [False, True])
def test_buffer_ir_option_survives_nested_pipeline_contexts(tmp_path, mode, enabled):
    """Compilation, dump and profiling wrappers inherit the same storage option."""
    seen: list[bool] = []

    def observe(_pass: passes.Pass, _program: ir.Program) -> None:
        ctx = passes.PassContext.current()
        assert ctx is not None
        seen.append(ctx.get_enable_buffer_ir())

    instrument = passes.CallbackInstrument(before_pass=observe, name="ObserveBufferIR")
    profiling = CompileProfiler() if "profiling" in mode else nullcontext()
    with passes.PassContext([instrument], enable_buffer_ir=enabled), profiling:
        _run_pass_pipeline(
            _scalar_program(),
            operation="lower",
            dump_passes="dump" in mode,
            passes_dump_dir=str(tmp_path / "passes"),
        )
        ctx = passes.PassContext.current()
        assert ctx is not None and ctx.get_enable_buffer_ir() == enabled
    assert seen and all(value == enabled for value in seen)


@pytest.mark.parametrize("mode", ["plain", "dump", "profiling", "dump_and_profiling"])
@pytest.mark.parametrize("enabled", [False, True])
def test_software_pipeline_option_survives_nested_pipeline_contexts(tmp_path, mode, enabled):
    """Dump and profiling contexts must preserve the selected lowering strategy."""
    seen: list[bool] = []

    def observe(_pass: passes.Pass, _program: ir.Program) -> None:
        ctx = passes.PassContext.current()
        assert ctx is not None
        seen.append(ctx.get_enable_software_pipeline())

    instrument = passes.CallbackInstrument(before_pass=observe, name="ObserveSoftwarePipeline")
    profiling = CompileProfiler() if "profiling" in mode else nullcontext()
    with (
        passes.PassContext([instrument], enable_buffer_ir=False, enable_software_pipeline=enabled),
        profiling,
    ):
        _run_pass_pipeline(
            _scalar_program(),
            operation="lower",
            dump_passes="dump" in mode,
            passes_dump_dir=str(tmp_path / "passes"),
        )
        ctx = passes.PassContext.current()
        assert ctx is not None and ctx.get_enable_software_pipeline() == enabled
    assert seen and all(value == enabled for value in seen)


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_software_pipeline_option_conflicts_with_active_context(enabled):
    with passes.PassContext([]), pytest.raises(RuntimeError, match=r"lower\(\).*enable_software_pipeline"):
        _run_pass_pipeline(_scalar_program(), operation="lower", enable_software_pipeline=enabled)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.DSA_RP, passes.MemoryPlanner.PTOAS])
def test_software_pipeline_rejects_unsupported_planners(planner):
    with pytest.raises(ValueError, match="enable_software_pipeline requires memory_planner=PYPTO"):
        passes.PassContext([], memory_planner=planner, enable_buffer_ir=False, enable_software_pipeline=True)


def test_software_pipeline_rejects_buffer_ir():
    with pytest.raises(ValueError, match="enable_software_pipeline does not support enable_buffer_ir=True"):
        passes.PassContext([], enable_buffer_ir=True, enable_software_pipeline=True)


def test_run_pass_pipeline_names_diagnostic_conflict_for_lower():
    with passes.PassContext([]):
        with pytest.raises(RuntimeError, match=r"lower\(\).*diagnostic_phase"):
            _run_pass_pipeline(
                _scalar_program(),
                operation="lower",
                diagnostic_phase=passes.DiagnosticPhase.POST_PASS,
            )


def test_compile_validates_platform_before_creating_output(tmp_path):
    output_dir = tmp_path / "must_not_exist"
    with pytest.raises(ValueError, match="Invalid platform"):
        ir.compile(
            _scalar_program(),
            output_dir=str(output_dir),
            platform="invalid",
            dump_passes=False,
            skip_ptoas=True,
        )
    assert not output_dir.exists()


def test_compile_creates_output_before_pass_context_conflict(tmp_path):
    output_dir = tmp_path / "compile_output"
    with passes.PassContext([]):
        with pytest.raises(RuntimeError, match=r"compile\(\).*diagnostic_phase"):
            ir.compile(
                _scalar_program(),
                output_dir=str(output_dir),
                diagnostic_phase=passes.DiagnosticPhase.POST_PASS,
                dump_passes=False,
                skip_ptoas=True,
            )
    assert output_dir.is_dir()
    assert not (output_dir / "report").exists()


def test_compile_preserves_dump_and_report_artifacts(tmp_path):
    output_dir = tmp_path / "compile_output"
    ir.compile(
        _scalar_program(),
        output_dir=str(output_dir),
        dump_passes=True,
        skip_ptoas=True,
        dump_ptoas_passes=True,
    )

    passes_dump = output_dir / "passes_dump"
    assert (passes_dump / "00_frontend.py").is_file()
    assert list(passes_dump.glob("*_after_*.py"))
    assert (output_dir / "report").is_dir()
    assert not (output_dir / "ptoas_passes").exists()


def test_compile_logs_artifact_dir_at_debug(tmp_path, capfd):
    """DEBUG names the output directory so a user can go read the codegen."""
    output_dir = tmp_path / "compile_output"
    saved = get_log_level()
    set_log_level(LogLevel.DEBUG)
    try:
        compiled = ir.compile(
            _scalar_program(),
            output_dir=str(output_dir),
            dump_passes=False,
            skip_ptoas=True,
        )
    finally:
        set_log_level(saved)

    # The C++ logger writes to std::cerr, so capture at the FD level.
    err = capfd.readouterr().err
    assert f"PyPTO artifacts written to {os.path.realpath(compiled.output_dir)}" in err


def test_compile_logs_absolute_path_for_relative_output_dir(tmp_path, monkeypatch, capfd):
    """A relative output dir is still reported as a resolved absolute path."""
    monkeypatch.chdir(tmp_path)
    saved = get_log_level()
    set_log_level(LogLevel.DEBUG)
    try:
        compiled = ir.compile(
            _scalar_program(),
            output_dir="relative_out",
            dump_passes=False,
            skip_ptoas=True,
        )
    finally:
        set_log_level(saved)

    # CompiledProgram normalizes the stored path; the log must still have
    # resolved the relative input before it reached the wrapper.
    assert Path(compiled.output_dir) == tmp_path / "relative_out"
    err = capfd.readouterr().err
    assert f"PyPTO artifacts written to {tmp_path / 'relative_out'}" in err


def test_compile_logs_resolved_path_through_symlink(tmp_path, monkeypatch, capfd):
    """A symlinked output path is logged at the directory actually written."""
    target = tmp_path / "target"
    (target / "sub").mkdir(parents=True)
    (tmp_path / "link").symlink_to(target / "sub")

    monkeypatch.chdir(tmp_path)
    saved = get_log_level()
    set_log_level(LogLevel.DEBUG)
    try:
        compiled = ir.compile(
            _scalar_program(),
            output_dir="link/../out",
            dump_passes=False,
            skip_ptoas=True,
        )
    finally:
        set_log_level(saved)

    # abspath would lexically collapse link/.. to tmp_path; the filesystem
    # follows the symlink, so the artifacts land in target/out.
    expected = str(target / "out")
    assert Path(compiled.output_dir) == target / "out"
    err = capfd.readouterr().err
    assert f"PyPTO artifacts written to {expected}" in err


def test_compile_artifact_dir_log_is_debug_only(tmp_path, capfd):
    """The artifact path must not add noise at the release default (INFO)."""
    output_dir = tmp_path / "compile_output"
    saved = get_log_level()
    set_log_level(LogLevel.INFO)
    try:
        ir.compile(
            _scalar_program(),
            output_dir=str(output_dir),
            dump_passes=False,
            skip_ptoas=True,
        )
    finally:
        set_log_level(saved)

    err = capfd.readouterr().err
    assert "PyPTO artifacts written to" not in err


def test_compile_owned_profiler_writes_nested_pass_and_codegen_stages(tmp_path):
    output_dir = tmp_path / "owned_profile"
    assert CompileProfiler.current() is None
    ir.compile(
        _scalar_program(),
        output_dir=str(output_dir),
        dump_passes=False,
        skip_ptoas=True,
        profiling=True,
    )
    assert CompileProfiler.current() is None

    report_path = output_dir / "report" / "pipeline_profile.json"
    profile = json.loads(report_path.read_text())
    stages = profile["stages"]
    assert [stage["name"] for stage in stages] == ["passes", "codegen"]
    assert stages[0]["children"]


def test_compile_outer_profiler_retains_ownership(tmp_path):
    output_dir = tmp_path / "outer_profile"
    with CompileProfiler() as profiler:
        ir.compile(
            _scalar_program(),
            output_dir=str(output_dir),
            dump_passes=False,
            skip_ptoas=True,
            profiling=True,
        )
        assert CompileProfiler.current() is profiler
    assert CompileProfiler.current() is None

    stages = profiler.to_dict()["stages"]
    assert [stage["name"] for stage in stages] == ["passes", "codegen"]
    assert stages[0]["children"]
    assert not (output_dir / "report" / "pipeline_profile.json").exists()


def test_default_output_dirs_are_unique_per_compile(tmp_path, monkeypatch):
    """Two compiles of one program never share a directory.

    The default used to be ``<program name>_<timestamp>`` at one-second
    resolution, created with ``exist_ok=True``. Two same-named programs compiled
    inside one second therefore landed in one directory and the second's kernels
    overwrote the first's, silently: a caller that compiled a batch up front and
    dispatched afterwards got the wrong kernel with no error, and only a numeric
    assertion could catch it.

    Asserted on distinctness rather than on the naming scheme, so it still holds
    if the scheme changes again.
    """
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(tmp_path))

    dirs = [ir.compile(_scalar_program(), dump_passes=False, skip_ptoas=True).output_dir for _ in range(3)]

    assert len({str(d) for d in dirs}) == 3, f"compiles shared an output directory: {dirs}"
    for d in dirs:
        assert Path(d).is_dir()


def test_default_output_dir_name_leads_with_timestamp(tmp_path, monkeypatch):
    """The default directory reads ``<name>_<YYYYmmdd_HHMMSS>_<random>``.

    The timestamp keeps ``build_output/`` human-readable and chronologically
    sortable; the random tail (not the timestamp) is what keeps it unique.
    """
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(tmp_path))
    program = _scalar_program()

    output_dir = Path(ir.compile(program, dump_passes=False, skip_ptoas=True).output_dir)

    assert output_dir.parent == tmp_path
    assert re.fullmatch(rf"{re.escape(program.name)}_\d{{8}}_\d{{6}}_\w+", output_dir.name), output_dir.name


@pytest.mark.parametrize("mode", ["sim", 1, True])
def test_compile_rejects_invalid_mode_before_creating_output(tmp_path, mode):
    output_dir = tmp_path / "invalid_target"
    with pytest.raises(TypeError, match="execution_mode"):
        ir.compile(_scalar_program(), execution_mode=mode, output_dir=str(output_dir))
    assert not output_dir.exists()


def test_compile_rejects_conflicting_mode_before_creating_output(tmp_path):
    output_dir = tmp_path / "conflicting_target"
    with pytest.raises(ValueError, match="conflicts"):
        ir.compile(
            _scalar_program(), platform="a5", execution_mode=ExecutionMode.SIM, output_dir=str(output_dir)
        )
    assert not output_dir.exists()


@pytest.mark.parametrize("legacy", [True, False])
def test_compile_platform_deprecation_does_not_leak_into_new_api(tmp_path, legacy):
    from pypto.runtime import CompileOptions  # noqa: PLC0415

    kwargs = CompileOptions(execution_mode=ExecutionMode.ONBOARD).as_compile_kwargs()
    kwargs.update(output_dir=str(tmp_path), skip_ptoas=True, dump_passes=False)
    if legacy:
        with pytest.warns(DeprecationWarning, match=r"ir.compile\(platform=") as caught:
            compiled = ir.compile(_scalar_program(), platform="a2a3", **kwargs)
        assert len(caught) == 1
        assert caught[0].filename == __file__
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            compiled = ir.compile(_scalar_program(), **kwargs)
    assert compiled.platform == "a2a3"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
