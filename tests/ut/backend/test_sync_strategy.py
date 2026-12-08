# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Synchronization policy, cache isolation and persisted PTO replay contracts."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pypto.language as pl
import pytest
from pypto import CacheConfig, cache_stats, ir, passes
from pypto._identity import ToolchainIdentity, digest_record
from pypto.backend import BackendType, _ptoas_buffer_sync, pto_backend
from pypto.backend._ptoas_receipt import compiler_evidence
from pypto.backend._sync_ownership import make_sync_ownership
from pypto.backend._sync_strategy import read_sync_metadata, write_sync_metadata
from pypto.compile_profiling import StageRecord
from pypto.ir.compile import _run_pass_pipeline
from pypto.jit import _toolchain
from pypto.jit._artifact_manifest import ArtifactKey, ArtifactSpec, ArtifactState, BuildKind
from pypto.jit.artifact_cache import ArtifactStore, BuildDisposition
from pypto.jit.cache import make_cache_key
from pypto.jit.decorator import _resolve_compile_request, _resolve_sync_strategy
from pypto.runtime import CompileOptions, ExecutionMode, RunConfig
from pypto.runtime.debug import pto_rebuild


@pl.program
class VectorCopy:
    @pl.function
    def main(
        self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Out[pl.Tensor[[32, 32], pl.FP32]]
    ) -> pl.Tensor[[32, 32], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            x = pl.load(a, [0, 0], [32, 32])
            y = pl.add(x, 1.0)
            pl.store(y, [0, 0], b)
        return b


@pytest.mark.parametrize("strategy", list(passes.AutoSyncStrategy.__members__.values()))
@pytest.mark.parametrize("planner", list(passes.MemoryPlanner.__members__.values()))
def test_flags_replace_event_and_preserve_level(monkeypatch, strategy, planner):
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a5"])
    flags = pto_backend._get_ptoas_flags(planner, sync_strategy=strategy)
    expected = "--enable-bufid_sync" if strategy == passes.AutoSyncStrategy.BUFID else "--enable-insert-sync"
    level = "level2" if planner == passes.MemoryPlanner.PTOAS else "level3"
    assert flags == [expected, f"--pto-level={level}", "--pto-arch", "a5"]


def test_default_flags_remain_event(monkeypatch):
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a3"])
    assert pto_backend._get_ptoas_flags() == [
        "--enable-insert-sync",
        "--pto-level=level3",
        "--pto-arch",
        "a3",
    ]


def test_fresh_compilation_clears_stale_replay_receipt(tmp_path, monkeypatch):
    ptoas_dir = tmp_path / "ptoas"
    ptoas_dir.mkdir()
    replay = ptoas_dir / "unit.replay.json"
    replay.write_text('{"source_sha256": "old"}')
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a3"])

    def compile_pto(_source, output, **_kwargs):
        Path(output).write_text("AICORE void unit() {}")

    monkeypatch.setattr(pto_backend, "_run_ptoas", compile_pto)
    pto_backend._compile_pto_module("module {}", "unit", str(tmp_path))
    assert not replay.exists()


def test_mixed_manual_receipt_records_invocation_and_replay(tmp_path, monkeypatch):
    launcher = tmp_path / "mock-ptoas"
    launcher.write_text("launcher")
    source = 'module {\n  pto.get_buf "TLOAD", 0, 0\n}\n'
    canonical = """module attributes {pto.target_arch = "a5", pto.backend = "emitc"} {
func.func @manual() {
  pto.get_buf "TLOAD", 0, 0
  pto.rls_buf "TLOAD", 0, 0
}
func.func @automatic() {
  return
}
}
"""
    monkeypatch.setattr(pto_backend, "_find_ptoas_binary", lambda: str(launcher))
    monkeypatch.setattr(pto_backend, "_check_ptoas_version", lambda _: "0.80")
    monkeypatch.setattr(pto_rebuild, "_check_ptoas_version", lambda _: "0.80")
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a5"])
    monkeypatch.setattr(_ptoas_buffer_sync, "_emit_ir", lambda *_: canonical)
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        Path(command[3]).write_text("AICORE void manual() {}\n")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(pto_backend.subprocess, "run", run)
    manifest = make_sync_ownership(source, [("manual", False), ("automatic", False)], [])
    pto_backend._compile_pto_module(
        source, "mixed", str(tmp_path), sync_strategy=passes.AutoSyncStrategy.BUFID, sync_ownership=manifest
    )
    pto = tmp_path / "ptoas/mixed.pto"
    receipt = json.loads(pto.with_suffix(".receipt.json").read_text())
    assert receipt["output_sha256"] == hashlib.sha256(pto.with_suffix(".cpp").read_bytes()).hexdigest()
    assert receipt["effective_flags"] == calls[0][4:]
    assert receipt["requested_strategy"] == "bufid"
    assert receipt["manual_tokens"]["manual"] == ["get_buf", "rls_buf"]
    assert [(row["function"], row["owner"]) for row in receipt["domains"]] == [
        ("manual", "manual"),
        ("automatic", "ptoas"),
    ]
    identity = ToolchainIdentity(
        *(digest_record(name) for name in ("pypto", "runtime", "isa", "ptoas", "cxx"))
    )
    key = ArtifactKey(identity, digest_record(source), digest_record("bufid"))
    spec = ArtifactSpec(ArtifactState.GENERATED, BuildKind.SINGLE_CHIP, ("ptoas/mixed.receipt.json",))
    store = ArtifactStore(tmp_path / "cache", private_root=tmp_path / "private")

    def publish(directory):
        shutil.copytree(pto.parent, directory / "ptoas")
        return directory / "ptoas/mixed.pto"

    first = store.get_or_build(key, spec, publish)
    assert first.disposition == BuildDisposition.PUBLISHED
    hit = store.get_or_build(key, spec, lambda _: pytest.fail("cache hit must not invoke compiler"))
    assert hit.disposition == BuildDisposition.HIT
    assert json.loads((hit.handle.directory / "ptoas/mixed.receipt.json").read_text()) == receipt
    replay_dir = tmp_path / "replay"
    shutil.copytree(hit.handle.directory / "ptoas", replay_dir)
    replay_pto = replay_dir / "mixed.pto"
    pto_rebuild._run_ptoas(str(launcher), replay_pto, tmp_path / "replayed.cpp")
    replay = json.loads(replay_pto.with_suffix(".replay.json").read_text())
    assert replay["effective_flags"] == receipt["effective_flags"] == calls[1][4:]
    assert replay["manual_tokens"] == receipt["manual_tokens"]


def test_receipt_requires_qualified_route_and_literal_event_pair(tmp_path, monkeypatch):
    launcher = tmp_path / "mock-ptoas"
    launcher.write_text("launcher")
    source = """module {
func.func @flagged() attributes {pto.kernel_kind = "aiv"} {
  pto.set_flag["PIPE_MTE2", "PIPE_V", "EVENT_ID0"]
  pto.wait_flag["PIPE_MTE2", "PIPE_V", "EVENT_ID0"]
  return
}
func.func @barrier() {
  pto.barrier["PIPE_V"]
  return
}
func.func @empty() {
  return
}
func.func @delegated() {
  return
}
}
"""
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a3"])

    def run(_source, target, ptoas_flags):
        Path(target).write_text("AICORE void flagged() {}")
        return {"launcher": str(launcher), "reported_version": "0.80", "effective_flags": ptoas_flags}

    monkeypatch.setattr(pto_backend, "_run_ptoas", run)
    manifest = make_sync_ownership(
        source, [(name, False) for name in ("flagged", "barrier", "empty", "delegated")], []
    )
    manifest["selected_routes"] = {name: "pypto" for name in ("flagged", "barrier", "empty")}
    pto_backend._compile_pto_module(source, "mixed", str(tmp_path), sync_ownership=manifest)
    receipt = json.loads((tmp_path / "ptoas/mixed.receipt.json").read_text())
    rows = {row["function"]: row for row in receipt["domains"]}
    assert rows["flagged"]["owner"] == "pypto"
    assert rows["barrier"]["owner"] == rows["empty"]["owner"] == "unknown"
    assert rows["delegated"]["owner"] == "ptoas"


def test_compiler_receipt_rechecks_wheel_selection_and_native_identity(tmp_path, monkeypatch):
    launcher = tmp_path / "launcher"
    launcher.write_text("wrapper")
    packages = [tmp_path / "one/ptoas", tmp_path / "two/ptoas"]
    for package in packages:
        library = package / "mlir/_mlir_libs/libPTOASCompiler.so"
        library.parent.mkdir(parents=True)
        library.write_bytes(b"first native compiler")
    selected = [packages[0]]
    monkeypatch.setattr(_toolchain, "_console_interpreter", lambda _: launcher)
    monkeypatch.setattr(_toolchain, "_run", lambda *_: repr({"ptoas": str(selected[0] / "__init__.py")}))
    first = compiler_evidence(str(launcher), "0.80")
    (packages[0] / "mlir/_mlir_libs/libPTOASCompiler.so").write_bytes(b"updated native compiler")
    second = compiler_evidence(str(launcher), "0.80")
    assert first["underlying_compiler"]["identity"] != second["underlying_compiler"]["identity"]
    selected[0] = packages[1]
    third = compiler_evidence(str(launcher), "0.80")
    assert third["underlying_compiler"]["path"] != second["underlying_compiler"]["path"]


@pytest.mark.parametrize(
    ("backend", "strategy", "autosync"),
    [
        (BackendType.Ascend910, passes.AutoSyncStrategy.EVENT, False),
        (BackendType.Ascend910, passes.AutoSyncStrategy.EVENT, True),
        (BackendType.Ascend950, passes.AutoSyncStrategy.EVENT, False),
        (BackendType.Ascend950, passes.AutoSyncStrategy.BUFID, False),
    ],
)
def test_real_jit_object_hit_and_pto_replay(tmp_path, monkeypatch, backend, strategy, autosync):
    binary = pto_backend._find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is not installed")
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    monkeypatch.setenv("PYPTO_CODEGEN_MAX_WORKERS", "1")

    @pl.jit
    def kernel(x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP):
            a = pl.load(x, [0, 0], [32, 32])
            pl.store(pl.add(a, 1.0), [0, 0], out)
        return out

    config = RunConfig(backend_type=backend, dump_passes=False, codegen_only=True, cache_config=CacheConfig())
    before = cache_stats()
    with passes.PassContext(
        [], sync_strategy=strategy, enable_pypto_autosync=autosync, autosync_disjoint_gm=autosync
    ):
        built = kernel.compile(config=config)
        hit = kernel.compile(config=config)
    after = cache_stats()
    assert hit is built
    assert after.generation_builds - before.generation_builds == 1
    assert after.object_hits - before.object_hits == 1
    pto_files = list((Path(built.output_dir) / "ptoas").glob("*.pto"))
    assert pto_files
    for pto in pto_files:
        receipt = json.loads(pto.with_suffix(".receipt.json").read_text())
        assert receipt["requested_strategy"] == strategy.name.lower()
        fresh = pto.with_suffix(".cpp").read_text()
        replayed = tmp_path / f"{pto.stem}.cpp"
        pto_rebuild._run_ptoas(binary, pto, replayed)
        replay = json.loads(pto.with_suffix(".replay.json").read_text())
        assert replay["effective_flags"] == receipt["effective_flags"]
        assert replayed.read_text() == fresh


@pytest.mark.parametrize(
    "extra", ["--enable-insert-sync", "--enable-unified-sync", "--enable-bufid_sync=false"]
)
def test_target_flags_cannot_add_competing_sync_flags(monkeypatch, extra):
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a5", extra])
    with pytest.raises(ValueError, match="mutually exclusive"):
        pto_backend._get_ptoas_flags(sync_strategy=passes.AutoSyncStrategy.BUFID)


@pytest.mark.parametrize("invalid", ["bufid", "unified", "typo", 1, None])
def test_invalid_strategy_rejected(monkeypatch, invalid):
    with pytest.raises(ValueError, match="sync_strategy must be AutoSyncStrategy"):
        pto_backend._get_ptoas_flags(sync_strategy=invalid)


def test_context_round_trip_and_cache_resolution():
    assert passes.PassContext([]).get_sync_strategy() == passes.AutoSyncStrategy.EVENT
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
        assert _resolve_sync_strategy() == passes.AutoSyncStrategy.BUFID
        with passes.PassContext([]):
            assert _resolve_sync_strategy() == passes.AutoSyncStrategy.EVENT
        assert _resolve_sync_strategy() == passes.AutoSyncStrategy.BUFID


def test_sync_option_preserves_existing_context_options():
    # Appending sync selection must preserve the mainline software-pipeline
    # and hardware-loop reporting arguments in the C++/Python constructor ABI.
    ctx = passes.PassContext(
        [],
        enable_buffer_ir=False,
        enable_software_pipeline=True,
        report_hardware_loops=True,
        sync_strategy=passes.AutoSyncStrategy.BUFID,
    )
    assert ctx.get_enable_software_pipeline()
    assert ctx.get_report_hardware_loops()
    assert ctx.get_sync_strategy() == passes.AutoSyncStrategy.BUFID


@pytest.mark.parametrize("options", [CompileOptions, RunConfig])
def test_compile_options_forward_only_explicit_strategy(options):
    default = options()
    kwargs = default.as_compile_kwargs() if isinstance(default, CompileOptions) else default.compile_kwargs()
    assert "sync_strategy" not in kwargs
    configured = options(sync_strategy=passes.AutoSyncStrategy.BUFID)
    kwargs = (
        configured.as_compile_kwargs()
        if isinstance(configured, CompileOptions)
        else configured.compile_kwargs()
    )
    assert kwargs["sync_strategy"] == passes.AutoSyncStrategy.BUFID


def test_jit_rejects_explicit_context_conflict_before_cache_lookup():
    with pytest.raises(RuntimeError, match="sync_strategy while a PassContext is already active"):
        _resolve_compile_request(RunConfig(sync_strategy=passes.AutoSyncStrategy.BUFID))


@pytest.mark.parametrize("via_config", [False, True])
def test_jit_cache_does_not_reuse_other_policy(monkeypatch, via_config):
    # An explicit artifact directory requests rebuilding instead of cache reuse.
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)

    @pl.jit
    def kernel(x: pl.Tensor[[32], pl.FP32]):
        with pl.at(level=pl.Level.CORE_GROUP):
            y = pl.add(x, 1.0)
        return y

    builds = []

    def compile_kernel(*args, **kwargs):
        result = object()
        builds.append(result)
        return result

    monkeypatch.setattr(kernel, "_compile", compile_kernel)
    config = RunConfig(backend_type=BackendType.Ascend950, dump_passes=False)
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.EVENT):
        event = kernel.compile(config=config)
        assert kernel.compile(config=config) is event
    if via_config:
        # The unit-test harness supplies a context; test the explicit field's
        # key resolution separately from that harness with a default-free scope.
        monkeypatch.setattr(passes.PassContext, "current", lambda: None)
        bufid = kernel.compile(
            config=RunConfig(
                backend_type=BackendType.Ascend950,
                sync_strategy=passes.AutoSyncStrategy.BUFID,
                dump_passes=False,
            )
        )
    else:
        with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
            bufid = kernel.compile(config=config)
            assert kernel.compile(config=config) is bufid
    assert bufid is not event
    assert len(builds) == 2


def test_policy_splits_cache_identity():
    args: dict[str, Any] = dict(
        source_hash="source", param_names=[], tensor_shapes={}, tensor_dtypes={}, dynamic_dims=set()
    )
    event = make_cache_key(**args)
    bufid = make_cache_key(**args, sync_strategy=passes.AutoSyncStrategy.BUFID)
    assert event != bufid
    assert dict(event.compile_opts or ())["sync_strategy"] == "event"
    assert dict(bufid.compile_opts or ())["sync_strategy"] == "bufid"


def test_bufid_rejected_on_a2a3(tmp_path):
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
        with pytest.raises(ValueError, match="BUFID requires Ascend950"):
            ir.compile(
                VectorCopy, backend_type=BackendType.Ascend910, skip_ptoas=True, output_dir=str(tmp_path)
            )


@pytest.mark.parametrize("strategy", list(passes.AutoSyncStrategy.__members__.values()))
def test_explicit_compile_option_without_an_active_context(tmp_path, monkeypatch, strategy):
    # Hide the harness's implicit context to exercise the public keyword path.
    monkeypatch.setattr(passes.PassContext, "current", lambda: None)
    seen = []

    def run(pto_path, output_path, ptoas_flags):
        seen.append(ptoas_flags)
        Path(output_path).write_text("// generated")

    monkeypatch.setattr(pto_backend, "_run_ptoas", run)
    ir.compile(
        VectorCopy,
        backend_type=BackendType.Ascend950,
        output_dir=str(tmp_path),
        sync_strategy=strategy,
        dump_passes=False,
    )
    expected = "--enable-bufid_sync" if strategy == passes.AutoSyncStrategy.BUFID else "--enable-insert-sync"
    assert seen and all(flags[0] == expected for flags in seen)


@pytest.mark.parametrize("dump,profiling", [(False, False), (True, False), (False, True), (True, True)])
def test_compile_carries_policy_through_nested_contexts_and_replay(tmp_path, monkeypatch, dump, profiling):
    commands = []
    observed = []

    def observe(_pass, _program):
        ctx = passes.PassContext.current()
        assert ctx is not None
        observed.append(ctx.get_sync_strategy())

    def run_ptoas(pto_path, cpp_path, ptoas_flags):
        commands.append(ptoas_flags)
        Path(cpp_path).write_text("// generated kernel")

    monkeypatch.setattr(pto_backend, "_run_ptoas", run_ptoas)
    instrument = passes.CallbackInstrument(before_pass=observe)
    with passes.PassContext([instrument], sync_strategy=passes.AutoSyncStrategy.BUFID):
        ir.compile(
            VectorCopy,
            backend_type=BackendType.Ascend950,
            output_dir=str(tmp_path),
            dump_passes=dump,
            profiling=profiling,
        )
    assert observed and set(observed) == {passes.AutoSyncStrategy.BUFID}
    assert commands and all(flags[0] == "--enable-bufid_sync" for flags in commands)
    for pto_path in (tmp_path / "ptoas").glob("*.pto"):
        flags = read_sync_metadata(pto_path, ["--enable-insert-sync"])
        assert flags == commands[0]
        assert json.loads(pto_path.with_suffix(".json").read_text())["sync_strategy"] == "bufid"


def test_direct_backend_codegen_inherits_context_policy(tmp_path, monkeypatch):
    seen = []

    def run(pto_path, output_path, ptoas_flags):
        seen.append(ptoas_flags)
        Path(output_path).write_text("// generated")

    monkeypatch.setattr(pto_backend, "_run_ptoas", run)
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
        pipeline = _run_pass_pipeline(VectorCopy, operation="compile", backend_type=BackendType.Ascend950)
        pto_backend.generate(pipeline.transformed_program, str(tmp_path))
    assert seen and all(flags[0] == "--enable-bufid_sync" for flags in seen)


@pytest.mark.parametrize(
    ("autosync", "strategy", "owner"),
    [
        (True, passes.AutoSyncStrategy.EVENT, "pypto"),
        (False, passes.AutoSyncStrategy.EVENT, "ptoas"),
        (True, passes.AutoSyncStrategy.BUFID, "ptoas"),
    ],
)
def test_a5_copy_owner_and_replay(tmp_path, monkeypatch, autosync, strategy, owner):
    if pto_backend._find_ptoas_binary() is None:
        pytest.skip("PTOAS is not installed")
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)
    monkeypatch.setenv("PYPTO_CODEGEN_MAX_WORKERS", "1")

    @pl.jit
    def copy(x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP):
            tile = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            pl.store(tile, [0, 0], out)
        return out

    config = RunConfig(backend_type=BackendType.Ascend950, codegen_only=True, cache_config=CacheConfig())
    with passes.PassContext(
        [], sync_strategy=strategy, enable_buffer_ir=True, enable_pypto_autosync=autosync
    ):
        compiled = copy.compile(config=config)
        assert copy.compile(config=config) is compiled
    # Exercise the public replayer on an independent copy of the cached artifact.
    root = tmp_path / "replay"
    shutil.copytree(compiled.output_dir, root)
    (pto,) = (root / "ptoas").glob("*.pto")
    receipt = json.loads(pto.with_suffix(".receipt.json").read_text())
    (domain,) = receipt["domains"]
    assert domain["owner"] == owner
    assert receipt["requested_strategy"] == strategy.name.lower()
    assert ("--enable-insert-sync=false" in receipt["effective_flags"]) == (owner == "pypto")
    cpp = pto.with_suffix(".cpp")
    native = cpp.read_bytes()
    if owner == "pypto":
        manifest = json.loads(pto.with_suffix(".sync.json").read_text())
        assert manifest["owned"] and manifest["helpers"] == []
        (route,) = json.loads((root / "report" / "autosync.json").read_text())["kernels"]
        assert route["function"] == domain["function"]
        assert route["autosync_access_precision"] == "exact_local_demands"
        assert route["autosync_analysis_policy"] == "exact geometry"
        body = native.decode().split(f"void {domain['function']}(", 1)[1]
        # Check the original load/store data dependence and the literal consuming event.
        steps = re.findall(
            r"\b(TLOAD|TSTORE)\(|(set_flag|wait_flag)\(PIPE_MTE2, PIPE_MTE3, (EVENT_ID\d+)\)", body
        )
        assert "--pto-backend=emitc" in receipt["effective_flags"]
        assert re.findall(r"\b(set_flag|wait_flag|pipe_barrier)\(", body) == [
            "set_flag",
            "wait_flag",
            "pipe_barrier",
        ]
        assert body.index("pipe_barrier(PIPE_ALL)") > body.index("TSTORE(")
        assert len(steps) == 4
        assert steps == [
            ("TLOAD", "", ""),
            ("", "set_flag", steps[1][2]),
            ("", "wait_flag", steps[1][2]),
            ("TSTORE", "", ""),
        ]
    cpp.unlink()
    assert pto_rebuild.rebuild_kernel_cpp_from_pto(root)
    assert cpp.read_bytes() == native
    replay = json.loads(pto.with_suffix(".replay.json").read_text())
    assert replay["effective_flags"] == receipt["effective_flags"]
    if owner == "pypto":
        original = pto.read_bytes()
        pto.write_bytes(original + b"// edited\n")
        with pytest.raises(ValueError, match="edited"):
            pto_rebuild.rebuild_kernel_cpp_from_pto(root)
        pto.write_bytes(original)
        sidecar = pto.with_suffix(".sync.json")
        previous = sidecar.read_text()
        for key, value in (
            ("helpers", ["unqualified_helper"]),
            ("compile_flags", ["--enable-insert-sync=false", "--pto-level=level3", "--pto-arch=a2"]),
        ):
            altered = json.loads(previous)
            altered[key] = value
            sidecar.write_text(json.dumps(altered))
            with pytest.raises(ValueError):
                pto_rebuild.rebuild_kernel_cpp_from_pto(root)
        sidecar.write_text(previous)


def test_a5_dma_ownership_is_local_to_each_standalone_unit(tmp_path):
    if pto_backend._find_ptoas_binary() is None:
        pytest.skip("PTOAS is not installed")

    @pl.program
    class Transfers:
        @pl.function(type=pl.FunctionType.AIV)
        def copy(self, src: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
            tile = pl.tile.load(src, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            pl.tile.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def guarded(
            self,
            src: pl.Tensor[[32, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            take: pl.Scalar[pl.INDEX],
        ):
            if take > 0:
                tile = pl.tile.load(src, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
                pl.tile.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def repeated(
            self,
            src: pl.Tensor[[32, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            trips: pl.Scalar[pl.INDEX],
        ):
            for _ in pl.range(trips):
                tile = pl.tile.load(src, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
                pl.tile.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def reload(self, src: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
            first = pl.tile.load(src, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
            pl.tile.store(first, [0, 0], out)
            second = pl.tile.load(src, [16, 0], [16, 32], target_memory=pl.Mem.Vec)
            pl.tile.store(second, [16, 0], out)

        @pl.function(type=pl.FunctionType.AIV)
        def odd_pitch(self, src: pl.Tensor[[32, 33], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
            tile = pl.tile.load(src, [0, 1], [32, 32], target_memory=pl.Mem.Vec)
            pl.tile.store(tile, [0, 0], out)

    with passes.PassContext([], enable_buffer_ir=True, enable_pypto_autosync=True):
        ir.compile(Transfers, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, dump_passes=False)
    reports = json.loads((tmp_path / "report" / "autosync.json").read_text())
    rows = {row["function"]: row for row in reports["kernels"]}
    for name in ("guarded", "repeated", "reload", "odd_pitch", "copy"):
        receipt = json.loads((tmp_path / "ptoas" / f"{name}.receipt.json").read_text())
        (domain,) = receipt["domains"]
        if name == "copy":
            assert domain["owner"] == "pypto"
            assert "--enable-insert-sync=false" in receipt["effective_flags"]
        else:
            assert domain["owner"] == "ptoas"
            assert "--enable-insert-sync" in receipt["effective_flags"]
            if name == "odd_pitch":
                assert rows[name]["reason"]
            else:
                assert "a5_dma_control_or_gm_visibility" in rows[name]["reason"]


@pytest.mark.parametrize("strategy", list(passes.AutoSyncStrategy.__members__.values()))
def test_a5_policy_with_real_ptoas(tmp_path, strategy):
    """Exercise DSL lowering, PTO emission and the real compiler when available."""
    if pto_backend._find_ptoas_binary() is None:
        pytest.skip("PTOAS is not installed")
    with passes.PassContext([], sync_strategy=strategy):
        ir.compile(
            VectorCopy,
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            output_dir=str(tmp_path),
            dump_passes=False,
        )
    pto_paths = list((tmp_path / "ptoas").glob("*.pto"))
    assert pto_paths
    original_cpp = {}
    for pto_path in pto_paths:
        cpp = pto_path.with_suffix(".cpp")
        original_cpp[cpp] = cpp.read_bytes()
        assert original_cpp[cpp]
        os.utime(cpp, (1, 1))
        metadata = json.loads(pto_path.with_suffix(".json").read_text())
        assert metadata["sync_strategy"] == strategy.name.lower()

    # Force a real rebuild through the public splicing entry point. The process
    # is outside the compilation context, so it must recover the original policy.
    assert pto_rebuild.rebuild_kernel_cpp_from_pto(tmp_path)
    for cpp, before in original_cpp.items():
        assert cpp.read_bytes() == before


@pytest.mark.parametrize("strategy", list(passes.AutoSyncStrategy.__members__.values()))
@pytest.mark.parametrize("dynamic", [False, True])
def test_policy_preserves_manual_aic_handoff(tmp_path, dynamic, strategy):
    if pto_backend._find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")

    @pl.program
    class ManualHandoff:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(
            self,
            weights: pl.Tensor[[32, 32], pl.FP16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            slot: pl.Scalar[pl.INDEX],
        ):
            tile = pl.tile.load(weights, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            lhs = pl.tile.move(tile, target_memory=pl.Mem.Left)
            rhs = pl.tile.move(tile, target_memory=pl.Mem.Right)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
            if dynamic:
                token = slot
            else:
                token = 14
            pl.system.get_buf(token, pipe=pl.PipeType.M)
            product = pl.tile.matmul(lhs, rhs)
            pl.system.rls_buf(token, pipe=pl.PipeType.M)
            pl.system.get_buf(token, pipe=pl.PipeType.FIX)
            pl.tile.store(product, [0, 0], out)
            pl.system.rls_buf(token, pipe=pl.PipeType.FIX)

    # A dynamic ID may have the same runtime value as the allocator's ID 0.
    # The compiler must emit exactly the author's two handoffs in either case.
    with passes.PassContext([], sync_strategy=strategy, enable_buffer_ir=True, enable_pypto_autosync=True):
        ir.compile(
            ManualHandoff, backend_type=BackendType.Ascend950, dump_passes=False, output_dir=str(tmp_path)
        )
    (compiled_unit,) = (tmp_path / "ptoas").glob("*.cpp")
    receipt = json.loads(compiled_unit.with_suffix(".receipt.json").read_text())
    assert all(row["owner"] != "pypto" for row in receipt["domains"])
    cpp = compiled_unit.read_text()
    calls = re.findall(r"(get_buf|rls_buf)\((PIPE_\w+), (\w+), 0\)", cpp)
    assert [(op, pipe) for op, pipe, _ in calls] == [
        ("get_buf", "PIPE_M"),
        ("rls_buf", "PIPE_M"),
        ("get_buf", "PIPE_FIX"),
        ("rls_buf", "PIPE_FIX"),
    ]
    assert len({token for _, _, token in calls}) == 1
    if dynamic:
        assert not calls[0][2].isdigit()
    else:
        assert calls[0][2] == "14"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("grouped", [False, True])
def test_grouped_and_single_unit_persist_the_same_policy(tmp_path, monkeypatch, ascend_backend, grouped):
    monkeypatch.setattr(pto_backend, "_generate_kernel_wrapper", lambda *args, **kwargs: "wrapped")
    monkeypatch.setattr(pto_backend, "_get_kernel_output_path", lambda f, _: f"kernels/{f.name}.cpp")
    monkeypatch.setattr(pto_backend, "_uses_spmd_block_ops", lambda _: False)
    seen = []

    def run(pto_path, output_path, ptoas_flags):
        seen.append(ptoas_flags)
        Path(output_path).write_text("generated")

    monkeypatch.setattr(pto_backend, "_run_ptoas", run)
    files = {}
    span = ir.Span.unknown()
    funcs = [ir.Function(name, [], [], ir.SeqStmts([], span), span) for name in ("first", "second")]
    if grouped:
        pto_backend._emit_group_output(
            files,
            "group",
            funcs,
            "module {}",
            str(tmp_path),
            False,
            sync_strategy=passes.AutoSyncStrategy.BUFID,
        )
        unit = "group"
    else:
        pto_backend._emit_single_function_output(
            files,
            funcs[0],
            "module {}",
            str(tmp_path),
            False,
            sync_strategy=passes.AutoSyncStrategy.BUFID,
        )
        unit = "first"
    assert seen == [["--enable-bufid_sync", "--pto-level=level3", "--pto-arch", "a5"]]
    assert read_sync_metadata(tmp_path / "ptoas" / f"{unit}.pto", []) == seen[0]


@pytest.mark.parametrize("workers", [1, 2])
def test_parallel_ptoas_workers_receive_policy_without_context(tmp_path, monkeypatch, workers):
    seen = []
    monkeypatch.setattr(pto_backend, "_get_max_workers", lambda: workers)

    def emit(unit, output_dir, skip, memory_planner, dump_ptoas_passes, sync_strategy):
        seen.append(sync_strategy)
        return pto_backend._EmitResult(
            name=unit.name, files={}, ptoas_record=StageRecord(name="ptoas", start=0.0, end=1.0)
        )

    monkeypatch.setattr(pto_backend, "_emit_unit", emit)
    units: Any = [
        SimpleNamespace(name=name, stage_record=StageRecord(name=name, start=0.0)) for name in ["a", "b"]
    ]
    pto_backend._run_ptoas_phase(
        units, str(tmp_path), False, None, {}, [], sync_strategy=passes.AutoSyncStrategy.BUFID
    )
    assert seen == [passes.AutoSyncStrategy.BUFID, passes.AutoSyncStrategy.BUFID]


@pytest.mark.parametrize("layout", ["", "next_levels/rank0"])
def test_replay_runs_with_persisted_flags(tmp_path, monkeypatch, layout):
    pto_path = tmp_path / layout / "ptoas" / "unit.pto"
    pto_path.parent.mkdir(parents=True)
    pto_path.write_text("module {}")
    flags = ["--enable-bufid_sync", "--pto-level=level3", "--pto-arch", "a5"]
    write_sync_metadata(pto_path, passes.AutoSyncStrategy.BUFID, flags)
    captured = []
    monkeypatch.setattr(pto_rebuild, "_check_ptoas_version", lambda _: None)

    def run(cmd, **kwargs):
        captured.append(cmd)
        assert kwargs["timeout"] == 60
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pto_rebuild.subprocess, "run", run)
    pto_rebuild._run_ptoas("ptoas", pto_path, pto_path.with_suffix(".cpp"))
    assert captured == [["ptoas", str(pto_path), "-o", str(pto_path.with_suffix(".cpp")), *flags]]


@pytest.mark.parametrize("corrupt", [False, True])
def test_metadata_is_validated_and_invalidates_replay_stamp(tmp_path, monkeypatch, corrupt):
    pto = tmp_path / "ptoas" / "unit.pto"
    pto.parent.mkdir()
    pto.write_text("module {}")
    cpp = pto.with_suffix(".cpp")
    cpp.write_text("old cpp")
    flags = ["--enable-bufid_sync", "--pto-level=level2", "--pto-arch", "a5"]
    write_sync_metadata(pto, passes.AutoSyncStrategy.BUFID, flags)
    if corrupt:
        pto.with_suffix(".json").write_text('{"sync_strategy":"invalid"}')
    os.utime(pto, (1, 1))
    os.utime(cpp, (2, 2))
    os.utime(pto.with_suffix(".json"), (3, 3))
    calls = []

    def run(binary, pto_path, out_cpp):
        calls.append(pto_path)
        out_cpp.write_text("// new body")

    monkeypatch.setattr(pto_rebuild, "_run_ptoas", run)
    if corrupt:
        with pytest.raises(ValueError, match="Invalid PTOAS compile metadata"):
            pto_rebuild._rebuild_one_dir(tmp_path, tmp_path, "ptoas")
        assert not calls
    else:
        pto_rebuild._rebuild_one_dir(tmp_path, tmp_path, "ptoas")
        assert calls == [pto]


@pytest.mark.parametrize("metadata", [None, {}, {"sync_strategy": "event"}])
def test_legacy_metadata_defaults_to_event(tmp_path, metadata):
    path = tmp_path / "unit.pto"
    if metadata is not None:
        path.with_suffix(".json").write_text(json.dumps(metadata))
    legacy = ["--enable-insert-sync", "--pto-level=level2"]
    assert read_sync_metadata(path, legacy) == legacy


@pytest.mark.parametrize(
    "metadata",
    [
        "{",
        "null",
        "[]",
        '{"sync_strategy": null}',
        '{"sync_strategy": "unified"}',
        '{"sync_strategy": "bufid"}',
        '{"ptoas_flags": "bad"}',
        '{"sync_strategy": "event", "ptoas_flags": ["--enable-bufid_sync"]}',
    ],
)
def test_corrupt_metadata_never_silently_uses_event(tmp_path, metadata):
    path = tmp_path / "unit.pto"
    path.with_suffix(".json").write_text(metadata)
    with pytest.raises(ValueError, match="Invalid PTOAS compile metadata"):
        read_sync_metadata(path, ["--enable-insert-sync", "--pto-level=level2"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
