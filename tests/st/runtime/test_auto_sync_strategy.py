# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 device goldens for automatic synchronization and buffer reuse."""

import json
from dataclasses import replace
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from harness import st
from pypto import passes
from pypto.backend import BackendType
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig

_STRATEGIES = (passes.AutoSyncStrategy.EVENT, passes.AutoSyncStrategy.BUFID)
_PLANNERS = (passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.PTOAS)


@pl.jit
def tagged_reuse(
    a: pl.Tensor[[256, 32], pl.FP32],
    out: pl.Out[pl.Tensor[[256, 32], pl.FP32]],
) -> pl.Tensor[[256, 32], pl.FP32]:
    with pl.at(level=pl.Level.CORE_GROUP):
        for row in pl.range(0, 256, 32):
            x = pl.load(a, [row, 0], [32, 32])
            alias = pl.reshape(x, [16, 64])
            y = pl.add(alias, 1.0)
            result = pl.reshape(y, [32, 32])
            pl.store(result, [row, 0], out)
    return out


@pytest.mark.platforms("a5")
@pytest.mark.stages("compile")
@st.cases(
    *[
        pytest.param(
            st.case(
                tagged_reuse,
                name=f"tagged_reuse_{strategy.name.lower()}_{planner.name.lower()}",
            ),
            marks=pytest.mark.compile(sync_strategy=strategy, memory_planner=planner),
        )
        for strategy in _STRATEGIES
        for planner in _PLANNERS
    ]
)
def test_tagged_loop_reuse_on_a5(case_run: st.CaseRun, test_config: RunConfig) -> None:
    """Eight tile generations and four dispatch tags must never read stale storage."""
    case_run.assert_passed()
    assert case_run.work_dir is not None

    # Both policies can compute this golden correctly. Check the generated kernel
    # so a compiler that silently falls back to EVENT cannot pass the BUFID case.
    ptoas_dir = case_run.work_dir / "ptoas"
    cpp_paths = sorted(ptoas_dir.resolve().glob("*.cpp")) if ptoas_dir.exists() else []
    if test_config.codegen_only and not cpp_paths:
        return
    emitted = "\n".join(path.read_text() for path in cpp_paths)
    assert emitted
    uses_bufid = case_run.case.name.startswith("tagged_reuse_bufid_")
    assert ("get_buf(" in emitted) == uses_bufid
    assert ("rls_buf(" in emitted) == uses_bufid
    if test_config.codegen_only:
        return

    compiled = case_run.compiled
    with ChipWorker(config=test_config, runtime=compiled.runtime_name):
        for tag in range(4):
            # Distinct, exactly representable integers label every tile and dispatch.
            a = torch.arange(256 * 32, dtype=torch.float32).reshape(256, 32) + tag * 65536
            out = torch.full_like(a, -777.0)
            expected = a + 1.0
            compiled(a, out, config=test_config)
            torch.testing.assert_close(
                out,
                expected,
                rtol=0,
                atol=0,
                msg=f"stale tile data: case={case_run.case.name}, dispatch={tag}",
            )


@pl.jit
def local_copy(
    a: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]
) -> pl.Tensor[[32, 32], pl.FP32]:
    with pl.at(level=pl.Level.CORE_GROUP):
        tile = pl.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
        pl.store(tile, [0, 0], out)
    return out


@pytest.mark.platforms("a5")
def test_pypto_owned_dma_copy_on_a5(test_config, tmp_path):
    """Execute the same standalone AIV artifact whose EVENT ownership was checked."""
    config = replace(
        test_config,
        backend_type=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        save_kernels_dir=str(tmp_path),
        sync_strategy=None,
        memory_planner=None,
    )
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        enable_pypto_autosync=True,
        sync_strategy=passes.AutoSyncStrategy.EVENT,
        memory_planner=passes.MemoryPlanner.PYPTO,
    ):
        compiled = local_copy.compile(config=config)
    (pto,) = (Path(compiled.output_dir) / "ptoas").glob("*.pto")
    receipt = json.loads(pto.with_suffix(".receipt.json").read_text())
    assert [row["owner"] for row in receipt["domains"]] == ["pypto"]
    assert "--enable-insert-sync=false" in receipt["effective_flags"]
    if config.codegen_only:
        return

    for tag in range(4):
        a = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32) + tag * 65536
        out = torch.full_like(a, -777)
        compiled(a, out, config=config)
        torch.testing.assert_close(out, a, rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
