# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SWEEP = runpy.run_path(str(Path(__file__).resolve().parents[2] / "benchmarks/matmul_layout_sweep.py"))


def test_calibration_recovers_port_effects_and_excludes_holdout(tmp_path, capsys):
    mhz = 1000
    scales = (0.02, -0.01, 0.04)
    holdout = "192x512x64"
    plans, samples = [], []
    for shape in ["64x64x64", "64x256x128", holdout]:
        m, n, k = SWEEP["dimensions"](shape)
        for layouts in SWEEP["LAYOUTS"]:
            key = shape + "_".join(layouts)
            sizes = (2 * m * k / 1024, 2 * k * n / 1024, 4 * m * n / 1024)
            prediction = 200 + sum(sz for layout, sz in zip(layouts, sizes, strict=True) if layout == "ND")
            residual = sum(
                sz * slope for sz, slope, layout in zip(sizes, scales, layouts, strict=True) if layout == "NZ"
            )
            if shape == holdout and layouts == ("NZ", "NZ", "NZ"):
                residual += 7  # An interaction the training model cannot explain.
            plans.append(
                dict(
                    key=key,
                    shape=shape,
                    layouts=layouts,
                    total_cycles=prediction,
                    tile=[16, 16, 16],
                    stationarity="C",
                    dbC=False,
                    holds_a=True,
                    digest=key,
                )
            )
            for block in range(2):
                samples.append(
                    dict(
                        key=key,
                        block=block,
                        device=0,
                        blocks=2,
                        seed=101,
                        warmup=10,
                        digest=key,
                        device_us=[100 + block + prediction / mhz + residual],
                    )
                )
    (tmp_path / "plans.json").write_text(json.dumps(plans))
    log = tmp_path / "samples.jsonl"
    log.write_text("\n".join(map(json.dumps, samples)))
    args = SimpleNamespace(directory=tmp_path, holdout=holdout, mhz=mhz)
    SWEEP["fit"](args)
    report = json.loads(capsys.readouterr().out)
    assert list(report["nz_residual_us_per_kib"].values()) == pytest.approx(scales)
    for row in report["comparisons"]:
        expected_error = 7 if row["layouts"] == ["NZ", "NZ", "NZ"] else 0
        assert row["observed_delta_us"] - row["fitted_delta_us"] == pytest.approx(expected_error)
    log.write_text("\n".join(map(json.dumps, samples[:-1])))
    with pytest.raises(ValueError, match="Missing matched blocks"):
        SWEEP["fit"](args)


def test_device_runner_pairs_and_checks_packed_buffers(tmp_path, monkeypatch):
    rows = []
    for layouts in SWEEP["LAYOUTS"]:
        key = "_".join(layouts)
        path = tmp_path / key
        path.mkdir()
        for file in ("compiled_meta.json", "kernel_config.py"):
            (path / file).write_text(key)
        rows.append(dict(key=key, shape="32x32x16", layouts=layouts, digest=SWEEP["artifact_digest"](path)))
    (tmp_path / "plans.json").write_text(json.dumps(rows))

    # Index the physical buffers directly so the round-trip exercises the
    # runner's packing and decoding against an independent layout oracle.
    def offsets(tensor, layout):
        m, n = tensor.shape
        r, c = torch.meshgrid(torch.arange(m), torch.arange(n), indexing="ij")
        if layout == "ND":
            return r * n + c
        c0 = 32 // tensor.element_size()
        return (((c // c0) * (m // 16) + r // 16) * 16 + r % 16) * c0 + c % c0

    def fake_benchmark(artifact, args, *, platform, device_id, rounds, warmup):
        assert (platform, device_id, warmup) == ("a2a3", 2, 3)
        la, lb, lc = artifact
        a, b, out = args
        assert out.isnan().all()
        logical = a.flatten()[offsets(a, la)].float() @ b.flatten()[offsets(b, lb)].float()
        out.flatten()[offsets(out, lc)] = logical
        return SimpleNamespace(device_wall_us=[5.0] * rounds)

    measure = SWEEP["measure"]
    monkeypatch.setattr(SWEEP["ir"].CompiledProgram, "from_dir", lambda path, platform: path.name.split("_"))
    monkeypatch.setitem(measure.__globals__, "benchmark", fake_benchmark)
    measure(SimpleNamespace(directory=tmp_path, device=2, seed=101, warmup=3, rounds=4, blocks=2))
    receipts = [json.loads(line) for line in (tmp_path / "samples.jsonl").read_text().splitlines()]
    keys = [r["key"] for r in receipts]
    assert len(receipts) == 16 and keys[:8] == list(reversed(keys[8:]))
    assert all(len(r["device_us"]) == 4 for r in receipts)
