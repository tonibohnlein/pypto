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


def test_sample_schedule_catalog_includes_winner_and_supported_regimes():
    catalog = [
        (16, 16, 16, 0, 0, 110),
        (16, 32, 32, 0, 0, 90),
        (32, 16, 32, 1, 0, 70),
        (32, 16, 32, 1, 1, 65),
        (16, 32, 32, 2, 0, 80),
        (32, 32, 32, 0, 0, 100),
    ]
    sample = SWEEP["sample_indices"]
    assert sample(catalog, 3, 0, 32) == list(range(6))
    assert sample(catalog, 3, 1, 32) == [3]
    assert set(sample(catalog, 3, 5, 32)) == set(range(5))


def test_forced_schedule_ranking_uses_within_block_ratios(tmp_path, capsys):
    plans, receipts = [], []
    for key, cost, times, auto in (
        ("ordinary", 100, (10, 100), True),
        ("forced", 110, (8, 80), False),
        ("clone", 100, (6, 65), False),
    ):
        plans.append(
            dict(
                key=key,
                shape="32x32x32",
                layouts=["ND"] * 3,
                planner="PYPTO",
                automatic=auto,
                requested=3,
                catalog_size=5,
                codegen_failures=0,
                tile=[16] * 3,
                stationarity="C",
                dbC=False,
                total_cycles=cost,
                local_cycles=cost,
                digest=key,
                pto_sha256="distinct" if key == "forced" else "same",
            )
        )
        receipts.extend(
            dict(key=key, digest=key, blocks=2, block=i, warmup=1, seed=101, device=0, device_us=[t])
            for i, t in enumerate(times)
        )
    (tmp_path / "plans.json").write_text(json.dumps(plans))
    (tmp_path / "samples.jsonl").write_text("\n".join(map(json.dumps, receipts)))
    SWEEP["rank"](SimpleNamespace(directory=tmp_path))
    (result,) = json.loads(capsys.readouterr().out)
    assert result["automatic"] == "ordinary" and result["measured_fastest"] == "forced"
    assert result["observed_regret"] == pytest.approx(1.25)
    assert result["distinct_pto"] == 2
    assert result["pairwise_blocks"]["reversed"] == 1
    assert sum(result["pairwise_blocks"].values()) == 1
    assert result["identical_pto_controls"] == [
        {"key": "clone", "representative": "ordinary", "paired_ratios": [0.6, 0.65]}
    ]


def test_schedule_request_outside_native_catalog_rejected(tmp_path):
    source = SWEEP["source"]("32x32x32", ("ND",) * 3, schedule_index=10000)
    ir = SWEEP["ir"]
    with pytest.raises(ValueError, match="outside catalog"):
        ir.compile(
            SWEEP["pl"].parse(source),
            output_dir=str(tmp_path),
            strategy=ir.OptimizationStrategy.JointAutoLayout,
            backend_type=SWEEP["BackendType"].Ascend910,
            skip_ptoas=True,
        )


def test_catalog_winner_matches_ordinary_and_replay_changes_split_k(tmp_path):
    ir = SWEEP["ir"]
    layouts = ("ND", "NZ", "ND")
    shape = "32x32x32"

    def compile_hint(label, index):
        path = tmp_path / label
        ir.compile(
            SWEEP["pl"].parse(SWEEP["source"](shape, layouts, index)),
            output_dir=str(path),
            strategy=ir.OptimizationStrategy.JointAutoLayout,
            backend_type=SWEEP["BackendType"].Ascend910,
            skip_ptoas=True,
            dump_passes=ir.PassDumpLevel.EXPLICIT,
        )
        hints = (path / "report/perf_hints.log").read_text()
        (match,) = SWEEP["HINT"].findall(hints)
        return match, hints

    ordinary, _ = compile_hint("ordinary", None)
    automatic, hints = compile_hint("catalog", -1)
    assert automatic == ordinary
    candidates = SWEEP["read_catalog"](hints)
    index = next(i for i, c in enumerate(candidates) if c[2] < 32)
    forced, _ = compile_hint("forced", index)
    assert tuple(int(forced[i]) for i in (1, 2, 3, 9, 10, 4)) == candidates[index]
    assert forced != automatic
    row = dict(
        key="forced",
        shape=shape,
        tile=list(candidates[index][:3]),
        dbC=False,
        stationarity="C",
        holds_a=bool(int(forced[11])),
    )
    SWEEP["verify_loop_schedule"](tmp_path / "forced", row)


def test_failed_assembly_keeps_receipt_and_remaining_schedule(tmp_path, monkeypatch):
    action = SWEEP["schedule_plan"]

    def compile_trial(directory, key, shape, layouts, planner, index):
        if index == 1:
            raise SWEEP["PartialCodegenError"]("PTOAS timeout", {})
        cycles = 20 if index == -1 else 30
        tile = [32, 32, 32] if index == -1 else [16, 32, 32]
        row = dict(key=key, tile=tile, stationarity="C", dbC=False, local_cycles=cycles)
        return row, "Direct L0 candidates for mm: 32,32,32,0,0,20 32,16,32,0,0,24 16,32,32,0,0,30"

    monkeypatch.setitem(action.__globals__, "compile_plan", compile_trial)
    monkeypatch.setitem(action.__globals__, "verify_loop_schedule", lambda directory, row: None)
    directory = tmp_path / "sweep"
    action(
        SimpleNamespace(
            directory=directory,
            shapes=["32x32x32"],
            layouts=["ND-ND-ND"],
            planner="PYPTO",
            limit=0,
            indices=None,
        )
    )
    catalog = json.loads(next(directory.glob("*_catalog.json")).read_text())
    assert catalog["codegen_failures"] == {"1": "PTOAS timeout"}
    plans = json.loads((directory / "plans.json").read_text())
    assert [p["schedule_index"] for p in plans] == [0, 2]
    assert all(p["codegen_failures"] == 1 and p["requested"] == 3 for p in plans)
