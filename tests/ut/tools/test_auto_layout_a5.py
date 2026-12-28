# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


from typing import Any

import numpy as np
import pytest

from tests.benchmarks import auto_layout_a5 as a5
from tests.benchmarks.auto_layout_a5_bindings import verify_forced


def options(names):
    return {name: {"scores": dict.fromkeys(a5.MODELS, index)} for index, name in enumerate(names)}


def case(alternatives=("plain", "pad"), split="holdout") -> dict[str, Any]:
    return {
        "family": split,
        "split": split,
        "alternatives": options(alternatives),
        "tie_order": list(alternatives),
        "production": alternatives[0],
        "pairs": [list(alternatives[:2])],
        "excluded": None,
    }


@pytest.mark.parametrize("labels", [("plain", "pad"), ("flat", "plain", "pad", "shared", "native")])
def test_schedule_preserves_every_variant_and_reverses_occurrences(labels):
    manifest = {"cases": {"suite/shape": case(labels)}}
    first = a5.schedule(manifest, "suite", 89)["shape"]
    assert first == a5.schedule(manifest, "suite", 89)["shape"]
    assert first != a5.schedule(manifest, "suite", 97)["shape"]
    durations = [10000.0 if index % 5 == 0 else 4.0 for index in range(len(first))]
    occurrences = a5.occurrence_timings(first, list(labels), durations)
    assert occurrences.shape == (12, 2, len(labels), 2)
    assert (occurrences == 4).all()
    first[len(labels) * a5.WARMUPS][1] = 1
    with pytest.raises(ValueError, match="Invalid occurrence"):
        a5.occurrence_timings(first, list(labels), durations)


def test_noise_does_not_promote_unresolved_contrast():
    timings = np.full((12, 2, 2, 2), 100.0)
    timings[:, :, 0, 0] = 88
    timings[:, :, 0, 1] = 116
    run = {"labels": ["plain", "pad"], "occurrences_us": timings}
    results = a5.contrasts(run, [("plain", "pad")], a5.stratified(np.random.default_rng(1234), 500))[1]
    assert results[0]["delta_us"] == pytest.approx(2)
    assert results[0]["resolved"] == 0
    assert results[0]["duplicate_noise_log_p95"] > abs(results[0]["log_ratio"])


def test_artifact_validation_rejects_changed_prebuilt(tmp_path):
    binary = tmp_path / "suite/shape/plain/prebuilt/kernel.bin"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"verified")
    file = str(binary.relative_to(tmp_path))
    definition = {
        "input_artifacts": {},
        "alternatives": {
            "plain": {
                "artifacts": {file: a5.digest(binary)},
                "evidence": {},
                "correctness": [[0, True], [1, True]],
            }
        },
    }
    a5.verify_artifacts(tmp_path, "suite/shape", definition)
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        a5.verify_artifacts(tmp_path, "suite/shape", definition)


def test_read_control_requires_actual_vector_block_load(tmp_path):
    path = tmp_path / "read-FP32-16-80"
    helper = path / "pad/vpto/kernel/body.pto"
    helper.parent.mkdir(parents=True)
    helper.write_text("pto.vmi.vload %arg0[%idx] :")
    reason = a5.read_control_exclusion(path, ["native", "pad"])
    assert reason is not None and "requested blocked vector read" in reason
    helper.write_text("pto.vmi.vload %arg0[%idx], %reg_block_stride :")
    assert a5.read_control_exclusion(path, ["native", "pad"]) is None


def test_calibration_and_paired_heldout_decisions():
    fit = case(split="calibration")
    hold = case()
    for definition in (fit, hold):
        definition["alternatives"]["pad"]["scores"]["active_spacing"] = -1
    cases = {"suite/fit": fit, "suite/hold": hold}
    scales = a5.fit_models(
        cases,
        {
            "suite/fit": [{"pair": ["plain", "pad"], "delta_us": 2}],
            "suite/hold": [{"pair": ["plain", "pad"], "delta_us": -999}],
        },
    )
    assert scales["current"] == 0
    assert scales["active_spacing"] == 2
    timings = np.full((12, 2, 2, 2), 100.0)
    timings[:, :, 0, :] += 2
    run = {"labels": ["plain", "pad"], "occurrences_us": timings}
    runs = dict.fromkeys(cases, run)
    report = a5.analyze({"cases": cases}, runs, runs, scales, draws=100)
    assert report["models"]["active_spacing"]["delta_mae_ci95_us"] == [-2.0, -2.0]
    assert report["models"]["active_spacing"]["delta_loss_ci95_us"] == [-2.0, -2.0]
    assert report["models"]["current"]["resolved_wrong_choices"] == 1
    assert not report["models"]["active_spacing"]["promote"]


def test_related_cases_cannot_leak_across_splits():
    hold = case(split="holdout")
    cal = case(split="calibration")
    hold["family"] = cal["family"]
    with pytest.raises(ValueError, match="related configurations"):
        a5.validate_manifest({"cases": {"suite/cal": cal, "suite/holdout": hold}})


def test_forced_binding_replay_preserves_structural_identity():
    def ledger(chosen, bindings):
        return {
            "binding_identity": [
                {"site": "6", "choice": identifier, "identity": identity}
                for identifier, identity in bindings.items()
            ],
            "choice": [
                {
                    "site": "6",
                    "id": identifier,
                    "declared": "1" if identity == "plain" else "0",
                    "probe_selected": "1" if identity == chosen else "0",
                }
                for identifier, identity in bindings.items()
            ],
            "work_action": [],
            "work_description": [],
            "work_price": [],
        }

    reference = ledger("pad", {"1": "plain", "2": "pad"})
    verify_forced(reference, ledger("plain", {"1": "pad", "2": "plain"}), ("6=1",))
    with pytest.raises(ValueError, match="structural bindings"):
        verify_forced(reference, ledger("pad", {"1": "pad", "2": "plain"}), ("6=1",))


def test_controls_use_solver_backed_ties():
    definition: dict[str, Any] = {
        "production": "auto",
        "alternatives": {
            "plain": {"control_work": {"cycles": 120, "proxy": 20, "full": 0}},
            "auto": {"control_work": {"cycles": 100, "proxy": 0, "full": 0}},
        },
    }
    scores = {"auto": 100.0, "plain": 100.0}
    assert a5.control_choice(definition, scores, "full_issues", 1.0) is None
    definition["zero_penalty_ties"] = {"cycles": 100, "choices": ["plain"]}
    assert a5.control_choice(definition, scores, "full_issues", 1.0) == "plain"


def test_verify_schedule_binds_plan_and_manifest(tmp_path):
    launch = tmp_path / "launch.json"
    a5.write(launch, {"case": [["plain", 0, -1]]})
    launch_hash = a5.digest(launch)
    a5.write(tmp_path / "schedule.json", {"manifest": "known", "launch": launch_hash})
    assert a5.verify_schedule(tmp_path, "known") == launch_hash
    with pytest.raises(ValueError, match="frozen schedule"):
        a5.verify_schedule(tmp_path, "different")
    a5.write(launch, {"case": [["plain", 1, -1]]})
    with pytest.raises(ValueError, match="frozen schedule"):
        a5.verify_schedule(tmp_path, "known")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
