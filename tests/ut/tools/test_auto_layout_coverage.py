# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Check the CSV contract between the AutoLayout probe and the collector."""

import runpy
from pathlib import Path

import pytest
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

from tests.auto_layout_cases import maximum_matmul, pipeline, probe_path

COLLECTOR = Path(__file__).resolve().parents[2] / "benchmarks" / "auto_layout_coverage.py"
_collector = runpy.run_path(str(COLLECTOR))
_read_inventory = _collector["_inventory"]
_parse_records = _collector["parse_records"]
_HEADER = "op,category,access,disposition\n"


def test_inventory_preserves_quoted_disposition() -> None:
    rows = _read_inventory(
        _HEADER + 'tile.expand,TileOp,absent,"pending axis, bounds and workspace proof"\n', "Tile audit"
    )
    assert rows == [
        {
            "op": "tile.expand",
            "category": "TileOp",
            "access": "absent",
            "disposition": "pending axis, bounds and workspace proof",
        }
    ]


@pytest.mark.parametrize(
    "row",
    [
        "tile.expand,TileOp,absent,pending axis, bounds and workspace proof",
        "tile.expand,TileOp,absent",
    ],
)
def test_inventory_rejects_invalid_column_counts(row: str) -> None:
    with pytest.raises(ValueError, match="Tile audit produced the wrong number of CSV columns on line 2"):
        _read_inventory(_HEADER + row + "\n", "Tile audit")


def test_capacity_records_keep_limit_scope_and_blocking_site() -> None:
    rows = _parse_records(
        "solve,ok,1,0,9,3,optimal\n"
        "capacity_solve,unknown_lifetime,0,0,9,3,optimal\n"
        "limit,0,Vec,effective,245760,0\n"
        "limit,1,Vec,pinned,245760,\n"
        "limit,1,Mat,inventory,524288,0\n"
        "pinned_domain,1,fixed\n"
        "memory_blocker,probe_selected,0,,scratch,8\n"
        "memory_blocker,declared,1,Vec,c2v_ring,\n"
    )
    assert rows["solve"][0]["numerically_feasible"] == "1"
    assert rows["capacity_solve"][0]["feasible"] == "0"
    assert [row["scope"] for row in rows["limit"]] == ["effective", "pinned", "inventory"]
    assert rows["pinned_domain"] == [{"region": "1", "function": "fixed"}]
    assert [(row["evidence"], row["site"]) for row in rows["memory_blocker"]] == [
        ("scratch", "8"),
        ("c2v_ring", ""),
    ]


def test_configuration_counts_record_choices_separately_from_emission() -> None:
    rows = _parse_records(
        "choice,0,0,1,0,0,9,8192,,0,0\n"
        "choice,0,1,0,1,2,3,8704,,0,0\n"
        "action,0,0,0,pointwise,keep_original,,0,9\n"
        "action,0,1,0,pointwise,configured,,1,3\n"
        "copy,0,0,1,0,1,8192,0\n"
        "copy,0,0,2,0,1,8704,1\n"
    )
    assert _collector["_configuration_counts"](rows) == {
        "configured_operations": 1,
        "selected_configured_operations": 1,
        "bounded_copy_candidates": 1,
    }


def test_pointwise_work_keeps_ordered_inputs_and_unweighted_estimate() -> None:
    rows = _parse_records(
        "pointwise_input,4,1,0,7,fp16,1 x 144,1 x 144,Vec,row_major,none_box,512,0,none\n"
        "pointwise_input,4,1,1,3,fp16,32 x 144,32 x 144,Vec,row_major,none_box,512,0,none\n"
        "pointwise_output,4,1,0,5,fp16,32 x 144,32 x 144,Vec,col_major,row_major,512,0,row_plus_one\n"
        "pointwise_work,4,1,configured,64,1,2,32,1,0,33,64,0,0,64,1,0,0,0,3\n"
        "action,4,1,0,pointwise,configured,,1,1052\n"
        "action_estimate,4,1,0,0,263\n"
    )
    assert [(operand["slot"], operand["shape"]) for operand in rows["pointwise_input"]] == [
        ("0", "1 x 144"),
        ("1", "32 x 144"),
    ]
    assert rows["pointwise_output"][0]["compact"] == "row_plus_one"
    assert rows["pointwise_work"][0]["gathers"] == "33"
    assert rows["pointwise_work"][0]["block_stores"] == "64"
    assert rows["pointwise_work"][0]["block_loads"] == "3"
    assert rows["action"][0]["modeled_cycles"] == "1052"
    assert rows["action_estimate"][0]["recurring_cycles"] == "263"


def test_work_capture_preserves_missing_zero_scatter_and_ordered_slots() -> None:
    rows = _parse_records(
        "work_action,snapshot,action/2/0/0,2,0,0\n"
        "work_description,snapshot,action/2/0/0,zero\n"
        "work_price,snapshot,action/2/0/0,0,0,4,4,0\n"
        "work_conversion,snapshot,retained/1/0/1/2/0,1,2,0,0,1,2,1,0,identity\n"
        "work_description,snapshot,retained/1/0/1/2/0,unavailable\n"
        "work_price,snapshot,retained/1/0/1/2/0,,,4,4,\n"
        "work_vector,snapshot,action/5/0/0,main,32,0,2,32,0,0,0,0,32,96,0,0,0,32,0,0,0\n"
        "work_issue,snapshot,action/5/0/0,main,0,0,read,contiguous,2,128,128,0,2,32\n"
        "work_issue,snapshot,action/5/0/0,main,1,1,read,contiguous,2,128,128,0,2,32\n"
        "work_issue,snapshot,action/5/0/0,main,2,,write,scatter,2,128,32,0,64,32\n"
    )
    assert [row["mode"] for row in rows["work_description"]] == ["zero", "unavailable"]
    assert [row["weighted_cycles"] for row in rows["work_price"]] == ["0", ""]
    assert rows["work_conversion"][0]["identity"] == "identity"
    assert rows["work_vector"][0]["scatters"] == "32"
    assert [(row["group"], row["slot"], row["active_lanes"]) for row in rows["work_issue"]] == [
        ("0", "0", "128"),
        ("1", "1", "128"),
        ("2", "", "32"),
    ]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("profile", ["default", "vector.arithmetic=1e-8,vector.block_load=0.375"])
def test_replay_profiles_checks_assignments_and_emission(
    ascend_backend: BackendType, tmp_path: Path, profile: str
) -> None:
    with passes.PassContext([], enable_buffer_ir=False):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(maximum_matmul(16, dtype="FP32"))
        source = tmp_path / "snapshot.msgpack"
        ir.serialize_to_file(snapshot, str(source))
    report = _collector["replay_profiles"](probe_path(), source, tmp_path / "replay", profile)
    assert report["exhaustive"]
    assert report["production_emission"]["status"] == "emitted"
    feasible = [row for row in report["comparisons"] if row["reference"]["status"] == "feasible"]
    assert len(feasible) > 1
    for row in feasible:
        assert row["reference"]["emission"] == row["candidate"]["emission"]
        assert row["reference"]["capacity"] == row["candidate"]["capacity"]
    if profile != "default":
        assert any(row["reference"]["cycles"] != row["candidate"]["cycles"] for row in feasible)
        assert any("000000" in row["recurring_cycles"] for row in report["candidate_ledger"]["work_price"])

    materialize = _collector["_profile_materialization"]
    missing, _ = materialize(
        probe_path(),
        source,
        "PyPTO",
        "tile",
        tmp_path / "missing.msgpack",
        "vector.block_load=none",
        "solver",
    )
    assert len(missing["binding_identity"]) < len(report["reference_ledger"]["binding_identity"])
    with pytest.raises(ValueError, match="Invalid A5 rate"):
        materialize(
            probe_path(), source, "PyPTO", "tile", tmp_path / "bad.msgpack", "vector.block_load=-1", "solver"
        )


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_replay_emits_independent_groups_separately(ascend_backend: BackendType, tmp_path: Path) -> None:
    maximum, minimum = (
        maximum_matmul(16, dtype="FP32", operation=operation)["kernel"]
        for operation in ("maximum", "minimum")
    )
    assert maximum is not None and minimum is not None
    second = ir.Function(
        "other_kernel",
        list(zip(minimum.params, minimum.param_directions, strict=True)),
        minimum.return_types,
        minimum.body,
        minimum.span,
        minimum.func_type,
    )
    program = ir.Program([maximum, second], "TwoGroups", maximum.span)
    with passes.PassContext([], enable_buffer_ir=True):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(program)
        source = tmp_path / "two_groups.msgpack"
        ir.serialize_to_file(snapshot, str(source))
    result = _collector["replay_profiles"](
        probe_path(), source, tmp_path / "replay", "vector.load=0.125", mode="buffer", exhaustive_limit=0
    )
    assert not result["exhaustive"]
    assert result["production_matches_reference_winner"]
    peaks = result["production_emission"]["vec_peaks"]
    assert len(peaks) == 2
    assert all(len(group["entries"]) == 2 and group["vec_bytes"] > 0 for group in peaks)


def test_invariant_site_preserves_evidence_without_a_priced_offer() -> None:
    def site(site_id: int, offered: int, priced: int, choices: int) -> str:
        return (
            f"site,{site_id},0,entry,InCore,tile.move,,,1,,0,1,1,0,1,transfer,,1,"
            f"1,supported,,borrowed,,,0,{offered},{priced},{choices},0\n"
        )

    rows = _parse_records(
        site(1, 0, 0, 0)
        + site(2, 2, 2, 2)
        + site(3, 1, 1, 1)
        + site(4, 1, 0, 0)
        + "diagnostic,4,price,,,,,,,\n"
    )
    assert rows["site"][0]["ordinary_binding"] == "borrowed"
    assert rows["site"][0]["scratch_unknown"] == "0"
    counts = _collector["_site_counts"](rows)
    assert counts["fixed_no_offers"] == 1
    assert counts["selectable"] == 1
    assert counts["single_ordinary_offer"] == 1
    assert counts["fixed_missing_price"] == 1
    assert counts["recognized_access"] == 4 and counts["priced_choices"] == 3


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_coverage_emission_requires_production_lowering(ascend_backend: BackendType, tmp_path: Path) -> None:
    cpp_dir = probe_path().parent
    with passes.PassContext([], enable_buffer_ir=False):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        boundary = manager.pass_names.index("AutoLayout")
        snapshot = pipeline(manager.passes[:boundary]).run(maximum_matmul(32))
        ir.serialize_to_file(snapshot, str(tmp_path / "input.msgpack"))
    manifest = tmp_path / "cases.csv"
    manifest.write_text("case_id,target,path,mode\nproduct,Ascend950,input.msgpack,tile\n", encoding="utf-8")
    diagnostic = _collector["collect"](manifest, cpp_dir)
    assert not diagnostic["emission_observed"]
    assert diagnostic["programs"][0]["emission"]["status"] == "unobserved"
    report = _collector["collect"](manifest, cpp_dir, emit=True)
    assert report["emission_observed"] and report["programs"][0]["emission"]["status"] == "emitted"
    assert report["site_counts_by_target"]["Ascend950"]["fixed_readable_results"] > 0
    assert report["programs"][0]["records"] == diagnostic["programs"][0]["records"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
