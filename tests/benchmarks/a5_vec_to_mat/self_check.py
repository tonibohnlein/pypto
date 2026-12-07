# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the host-side oracle and ranking with no CANN or hardware."""

import math
import struct
import tarfile
import time
from argparse import Namespace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from compiler_witness import inspect_pto, outputs
from evidence_archive import verify as verify_archive
from evidence_archive import write as write_archive
from oracle import make_buffers
from ranking import assess, freeze, nonnegative_fit, repack_features, score
from sweep import DTYPES, HOLDOUT, TRAIN, Campaign, cases, check_launch, legal, parse_cycles, symbol_body


def check_gate_only() -> None:
    args = Namespace(out=Path("."), gate_only=True, budget_minutes=2, package_minutes=1)
    for failure in (None, "gate", "negative", "fifo_wrap", "timeout"):
        campaign = Campaign(args)
        if failure == "timeout":
            campaign.deadline = campaign.started

        def launch(phase, *args, corrupt_golden=False, **kwargs):
            status = "expected_failure" if corrupt_golden else "verified"
            return {"status": "unverified" if phase == failure else status}

        with patch.object(campaign, "preflight"), patch.object(campaign, "launch", side_effect=launch):
            try:
                campaign.execute()
            except RuntimeError as error:
                assert failure is not None and "Gate incomplete" in str(error)
            else:
                assert failure is None and campaign.stages["gate"] == "verified"
                assert len(campaign.gated) == 20


def check_oracle() -> None:
    for rows, cols in (*TRAIN, *HOLDOUT):
        for dtype in DTYPES:
            for route in legal(cols):
                fixture = make_buffers(rows, cols, dtype, route, 4, "full", True, 23)
                payload = fixture["nd"]
                words = struct.unpack(f"<{rows * cols}H", payload)
                assert len(set(words)) == rows * cols
                slot_bytes = 1024 + len(payload)
                readback = fixture["raw_expected"]
                assert len(readback) == 4 * slot_bytes
                assert len({readback[i * slot_bytes : i * slot_bytes + 512] for i in range(4)}) == 4
                for destination in range(4):
                    first = destination * slot_bytes
                    expected = readback[first : first + slot_bytes]
                    original = fixture["l1_initial"][first : first + slot_bytes]
                    assert expected[:512] == original[:512]
                    assert expected[-512:] == original[-512:]
                    assert expected[512:-512] != original[512:-512]
                expected = readback[:slot_bytes]
                for row in range(rows):
                    for col in range(cols):
                        index = (col // 16) * rows * 16 + row * 16 + col % 16
                        assert (
                            expected[512 + 2 * index : 514 + 2 * index]
                            == payload[2 * (row * cols + col) : 2 * (row * cols + col) + 2]
                        )
                assert expected[:512] == fixture["l1_initial"][:512]
                assert expected[-512:] == fixture["l1_initial"][slot_bytes - 512 : slot_bytes]
                assert len(fixture["out_expected"]) == 16 * rows * cols
                if route == "direct":
                    assert expected[512:-512] == payload
                elif route == "padded":
                    padded = make_buffers(rows, cols, dtype, route, 1, "repack", False, 23)
                    assert padded["packed"] == b"\x61\x7e" * ((rows + 1) * cols)
                    for panel in range(cols // 16):
                        offset = panel * (rows + 1) * 32 + rows * 32
                        assert padded["raw_expected"][offset : offset + 32] == b"\x61\x7e" * 16


def repack_cycles(route: str, blocks: float) -> float:
    return {"direct": 0, "plain": 8 + blocks, "padded": 15 + 2 * blocks}[route]


def insert_delta(route: str, cols: int) -> float:
    return {"direct": -4, "plain": 0, "padded": 4 * (cols // 16 - 1)}[route]


def example_measurements(table: list[tuple], mode: str, reverse: bool = False) -> list[dict]:
    measurements = []
    for rows, cols, dtype, fanout, protocol in table:
        blocks = rows * cols / 512
        for batch in range(2):
            for label in (*legal(cols), "plain_control"):
                route = label.removesuffix("_control")
                delta = fanout * insert_delta(route, cols)
                if mode == "full":
                    delta += repack_cycles(route, blocks)
                else:
                    # The fanout contrast must remove the route-dependent
                    # source preload and any common per-reader Cube work.
                    delta += {"direct": 7, "plain": 17, "padded": 21}[route]
                measurements.append(
                    dict(
                        rows=rows,
                        cols=cols,
                        dtype=dtype,
                        fanout=fanout,
                        protocol=protocol,
                        mode=mode,
                        verify=False,
                        label=label,
                        status="measured",
                        steady_median=1000
                        + batch
                        + 30 * fanout
                        + (1 if label.endswith("_control") else 0)
                        + delta * (-1 if reverse else 1),
                    )
                )
    return measurements


def check_ranking() -> None:
    # Crossing 128 columns doubles the vector iterations per row.
    assert repack_features(32, 128) == (1, 32, 256)
    assert repack_features(32, 144) == (1, 64, 288)
    train = cases(TRAIN, (1, 4))
    held = cases(HOLDOUT, (1, 2, 4))
    assert len(train) == len(held) == 48
    ranked = assess(example_measurements(train, "full"), "full", 2)
    transfer_rank = assess(example_measurements(train, "transfer"), "transfer", 2)
    repack = [
        {
            "rows": rows,
            "cols": cols,
            "dtype": dtype,
            "route": route,
            "paired_deltas": [repack_cycles(route, rows * cols / 512)] * 2,
        }
        for rows, cols in TRAIN
        for dtype in DTYPES
        for route in ("plain", "padded")
    ]
    frozen = freeze(repack, transfer_rank, ranked, held)
    assert frozen["absolute_insert_cycles"] is None
    assert len(frozen["predictions"]) == len(held)
    for row in frozen["predictions"]:
        cols = row["cols"]
        blocks = row["rows"] * cols / 512
        for route, delta in row["model_delta"].items():
            expected = repack_cycles(route, blocks) - repack_cycles("plain", blocks)
            expected += row["fanout"] * insert_delta(route, cols)
            assert math.isclose(delta, expected, abs_tol=1e-8)
    correct = assess(example_measurements(held, "full"), "full", 2)
    reverse = assess(example_measurements(held, "full", reverse=True), "full", 2)
    assert {row["verdict"] for row in score(frozen, correct)} == {"correct"}
    assert {row["verdict"] for row in score(frozen, reverse)} == {"wrong"}
    assert not freeze([], [], [], held)["predictions"]
    assert nonnegative_fit([((1.0, 1.0), -3.0), ((1.0, 2.0), -1.0)]) == [0, 0]
    assert nonnegative_fit([((1.0, 1.0), -1.0), ((1.0, 2.0), 2.0)]) == [0, 0.6]


def check_cycles_and_disassembly() -> None:
    raw = (
        "[info] [0000000400] [TASK_BEGIN] RTSQ_2 ACSQ_0 stream_id:0, task_id:0 full_task_id:0 BEGIN\n"
        "[info] [0000004671] [TASK_DONE] RTSQ_2 ACSQ_0 stream_id:0, task_id:0 TASK_DONE\n"
        "[info] [0000004867] [TASK_BEGIN] RTSQ_2 ACSQ_0 stream_id:1, task_id:0 full_task_id:1 BEGIN\n"
        "[info] [0000006506] [TASK_DONE] RTSQ_2 ACSQ_0 stream_id:1, task_id:0 TASK_DONE\n"
    )
    assert parse_cycles(raw, 2) == [4271, 1639]
    trailing_begin = "[info] [7000] [TASK_BEGIN] stream_id:1, task_id:1"
    try:
        parse_cycles(raw + trailing_begin, 2)
    except ValueError as error:
        assert "unpaired TASK_BEGIN for stream 1, task 1" in str(error)
    else:
        raise AssertionError("accepted a trailing unpaired task")
    for invalid in (
        raw + raw,
        raw.replace("[TASK_DONE]", "[MISSING]", 1),
        raw.replace("stream_id:0", "stream_id:9", 1),
    ):
        try:
            parse_cycles(invalid, 2)
        except ValueError:
            continue
        raise AssertionError("accepted an incomplete or duplicate cycle dump")
    assembly = "0000 <entry>:\ncall <vf>\n0004 <vf>:\nvsstb\n0008 <other_arm>:\nmad\n"
    assert symbol_body(assembly, "entry").strip().endswith("vsstb")
    local = assembly.replace("<entry>", "<entry$local>")
    assert symbol_body(local, "entry") == symbol_body(assembly, "entry")
    for invalid in (
        local + assembly,
        assembly.replace("<entry>", "<entry_extra>"),
        local.replace("vsstb", "<not available>"),
    ):
        try:
            symbol_body(invalid, "entry")
        except ValueError:
            continue
        raise AssertionError("accepted an ambiguous, missing, or undecoded device entry")

    exact = (
        "EXACT launch=0\nEXACT launch=0 Mat destinations=4 physical=0\n"
        "EXACT launch=1\nEXACT launch=1 Mat destinations=4 physical=0\n"
        "EXACT guards and read-only inputs\n"
    )
    # Two task cycles, four independently observed Mat destinations per task.
    assert len(parse_cycles(raw, 2)) == 2
    check_launch(exact, 2, "full", 4, False)
    failures = (
        exact.replace("EXACT launch=1 Mat destinations=4", "EXACT launch=1 Mat destinations=1"),
        "Cube output mismatch at payload-relative byte 0 expected 1 got 0\n",
    )
    for failure in failures:
        try:
            check_launch(failure, 2, "full", 4, False)
        except ValueError:
            continue
        raise AssertionError("accepted missing fanout or corrupted golden")


def check_compiler_witness() -> None:
    fixture = outputs()
    nd = struct.unpack("<256H", fixture["nd"])
    golden = struct.unpack("<256I", fixture["out_expected"])
    assert golden[0] == nd[3] << 16
    assert golden[15] == nd[2] << 16
    pto = (
        "pto.tpush_to_aic(%a : !pto.tile_buf<loc=vec, dtype=bf16, rows=16, cols=16, "
        "blayout=col_major, slayout=row_major>) {split = 0}\\n"
        "%b = pto.tpop_from_aiv {split = 0} -> !pto.tile_buf<loc=mat, dtype=bf16, "
        "rows=16, cols=16, blayout=col_major, slayout=row_major>\\n"
        "pto.tfree_from_aiv"
    ).replace("\\n", "\n")
    assert inspect_pto(pto) == "plain"


def check_wrap_sequence() -> None:
    fixture = make_buffers(16, 16, "bf16", "plain", 6, "wrap", True, 42)
    slots = fixture["raw_expected"]
    slot_bytes = 1536
    assert len(slots) == 6 * slot_bytes
    assert len({fixture["nd"][epoch * 512 : (epoch + 1) * 512] for epoch in range(6)}) == 6
    for slot in (0, 1):
        before = slots[slot * slot_bytes : (slot + 1) * slot_bytes]
        after = slots[(slot + 4) * slot_bytes : (slot + 5) * slot_bytes]
        assert before[:512] == after[:512]
        assert before[-512:] == after[-512:]
        assert before[512:-512] != after[512:-512]


def check_archive() -> None:
    with TemporaryDirectory(prefix="a5-archive-check-") as scratch:
        root = Path(scratch)
        evidence = root / "source.txt"
        evidence.write_text("receipt evidence\n")
        required = {f"campaign/{name}": evidence for name in ("status.json", "plan.json", "ledger.jsonl")}
        optional = {"campaign/arm/log_ca/one.task.dump": evidence}
        missing = {"campaign/arm/launcher.log": "missing launcher_log referenced by a ledger entry"}
        archive = root / "complete.tar.gz"
        complete = write_archive(archive, "campaign", required, optional, {}, time.monotonic() + 10)
        assert complete["state"] == "complete"
        assert complete["included"].keys() == required.keys() | optional.keys()
        assert verify_archive(archive) == complete
        tampered = root / "tampered.tar.gz"
        with tarfile.open(archive, "r:gz") as original, tarfile.open(tampered, "w:gz") as replacement:
            for member in original:
                stream = original.extractfile(member)
                assert stream is not None
                with stream:
                    payload = stream.read()
                if member.name == "campaign/status.json":
                    payload = b"x" + payload[1:]
                replacement.addfile(member, BytesIO(payload))
        try:
            verify_archive(tampered)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted changed evidence with an intact gzip stream")

        partial = root / "partial.tar.gz"
        manifest = write_archive(partial, "campaign", required, optional, missing, 0)
        assert manifest["state"] == "partial"
        assert manifest["included"].keys() == required.keys()
        assert manifest["omitted"] == {**missing, next(iter(optional)): "packaging time limit"}
        assert verify_archive(partial) == manifest

        # A gzip tail truncated after the last tar member still requires a
        # verification failure, even if all member checksums were readable.
        partial.write_bytes(partial.read_bytes()[:-4])
        try:
            verify_archive(partial)
        except (EOFError, OSError):
            pass
        else:
            raise AssertionError("accepted a truncated gzip trailer")


if __name__ == "__main__":
    check_gate_only()
    check_oracle()
    check_ranking()
    check_cycles_and_disassembly()
    check_compiler_witness()
    check_wrap_sequence()
    check_archive()
    print("Host oracle, FIFO wrap, component fitting, traces, compiler witness, and archive checks passed.")
