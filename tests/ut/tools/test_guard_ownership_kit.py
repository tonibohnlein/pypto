# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.

"""Qualification receipts must identify every device arm input before packaging."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from tests.benchmarks.prefill_sync.guard_ownership import prepare


@pytest.fixture
def qualified(tmp_path):
    files = {
        "compiled_meta.json": b"{}",
        "kernel_config.py": b"RUNTIME_CONFIG = {}",
        "kernels/aic/q_proj.cpp": b"qualified projection",
        "orchestration/prefill.cpp": b"qualified orchestration",
    }
    for name, data in files.items():
        path = tmp_path / "compiled" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    receipt = {
        "compile_success": True,
        "unverified_domain_owners": [],
        "mode": "pypto",
        "runtime_source_sha256": {key: hashlib.sha256(data).hexdigest() for key, data in files.items()},
    }
    receipt["cpp"] = {
        "compiled/kernels/aic/q_proj.cpp": receipt["runtime_source_sha256"]["kernels/aic/q_proj.cpp"]
    }
    receipt["emitted_entry_contract"] = {
        "source": "orchestration/prefill.cpp",
        "source_sha256": receipt["runtime_source_sha256"]["orchestration/prefill.cpp"],
    }
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    return tmp_path, files


@pytest.mark.parametrize(
    "name", ["kernels/aic/q_proj.cpp", "orchestration/prefill.cpp", "compiled_meta.json", "kernel_config.py"]
)
def test_packer_rejects_stale_inputs_before_writing_arms(qualified, monkeypatch, name):
    root, files = qualified
    assert prepare.read_build(root)[1] == {Path(p): data for p, data in files.items()}
    (root / "compiled" / name).write_bytes(b"stock")
    destination = root / "arms"
    monkeypatch.setattr(sys, "argv", ["prepare", "--current", str(root), "--output", str(destination)])
    with pytest.raises(ValueError, match="differs from the qualification receipt"):
        prepare.main()
    assert not destination.exists()


def test_packer_rejects_incomplete_provenance(qualified):
    root, _ = qualified
    (root / "compiled/kernels/aic/added.cpp").touch()
    with pytest.raises(ValueError, match="inventory differs"):
        prepare.read_build(root)
    path = root / "receipt.json"
    receipt = json.loads(path.read_text())
    del receipt["runtime_source_sha256"]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="requalify"):
        prepare.read_build(root)


@pytest.mark.parametrize("section", ["cpp", "emitted_entry_contract"])
def test_packer_rejects_inconsistent_qualification_evidence(qualified, section):
    root, _ = qualified
    path = root / "receipt.json"
    receipt = json.loads(path.read_text())
    key = "source_sha256" if section == "emitted_entry_contract" else "compiled/kernels/aic/q_proj.cpp"
    receipt[section][key] = "0" * 64
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="conflict"):
        prepare.read_build(root)
