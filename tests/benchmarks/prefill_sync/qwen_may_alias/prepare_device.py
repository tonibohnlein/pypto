# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.

"""Regenerate the eight Gate 5 programs and verify them against the original runtime sources."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
READERS = {
    "prefill": ("qk_pv_partial_plan", "qk_pv_single_block", "qk_pv_single_block_0"),
    "decode": ("attn_swpipe",),
}


def prepare_library(source: Path, path: Path, revision: str, snapshot: bool) -> None:
    """Use isolated detached copies so the caller's checkout and uncommitted changes stay untouched."""
    subprocess.run(["git", "clone", "--no-checkout", "--local", str(source), str(path)], check=True)
    subprocess.run(["git", "checkout", "--detach", revision], cwd=path, check=True)
    subprocess.run(
        ["git", "apply", str(HERE.parent / "upstream61/decode-entry-abi.patch")], cwd=path, check=True
    )
    if snapshot:
        subprocess.run(["git", "apply", str(HERE / "qwen-entry-values.patch")], cwd=path, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Local pypto-lib Git checkout")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the source tree")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True)
    host = json.loads((HERE / "gate5-host.json").read_text())
    inputs = json.loads((HERE / "device-inputs.json").read_text())
    for snapshot in (False, True):
        lib = root / ("entry-lib" if snapshot else "live-lib")
        prepare_library(args.library.resolve(), lib, host["library_revision"], snapshot)

    for entry, readers in READERS.items():
        contract = root / f"{entry}-selective.json"
        contract.write_text(json.dumps(inputs[entry]["selective_contract"]) + "\n")
        for arm, expected in host["runs"][entry]["arms"].items():
            dest = root / entry / arm
            lib = root / ("entry-lib" if expected["entry_values"] else "live-lib")
            policy = expected["gm_alias_policy"]
            cmd = [
                sys.executable,
                "-m",
                "transforms.qualify_qwen_whole_model",
                "--entry",
                entry,
                "--library",
                str(lib),
                "--output",
                str(dest),
                "--layers",
                "40",
                "--batch",
                "1",
                "--policy",
                "conservative_prefix",
                "--scalar-gm-dma",
                "--gm-alias-policy",
                policy,
                "--audit-ptoas-insertion",
            ]
            if entry == "prefill":
                cmd.extend(["--sequence", "256"])
            if policy == "selective":
                cmd.extend(["--gm-contract", str(contract)])
            else:
                for reader in readers:
                    cmd.extend(["--audit-cached-gm", reader])
            if arm != "ordinary":
                cmd.append("--require-pypto")
            subprocess.run(cmd, check=True)
            receipt = json.loads((dest / "receipt.json").read_text())
            if receipt["domain_owner_counts"]["verified_pypto_leaf"] != expected["verified_leaves"]:
                raise ValueError(f"{entry}/{arm} ownership changed")
            # Covers compiled_meta.json, kernel_config.py, every kernel and the orchestration.
            manifest = json.dumps(receipt["runtime_source_sha256"], sort_keys=True).encode()
            if hashlib.sha256(manifest).hexdigest() != inputs[entry]["runtime_manifest_sha256"][arm]:
                raise ValueError(
                    f"{entry}/{arm} runtime sources differ from Gate 5. Inspect {dest}/receipt.json"
                )
            if arm == "snapshot":
                subprocess.run(
                    [sys.executable, str(HERE / "verify_whole.py"), str(dest), str(dest / "strict")],
                    check=True,
                )
            print(f"Verified {entry}/{arm}", flush=True)


if __name__ == "__main__":
    main()
