# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.

"""Prepare source-only matched device arms from qualification receipts for one geometry."""

import argparse
import hashlib
import json
from pathlib import Path

from pypto.backend._ptoas_preprocess import preprocess_ptoas_output
from pypto.backend.pto_backend import _find_ptoas_function


def read_build(root):
    receipt = json.loads((root / "receipt.json").read_text())
    if not receipt["compile_success"] or (receipt["mode"] == "pypto" and receipt["unverified_domain_owners"]):
        raise ValueError(f"Unqualified input at {root}")
    compiled = root / "compiled"
    files = [compiled / "compiled_meta.json", compiled / "kernel_config.py"]
    files.extend(compiled.glob("orchestration/*.cpp"))
    files.extend(compiled.glob("kernels/*/*.cpp"))
    if not list(compiled.glob("orchestration/*.cpp")) or not list(compiled.glob("kernels/*/*.cpp")):
        raise ValueError(f"Missing runtime sources in {compiled}")
    sources = {p.relative_to(compiled): p.read_bytes() for p in files}
    expected = receipt.get("runtime_source_sha256")
    if not isinstance(expected, dict):
        raise ValueError(f"Missing runtime source hashes at {root}; requalify this build")
    if set(expected) != {p.as_posix() for p in sources}:
        raise ValueError(f"Runtime source inventory differs from the qualification receipt at {root}")
    wrappers = {f"compiled/{p}": expected[p] for p in expected if p.startswith("kernels/")}
    if receipt.get("cpp") != wrappers:
        raise ValueError(f"Kernel source hashes conflict with the qualification receipt at {root}")
    entry = receipt.get("emitted_entry_contract")
    if entry and expected.get(entry["source"]) != entry["source_sha256"]:
        raise ValueError(f"Orchestration source hash conflicts with its entry audit at {root}")
    for path, data in sources.items():
        if hashlib.sha256(data).hexdigest() != expected[path.as_posix()]:
            raise ValueError(f"Runtime source differs from the qualification receipt: {root} / {path}")
    return receipt, sources


def pairs(receipt):
    return {tuple(sorted(p)) for p in receipt["access_contract"]["entry_contract"]["separate"]}


def overlay(tree, name, original, candidate):
    keys = [p for p in tree if p.parts[0] == "kernels" and p.stem == name]
    if len(keys) != 1:
        raise ValueError(f"Ambiguous or absent kernel wrapper {name}")
    key = keys[0]
    original_body = preprocess_ptoas_output(original.read_text()).strip().encode()
    replacement = preprocess_ptoas_output(candidate.read_text()).strip().encode()
    if not original_body or tree[key].count(original_body) != 1:
        raise ValueError(f"Reference PTOAS output differs from the compiled wrapper of {name}")

    def signature(body):
        text = body.decode()
        start, end, _, _ = _find_ptoas_function(name, text)
        return text[start : end + 1]

    if signature(original_body) != signature(replacement):
        raise ValueError(f"Candidate changes the callable signature of {name}")
    if not replacement or original_body == replacement:
        raise ValueError(f"Candidate emits identical or empty code for {name}")
    return {**tree, key: tree[key].replace(original_body, replacement, 1)}


def validate_comparison(builds):
    current = builds["current"]
    entry = current["configuration"]["entry"]
    leaves, units = {"prefill": (32, 29), "decode": (34, 33)}[entry]
    for receipt in builds.values():
        if any(
            receipt[k] != current[k]
            for k in ("model_sources", "configuration", "library_revision", "enable_scalar_gm_dma")
        ):
            raise ValueError("Mismatched model sources, invocation geometry or scalar-GM lowering")
        if receipt["ptoas"]["hash"] != current["ptoas"]["hash"]:
            raise ValueError("The arms were built with different PTOAS executables")
    for label in ("current", "before"):
        if label not in builds:
            continue
        receipt = builds[label]
        if receipt["gm_alias_policy"] != "selective" or receipt["mode"] != "pypto":
            raise ValueError(f"The {label} ownership arm must use the selective contract")
        if pairs(receipt) != pairs(current):
            raise ValueError("The ownership arms must use the same selective contract")
    audits = current["ptoas_insertion_audit"]
    if (
        current["domain_owner_counts"].get("verified_pypto_leaf") != leaves
        or len({a["unit"] for a in audits}) != units
        or not all(a["identical"] for a in audits)
    ):
        raise ValueError(f"Incomplete ownership or insertion audit for {entry}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--before", type=Path, help="Historical ownership arm, when available for this geometry"
    )
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--overlay",
        nargs=4,
        action="append",
        default=[],
        metavar=("ARM", "LEAF", "INCUMBENT_CPP", "TRIAL_CPP"),
    )
    args = parser.parse_args()
    current, new = read_build(args.current)
    builds = {"current": current}
    arms = {"current": new}
    if args.before:
        builds["before"], arms["before"] = read_build(args.before)
    if args.stock:
        builds["stock"], arms["stock"] = read_build(args.stock)
        if builds["stock"]["mode"] != "ptoas":
            raise ValueError("Stock must use PTOAS insertion")
    validate_comparison(builds)
    for label, files in arms.items():
        if set(files) != set(new):
            raise ValueError(f"{label} and current have different runtime file inventories")
    for label, leaf, original, trial in args.overlay:
        if not label.isidentifier() or label in arms:
            raise ValueError(f"Invalid or repeated experimental arm {label}")
        arms[label] = overlay(new, leaf, Path(original), Path(trial))
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {
        "configuration": current["configuration"],
        "model_sources": current["model_sources"],
        "library_revision": current["library_revision"],
        "sha256": {},
        "changed_from_current": {},
    }
    for label, files in arms.items():
        for p, data in files.items():
            target = dest / label / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        manifest["sha256"][label] = {str(p): hashlib.sha256(v).hexdigest() for p, v in sorted(files.items())}
        manifest["changed_from_current"][label] = sorted(str(p) for p in files if files[p] != new.get(p))
    for label, receipt in builds.items():
        (dest / f"{label}-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
