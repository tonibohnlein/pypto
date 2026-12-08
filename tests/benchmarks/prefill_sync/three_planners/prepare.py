# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reconstruct pinned Frontier wrappers against freshly compiled stock wrappers."""

import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_patch(base, patch):
    if patch is None:
        return base.read_bytes()
    return subprocess.check_output(
        ["zstd", "-qd", "--patch-from=" + str(base), "-c"], input=base64.b64decode(patch, validate=True)
    )


def tree(directory):
    files = [
        directory / "compiled_meta.json",
        directory / "kernel_config.py",
        *directory.glob("orchestration/*.cpp"),
        *directory.glob("kernels/*/*.cpp"),
    ]
    return {str(p.relative_to(directory)): p.read_bytes() for p in files}


def save(dst, files):
    dst.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        f = dst / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    return {k: digest(v) for k, v in files.items()}


def require(value, why):
    if not value:
        raise ValueError(str(why))


def main():
    spec = json.loads(Path(__file__).with_name("plans.json").read_text())
    builds, arms = map(Path, sys.argv[1:])
    arms.mkdir(parents=True, exist_ok=False)
    receipts = {}
    for entry, group in spec.items():
        units = group["routes"]
        files = group["files"]
        sources = {}
        for arm in ("B", "R"):
            parent = builds / (entry + "-" + arm)
            rec = json.loads((parent / "receipt.json").read_text())
            d = parent / "compiled"
            expected = {"entry": entry, "layers": 2, "batch": 1 if entry == "prefill" else 17}
            if entry == "prefill":
                expected["sequence"] = 256
            require(
                rec["configuration"] == expected and rec["compile_success"], (arm, entry, rec.get("error"))
            )
            require(
                rec["mode"] == {"B": "pypto", "R": "ptoas"}[arm]
                and rec["gm_alias_policy"] == "may-alias"
                and rec["enable_scalar_gm_dma"],
                (arm, entry, "options"),
            )
            require(
                rec["library_revision"] == "182990263ee87ef29c835ead20a716e3f4aa3d19"
                and rec["compiler_revision"] == "d88e287901c7d6ac60c8fb1da59d380ba0cd9594",
                (arm, entry, "revision"),
            )
            if arm == "B":
                audit = rec["ptoas_insertion_audit"]
                require(
                    rec["all_generated_leaves_pypto"]
                    and not rec["unverified_domain_owners"]
                    and len(audit) == len(units)
                    and all(a["identical"] for a in audit),
                    (entry, "ownership"),
                )
            if arm == "R":
                for unit, row in units.items():
                    require(
                        digest((d / "ptoas" / (unit + ".pto")).read_bytes()) == row["input_sha"],
                        (entry, unit, "frozen input"),
                    )
            sources[arm] = tree(d)
            require(
                {k for k in sources[arm] if k.startswith("kernels/")} == set(files), (arm, entry, "inventory")
            )
            for k, row in files.items():
                require(digest(sources[arm][k]) == row[arm], (arm, entry, k, "wrapper"))
        plans = dict(sources)
        plans["Fmix"] = dict(sources["R"])
        for k, row in files.items():
            fresh = builds / (entry + "-R") / "compiled" / k
            value = checked_patch(fresh, row["Fpatch"])
            require(digest(value) == row["F"], (entry, k, "Frontier wrapper"))
            plans["Fmix"][k] = value
        for arm, v in plans.items():
            receipts[entry + "/" + arm] = save(arms / entry / arm, v)
        if entry == "prefill":
            k = "kernels/aiv/rope_kv_cache.cpp"
            a = checked_patch(builds / "prefill-B" / "compiled" / k, files[k]["Apatch"])
            require(digest(a) == files[k]["A"], (k, "previous PyPTO"))
            for arm, v in [("A", a), ("R", sources["R"][k]), ("F", plans["Fmix"][k])]:
                receipts["rope/" + arm] = save(arms / "rope" / arm, {**sources["B"], k: v})
    (arms / "source-inventory.json").write_text(json.dumps(receipts, indent=2))


if __name__ == "__main__":
    main()
