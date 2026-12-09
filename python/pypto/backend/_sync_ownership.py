# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Durable per-module synchronization ownership for the existing PTOAS driver.

The producer supplies every emitted local domain and generated helper. This is
an artifact consistency contract, not an authentication format. An owned module
may only be rebuilt from its original bytes; edited PTO needs a new IR compile
and fresh synchronization qualification.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

OWNED_PTO_MARKER = "// pypto.sync_owned.v1: paired ownership manifest required\n"


def source_sha256(source: str) -> str:
    """Hash exactly the UTF-8 PTO bytes consumed by the compiler."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def make_sync_ownership(source: str, domains: list[tuple[str, bool]], helpers: list[str]) -> dict[str, Any]:
    """Retain the producer's complete emitted-domain inventory."""
    owned = bool(domains) and all(owner for _, owner in domains) and not helpers
    return {
        "schema_version": 1,
        "source_sha256": source_sha256(source),
        "owned": owned,
        "domains": [{"function": name, "owned": owner} for name, owner in domains],
        "helpers": helpers,
        "ptoas_insert_sync": not owned,
    }


def validate_sync_ownership(source: str, manifest: dict[str, Any]) -> bool:
    """Check a complete module claim before suppressing downstream insertion."""
    if manifest.get("schema_version") != 1 or type(manifest.get("owned")) is not bool:
        raise ValueError("Unsupported synchronization ownership manifest")
    if not manifest["owned"]:
        if source.startswith(OWNED_PTO_MARKER):
            raise ValueError("Owned PTO requires a complete synchronization ownership manifest")
        return False
    raw_domains = manifest.get("domains")
    if (
        not isinstance(raw_domains, list)
        or not raw_domains
        or manifest.get("helpers") != []
        or manifest.get("ptoas_insert_sync") is not False
    ):
        raise ValueError("Synchronization ownership does not cover every emitted domain")
    domains = cast(list[object], raw_domains)
    names: set[str] = set()
    for item in domains:
        if not isinstance(item, dict):
            raise ValueError("Synchronization ownership domain must be an object")
        domain = cast(dict[str, object], item)
        name = domain.get("function")
        if not isinstance(name, str) or domain.get("owned") is not True:
            raise ValueError("Synchronization ownership does not cover every emitted domain")
        if name in names:
            raise ValueError("Synchronization ownership contains duplicate emitted domains")
        names.add(name)
    if manifest.get("source_sha256") != source_sha256(source):
        raise ValueError("Owned PTO was edited; recompile the original IR to requalify synchronization")
    return True


def read_sync_ownership(pto_path: Path, source: str) -> bool:
    """Read a sibling manifest; missing metadata retains ordinary delegation."""
    path = pto_path.with_suffix(".sync.json")
    if not path.is_file():
        if source.startswith(OWNED_PTO_MARKER):
            raise ValueError("Owned PTO requires its paired synchronization ownership manifest")
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Synchronization ownership manifest must be an object")
    return validate_sync_ownership(source, cast(dict[str, Any], manifest))


def validate_owned_target(source: str, flags: list[str]) -> None:
    """Bind A5 ownership to the first module header and its actual CLI target."""
    # Skip only leading comments and whitespace, never scan later functions or
    # comments for an attribute that could mask a different module target.
    prefix = re.sub(r"\A(?:\s|//[^\n]*(?:\n|$))*", "", source)
    header = re.match(r"module\s+attributes\s*\{([^{}]*)\}", prefix, re.DOTALL)
    attributes = re.sub(r"//[^\n]*|/\*.*?\*/", "", header.group(1), flags=re.DOTALL) if header else ""
    archs = re.findall(r'\bpto\.target_arch\s*=\s*"([^"]+)"', attributes)
    backends = re.findall(r'\bpto\.backend\s*=\s*"([^"]+)"', attributes)
    cli_archs = [flag.split("=", 1)[1] for flag in flags if flag.startswith("--pto-arch=")]
    cli_backends = [flag.split("=", 1)[1] for flag in flags if flag.startswith("--pto-backend=")]
    if "a5" in archs or "a5" in cli_archs:
        if (
            archs != ["a5"]
            or cli_archs != ["a5"]
            or backends not in ([], ["emitc"])
            or cli_backends != ["emitc"]
        ):
            raise ValueError("Owned A5 PTO module and compiler target must both select A5 EmitC")


def validate_a5_owned_domains(source: str, flags: list[str], manifest: dict[str, Any]) -> None:
    """Check the standalone AIV or paired resident-Mat unit against its emitted functions."""
    if "--pto-arch=a5" not in flags:
        return
    # Generated function headers occupy one line. Refuse other forms rather
    # than inferring an inventory from partial or ambiguous textual IR.
    uncommented = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
    matches = list(re.finditer(r"(?m)^[ \t]*func\.func\b([^\n]*)", uncommented))
    headers = [match[1] for match in matches]
    if len(headers) == 2:
        endpoints: dict[str, tuple[str, str]] = {}
        for i, header in enumerate(headers):
            name = re.match(r"\s+@([\w.$-]+)\s*\(", header)
            kinds = re.findall(r"\bpto\.kernel_kind\s*=\s*#pto\.kernel_kind<(\w+)>", header)
            if not name or not header.rstrip().endswith("{") or kinds not in (["cube"], ["vector"]):
                raise ValueError("Owned A5 mixed unit requires one cube and its vector endpoint")
            if kinds[0] in endpoints:
                raise ValueError("Owned A5 mixed unit repeats an endpoint kind")
            end = matches[i + 1].start() if i + 1 < len(matches) else len(uncommented)
            endpoints[kinds[0]] = (name.group(1), uncommented[matches[i].end() : end])
        cube_name, cube = endpoints["cube"]
        vector_name, vector = endpoints["vector"]
        domains = manifest.get("domains")
        reserves = re.findall(r'pto\.reserve_buffer\s*\{name = "([^"]+)"', cube)
        imports = re.findall(
            r'pto\.import_reserved_buffer\s*\{name = "([^"]+)", peer_func = @([\w.$-]+)', vector
        )
        if (
            "pto.reserve_buffer" in vector
            or "pto.import_reserved_buffer" in cube
            or cube_name == vector_name
            or len(reserves) != 1
            or imports != [(reserves[0], cube_name)]
            or not isinstance(domains, list)
            or len(domains) != 2
            or any({"function": n, "owned": True} not in domains for n in (cube_name, vector_name))
        ):
            raise ValueError("Owned A5 manifest must cover both endpoints of the same resident reservation")
        return
    if len(headers) != 1:
        raise ValueError("Owned A5 PTO requires exactly one emitted AIV function")
    header = headers[0]
    name = re.match(r"\s+@([\w.$-]+)\s*\(", header)
    vector = re.search(r"\bpto\.kernel_kind\s*=\s*#pto\.kernel_kind<vector>", header)
    domains = manifest.get("domains")
    if (
        not name
        or not vector
        or not header.rstrip().endswith("{")
        or not isinstance(domains, list)
        or len(domains) != 1
        or domains[0] != {"function": name.group(1), "owned": True}
    ):
        raise ValueError("Owned A5 manifest must match its sole emitted AIV function")


def owned_rebuild_flags(pto_path: Path, source: str) -> list[str] | None:
    """Restore the bounded owned-unit options, or require a fresh compile.

    A manifest is data, not a source of arbitrary subprocess arguments. Refuse
    options outside the qualified local target/placement interface rather than
    silently dropping an implementation-affecting compiler option.
    """
    if not read_sync_ownership(pto_path, source):
        return None
    manifest = json.loads(pto_path.with_suffix(".sync.json").read_text(encoding="utf-8"))
    raw_flags = manifest.get("compile_flags")
    if not isinstance(raw_flags, list):
        raise ValueError("Owned PTO rebuild requires recorded compiler options; recompile original IR")
    flags = cast(list[object], raw_flags)
    allowed = {
        "--enable-insert-sync=false",
        "--pto-level=level3",
        "--pto-arch=a2",
        "--pto-arch=a3",
        "--pto-arch=a5",
        "--pto-backend=emitc",
    }
    if (
        len(flags) != (4 if "--pto-arch=a5" in flags else 3)
        or any(not isinstance(flag, str) or flag not in allowed for flag in flags)
        or len(set(flags)) != len(flags)
        or "--enable-insert-sync=false" not in flags
        or "--pto-level=level3" not in flags
        or sum(flag in ("--pto-arch=a2", "--pto-arch=a3", "--pto-arch=a5") for flag in flags) != 1
        or ("--pto-backend=emitc" in flags) != ("--pto-arch=a5" in flags)
    ):
        raise ValueError("Owned PTO rebuild has unsupported compiler options; recompile original IR")
    validated_flags = cast(list[str], flags)
    validate_owned_target(source, validated_flags)
    validate_a5_owned_domains(source, validated_flags, manifest)
    return validated_flags
