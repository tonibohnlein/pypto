# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Write and independently reread a campaign evidence archive."""

import gzip
import hashlib
import json
import tarfile
import time
from io import BytesIO
from pathlib import Path
from typing import IO, BinaryIO

MANIFEST = "archive_manifest.json"
DEPENDENCIES = (
    "Candidate PyPTO checkout and matching native extension and solver",
    "PTO-ISA revision from runtime/pto_isa.pin",
    "PTOAS, matching Ascend950PR_9599 CANN camodel, and BiSheng tools",
    "Build trees and simulator binaries are excluded. Rebuild with the recorded commands and hashes.",
    "Buffer binaries are excluded. Regenerate them with oracle.py and the recorded seeds and option values.",
)


def digest(stream: IO[bytes]) -> str:
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        sha.update(block)
    return sha.hexdigest()


class HashingReader:
    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.sha = hashlib.sha256()

    def read(self, count: int = -1) -> bytes:
        data = self.stream.read(count)
        self.sha.update(data)
        return data


def verify(path: Path, root: str | None = None) -> dict:
    """Reread compressed members and check membership, sizes, and every digest."""
    observed = {}
    manifest = None
    with gzip.open(path, "rb") as compressed:
        with tarfile.open(fileobj=compressed, mode="r|") as archive:
            for item in archive:
                root = root or item.name.split("/", 1)[0]
                if not item.isfile() or not item.name.startswith(root + "/"):
                    raise ValueError(f"unexpected archive entry {item.name}")
                stream = archive.extractfile(item)
                if stream is None:
                    raise ValueError(f"unreadable archive entry {item.name}")
                with stream:
                    if item.name == f"{root}/{MANIFEST}":
                        if manifest is not None:
                            raise ValueError("duplicate archive manifest")
                        manifest = json.load(stream)
                    else:
                        if item.name in observed:
                            raise ValueError(f"duplicate archive entry {item.name}")
                        observed[item.name] = {"bytes": item.size, "sha256": digest(stream)}
        # Tar iteration stops at its EOF marker. Finish the gzip stream to
        # verify the trailer and catch a truncated compression payload.
        for _ in iter(lambda: compressed.read(1024 * 1024), b""):
            pass
    if manifest is None or manifest.get("version") != 1 or observed != manifest["included"]:
        raise ValueError("archive member inventory or checksums do not match")
    essential = {f"{root}/{name}" for name in ("status.json", "ledger.jsonl", "plan.json")}
    if not essential.issubset(observed):
        raise ValueError("campaign verdict, ledger, or plan missing from archive")
    if observed.keys() & manifest["omitted"].keys():
        raise ValueError("archive omissions overlap included members")
    if observed.keys() | manifest["omitted"].keys() != set(manifest["expected"]):
        raise ValueError("archive inventory does not account for all planned members")
    if manifest["state"] != ("partial" if manifest["omitted"] else "complete"):
        raise ValueError("archive state disagrees with omissions")
    return manifest


def write(
    archive: Path,
    root: str,
    essential: dict[str, Path],
    optional: dict[str, Path],
    missing: dict[str, str],
    cutoff: float,
) -> dict:
    included = {}
    omitted = dict(missing)
    expected = sorted(essential.keys() | optional.keys() | missing.keys())
    staging = archive.with_name(archive.name + ".partial")
    with tarfile.open(staging, "x:gz", compresslevel=3) as tar:
        for name, path in (*essential.items(), *optional.items()):
            if name not in essential and time.monotonic() >= cutoff:
                omitted[name] = "packaging time limit"
                continue
            if not path.is_file() and name not in essential:
                omitted[name] = "expected receipt evidence missing from the output directory"
                continue
            info = tar.gettarinfo(str(path), name)
            with path.open("rb") as data:
                reader = HashingReader(data)
                tar.addfile(info, reader)
            included[name] = {"bytes": info.size, "sha256": reader.sha.hexdigest()}
        manifest = {
            "version": 1,
            "state": "partial" if omitted else "complete",
            "expected": expected,
            "included": included,
            "omitted": omitted,
            "external_dependencies": list(DEPENDENCIES),
        }
        payload = json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n"
        info = tarfile.TarInfo(f"{root}/{MANIFEST}")
        info.size = len(payload)
        tar.addfile(info, BytesIO(payload))
    verified = verify(staging, root)
    if verified != manifest:
        raise ValueError("verified archive manifest changed during packaging")
    with staging.open("rb") as stream:
        sha = digest(stream)
    staging.rename(archive)
    archive.with_suffix(".gz.sha256").write_text(f"{sha}  {archive.name}\n")
    return verified
