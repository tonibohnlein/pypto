# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compiler evidence common to initial compilation and PTO replay."""

import ast
import hashlib
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=32)
def _launcher_bytes(path: Path, _size: int, _mtime_ns: int, _ctime_ns: int) -> tuple[str, bool]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), data.startswith(b"\x7fELF")


def _launcher_identity(path: Path) -> tuple[str, Any]:
    stat = path.stat()
    digest, elf = _launcher_bytes(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    compiler: Any = None
    if elf:
        from pypto.jit._build_identity import native_build_id  # noqa: PLC0415

        compiler = {"kind": "native-elf", "identity": native_build_id(path)}
    else:
        # Use the same interpreter and import-resolution probe as JIT identity.
        # A shell wrapper is opaque; never infer its target from nearby files.
        from pypto.jit._build_identity import _PTOAS_PROBE, native_build_id  # noqa: PLC0415
        from pypto.jit._toolchain import _console_interpreter, _run  # noqa: PLC0415

        try:
            interpreter = _console_interpreter(path)
            probe = ast.literal_eval(_run([str(interpreter), "-c", _PTOAS_PROBE, str(path.parent)]))
            origin = probe.get("ptoas")
            if isinstance(origin, str):
                native = Path(origin).resolve().parent / "mlir/_mlir_libs/libPTOASCompiler.so"
                if native.is_file():
                    compiler = {
                        "kind": "python-wheel-library",
                        "path": str(native),
                        "identity": native_build_id(native),
                    }
        except (OSError, ValueError, SyntaxError, TypeError, IndexError, subprocess.SubprocessError):
            pass
    return digest, compiler


def compiler_evidence(launcher: str, version: str) -> dict[str, Any]:
    """Identify the invoked launcher without mistaking an opaque wrapper for its compiler."""
    path = Path(shutil.which(launcher) or launcher)
    digest, compiler = None, None
    if path.is_file():
        digest, compiler = _launcher_identity(path)
    supplied = os.environ.get("PYPTO_PTOAS_NATIVE_BUILD_ID")
    return {
        "launcher": launcher,
        "resolved_launcher": str(path.resolve()) if path.is_file() else None,
        "launcher_sha256": digest,
        "reported_version": version,
        "underlying_compiler": compiler,
        "underlying_compiler_build_id": supplied,
        "loader_environment": {
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
            "LD_PRELOAD": os.environ.get("LD_PRELOAD"),
            "LD_AUDIT": os.environ.get("LD_AUDIT"),
        },
    }


def domain_owner(
    whole_owned: bool, has_manual_tokens: bool, route: str, has_literal_event: bool, flags: list[str]
) -> tuple[str, str]:
    if whole_owned:
        return "pypto", "complete module ownership manifest"
    if has_manual_tokens:
        return "manual", "ptoas canonical IR tokens"
    if route == "pypto":
        if has_literal_event and "--enable-insert-sync" in flags:
            return "pypto", "qualified IR route and emitted literal SET/WAIT"
        return "unknown", "pypto plan with module-level PTOAS insertion enabled"
    return "ptoas", "module-level insertion requested"
