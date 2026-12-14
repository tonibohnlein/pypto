# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.

"""Rebuild a snapshot qualification from placed IR using explicit whole-module ownership."""

import argparse
import hashlib
import json
from pathlib import Path

from pypto import backend, ir, passes
from pypto.backend import pto_backend
from pypto.ir.compile import _ensure_orchestration_headers


def check_missing_snapshot(program: ir.Program, entry: str, endpoints: set[str]) -> None:
    """Undo just one private binding in placed IR and require atomic peer fallback."""
    root = program[entry + "_fwd"]
    body = root.body.body if isinstance(root.body, ir.RuntimeScopeStmt) else root.body
    assert isinstance(body, ir.SeqStmts)
    for name in ["block_table"] if entry == "prefill" else ["seq_lens", "block_table"]:
        param = next(p for p in root.params if p.name_hint == name + "__ssa_v0")
        index = next(
            i
            for i, stmt in enumerate(body.stmts)
            if isinstance(stmt, ir.AssignStmt) and stmt.var.name_hint == name + "_entry_value__ssa_v0"
        )
        private = body.stmts[index].var
        assert isinstance(body.stmts[index + 1], ir.ForStmt)

        class RemoveCopy(ir.IRMutator):
            def visit_seq_stmts(self, seq):
                if seq != body:
                    return super().visit_seq_stmts(seq)
                suffix = ir.SeqStmts(seq.stmts[index + 2 :], seq.span)
                live = ir.substitute_stmt(suffix, [(private, param)])
                return ir.SeqStmts([*seq.stmts[:index], *live.stmts], seq.span)

        mutated = RemoveCopy().visit_program(program)
        result = passes.realize_sync()(mutated)
        for endpoint in endpoints:
            attrs = result[endpoint].attrs
            assert attrs["pypto_autosync"] is False, (name, endpoint, attrs)
        print(f"{entry}: removing {name} snapshot delegates {len(endpoints)} endpoints")


def verify(source: Path, output: Path) -> None:
    receipt = json.loads((source / "receipt.json").read_text())
    assert receipt["all_generated_leaves_pypto"] and receipt["gm_alias_policy"] == "may-alias"
    assert not receipt["autosync_disjoint_gm"] and receipt["emitted_entry_contract"] is None
    assert receipt["passes"][-1] == "RealizeSync"
    before = source / "before-sync.msgpack"
    inventory = source / "cached-gm-inventory.json"
    assert hashlib.sha256(inventory.read_bytes()).hexdigest() == receipt["cached_gm_inventory_sha256"]
    assert (
        json.loads(inventory.read_text())["pre_sync_sha256"]
        == hashlib.sha256(before.read_bytes()).hexdigest()
    )
    output.mkdir(parents=True)
    backend.set_backend_type(backend.BackendType.Ascend910)
    with passes.PassContext(
        [],
        enable_buffer_ir=True,
        memory_planner=passes.MemoryPlanner.PYPTO,
        enable_pypto_autosync=True,
        autosync_policy=receipt["policy"],
        enable_scalar_gm_dma=receipt["enable_scalar_gm_dma"],
    ):
        program = ir.deserialize_from_file(str(before))
        endpoints = {f for unit in receipt["ptoas_insertion_audit"] for f in unit["whole_module_domains"]}
        assert len(endpoints) == (6 if receipt["configuration"]["entry"] == "prefill" else 2)
        check_missing_snapshot(program, receipt["configuration"]["entry"], endpoints)
        physical = passes.realize_sync(require_whole_module=True)(program)
        files = pto_backend.generate(physical, str(output))
    for name, text in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _ensure_orchestration_headers(str(output))

    units = receipt["ptoas_insertion_audit"]
    kernel_paths = {name for name in files if name.startswith("kernels/") and name.endswith(".cpp")}
    expected = {name for name in receipt["runtime_source_sha256"] if name.startswith("kernels/")}
    assert kernel_paths == expected
    for name in kernel_paths | {name for name in files if name.startswith("orchestration/")}:
        assert (
            hashlib.sha256((output / name).read_bytes()).hexdigest() == receipt["runtime_source_sha256"][name]
        ), name
    assert any(name.startswith("orchestration/") for name in files)
    for unit in units:
        stem = output / "ptoas" / unit["unit"]
        manifest = json.loads(stem.with_suffix(".sync.json").read_text())
        native = json.loads(stem.with_suffix(".receipt.json").read_text())
        assert manifest["owned"] and not manifest["helpers"] and not manifest["ptoas_insert_sync"]
        assert set(unit["functions"]) == {row["function"] for row in native["domains"]}
        assert all(row["owner"] == "pypto" for row in native["domains"])
        flags = [s for s in native["effective_flags"] if s.startswith("--enable-insert-sync")]
        assert flags == ["--enable-insert-sync=false"]
        assert native["output_sha256"] == unit["normal_cpp_sha256"]
    print(f"{source.name}: {len(kernel_paths)} leaves, {len(units)} units, insertion off, identical C++")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.source, args.output)
