# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Materialized Ascend NZ producer and shared-pack code generation."""

from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.pass_manager import PassManager

from tests.auto_layout_cases import emit, materialize, pipeline, probe_path

_PLAIN_BYTES = 128 * 128 * 4


@pl.program
class Fanout:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        b: pl.Tensor[[1, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        matrix = pl.tile.load(a, [0, 0], [128, 128], target_memory=pl.Mem.Vec)
        row = pl.tile.load(b, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
        product = pl.tile.col_expand_mul(matrix, row)
        lhs_mat = pl.tile.move(product, target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.move(product, target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(lhs_mat, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(rhs_mat, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        return pl.tile.store(acc, [0, 0], out)


def _producer_and_readers(rows: dict[str, list[list[str]]]) -> tuple[str, list[str]]:
    producer_op = ir.get_op("tile.col_expand_mul").name
    move_op = ir.get_op("tile.move").name
    (producer,) = [row[0] for row in rows["site"] if row[4] == producer_op]
    (product,) = [row[0] for row in rows["tensor"] if row[1] == producer]
    moves = {row[0] for row in rows["site"] if row[4] == move_op}
    readers = sorted({row[0] for row in rows["demand"] if row[0] in moves and row[2] == product})
    assert len(readers) == 2
    return producer, readers


def _force_plain(rows: dict[str, list[list[str]]], *, direct: bool) -> list[str]:
    producer, readers = _producer_and_readers(rows)
    # The direct VF creates the packed value itself. The shared route uses the
    # same reader requirements, while the producer retains its declared layout.
    vf_choices = {row[1] for row in rows["action"] if row[0] == producer and row[6] == "1"}
    for site, choice, _, _, layout, _, footprint, *_ in rows["choice"]:
        if site != producer or choice not in vf_choices:
            continue
        if int(footprint) != _PLAIN_BYTES:
            continue
        demands = {site: choice for site, choice, _, target, _ in rows["demand"] if target == layout}
        if all(reader in demands for reader in readers):
            overrides = [f"{reader}={demands[reader]}" for reader in readers]
            return [f"{producer}={choice}", *overrides] if direct else overrides
    pytest.fail("Expected a direct NZ producer compatible with both Mat readers")


@pytest.mark.parametrize(
    ("ascend_backend", "route", "repacks", "copies"),
    [
        (BackendType.Ascend910, "declared", 0, 0),
        (BackendType.Ascend950, "declared", 2, 0),
        (BackendType.Ascend950, "shared", 1, 1),
        (BackendType.Ascend950, "direct", 0, 0),
        (BackendType.Ascend950, "padded", 0, 0),
    ],
    indirect=["ascend_backend"],
)
def test_nz_producer_reaches_fifo(
    tmp_path: Path, ascend_backend: BackendType, route: str, repacks: int, copies: int
) -> None:
    """One shared copy or one direct producer serves both pushes without a late repair."""
    probe = probe_path()
    source = tmp_path / "input.msgpack"
    is_a5 = ascend_backend == BackendType.Ascend950
    explicit_producer = route in ("direct", "padded")
    target = "Ascend950" if is_a5 else "Ascend910"
    with passes.PassContext([], enable_buffer_ir=False):
        manager = PassManager.get_strategy()
        split = manager.pass_names.index("InferTileMemorySpace") + 1
        snapshot = pipeline(manager.passes[:split]).run(Fanout)
        ir.serialize_to_file(snapshot, str(source))
        declared, ledger = materialize(probe, source, tmp_path / "declared.msgpack", target, "declared")
        ir.assert_structural_equal(snapshot, declared, enable_auto_mapping=True)
        if route == "declared":
            selected = declared
        elif route == "padded":
            _, plain = materialize(
                probe,
                source,
                tmp_path / "plain.msgpack",
                target,
                "forced",
                *_force_plain(ledger, direct=True),
            )
            selected, ledger = materialize(probe, source, tmp_path / "padded.msgpack", target, "solver")
            # Production scoring chooses the staggered result despite its
            # larger reservation. The same snapshot has a legal plain route.
            assert float(ledger["selection"][0][2]) < float(plain["selection"][0][2])
        else:
            selected, ledger = materialize(
                probe,
                source,
                tmp_path / "selected.msgpack",
                target,
                "forced",
                *_force_plain(ledger, direct=explicit_producer),
            )
        assert len(ledger["selected_copy"]) == copies
        if copies:
            assert ledger["selected_copy"][0][2] == "2"
        assert all(row[-1] == "ok" for row in ledger["capacity"])
        bundle, actual_vec = emit(selected, pipeline(manager.passes[split:]))
        pto = bundle.caller_source
        assert "pto.tmatmul " in pto
        pushes = [line for line in pto.splitlines() if "pto.tpush_to_aic(" in line]
        # Ascend910 specializes both lane branches, including the empty-lane
        # handshakes. Ascend950 emits the two ordinary pushes in one path.
        assert len(pushes) == (2 if is_a5 else 4)
        assert sum("pto.tmov " in line and line.count("loc=vec") == 2 for line in pto.splitlines()) == repacks
        assert len(bundle.helpers) == int(explicit_producer)
        if is_a5:
            (predicted_vec,) = [int(row[4]) for row in ledger["capacity"] if row[2] == "Vec"]
            # The allocator coalesces the ordinary output with the matrix input.
            # The explicit VF destination remains live alongside both inputs.
            assert 0 < actual_vec <= predicted_vec
            if explicit_producer:
                assert actual_vec == predicted_vec
                producer, _ = _producer_and_readers(ledger)
                (allocation,) = [
                    int(row[6]) for row in ledger["choice"] if row[0] == producer and row[3] == "1"
                ]
                assert allocation == _PLAIN_BYTES + (512 if route == "padded" else 0)
            assert all("dtype=f32, rows=128, cols=128" in push and "split = 0" in push for push in pushes)
            assert all("blayout=col_major, slayout=row_major, fractal=512" in push for push in pushes)
            assert pto.count("slot_size = 65536, slot_num = 2") == 2
            if route != "declared":
                assert pushes[0] == pushes[1]
        if find_ptoas_binary() is not None:
            cpp = pto_backend._compile_pto_module(pto, "fanout", str(tmp_path))
            assert cpp.count("TPUSH<") == len(pushes)
            if explicit_producer:
                adapter = bundle.helpers[0].adapter_symbol
                assert f"  {adapter}(" in cpp
