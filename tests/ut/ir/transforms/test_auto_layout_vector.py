# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check logical element and axis mappings after native layout selection."""

import csv
import subprocess
from pathlib import Path
from textwrap import indent

import pypto.language as pl
import pytest
from pypto import backend, ir, passes
from pypto.debug import torch_codegen
from pypto.pypto_core import ir as core_ir

from .auto_layout_test_utils import run_through_auto_layout

_TILE_RESHAPE = ir.get_op("tile.reshape").name
_TILE_SELS = ir.get_op("tile.sels").name


def _fifo_program(cols=64, op="mul", readers=1, bound="trips", nested=False):
    body = f"""
@pl.program
class Producer:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[128, {cols}], pl.FP16], scale: pl.Tensor[[1, {cols}], pl.FP16],
             b: pl.Tensor[[{cols}, 16], pl.FP16], y: pl.InOut[pl.Tensor[[{4160 * readers}, 16], pl.FP32]],
             trips: pl.Scalar[pl.INDEX]):
        with pl.spmd(1, name_hint="producer_fifo"):
            block = pl.tile.get_block_idx()
            rhs = pl.load(b, [0, block * 16], [{cols}, 16], target_memory=pl.Mem.Mat)
"""
    loop = f"""            for e in pl.range({bound}):
                a = pl.load(x, [(e % 2) * 64, 0], [64, {cols}], target_memory=pl.Mem.Vec)
                s = pl.load(scale, [0, 0], [1, {cols}], target_memory=pl.Mem.Vec)
                v = pl.col_expand_{op}(a, s)
                m = pl.move(v, pl.Mem.Mat)
                pl.store(pl.matmul(m, rhs), [e * 64, 0], y)
"""
    if readers == 2:
        loop += """
                m2 = pl.move(v, pl.Mem.Mat)
                pl.store(pl.matmul(m2, rhs), [(65 + e) * 64, 0], y)
"""
    if nested:
        loop = "            for outer in pl.range(2):\n" + indent(loop, "    ")
    return pl.parse_program(body + loop + "        return y\n")


def _capture_before_auto_layout(tmp_path, program):
    probe = Path(__file__).resolve().parents[4] / "build/tests/ut/cpp/auto_layout_solver"
    if not probe.is_file():
        pytest.skip("Build the standalone auto_layout_solver target for the probe test")

    prefix = passes.PassPipeline()
    for step in ir.PassManager.get_strategy(ir.OptimizationStrategy.AutoLayout).passes:
        if step.get_name() == "AutoLayout":
            break
        prefix.add_pass(step)
    else:
        pytest.fail("AutoLayout is missing from the pipeline")
    capture = tmp_path / "before.msgpack"
    capture.write_bytes(core_ir.serialize(prefix.run(program)))
    return probe, capture


def _parity_records(output, kind):
    lines = output.splitlines()
    columns = next(line.split("\t")[1:] for line in lines if line.startswith(f"#{kind}\t"))
    rows = (line.split("\t")[1:] for line in lines if line.startswith(f"{kind}\t"))
    return [dict(zip(columns, row, strict=True)) for row in rows]


@pytest.fixture
def vec_to_mat_probe_capture(tmp_path, ascend_backend, request):
    """Export the dynamic FIFO fixture before layout selection."""
    return _capture_before_auto_layout(tmp_path, _fifo_program(**getattr(request, "param", {})))


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_private_transpose_price_uses_consumer_lifetime(tmp_path, ascend_backend):
    # The other 64 KiB load dies before the DN store in both orders. Its
    # lifetime affects the space at the write, where a shared copy would go.
    def price(release_first):
        write = "changed = pl.tile.write(b, [0, 0], pl.const(1.0, pl.FP32))"
        release = "z = pl.store(a, [0, 0], z)"
        first, second = (release, write) if release_first else (write, release)
        program = pl.parse_program(f"""
@pl.program
class PrivateTranspose:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64, 256], pl.FP32], y: pl.Tensor[[64, 256], pl.FP32],
               z: pl.Out[pl.Tensor[[64, 256], pl.FP32]],
               out: pl.Out[pl.Tensor[[64, 256], pl.FP32,
                                     pl.TensorView(stride=[1, 64], layout=pl.TensorLayout.DN)]]):
        a = pl.load(x, [0, 0], [64, 256], target_memory=pl.Mem.Vec)
        b = pl.load(y, [0, 0], [64, 256], target_memory=pl.Mem.Vec)
        {first}
        {second}
        out = pl.store(changed, [0, 0], out)
""")
        probe, capture = _capture_before_auto_layout(tmp_path, program)
        cmd = [str(probe), str(capture), "--backend", "a5"]
        output = subprocess.check_output([*cmd, "--dump-parity", "--solver-mode", "auto"], text=True)
        (adapter,) = _parity_records(output, "private_conversion")
        (store,) = [
            row
            for row in _parity_records(output, "candidate")
            if row["op_id"] == adapter["op_id"] and row["config"] == adapter["config"]
        ]
        assert store["op_name"] == "tile.store"
        assert _parity_records(output, "result")[0]["status"] == "feasible"
        diagnostics = subprocess.check_output([*cmd, "--dump-operation-costs"], text=True)
        rows = csv.DictReader(diagnostics.splitlines(), delimiter="\t")
        (private,) = [row for row in rows if row["owner"] == "private-input"]
        assert float(private["legacy_cycles"]) == 512
        return float(store["cycles_per_invocation"])

    assert price(False) == price(True) == pytest.approx(512 + 65536 / 192)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("vec_to_mat_probe_capture", [{"cols": 144, "nested": True}], indirect=True)
def test_nested_fifo_keeps_unranked_estimate(vec_to_mat_probe_capture):
    probe, capture = vec_to_mat_probe_capture
    output = subprocess.check_output([str(probe), "explain-vec-to-mat", str(capture)], text=True)
    rows = list(csv.DictReader(output.splitlines(), delimiter="\t"))
    assert all(not row["objective_tiebreak"] for row in rows)
    (selected,) = [row for row in rows if row["selection"] == "selected"]
    assert (selected["route"], selected["writeback"]) == ("row-plus-one", "verified-ir")


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("vec_to_mat_probe_capture", [{"cols": 144, "readers": 2}], indirect=True)
def test_shared_fifo_writer_capacity(vec_to_mat_probe_capture):
    probe, capture = vec_to_mat_probe_capture
    # Nine 32-byte panel rows must fit throughout the shared writer's lifetime.
    for limit, expected in [(37440, "register-row-plus-one"), (37152, "plain")]:
        output = subprocess.check_output(
            [str(probe), "explain-vec-to-mat", str(capture), "--vec-capacity-bytes", str(limit)],
            text=True,
        )
        rows = list(csv.DictReader(output.splitlines(), delimiter="\t"))
        selected = [r for r in rows if r["selection"] == "selected"]
        assert [(r["route"], r["writeback"]) for r in selected] == [(expected, "verified-ir")] * 2
        if limit == 37440:
            assert all(r["objective_tiebreak"] == "padded-register" for r in selected)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("cols", "op", "readers", "bound", "direct"),
    [
        (144, "mul", 1, "trips", True),
        (144, "add", 1, "trips", True),
        (144, "mul", 2, "trips", True),
        (144, "add", 1, "64", True),
        (144, "mul", 2, "64", True),
        (144, "add", 1, "1", False),
        (144, "add", 2, "trips", False),
        (128, "add", 1, "trips", False),
    ],
)
def test_fp16_fifo_writer(tmp_path, ascend_backend, cols, op, readers, bound, direct):
    ir.compile(
        _fifo_program(cols, op, readers, bound),
        backend_type=ascend_backend,
        strategy=ir.OptimizationStrategy.AutoLayout,
        output_dir=str(tmp_path),
        skip_ptoas=True,
    )
    lines = (tmp_path / "kernels" / "producer_fifo.pto").read_text().splitlines()
    pushes = [line for line in lines if "pto.tpush_to_aic(" in line]
    assert len(pushes) == readers
    # A shared writer produces one value and still performs both pushes.
    (value,) = {line.split("pto.tpush_to_aic(")[1].split(" :")[0] for line in pushes}
    copies = [line for line in lines if "pto.tmov ins(" in line and f"outs({value} :" in line]
    assert len(copies) == int(not direct)
    if direct:
        assert all("compact=2" in line for line in pushes)
        (pointer,) = [line.split()[0] for line in lines if f"pto.tile_buf_addr {value} :" in line]
        # The 128-column main store and 16-column tail write the pushed tile.
        stores = [line for line in lines if "pto.vmi.vstore " in line and f", {pointer}[" in line]
        assert len(stores) == 2


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_explain_vec_to_mat_probe(vec_to_mat_probe_capture):
    probe, capture = vec_to_mat_probe_capture

    def explain(*args):
        return subprocess.check_output([str(probe), "explain-vec-to-mat", str(capture), *args], text=True)

    def routes(output):
        rows = csv.DictReader(output.splitlines(), delimiter="\t")
        return {
            row["route"]: (row["availability"], row["selection"], row["reason"], row["writeback"])
            for row in rows
        }

    ordinary = explain()
    assert ordinary == explain()
    choices = routes(ordinary)
    assert choices["direct"] == ("missing", "", "no-legal-candidate-for-pitch", "")
    assert choices["register-nz"] == ("legal-estimate", "alternative", "higher-cost-with-current-peers", "")
    assert choices["plain"] == ("legal-priced", "alternative", "higher-cost-with-current-peers", "")
    assert choices["row-plus-one"] == ("legal-priced", "selected", "", "verified-ir")
    limited = routes(explain("--vec-capacity-bytes", "16500"))
    assert limited["row-plus-one"] == ("legal-priced", "alternative", "capacity-with-current-peers", "")
    assert limited["plain"] == ("legal-priced", "selected", "", "verified-ir")


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_auto_layout_parity_probe(vec_to_mat_probe_capture, tmp_path):
    probe, capture = vec_to_mat_probe_capture

    def run(*args, input_path=capture):
        return subprocess.run(
            [str(probe), str(input_path), "--backend", "a5", "--dump-parity", *args],
            check=True,
            capture_output=True,
            text=True,
        )

    ordinary = run()
    timed = run("--time-parity")
    assert ordinary.stdout == run().stdout == timed.stdout
    assert ordinary.stderr == ""
    assert [line.split("\t")[:2] for line in timed.stderr.splitlines()] == [
        ["phase", "mode"],
        ["extract", ""],
        ["solve", "dp"],
        ["solve", "greedy"],
        ["solve", "greedy_fm"],
        ["solve", "auto"],
    ]
    candidates = {(row["op_id"], row["config"]): row for row in _parity_records(ordinary.stdout, "candidate")}
    for row in _parity_records(ordinary.stdout, "selection"):
        candidate = candidates[row["op_id"], row["config"]]
        assert row["effective_cycles"] == candidate["effective_cycles"]
        assert 0 <= float(candidate["included_issue_cycles"]) <= float(candidate["cycles_per_invocation"])

    results = _parity_records(ordinary.stdout, "result")
    assert [row["mode"] for row in results] == ["dp", "greedy", "greedy_fm", "auto"]
    for row in results:
        assert row["status"] == "feasible"
        assert float(row["total_cycles"]) == float(row["operator_cycles"]) + float(row["conversion_cycles"])
    # This single-reader repack is private. Its cost is already in the owning
    # candidate and should not appear as a shared conversion in the objective.
    candidates_with_private_copies = {
        (row["op_id"], row["config"]) for row in _parity_records(ordinary.stdout, "private_conversion")
    }
    assert any(
        (row["op_id"], row["config"]) in candidates_with_private_copies
        for row in _parity_records(ordinary.stdout, "selection")
    )
    assert _parity_records(ordinary.stdout, "conversion") == []

    rewritten = tmp_path / "selected.msgpack"
    selected = run("--solver-mode", "auto", "--write-priced-ir", str(rewritten)).stdout
    assert _parity_records(selected, "result") == [results[-1]]
    assert rewritten.is_file()

    @pl.program
    class ReservedPipe:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            storage = pl.reserve_buffer(name="pipe", size=2048)
            pl.aiv_initialize_pipe(storage, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024, slot_num=2)
            tile = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            return pl.tile.store(tile, [0, 0], out)

    # This authored reservation exceeds a single byte for every assignment.
    blocked_capture = tmp_path / "reserved_pipe.msgpack"
    blocked_capture.write_bytes(core_ir.serialize(ReservedPipe))
    blocked_output = tmp_path / "blocked.msgpack"
    blocked = run(
        "--solver-mode",
        "auto",
        "--vec-capacity-bytes",
        "1",
        "--write-priced-ir",
        str(blocked_output),
        input_path=blocked_capture,
    )
    (result,) = _parity_records(blocked.stdout, "result")
    assert result["status"] == "blocked"
    assert result["termination"] == "vec_pipe_capacity"
    assert _parity_records(blocked.stdout, "selection")
    assert _parity_records(blocked.stdout, "issue")
    assert any(
        int(row["mandatory_bytes"]) > int(row["capacity_bytes"])
        for row in _parity_records(blocked.stdout, "vec")
    )
    assert not blocked_output.exists()


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("epochs", "padded"), [(15, True), (16, False), (64, False)])
def test_explicit_shared_repack_pitch(tmp_path, ascend_backend, epochs, padded):
    # A standalone AIV cannot know the Cube credit schedule. The unresolved
    # rank must emit a single plain copy shared across all four Mat writes.
    body = f"""
@pl.program
class Probe:
    @pl.function(type=pl.FunctionType.AIV)
    def insert(self, x: pl.Tensor[[128, 64], pl.BF16]):
        for epoch in pl.range({epochs}):
            src = pl.tile.load(x, [(epoch % 2) * 64, 0], [64, 64], target_memory=pl.Mem.Vec)
"""
    for slot in range(4):
        tile = (
            f'pl.Tile[[64, 64], pl.BF16, pl.MemRef("slots", slots=4)[{slot}], pl.Mem.Mat, '
            "pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512)]"
        )
        body += f"""
            dst{slot}: {tile} = pl.tile.create([64, 64], dtype=pl.BF16, target_memory=pl.Mem.Mat)
            write{slot}: {tile} = pl.tile.assemble(dst{slot}, src, [0, 0])
"""
    ir.compile(
        pl.parse_program(body),
        backend_type=ascend_backend,
        strategy=ir.OptimizationStrategy.AutoLayout,
        output_dir=str(tmp_path),
        skip_ptoas=True,
    )
    lines = next(tmp_path.rglob("*.pto")).read_text().splitlines()
    (move,) = [line for line in lines if "pto.tmov " in line]
    value, descriptor = move.split("outs(", 1)[1].split(" :", 1)
    assert ("compact=2" in descriptor) == padded
    inserts = [line for line in lines if "pto.tinsert " in line]
    assert len(inserts) == 4
    for line in inserts:
        source = line.split("outs(", 1)[0]
        assert f"ins({value}," in source
        assert ("compact=2" in source) == padded


def test_each_store_uses_its_own_destination_layout(ascend_backend):
    @pl.program
    class Stores:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[32, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            dn: pl.Out[
                pl.Tensor[[32, 32], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)]
            ],
        ):
            data = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            mask = pl.tile.tri(0, [32, 32], dtype=pl.FP32)
            out = pl.store(mask, [0, 0], out)
            dn = pl.store(data, [0, 0], dn)

    body = next(iter(run_through_auto_layout(Stores).functions.values())).body
    assert isinstance(body, ir.SeqStmts)
    layouts = []
    for stmt in body.stmts:
        if isinstance(stmt, (ir.AssignStmt, ir.EvalStmt)):
            call = stmt.value if isinstance(stmt, ir.AssignStmt) else stmt.expr
            if isinstance(call, ir.Call) and call.op.name == ir.get_op("tile.store").name:
                tile = call.args[0].type
                assert isinstance(tile, ir.TileType)
                layouts.append(tile.get_effective_tile_view().blayout)
    assert layouts == [ir.TileLayout.row_major, ir.TileLayout.col_major]


def test_shape_changing_reshape_preserves_flat_element_order(ascend_backend):
    @pl.program
    class Reshape:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            x: pl.Tensor[[32, 32], pl.FP32, pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)],
            out: pl.Out[
                pl.Tensor[[16, 64], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)]
            ],
        ) -> pl.Tensor[[16, 64], pl.FP32, pl.TensorView(stride=[1, 16], layout=pl.TensorLayout.DN)]:
            tile = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            result = pl.tile.reshape(tile, [16, 64])
            return pl.store(result, [0, 0], out)

    body = next(iter(run_through_auto_layout(Reshape).functions.values())).body
    assert isinstance(body, ir.SeqStmts)
    call = next(
        s.value
        for s in body.stmts
        if isinstance(s, ir.AssignStmt) and isinstance(s.value, ir.Call) and s.value.op.name == _TILE_RESHAPE
    )
    src = call.args[0].type
    dst = call.type
    assert isinstance(src, ir.TileType) and isinstance(dst, ir.TileType)
    src_col = src.get_effective_tile_view().blayout == ir.TileLayout.col_major
    dst_col = dst.get_effective_tile_view().blayout == ir.TileLayout.col_major
    for row in range(16):
        for col in range(64):
            offset = col * 16 + row if dst_col else row * 64 + col
            input_value = (offset % 32) * 32 + offset // 32 if src_col else offset
            assert input_value == row * 64 + col


def test_two_row_reductions_preserve_logical_axis(tmp_path, ascend_backend):
    @pl.program
    class Reduce:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self, x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 1], pl.FP32]]
        ) -> pl.Tensor[[32, 1], pl.FP32]:
            tile = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            scratch = pl.tile.create([32, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            row = pl.tile.row_sum(tile, scratch)
            scratch2 = pl.tile.create([32, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            twice = pl.tile.row_sum(row, scratch2)
            return pl.store(twice, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 1], pl.FP32]]
        ) -> pl.Tensor[[32, 1], pl.FP32]:
            return self.kernel(x, out)

    ir.compile(
        Reduce,
        strategy=ir.OptimizationStrategy.AutoLayout,
        backend_type=backend.BackendType.Ascend910,
        skip_ptoas=True,
        output_dir=str(tmp_path),
    )
    pto = next(tmp_path.rglob("*.pto")).read_text()
    store = next(line for line in pto.splitlines() if "pto.tstore" in line)
    assert "rows=32, cols=1," in store

    torch = pytest.importorskip("torch")
    scope = {}
    exec(torch_codegen(run_through_auto_layout(Reduce), check_shapes=True), scope)
    data = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    output = torch.full((32, 1), -777.0)
    scope["main"](data, output)
    torch.testing.assert_close(output, data.sum(dim=1, keepdim=True))


def test_sels_keeps_packed_predicate_geometry(ascend_backend):
    @pl.program
    class Select:
        @pl.function(type=pl.FunctionType.InCore)
        def producer(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            w: pl.Tensor[[16, 16], pl.FP16],
            dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            a = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            b = pl.load(w, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            return pl.store(pl.matmul(a, b), [0, 0], dst)

        @pl.function(type=pl.FunctionType.InCore)
        def select(
            self, src: pl.Tensor[[16, 16], pl.FP32], dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            data = pl.load(src, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            mask = pl.tile.full([16, 16], dtype=pl.INT32, value=1)
            scratch = pl.tile.full([16, 16], dtype=pl.FP32, value=0.0)
            result = pl.tile.sels(mask, data, scratch, -1.0)
            return pl.store(result, [0, 0], dst)

        @pl.function(type=pl.FunctionType.InCore)
        def consume(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            w: pl.Tensor[[16, 16], pl.FP32],
            dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            a = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            b = pl.load(w, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            return pl.store(pl.matmul(a, b), [0, 0], dst)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            y: pl.Tensor[[16, 16], pl.FP16],
            w: pl.Tensor[[16, 16], pl.FP32],
            dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            t = pl.tensor.create([16, 16], dtype=pl.FP32)
            u = pl.tensor.create([16, 16], dtype=pl.FP32)
            t = self.producer(x, y, t)
            u = self.select(t, u)
            return self.consume(u, w, dst)

    kernel = run_through_auto_layout(Select).get_function("select")
    assert kernel is not None
    body = kernel.body
    assert isinstance(body, ir.SeqStmts)
    selected = next(
        s.value
        for s in body.stmts
        if isinstance(s, ir.AssignStmt) and isinstance(s.value, ir.Call) and s.value.op.name == _TILE_SELS
    )
    # The constant 1 selects the first column of each 32-element group per logical row.
    # Treating each INT32 word as an ordinary NZ element changes which bits apply.
    for operand in selected.args[:2]:
        tile = operand.type
        assert isinstance(tile, ir.TileType)
        assert [dim.value for dim in tile.shape if isinstance(dim, ir.ConstInt)] == [16, 16]
        view = tile.get_effective_tile_view()
        assert (view.blayout, view.slayout) == (ir.TileLayout.row_major, ir.TileLayout.none_box)


@pytest.mark.parametrize("to_dn", [True, False])
def test_rectangular_matrix_conversion_permutes_storage(tmp_path, ascend_backend, to_dn):
    dense = "pl.Tensor[[32,64], pl.FP32]"
    column = "pl.Tensor[[32,64], pl.FP32, pl.TensorView(stride=[1,32], layout=pl.TensorLayout.DN)]"
    source, target = (dense, column) if to_dn else (column, dense)
    program = pl.parse(
        f"""
@pl.program
class CopyMatrix:
    @pl.function(type=pl.FunctionType.InCore)
    def copy(self, x: {source}, out: pl.Out[{target}]) -> {target}:
        value = pl.load(x, [0,0], [32,64], target_memory=pl.Mem.Vec)
        return pl.store(value, [0,0], out)
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: {source}, out: pl.Out[{target}]) -> {target}:
        return self.copy(x, out)
""",
        filename=__file__,
    )
    assert isinstance(program, ir.Program)
    ir.compile(
        program,
        strategy=ir.OptimizationStrategy.AutoLayout,
        backend_type=backend.BackendType.Ascend910,
        skip_ptoas=True,
        output_dir=str(tmp_path),
    )
    # Vec TMOV copies corresponding physical bytes. Changing a flat matrix's
    # major axis therefore needs a physical permutation in the generated kernel.
    pto = next(tmp_path.rglob("*.pto")).read_text()
    assert "pto.ttrans " in pto
    torch = pytest.importorskip("torch")
    data = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64)
    output = torch.full_like(data, -1)
    namespace = {}
    exec(torch_codegen(run_through_auto_layout(program), check_shapes=True), namespace)
    namespace["main"](data, output)
    torch.testing.assert_close(output, data)


@pytest.mark.parametrize(
    ("mutation", "source_dn"),
    [
        ("none", False),
        ("direct", False),
        ("branch", False),
        ("write_result", False),
        ("direct", True),
        ("branch", True),
    ],
)
def test_vec_conversion_reads_the_current_backing(tmp_path, ascend_backend, mutation, source_dn):
    nd = "pl.Tensor[[32,64], pl.FP32]"
    dn = "pl.Tensor[[32,64], pl.FP32, pl.TensorView(stride=[1,32], layout=pl.TensorLayout.DN)]"
    source = dn if source_dn else nd
    alias = (
        "pl.tile.write(a, [0,0], pl.const(0.0, pl.FP32))"
        if mutation == "write_result"
        else "pl.tile.reshape(a, [32,64])"
    )
    observed = "alias" if mutation == "write_result" else "a"
    update = {
        "none": "        changed = alias",
        "direct": "        changed = pl.tile.assemble(a, patch_tile, [8, 0])",
        "write_result": "        changed = pl.tile.assemble(a, patch_tile, [8, 0])",
        "branch": """        if replace:
            changed = pl.tile.assemble(alias, patch_tile, [8, 0])
        else:
            changed = alias""",
    }[mutation]
    program = pl.parse(
        f"""
@pl.program
class BackingReads:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        x: {source},
        patch: pl.Tensor[[8,64], pl.FP32],
        replace: pl.Scalar[pl.BOOL],
        before: pl.Out[{dn}],
        after: pl.Out[{dn}],
        final: pl.Out[pl.Tensor[[32,64], pl.FP32]],
    ) -> pl.Tensor[[32,64], pl.FP32]:
        a = pl.load(x, [0,0], [32,64], target_memory=pl.Mem.Vec)
        alias = {alias}
        patch_tile = pl.load(patch, [0,0], [8,64], target_memory=pl.Mem.Vec)
        before = pl.store({observed}, [0,0], before)
{update}
        after = pl.store({observed}, [0,0], after)
        return pl.store(changed, [0,0], final)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: {source},
        patch: pl.Tensor[[8,64], pl.FP32],
        replace: pl.Scalar[pl.BOOL],
        before: pl.Out[{dn}],
        after: pl.Out[{dn}],
        final: pl.Out[pl.Tensor[[32,64], pl.FP32]],
    ) -> pl.Tensor[[32,64], pl.FP32]:
        return self.kernel(x, patch, replace, before, after, final)
""",
        filename=__file__,
    )
    assert isinstance(program, ir.Program)
    ir.compile(
        program,
        strategy=ir.OptimizationStrategy.AutoLayout,
        backend_type=backend.BackendType.Ascend910,
        skip_ptoas=True,
        output_dir=str(tmp_path),
    )
    pto = next(tmp_path.rglob("*.pto")).read_text()
    instructions = [
        line.split(maxsplit=1)[0]
        for line in pto.splitlines()
        if line.lstrip().startswith(("pto.ttrans ", "pto.tstore ", "pto.tinsert "))
    ]
    # A mutable backing needs a fresh transpose after TINSERT writes the patch.
    expected = ["pto.ttrans", "pto.tstore"]
    if mutation != "none":
        expected.extend(["pto.tinsert", "pto.ttrans"])
    expected.extend(["pto.tstore", "pto.tstore"])
    if source_dn:
        expected.insert(0, "pto.ttrans")  # Initialize the row-major mutable backing from a DN load.
    assert instructions == expected

    torch = pytest.importorskip("torch")
    namespace = {}
    exec(torch_codegen(run_through_auto_layout(program), check_shapes=True), namespace)
    data = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64)
    if source_dn:
        data = data.T.contiguous().T
    patch = torch.full((8, 64), -42.0)
    for replace in [True, False] if mutation == "branch" else [True]:
        before = torch.empty_strided((32, 64), (1, 32), dtype=torch.float32)
        after = torch.empty_like(before)
        final = torch.empty_like(data)
        namespace["main"](data, patch, replace, before, after, final)
        expected_data = data.clone()
        if mutation in {"direct", "write_result"} or (mutation == "branch" and replace):
            expected_data[8:16] = patch
        torch.testing.assert_close(before, data)
        torch.testing.assert_close(after, expected_data)
        torch.testing.assert_close(final, expected_data)
