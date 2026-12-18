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
from textwrap import indent

import pypto.language as pl
import pytest
from pypto import backend, ir, passes
from pypto.backend.pto_backend import generate
from pypto.debug import torch_codegen
from pypto.pypto_core import ir as core_ir

from .auto_layout_test_utils import run_through_auto_layout

_TILE_RESHAPE = ir.get_op("tile.reshape").name
_TILE_SELS = ir.get_op("tile.sels").name


@pytest.fixture
def capture_auto_layout_probe(tmp_path, auto_layout_probe, capture_before_auto_layout):
    def capture(program):
        return auto_layout_probe, capture_before_auto_layout(program, tmp_path / "before.msgpack")

    return capture


def _parity_records(output, kind):
    lines = output.splitlines()
    columns = next(line.split("\t")[1:] for line in lines if line.startswith(f"#{kind}\t"))
    rows = (line.split("\t")[1:] for line in lines if line.startswith(f"{kind}\t"))
    return [dict(zip(columns, row, strict=True)) for row in rows]


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_private_transpose_price_uses_consumer_lifetime(ascend_backend, capture_auto_layout_probe):
    # The other 64 KiB load dies before the DN store in both orders. Its
    # lifetime affects the space at the write, where a shared copy would go.
    # 64 x 256 FP32 scatters at a 256-byte indexed pitch, four repeats per row.
    transpose = 32 + 2.5 * 64 * 4 + 64 * 256
    expected = transpose + 65536 / 192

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
        probe, capture = capture_auto_layout_probe(program)
        cmd = [str(probe), str(capture), "--backend", "a5"]
        # The read needs the 64 KiB backing, a 64 KiB destination and 64 KiB
        # of TTRANS scratch. Those allocations fit at the read in both orders.
        peak = 3 * 65536
        output = subprocess.check_output(
            [*cmd, "--dump-parity", "--solver-mode", "auto", "--vec-capacity-bytes", str(peak)],
            text=True,
        )
        (adapter,) = _parity_records(output, "private_conversion")
        (store,) = [
            row
            for row in _parity_records(output, "candidate")
            if row["op_id"] == adapter["op_id"] and row["config"] == adapter["config"]
        ]
        assert store["op_name"] == "tile.store"
        assert _parity_records(output, "result")[0]["status"] == "feasible"
        assert not _parity_records(output, "conversion")
        (region,) = _parity_records(output, "vec")
        assert int(region["peak_bytes"]) == peak
        diagnostics = subprocess.check_output([*cmd, "--dump-costs"], text=True)
        candidates = csv.DictReader(diagnostics.splitlines(), delimiter="\t")
        assert any(
            row["op_id"] == store["op_id"] and float(row["cycles_per_invocation"]) == pytest.approx(expected)
            for row in candidates
        )
        return float(store["cycles_per_invocation"])

    assert price(False) == price(True) == pytest.approx(expected)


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


def _vec_conversion_reads_program(mutation, source_dn):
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
    ):
        a = pl.load(x, [0,0], [32,64], target_memory=pl.Mem.Vec)
        alias = {alias}
        patch_tile = pl.load(patch, [0,0], [8,64], target_memory=pl.Mem.Vec)
        before = pl.store({observed}, [0,0], before)
{update}
        after = pl.store({observed}, [0,0], after)
        final = pl.store(changed, [0,0], final)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        x: {source},
        patch: pl.Tensor[[8,64], pl.FP32],
        replace: pl.Scalar[pl.BOOL],
        before: pl.Out[{dn}],
        after: pl.Out[{dn}],
        final: pl.Out[pl.Tensor[[32,64], pl.FP32]],
    ):
        self.kernel(x, patch, replace, before, after, final)
""",
        filename=__file__,
    )
    assert isinstance(program, ir.Program)
    return program


def test_private_load_transpose_price_uses_native_load(ascend_backend, capture_auto_layout_probe):
    program = _vec_conversion_reads_program("direct", source_dn=True)
    probe, capture = capture_auto_layout_probe(program)
    cmd = [str(probe), str(capture), "--backend", "a2a3"]
    output = subprocess.check_output([*cmd, "--dump-parity", "--solver-mode", "auto"], text=True)
    (adapter,) = [row for row in _parity_records(output, "private_conversion") if row["slot"] == ""]
    (load,) = [
        row
        for row in _parity_records(output, "candidate")
        if (row["op_id"], row["config"]) == (adapter["op_id"], adapter["config"])
    ]
    assert load["op_name"] == "tile.load"
    assert load["input_layouts"] == "DN"
    assert adapter["source_layout"].startswith("flat_col_major/")
    assert adapter["target_layout"] == load["output_layout"]
    assert load["output_layout"].startswith("flat_row_major/")
    assert float(load["included_issue_cycles"]) == 0
    transfer_bytes = 32 * 64 * 4
    transpose_cycles = 2 * transfer_bytes / 256
    assert float(load["cycles_per_invocation"]) == pytest.approx(transfer_bytes / 192 + transpose_cycles)
    assert any(
        (row["op_id"], row["config"]) == (load["op_id"], load["config"])
        for row in _parity_records(output, "selection")
    )
    diagnostics = subprocess.check_output([*cmd, "--dump-costs"], text=True)
    candidates = csv.DictReader(diagnostics.splitlines(), delimiter="\t")
    assert any(
        row["op_id"] == load["op_id"]
        and float(row["cycles_per_invocation"]) == pytest.approx(transfer_bytes / 192 + transpose_cycles)
        for row in candidates
    )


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
    program = _vec_conversion_reads_program(mutation, source_dn)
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
    for reader in range(1, readers):
        loop += f"""
                m{reader + 1} = pl.move(v, pl.Mem.Mat)
                pl.store(pl.matmul(m{reader + 1}, rhs), [({65 * reader} + e) * 64, 0], y)
"""
    if nested:
        loop = "            for outer in pl.range(2):\n" + indent(loop, "    ")
    return pl.parse_program(body + loop + "        return y\n")


def _lower_after_auto_layout(capture, output_dir):
    suffix = passes.PassPipeline()
    after_layout = False
    for step in ir.PassManager.get_strategy(ir.OptimizationStrategy.AutoLayout).passes:
        if after_layout:
            suffix.add_pass(step)
        elif step.get_name() == "AutoLayout":
            after_layout = True
    assert after_layout
    selected = core_ir.deserialize(capture.read_bytes())
    assert isinstance(selected, core_ir.Program)
    return generate(suffix.run(selected), str(output_dir), skip_ptoas=True)


@pytest.fixture
def vec_to_mat_probe_capture(ascend_backend, request, capture_auto_layout_probe):
    """Export the dynamic FIFO fixture before layout selection."""
    return capture_auto_layout_probe(_fifo_program(**getattr(request, "param", {})))


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("routes", "writer"),
    [
        (None, "rint"),
        (None, "floor"),
        (None, "mutated"),
        (("plain-private", "plain-private"), "rint"),
        (("plain-private", "row-plus-one-private"), "rint"),
        (("row-plus-one-private", "plain-private"), "rint"),
        (("register-nz", "register-nz"), "rint"),
        (("register-row-plus-one", "register-row-plus-one"), "rint"),
        (("register-nz", "register-row-plus-one"), "rint"),
        (("register-row-plus-one", "register-nz"), "rint"),
        (("register-row-plus-one", "row-plus-one-private"), "rint"),
        (("row-plus-one-private", "register-row-plus-one"), "rint"),
    ],
)
def test_shared_kernel_verifies_each_handoff_site(
    tmp_path, ascend_backend, capture_auto_layout_probe, routes, writer
):
    cast_mode = "floor" if writer == "floor" else "rint"
    mutate = writer == "mutated"

    @pl.program
    class TwoBindings:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            x: pl.Tensor[[32, 128], pl.BF16],
            weight: pl.Tensor[[128, 128], pl.INT8],
            scale: pl.Tensor[[1, 128], pl.FP32],
            out: pl.Out[pl.Tensor[[32, 128], pl.FP32]],
        ) -> pl.Tensor[[32, 128], pl.FP32]:
            a = pl.load(x, [0, 0], [32, 128], target_memory=pl.Mem.Mat)
            w = pl.load(weight, [0, 0], [128, 128], target_memory=pl.Mem.Vec)
            s = pl.load(scale, [0, 0], [1, 128], target_memory=pl.Mem.Vec)
            half = pl.tile.cast(w, target_type=pl.FP16, mode="round")
            full = pl.tile.cast(half, target_type=pl.FP32, mode="round")
            dequantized = pl.tile.col_expand_mul(full, s)
            v = pl.tile.cast(dequantized, target_type=pl.BF16, mode=cast_mode)
            if mutate:
                pl.tile.write(v, [0, 0], pl.const(0.0, pl.BF16))
            b = pl.move(v, pl.Mem.Right)
            return pl.store(pl.matmul(a, b), [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[32, 128], pl.BF16],
            w0: pl.Tensor[[128, 128], pl.INT8],
            s0: pl.Tensor[[1, 128], pl.FP32],
            w1: pl.Tensor[[128, 128], pl.INT8],
            s1: pl.Tensor[[1, 128], pl.FP32],
            out0: pl.Out[pl.Tensor[[32, 128], pl.FP32]],
            out1: pl.Out[pl.Tensor[[32, 128], pl.FP32]],
        ) -> tuple[pl.Tensor[[32, 128], pl.FP32], pl.Tensor[[32, 128], pl.FP32]]:
            first = self.kernel(x, w0, s0, out0)
            second = self.kernel(x, w1, s1, out1)
            return first, second

    probe, capture = capture_auto_layout_probe(TwoBindings)
    rewritten = tmp_path / "selected.msgpack"
    output = subprocess.check_output(
        [str(probe), "explain-vec-to-mat", str(capture), "--write-priced-ir", str(rewritten)],
        text=True,
        timeout=120,
    )
    report = list(csv.DictReader(output.splitlines(), delimiter="\t"))
    selected = [row for row in report if row["selection"] == "selected"]
    assert len({row["op_id"] for row in selected}) == 2
    assert {row["writeback"] for row in selected} <= (
        {"verified-ir"} if writer == "rint" else {"verified-ir", "backend-or-baseline"}
    )
    assert len({row["route"] for row in selected}) == 1
    for site in selected:
        writers = [
            row for row in report if row["op_id"] == site["op_id"] and row["route"].startswith("register-")
        ]
        assert {row["route"] for row in writers} == {"register-nz", "register-row-plus-one"}
        assert {row["availability"] for row in writers} == {
            "legal-estimate" if writer == "rint" else "missing"
        }
    if routes is not None:
        args = [f"{row['op_id']}={route}" for row, route in zip(selected, routes, strict=True)]
        # The force command verifies each of the assigned pitches in the emitted IR.
        subprocess.run(
            [str(probe), "force-vec-to-mat-sites", str(capture), str(rewritten), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    else:
        routes = tuple(row["route"] for row in selected)
    written = ir.deserialize_from_file(str(rewritten))
    assert isinstance(written, ir.Program)
    functions = {fn.name: fn for fn in written.functions.values()}
    main = functions["main"]
    assert isinstance(main.body, ir.SeqStmts)
    calls = [
        stmt.value.op.name
        for stmt in main.body.stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and isinstance(stmt.value.op, ir.GlobalVar)
    ]
    assert len(calls) == 2
    assert len(set(calls)) == len(set(routes))
    helpers = {fn.name for fn in functions.values() if fn.func_type == ir.FunctionType.VF}
    assert len(helpers) == len({route for route in routes if route.startswith("register-")})
    assert set(calls) == functions.keys() - helpers - {"main"}
    for callee, route in zip(calls, routes, strict=True):
        body = functions[callee].body
        assert isinstance(body, ir.SeqStmts)
        called_helpers = {
            stmt.value.op.name
            for stmt in body.stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and isinstance(stmt.value.op, ir.GlobalVar)
            and stmt.value.op.name in helpers
        }
        if route.startswith("register-"):
            (helper,) = called_helpers
            dest = functions[helper].params[-1].type
            assert isinstance(dest, ir.TileType)
            assert dest.get_effective_tile_view().compact == (
                ir.CompactMode.row_plus_one if route == "register-row-plus-one" else ir.CompactMode.null
            )
        else:
            assert not called_helpers


def _acc_pipe_candidates(capture_auto_layout_probe, program, target="a5"):
    probe, capture = capture_auto_layout_probe(program)
    parity = subprocess.check_output(
        [str(probe), str(capture), "--backend", target, "--dump-parity"], text=True
    )
    rows = [
        row
        for row in _parity_records(parity, "candidate")
        if row["op_name"] == "tile.move" and row["input_layouts"].startswith("acc_nz_1024/")
    ]
    assert rows
    return [row["output_layout"].split("/")[0] for row in rows]


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("pinned", [False, True])
def test_logical_transpose_selects_writeback_or_physical_copy(tmp_path, ascend_backend, pinned):
    layout = ", blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box" if pinned else ""
    program = pl.parse_program(f"""
@pl.program
class LogicalTranspose:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32, 64], pl.BF16], w: pl.Tensor[[64, 96], pl.BF16],
               out: pl.Out[pl.Tensor[[96, 32], pl.FP32]]):
        a = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        b = pl.load(w, [0, 0], [64, 96], target_memory=pl.Mem.Mat)
        acc = pl.matmul(a, b)
        data = pl.move(acc, pl.Mem.Vec{layout})
        result = pl.tile.transpose(data, 0, 1)
        out = pl.store(result, [0, 0], out)
""")
    rewritten = tmp_path / "selected.msgpack"
    rewritten.write_bytes(core_ir.serialize(run_through_auto_layout(program)))
    pto = _lower_after_auto_layout(rewritten, tmp_path / "lowered")["kernels/kernel.pto"]
    assert pto.count("pto.ttrans ") == int(pinned)
    assert pto.count("layout = nz2dn, quant = no_convert, relu = no_relu") == (0 if pinned else 2)
    if not pinned:
        assert pto.index("pto.treshape") < pto.index("pto.tstore") < pto.index("pto.tfree_from_aic")


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("write", ["", "data", "result"])
def test_transpose_alias_requires_immutable_storage(ascend_backend, write, capture_auto_layout_probe):
    update = f"changed = pl.tile.write({write}, [0, 0], pl.const(1.0, pl.FP32))" if write else ""
    program = pl.parse_program(f"""
@pl.program
class VectorTranspose:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32, 64], pl.FP32],
               out: pl.Out[pl.Tensor[[64, 32], pl.FP32,
                                     pl.TensorView(stride=[1, 64], layout=pl.TensorLayout.DN)]]):
        data = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        result = pl.tile.transpose(data, 0, 1)
        {update}
        out = pl.store(result, [0, 0], out)
""")
    probe, capture = capture_auto_layout_probe(program)
    parity = subprocess.check_output(
        [str(probe), str(capture), "--backend", "a5", "--dump-parity"], text=True
    )
    choices = [r for r in _parity_records(parity, "candidate") if r["op_name"] == "tile.transpose"]
    assert choices
    assert any(r["output_layout"].startswith("flat_col_major") for r in choices) == (not write)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("layout", ["implicit", "nd", "dn"])
def test_acc_to_vec_matches_dn_destination(tmp_path, ascend_backend, layout, capture_auto_layout_probe):
    # An authored ND is binding even though the output would prefer DN.
    kwargs = {
        "implicit": "",
        "nd": ", blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box",
        "dn": ", blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.none_box",
    }[layout]
    program = pl.parse_program(f"""
@pl.program
class AccPipe:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64, 64], pl.FP16], y: pl.Tensor[[64, 128], pl.FP16],
               z: pl.Out[pl.Tensor[[64, 128], pl.FP32,
                                   pl.TensorView(stride=[1, 64], layout=pl.TensorLayout.DN)]]):
        a = pl.load(x, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        b = pl.load(y, [0, 0], [64, 128], target_memory=pl.Mem.Mat)
        acc = pl.matmul(a, b)
        vec = pl.move(acc, pl.Mem.Vec{kwargs})
        z = pl.store(vec, [0, 0], z)
""")
    if layout == "implicit":
        assert _acc_pipe_candidates(capture_auto_layout_probe, program, "a2a3") == ["flat_row_major"]
    assert (
        _acc_pipe_candidates(capture_auto_layout_probe, program)
        == {
            "implicit": ["flat_row_major", "flat_col_major"],
            "nd": ["flat_row_major"],
            "dn": ["flat_col_major"],
        }[layout]
    )
    chosen = run_through_auto_layout(program)
    rewritten = tmp_path / "selected.msgpack"
    rewritten.write_bytes(core_ir.serialize(chosen))
    pto = _lower_after_auto_layout(rewritten, tmp_path / "lowered")["kernels/kernel.pto"]
    assert pto.count("layout = nz2dn, quant = no_convert, relu = no_relu") == (0 if layout == "nd" else 2)
    assert pto.count("pto.ttrans ") == int(layout == "nd")
    (pop,) = [line for line in pto.splitlines() if "pto.tpop_from_aic" in line]
    assert ("blayout=row_major" if layout == "nd" else "blayout=col_major") in pop


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("mode", ["shared", "bidirectional", "split"])
def test_shared_acc_pipe_keeps_ordinary_layout(tmp_path, ascend_backend, mode, capture_auto_layout_probe):
    setup = ""
    if mode == "bidirectional":
        source = (
            "v = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Vec)\n        a = pl.move(v, pl.Mem.Mat)"
        )
        consumer = "scaled = pl.tile.muls(acc, 2.0)\n        z = pl.store(scaled, [0, 0], z)"
    elif mode == "split":
        setup = 'pl.func_attr({"split_aiv": True})'
        source = "a = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)"
        consumer = (
            "vec = pl.move(acc, pl.Mem.Vec)\n        for _ in pl.split_aiv(2, mode=pl.SplitMode.NONE):"
            "\n            z = pl.store(vec, [0, 0], z)"
        )
    else:
        source = "a = pl.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)"
        consumer = (
            "other = pl.matmul(b, a)\n        scaled = pl.tile.add(acc, other)"
            "\n        z = pl.store(scaled, [0, 0], z)"
        )
    program = pl.parse_program(f"""
@pl.program
class SharedPipe:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32, 32], pl.FP16], y: pl.Tensor[[32, 32], pl.FP16],
               z: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        {setup}
        {source}
        b = pl.load(y, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        acc = pl.matmul(a, b)
        {consumer}
""")
    assert _acc_pipe_candidates(capture_auto_layout_probe, program) == ["flat_row_major"] * (
        2 if mode == "shared" else 1
    )
    rewritten = tmp_path / "selected.msgpack"
    rewritten.write_bytes(core_ir.serialize(run_through_auto_layout(program)))
    pto = _lower_after_auto_layout(rewritten, tmp_path / "lowered")["kernels/kernel.pto"]
    assert "acc_push_epilogue" not in pto
    pops = [line for line in pto.splitlines() if "pto.tpop_from_aic" in line]
    assert len(pops) == (2 if mode == "shared" else 1)
    assert all("blayout=row_major, slayout=none_box" in pop for pop in pops)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("pointwise", [False, True])
def test_acc_pipe_uses_native_nz_only_at_boxed_consumers(
    tmp_path, ascend_backend, pointwise, capture_auto_layout_probe
):
    # Repeated Mat reads favor a private NZ tensor. A native DMA store
    # accepts the boxed TPOP directly, but a flattened pointwise consumer
    # would require an illegal boxed-to-flat reshape.
    consume = "pl.tile.muls(acc, 2.0)" if pointwise else "pl.move(acc, pl.Mem.Vec)"
    program = pl.parse_program(f"""
@pl.program
class PrivateNZ:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64,64], pl.FP32], w: pl.Tensor[[64,64], pl.FP32],
               dst: pl.Out[pl.Tensor[[64,64], pl.FP32]]) -> pl.Tensor[[64,64], pl.FP32]:
        a = pl.load(x, [0,0], [64,64], target_memory=pl.Mem.Mat)
        b = pl.load(w, [0,0], [64,64], target_memory=pl.Mem.Mat)
        acc = pl.matmul(a, b)
        vec = {consume}
        return pl.store(vec, [0,0], dst)

    @pl.function(type=pl.FunctionType.InCore)
    def read(self, x: pl.Tensor[[64,64], pl.FP32], w: pl.Tensor[[64,64], pl.FP32],
             dst: pl.Out[pl.Tensor[[64,64], pl.FP32]]) -> pl.Tensor[[64,64], pl.FP32]:
        a = pl.load(x, [0,0], [64,64], target_memory=pl.Mem.Mat)
        b = pl.load(w, [0,0], [64,64], target_memory=pl.Mem.Mat)
        return pl.store(pl.matmul(a,b), [0,0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[64,64], pl.FP32], w: pl.Tensor[[64,64], pl.FP32],
             dst: pl.Out[pl.Tensor[[64,64], pl.FP32]]) -> pl.Tensor[[64,64], pl.FP32]:
        mid = pl.tensor.create([64,64], dtype=pl.FP32)
        mid = self.kernel(x,w,mid)
        for i in pl.range(64):
            dst = self.read(mid,w,dst)
        return dst
""")
    expected = ["flat_row_major", "flat_col_major"]
    if not pointwise:
        expected.append("fractal_nz")
    assert _acc_pipe_candidates(capture_auto_layout_probe, program) == expected
    rewritten = tmp_path / "selected.msgpack"
    rewritten.write_bytes(core_ir.serialize(run_through_auto_layout(program)))
    pto = _lower_after_auto_layout(rewritten, tmp_path / "lowered")["kernels/kernel.pto"]
    assert pto.count("layout = nz2nz, quant = no_convert, relu = no_relu") == (0 if pointwise else 2)
    if not pointwise:
        assert "pto.treshape" not in pto
        assert pto.index("pto.tpop_from_aic") < pto.index("pto.tstore") < pto.index("pto.tfree_from_aic")
        assert "blayout=col_major, slayout=row_major, fractal=512" in pto


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_add_price_matches_flattened_panel_loop(tmp_path, ascend_backend, capture_auto_layout_probe):
    # Both dense physical shapes use 32 register repeats without a row loop.
    # The Mat consumers can still favor the NZ backing at equal add prices.
    program = pl.parse_program("""
@pl.program
class PanelTraversal:
    @pl.function(type=pl.FunctionType.InCore)
    def multiply(self, x: pl.Tensor[[32, 64], pl.FP32], w: pl.Tensor[[64, 64], pl.FP32],
                 dst: pl.Out[pl.Tensor[[32, 64], pl.FP32]]) -> pl.Tensor[[32, 64], pl.FP32]:
        a = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        b = pl.load(w, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        return pl.store(pl.matmul(a, b), [0, 0], dst)

    @pl.function(type=pl.FunctionType.InCore)
    def point(self, x: pl.Tensor[[32, 64], pl.FP32],
                 dst: pl.Out[pl.Tensor[[32, 64], pl.FP32]]) -> pl.Tensor[[32, 64], pl.FP32]:
        a = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        v = pl.tile.add(a, a)
        return pl.store(v, [0, 0], dst)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[32, 64], pl.FP32], w: pl.Tensor[[64, 64], pl.FP32],
             dst: pl.Out[pl.Tensor[[32, 64], pl.FP32]]) -> pl.Tensor[[32, 64], pl.FP32]:
        mid = pl.tensor.create([32, 64], dtype=pl.FP32)
        mid = self.multiply(x, w, mid)
        out = pl.tensor.create([32, 64], dtype=pl.FP32)
        out = self.point(mid, out)
        for i in pl.range(64):
            dst = self.multiply(out, w, dst)
        return dst
""")
    probe, capture = capture_auto_layout_probe(program)
    parity = subprocess.check_output(
        [str(probe), str(capture), "--backend", "a5", "--dump-parity"], text=True
    )
    prices = {
        row["output_layout"].split("/")[0]: float(row["cycles_per_invocation"])
        for row in _parity_records(parity, "candidate")
        if row["op_name"] == "tile.add"
    }
    assert prices == {"flat_row_major": 85.2, "fractal_nz": 85.2}
    rewritten = tmp_path / "selected.msgpack"
    rewritten.write_bytes(core_ir.serialize(run_through_auto_layout(program)))
    files = _lower_after_auto_layout(rewritten, tmp_path / "lowered")
    (add,) = [
        line
        for name, pto in files.items()
        if name.endswith(".pto")
        for line in pto.splitlines()
        if "pto.tadd " in line
    ]
    assert add.count("rows=8, cols=256, v_row=8, v_col=256") == 3


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("implicit", [False, True])
def test_fifo_transpose_uses_mat_view_only_for_flexible_slot(
    tmp_path, ascend_backend, right, pinned, implicit
):
    operand_space = "Right" if right else "Left"
    target_space = operand_space if implicit else "Mat"
    blayout, slayout = ("row_major", "col_major") if implicit and right else ("col_major", "row_major")
    layout = f", blayout=pl.TileLayout.{blayout}, slayout=pl.TileLayout.{slayout}" if pinned else ""
    other, output = ("16, 64", "16, 32") if right else ("32, 16", "64, 16")
    operands = "b, m" if right else "m, b"
    program = pl.parse_program(f"""
@pl.program
class FifoTranspose:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32, 64], pl.FP16], w: pl.Tensor[[{other}], pl.FP16],
               y: pl.Out[pl.Tensor[[{output}], pl.FP32]]):
        a = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        v = pl.tile.transpose(a, 0, 1)
        m = pl.move(v, pl.Mem.{target_space}{layout})
        b = pl.load(w, [0, 0], [{other}], target_memory=pl.Mem.Mat)
        y = pl.store(pl.matmul({operands}), [0, 0], y)
""")
    rewritten = tmp_path / "selected.msgpack"
    rewritten.write_bytes(core_ir.serialize(run_through_auto_layout(program)))
    pto = _lower_after_auto_layout(rewritten, tmp_path / "lowered")["kernels/kernel.pto"]
    assert pto.count("pto.ttrans ") == int(pinned)
    (push,) = [line for line in pto.splitlines() if "pto.tpush_to_aic(" in line]
    (pop,) = [line for line in pto.splitlines() if "pto.tpop_from_aiv" in line]
    physical = "rows=64, cols=32" if pinned else "rows=32, cols=64"
    assert physical in push and physical in pop
    if not pinned:
        assert "compact=2" in push and "compact=2" not in pop
        view = next(line for line in pto.splitlines() if "pto.treshape " in line and "loc=mat" in line)
        assert "rows=64, cols=32" in view and "blayout=row_major, slayout=col_major" in view
        load = "pto.tmov ins(" + view.split("=")[0].strip()
        assert pto.index(pop) < pto.index(view) < pto.index(load) < pto.index("pto.tfree_from_aiv")


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("cols", [16, 32])
@pytest.mark.parametrize("pinned", [False, True])
def test_dn_load_can_transpose_before_fifo(tmp_path, ascend_backend, cols, pinned):
    # An explicit NZ Mat slot requires the original physical Vec transpose.
    # A flexible slot can instead carry the transpose of the logical tile.
    layout = ", blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major" if pinned else ""
    program = pl.parse_program(f"""
@pl.program
class DNInput:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32, {cols}], pl.FP16,
                                  pl.TensorView(stride=[1, 32], layout=pl.TensorLayout.DN)],
               b: pl.Tensor[[{cols}, 16], pl.FP16], y: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        a = pl.load(x, [0, 0], [32, {cols}], target_memory=pl.Mem.Vec)
        m = pl.move(a, pl.Mem.Mat{layout})
        rhs = pl.load(b, [0, 0], [{cols}, 16], target_memory=pl.Mem.Mat)
        y = pl.store(pl.matmul(m, rhs), [0, 0], y)
""")
    result = run_through_auto_layout(program)
    rewritten = tmp_path / "selected.msgpack"
    rewritten.write_bytes(core_ir.serialize(result))
    files = _lower_after_auto_layout(rewritten, tmp_path / "lowered")
    lines = files["kernels/kernel.pto"].splitlines()
    assert sum("pto.ttrans " in line for line in lines) == int(pinned)
    (push,) = [line for line in lines if "pto.tpush_to_aic(" in line]
    value = push.split("pto.tpush_to_aic(")[1].split(" :")[0]
    copies = [line for line in lines if "pto.tmov ins(" in line and f"outs({value} :" in line]
    assert len(copies) == int(not pinned or cols > 16)
    if not pinned:
        assert f"rows={cols}, cols=32" in push
        assert any("pto.treshape " in line and "loc=mat" in line for line in lines)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("vec_to_mat_probe_capture", [{"cols": 144, "nested": True}], indirect=True)
def test_nested_fifo_keeps_unranked_estimate(vec_to_mat_probe_capture):
    probe, capture = vec_to_mat_probe_capture
    output = subprocess.check_output([str(probe), "explain-vec-to-mat", str(capture)], text=True)
    rows = list(csv.DictReader(output.splitlines(), delimiter="\t"))
    assert all(not row["objective_tiebreak"] for row in rows)
    (selected,) = [row for row in rows if row["selection"] == "selected"]
    assert selected["writeback"] == "verified-ir"
    total = float(selected["assignment_cycles"])
    assert total == min(float(row["assignment_cycles"]) for row in rows if row["assignment_cycles"])


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("vec_to_mat_probe_capture", [{"cols": 144, "readers": 2}], indirect=True)
def test_shared_fifo_writer_capacity(vec_to_mat_probe_capture):
    probe, capture = vec_to_mat_probe_capture
    # A direct writer runs while both input tiles are live. A shared pack runs
    # after the scale is released, when only the flat value and packed copy coexist.
    for limit, route in (
        (37440, "register-row-plus-one"),
        (37439, "row-plus-one"),
        (37152, "row-plus-one"),
        (37151, "register-nz"),
    ):
        output = subprocess.check_output(
            [str(probe), "explain-vec-to-mat", str(capture), "--vec-capacity-bytes", str(limit)],
            text=True,
        )
        rows = list(csv.DictReader(output.splitlines(), delimiter="\t"))
        selected = [r for r in rows if r["selection"] == "selected"]
        assert len(selected) == 2
        assert {row["route"] for row in selected} == {route}
        assert all(row["writeback"] == "verified-ir" and not row["objective_tiebreak"] for row in selected)


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "vec_to_mat_probe_capture", [{"cols": 144, "readers": 2}, {"cols": 144, "readers": 4}], indirect=True
)
def test_shared_fifo_group_forces_pack_and_writer(vec_to_mat_probe_capture, tmp_path):
    probe, capture = vec_to_mat_probe_capture
    report = subprocess.check_output([str(probe), "list-vec-to-mat", str(capture)], text=True)
    op_ids = sorted({row["op_id"] for row in csv.DictReader(report.splitlines(), delimiter="\t")})
    assert len(op_ids) in {2, 4}
    rewritten = tmp_path / "forced.msgpack"
    force = [str(probe), "force-vec-to-mat-sites", str(capture), str(rewritten)]
    report = subprocess.check_output([*force, *(f"{op_id}=plain" for op_id in op_ids)], text=True)
    selected = [
        row for row in csv.DictReader(report.splitlines(), delimiter="\t") if row["selected"] == "yes"
    ]
    assert len(selected) == len(op_ids)
    assert {row["copy_ownership"] for row in selected} == {"shared"}
    # The packed result of one TMOV dominates every actual transfer.
    flat = ir.python_print(core_ir.deserialize(rewritten.read_bytes()))
    assert flat.count("vec_to_mat_repack") == 1
    report = subprocess.check_output([*force, f"{op_ids[0]}=register-nz"], text=True)
    selected = [
        row for row in csv.DictReader(report.splitlines(), delimiter="\t") if row["selected"] == "yes"
    ]
    assert {row["route"] for row in selected} == {"register-nz"}
    incompatible = subprocess.run(
        [*force, f"{op_ids[0]}=register-nz", f"{op_ids[1]}=register-row-plus-one"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert incompatible.returncode == 2
    conflict = subprocess.run(
        [
            str(probe),
            "price-vec-to-mat-sites",
            str(capture),
            str(rewritten),
            f"{op_ids[0]}=pack:plain=1",
            f"{op_ids[1]}=pack:plain=2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert conflict.returncode == 2
    assert "Conflicting Vec-to-Mat prices" in conflict.stderr


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    ("cols", "op", "readers", "bound"),
    [
        (144, "mul", 1, "trips"),
        (144, "add", 1, "trips"),
        (144, "mul", 2, "trips"),
        (144, "add", 1, "64"),
        (144, "mul", 2, "64"),
        (144, "add", 1, "1"),
        (144, "add", 2, "trips"),
        (128, "add", 1, "trips"),
    ],
)
def test_fp16_fifo_writer(tmp_path, ascend_backend, cols, op, readers, bound):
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
    assert len(copies) <= 1
    if not copies:
        assert len({"compact=2" in line for line in pushes}) == 1
        (pointer,) = [line.split()[0] for line in lines if f"pto.tile_buf_addr {value} :" in line]
        # The 128-column main store and 16-column tail write the pushed tile.
        stores = [line for line in lines if "pto.vmi.vstore " in line and f", {pointer}[" in line]
        assert len(stores) == (cols + 127) // 128


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
def test_explain_vec_to_mat_probe(vec_to_mat_probe_capture):
    probe, capture = vec_to_mat_probe_capture

    def explain(*args):
        return subprocess.check_output([str(probe), "explain-vec-to-mat", str(capture), *args], text=True)

    def routes(output):
        return {row["route"]: row for row in csv.DictReader(output.splitlines(), delimiter="\t")}

    ordinary = explain()
    assert ordinary == explain()
    choices = routes(ordinary)
    assert choices["direct"]["availability"] == "missing"
    for pitch, register in (("plain", "register-nz"), ("row-plus-one", "register-row-plus-one")):
        assert choices[register]["copy_ownership"] == "none"
        assert choices[pitch]["copy_ownership"] == "shared"
        assert choices[f"{pitch}-private"]["copy_ownership"] == "private"
        assert choices[pitch]["assignment_cycles"] == choices[f"{pitch}-private"]["assignment_cycles"]
        assert all(choices[route]["writeback"] == "verified-ir" for route in (pitch, register))
    limited = routes(explain("--vec-capacity-bytes", "16500"))
    assert limited["row-plus-one"]["reason"] == "blocked-complete-assignment"
    (selected,) = [row for row in limited.values() if row["selection"] == "selected"]
    assert selected["route"] in {"plain", "plain-private", "register-nz"}
    assert selected["writeback"] == "verified-ir"


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("vec_to_mat_probe_capture", [{"cols": 144}], indirect=True)
def test_native_fifo_forces_writer_pack_and_transfer(vec_to_mat_probe_capture, tmp_path):
    probe, capture = vec_to_mat_probe_capture

    def sites(command, *args):
        output = subprocess.check_output([str(probe), command, str(capture), *map(str, args)], text=True)
        return list(csv.DictReader(output.splitlines(), delimiter="\t"))

    (ordinary,) = [row for row in sites("list-vec-to-mat") if row["selected"] == "yes"]
    op_id = ordinary["op_id"]

    for route in (
        "plain",
        "row-plus-one",
        "plain-private",
        "row-plus-one-private",
        "register-nz",
        "register-row-plus-one",
    ):
        rewritten = tmp_path / f"{route}.msgpack"
        report = sites("force-vec-to-mat-sites", rewritten, f"{op_id}={route}")
        (selected,) = [row for row in report if row["selected"] == "yes"]
        if route in {"plain", "row-plus-one"}:
            retained = {row["route"] for row in report if "excluded by probe request" not in row["detail"]}
            assert {route, f"{route}-private"} <= retained
            assert selected["route"] in {route, f"{route}-private"}
        else:
            assert selected["route"] == route
        files = _lower_after_auto_layout(rewritten, tmp_path / route)
        lines = files["kernels/producer_fifo.pto"].splitlines()
        (push,) = [line for line in lines if "pto.tpush_to_aic(" in line]
        value = push.split("pto.tpush_to_aic(")[1].split(" :")[0]
        copies = [line for line in lines if "pto.tmov ins(" in line and f"outs({value} :" in line]
        assert ("compact=2" in push) == ("row-plus-one" in route)
        assert len(copies) == int(selected["copy_ownership"] != "none")
        if route.startswith("register"):
            (pointer,) = [line.split()[0] for line in lines if f"pto.tile_buf_addr {value} :" in line]
            assert len([line for line in lines if "pto.vmi.vstore " in line and f", {pointer}[" in line]) == 2

    def price(*components):
        return sites(
            "price-vec-to-mat-sites", tmp_path / "repriced.msgpack", *(f"{op_id}={p}" for p in components)
        )

    (direct,) = [
        row
        for row in price("producer:plain=0", "producer:row-plus-one=100000", "producer:flat=100000")
        if row["selected"] == "yes"
    ]
    assert direct["route"] == "register-nz"
    assert float(direct["producer_cycles"]) == 0
    (repacked,) = [
        row
        for row in price(
            "producer:plain=100000",
            "producer:row-plus-one=100000",
            "producer:flat=0",
            "pack:plain=3",
            "transfer:plain=5",
        )
        if row["selected"] == "yes"
    ]
    assert repacked["route"] in {"plain", "plain-private"}
    assert float(repacked["producer_cycles"]) == 0
    assert float(repacked["copy_cycles"]) == 3
    assert float(repacked["transfer_cycles"]) == 5
    rejected = subprocess.run(
        [
            str(probe),
            "price-vec-to-mat-sites",
            str(capture),
            str(tmp_path / "invalid"),
            f"{op_id}=register-nz=0",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert rejected.returncode == 2
    assert "requires COMPONENT:LAYOUT" in rejected.stderr


@pytest.mark.parametrize("ascend_backend", [backend.BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("split", [False, True])
def test_native_writer_emits_insert_and_split_gather(
    tmp_path, ascend_backend, split, capture_auto_layout_probe
):
    body = (
        """
@pl.program
class NativeWriter:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[64, 64], pl.FP16], scale: pl.Tensor[[1, 64], pl.FP16]):
        pl.func_attr({"split_aiv": True})
        for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
            a = pl.load(x, [lane * 32, 0], [32, 64], target_memory=pl.Mem.Vec)
            s = pl.load(scale, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
            value = pl.col_expand_add(a, s)
            joined = pl.tile.aic_gather(value)
        _right = pl.tile.move(joined, target_memory=pl.Mem.Right)
"""
        if split
        else """
@pl.program
class NativeWriter:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[32, 64], pl.FP16], scale: pl.Tensor[[1, 64], pl.FP16]):
        a = pl.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
        s = pl.load(scale, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
        value = pl.col_expand_add(a, s)
        dst: pl.Tile[[32, 64], pl.FP16, pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major,
                     slayout=pl.TileLayout.row_major, fractal=512)] = pl.tile.create(
                         [32, 64], dtype=pl.FP16, target_memory=pl.Mem.Mat)
        placed = pl.tile.assemble(dst, value, [0, 0])
"""
    )
    probe, capture = capture_auto_layout_probe(pl.parse_program(body))
    report = subprocess.check_output([str(probe), "list-vec-to-mat", str(capture)], text=True)
    op = "tile.aic_gather" if split else "tile.assemble"
    rows = list(csv.DictReader(report.splitlines(), delimiter="\t"))
    (op_id,) = {row["op_id"] for row in rows if row["op_name"] == op}
    if split:
        (private,) = [row for row in rows if row["op_id"] == op_id and row["route"] == "plain-private"]
        assert 0 < float(private["copy_cycles"]) < 1000 and float(private["transfer_cycles"]) > 0
        report = subprocess.check_output(
            [
                str(probe),
                "price-vec-to-mat-sites",
                str(capture),
                str(tmp_path / "repriced.msgpack"),
                f"{op_id}=pack:plain=3",
                f"{op_id}=transfer:plain=5",
            ],
            text=True,
        )
        (repriced,) = [
            row
            for row in csv.DictReader(report.splitlines(), delimiter="\t")
            if row["op_id"] == op_id and row["route"] == "plain-private"
        ]
        assert float(repriced["copy_cycles"]) == 3 and float(repriced["transfer_cycles"]) == 5
    for pitch in ("register-nz", "register-row-plus-one"):
        rewritten = tmp_path / f"{pitch}.msgpack"
        report = subprocess.check_output(
            [str(probe), "force-vec-to-mat-sites", str(capture), str(rewritten), f"{op_id}={pitch}"],
            text=True,
        )
        (selected,) = [
            row for row in csv.DictReader(report.splitlines(), delimiter="\t") if row["selected"] == "yes"
        ]
        assert selected["route"] == pitch and selected["copy_ownership"] == "none"
        assert float(selected["producer_cycles"]) > 0
        assert float(selected["local_store_cycles"]) == 0
        files = _lower_after_auto_layout(rewritten, tmp_path / pitch)
        transfer = "pto.tpush_to_aic(" if split else "pto.tinsert ins("
        lines = [
            line for path, source in files.items() if path.endswith(".pto") for line in source.splitlines()
        ]
        (handoff,) = [line for line in lines if transfer in line]
        output = handoff.split(transfer, 1)[1]
        value = output.split(" :" if split else ",", 1)[0]
        assert ("compact=2" in handoff) == pitch.endswith("row-plus-one")
        assert not any("pto.tmov ins(" in line and f"outs({value} :" in line for line in lines)
        (pointer,) = [line.split()[0] for line in lines if f"pto.tile_buf_addr {value} :" in line]
        assert any("pto.vmi.vstore " in line and f", {pointer}[" in line for line in lines)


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
    # A register writer needs no copy. A flat writer pays for one copy,
    # either in its reader or as an ordinary graph conversion.
    candidates_with_private_copies = {
        (row["op_id"], row["config"]) for row in _parity_records(ordinary.stdout, "private_conversion")
    }
    conversions = _parity_records(ordinary.stdout, "conversion")
    for row in _parity_records(ordinary.stdout, "selection"):
        key = row["op_id"], row["config"]
        route = candidates[key]["route"]
        shared = [
            copy
            for copy in conversions
            if copy["mode"] == row["mode"] and row["op_id"] in copy["consumer_ops"]
        ]
        assert (key in candidates_with_private_copies) == route.endswith("-private")
        assert len(shared) == int(route in {"plain", "row-plus-one"})

    rewritten = tmp_path / "selected.msgpack"
    selected = run("--solver-mode", "auto", "--write-priced-ir", str(rewritten)).stdout
    assert _parity_records(selected, "result") == [results[-1]]
    for kind in ("candidate", "private_conversion"):
        assert _parity_records(selected, kind) == _parity_records(ordinary.stdout, kind)
    for kind in ("selection", "value", "conversion", "vec"):
        assert _parity_records(selected, kind) == [
            row for row in _parity_records(ordinary.stdout, kind) if row["mode"] == "auto"
        ]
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
@pytest.mark.parametrize(
    ("epochs", "strategy"),
    [(15, ir.OptimizationStrategy.Default)]
    + [(epochs, ir.OptimizationStrategy.AutoLayout) for epochs in (15, 16, 64)],
)
def test_explicit_shared_repack_pitch(tmp_path, ascend_backend, epochs, strategy):
    # The loop count scales the same four writes and one shared pack.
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
        strategy=strategy,
        output_dir=str(tmp_path),
        skip_ptoas=True,
    )
    lines = next(tmp_path.rglob("*.pto")).read_text().splitlines()
    moves = [line for line in lines if "pto.tmov " in line]
    inserts = [line for line in lines if "pto.tinsert " in line]
    assert len(inserts) == 4
    sources = [line.split("ins(", 1)[1].split(",", 1)[0] for line in inserts]
    packed = [line.split("outs(", 1)[1].split(" :", 1)[0] for line in moves]
    if strategy is ir.OptimizationStrategy.Default:
        assert len(moves) == 4
        assert sorted(sources) == sorted(packed)
    else:
        assert len(moves) == 1
        assert sources == packed * 4
        assert "compact=2" in moves[0]
        assert all("compact=2" in line.split("outs(", 1)[0] for line in inserts)
