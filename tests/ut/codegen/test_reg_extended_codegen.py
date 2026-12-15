# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Extended register APIs through parsing, passes and VMI lowering."""

import csv
import os
import re
import subprocess
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import DataType, backend, codegen, ir, passes
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.ir.builder import IRBuilder
from pypto.ir.op import tile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.ir.printer import python_print
from pypto.language.parser import ParserError
from pypto.runtime._vpto import ptoas_flags_for_source

SPAN = ir.Span.unknown()
CASES = [
    *[("div", dtype, "y = pl.reg.div(x, x, m)") for dtype in ("INT16", "UINT16", "INT32", "UINT32")],
    ("expdif", "FP32", "y = pl.reg.expdif(x, x, m)"),
    ("expdif", "FP16", "y = pl.reg.expdif(x, x, m)"),
    ("axpy", "FP32", "y = pl.reg.axpy(x, x, 0.5, m)"),
    ("axpy", "FP16", "y = pl.reg.axpy(x, x, 0.5, m)"),
    ("mula", "FP32", "y = pl.reg.mula(x, x, x, m)"),
    ("mula", "INT32", "y = pl.reg.mula(x, x, x)"),
    ("lrelu", "FP32", "y = pl.reg.lrelu(x, 0.25, m)"),
    ("prelu", "FP32", "y = pl.reg.prelu(x, x, m)"),
    ("mull", "INT32", "y, second = pl.reg.mull(x, x, m)"),
    ("mull", "UINT32", "y, second = pl.reg.mull(x, x, m)"),
    ("addc", "UINT32", "y, carry = pl.reg.addc(x, x, m)"),
    ("subc", "UINT32", "y, carry = pl.reg.subc(x, x, m)"),
    ("addcs", "INT32", "y, carry = pl.reg.addcs(x, x, m, m)"),
    ("subcs", "INT32", "y, carry = pl.reg.subcs(x, x, m, m)"),
    ("gather", "FP32", "y = pl.reg.gather(src, indices, m)"),
    ("gather", "FP16", "y = pl.reg.gather(src, indices, m)"),
    ("gather", "INT8", "y = pl.reg.gather(src, indices, m)"),
    ("scatter", "FP32", "out = pl.reg.scatter(dst, indices, x, m)"),
    ("scatter", "INT8", "out = pl.reg.scatter(dst, indices, x, m)"),
    ("gather", "FP32", "y = pl.reg.gather(src, indices, m, base_offset=64)"),
    ("gather", "FP16", "y = pl.reg.gather(src, indices, m, base_offset=64)"),
    ("scatter", "FP32", "out = pl.reg.scatter(dst, indices, x, m, base_offset=64)"),
    ("scatter", "FP16", "out = pl.reg.scatter(dst, indices, x, m, base_offset=64)"),
    ("intlv", "FP32", "y, second = pl.reg.intlv(x, x, m)"),
    ("dintlv", "FP32", "y, second = pl.reg.dintlv(x, x, m)"),
    *[
        (name, dtype, f"y, second = pl.reg.{name}(x, x)")
        for name in ("intlv", "dintlv")
        for dtype in ("BF16", "FP32")
    ],
    *[
        (name, dtype, f"y, second = pl.reg.{name}(x, x, m)")
        for name in ("intlv", "dintlv")
        for dtype in ("FP16", "BF16", "INT32", "UINT32")
    ],
]


@pytest.fixture(autouse=True)
def a5_backend():
    backend.reset_for_testing()
    backend.set_backend_type(backend.BackendType.Ascend950)
    yield
    backend.reset_for_testing()


def frontend(name, dtype, statement, tensor_io=False):
    output_dtype = "FP32" if name == "expdif" else "INT16" if name == "gather" and dtype == "INT8" else dtype
    index_dtype = "UINT16" if dtype in ("FP16", "INT8") else "UINT32"
    lines = ["@pl.function(type=pl.FunctionType.AIV)"]
    if tensor_io:
        lines.append(
            f"def kernel(input: pl.Tensor[[1, 256], pl.{dtype}], "
            f"output: pl.InOut[pl.Tensor[[1, 256], pl.{output_dtype}]]):"
        )
        for local, param, element in (("src", "input", dtype), ("dst", "output", output_dtype)):
            lines.append(
                f"    {local}: pl.Tile[[1, 256], pl.{element}, pl.MemorySpace.Vec, "
                "pl.TileView(valid_shape=[1, 256], stride=[256, 1])] = "
                f"pl.tile.load({param}, [0, 0], [1, 256], [1, 256], target_memory=pl.MemorySpace.Vec)"
            )
    else:
        lines.extend(
            [
                "def kernel():",
                f"    src = pl.tile.full([256], pl.{dtype}, 1)",
                f"    dst = pl.tile.full([256], pl.{output_dtype}, 0)",
            ]
        )
    lines.extend(
        [
            "    with pl.reg_scope():",
            "        x = pl.reg.load(src, lanes=64)",
            "        m = pl.reg.active_mask(32, lanes=64)",
            f"        indices = pl.reg.index_gen(0, lanes=64, dtype=pl.{index_dtype})",
            f"        {statement}",
        ]
    )
    if "carry" in statement:
        lines.append("        y = pl.reg.select(carry, y, x)")
    if "second" in statement:
        lines.append("        dst = pl.reg.store(dst, offset=64, value=second, mask=m)")
    if name != "scatter":
        lines.append("        out = pl.reg.store(dst, value=y, mask=m)")
    lines.append(
        "    _stored = pl.tile.store(out, [0, 0], output)"
        if tensor_io
        else "    _consumer = pl.tile.add(out, out)"
    )
    function = pl.parse("\n".join(lines))
    assert isinstance(function, ir.Function)
    return function


def lower(function):
    with passes.PassContext([]):
        program = ir.Program([function], "ExtendedRegisters", SPAN)
        program = passes.convert_to_ssa()(program)
        program = passes.flatten_tile_nd_to_2d()(program)
        program = passes.init_mem_ref()(program)
        return passes.allocate_memory_addr()(program)


@pytest.mark.parametrize("name,dtype,statement", CASES)
def test_roundtrip_and_codegen(name, dtype, statement):
    function = frontend(name, dtype, statement)
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    # Tuple projections must not duplicate the hardware operation.
    assert source.count(f"pto.vmi.v{name}") == 1
    line = next(line for line in source.splitlines() if f"pto.vmi.v{name}" in line)
    if "second" in statement or "carry" in statement:
        assert "," in line.split(" = ", 1)[0]
        assert "," in line.split(" -> ", 1)[1]
    if name in ("addc", "subc", "addcs", "subcs"):
        assert "pmode" not in line
        assert "xpred>" in line.split(" -> ", 1)[1]
    if name in ("intlv", "dintlv"):
        # PTOAS >= 0.74 clears both results natively, including BF16.
        assert "pto.vmi.vsel" not in source
        assert "interleave_zero" not in source
        assert "pto.vmi.vinterpret_cast" not in source
    if name == "div":
        # PTOAS interprets signless integer division as unsigned.
        element = {"INT16": "si16", "UINT16": "ui16", "INT32": "si32", "UINT32": "ui32"}[dtype]
        assert line.count(f"!pto.vmi.vreg<64x{element}>") == 3
    if name == "expdif":
        assert line.endswith("!pto.vmi.vreg<64xf32>")
    if name == "scatter":
        assert " = " not in line and " -> " not in line
        assert "pto.tadd" in source.split("pto.vmi.vscatter", 1)[1]
    if name == "mull" and dtype == "INT32":
        assert "si32" not in line and "xi32>" in line
        assert source.count("pto.vmi.vinterpret_cast") == 4


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("name,dtype,statement", CASES)
def test_extended_ops_compile_with_ptoas(name, dtype, statement, tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    source = codegen.PTOCodegen().generate(lower(frontend(name, dtype, statement)), emit_source_loc=False)
    path = tmp_path / "extended.pto"
    path.write_text(source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--emit-vpto",
            "-o",
            str(tmp_path / "extended.vpto"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("op", ["intlv", "dintlv"])
@pytest.mark.parametrize(
    "dtype", ["INT8", "UINT8", "INT16", "UINT16", "INT32", "UINT32", "FP16", "BF16", "FP32"]
)
@pytest.mark.parametrize("lanes", [8, 64, 128, 256])
@pytest.mark.parametrize("mask", ["empty", "partial", "full", "omitted"])
def test_interleave_results_reach_both_unmasked_stores(op, dtype, lanes, mask):
    active = {"empty": 0, "partial": lanes // 2, "full": lanes, "omitted": lanes}[mask]
    arguments = "lhs, rhs" if mask == "omitted" else "lhs, rhs, mask"
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    src = pl.tile.full([1024], pl.{dtype}, 1)
    dst = pl.tile.full([1024], pl.{dtype}, 2)
    with pl.reg_scope():
        lhs = pl.reg.load(src, lanes={lanes})
        rhs = pl.reg.load(src, offset=512, lanes={lanes})
        mask = pl.reg.active_mask({active}, lanes={lanes})
        low, high = pl.reg.{op}({arguments})
        dst = pl.reg.store(dst, value=low)
        dst = pl.reg.store(dst, offset=512, value=high)
    result = pl.tile.add(dst, dst)
""")
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    stores = [line for line in source.splitlines() if "pto.vmi.vstore " in line]
    assert len(stores) == 2
    # Observing complete results is essential: a store using the governing
    # mask would hide a missing clear on either result.
    assert all("!pto.vmi.mask" not in line for line in stores)
    assert "pto.vmi.vsel " not in source
    assert "pto.vmi.vinterpret_cast " not in source
    values = [line.split("vstore ", 1)[1].split(",", 1)[0] for line in stores]
    pair = re.search(rf"(%[\w]+), (%[\w]+) = pto.vmi.v{op} ", source)
    assert pair is not None
    assert tuple(values) == pair.groups()
    operation = next(line for line in source.splitlines() if f"pto.vmi.v{op} " in line)
    assert "!pto.vmi.mask" in operation
    assert 'pmode = "zero"' in operation
    predicate = operation.split(" = ", 1)[1].split(" {", 1)[0].split(", ")[-1]
    definitions = dict(re.findall(r"(%[\w]+) = (.*)", source))
    # Omitted-mask calls keep their existing all-active mask, which enables
    # PTOAS fusion. Explicit calls must retain the user's governing mask.
    producer = 'pto.vmi.pset "PAT_ALL"' if mask == "omitted" else "pto.vmi.create_mask "
    assert definitions[predicate].startswith(producer)


@pytest.mark.parametrize(
    "name,dtype,statement",
    [case for case in CASES if case[0] in ("mull", "scatter", "gather") and case[1] != "INT8"],
)
def test_vf_helper_capture_and_effects(name, dtype, statement):
    bundle = codegen.PTOCodegen().generate_bundle(
        lower(frontend(name, dtype, statement)), emit_source_loc=False
    )
    assert len(bundle.helpers) == 1
    helper = bundle.helpers[0]
    assert f"pto.vmi.v{name}" in helper.source
    assert "readwrite" in helper.parameter_effects


def test_paired_result_cannot_escape_reg_scope():
    with pytest.raises((ValueError, ParserError), match="escape|outside|RegScope"):
        pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    with pl.reg_scope():
        x = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
        m = pl.reg.full_mask(lanes=64)
        pair = pl.reg.mull(x, x, m)
    escaped = pair[0]
""")


@pytest.mark.parametrize("op_name", ["mull", "addc", "subc", "addcs", "subcs", "intlv", "dintlv"])
@pytest.mark.parametrize("index", [0, 1])
def test_direct_paired_call_projection_rejected_before_codegen(op_name, index):
    args = "x, x, m, m" if op_name in ("addcs", "subcs") else "x, x, m"
    # Direct indexing leaves the call nested inside TupleGetItemExpr. Reject it
    # during verification rather than reaching an unbound codegen SSA lookup.
    with pytest.raises((ValueError, ParserError), match="bind the paired call before indexing"):
        pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    with pl.reg_scope():
        x = pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32)
        m = pl.reg.full_mask(lanes=64)
        component = pl.reg.{op_name}({args})[{index}]
""")


def test_unused_pair_projection_and_alias():
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    dst = pl.tile.full([128], pl.UINT32, 0)
    with pl.reg_scope():
        x = pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32)
        m = pl.reg.full_mask(lanes=64)
        pair = pl.reg.mull(x, x, m)
        alias = pair
        lo = alias[0]
        out = pl.reg.store(dst, value=lo)
""")
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert source.count("pto.vmi.vmull ") == 1
    assert "pto.vmi.vstore" in source


@pytest.mark.parametrize("op_name", ["expdif", "mull", "gather"])
def test_builder_defaults_roundtrip(op_name):
    builder = IRBuilder()
    dtype = DataType.UINT32 if op_name == "mull" else DataType.FP32
    with builder.function("kernel", type=ir.FunctionType.AIV) as function:
        src = builder.let("src", tile.full([128], dtype=dtype, value=1))
        with builder.reg_scope():
            x = builder.emit_reg("x", "reg.load", [src, ir.ConstInt(0, DataType.INDEX, SPAN)], {"lanes": 64})
            m = builder.emit_reg("m", "reg.full_mask", [], {"lanes": 64})
            indices = builder.emit_reg(
                "indices",
                "reg.index_gen",
                [ir.ConstInt(0, DataType.UINT32, SPAN)],
                {"lanes": 64, "dtype": DataType.UINT32},
            )
            args = [src, indices, m] if op_name == "gather" else [x, x, m]
            builder.emit_reg("result", f"reg.{op_name}", args)
    original = function.get_result()
    ir.assert_structural_equal(
        original, pl.parse(python_print(original, format=False)), enable_auto_mapping=True
    )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("base_offset", [0, 16])
def test_indexed_view_origin_and_scatter_alias_compile(tmp_path, base_offset):
    builder = IRBuilder()
    with builder.function("kernel", type=ir.FunctionType.AIV) as function:
        view = ir.TileView([128], [1], ir.ConstInt(32, DataType.INDEX, SPAN))
        src = builder.let(
            "src",
            tile.full([128], dtype=DataType.FP32, value=1.0),
            type=ir.TileType([128], DataType.FP32, tile_view=view, memory_space=ir.MemorySpace.Vec),
        )
        with builder.reg_scope():
            indices = builder.emit_reg(
                "indices",
                "reg.index_gen",
                [ir.ConstInt(0, DataType.UINT32, SPAN)],
                {"lanes": 64, "dtype": DataType.UINT32},
            )
            m = builder.emit_reg("m", "reg.full_mask", [], {"lanes": 64})
            base = [ir.ConstInt(base_offset, DataType.INDEX, SPAN)] if base_offset else []
            value = builder.emit_reg("value", "reg.gather", [src, indices, m, *base])
            updated = builder.emit_reg("updated", "reg.scatter", [src, indices, value, m, *base])
            builder.emit_reg("reread", "reg.gather", [updated, indices, m, *base])
    with passes.PassContext([]):
        program = passes.init_mem_ref()(ir.Program([function.get_result()], "View", SPAN))
        program = passes.allocate_memory_addr()(program)
    source = codegen.PTOCodegen().generate(program, emit_source_loc=False)
    assert source.count("pto.tile_buf_addr") == 1
    # Each access adds its view origin once and, when present, the scalar base.
    assert source.count("pto.addptr") == (6 if base_offset else 3)
    # The pinned PTOAS handles unknown indexed dependencies, including aliases.
    assert 'pto.mem_bar "VV_ALL"' not in source
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "view.pto"
    path.write_text(source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--emit-vpto",
            "-o",
            str(tmp_path / "view.vpto"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name,dtype,statement", CASES)
def test_extended_ops_survive_default_pipeline(name, dtype, statement, tmp_path):
    # Tensor IO keeps the operation observable through the complete default
    # pipeline, including DCE, memory reuse and alias propagation.
    kernel = frontend(name, dtype, statement, tensor_io=True)
    with passes.PassContext([]):
        ir.compile(
            ir.Program([kernel], "ExtendedDefault", SPAN),
            output_dir=str(tmp_path),
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
        )
    generated = (tmp_path / "kernels/aiv/kernel.pto").read_text()
    assert f"pto.vmi.v{name}" in generated


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "name,dtype,statement",
    [case for case in CASES if (case[0], case[1]) not in (("expdif", "FP16"), ("gather", "INT8"))],
)
def test_extended_vf_helpers_compile_to_llvm(name, dtype, statement, tmp_path):
    # Widening variants above are covered through the direct VMI/VPTO path.
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    bundle = codegen.PTOCodegen().generate_bundle(
        lower(frontend(name, dtype, statement)), emit_source_loc=False
    )
    path = tmp_path / "helper.pto"
    path.write_text(bundle.helpers[0].source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            *ptoas_flags_for_source(bundle.helpers[0].source, emit_llvm=True),
            "-o",
            str(tmp_path / "helper.ll"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.ptoas_compile
def test_signed_vf_adapter_compiles_with_ptoas(tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    bundle = codegen.PTOCodegen().generate_bundle(
        lower(frontend("mull", "INT32", "y, second = pl.reg.mull(x, x, m)")), emit_source_loc=False
    )
    # A signed VMI pointer cannot be extracted directly from signless Tile storage.
    assert "pto.castptr %storage" in bundle.caller_source
    path = tmp_path / "caller.pto"
    path.write_text(bundle.caller_source)
    result = subprocess.run(
        [
            compiler,
            str(path),
            "--pto-arch=a5",
            "--pto-level=level3",
            "--pto-backend=emitc",
            "-o",
            str(tmp_path / "caller.cpp"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("bins", [128, 256])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("reverse_captures", [False, True])
def test_histogram_group_mask_and_reinterpret_codegen(bins, dynamic, reverse_captures, tmp_path):
    extra = (
        "dm = pl.reg.create_group_mask(n, num_groups=4, group_size=16)\n"
        "        zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)\n"
        "        words = pl.reg.select(dm, words, zero)"
        if dynamic
        else ""
    )
    loads = ["x = pl.reg.load(src, lanes=256)", f"acc = pl.reg.load(dst, offset=768, lanes={bins})"]
    if reverse_captures:
        loads.reverse()
    load_statements = "\n        ".join(loads)
    function = pl.parse(f"""
@pl.function(type=pl.FunctionType.AIV)
def kernel(n: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([256], pl.UINT8, 1)
    dst = pl.tile.full([1024], pl.UINT16, 3)
    with pl.reg_scope():
        {load_statements}
        m = pl.reg.create_group_mask({"n" if dynamic else 7}, num_groups=16, group_size=16)
        h = pl.reg.chist(acc, x, m)
        d = pl.reg.dhist(acc, x, m)
        words = pl.reg.interpret_cast(x, dtype=pl.UINT32)
        {extra}
        halves = pl.reg.interpret_cast(words, dtype=pl.UINT16)
        out = pl.reg.store(dst, value=h)
        out = pl.reg.store(out, offset=256, value=d)
        hm = pl.reg.create_group_mask({"n" if dynamic else 7}, num_groups=8, group_size=16)
        out = pl.reg.store(out, offset=512, value=halves, mask=hm)
    _consumer = pl.tile.add(out, out)
""")
    ir.assert_structural_equal(
        function, pl.parse(python_print(function, format=False)), enable_auto_mapping=True
    )
    bundle = codegen.PTOCodegen().generate_bundle(lower(function), emit_source_loc=False)
    helper = bundle.helpers[0]
    assert helper.parameter_types[0] == "!pto.ptr<ui8, ub>"
    assert helper.parameter_indices[0] == (1 if reverse_captures else 0)
    assert "pto.castptr" in helper.source
    assert helper.source.count("pto.vmi.create_group_mask") == (3 if dynamic else 2)
    for name in ("vchist", "vdhist"):
        assert helper.source.count(f"pto.vmi.{name}") == 1
    assert "num_groups = 16, group_size = 16" in helper.source
    assert "!pto.vmi.vreg<64xui32>" in helper.source
    assert helper.source.count("pto.vmi.vinterpret_cast") == 2
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    source = tmp_path / "histogram.pto"
    llvm = tmp_path / "histogram.ll"
    source.write_text(helper.source)
    result = subprocess.run(
        [
            compiler,
            str(source),
            *ptoas_flags_for_source(helper.source, emit_llvm=True),
            "-o",
            str(llvm),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "llvm.hivm.chistv2" in llvm.read_text()
    assert "llvm.hivm.dhistv2" in llvm.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "dtype, byte_alias",
    [("FP4E2M1X2", True), ("FP4E1M2X2", True), ("FP8E4M3FN", True), ("FP8E4M3FN", False), ("FP8E5M2", False)],
)
def test_native_encoded_register_decode(dtype, byte_alias, tmp_path):
    packed = dtype.startswith("FP4")
    result = "BF16" if packed else "FP32"
    lanes = 128 if packed else 64
    # Sparse caches carry raw bytes; FP8 can also be loaded directly from GM.
    params = "" if byte_alias else f"input: pl.Tensor[[1, 64], pl.{dtype}]"
    if byte_alias:
        storage = "UINT8" if packed else "INT8"
        load = (
            f"raw = pl.tile.full([1, 64], pl.{storage}, 17)\n"
            f"    src = pl.tile.reinterpret_view(raw, pl.{dtype})"
        )
    else:
        load = "src = pl.tile.load(input, [0, 0], [1, 64], [1, 64], target_memory=pl.Mem.Vec)"
    function = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def kernel({params}):
    {load}
    dst = pl.tile.create([{lanes}], pl.{result}, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        x = pl.reg.load(src, lanes=64)
        y = pl.reg.convert(x, dtype=pl.{result})
        out = pl.reg.store(dst, value=y)
    consumer = pl.tile.add(out, out)
"""
    )
    assert isinstance(function, ir.Function)
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    program = lower(function)
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=True, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    source = bundle.helpers[0].source
    assert "pto.vmi.vload" in source and "pto.vmi.vcvt" in source
    if packed:
        assert "!pto.vmi.vreg<64x!pto.bf16x2>" in source
        assert "-> !pto.vmi.vreg<128xbf16>" in source
    lowered = _compile_native_register_source(source, tmp_path)
    assert re.search(r'pto.vlds .*dist = "UNPK4"', lowered)
    assert re.search(r'pto.vcvt .*part = "P0"', lowered)
    assert "pto.vmi." not in lowered


def _compile_native_register_source(source, tmp_path):
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "native_register.pto"
    output = tmp_path / "native_register.vpto"
    path.write_text(source)
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return output.read_text()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("rows, cols, size", [(16, 512, 17408), (32, 128, 8448)])
def test_bf16_row_plus_one_register_store_and_insert(rows, cols, size, tmp_path):
    # Fill every row of every NZ panel. Offsets count physical BF16 elements;
    # the row pitch includes one extra 32-byte block per panel.
    function = pl.parse(
        f"""@pl.function(type=pl.FunctionType.AIV)
def kernel(row_offset: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([128], pl.FP32, 1)
    nz: pl.Tile[
        [{rows}, {cols}], pl.BF16, pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                    fractal=512, compact=pl.CompactMode.row_plus_one),
    ] = pl.tile.create([{rows}, {cols}], pl.BF16, target_memory=pl.Mem.Vec)
    l1 = pl.tile.create([{rows * 2}, {cols}], pl.BF16, target_memory=pl.Mem.Mat)
    with pl.reg_scope():
        a = pl.reg.load(src, lanes=64)
        b = pl.reg.load(src, 64, lanes=64)
        b0 = pl.reg.convert(a, dtype=pl.BF16, rounding="R", saturate=False)
        b1 = pl.reg.convert(b, dtype=pl.BF16, rounding="R", saturate=False)
        mask = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop({rows}):
            for chunk in pl.hardware_loop({cols // 128}):
                offset = row * 16 + chunk * {128 * (rows + 1)}
                out = pl.reg.store(nz, offset, b0, mask, block_stride={rows + 1})
                out = pl.reg.store(out, offset + {64 * (rows + 1)}, b1, mask, block_stride={rows + 1})
    result = pl.tile.assemble(l1, nz, [row_offset, 0])
"""
    )
    assert isinstance(function, ir.Function)
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    program = lower(function)
    assert re.search(rf"pl.tile.alloc\(pl.Mem.Vec, {size}\)", python_print(program, format=False))
    source = codegen.PTOCodegen().generate(program, emit_tile_addr=True, emit_source_loc=False)
    assert re.search(rf"rows={rows}, cols={cols}, .*compact=2>", source)
    assert source.count("pto.vmi.vstore") == 2
    assert f"arith.constant {rows + 1} : i16" in source
    assert "pto.tinsert" in source
    # The execution ABI separates the VPTO VF from the EmitC tile caller;
    # PTOAS's VPTO tile-template library does not support Vec->Mat TINSERT.
    # Run the production pass pipeline as well, including outlining the VF.
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        optimized = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(
            ir.Program([function], "PaddedNZ", SPAN)
        )
    bundle = codegen.PTOCodegen().generate_bundle(optimized, emit_tile_addr=True, emit_source_loc=False)
    assert len(bundle.helpers) == 1
    lowered = _compile_native_register_source(bundle.helpers[0].source, tmp_path)
    assert re.search(r'pto.vcvt .*part = "EVEN".*rnd = "R".*sat = "NOSAT"', lowered)
    assert "pto.vsstb" in lowered
    assert "pto.tinsert" in bundle.caller_source
    path = tmp_path / "caller.pto"
    output = tmp_path / "caller.cpp"
    path.write_text(bundle.caller_source)
    compiler = find_ptoas_binary()
    assert compiler is not None
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    cpp = output.read_text()
    assert "TINSERT(" in cpp
    assert "CompactMode::RowPlusOne" in cpp


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("name", ["gather", "scatter"])
def test_indexed_scalar_base_offset_codegen(name):
    statement = (
        "y = pl.reg.gather(src, indices, m, base_offset=64)"
        if name == "gather"
        else "out = pl.reg.scatter(dst, indices, x, m, base_offset=64)"
    )
    function = frontend(name, "FP32", statement)
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert "reg_indexed_offset_base" in source
    assert source.count("pto.addptr") == 1
    assert source.count(f"pto.vmi.v{name}") == 1
    # Pointer movement must not create a vector add or broadcast of the base.
    assert "pto.vmi.vadds" not in source


def test_dynamic_indexed_scalar_base_codegen():
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel(base: pl.Scalar[pl.INDEX]):
    src = pl.tile.full([256], pl.FP32, 1)
    dst = pl.tile.full([256], pl.FP32, 0)
    with pl.reg_scope():
        indices = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        mask = pl.reg.full_mask(lanes=64)
        value = pl.reg.gather(src, indices, mask, base_offset=base)
        out = pl.reg.scatter(dst, indices, value, mask, base_offset=base)
    consumer = pl.tile.add(out, out)
""")
    printed = python_print(function, format=False)
    ir.assert_structural_equal(function, pl.parse(printed), enable_auto_mapping=True)
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert source.count("pto.addptr") == 2
    assert "pto.vmi.vadds" not in source
    assert source.count("pto.vmi.vgather") == 1
    assert source.count("pto.vmi.vscatter") == 1


@pytest.mark.ptoas_compile
def test_unmasked_deinterleave_fuses_bf16_load_and_grouped_reduction(tmp_path):
    # Omitting the mask makes every lane active. This all-active chain must
    # compile through PTOAS without an interleave_zero operation and retain
    # the paired-load and EVEN/ODD conversion fusion opportunities.
    function = pl.parse("""
@pl.function(type=pl.FunctionType.AIV)
def kernel():
    src = pl.tile.full([256], pl.BF16, 1)
    dst = pl.tile.full([128], pl.FP32, 0)
    with pl.reg_scope():
        first = pl.reg.load(src, offset=0, lanes=128)
        second = pl.reg.load(src, offset=128, lanes=128)
        even, odd = pl.reg.dintlv(first, second)
        x = pl.reg.convert(even, dtype=pl.FP32)
        y = pl.reg.convert(odd, dtype=pl.FP32)
        mask = pl.reg.full_mask(lanes=128)
        mx = pl.reg.abs(x, mask)
        my = pl.reg.abs(y, mask)
        mag = pl.reg.maximum(mx, my, mask)
        maximum = pl.reg.reduce_max(mag, mask, group_size=16)
        spread = pl.reg.group_broadcast(maximum, lanes=128)
        out = pl.reg.store(dst, value=spread)
    consumer = pl.tile.add(out, out)
""")
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    assert "interleave_zero" not in source
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / "deinterleave.pto"
    output = tmp_path / "deinterleave.vpto"
    path.write_text(source)
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lowered = output.read_text()
    assert lowered.count('"DINTLV_B16"') == 1
    assert lowered.count('part = "EVEN"') == 2
    assert lowered.count('part = "ODD"') == 2
    assert lowered.count("pto.vcgmax") == 1


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("kind", ["scale_pairs", "float_payload"])
def test_compact_scale_packing_and_float_payload_interleave(kind, tmp_path):
    # vselr does not accept compact exponent vectors in PTOAS 0.72. These
    # same-source unmasked deinterleaves preserve the low four packed pairs
    # using only supported logical operations. For payloads, interleave before
    # FP8 conversion: interleave_store over two logical 128-byte vectors has no
    # registered layout relation in the pinned PTOAS.
    bodies = {
        "scale_pairs": """
    dst = pl.tile.full([128], pl.UINT16, 0)
    with pl.reg_scope():
        exp = pl.reg.index_gen(0, lanes=8, dtype=pl.INT32)
        even, odd = pl.reg.dintlv(exp, exp)
        mask = pl.reg.full_mask(lanes=8)
        odd_shift = pl.reg.shift_lefts(odd, 8, mask)
        packed = pl.reg.bitwise_or(even, odd_shift, mask)
        halves = pl.reg.interpret_cast(packed, dtype=pl.UINT16)
        pairs, unused = pl.reg.dintlv(halves, halves)
        lane = pl.reg.index_gen(0, lanes=16, dtype=pl.UINT16)
        full = pl.reg.full_mask(lanes=16)
        offsets = pl.reg.shift_lefts(lane, 4, full)
        first_four = pl.reg.active_mask(4, lanes=16)
        out = pl.reg.scatter(dst, offsets, pairs, first_four)
    consumer = pl.tile.add(out, out)
""",
        "float_payload": """
    src = pl.tile.full([256], pl.BF16, 1)
    dst = pl.tile.full([256], pl.INT8, 0)
    with pl.reg_scope():
        first = pl.reg.load(src, offset=0, lanes=128)
        second = pl.reg.load(src, offset=128, lanes=128)
        even, odd = pl.reg.dintlv(first, second)
        x = pl.reg.convert(even, dtype=pl.FP32)
        y = pl.reg.convert(odd, dtype=pl.FP32)
        lo, hi = pl.reg.intlv(x, y)
        ql = pl.reg.convert(lo, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
        qh = pl.reg.convert(hi, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
        bl = pl.reg.interpret_cast(ql, dtype=pl.INT8)
        bh = pl.reg.interpret_cast(qh, dtype=pl.INT8)
        updated = pl.reg.store(dst, offset=0, value=bl)
        out = pl.reg.store(updated, offset=128, value=bh)
    consumer = pl.tile.add(out, out)
""",
    }
    function = pl.parse("@pl.function(type=pl.FunctionType.AIV)\ndef kernel():\n" + bodies[kind])
    source = codegen.PTOCodegen().generate(lower(function), emit_source_loc=False)
    compiler = find_ptoas_binary()
    if compiler is None:
        pytest.skip("PTOAS is unavailable")
    path = tmp_path / f"{kind}.pto"
    output = tmp_path / f"{kind}.vpto"
    path.write_text(source)
    result = subprocess.run(
        [compiler, str(path), "--pto-arch=a5", "--pto-level=level3", "--emit-vpto", "-o", str(output)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lowered = output.read_text()
    assert "pto.vmi." not in lowered
    if kind == "scale_pairs":
        assert lowered.count("pto.vdintlv") == 2
        assert lowered.count("pto.vscatter") == 1
    else:
        assert lowered.count('"DINTLV_B16"') == 1
        assert lowered.count("pto.vcvt") == 4


@pytest.mark.parametrize(
    ("mask", "expect_repack"),
    [
        ("pl.reg.full_mask(lanes=64)", False),
        ("pl.reg.active_mask(64, lanes=64)", False),
        ("pl.reg.active_mask(32, lanes=64)", True),
    ],
)
def test_register_cast_direct_write_requires_all_lanes(mask, expect_repack):
    # A partial write must preserve the initialized lanes in the flat tile.
    # A full write can produce padded NZ directly in the register helper.
    stores = []
    for offset in range(0, 64 * 64, 64):
        stores.extend(
            [
                f"v = pl.reg.load(src, {offset}, lanes=64)",
                'w = pl.reg.convert(v, dtype=pl.BF16, rounding="R", saturate=False)',
                f"y = pl.reg.store(y, {offset}, w, mask)",
            ]
        )
    body = "\n        ".join(stores)
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.InCore)
def kernel(a: pl.Tensor[[64,64],pl.FP32], b: pl.Tensor[[64,64],pl.BF16],
           out: pl.Out[pl.Tensor[[64,64],pl.FP32]]) -> pl.Tensor[[64,64],pl.FP32]:
    x = pl.load(a, [0,0], [64,64], target_memory=pl.Mem.Vec)
    src = pl.reshape(x, [4096])
    y = pl.tile.full([4096], pl.BF16, 0)
    with pl.reg_scope():
        mask = {mask}
        {body}
    mat = pl.tile.move(pl.reshape(y, [64,64]), target_memory=pl.Mem.Mat)
    rhs = pl.load(b, [0,0], [64,64], target_memory=pl.Mem.Mat)
    return pl.store(pl.matmul(mat, rhs), [0,0], out)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.PYPTO,
        _backend=backend.get_backend_instance(backend.BackendType.Ascend950),
    ):
        manager = PassManager.get_strategy(OptimizationStrategy.AutoLayout)
        lowered = manager.run_passes(ir.Program([function], "RegisterCast", SPAN))
    vector = next(f for f in lowered.functions.values() if f.func_type == pl.FunctionType.AIV)
    emitted = python_print(vector)
    assert ("fractal_nz_row_plus_one" in emitted) == expect_repack
    (helper,) = [f for f in lowered.functions.values() if f.func_type == pl.FunctionType.VF]
    assert ("block_stride=65" in python_print(helper)) == (not expect_repack)


def _register_fifo_input(
    cols,
    *,
    rows=32,
    second_reader=False,
    epochs: int | str = 64,
    dtype="BF16",
    schedule="unrolled",
    defect="",
):
    def cast(offset):
        extra = {
            "interleaved": ["w = pl.reg.add(w, w)"],
            "read_destination": [f"prior = pl.reg.load(y, {offset}, lanes=64)", "w = pl.reg.add(w, prior)"],
        }
        return [
            f"v = pl.reg.load(flat, {offset}, lanes=64)",
            f'w = pl.reg.convert(v, dtype=pl.{dtype}, rounding="R", saturate=False)',
            *extra.get(defect, []),
            f"y = pl.reg.store(y, {offset}, w, mask)",
        ]

    count = rows * cols // 64 - int(defect == "hole")
    if schedule == "flat_loop":
        stride = 32 if defect == "overlap" else 64
        stores = [
            f"for index in pl.hardware_loop({count}):",
            *(f"    {s}" for s in cast(f"index * {stride}")),
        ]
    elif schedule == "row_loop":
        stores = [f"for index in pl.hardware_loop({rows}):"]
        for col in range(0, cols, 64):
            stores.extend(f"    {s}" for s in cast(f"index * {cols} + {col}"))
    else:
        stores = [s for start in range(count) for s in cast(64 * start)]
    body = "\n            ".join(stores)
    mask = "pl.reg.active_mask(63, lanes=64)" if defect == "mask" else "pl.reg.full_mask(lanes=64)"
    side_param = f", side: pl.Out[pl.Tensor[[{rows},{cols}],pl.{dtype}]]" if second_reader else ""
    observe_nd = "pl.store(nd, [0,0], side)" if second_reader else ""
    trip_param = ", trips: pl.Scalar[pl.INDEX]" if epochs == "trips" else ""
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.InCore)
def kernel(a: pl.Tensor[[2,{rows},{cols}],pl.FP32], b: pl.Tensor[[{cols},64],pl.{dtype}],
           out: pl.Out[pl.Tensor[[{rows},64],pl.FP32]]{side_param}{trip_param}
           ) -> pl.Tensor[[{rows},64],pl.FP32]:
    for e in pl.range({epochs}):
        x = pl.tile.load(a, [e%2,0,0], [1,{rows},{cols}], [1,{rows},{cols}], target_memory=pl.Mem.Vec)
        flat = pl.reshape(x, [{rows * cols}])
        y = pl.tile.full([{rows * cols}], pl.{dtype}, 0)
        with pl.reg_scope():
            mask = {mask}
            {body}
        nd = pl.reshape(y, [{rows},{cols}])
        {observe_nd}
        rhs = pl.load(b, [0,0], [{cols},64], target_memory=pl.Mem.Mat)
        mat = pl.tile.move(nd, target_memory=pl.Mem.Mat)
        out = pl.store(pl.matmul(mat, rhs), [0,0], out)
    return out
""")
    assert isinstance(function, ir.Function)
    return ir.Program([function], "RegisterFifo", SPAN)


def _lower_fifo_route(program, route, solver, directory):
    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.PYPTO,
        _backend=backend.get_backend_instance(backend.BackendType.Ascend950),
    ):
        for step in PassManager.get_strategy(OptimizationStrategy.AutoLayout).passes:
            if route and step.get_name() == "AutoLayout":
                before, after = directory / "before.msgpack", directory / "after.msgpack"
                ir.serialize_to_file(program, str(before))
                subprocess.run(
                    [str(solver), "force-vec-to-mat", str(before), str(after), "mixed-fifo", route],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                selected = ir.deserialize_from_file(str(after))
                assert isinstance(selected, ir.Program)
                program = selected
            else:
                program = step(program)
    assert isinstance(program, ir.Program)
    return program


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("rows", "source", "expected_routes"),
    [
        (16, "fresh", {"direct", "plain", "row-plus-one"}),
        (16, "alias", {"direct", "plain", "row-plus-one"}),
        (16, "filled", {"direct", "plain", "row-plus-one"}),
        (64, "filled", {"direct", "plain", "row-plus-one"}),
        (16, "partial", {"plain", "row-plus-one"}),
        (16, "partial_multiply", {"plain", "row-plus-one"}),
        (16, "filled_multiply", {"direct", "plain", "row-plus-one"}),
        (16, "shrink_then_fill", {"direct", "plain", "row-plus-one"}),
    ],
)
def test_one_panel_fifo_initialized_storage(direct_nz_probe, rows, source, expected_routes):
    solver, directory = direct_nz_probe
    valid = f"{rows}, 16" if source in ("fresh", "alias") else "height, 1"
    if source == "shrink_then_fill":
        valid = f"{rows}, 8"
    statements = {
        "fresh": "src = part",
        "alias": "alias = part\n        src = alias",
        "filled": (
            f"pad = pl.tile.fillpad(part, pad_value=pl.PadValue.zero)\n"
            f"        src = pl.tile.set_validshape(pad, {rows}, 16)"
        ),
        "partial": f"src = pl.tile.set_validshape(part, {rows}, 16)",
        "partial_multiply": (
            f"wide = pl.tile.set_validshape(part, {rows}, 16)\n        src = pl.tile.muls(wide, 1.0)"
        ),
        "filled_multiply": (
            "pad = pl.tile.fillpad(part, pad_value=pl.PadValue.zero)\n"
            f"        wide = pl.tile.set_validshape(pad, {rows}, 16)\n"
            "        src = pl.tile.muls(wide, 1.0)"
        ),
        "shrink_then_fill": (
            f"narrow = pl.tile.set_validshape(part, {rows}, 4)\n"
            "        src = pl.tile.fillpad(narrow, pad_value=pl.PadValue.zero)"
        ),
    }
    program = pl.parse(f"""@pl.program
class OnePanel:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(self, x: pl.Tensor[[{rows}, 16], pl.BF16], height: pl.Scalar[pl.INDEX],
             rhs: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[{rows}, 16], pl.FP32]]):
        part = pl.tile.load(x, [0, 0], [{rows}, 16], [{valid}], target_memory=pl.Mem.Vec)
        {statements[source]}
        left = pl.tile.move(src, target_memory=pl.Mem.Left)
        right = pl.tile.load(rhs, [0, 0], [16, 16], [16, 16], target_memory=pl.Mem.Mat)
        pl.store(pl.matmul(left, right), [0, 0], out)
""")
    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.PYPTO,
        _backend=backend.get_backend_instance(backend.BackendType.Ascend950),
    ):
        before, after = directory / "one_panel_before.msgpack", directory / "one_panel_after.msgpack"
        for step in PassManager.get_strategy(OptimizationStrategy.AutoLayout).passes:
            if step.get_name() == "AutoLayout":
                ir.serialize_to_file(program, str(before))
                listed = subprocess.run(
                    [str(solver), "list-vec-to-mat", str(before)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                routes = list(csv.DictReader(listed.stdout.splitlines(), delimiter="\t"))
                assert len({row["op_id"] for row in routes}) == 1, listed.stdout
                available = {row["route"] for row in routes if row["pricing"] != "unavailable"}
                assert available == expected_routes | {"plain-private", "row-plus-one-private"}
                site = routes[0]["op_id"]
                forced = subprocess.run(
                    [str(solver), "force-vec-to-mat-sites", str(before), str(after), f"{site}=direct"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if "direct" in expected_routes:
                    assert forced.returncode == 0, forced.stderr
                    program = ir.deserialize_from_file(str(after))
                    continue
                assert forced.returncode != 0 and "unavailable" in forced.stderr
            program = step(program)
    assert isinstance(program, ir.Program)
    endpoints = [
        f for f in program.functions.values() if f.func_type in (pl.FunctionType.AIV, pl.FunctionType.AIC)
    ]
    caller = (
        codegen.PTOCodegen()
        .generate_bundle(ir.Program(endpoints, "OnePanel", SPAN), emit_tile_addr=True, emit_source_loc=False)
        .caller_source
    )
    (push,) = [line for line in caller.splitlines() if "pto.tpush_to_aic" in line]
    assert ("blayout=row_major, slayout=none_box" in push) == ("direct" in expected_routes)
    repacks = re.findall(r"pto\.tmov ins\([^\n]+loc=vec[^\n]+outs\([^\n]+loc=vec", caller)
    assert len(repacks) == int("direct" not in expected_routes)
    if source == "filled":
        (fill,) = [line for line in caller.splitlines() if "pto.tfillpad" in line]
        fill_output = re.search(r"outs\((%[\w.]+)", fill)
        push_input = re.search(r"tpush_to_aic\((%[\w.]+)", push)
        assert fill_output is not None and push_input is not None
        assert fill_output.group(1) == push_input.group(1)
    pto, cpp = directory / "one_panel.pto", directory / "one_panel.cpp"
    pto.write_text(caller)
    ptoas = find_ptoas_binary()
    assert ptoas is not None
    subprocess.run(
        [ptoas, str(pto), "--pto-arch=a5", "--pto-level=level3", "-o", str(cpp)],
        check=True,
        timeout=120,
    )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("shape", "epochs", "route", "pitch", "repack"),
    [
        ((32, 64), 64, "plain", 1, True),
        ((32, 64), 64, "row-plus-one", 1, True),
        ((32, 64), 64, "register-nz", 32, False),
        ((32, 64), 64, "register-row-plus-one", 33, False),
        ((32, 64), 64, None, 33, False),
        ((32, 128), 64, "register-row-plus-one", 33, False),
        ((32, 128), 64, None, 33, False),
        ((16, 256), 15, "plain", 1, True),
        ((16, 256), 15, "row-plus-one", 1, True),
        ((16, 256), 15, "register-nz", 16, False),
        ((16, 256), 15, "register-row-plus-one", 17, False),
        ((16, 256), 15, None, 17, False),
        ((32, 64), "trips", "register-row-plus-one", 33, False),
        ((32, 64), "trips", None, 33, False),
    ],
)
def test_register_fifo_routes(shape, epochs, route, pitch, repack, direct_nz_probe):
    rows, cols = shape
    # One source program for all four routes, including the ordinary unforced compiler.
    solver, directory = direct_nz_probe
    program = _lower_fifo_route(
        _register_fifo_input(cols, rows=rows, epochs=epochs), route, solver, directory
    )
    vf = next(f for f in program.functions.values() if f.func_type == pl.FunctionType.VF)
    endpoints = [
        f for f in program.functions.values() if f.func_type in (pl.FunctionType.AIV, pl.FunctionType.AIC)
    ]
    bundle = codegen.PTOCodegen().generate_bundle(
        ir.Program([*endpoints, vf], "RegisterFifo", SPAN), emit_tile_addr=True, emit_source_loc=False
    )
    (push,) = [line for line in bundle.caller_source.splitlines() if "pto.tpush_to_aic" in line]
    assert "pto.tpop_from_aiv" in bundle.caller_source
    expect_padded = route in (None, "row-plus-one", "register-row-plus-one")
    assert ("compact=2" in push) == expect_padded
    repacks = re.findall(r"pto\.tmov ins\([^\n]+loc=vec[^\n]+outs\([^\n]+loc=vec", bundle.caller_source)
    assert len(repacks) == int(repack)
    assert len(bundle.helpers) == 1
    vpto = _compile_native_register_source(bundle.helpers[0].source, directory)
    if not repack:
        assert vpto.lower().count("pto.vsstb ") == rows * cols // 64
        # Reconstruct every element address from the final stores and compare
        # against the NZ panel mapping, including the untouched padding rows.
        register_ir = python_print(vf)
        stores = re.findall(r"pl\.reg\.store\([^,]+, (\d+),[^\n]+block_stride=(\d+)", register_ir)
        assert len(stores) == rows * cols // 64
        for store, (base, stride) in enumerate(stores):
            assert int(stride) == pitch
            for lane in range(64):
                row, col = divmod(store * 64 + lane, cols)
                address = int(base) + (lane // 16) * int(stride) * 16 + lane % 16
                assert address == ((col // 16) * pitch + row) * 16 + col % 16
    pto, cpp = directory / "caller.pto", directory / "caller.cpp"
    pto.write_text(bundle.caller_source)
    ptoas = find_ptoas_binary()
    assert ptoas is not None
    subprocess.run(
        [ptoas, str(pto), "--pto-arch=a5", "--pto-level=level3", "-o", str(cpp)],
        check=True,
        timeout=120,
    )


def test_direct_register_fifo_preserves_other_reader(direct_nz_probe):
    solver, directory = direct_nz_probe
    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.PYPTO,
        _backend=backend.get_backend_instance(backend.BackendType.Ascend950),
    ):
        program = _register_fifo_input(64, second_reader=True)
        for step in PassManager.get_strategy(OptimizationStrategy.AutoLayout).passes:
            if step.get_name() == "AutoLayout":
                break
            program = step(program)
        before, after = directory / "before.msgpack", directory / "after.msgpack"
        ir.serialize_to_file(program, str(before))
        result = subprocess.run(
            [str(solver), "force-vec-to-mat", str(before), str(after), "mixed-fifo", "register-row-plus-one"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode != 0
        assert "unavailable" in result.stderr
        assert not after.exists()


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("rows", "cols", "dtype", "schedule", "defect", "padded"),
    [
        (16, 192, "FP16", "flat_loop", "", True),
        (16, 192, "FP16", "row_loop", "", False),
        (16, 192, "FP16", "row_loop", "", True),
        (32, 128, "BF16", "row_loop", "interleaved", True),
        (16, 64, "FP16", "unrolled", "", True),
    ],
)
def test_affine_flat_register_fifo(rows, cols, dtype, schedule, defect, padded, direct_nz_probe):
    solver, directory = direct_nz_probe
    program = _lower_fifo_route(
        _register_fifo_input(cols, rows=rows, dtype=dtype, schedule=schedule, defect=defect),
        "register-row-plus-one" if padded else "register-nz",
        solver,
        directory,
    )
    functions = [
        f
        for f in program.functions.values()
        if f.func_type in (pl.FunctionType.AIV, pl.FunctionType.AIC, pl.FunctionType.VF)
    ]
    vf = next(f for f in functions if f.func_type == pl.FunctionType.VF)

    class Stores(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.calls = []

        def visit_call(self, op):
            if op.op.name == ir.get_op("reg.store").name:
                self.calls.append(op)
            super().visit_call(op)

    def address(expr, index):
        if isinstance(expr, ir.ConstInt):
            return expr.value
        if isinstance(expr, ir.Var):
            assert expr.name_hint.startswith("index")
            return index
        left, right = address(expr.left, index), address(expr.right, index)
        if isinstance(expr, ir.Add):
            return left + right
        if isinstance(expr, ir.Mul):
            return left * right
        if isinstance(expr, ir.Sub):
            return left - right
        assert schedule != "row_loop", "invariant columns must not require per-row quotient or remainder"
        if isinstance(expr, ir.FloorDiv):
            return left // right
        assert isinstance(expr, ir.FloorMod)
        return left % right

    stores = Stores()
    stores.visit_function(vf)
    iterations = {"flat_loop": rows * cols // 64, "row_loop": rows, "unrolled": 1}[schedule]
    pitch = rows + int(padded)
    packed = bytearray(b"\xff\xff" * (pitch * cols))
    logical = b"".join(n.to_bytes(2, "little") for n in range(rows * cols))
    assert len(stores.calls) * iterations * 64 == rows * cols
    for i in range(iterations):
        for j, store in enumerate(stores.calls):
            base = address(store.args[1], i)
            assert store.kwargs["block_stride"] == pitch
            for lane in range(64):
                nd = (i * len(stores.calls) + j) * 64 + lane
                nz = (base + lane // 16 * pitch * 16 + lane % 16) * 2
                assert packed[nz : nz + 2] == b"\xff\xff"
                packed[nz : nz + 2] = logical[nd * 2 : nd * 2 + 2]
    decoded = b"".join(
        packed[2 * addr : 2 * addr + 2]
        for row in range(rows)
        for col in range(cols)
        for addr in [(col // 16 * pitch + row) * 16 + col % 16]
    )
    assert decoded == logical
    if padded:
        for panel in range(cols // 16):
            padding = (panel * pitch + rows) * 32
            assert packed[padding : padding + 32] == b"\xff" * 32

    bundle = codegen.PTOCodegen().generate_bundle(
        ir.Program(functions, "AffineFlatRegisterFifo", SPAN),
        emit_tile_addr=True,
        emit_source_loc=False,
    )
    assert (
        "compact=2" in next(line for line in bundle.caller_source.splitlines() if "pto.tpush_to_aic" in line)
    ) == padded
    assert not re.search(r"pto\.tmov ins\([^\n]+loc=vec[^\n]+outs\([^\n]+loc=vec", bundle.caller_source)
    assert "pto.vsstb " in _compile_native_register_source(bundle.helpers[0].source, directory).lower()


@pytest.mark.parametrize(
    ("cols", "defect"), [(64, "hole"), (64, "overlap"), (64, "mask"), (96, ""), (64, "read_destination")]
)
def test_affine_flat_register_fifo_rejects_unsafe_stores(cols, defect, direct_nz_probe):
    solver, directory = direct_nz_probe
    program = _register_fifo_input(cols, rows=16, schedule="flat_loop", defect=defect)
    with pytest.raises(subprocess.CalledProcessError) as error:
        _lower_fifo_route(program, "register-nz", solver, directory)
    assert "unavailable" in error.value.stderr


@pytest.mark.ptoas_compile
def test_per_site_fifo_routes(direct_nz_probe):
    solver, directory = direct_nz_probe
    source, target = directory / "sites_before.msgpack", directory / "sites_after.msgpack"
    program = pl.parse_program("""@pl.program
class SiteRoutes:
    @pl.function
    def mixed(self, x: pl.Tensor[[32, 64], pl.FP32], w: pl.Tensor[[64, 16], pl.FP16],
              initial: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
              side: pl.Out[pl.Tensor[[32, 64], pl.FP16]],
              out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]) -> pl.Tensor[[32, 16], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            rhs = pl.tile.load(w, [0, 0], [64, 16], target_memory=pl.Mem.Mat)
            for none_lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                whole = pl.tile.load(x, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
                whole_fp16 = pl.tile.cast(whole, pl.FP16, mode="rint", saturation_mode="off")
                first = pl.aic_gather(whole_fp16)
            initial = pl.tile.store(pl.tile.matmul(first, rhs), [0, 0], initial)
        with pl.at(level=pl.Level.CORE_GROUP):
            rhs = pl.tile.load(w, [0, 0], [64, 16], target_memory=pl.Mem.Mat)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                half = pl.tile.load(x, [lane * 16, 0], [16, 64], target_memory=pl.Mem.Vec)
                shared = pl.tile.cast(half, pl.FP16, mode="rint", saturation_mode="off")
                side = pl.tile.store(shared, [lane * 16, 0], side)
                second = pl.aic_gather(shared)
                exclusive = pl.tile.cast(half, pl.FP16, mode="rint", saturation_mode="off")
                third = pl.aic_gather(exclusive)
            acc = pl.tile.matmul(second, rhs)
            acc = pl.tile.matmul_acc(acc, third, rhs)
            out = pl.tile.store(acc, [0, 0], out)
        return out
""")

    def run(command, *args, succeeds=True):
        result = subprocess.run(
            [str(solver), command, str(source), *map(str, args)],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if succeeds:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode != 0
        return result

    def read_sites(result):
        sites = {}
        for row in csv.DictReader(result.stdout.splitlines(), delimiter="\t"):
            if row["op_name"] == "tile.aic_gather":
                sites.setdefault(row["op_id"], {})[row["route"]] = row
        return sites

    def selected(sites, site):
        (route,) = [route for route, row in sites[site].items() if row["selected"] == "yes"]
        return route

    def make_bundle(lowered, group):
        # NONE and UP_DOWN belong to different core groups. Compile one
        # AIC/AIV pair at a time, together with its local register helpers.
        endpoints = [
            f
            for f in lowered.functions.values()
            if f.name.startswith(f"mixed_incore_{group}_")
            and f.func_type in (pl.FunctionType.AIV, pl.FunctionType.AIC, pl.FunctionType.VF)
        ]
        return codegen.PTOCodegen().generate_bundle(
            ir.Program(endpoints, "SiteRoutes", SPAN),
            emit_tile_addr=True,
            emit_source_loc=False,
        )

    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.PYPTO,
        _backend=backend.get_backend_instance(backend.BackendType.Ascend950),
    ):
        tail = iter(PassManager.get_strategy(OptimizationStrategy.AutoLayout).passes)
        for step in tail:
            if step.get_name() == "AutoLayout":
                break
            program = step(program)
        tail = list(tail)
        ir.serialize_to_file(program, str(source))
        sites = read_sites(run("list-vec-to-mat"))
        assert len(sites) == 3
        (whole,) = [site for site, routes in sites.items() if "backend" in routes]
        (exclusive,) = [
            site for site, routes in sites.items() if routes["register-nz"]["producer"] == "register"
        ]
        (shared,) = sites.keys() - {whole, exclusive}
        assert sites[whole]["plain"]["pricing"] == "unavailable"
        assert sites[shared]["register-nz"]["pricing"] == "unavailable"
        assert sites[exclusive]["register-row-plus-one"]["pitch"] == "17"

        command = "force-vec-to-mat-sites"
        bad = run(command, target, f"{whole}=plain", succeeds=False)
        assert "unavailable" in bad.stderr and not target.exists()
        bad = run(command, target, f"{shared}=plain", f"{shared}=row-plus-one", succeeds=False)
        assert "Duplicate" in bad.stderr and not target.exists()
        bad = run(command, target, "unknown=plain", succeeds=False)
        assert "Unknown Vec-to-Mat site" in bad.stderr and not target.exists()
        bad = run(command, target, f"{shared}=unknown", succeeds=False)
        assert "route 'unknown' unavailable" in bad.stderr and not target.exists()
        forced = read_sites(run(command, target, f"{shared}=row-plus-one", f"{exclusive}=register-nz"))
        assert selected(forced, whole) == "backend"
        assert selected(forced, shared) == "row-plus-one-private"
        assert selected(forced, exclusive) == "register-nz"
        assert "excluded by probe request" in forced[exclusive]["plain-private"]["detail"]

        def lower_selected():
            lowered = ir.deserialize_from_file(str(target))
            for step in tail:
                lowered = step(lowered)
            return make_bundle(lowered, 0), make_bundle(lowered, 1)

        baseline, bundle = lower_selected()
        pushes = [
            line
            for group in (baseline, bundle)
            for line in group.caller_source.splitlines()
            if "pto.tpush_to_aic" in line
        ]
        assert len(pushes) == 3
        assert [("split = 1" in line, "compact=2" in line) for line in pushes] == [
            (False, False),
            (True, True),
            (True, False),
        ]
        assert len(bundle.helpers) == 1

        # The split lane owns a local pack. Change the producer and pack
        # prices separately while leaving the transfer at its native price.
        routes = {r for r, row in sites[exclusive].items() if row["pricing"] != "unavailable"}
        assert routes == {"plain-private", "row-plus-one-private", "register-nz", "register-row-plus-one"}
        bad = run("price-vec-to-mat-sites", target, f"{exclusive}=plain=0", succeeds=False)
        assert "COMPONENT:LAYOUT" in bad.stderr
        for route in sorted(routes):
            direct = route.startswith("register-")
            padded = "row-plus-one" in route
            pitch = "row-plus-one" if padded else "plain"
            costs = {
                "producer:flat": int(direct),
                "producer:plain": 1,
                "producer:row-plus-one": 1,
                "pack:plain": 1,
                "pack:row-plus-one": 1,
            }
            costs[f"{'producer' if direct else 'pack'}:{pitch}"] = 0
            assignments = [f"{exclusive}={key}={penalty * 1000000}" for key, penalty in costs.items()]
            priced = read_sites(run("price-vec-to-mat-sites", target, *assignments))
            assert selected(priced, exclusive) == route
            assert selected(priced, whole) == selected(sites, whole)
            _, bundle = lower_selected()
            push = [line for line in bundle.caller_source.splitlines() if "pto.tpush_to_aic" in line][-1]
            assert ("compact=2" in push) == padded
            assert bool(bundle.helpers) == direct
            if bundle.helpers:
                assert "pto.vsstb" in _compile_native_register_source(bundle.helpers[0].source, directory)


def _nz_register_producer_program(
    strategy,
    extra_use,
    mixed=False,
    cross_row=False,
    late_destination=False,
    probe=None,
    *,
    dtype="BF16",
    rows=32,
    held_width=None,
    two_slots=False,
):
    # The VF computes an ordinary flat tile. Only its sole Mat reader can
    # consume the new physical order; a second reader keeps the original layout.
    func_type = "InCore" if mixed else "AIV"
    consumer = (
        "result = pl.tile.move(y, target_memory=pl.Mem.Mat)"
        if mixed
        else "result = pl.tile.assemble(l1,y,[0,0])"
    )
    extra = "again = pl.tile.assemble(l1, y, [0,0])" if extra_use else ""
    destination = f"l1 = pl.tile.create([{rows},128], dtype=pl.{dtype}, target_memory=pl.Mem.Mat)"
    params = (
        f"src: pl.Tensor[[128,{held_width}],pl.FP16], sink: pl.Out[pl.Tensor[[128,{held_width}],pl.FP16]]"
        if held_width
        else ""
    )
    pressure_load = (
        f"held = pl.load(src, [0,0], [128,{held_width}], target_memory=pl.Mem.Vec)" if held_width else ""
    )
    if two_slots:
        binding = f'pl.Tile[[128,{held_width}], pl.FP16, pl.MemRef("held_slots", slots=2)[1], pl.Mem.Vec]'
        pressure_load = pressure_load.replace("held =", f"held: {binding} =")
    pressure_store = "pl.store(held, [0,0], sink)" if held_width else ""
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.{func_type})
def producer({params}):
    {pressure_load}
    seed = pl.tile.full([64], pl.FP32, 1)
    y: pl.Tile[[{rows},128], pl.{dtype}, pl.Mem.Vec, pl.TileView(stride=[128,1])] = pl.tile.create(
        [{rows},128], dtype=pl.{dtype}, target_memory=pl.Mem.Vec
    )
    {"" if late_destination else destination}
    with pl.reg_scope():
        v = pl.reg.load(seed, lanes=64)
        w = pl.reg.convert(v, dtype=pl.{dtype}, rounding="R", saturate=False)
        for row in pl.hardware_loop({rows - 1 if cross_row else rows}):
            lo = pl.reg.store(y,row*128,w)
            hi = pl.reg.store(lo,row*128+{96 if cross_row else 64},w)
    {destination if late_destination else ""}
    {consumer}
    {extra}
    {pressure_store}
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.PYPTO,
        _backend=backend.get_backend_instance(backend.BackendType.Ascend950),
    ):
        program = ir.Program([function], "ProducedNZ", SPAN)
        manager = PassManager.get_strategy(strategy)
        if probe:
            solver, directory = probe
            before = directory / "before.msgpack"
            after = directory / "after.msgpack"
            prefix, suffix = passes.PassPipeline(), passes.PassPipeline()
            pipeline = prefix
            for step in manager.passes:
                if step.get_name() == "AutoLayout":
                    pipeline = suffix
                else:
                    pipeline.add_pass(step)
            assert pipeline is suffix
            ir.serialize_to_file(prefix.run(program), str(before))
            protocol = "mixed-fifo" if mixed else "aiv-insert"
            subprocess.run(
                [str(solver), "force-vec-to-mat", str(before), str(after), protocol, "register-nz"],
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            selected = ir.deserialize_from_file(str(after))
            assert isinstance(selected, ir.Program)
            lowered = suffix.run(selected)
        else:
            lowered = manager.run_passes(program)
    functions = [
        f for f in lowered.functions.values() if f.func_type in (pl.FunctionType.AIV, pl.FunctionType.VF)
    ]
    return ir.Program(functions, "ProducedNZVector", SPAN)


def _nz_register_producer_bundle(
    strategy, extra_use, mixed=False, cross_row=False, late_destination=False, probe=None, *, dtype="BF16"
):
    return codegen.PTOCodegen().generate_bundle(
        _nz_register_producer_program(
            strategy, extra_use, mixed, cross_row, late_destination, probe, dtype=dtype
        ),
        emit_tile_addr=True,
        emit_source_loc=False,
    )


@pytest.mark.parametrize(
    "strategy,extra_use",
    [
        (OptimizationStrategy.AutoLayout, False),
        (OptimizationStrategy.AutoLayout, True),
        (OptimizationStrategy.Default, False),
    ],
)
def test_unpriced_nz_register_producer_uses_existing_route(strategy, extra_use):
    bundle = _nz_register_producer_bundle(strategy, extra_use)
    assert len(bundle.helpers) == 1
    vf = bundle.helpers[0].source
    assert vf.count("pto.vmi.vstore") == 2
    assert "pto.tinsert" in bundle.caller_source
    assert "pto.tmov" in bundle.caller_source
    assert "arith.constant 32 : i16" not in vf


@pytest.fixture
def direct_nz_probe(tmp_path):
    root = Path(__file__).resolve().parents[3]
    solver = Path(os.environ.get("PYPTO_AUTO_LAYOUT_SOLVER", root / "build/tests/ut/cpp/auto_layout_solver"))
    if not solver.is_file():
        pytest.skip("Build the auto_layout_solver compiler probe or set PYPTO_AUTO_LAYOUT_SOLVER")
    return solver, tmp_path


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("dtype", ["FP16", "BF16"])
def test_automatic_nz_register_producer_ptoas(tmp_path, direct_nz_probe, dtype):
    bundle = _nz_register_producer_bundle(
        OptimizationStrategy.AutoLayout, False, probe=direct_nz_probe, dtype=dtype
    )
    vf = _compile_native_register_source(bundle.helpers[0].source, tmp_path)
    assert "vsstb" in vf.lower()
    pto = tmp_path / "caller.pto"
    cpp = tmp_path / "caller.cpp"
    pto.write_text(bundle.caller_source)
    compiler = find_ptoas_binary()
    assert compiler is not None
    result = subprocess.run(
        [compiler, str(pto), "--pto-arch=a5", "--pto-level=level3", "-o", str(cpp)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "TINSERT" in cpp.read_text()


def test_automatic_nz_register_producer_fifo(direct_nz_probe):
    bundle = _nz_register_producer_bundle(
        OptimizationStrategy.AutoLayout, False, mixed=True, probe=direct_nz_probe
    )
    assert "arith.constant 32 : i16" in bundle.helpers[0].source
    assert "pto.tmov" not in bundle.caller_source
    assert "pto.tpush" in bundle.caller_source


@pytest.mark.parametrize("direct", [False, True])
def test_nz_register_producer_addresses(direct, request):
    probe = request.getfixturevalue("direct_nz_probe") if direct else None
    program = _nz_register_producer_program(OptimizationStrategy.AutoLayout, False, probe=probe)
    vf = next(f for f in program.functions.values() if f.func_type == pl.FunctionType.VF)

    class MemoryOps(ir.IRVisitor):
        def __init__(self):
            super().__init__()
            self.stores = []
            self.moves = []

        def visit_call(self, op):
            if op.op.name == ir.get_op("reg.store").name:
                self.stores.append(op)
            elif op.op.name == ir.get_op("tile.move").name:
                self.moves.append(op)
            super().visit_call(op)

    def address(expr, row):
        if isinstance(expr, ir.ConstInt):
            return expr.value
        if isinstance(expr, ir.Var):
            assert expr.name_hint.startswith("row")
            return row
        if isinstance(expr, ir.Add):
            return address(expr.left, row) + address(expr.right, row)
        assert isinstance(expr, ir.Mul)
        return address(expr.left, row) * address(expr.right, row)

    ops = MemoryOps()
    ops.visit_function(vf)
    assert len(ops.stores) == 2
    physical: list[int | None] = [None] * (32 * 128)
    for half, store in enumerate(ops.stores):
        for row in range(32):
            base = address(store.args[1], row)
            for lane in range(64):
                slot = base + (lane // 16) * store.kwargs.get("block_stride", 1) * 16 + lane % 16
                assert physical[slot] is None
                physical[slot] = row * 128 + half * 64 + lane

    caller = next(f for f in program.functions.values() if f.func_type == pl.FunctionType.AIV)
    ops.visit_function(caller)
    expected = [
        row * 128 + col
        for panel in range(0, 128, 16)
        for row in range(32)
        for col in range(panel, panel + 16)
    ]
    if direct:
        assert not ops.moves
        assert physical == expected
    else:
        assert physical == list(range(32 * 128))
        (repack,) = ops.moves
        view = repack.type.tile_view
        assert view.compact == ir.CompactMode.row_plus_one
        # Replay the selected TMOV's ND input and padded NZ output using
        # distinct coordinate labels. The panel padding has no logical element.
        packed: list[int | None] = [None] * (33 * 128)
        for row in range(32):
            for col in range(128):
                packed[(col // 16 * 33 + row) * 16 + col % 16] = physical[row * 128 + col]
        assert [label for label in packed if label is not None] == expected
        assert packed.count(None) == 128


def test_nz_register_producer_keeps_contiguous_cross_row_store():
    bundle = _nz_register_producer_bundle(OptimizationStrategy.AutoLayout, False, cross_row=True)
    assert "pto.tmov" in bundle.caller_source
    assert "arith.constant 32 : i16" not in bundle.helpers[0].source


@pytest.mark.parametrize("extra_use", [False, True])
def test_nz_register_producer_late_mat_allocation(extra_use, direct_nz_probe):
    if extra_use:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            _nz_register_producer_bundle(
                OptimizationStrategy.AutoLayout, True, late_destination=True, probe=direct_nz_probe
            )
        assert "Forced direct NZ register producer is unavailable for this insertion" in failure.value.stderr
        return
    bundle = _nz_register_producer_bundle(
        OptimizationStrategy.AutoLayout, False, late_destination=True, probe=direct_nz_probe
    )
    assert "pto.tinsert" in bundle.caller_source
    assert "pto.tmov" not in bundle.caller_source
    assert "arith.constant 32 : i16" in bundle.helpers[0].source


@pytest.mark.parametrize("rows,held_width,two_slots", [(32, 912, False), (80, 848, False), (32, 456, True)])
def test_unpriced_nz_register_producer_can_fit_without_repack(rows, held_width, two_slots):
    # A live FP16 tile leaves room for the register output but no repack.
    # The larger output also lies outside the measured single-use fit.
    program = _nz_register_producer_program(
        OptimizationStrategy.AutoLayout,
        False,
        late_destination=True,
        rows=rows,
        held_width=held_width,
        two_slots=two_slots,
    )
    bundle = codegen.PTOCodegen().generate_bundle(program, emit_tile_addr=True, emit_source_loc=False)
    assert f"arith.constant {rows} : i16" in bundle.helpers[0].source
    assert "pto.tinsert" in bundle.caller_source
    assert "pto.tmov" not in bundle.caller_source


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("rows,columns", [(16, 16), (32, 128)])
def test_authored_bf16_cast_reaches_cube(rows, columns, tmp_path):
    program = pl.parse(f"""@pl.program
class Bf16CastToCube:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(self, x: pl.Tensor[[{rows},{columns}],pl.FP32], w: pl.Tensor[[{columns},32],pl.BF16],
             out: pl.Out[pl.Tensor[[{rows},32],pl.FP32]]):
        a_vec = pl.load(x, [0,0], [{rows},{columns}], target_memory=pl.Mem.Vec)
        a_bf16 = pl.cast(a_vec, pl.BF16, mode="floor")
        a_mat = pl.move(a_bf16, pl.Mem.Mat)
        a_left = pl.move(a_mat, pl.Mem.Left)
        b_mat = pl.load(w, [0,0], [{columns},32], target_memory=pl.Mem.Mat)
        b_right = pl.move(b_mat, pl.Mem.Right)
        pl.store(pl.matmul(a_left, b_right), [0,0], out)
""")
    assert isinstance(program, ir.Program)
    ir.compile(
        program,
        strategy=OptimizationStrategy.AutoLayout,
        backend_type=backend.BackendType.Ascend950,
        output_dir=str(tmp_path),
    )
    pto = "\n".join(path.read_text() for path in (tmp_path / "ptoas").glob("*.pto"))
    casts = [line for line in pto.splitlines() if "pto.tcvt " in line]
    assert len(casts) == 1 and "round_mode FLOOR" in casts[0] and "dtype=bf16" in casts[0]
    push = next(line for line in pto.splitlines() if "pto.tpush_to_aic" in line)
    assert "dtype=bf16" in push
    if columns == 16:
        assert "blayout=row_major, slayout=none_box" in push
    else:
        assert "blayout=col_major, slayout=row_major" in push and "compact=2" in push
    assert "pto.tmatmul" in pto


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("dtype", "columns", "route", "mode", "saturation", "second_reader"),
    [
        ("BF16", 128, "register-nz", "rint", "off", False),
        ("BF16", 128, "register-row-plus-one", "rint", "off", False),
        ("BF16", 96, "register-row-plus-one", "rint", "off", False),
        ("BF16", 112, "register-row-plus-one", "rint", "off", False),
        ("BF16", 32, "register-nz", "rint", "off", False),
        ("BF16", 128, None, "rint", "off", False),
        ("BF16", 128, "register-nz", "floor", "off", False),
        ("BF16", 128, "register-nz", "rint", "on", False),
        ("BF16", 128, "register-nz", "rint", "off", True),
        ("FP16", 128, "register-nz", "rint", "off", False),
        ("FP16", 96, "register-row-plus-one", "rint", "off", False),
    ],
)
def test_tile_cast_fifo_producer(dtype, columns, route, mode, saturation, second_reader, direct_nz_probe):
    solver, directory = direct_nz_probe
    side_param = f", side: pl.Out[pl.Tensor[[32,{columns}],pl.{dtype}]]" if second_reader else ""
    side_store = "pl.store(y, [0,0], side)" if second_reader else ""
    program = pl.parse(f"""@pl.program
class CastFifo:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(self, x: pl.Tensor[[32,{columns}],pl.FP32], w: pl.Tensor[[{columns},32],pl.{dtype}],
             out: pl.Out[pl.Tensor[[32,32],pl.FP32]]{side_param}):
        a = pl.load(x, [0,0], [32,{columns}], target_memory=pl.Mem.Vec)
        y = pl.cast(a, pl.{dtype}, mode="{mode}", saturation_mode="{saturation}")
        {side_store}
        b = pl.load(w, [0,0], [{columns},32], target_memory=pl.Mem.Mat)
        m = pl.move(y, pl.Mem.Mat)
        pl.store(pl.matmul(m,b), [0,0], out)
""")
    if second_reader or mode != "rint" or saturation != "off":
        with pytest.raises(subprocess.CalledProcessError) as failure:
            _lower_fifo_route(program, route, solver, directory)
        assert "unavailable" in failure.value.stderr
        return
    lowered = _lower_fifo_route(program, route, solver, directory)
    endpoints = [
        f
        for f in lowered.functions.values()
        if f.func_type in (pl.FunctionType.AIV, pl.FunctionType.AIC, pl.FunctionType.VF)
    ]
    bundle = codegen.PTOCodegen().generate_bundle(
        ir.Program(endpoints, "CastFifo", SPAN), emit_tile_addr=True, emit_source_loc=False
    )
    caller = bundle.caller_source
    assert "pto.tmatmul" in caller and "pto.tpop_from_aiv" in caller
    if route is None:
        assert not bundle.helpers and "pto.tcvt" in caller and "pto.tmov" in caller
        return
    push = next(line for line in caller.splitlines() if "pto.tpush_to_aic" in line)
    padded = route == "register-row-plus-one"
    assert ("compact=2" in push) == padded
    assert "pto.tcvt" not in caller
    assert not re.search(r"pto\.tmov ins\([^\n]+loc=vec[^\n]+outs\([^\n]+loc=vec", caller)
    (helper,) = bundle.helpers
    vpto = _compile_native_register_source(helper.source, directory)
    convert = next(line for line in vpto.splitlines() if 'rnd = "R", sat = "NOSAT"' in line)
    result_dtype = "bf16" if dtype == "BF16" else "f16"
    assert f"-> !pto.vreg<128x{result_dtype}>" in convert
    assert "pto.vsstb" in vpto and "scf.for" in vpto
    if columns % 64:
        assert "pto.vgather" in vpto


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("producer", ["cast", "col_expand_mul"])
def test_tile_producer_fifo_fits_before_large_load(tmp_path, producer):
    # Only one BF16 tile fits alongside the large load. The cast packs
    # before that load and releases its flat result. Multiply writes NZ directly.
    matrix_dtype = "FP32" if producer == "cast" else "BF16"
    product = (
        'pl.cast(a, pl.BF16, mode="rint", saturation_mode="off")'
        if producer == "cast"
        else "pl.col_expand_mul(a,s)"
    )
    program = pl.parse(f"""@pl.program
class CastPressure:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(self, x: pl.Tensor[[32,128],pl.{matrix_dtype}], w: pl.Tensor[[128,32],pl.BF16],
             scale: pl.Tensor[[1,128],pl.BF16], src: pl.Tensor[[128,912],pl.FP16],
             sink: pl.Out[pl.Tensor[[128,912],pl.FP16]],
             out: pl.Out[pl.Tensor[[32,32],pl.FP32]]):
        a = pl.load(x, [0,0], [32,128], target_memory=pl.Mem.Vec)
        s = pl.load(scale, [0,0], [1,128], target_memory=pl.Mem.Vec)
        y = {product}
        held = pl.load(src, [0,0], [128,912], target_memory=pl.Mem.Vec)
        m = pl.move(y, pl.Mem.Mat)
        b = pl.load(w, [0,0], [128,32], target_memory=pl.Mem.Mat)
        pl.store(pl.matmul(m,b), [0,0], out)
        pl.store(held, [0,0], sink)
""")
    assert isinstance(program, ir.Program)
    ir.compile(
        program,
        strategy=OptimizationStrategy.AutoLayout,
        backend_type=backend.BackendType.Ascend950,
        output_dir=str(tmp_path),
    )
    caller = (tmp_path / "ptoas/gemm.pto").read_text()
    (push,) = [line for line in caller.splitlines() if "pto.tpush_to_aic(" in line]
    value = push.split("pto.tpush_to_aic(")[1].split(" :")[0]
    copies = [line for line in caller.splitlines() if "pto.tmov ins(" in line and f"outs({value} :" in line]
    assert "compact=2" in push and "pto.tcolexpandmul" not in caller
    if producer == "cast":
        (pack,) = copies
        assert caller.index("pto.tcvt") < caller.index(pack) < caller.index("pto.tload ins(%src")
    else:
        assert value.startswith("%col_expand_mul_dest") and not copies


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("dtype", "shape", "route", "second_reader"),
    [
        ("FP16", (32, 128), "register-nz", False),
        ("FP16", (32, 128), "register-row-plus-one", False),
        ("FP16", (64, 240), "register-row-plus-one", False),
        ("FP16", (32, 16), "register-nz", False),
        ("BF16", (32, 16), "register-row-plus-one", False),
        ("FP16", (32, 16), None, False),
        ("BF16", (48, 48), "register-nz", False),
        ("FP16", (32, 128), None, False),
        ("FP16", (32, 128), "plain", False),
        ("FP16", (32, 128), "row-plus-one", False),
        ("FP16", (32, 128), "register-nz", True),
    ],
)
def test_col_expand_mul_fifo(dtype, shape, route, second_reader, direct_nz_probe):
    # The two independent products share a matrix. The first NZ write must
    # leave that matrix available for the second vector function.
    rows, columns = shape
    solver, directory = direct_nz_probe
    extra_param = f", side: pl.Out[pl.Tensor[[{rows},{columns}],pl.{dtype}]]" if second_reader else ""
    extra_store = "pl.store(v0, [0,0], side)" if second_reader else ""
    program = pl.parse(f"""@pl.program
class BroadcastFifo:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(self, x: pl.Tensor[[{rows},{columns}],pl.{dtype}], s: pl.Tensor[[2,{columns}],pl.{dtype}],
             b: pl.Tensor[[{columns},32],pl.{dtype}],
             out: pl.Out[pl.Tensor[[{2 * rows},32],pl.FP32]]{extra_param}):
        a = pl.load(x, [0,0], [{rows},{columns}], target_memory=pl.Mem.Vec)
        s0 = pl.load(s, [0,0], [1,{columns}], target_memory=pl.Mem.Vec)
        s1 = pl.load(s, [1,0], [1,{columns}], target_memory=pl.Mem.Vec)
        v0 = pl.col_expand_mul(a,s0)
        v1 = pl.col_expand_mul(a,s1)
        bm = pl.load(b, [0,0], [{columns},32], target_memory=pl.Mem.Mat)
        {extra_store}
        m0 = pl.move(v0, pl.Mem.Mat)
        m1 = pl.move(v1, pl.Mem.Mat)
        pl.store(pl.matmul(m0,bm), [0,0], out)
        pl.store(pl.matmul(m1,bm), [{rows},0], out)
""")
    if second_reader:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            _lower_fifo_route(program, route, solver, directory)
        assert "unavailable" in failure.value.stderr
        return
    lowered = _lower_fifo_route(program, route, solver, directory)
    endpoints = [
        f
        for f in lowered.functions.values()
        if f.func_type in (pl.FunctionType.AIV, pl.FunctionType.AIC, pl.FunctionType.VF)
    ]
    bundle = codegen.PTOCodegen().generate_bundle(
        ir.Program(endpoints, "BroadcastFifo", SPAN), emit_tile_addr=True, emit_source_loc=False
    )
    caller = bundle.caller_source
    pushes = [line for line in caller.splitlines() if "pto.tpush_to_aic(" in line]
    assert len(pushes) == 2
    if route is None and columns == 128:
        route = "register-row-plus-one"
    if route in (None, "plain", "row-plus-one"):
        assert caller.count("pto.tcolexpandmul ") == 2 and not bundle.helpers
        if columns == 16 and route is None:
            assert all("slayout=none_box" in push for push in pushes), pushes
        if route is not None:
            assert all(("compact=2" in push) == (route == "row-plus-one") for push in pushes)
        return
    assert len(bundle.helpers) == 2 and "pto.tcolexpandmul " not in caller
    assert not re.search(r"pto\.tmov ins\([^\n]+loc=vec[^\n]+outs\([^\n]+loc=vec", caller)
    padded = route == "register-row-plus-one"
    assert all(("compact=2" in push) == padded for push in pushes)
    # The call ABI can reorder arguments. Compare the allocated byte ranges of
    # the matrix and destination by their tile shapes instead of argument index.
    for helper in bundle.helpers:
        captures = dict(zip(helper.caller_parameter_types, helper.capture_byte_offsets, strict=True))
        matrix = next(offset for typ, offset in captures.items() if f"rows=1, cols={rows * columns}," in typ)
        dest = next(offset for typ, offset in captures.items() if f"rows={rows}, cols={columns}," in typ)
        assert matrix + 2 * rows * columns <= dest or dest + 2 * (rows + padded) * columns <= matrix
        source = helper.source
        assert f"arith.constant {rows + padded} : i16" in source
        lowered_helper = _compile_native_register_source(source, directory)
        assert "pto.vmul " in lowered_helper and "pto.vsstb " in lowered_helper
        assert ("pto.vgather" in lowered_helper) == (columns % 128 != 0)


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    ("cols", "epochs", "scale_placement", "direct"),
    [
        (16, "48", "local", False),
        (128, "48", "local", True),
        (128, "trips", "local", True),
        (128, "48", "hoisted", True),
        (128, "48", "mutated", False),
    ],
)
def test_repeated_native_fifo_ranking(cols, epochs, scale_placement, direct, direct_nz_probe):
    solver, directory = direct_nz_probe
    trip_arg = ", trips: pl.Scalar[pl.INDEX]" if epochs == "trips" else ""
    scale_load = f"scales = pl.load(s, [0,0], [1,{cols}], target_memory=pl.Mem.Vec)"
    outer_load = scale_load if scale_placement != "local" else ""
    inner_load = scale_load if scale_placement == "local" else ""
    mutate = "pl.tile.write(scales, [0,0], pl.const(2.0, pl.BF16))" if scale_placement == "mutated" else ""
    program = pl.parse(f"""@pl.program
class RepeatedNativeFifo:
    @pl.function(type=pl.FunctionType.InCore)
    def gemm(self, x: pl.Tensor[[64,{cols}],pl.BF16], s: pl.Tensor[[1,{cols}],pl.BF16],
             b: pl.Tensor[[{cols},32],pl.BF16], out: pl.Out[pl.Tensor[[64,32],pl.FP32]]{trip_arg}):
        right = pl.load(b, [0,0], [{cols},32], target_memory=pl.Mem.Mat)
        {outer_load}
        {mutate}
        for epoch in pl.range({epochs}):
            a = pl.load(x, [(epoch % 2) * 32,0], [32,{cols}], target_memory=pl.Mem.Vec)
            {inner_load}
            product = pl.col_expand_mul(a, scales)
            mat = pl.move(product, pl.Mem.Mat)
            pl.store(pl.matmul(mat,right), [(epoch % 2) * 32,0], out)
""")
    lowered = _lower_fifo_route(program, None, solver, directory)
    endpoints = [
        f
        for f in lowered.functions.values()
        if f.func_type in (pl.FunctionType.AIV, pl.FunctionType.AIC, pl.FunctionType.VF)
    ]
    bundle = codegen.PTOCodegen().generate_bundle(
        ir.Program(endpoints, "RepeatedNativeFifo", SPAN),
        emit_tile_addr=True,
        emit_source_loc=False,
    )
    push = next(line for line in bundle.caller_source.splitlines() if "pto.tpush_to_aic" in line)
    assert bool(bundle.helpers) == direct
    if cols == 16:
        assert "slayout=none_box" in push
    if direct:
        assert "compact=2" in push
        assert "pto.vsstb" in _compile_native_register_source(bundle.helpers[0].source, directory)


@pytest.mark.parametrize(
    ("compact", "pitch", "offset", "error"),
    [
        ("null", 33, 0, "contiguous row-major"),
        ("row_plus_one", 32, 0, "block_stride equal to rows"),
        ("row_plus_one", 33, 32 * 16, "not padding"),
        ("null", 32, 32 * 128, "capacity bounds"),
    ],
)
def test_fp16_nz_store_checks(compact, pitch, offset, error):
    with pytest.raises((ValueError, ParserError), match=error):
        pl.parse(f"""@pl.function(type=pl.FunctionType.AIV)
def check():
    src = pl.tile.full([128], pl.FP16, 2)
    dst: pl.Tile[[32,128], pl.FP16, pl.Mem.Vec,
                 pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major,
                             fractal=512, compact=pl.CompactMode.{compact})
                 ] = pl.tile.create([32,128], pl.FP16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        value = pl.reg.load(src, lanes=128)
        res = pl.reg.store(dst, {offset}, value, block_stride={pitch})
""")


@pytest.mark.parametrize(
    ("rows", "columns", "route", "defect"),
    [
        (16, 128, "register-nz", ""),
        (16, 128, "register-row-plus-one", "implicit_mask"),
        (32, 256, "register-row-plus-one", ""),
        (16, 128, "plain", ""),
        (16, 128, "row-plus-one", ""),
        (16, 128, "register-nz", "short_write"),
        (16, 128, "register-nz", "unpublished_sibling"),
        (16, 128, "register-nz", "incompatible_pop"),
        (16, 128, "register-nz", "other_reader"),
        (16, 128, "register-nz", "short_reservation"),
    ],
)
def test_authored_split_fifo_register_producer(rows, columns, route, defect, direct_nz_probe):
    solver, directory = direct_nz_probe
    n = rows * columns
    payload = 4 * n
    chunks = columns // 64 - int(defect == "short_write")
    reserve_bytes = payload - int(defect == "short_reservation")
    pop_rows = rows if defect == "incompatible_pop" else 2 * rows
    extra = "use = pl.tile.add(result, result)" if defect == "other_reader" else ""
    mask_decl = "" if defect == "implicit_mask" else "full = pl.reg.full_mask(lanes=64)"
    mask_arg = "" if defect == "implicit_mask" else ", full"
    sibling = defect == "unpublished_sibling"
    sibling_formal = f", other: pl.InOut[pl.Tile[[{n}], pl.BF16, pl.Mem.Vec]]" if sibling else ""
    sibling_store = (
        f"shadow = pl.reg.store(other, row * {columns} + chunk * 64, value{mask_arg})" if sibling else ""
    )
    sibling_actual = (
        f"shadow = pl.tile.create([{rows},{columns}],dtype=pl.BF16,target_memory=pl.Mem.Vec)\n"
        f"        shadow_flat = pl.tile.reshape(shadow,[{n}])"
        if sibling
        else ""
    )
    sibling_arg = ", shadow_flat" if sibling else ""
    sibling_reader = "observed = pl.tile.read(shadow, [0, 0])" if sibling else ""
    program = pl.parse(f"""@pl.program
class SplitProducer:
    @pl.function(type=pl.FunctionType.VF)
    def generate(self, out: pl.InOut[pl.Tile[[{n}], pl.BF16, pl.Mem.Vec]]{sibling_formal}):
        with pl.reg_scope():
            {mask_decl}
            value = pl.reg.broadcast(1, lanes=64, dtype=pl.BF16)
            for row in pl.hardware_loop({rows}):
                for chunk in pl.hardware_loop({chunks}):
                    stored = pl.reg.store(out, row * {columns} + chunk * 64, value{mask_arg})
                    {sibling_store}

    @pl.function(type=pl.FunctionType.AIC)
    def consume(self):
        slot = pl.system.reserve_buffer(name="kv", size={reserve_bytes}, base=-1)
        pl.system.aic_initialize_pipe(pl.const(0,pl.INT32), slot, dir_mask=2,
                                      slot_size={payload}, slot_num=1, id=1)
        joined: pl.Tile[[{pop_rows},{columns}],pl.BF16,pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=1,id=1)

    @pl.function(type=pl.FunctionType.AIV)
    def produce(self):
        pl.func_attr({{"dual_aiv_dispatch": True, "split_aiv": True}})
        peer = pl.system.import_peer_buffer(name="kv",peer_func="consume")
        pl.system.aiv_initialize_pipe(pl.const(0,pl.INT32), peer, dir_mask=2,
                                      slot_size={payload}, slot_num=1, id=1)
        result = pl.tile.create([{rows},{columns}],dtype=pl.BF16,target_memory=pl.Mem.Vec)
        flat = pl.tile.reshape(result,[{n}])
        {sibling_actual}
        self.generate(flat{sibling_arg})
        pl.tile.tpush_to_aic(result,split=1,id=1)
        {extra}
        {sibling_reader}
""")
    source = directory / "split.msgpack"
    target = directory / "selected.msgpack"
    ir.serialize_to_file(program, str(source))
    run = subprocess.run(
        [str(solver), "force-vec-to-mat", str(source), str(target), "mixed-fifo", route],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if defect and defect not in ("implicit_mask", "unpublished_sibling"):
        # A short producer write invalidates the fused recipe. The FIFO still
        # exists and can repack the source independently.
        reason = (
            "split FIFO producer layout is unavailable"
            if defect == "short_write"
            else "no Vec-to-Mat handoff"
        )
        assert run.returncode != 0 and reason in run.stderr
        return
    assert run.returncode == 0, run.stderr
    rewritten = python_print(ir.deserialize_from_file(str(target)), format=False)
    direct = route.startswith("register")
    assert ("block_stride=" in rewritten) == direct
    if direct:
        assert f"block_stride={rows + int(route.endswith('row-plus-one'))}" in rewritten
    if defect == "implicit_mask":
        assert rewritten.count("reg.full_mask(") == 1
        assert rewritten.index("reg.full_mask(") < rewritten.index("for row")
    assert "split=1" in rewritten and "id=1" in rewritten


@pytest.mark.ptoas_compile
def test_authored_split_fifo_native_full_without_vf(direct_nz_probe):
    solver, directory = direct_nz_probe
    program = pl.parse("""@pl.program
class SplitNative:
    @pl.function(type=pl.FunctionType.AIC)
    def consume(self):
        slot = pl.system.reserve_buffer(name="kv", size=8192, base=-1)
        pl.system.aic_initialize_pipe(pl.const(0,pl.INT32), slot, dir_mask=2,
                                      slot_size=8192, slot_num=1, id=1)
        joined: pl.Tile[[32,128],pl.BF16,pl.Mem.Mat] = pl.tile.tpop_from_aiv(split=1,id=1)
        pl.system.tfree_to_aiv(joined, split=1, id=1)

    @pl.function(type=pl.FunctionType.AIV)
    def produce(self):
        pl.func_attr({"dual_aiv_dispatch": True, "split_aiv": True})
        peer = pl.system.import_peer_buffer(name="kv",peer_func="consume")
        pl.system.aiv_initialize_pipe(pl.const(0,pl.INT32), peer, dir_mask=2,
                                      slot_size=8192, slot_num=1, id=1)
        source = pl.tile.full([16,128], pl.BF16, 1)
        pl.tile.tpush_to_aic(source,split=1,id=1)
""")
    a5 = backend.get_backend_instance(backend.BackendType.Ascend950)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, _backend=a5):
        pipeline = PassManager.get_strategy(OptimizationStrategy.AutoLayout).passes
        layout = next(i for i, step in enumerate(pipeline) if step.get_name() == "AutoLayout")
        for step in pipeline[:layout]:
            assert isinstance(program, ir.Program)
            program = step(program)
    before, after = directory / "native_split.msgpack", directory / "native_split_selected.msgpack"
    ir.serialize_to_file(program, str(before))
    listed = subprocess.run(
        [str(solver), "list-vec-to-mat", str(before)],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    routes = list(csv.DictReader(listed.stdout.splitlines(), delimiter="\t"))
    assert len({row["op_id"] for row in routes}) == 1, listed.stdout
    assert {row["route"] for row in routes if row["pricing"] != "unavailable"} == {
        "plain-private",
        "row-plus-one-private",
    }
    for route in ("plain-private", "row-plus-one-private"):
        subprocess.run(
            [str(solver), "force-vec-to-mat-sites", str(before), str(after), f"{routes[0]['op_id']}={route}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        selected = ir.deserialize_from_file(str(after))
        rewritten = python_print(selected, format=False)
        assert "tile.move" in rewritten and "split=1" in rewritten
        assert ("CompactMode.row_plus_one" in rewritten) == (route == "row-plus-one-private")
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO, _backend=a5):
            for step in pipeline[layout + 1 :]:
                selected = step(selected)
            assert isinstance(selected, ir.Program)
            bundle = codegen.PTOCodegen().generate_bundle(
                selected, emit_tile_addr=True, emit_source_loc=False
            )
        (push,) = [line for line in bundle.caller_source.splitlines() if "pto.tpush_to_aic" in line]
        assert "split = 1" in push and ("compact=2" in push) == (route == "row-plus-one-private")
        pto = directory / f"{route}.pto"
        pto.write_text(bundle.caller_source)
        ptoas = find_ptoas_binary()
        assert ptoas is not None
        subprocess.run(
            [ptoas, str(pto), "--pto-arch=a5", "--pto-level=level3", "-o", str(pto.with_suffix(".cpp"))],
            check=True,
            timeout=120,
        )
