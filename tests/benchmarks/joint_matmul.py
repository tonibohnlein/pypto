# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare joint layout and L0 tiling with the sequential compiler on two matmuls.

Run with the native pypto_joint_matmul_benchmark executable and an output directory.
The native driver builds solver factors for this fixture from the intact matmuls.
This driver compiles the winning GM layouts and verifies that AutoTile reproduces
the scored tile schedules. Use --check-all to compile all four layout combinations
and compare the sequential baseline. Reported costs are modeled cycles per forward.
"""

import argparse
import ast
import collections
import itertools
import json
import math
import re
import subprocess
from pathlib import Path

import pypto.language as pl
from pypto import backend, ir, passes
from pypto.pypto_core import ir as core_ir


def tile_call(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def counts(body, repetitions=1):
    result = collections.Counter()
    for stmt in body:
        if isinstance(stmt, ast.For):
            assert isinstance(stmt.iter, ast.Call)
            trip = len(range(*(ast.literal_eval(x) for x in stmt.iter.args[:3])))
            result.update(counts(stmt.body, repetitions * trip))
        elif isinstance(stmt, ast.If):
            raise ValueError("fixture has conditional work")
        else:
            for call in ast.walk(stmt):
                op = tile_call(call)
                if op in ("load", "store", "matmul", "matmul_acc", "extract"):
                    result[op] += repetitions
    return result


def check_emitted(out, name, plan, outer_dims, pass_name="AutoTileMatmulL0"):
    m, n, k, stat, double_c, holds_a, _ = plan
    full_m, full_n, full_k = outer_dims
    cpp = (out / "kernels" / "aic" / (name + ".cpp")).read_text()
    for space, expected in (("Left", (m, k)), ("Right", (k, n)), ("Acc", (m, n))):
        types = re.findall(rf"Tile<TileType::{space}, [^,]+, (\d+), (\d+),", cpp)
        assert {tuple(map(int, dims)) for dims in types} == {expected}, (out, space, expected, types)
    assert all(op in cpp for op in ("TLOAD(", "TSTORE(", "TMATMUL"))
    dump = next((out / "passes_dump").glob(f"*_after_{pass_name}.py")).read_text()
    (fn,) = [
        node for node in ast.walk(ast.parse(dump)) if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    ops = counts(fn.body)
    grid = math.ceil(full_m / m) * math.ceil(full_n / n)
    k_blocks = math.ceil(full_k / k)
    assert ops["load"] == 2 and ops["store"] == grid, (out, ops)
    assert ops["matmul"] + ops["matmul_acc"] == grid * k_blocks, (out, ops)
    assert not double_c and "pipeline_double_buffer_c" not in ast.unparse(fn)
    if k == full_k:
        (outer,) = [s for s in fn.body if isinstance(s, ast.For)]
        assert isinstance(outer.iter, ast.Call) and isinstance(outer.iter.func, ast.Attribute)
        held = ast.literal_eval(outer.iter.args[1]) == full_m
        assert outer.iter.func.attr == ("pipeline" if stat == 0 else "range")
        assert held == (stat == 1 if stat else bool(holds_a))
        assert ops["extract"] == grid + (math.ceil(full_m / m) if held else math.ceil(full_n / n)), ops
    else:
        assert stat == 0 and ops["extract"] == 2 * grid * k_blocks
    return dict(ops)


def program(weight_layout, middle_layout):
    weight = getattr(pl, weight_layout)
    middle = getattr(pl, middle_layout)
    stored = getattr(pl.TensorLayout, middle_layout)

    @pl.jit.incore
    def producer(
        a: pl.Tensor[[192, 64], pl.BF16],
        w: pl.Tensor[[64, 512], pl.BF16, weight],
        c: pl.Out[pl.Tensor[[192, 512], pl.FP32, middle]],
    ) -> pl.Tensor[[192, 512], pl.FP32, middle]:
        ta = pl.load(a, [0, 0], [192, 64], target_memory=pl.Mem.Mat)
        tw = pl.load(w, [0, 0], [64, 512], target_memory=pl.Mem.Mat)
        return pl.store(pl.matmul(ta, tw), [0, 0], c)

    @pl.jit.incore
    def consumer(
        c: pl.Tensor[[192, 512], pl.FP32, middle],
        b: pl.Tensor[[512, 32], pl.FP32],
        d: pl.Out[pl.Tensor[[192, 32], pl.FP32]],
    ) -> pl.Tensor[[192, 32], pl.FP32]:
        tc = pl.load(c, [0, 0], [192, 512], target_memory=pl.Mem.Mat)
        tb = pl.load(b, [0, 0], [512, 32], target_memory=pl.Mem.Mat)
        return pl.store(pl.matmul(tc, tb), [0, 0], d)

    @pl.jit
    def main(
        a: pl.Tensor[[192, 64], pl.BF16],
        w: pl.Tensor[[64, 512], pl.BF16, weight],
        b: pl.Tensor[[512, 32], pl.FP32],
        d: pl.Out[pl.Tensor[[192, 32], pl.FP32]],
    ) -> pl.Tensor[[192, 32], pl.FP32]:
        c = pl.create_tensor([192, 512], dtype=pl.FP32, layout=stored)
        c = producer(a, w, c)
        return consumer(c, b, d)

    return main.specialize()


def read_program(path: Path) -> ir.Program:
    parsed = pl.parse(path.read_text(), filename=str(path))
    assert isinstance(parsed, ir.Program)
    return parsed


def body(program: ir.Program, name: str) -> ir.SeqStmts:
    fn = program.get_function(name)
    assert fn is not None and isinstance(fn.body, ir.SeqStmts)
    return fn.body


def gm_layout(ty) -> str:
    assert isinstance(ty, ir.TensorType)
    return ty.tensor_view.layout.name if ty.tensor_view else "ND"


def intermediate(program: ir.Program) -> str:
    (create,) = [
        stmt
        for stmt in body(program, "main").stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == core_ir.get_op("tensor.create").name
    ]
    return gm_layout(create.var.type)


def matmuls(program):
    result = {}
    for name in ("producer", "consumer"):
        (op,) = [
            stmt
            for stmt in body(program, name).stmts
            if isinstance(stmt, ir.AssignStmt)
            and isinstance(stmt.value, ir.Call)
            and stmt.value.op.name == core_ir.get_op("tile.matmul").name
        ]
        result[name] = op
    return result


def before_autotile(program):
    prefix = passes.PassPipeline()
    for step in ir.PassManager.get_strategy(ir.OptimizationStrategy.Default).passes:
        if step.get_name() == "AutoTileMatmulL0":
            return prefix.run(program)
        prefix.add_pass(step)
    raise RuntimeError("AutoTileMatmulL0 missing from pipeline")


def compile_case(prog, out, policy=None, *, strategy=None):
    ir.compile(
        prog,
        output_dir=str(out),
        backend_type=backend.BackendType.Ascend910,
        strategy=strategy
        or (
            ir.OptimizationStrategy.Default
            if policy is None
            else ir.OptimizationStrategy.AutoLayoutIntermediates
        ),
        input_layout_policy=policy,
        memory_planner=passes.MemoryPlanner.PYPTO,
        skip_ptoas=False,
        dump_passes=ir.PassDumpLevel.EXPLICIT,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("planner", type=Path, help="pypto_joint_matmul_benchmark executable")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--check-all",
        action="store_true",
        help="also emit every alternative and the current sequential pipeline",
    )
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    backend.set_backend_type(backend.BackendType.Ascend910)
    original = matmuls(before_autotile(program("ND", "ND")))
    for name, op in original.items():
        (root / (name + ".msgpack")).write_bytes(core_ir.serialize(op))
    run = subprocess.run(
        [str(args.planner.resolve()), str(root)], check=True, stdout=subprocess.PIPE, text=True
    )
    (root / "plans.tsv").write_text(run.stdout)
    print(run.stdout, end="")
    plans = {}
    winners = {}
    for line in run.stdout.splitlines():
        kind, *data = line.split("\t")
        if kind == "plan":
            name, layout, *values = data
            plans[name, layout] = tuple(map(int, values))
        elif kind == "winner" and data[1] == "DP":
            winners[int(data[0])] = (data[2], data[3])
    assert plans["producer", "ND"][:3] != plans["producer", "NZ"][:3]
    contracts = itertools.product(("ND", "NZ"), repeat=2) if args.check_all else sorted(set(winners.values()))
    for weight, middle in contracts:
        out = root / f"{weight}-{middle}"
        compile_case(program(weight, middle), out)
        dumps = sorted((out / "passes_dump").glob("*.py"))
        (index,) = [i for i, path in enumerate(dumps) if "_after_AutoTileMatmulL0." in path.name]
        before = read_program(dumps[index - 1])
        producer, consumer = before.get_function("producer"), before.get_function("consumer")
        assert producer and consumer
        assert gm_layout(producer.params[1].type) == weight
        assert (
            gm_layout(producer.params[2].type)
            == gm_layout(consumer.params[0].type)
            == intermediate(before)
            == middle
        )
        for name, op in matmuls(before).items():
            for x, y in zip(original[name].value.args, op.value.args, strict=True):
                ir.assert_structural_equal(x.type, y.type)
            ir.assert_structural_equal(original[name].var.type, op.var.type)
        for name, layout, dims in (("producer", middle, (192, 512, 64)), ("consumer", "ND", (192, 32, 512))):
            print("tile_ir_counts", weight, middle, name, check_emitted(out, name, plans[name, layout], dims))
    if args.check_all:
        for horizon in (1, 1000, 0):
            out = root / f"sequential-{horizon}"
            policy = ir.InputLayoutPolicy(
                nz_inputs=("w",),
                reusable_tensors=("w",),
                steady_state=horizon == 0,
                expected_uses=max(horizon, 1),
            )
            compile_case(program("ND", "ND"), out, policy)
            meta = json.loads((out / "compiled_meta.json").read_text())
            (weight,) = [v["layout"] for v in meta["lowered_params"] if v["name"] == "w"]
            dump = next((out / "passes_dump").glob("*_after_AutoLayout.py"))
            middle = intermediate(read_program(dump))
            # The joint objective scores the forced contract. Check that both
            # kernels implement that same contract in the sequential baseline.
            for kernel in ("producer.cpp", "consumer.cpp"):
                path = Path("kernels", "aic", kernel)
                assert (out / path).read_bytes() == (root / f"{weight}-{middle}" / path).read_bytes(), path
            print("sequential", horizon, weight, middle)
            joint = root / f"joint-{horizon}"
            compile_case(program("ND", "ND"), joint, policy, strategy=ir.OptimizationStrategy.JointAutoLayout)
            joint_meta = json.loads((joint / "compiled_meta.json").read_text())
            (joint_w,) = [v["layout"] for v in joint_meta["lowered_params"] if v["name"] == "w"]
            joint_dump = next((joint / "passes_dump").glob("*_after_JointAutoLayout.py"))
            joint_c = intermediate(read_program(joint_dump))
            assert (joint_w, joint_c) == winners[horizon], (joint, joint_w, joint_c, winners[horizon])
            for name, layout, dims in (
                ("producer", joint_c, (192, 512, 64)),
                ("consumer", "ND", (192, 32, 512)),
            ):
                check_emitted(joint, name, plans[name, layout], dims, "JointAutoLayout")
            print("joint", horizon, joint_w, joint_c)


if __name__ == "__main__":
    main()
