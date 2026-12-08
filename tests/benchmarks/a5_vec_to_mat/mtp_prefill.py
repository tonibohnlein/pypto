# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Replay the production MTP SWA QK/PV block as one standalone A5 dispatch."""

import argparse
import ast
import ctypes
import hashlib
import json
import math
import random
import re
import statistics
import subprocess
import textwrap
from pathlib import Path
from unittest.mock import patch

import pypto.language as pl
import torch
from pypto import backend, ir
from pypto.ir.pass_manager import PassManager
from pypto.runtime import ExecutionMode, RunConfig, benchmark

ROUTES = ("row-plus-one", "plain", "register-nz", "register-row-plus-one")
SOURCE_HASH = "3d6b4adc30014b1cd7f1250e75af74ea434e47b8910e17238ff8a4fe2e33ab71"


def production_block(lib):
    source = (lib / "models/deepseek_v4_flash_mtp/prefill_sparse_attn.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_HASH:
        raise ValueError("Unexpected pypto-lib prefill_sparse_attn.py revision")
    (wave,) = [n for n in ast.parse(source).body if getattr(n, "name", None) == "_staged_swa_compact_wave"]
    (block,) = [
        n
        for n in wave.body
        if isinstance(n, ast.With) and "staged_swa_qk_pv" in ast.unparse(n.items[0].context_expr)
    ]
    # Standalone dispatch owns its input buffers and has no upstream producer task.
    block.items[0] = ast.withitem(ast.parse('pl.spmd(22, name_hint="staged_swa_qk_pv")', mode="eval").body)
    constants = dict(
        STAGED_SWA_QUERIES_PER_BLOCK=6,
        wave_rows=128,
        active_rows=128,
        query_base=0,
        kv_query_stride=1,
        kv_row_origin=1,
        H=64,
        QK_M_TILE=32,
        HEAD_DIM=512,
        PREFILL_ATTN_TILE=128,
        SOFTMAX_SCALE=512**-0.5,
    )

    class Specialize(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.Constant(constants[node.id]) if node.id in constants else node

    body = ast.unparse(Specialize().visit(block))
    program = pl.parse(
        """@pl.program
class Replay:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, q_flat: pl.Tensor[[8192,512],pl.BF16], sparse_kv: pl.Tensor[[256,512],pl.BF16],
             sparse_bias: pl.Tensor[[128,640],pl.FP32],
             sparse_blk_mi: pl.Out[pl.Tensor[[8192,1],pl.FP32]],
             sparse_blk_li: pl.Out[pl.Tensor[[8192,1],pl.FP32]],
             sparse_blk_oi: pl.Out[pl.Tensor[[8192,512],pl.FP32]]):
"""
        + textwrap.indent(body, "        ")
        + "\n        return sparse_blk_mi, sparse_blk_li, sparse_blk_oi\n"
    )
    assert isinstance(program, ir.Program)
    return program


def compile_forced(program, dest, solver, route):
    dest.mkdir(parents=True, exist_ok=False)

    def force(manager, current, **kwargs):
        count = 0
        for step in manager.passes:
            if step.get_name() == "AutoLayout":
                before, after = dest / "before.msgpack", dest / "selected.msgpack"
                ir.serialize_to_file(current, str(before))
                subprocess.run(
                    [solver, "force-vec-to-mat", before, after, "mixed-fifo", route],
                    check=True,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                current = ir.deserialize_from_file(str(after))
                count += 1
            else:
                current = step(current)
        assert count == 1
        return current

    with patch.object(PassManager, "run_passes", force):
        ir.compile(
            program,
            backend_type=backend.BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            strategy=ir.OptimizationStrategy.AutoLayout,
            output_dir=str(dest),
            dump_passes=False,
        )


def compile_arms(lib, root, solver):
    program = production_block(lib)
    for route in ROUTES:
        dest = root / route
        compile_forced(program, dest, solver, route)
        (caller,) = [p for p in (dest / "ptoas").glob("*.pto") if "pto.tpush_to_aic(" in p.read_text()]
        text = caller.read_text()
        (push,) = [line for line in text.splitlines() if "pto.tpush_to_aic(" in line]
        direct = route.startswith("register")
        if ("compact=2" in push) != ("row-plus-one" in route) or ("pto.tcvt " in text) == direct:
            raise RuntimeError(f"Unexpected {route} instruction selection: {caller}")
        push_value = push.split("pto.tpush_to_aic(")[1].split(" :")[0]
        repacks = [
            line for line in text.splitlines() if "pto.tmov ins(" in line and f"outs({push_value} :" in line
        ]
        if len(repacks) != int(not direct):
            raise RuntimeError(f"Unexpected repack count at {push_value}: {repacks}")
        if direct:
            if not any("func.call @" in line and f", {push_value})" in line for line in text.splitlines()):
                raise RuntimeError(f"The VF does not write the buffer pushed by {caller}")
            (vf,) = (dest / "vpto").rglob("*.pto")
            pitch = 33 if "row-plus-one" in route else 32
            if not re.search(rf"arith.constant {pitch} : i16", vf.read_text()):
                raise RuntimeError(f"Missing {pitch}-block write pitch in {vf}")
        if ("func.call @__pypto_vf_" in text) != direct:
            raise RuntimeError(f"Unexpected outlined helper in {caller}")
        ir.CompiledProgram.from_dir(dest)
        print(route, caller.name, hashlib.sha256(caller.read_bytes()).hexdigest(), flush=True)


def fixture(seed):
    rng = torch.Generator().manual_seed(seed)

    def values(shape):
        return torch.randint(-8, 9, shape, generator=rng).float() / 16

    q = values((8192, 512)).bfloat16()
    kv = values((256, 512)).bfloat16()
    kv[:, :128] = torch.eye(128).repeat(2, 1).bfloat16()
    bias = values((128, 640))
    bias[:, :128:11] = -80
    windows = kv.float()[torch.arange(128)[:, None] + torch.arange(1, 129)]
    score = torch.bmm(q.float().reshape(128, 64, 512), windows.transpose(1, 2)) * (512**-0.5)
    score += bias[:, None, :128]
    mi = score.amax(-1, keepdim=True)
    exp = (score - mi).exp()
    gold = [
        mi.reshape(-1, 1),
        exp.sum(-1, keepdim=True).reshape(-1, 1),
        torch.bmm(exp.bfloat16().float(), windows).reshape(-1, 512),
    ]
    return [q, kv, bias], gold


def check(outputs, gold):
    for actual, expected, atol in zip(outputs, gold, (1e-5, 3e-4, 0.012), strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=atol)


def check_oracle(gold):
    # A panel permutation must fail the PV oracle even when both row statistics agree.
    wrong = gold[-1].clone()
    wrong[:, :128] = wrong[:, :128].roll(16, 1)
    try:
        check([*gold[:2], wrong], gold)
    except AssertionError:
        pass
    else:
        raise ValueError("PV negative control passed")


def validate(root, device, seed):
    inputs, gold = fixture(seed)
    check_oracle(gold)
    for route in ROUTES:
        outputs = [torch.full_like(g, float("nan")) for g in gold]
        ir.CompiledProgram.from_dir(root / route)(
            *inputs, *outputs, config=RunConfig(platform="a5", device_id=device)
        )
        check(outputs, gold)
        print(f"{route} passed independent max, sum and PV checks at seed {seed}", flush=True)


def child_hashes(directory):
    arm = ir.CompiledProgram.from_dir(directory, execution_mode=ExecutionMode.ONBOARD)
    cc = arm.chip_callable
    children = {}
    for index in range(cc.child_count):
        child = cc.child(index)
        size = child.binary_size
        if not 0 < size <= child.buffer_size():
            raise ValueError(f"Empty or invalid child {index} in {directory}")
        data = ctypes.string_at(child.buffer_ptr() + child.buffer_size() - size, size)
        children[cc.child_func_id(index)] = hashlib.sha256(data).hexdigest()
    if children.keys() != {0, 1}:
        raise ValueError(f"Unexpected AIC/AIV endpoints in {directory}: {children}")
    return children


def audit(root):
    # Building the callable also links each VF on the onboard toolchain; this needs no grant.
    receipts = {}
    for label in (*ROUTES, "repeat"):
        route = ROUTES[0] if label == "repeat" else label
        receipts[label] = child_hashes(root / route)
    if receipts["repeat"] != receipts[ROUTES[0]] or len({row[1] for row in receipts.values()}) != 4:
        raise ValueError(f"Vector binary identities failed the four-arm and repeat checks: {receipts}")
    print(json.dumps(receipts), flush=True)


def measure(root, device):
    # Each block contains all four arms and a second independent load of the baseline.
    for block in range(8):
        seed = (101, 4111)[block // 4]
        inputs, gold = fixture(seed)
        order = [*ROUTES, "repeat"]
        random.Random(seed + block // 2).shuffle(order)
        if block % 2:
            order.reverse()
        for label in order:
            route = ROUTES[0] if label == "repeat" else label
            arm = ir.CompiledProgram.from_dir(root / route)
            args = [*inputs, *(torch.empty_like(g) for g in gold)]
            stats = benchmark(arm, args, device_id=device, rounds=8, warmup=4)
            samples = stats.device_wall_us
            if len(samples) != 8 or not all(math.isfinite(x) and x > 0 for x in samples):
                raise RuntimeError("Device-wall samples unavailable")
            print(
                json.dumps(
                    dict(
                        block=block,
                        seed=seed,
                        arm=label,
                        device_us=samples,
                        median=statistics.median(samples),
                    )
                ),
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit", "check", "run"))
    p.add_argument("root", type=Path)
    p.add_argument("--lib", type=Path)
    p.add_argument("--solver", type=Path)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    if args.action == "build":
        if not args.lib or not args.solver:
            p.error("build requires --lib and --solver")
        compile_arms(args.lib, args.root, args.solver.resolve())
    elif args.action == "audit":
        for seed in (101, 4111):
            _, gold = fixture(seed)
            check_oracle(gold)
        audit(args.root)
    else:
        for seed in (101, 4111):
            validate(args.root, args.device, seed)
        if args.action == "run":
            measure(args.root, args.device)


if __name__ == "__main__":
    main()
