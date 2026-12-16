# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Survey row quantization in serialized PyPTO IR before cast legalization.

Only local SSA dependencies are followed. A successful tile.quant type check
is not a proof of numerical equivalence, physical layout or performance.
"""

import argparse
import collections
import csv
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pypto import backend, ir


def name(c: ir.Expr) -> str:
    return c.op.name if isinstance(c, ir.Call) else ""


def dtype(v: ir.Expr) -> str:
    return str(getattr(v.type, "dtype", ""))


def site(v: ir.Expr) -> str:
    s = str(v.span.filename)
    for sep in ("/examples/", "/models/", "/tests/st/"):
        if sep in s:
            return s.split(sep)[-1] + ":" + str(v.span.begin_line)
    return Path(s).name + ":" + str(v.span.begin_line)


class Facts(ir.IRVisitor):
    def __init__(self, f: ir.Function) -> None:
        super().__init__()
        self.defs = {}
        self.casts = {}
        self.users = collections.defaultdict(list)
        self.visit_function(f)

    def visit_for_stmt(self, op: ir.ForStmt) -> None:
        for v, a in zip(op.return_vars, op.body.yield_values, strict=True):
            self.defs[v] = a
        super().visit_for_stmt(op)

    def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
        v, c = op.var, op.value
        self.defs[v] = c
        op_name = name(c)
        if op_name == "tile.cast":
            self.casts[v] = c
        if isinstance(c, ir.Var):
            self.users[c].append((v, "alias", 0))
        if isinstance(c, ir.Call):
            for i, x in enumerate(c.args):
                if isinstance(x, ir.Var) and isinstance(x.type, ir.TileType):
                    self.users[x].append((v, op_name, i))
        self.visit_expr(c)

    def resolve(self, v: ir.Expr) -> ir.Expr:
        seen = set()
        while isinstance(v, ir.Var) and v in self.defs and v not in seen:
            seen.add(v)
            v = self.defs[v]
        return v

    def sinks(self, v: ir.Var) -> list[str]:
        pending = [v]
        seen = set()
        sinks = []
        while pending:
            a = pending.pop()
            if a in seen:
                continue
            seen.add(a)
            for w, k, i in self.users[a]:
                if i == 0 and k in ("alias", "tile.set_validshape"):
                    pending.append(w)
                else:
                    sinks.append(k)
        return sorted(sinks)


def trace(v: ir.Expr, f: Facts) -> list[ir.Call]:
    seen = set()
    ops = []

    def dfs(a):
        if not isinstance(a, (ir.Var, ir.Call)) or a in seen:
            return
        seen.add(a)
        t = f.resolve(a)
        if not isinstance(t, ir.Call):
            return
        op = name(t)
        ops.append(t)
        if op in ("tile.load", "tile.full") or "matmul" in op:
            return
        for b in t.args:
            if isinstance(b.type, ir.TileType):
                dfs(b)

    dfs(v)
    return ops


def size(v: ir.Expr) -> str:
    assert isinstance(v.type, ir.TileType)
    return "x".join(str(getattr(i, "value", "?")) for i in v.type.shape)


def parse(root: Path, pid: str) -> Iterator[dict[str, Any]]:
    pg = ir.deserialize_from_file(str(root / (pid + ".ir")))
    if not isinstance(pg, ir.Program):
        return
    for fn in pg.functions.values():
        if not ir.is_incore_type(fn.func_type):
            continue
        f = Facts(fn)
        for dst, cv in f.casts.items():
            if dtype(dst) != "int8":
                continue
            vals = [dst]
            casts: list[ir.Call] = []
            for ty in ("int8", "fp16", "int32"):
                op = f.resolve(vals[-1])
                if not isinstance(op, ir.Call) or name(op) != "tile.cast" or dtype(vals[-1]) != ty:
                    break
                casts.append(op)
                vals.append(op.args[0])
            if len(vals) != 4:
                continue
            mul = f.resolve(vals[-1])
            if not isinstance(mul, ir.Call) or name(mul) != "tile.row_expand_mul":
                continue
            modes = [cast.kwargs.get("mode", 2) for cast in casts]
            x, s = mul.args[:2]
            # From output back to the producer: truncation, round, then rint.
            if modes != [5, 2, 1] or dtype(x) != "fp32" or dtype(s) != "fp32":
                continue
            data = trace(x, f)
            coeff = trace(s, f)

            def names(seq):
                return list(dict.fromkeys(name(o)[5:] for o in seq))

            def locations(seq, token):
                return " ".join(site(o) for o in seq if token in name(o))

            try:
                call = ir.create_op_call("tile.quant", [x, s], {}, cv.span)
                assert size(call) == size(dst) and dtype(call) == dtype(dst)
                result = "accepted"
            except Exception as exc:
                result = str(exc).splitlines()[0].split(" [/")[0][:230]
            yield dict(
                quant_type_check=result,
                program=pid,
                kernel=fn.name,
                ir_site=site(cv),
                shape=size(x),
                scale_shape=size(s),
                data_ops=" ".join(names(data)),
                scale_ops=" ".join(names(coeff)),
                data_product=locations(data, "matmul"),
                scale_product=locations(coeff, "matmul"),
                scale_div=locations(coeff, "div"),
                maxima=locations(coeff, "row_max"),
                data_loads=locations(data, "load"),
                scale_loads=locations(coeff, "load"),
                consumers=" ".join(f.sinks(dst)),
                shared=int(any(len(f.users[v]) > 1 for v in vals[1:])),
                sat=" ".join(str(cast.kwargs.get("saturation_mode", "implicit")) for cast in casts),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing serialized .ir files")
    parser.add_argument("output", type=Path, help="New CSV path")
    args = parser.parse_args()
    backend.set_backend_type(backend.BackendType.Ascend950)
    ids = sorted(str(p.relative_to(args.root).with_suffix("")) for p in args.root.rglob("*.ir"))
    if not ids:
        parser.error(f"No .ir files under {args.root}")
    matches = [row for pid in ids for row in parse(args.root, pid)]
    with args.output.open("x", newline="") as f:
        if matches:
            writer = csv.DictWriter(f, list(matches[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(matches)
    print(f"{len(ids)} programs, {len(matches)} matches, {len({x['ir_site'] for x in matches})} IR locations")


if __name__ == "__main__":
    main()
