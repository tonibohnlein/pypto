import csv
import json
import re
import shutil
from pathlib import Path

from cases import cases
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.runtime.debug.pto_rebuild import _run_ptoas

root = Path("screen")
root.mkdir(exist_ok=True)
rows = []
units = []


def sites(cpp):
    body = cpp.split("AICORE void ", 1)[-1]
    return [len(re.findall(r"\b" + op + r"\s*\(", body)) for op in ("set_flag", "wait_flag", "pipe_barrier")]


def alter(t, tile, base):
    pat = rf"(?m)^([ \t]*)%{tile} = pto.alloc_tile addr = %\w+"
    t, n = re.subn(
        pat,
        rf"\1%survey_addr = arith.constant {base} : i64\n\1%{tile} = pto.alloc_tile addr = %survey_addr",
        t,
    )
    assert n == 1
    return t


for family in cases:
    for p in sorted(Path(family, "ptoas").glob("*.pto")):
        t = p.read_text()
        alloc = {
            n: (int(addr), pool, dt, int(h), int(w))
            for n, addr, pool, dt, h, w in re.findall(
                r"%(\w+) = pto.alloc_tile addr = %c(\d+)_i64[^\n]*?loc=(\w+), "
                r"dtype=(\w+), rows=(\d+), cols=(\d+)",
                t,
            )
        }

        def size(z):
            return max(32, z[3] * z[4] * {"f32": 4, "i32": 4, "bf16": 2, "f16": 2, "i8": 1}.get(z[2], 4))

        peak = max((z[0] + size(z) for z in alloc.values() if z[1] == "vec"), default=0)
        # A full unused, aligned Vec range. Include a guard for padded row/col reductions.
        fresh = ((peak + 4096 + 8191) // 8192) * 8192
        orig = sites(p.with_suffix(".cpp").read_text())
        units.append(
            dict(
                family=family,
                kernel=p.stem,
                allocations=len(alloc),
                stock_sites=orig,
                vec_extent_estimate=peak,
            )
        )
        if family == "add" and p.stem == "glm53_rmsnorm":
            continue
        for role, pat in [("load", r"pto.tload [^\n]*?outs\(%(\w+)"), ("store", r"pto.tstore ins\(%(\w+)")]:
            for n in dict.fromkeys(re.findall(pat, t)):
                if n not in alloc:
                    continue
                z = alloc[n]
                if z[1] != "vec" or fresh + size(z) > 188416:
                    continue
                peers = [
                    k
                    for k, x in alloc.items()
                    if k != n and x[1] == "vec" and max(z[0], x[0]) < min(z[0] + size(z), x[0] + size(x))
                ]
                if not peers:
                    continue
                target = root / f"{family}-{p.stem}-{n}"
                target.mkdir(exist_ok=True)
                q = target / p.name
                q.write_text(alter(t, n, fresh))
                shutil.copy2(p.with_suffix(".json"), q.with_suffix(".json"))
                _run_ptoas(find_ptoas_binary(), q, q.with_suffix(".cpp"))
                changed = sites(q.with_suffix(".cpp").read_text())
                rows.append(
                    dict(
                        family=family,
                        kernel=p.stem,
                        tile=n,
                        role=role,
                        old=z[0],
                        new=fresh,
                        bytes=size(z),
                        peers=" ".join(peers),
                        base_sets=orig[0],
                        new_sets=changed[0],
                        delta=changed[0] - orig[0],
                        waits_delta=changed[1] - orig[1],
                        barriers_delta=changed[2] - orig[2],
                    )
                )
Path(f"{family}-units.json").write_text(json.dumps(units, indent=2))
with Path(f"{family}-screen.csv").open("w") as f:
    w = csv.DictWriter(
        f,
        "family kernel tile role old new bytes peers base_sets new_sets "
        "delta waits_delta barriers_delta".split(),
    )
    w.writeheader()
    w.writerows(rows)
