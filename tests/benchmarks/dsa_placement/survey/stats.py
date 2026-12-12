import csv
import json
import math
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import t

root = Path(__file__).parent


def report(rows, clock):
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        k = (r["family"], r["candidate"])
        data[k][int(r["block"])][int(r["position"]), r["arm"]].append(float(r["us"]))
    out = []
    for (family, cand), blocks in data.items():
        av = []
        xx = []
        yy = []
        for i, b in blocks.items():
            assert len(b) == 4
            x, y = [
                st.mean(st.median(v) for (pos, arm), v in b.items() if arm == label)
                for label in ("base", cand)
            ]
            xx.append(x)
            yy.append(y)
            av.append(math.log(y / x))
        center = st.mean(av)
        half = t.ppf(0.975, len(av) - 1) * st.stdev(av) / math.sqrt(len(av))
        out.append(
            dict(
                clock=clock,
                family=family,
                variant=cand,
                blocks=len(av),
                base_us=st.mean(xx),
                variant_us=st.mean(yy),
                delta_us=st.mean(yy) - st.mean(xx),
                pct=100 * math.expm1(center),
                lo=100 * math.expm1(center - half),
                hi=100 * math.expm1(center + half),
            )
        )
    return out


timing = list(csv.DictReader((root / "time.csv").open()))
results = report(timing, "host_completed")
if "device" in sys.argv:
    order = [json.loads(line) for line in (root / "trace-order.jsonl").read_text().splitlines()]
    pattern = re.compile(r" name=chip.run.runner_run.device_wall ts=\d+ dur=(\d+) clk=dev ")
    durations = [int(m[1]) / 1000 for line in (root / "trace.log").open() if (m := pattern.search(line))]
    assert len(order) == len(durations), (len(order), len(durations))
    fields = ["family", "candidate", "block", "position", "arm", "rep", "us"]
    device = [dict(zip(fields, slot + [duration])) for slot, duration in zip(order, durations) if slot]
    with (root / "device.csv").open("w") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(device)
    results += report(device, "device_wall")
with (root / "summary.csv").open("w") as f:
    w = csv.DictWriter(f, results[0].keys())
    w.writeheader()
    w.writerows(results)
for v in results:
    print(
        v["clock"],
        v["family"],
        v["variant"],
        *[round(v[k], 2) for k in ["base_us", "variant_us", "pct", "lo", "hi"]],
    )
