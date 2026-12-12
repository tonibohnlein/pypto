import csv
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

from scipy.stats import t

choices = json.loads(Path("selected.json").read_text())
raw = []
summary = []
for family, row in choices.items():
    directory = Path("graph") / family
    if not (directory / "deps.json").exists():
        continue
    tasks = json.loads((directory / "deps.json").read_text())["tasks"]
    cfg = (Path(family) / "kernel_config.py").read_text()
    fid = int(
        re.search(
            r'"func_id": (\d+), "name": "' + row["kernel"] + ("_aiv" if family == "mixes" else "") + '"', cfg
        )[1]
    )
    eligible = {int(x["task_id"]) for x in tasks if fid in x["kernel_ids"]}
    assert eligible
    for variant in ("repeat", "move"):
        by = defaultdict(list)
        for block in range(16):
            order = (
                ["base", variant, variant, "base"] if block % 2 == 0 else [variant, "base", "base", variant]
            )
            for pos, arm in enumerate(order):
                p = Path("captures", family, variant, str(block), str(pos), "chip_swimlane_records.json")
                data = json.loads(p.read_bytes())
                hz = data["metadata"]["clock_freq_hz"]
                # Some MIX tasks include both AIC and AIV. Select the physical core by recorded type.
                windows = [
                    (c, token, e - s)
                    for c, token, reg, s, e, setup, epoch in data["aicore_tasks"]
                    if token in eligible and data["metadata"]["core_types"][c] == "aiv"
                ]
                if not windows:
                    raise ValueError((family, eligible))
                by[block, arm].append(st.median(w[2] * 1e6 / hz for w in windows))
                raw.append(
                    dict(
                        family=family,
                        variant=variant,
                        block=block,
                        pos=pos,
                        arm=arm,
                        workers=len(windows),
                        us=by[block, arm][-1],
                    )
                )
        xy = [(st.mean(by[i, "base"]), st.mean(by[i, variant])) for i in range(16)]
        d = [math.log(y / x) for x, y in xy]
        m = st.mean(d)
        h = t.ppf(0.975, 15) * st.stdev(d) / 4
        summary.append(
            dict(
                family=family,
                variant=variant,
                base_us=st.mean(x for x, y in xy),
                variant_us=st.mean(y for x, y in xy),
                pct=100 * math.expm1(m),
                lo=100 * math.expm1(m - h),
                hi=100 * math.expm1(m + h),
            )
        )
for name, rows in [("workers.csv", raw), ("worker-summary.csv", summary)]:
    with open(name, "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
