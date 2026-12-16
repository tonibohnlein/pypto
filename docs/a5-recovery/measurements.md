# Verify the standard A5 timings without hardware

Run the following from the root of the recovery branch with Python 3.10 or later and SciPy. The 1,440 rows span 40 comparisons. Each of 12 paired blocks contains Default, AutoLayout and an identical Default control. Each arm has 12 timed dispatches after ten warmups. The order in the samples file preserves the dispatch order within a case. The control establishes a symmetric noise band of at least one percentage point. These are per-case, within-run intervals. The separate diagnostic CANN builds are excluded.

```python
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

from scipy.stats import t

root = Path("docs/a5-recovery/measurements")
cases = defaultdict(lambda: defaultdict(dict))
with (root / "samples.csv").open() as stream:
    for row in csv.DictReader(stream):
        block = cases[row["raw"]][row["input"], row["block"]]
        assert row["arm"] not in block
        block[row["arm"]] = row

def interval(samples):
    center = mean(samples)
    radius = stdev(samples) * t.ppf(0.975, len(samples) - 1) / len(samples) ** 0.5
    return center, center - radius, center + radius

counts = Counter()
with (root / "results.csv").open() as stream:
    for result in csv.DictReader(stream):
        blocks = cases[result["raw"]]
        assert len(blocks) == 12
        for metric, prefix in (("effective_us_12", ""), ("device_wall_us_12", "device_")):
            savings, noise = [], []
            for block in blocks.values():
                assert len({r["output_sha256"] for r in block.values()}) == 1
                values = {a: list(map(float, r[metric].split())) for a, r in block.items()}
                assert all(len(x) == 12 and min(x) > 0 for x in values.values())
                base = median(values["default"])
                savings.append(100 * (1 - median(values["auto"]) / base))
                noise.append(100 * (1 - median(values["control"]) / base))
            avg, lo, hi = interval(savings)
            band = max(1, *map(abs, interval(noise)[1:]))
            verdict = "win" if lo > band else "loss" if hi < -band else "unresolved"
            for key, value in zip(("saved_pct", "lo", "hi"), (avg, lo, hi)):
                assert abs(float(result[prefix + key]) - value) < 0.00001
            assert verdict == result[prefix + "decision"]
            counts[metric, verdict] += 1

assert len(cases) == 40
print(counts)
```

Output signatures check agreement between the measured arms. Numerical correctness was checked separately against references. Repeating those checks needs the original inputs and outputs or rebuilt fixtures.
