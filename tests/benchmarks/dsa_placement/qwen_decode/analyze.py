import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

p = Path(sys.argv[1])
rows = list(csv.DictReader(p.open()))
arms = sorted(set(r["arm"] for r in rows))
blocks = sorted({int(r["block"]) for r in rows})


def estimate(values, scale):
    x = np.array(values)
    m = np.mean(x)
    margin = t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return np.round(scale(np.array([m, m - margin, m + margin])), 4).tolist()


samples = np.array(
    [[[float(r["ms"]) for r in rows if int(r["block"]) == b and r["arm"] == a] for a in arms] for b in blocks]
)
means = samples.mean(axis=-1)


def pct(x):
    return 100 * np.expm1(x)


print("rows", len(rows), "blocks", len(blocks), "labels", arms, "mean completed ms", means.mean(axis=0))
print("paired ms, 95% block t interval", estimate(means[:, 1] - means[:, 0], lambda x: x))
print("paired %, 95% block log-ratio t interval", estimate(np.log(means[:, 1] / means[:, 0]), pct))
for i, a in enumerate(arms):
    print(a, "second vs first %", estimate(np.log(samples[:, i, 1] / samples[:, i, 0]), pct))
for pos in range(1, 5):
    print(
        "position",
        pos,
        {
            a: np.mean([float(r["ms"]) for r in rows if int(r["position"]) == pos and r["arm"] == a])
            for a in arms
        },
    )
