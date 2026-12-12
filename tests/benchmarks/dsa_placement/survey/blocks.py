import csv
import statistics
from collections import defaultdict

rows = []
for path, metric in [
    ("time.csv", "completed_host"),
    ("device.csv", "device_wall"),
    ("workers.csv", "aiv_worker"),
]:
    positions = defaultdict(list)
    for r in csv.DictReader(open(path)):
        candidate = r.get("candidate", r.get("variant"))
        pos = int(r.get("position", r.get("pos")))
        positions[(r["family"], candidate, int(r["block"]), r["arm"], pos)].append(float(r["us"]))
    by = defaultdict(list)
    for (*key, pos), samples in positions.items():
        by[tuple(key)].append(statistics.median(samples))
    for (f, c, b, a), xs in sorted(by.items()):
        if a != "base":
            continue
        x = statistics.mean(xs)
        y = statistics.mean(by[f, c, b, c])
        rows.append([metric, f, c, b, x, y, y - x, 100 * (y / x - 1)])
with open("blocks.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(["metric", "case", "comparison", "block", "stock_us", "candidate_us", "delta_us", "pct"])
    w.writerows(rows)
