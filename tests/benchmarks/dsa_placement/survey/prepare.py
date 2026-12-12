import csv
import json
import shutil
import sys
from pathlib import Path

for item in sys.argv[1:]:
    f, k, n = item.split(":")
    rows = list(csv.DictReader(open(f + "-screen.csv")))
    r = next(r for r in rows if r["kernel"] == k and r["tile"] == n)
    d = Path("runs", f)
    d.mkdir(exist_ok=True, parents=True)
    for file in ("bench.py", "workers.py", "stats.py", "blocks.py", "cases.py", "variants.py"):
        shutil.copyfile(file, d / file)
    for file in ("screen", f):
        if not (d / file).exists():
            (d / file).symlink_to(Path(file).resolve())
    (d / "selected.json").write_text(json.dumps({f: r}, indent=2))
