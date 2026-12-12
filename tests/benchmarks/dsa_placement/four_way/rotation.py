import csv
import json
import os
import random
import runpy
import statistics
from pathlib import Path

from pypto.runtime import RunConfig


def measure(family, rt, programs, prepared, inputs, buffers):
    names = ["stock", "forced", "base", "local"]
    square = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]
    rnd = int(os.environ["ROUND"])
    rng = random.Random(741 + rnd)
    device = int(os.environ["TASK_DEVICE"])
    target = json.loads(Path("selected.json").read_text())[family]["kernel"]
    if family == "wy":
        target += "_aiv"

    def reset():
        for initial, buf in zip(inputs, buffers):
            rt.copy_to(buf.data_ptr, initial.data_ptr(), initial.nbytes)

    tokens = {}
    for arm in names:
        key = family + "-" + ("base" if os.environ.get("SAME_IMAGE") == "1" else arm)
        kernels = runpy.run_path(str(Path(key, "kernel_config.py").resolve()))["KERNELS"]
        [fid] = [k["func_id"] for k in kernels if k["name"] == target]
        d = Path("graph", arm).resolve()
        d.mkdir(parents=True, exist_ok=True)
        params = programs[arm]._build_call_config(
            RunConfig(platform="a2a3", device_id=device, enable_dep_gen=True), dfx_dir=d
        )
        reset()
        rt._impl.run(*prepared[arm][:2], params)
        tasks = json.loads((d / "deps.json").read_bytes())["tasks"]
        tokens[arm] = {int(x["task_id"]) for x in tasks if fid in x["kernel_ids"]}
        assert tokens[arm]
    cap = RunConfig(platform="a2a3", device_id=device, enable_chip_swimlane=3)
    dest = Path("capture").resolve()
    dest.mkdir(exist_ok=True)
    configs = {a: programs[a]._build_call_config(cap, dfx_dir=dest) for a in names}
    output = dest / "chip_swimlane_records.json"
    with open("observations.tmp", "w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["block", "position", "arm", "workers", "us"])
        for epoch in range(-5, 25):
            order = list(range(4))
            rng.shuffle(order)
            for k, idx in enumerate(order):
                for pos, j in enumerate(square[idx]):
                    arm = names[j]
                    reset()
                    if output.exists():
                        output.unlink()
                    rt._impl.run(*prepared[arm][:2], configs[arm])
                    if epoch < 0:
                        continue
                    data = json.loads(output.read_bytes())
                    meta = data["metadata"]
                    times = [
                        (end - start) * 1e6 / meta["clock_freq_hz"]
                        for core, token, _, start, end, *_ in data["aicore_tasks"]
                        if token in tokens[arm] and meta["core_types"][core] == "aiv"
                    ]
                    writer.writerow([epoch * 4 + k, pos, arm, len(times), statistics.median(times)])
    Path("observations.tmp").rename("observations.csv")
