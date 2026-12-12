import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import decode_fwd
import numpy as np
import torch
from golden import ScalarSpec
from pypto.ir.distributed_compiled_program import DistributedCompiledProgram
from pypto.runtime import distributed_runner
from simpler.callable_identity import _chip_callable_bytes
from simpler.task_interface import ChipCallable

root = Path(os.environ["EXP"])
stage = sys.argv[1]
assert int(os.environ["TASK_DEVICE"]) == 0
assert stage in ("pilot", "measurement", "diagnostic", "campaign")
labels = ["B", "N", "Nb"]
metadata = {k: json.loads((root / f"{k[0]}.json").read_text()) for k in labels}
program = {k: DistributedCompiledProgram.from_dir(metadata[k]["output"]) for k in labels}
# Reload the archived registration bytes without requesting native compilation.


def load_frozen(compiled):
    label = next(k[0] for k, obj in program.items() if obj is compiled)
    meta = metadata[label]
    chips = distributed_runner._ChipCallables()
    for name in meta["images"]:
        blob = (root / f"{label}-{name}.chip").read_bytes()
        chips.add(name, ChipCallable.from_bytes(blob), {"host_tensor_indices": meta["contracts"][name]})
    return chips, meta["runtime"], meta["sdma"]


distributed_runner._assemble_chip_callables = load_frozen
# Record the exact buffers handed to the native runtime at registration.
register = distributed_runner._register_callables
registrations = []


def audited_register(worker, subworkers, chips):
    label = labels[len(registrations)]
    digests = {name: hashlib.sha256(_chip_callable_bytes(cc)).hexdigest() for name, cc in chips.items()}
    assert digests == metadata[label]["images"], (label, digests, metadata[label]["images"])
    subs, handles = register(worker, subworkers, chips)
    registrations.append({name: h.hashid for name, h in handles.items()})
    return subs, handles


distributed_runner._register_callables = audited_register
specs = decode_fwd.build_tensor_specs(16, 2, 4, 320, seed=17)
mutable = ["conv_state", "final_state", "k_pages", "v_pages", "residual_out", "mlp_out"]
with program["B"].prepare(extra_compiled=[program["N"], program["Nb"]]) as rt:
    assert len(registrations) == 3 and registrations[1] == registrations[2]
    print("registered", registrations, flush=True)
    (root / f"{stage}-registered.json").write_text(json.dumps(registrations, indent=2))
    dev, initial, args = {}, {}, []
    for spec in specs:
        if isinstance(spec, ScalarSpec):
            args.append(spec.to_python())
            continue
        t = spec.create_tensor().contiguous()
        dev[spec.name] = rt.alloc_tensor(tuple(t.shape), t.dtype, init=t)
        args.append(dev[spec.name])
        initial[spec.name] = t

    def invoke(arm, check_reset=False):
        for name, src in initial.items():
            rt.copy_to(dev[name].data_ptr, src.data_ptr(), src.nbytes)
            if check_reset and name in mutable:
                restored = torch.empty_like(src)
                rt.copy_from(restored.data_ptr(), dev[name].data_ptr, src.nbytes)
                assert torch.equal(restored, src), ("reset", name, arm)
        start = time.perf_counter_ns()
        rt.run(program[arm], *args)
        return (time.perf_counter_ns() - start) / 1e6

    if stage in ("pilot", "campaign"):
        outputs = {}
        agreement = {}
        validation = {}
        for trial, arm in enumerate(("N", "N", "Nb", "B", "B")):
            invoke(arm, check_reset=True)
            for name, original_input in initial.items():
                t = torch.empty_like(original_input)
                rt.copy_from(t.data_ptr(), dev[name].data_ptr, t.nbytes)
                if name not in mutable:
                    if not torch.equal(t, original_input):
                        raise AssertionError(("input modified", name, arm))
                    continue
                assert torch.isfinite(t).all(), (name, arm, "nonfinite")
                changed = torch.count_nonzero(t != original_input).item()
                if trial == 0:
                    outputs[name] = t
                else:
                    ref = outputs[name]
                    mismatch = torch.count_nonzero(t != ref).item()
                    print(
                        "agreement",
                        trial,
                        arm,
                        name,
                        "mismatches",
                        mismatch,
                        "changed",
                        changed,
                        "elements",
                        t.numel(),
                        flush=True,
                    )
                    agreement[name] = dict(
                        mismatches=mismatch,
                        elements=t.numel(),
                        changed=changed,
                        max_absolute=float((t.float() - ref.float()).abs().max()),
                    )
            if trial:
                validation[f"{trial}-{arm}"] = agreement.copy()
        (root / "repeat-agreement.json").write_text(json.dumps(validation, indent=2))
        (root / "agreement.json").write_text(json.dumps(agreement, indent=2))
        print("validation complete; latency conditional on agreement", flush=True)
    initial = {k: v for k, v in initial.items() if k in mutable}
    campaign = stage == "campaign"
    for stage in ["pilot", "measurement"] if campaign else [stage]:
        if stage == "measurement" and campaign:
            print("pilot complete; awaiting fixed measurement protocol", flush=True)
            until = time.monotonic() + 600
            while not (root / "protocol.json").exists():
                if time.monotonic() > until:
                    raise TimeoutError("measurement protocol missing")
                time.sleep(1)
        protocol = {} if stage == "pilot" else json.loads((root / "protocol.json").read_text())
        warmups = protocol.get("warmups", 2)
        for _ in range(warmups):
            for arm in labels:
                invoke(arm)
        phases = ["control"] if stage != "measurement" else ["control", "comparison"]
        for phase in phases:
            a, b = ("N", "Nb") if phase == "control" else ("B", "N")
            rows = []
            path = root / f"{stage}-{phase}.csv"
            with path.open("w") as file:
                writer = csv.writer(file)
                writer.writerow(["block", "order", "position", "arm", "ms"])
                for i in range(protocol.get("blocks", 4)):
                    seq = [a, b, b, a] if i % 2 == 0 else [b, a, a, b]
                    values = [invoke(k) for k in seq]
                    rows.append([np.mean([v for k, v in zip(seq, values) if k == name]) for name in (a, b)])
                    for pos, (label, value) in enumerate(zip(seq, values), 1):
                        writer.writerow([i + 1, " ".join(seq), pos, label, value])
                    file.flush()
                    print(phase, i + 1, values, flush=True)
            if phase == "control" and stage == "measurement":
                x, y = np.array(rows).T
                from scipy.stats import t as student

                d = np.log(y / x)
                half = student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                ci = np.expm1(d.mean() + np.array([-half, half]))
                print("control interval", ci, flush=True)
                if ci[0] < -0.03 or ci[1] > 0.03:
                    break
