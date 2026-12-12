"""Log the callable and each native child before registration, outside measured rounds."""

import ctypes
import hashlib
import json
import os
from pathlib import Path

from pypto.runtime import ChipWorker, distributed_runner
from simpler.callable_identity import _chip_callable_bytes


def snapshot(name, cc):
    def sha(raw):
        return hashlib.sha256(raw).hexdigest()

    packet = sha(_chip_callable_bytes(cc))
    expected = Path(os.environ["CORPUS_ARTIFACT"]).with_name("packets.json")
    if expected.exists():
        assert json.loads(expected.read_text())[name] == packet, (name, packet, "packet changed on replay")
    children = {}
    for i in range(cc.child_count):
        child = cc.child(i)
        raw = ctypes.string_at(child.buffer_ptr(), child.buffer_size())
        children[cc.child_func_id(i)] = sha(raw[-child.binary_size :])
    with Path("registered.jsonl").open("a") as out:
        print(json.dumps({"name": name, "packet": packet, "children": children}), file=out)


dist_register = distributed_runner._register_callables


def multi(worker, subworkers, chips):
    for name, cc in chips.items():
        snapshot(name, cc)
    return dist_register(worker, subworkers, chips)


distributed_runner._register_callables = multi
single_register = ChipWorker.register


def single(self, compiled):
    snapshot("chip", compiled.chip_callable)
    return single_register(self, compiled)


ChipWorker.register = single
