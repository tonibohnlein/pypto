"""Replay AllocateMemoryAddr on the archived pre-allocation production Tile IR."""

import gzip
import hashlib
import json
from pathlib import Path

from pypto import backend, ir, passes
from pypto.pypto_core import ir as core


def main():
    directory = Path(__file__).resolve().parent
    expected = json.loads((directory / "placements.json").read_text())
    actual = {}
    fixtures = sorted(directory.glob("*.msgpack.gz"))
    backend.set_backend_type(backend.BackendType.Ascend910)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        for path in fixtures:
            program = core.deserialize(gzip.decompress(path.read_bytes()))
            placed = passes.allocate_memory_addr()(program)
            for symbol in program.functions:
                key = f"{path.name.removesuffix('.msgpack.gz')}/{symbol.name}"
                printed_ir = ir.python_print(placed.get_function(symbol.name))
                actual[key] = hashlib.sha256(printed_ir.encode()).hexdigest()

    differences = [
        key for key in sorted(actual.keys() | expected.keys()) if actual.get(key) != expected.get(key)
    ]
    if differences:
        raise SystemExit("Placement replay differs for " + ", ".join(differences))
    print(f"Matched {len(actual)} allocated functions from {len(fixtures)} programs.")


if __name__ == "__main__":
    main()
