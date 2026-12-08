# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare cross-pipe demands from original Qwen Buffer operands to native replay."""

import argparse
import gzip
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from pypto import backend, ir

from .sync_cpp_descriptors import PIPES, profile_descriptors
from .test_runtime_valid_broadcast import ActiveRows

_MACROS = {
    "buffer.add": "TADD",
    "buffer.adds": "TADDS",
    "buffer.cast": "TCVT",
    "buffer.fillpad": "TFILLPAD",
    "buffer.full": "TEXPANDS",
    "buffer.load": "TLOAD",
    "buffer.mul": "TMUL",
    "buffer.muls": "TMULS",
    "buffer.recip": "TRECIP",
    "buffer.row_sum": "TROWSUM",
    "buffer.sqrt": "TSQRT",
    "buffer.store": "TSTORE",
}
_DTYPE = {ir.DataType.BF16: "bfloat16_t", ir.DataType.FP32: "float"}
_NATIVE_OPERAND_INDICES = {
    "TADD": (2, 0, 1),
    "TADDS": (2, 0),
    "TCVT": (1, 0),
    "TFILLPAD": (1, 0),
    "TEXPANDS": (1,),
    "TMUL": (2, 0, 1),
    "TMULS": (2, 0),
    "TRECIP": (1, 0),
    "TROWSUM": (2, 0, 1),
    "TSQRT": (1, 0),
}


class OriginalActiveBytes(ActiveRows):
    """Interpret original metadata and explicit active bytes independently."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.native_payloads = []

    def assign(self, statement, env):
        call = statement.value
        if isinstance(call, ir.Call) and call.op.name == "buffer.subview":
            source, offsets, extents = call.args
            target = statement.var
            # The captured projection uses a full, offset-zero alias. Its
            # physical capacity, packing and byte pitch must all be unchanged.
            assert self.extents(offsets, env) == (0, 0)
            assert self.extents(extents, env) == tuple(source.type.shape) == tuple(target.type.shape)
            assert source.type.memory_space == target.type.memory_space
            assert source.type.dtype == target.type.dtype
            assert source.type.blayout == target.type.blayout
            assert source.type.slayout == target.type.slayout
            assert source.type.fractal == target.type.fractal
            assert self.valid[source] == tuple(target.type.valid_shape)
            self.storage[target] = self.storage[source]
            self.layouts[target] = target.type
            self.valid[target] = self.valid[source]
            return
        super().assign(statement, env)

    def compute_footprint(self, call, env):
        if call.op.name == "buffer.row_sum":
            source, _, result = call.args
            assert source.type.dtype == result.type.dtype == ir.DataType.FP32
            assert self.valid[source][1] == 256 and self.valid[result] == (self.valid[source][0], 1)
            # Source values and result bytes are explicit. Leave workspace
            # traffic unqualified for this native reduction width.
            return ir.PipeType.V, self.bytes(source), self.bytes(result), (call.op.name,), None
        if call.op.name == "buffer.sqrt":
            source, result = call.args
            assert self.valid[source] == self.valid[result]
            return ir.PipeType.V, self.bytes(source), self.bytes(result), (call.op.name,), None
        return super().compute_footprint(call, env)

    def payload(self, call, env):
        super().payload(call, env)
        name = _MACROS[call.op.name]
        if name in ("TLOAD", "TSTORE"):
            tile, gm = (call.args[3], call.args[0]) if name == "TLOAD" else (call.args[0], call.args[3])
            row, column = self.extents(call.args[1], env)
            rows, columns = self.extents(call.args[2], env)
            _, address, height, width, item_bytes = self.storage[gm]
            assert 0 <= row < height and 0 <= column < width
            expected_gm = (
                _DTYPE[gm.type.dtype],
                address + (row * width + column) * item_bytes,
                rows,
                columns,
                width,
            )
            expected_tile = self.tile_signature(tile)
            descriptors = (expected_tile, expected_gm) if name == "TLOAD" else (expected_gm, expected_tile)
        else:
            descriptors = tuple(
                self.tile_signature(call.args[index]) for index in _NATIVE_OPERAND_INDICES[name]
            )
        self.native_payloads.append((name, descriptors))

    def tile_signature(self, operand):
        memory, address, height, width, _ = self.storage[operand]
        layout = self.layouts[operand]
        assert memory == ir.MemorySpace.Vec and layout.slayout == ir.TileLayout.none_box
        layout_names = {
            ir.TileLayout.row_major: "BLayout::RowMajor",
            ir.TileLayout.col_major: "BLayout::ColMajor",
        }
        kind = (
            "TileType::Vec",
            _DTYPE[operand.type.dtype],
            str(height),
            str(width),
            layout_names[layout.blayout],
            "SLayout::NoneBox",
            str(layout.fractal),
        )
        return kind, *self.valid[operand], address


def verify_descriptors(expected, actual):
    assert len(expected) == len(actual), (len(expected), len(actual))
    for ordinal, ((macro, descriptors), line) in enumerate(zip(expected, actual, strict=True)):
        operation, *operands = line.split()
        assert operation.split("<")[0] == macro, (ordinal, macro, line)
        assert len(operands) >= len(descriptors), (ordinal, descriptors, line)
        for descriptor, operand in zip(descriptors, operands, strict=False):
            if isinstance(descriptor[0], tuple):
                expected_kind, rows, columns, address = descriptor
                kind, *numbers = operand.rsplit(":", 3)
                assert tuple(kind.split(",")[:7]) == expected_kind, (ordinal, descriptor, operand)
                assert tuple(map(int, numbers)) == (rows, columns, address), (ordinal, descriptor, operand)
            else:
                dtype, address, rows, columns, row_stride = descriptor
                kind, *numbers = operand.rsplit(":", 11)
                base, d0, d1, d2, nr, nc, _, _, _, rs, cs = map(int, numbers)
                assert kind == f"{dtype}:pto::Layout::ND" or (
                    columns == 1 and kind == f"{dtype}:pto::Layout::DN"
                ), (ordinal, descriptor, operand)
                assert (base, d0, d1, d2, nr, nc) == (address, 1, 1, 1, rows, columns), (
                    ordinal,
                    descriptor,
                    operand,
                )
                assert (rows <= 1 or rs == row_stride) and (columns <= 1 or cs == 1), (
                    ordinal,
                    descriptor,
                    operand,
                )


def hazards(payloads):
    issued = Counter()
    ranks = []
    cross_pipe = []
    same_pipe = Counter()
    for later, (_, pipe, reads, writes) in enumerate(payloads):
        lane = PIPES.index(pipe.name)
        issued[lane] += 1
        ranks.append((lane, issued[lane]))
        for earlier, (_, old_pipe, old_reads, old_writes) in enumerate(payloads[:later]):
            kinds = [
                kind
                for kind, left, right in (
                    ("RAW", old_writes, reads),
                    ("WAR", old_reads, writes),
                    ("WAW", old_writes, writes),
                )
                if not left.isdisjoint(right)
            ]
            if old_pipe == pipe:
                same_pipe.update(kinds)
            elif kinds:
                source, rank = ranks[earlier]
                cross_pipe.append((earlier, later, source, rank, kinds))
    return cross_pipe, same_pipe


def read_frontiers(case_dir):
    with gzip.open(case_dir / "payload-frontiers.jsonl.gz", "rt") as data:
        rows = [json.loads(line) for line in data]
    return {(tuple(row["args"]), row["planner"]): row["frontiers"] for row in rows}


def audit(program, coverage, valid):
    rows = []
    for name, workers in {"out_proj_aiv": (0, 19), "rms_recip": (0, 7)}.items():
        case_dir = coverage / name
        frontiers = read_frontiers(case_dir)
        function = program[name]
        for worker in workers:
            for active in valid:
                cpp_args = (0, active, worker, 20) if name == "out_proj_aiv" else (active, 0, worker, 8)
                parameters = {
                    i: next(
                        v for label, v in (("valid_tok", active), ("token_p0", 0)) if label in param.name_hint
                    )
                    for i, param in enumerate(function.params)
                    if isinstance(param.type, ir.ScalarType)
                }
                # The emitter places tensor ABI arguments first, in their
                # original relative order. Each descriptor must match those
                # same synthetic disjoint bases in the C++ projector.
                tensor_indices = [
                    i for i, param in enumerate(function.params) if isinstance(param.type, ir.TensorType)
                ]
                bases = {i: (ordinal + 1) << 36 for ordinal, i in enumerate(tensor_indices)}
                original = OriginalActiveBytes(function, parameters, range(8), bases, block_index=worker)
                original.execute(function.body, dict(original.env))
                cross_pipe, same_pipe = hazards(original.payloads)
                for planner in ("production", "fresh_incumbent", "worker_visit"):
                    executable = case_dir / planner
                    tape = subprocess.check_output(
                        [str(executable.resolve())], input=" ".join(map(str, cpp_args)), text=True, timeout=30
                    )
                    events = [
                        line for line in tape.splitlines() if line.startswith(("T", "bar ", "set ", "wait "))
                    ]
                    native, native_frontiers, _ = profile_descriptors(events, cube=False)
                    verify_descriptors(original.native_payloads, native)
                    assert native_frontiers == frontiers[cpp_args, planner]
                    assert len(native_frontiers) == len(original.payloads)
                    missing = [
                        (earlier, later, PIPES[pipe], kinds)
                        for earlier, later, pipe, rank, kinds in cross_pipe
                        if native_frontiers[later][pipe] < rank
                    ]
                    rows.append(
                        {
                            "leaf": name,
                            "worker": worker,
                            "valid": active,
                            "planner": planner,
                            "matched_payload_descriptors": len(native),
                            "cross_pipe_pairs": len(cross_pipe),
                            "cross_pipe_hazards": dict(
                                Counter(kind for *_, kinds in cross_pipe for kind in kinds)
                            ),
                            "same_pipe_hazards_unqualified": dict(same_pipe),
                            "missing": missing,
                            "explicit_payloads": dict(
                                Counter(macro for macro, _ in original.native_payloads)
                            ),
                            "replayed_executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
                        }
                    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--valid", type=int, nargs="+", default=[128], choices=(1, 127, 128))
    args = parser.parse_args()
    backend.set_backend_type(backend.BackendType.Ascend910)
    source = ir.deserialize_from_file(str(args.program))
    rows = audit(source, args.coverage, args.valid)
    receipt = {
        "original_program_sha256": hashlib.sha256(args.program.read_bytes()).hexdigest(),
        "coverage": "lower bound from explicit active operand bytes and disjoint sample GM bases",
        "outside_coverage": [
            "native implicit scratch and transfers beyond explicit active operand rectangles",
            "native same-pipe overlap behavior",
            "inter-worker and cross-dispatch ordering",
        ],
        "rows": rows,
    }
    with args.output.open("x") as output:
        output.write(json.dumps(receipt, indent=2) + "\n")
    if any(row["missing"] for row in rows):
        raise SystemExit("Emitted frontier is missing a supported original demand")


if __name__ == "__main__":
    main()
