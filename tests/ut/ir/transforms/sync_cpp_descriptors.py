# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Replay the scalar and storage descriptors in a bounded PTOAS C++ subset.

Adapted from the earlier Frontier corpus descriptor replay. This adapter
preserves integer control, models the selected tile/GM views, and projects
completion frontiers using each pipe's ordered prefix of payloads. It leaves
tensor contents uninterpreted and refuses operations that need those values.
"""

import re
from collections import Counter
from pathlib import Path

PIPES = ("MTE2", "MTE1", "M", "FIX", "V", "MTE3", "S")
_PIPE_INDEX = {pipe: i for i, pipe in enumerate(PIPES)}
_STRIDES = {
    "int8_t": 1,
    "uint8_t": 1,
    "half": 2,
    "bfloat16_t": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "float": 4,
    "uint32_t": 4,
    "int32_t": 4,
    "uint64_t": 8,
    "int64_t": 8,
}
_VECTOR = frozenset(
    (
        "TABS",
        "TADD",
        "TMUL",
        "TMULS",
        "TRELU",
        "TEXP",
        "TADDS",
        "TRECIP",
        "TCONCAT",
        "TROWMAX",
        "TROWEXPANDSUB",
        "TROWSUM",
        "TROWEXPANDDIV",
        "TSQRT",
        "TCOLEXPANDMUL",
        "TCOLEXPAND",
        "TEXPANDS",
        "TROWEXPANDMUL",
        "TSUB",
        "TCVT",
        "TFILLPAD",
        "TMAX",
        "TRSQRT",
        "TNEG",
    )
)
_IGNORED = frozenset((";", "using T = float;", "set_mask_norm();", "set_vector_mask(-1, -1);"))
_SCALAR = re.compile(r"(u?int(?:16|32|64)_t) (v\d+)")
_POINTER = re.compile(r"__gm__ (\w+)\* (v\d+)")
_FLAG = re.compile(r"(set|wait)_flag\(PIPE_(\w+), PIPE_(\w+), (?:EVENT_ID)?(\w+)\);")

HOST_DESCRIPTORS = r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
using I = int64_t;
using event_t = int32_t;
using Dimensions = std::array<I, 5>;
struct Tile {
  std::string kind;
  I rows, cols, address;
  void SetValidShape(I r, I c) { rows = r; cols = c; }
};
struct Pointer {
  I byte = 0, stride = 1;
  Pointer operator+(I offset) const { return {byte + offset * stride, stride}; }
  Pointer cast(I size) const { return {byte, size}; }
};
struct GlobalView {
  std::string kind;
  Pointer address;
  Dimensions sizes, strides;
};
std::ostream& operator<<(std::ostream& out, const Tile& tile) {
  return out << tile.kind << ":" << tile.rows << ":" << tile.cols << ":" << tile.address;
}
std::ostream& operator<<(std::ostream& out, const GlobalView& view) {
  out << view.kind << ":" << view.address.byte;
  for (I value : view.sizes) { out << ":" << value; }
  for (I value : view.strides) { out << ":" << value; }
  return out;
}
template<class... Args>
void E(const char* name, const Args&... args) {
  std::cout << name;
  ((std::cout << " " << args), ...);
  std::cout << "\n";
}
"""


def _arguments(signature: str) -> tuple[list[str], list[tuple[int, int]]]:
    code = []
    bounds = []
    for i, argument in enumerate(signature.split(", ") if signature else ()):
        if pointer := _POINTER.fullmatch(argument):
            code.append(f"Pointer {pointer[2]} = {{{i + 1}LL << 36, {_STRIDES[pointer[1]]}}};")
        elif scalar := _SCALAR.fullmatch(argument):
            kind = scalar[1]
            code.append(f"{argument} = static_cast<{kind}>(args[{len(bounds)}]);")
            bits = int(re.search(r"\d+", kind)[0])
            signed = not kind.startswith("u")
            bounds.append((-(1 << (bits - 1)) if signed else 0, (1 << (bits - int(signed))) - 1))
        else:
            raise ValueError(f"Unsupported emitted-C++ parameter: {argument}")
    return code, bounds


def _view(line: str) -> str | None:
    if m := re.fullmatch(r"pto::(Shape|Stride)<([^>]+)> (v\d+) = pto::\1<[^>]+>\((.*)\);", line):
        return f"Dimensions {m[3]} = {{{m[4] or m[2]}}};"
    if m := re.fullmatch(r"GlobalTensor<(.+)> (v\d+) = GlobalTensor<\1>\((.+), (v\d+), (v\d+)\);", line):
        layout = m[1].rsplit(",", 1)[1].strip()
        element = m[1].split(",", 1)[0]
        return f'GlobalView {m[2]} = {{"{element}:{layout}", {m[3]}, {m[4]}, {m[5]}}};'
    if m := re.fullmatch(r"GlobalTensor<.+> (v\d+)\(nullptr\);", line):
        return f"GlobalView {m[1]}{{}};"
    if m := re.fullmatch(r"Tile<(.+?)> (v\d+)(?: = Tile<[^>]+>\(([^)]*)\))?;", line):
        fields = m[1].replace(" ", "").split(",")
        dynamic = iter((m[3] or "").split(", "))
        extents = [next(dynamic, "") if k == "-1" else k for k in fields[5:7]]
        if len(extents) != 2 or not all(extents):
            raise ValueError(f"Unbound tile extent: {line}")
        tile_type = ",".join(fields[:5] + fields[7:])
        return f'Tile {m[2]} = {{"{tile_type}", {extents[0]}, {extents[1]}, -1}};'
    return None


def _storage(line: str) -> str | None:
    if view := _view(line):
        return view
    if m := re.fullmatch(r"__gm__ \w+\* (v\d+) = PTOAS__GLOBAL_TENSOR_DATA\((v\d+)\);", line):
        return f"Pointer {m[1]} = {m[2]}.address;"
    if m := re.fullmatch(r"__gm__ (\w+)\* (v\d+) = reinterpret_cast<__gm__ \1\*>\((v\d+)\);", line):
        return f"Pointer {m[2]} = {m[3]}.cast({_STRIDES[m[1]]});"
    if m := re.fullmatch(r"__gm__ (\w+)\* (v\d+) = \(__gm__ \1\*\) \(([^;]*)\);", line):
        return f"Pointer {m[2]} = ({m[3]}).cast({_STRIDES[m[1]]});"
    if m := re.fullmatch(r"TASSIGN\((v\d+), (.*)\);", line):
        return f"{m[1]}.address = {m[2]};"
    if m := re.fullmatch(r"TRESHAPE\((v\d+), (v\d+)\);", line):
        return f"{m[1]}.address = {m[2]}.address;"
    return None


def _command_or_payload(line: str) -> tuple[str, str] | None:
    if m := _FLAG.fullmatch(line):
        return f'E("{m[1]}", "{m[2]}", "{m[3]}", {m[4]});', line
    if m := re.fullmatch(r"pipe_barrier\(PIPE_(\w+)\);", line):
        return f'E("bar", "{m[1]}");', line
    if line in ("ptoas_auto_sync_tail();", "ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);"):
        return 'E("bar", "ALL");', line
    if m := re.fullmatch(r"(T[A-Z0-9_]+)(<.*>)?\((.*)\);", line):
        if m[1] not in _VECTOR | {"TLOAD", "TSTORE", "TMATMUL", "TMATMUL_ACC", "TMOV", "TINSERT", "TEXTRACT"}:
            raise ValueError(f"Unmodeled payload macro {m[1]}")
        label = m[1] + (m[2] or "").replace(" ", "")
        operands = re.sub(r"\b(?:RoundMode|pto::RoundMode)::(\w+)", r'"\1"', m[3])
        return f'E("{label}", {operands});', "payload"
    return None


def _translate_line(line: str) -> tuple[str, str | None]:
    if storage := _storage(line):
        return storage, None
    if event := _command_or_payload(line):
        return event
    if m := re.fullmatch(r"(?:RoundMode|SaturationMode) (v\d+) = (\w+::\w+);", line):
        return f'const char* {m[1]} = "{m[2]}";', None
    if re.fullmatch(r"const (?:bfloat16_t|half) v\d+ = 0(?:\.0+)?f?;", line):
        return re.sub(r"(?<=const )(?:bfloat16_t|half)", "float", line), None
    if any(token in line for token in ("GetValue(", "SetValue(", "reinterpret_cast", "ffts_")):
        raise ValueError(f"Unmodeled executable statement: {line}")
    if line.startswith("event_t "):
        return line, None
    if re.match(r"(?:if \(|for \(|\}|(?:const )?(?:u?int\w*|float|bool|unsigned) |v\d+\b)", line):
        return line, None
    raise ValueError(f"Unmodeled emitted C++ statement: {line}")


def project_descriptors(source: Path, function: str, *, cube: bool):
    """Retain concrete scalar control, command operands and payload descriptors."""
    text = source.read_text()
    header = re.search(rf"^AICORE void {re.escape(function)}\(([^\n]*)\) \{{", text, re.M)
    if header is None:
        raise ValueError(f"Missing emitted function {function} in {source}")
    bindings, bounds = _arguments(header[1])
    start_line = text.count("\n", 0, header.end()) + 1
    target = "__DAV_CUBE__" if cube else "__DAV_VEC__"
    projected, effects = [], {}
    for number, literal in enumerate(text[header.end() :].splitlines(), start_line):
        line = literal.strip()
        if line == "return;":
            return bindings, bounds, projected, effects
        if not line or line.startswith("//") or line in _IGNORED:
            continue
        if line in (f"#if defined({target})", f"#endif // {target}"):
            continue
        try:
            code, effect = _translate_line(line)
        except (KeyError, ValueError) as error:
            raise ValueError(f"{source}:{number}: {error}") from error
        projected.append((number, code))
        if effect:
            effects[number] = effect
    raise ValueError(f"Missing terminal return in {source}::{function}")


def _payload_pipe(label: str, line: str, cube: bool) -> str:
    macro = label.split("<", 1)[0]
    if macro == "TSTORE":
        return "FIX" if "TileType::Acc" in line else "MTE3"
    if macro == "TLOAD":
        return "MTE2"
    if macro in ("TMATMUL", "TMATMUL_ACC"):
        return "M"
    if macro in ("TMOV", "TEXTRACT", "TINSERT"):
        if "TileType::Left" in line or "TileType::Right" in line:
            return "MTE1"
        if "TileType::Acc" in line:
            return "FIX"
        if "TileType::Vec" in line and "TileType::Mat" not in line:
            return "V"
    if not cube and macro in _VECTOR:
        return "V"
    raise ValueError(f"Unmodeled pipe for payload {line}")


def _join(rows: list[list[int]]) -> list[int]:
    return [max(column) for column in zip(*rows, strict=True)]


class _PipeState:
    def __init__(self) -> None:
        size = len(PIPES)
        self.frontier = [[0] * size for _ in PIPES]
        self.clocks = [[0] * size for _ in PIPES]
        self.issued = [0] * size
        self.live: dict[tuple[str, str, int], tuple[list[int], list[int]]] = {}
        self.consumed: dict[tuple[str, str, int], int] = {}
        self.reuses = 0
        self.unproved = 0
        self.first: tuple[str, str, int] | None = None

    def complete(self, pipe: int) -> list[int]:
        ranks = self.frontier[pipe].copy()
        ranks[pipe] = self.issued[pipe]
        return ranks

    def barrier(self, pipe: str) -> None:
        affected = range(len(PIPES)) if pipe == "ALL" else (_PIPE_INDEX[pipe],)
        if pipe != "ALL":
            self.clocks[affected[0]][affected[0]] += 1
        merged = _join([self.complete(p) for p in affected])
        command_clock = _join([self.clocks[p] for p in affected])
        for p in affected:
            self.frontier[p] = merged.copy()
            self.clocks[p] = command_clock.copy()

    def flag(self, kind: str, args: list[str]) -> None:
        src, dst, event = args
        p, q = _PIPE_INDEX[src], _PIPE_INDEX[dst]
        if p == q or not 0 <= int(event) < 8:
            raise ValueError(f"Invalid directional event: {kind} {args}")
        key = (src, dst, int(event))
        if kind == "set":
            self.publish(key, p, q)
        else:
            self.consume(key, q)

    def publish(self, key: tuple[str, str, int], p: int, q: int) -> None:
        if key in self.live:
            raise ValueError(f"Publication overwrites a live event: {key}")
        if key in self.consumed:
            self.reuses += 1
            if self.clocks[p][q] < self.consumed[key]:
                self.unproved += 1
                if self.first is None:
                    self.first = key
        self.clocks[p][p] += 1
        self.live[key] = self.complete(p), self.clocks[p].copy()

    def consume(self, key: tuple[str, str, int], q: int) -> None:
        if key not in self.live:
            raise ValueError(f"Wait without publication: {key}")
        ranks, clock = self.live.pop(key)
        self.frontier[q] = _join([self.frontier[q], ranks])
        self.clocks[q] = _join([self.clocks[q], clock])
        self.clocks[q][q] += 1
        self.consumed[key] = self.clocks[q][q]


def profile_descriptors(tape: list[str], *, cube: bool) -> tuple[list[str], list[list[int]], dict]:
    """Track payload and command order with independent per-pipe prefix counters."""
    state = _PipeState()
    payloads, payload_frontiers = [], []
    counts: Counter[str] = Counter()
    for line in tape:
        kind, *args = line.split()
        if kind.startswith("T"):
            pipe = _PIPE_INDEX[_payload_pipe(kind, line, cube)]
            payloads.append(line)
            payload_frontiers.append(state.frontier[pipe])
            state.issued[pipe] += 1
        elif kind == "bar" and len(args) == 1:
            state.barrier(args[0])
            counts[kind] += 1
            counts[line] += 1
        elif kind in ("set", "wait") and len(args) == 3:
            state.flag(kind, args)
            counts[kind] += 1
        else:
            raise ValueError(f"Malformed descriptor event: {line}")
    if state.live:
        raise ValueError(f"Events remain live at exit: {list(state.live)}")
    return (
        payloads,
        payload_frontiers,
        {
            "commands": dict(counts),
            "event_lifetimes": {"reuses": state.reuses, "unproved": state.unproved, "first": state.first},
        },
    )
