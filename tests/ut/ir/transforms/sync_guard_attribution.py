# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Attribute guards in the structured statement subset of emitted PTOAS C++.

Instrument the condition itself so conversion to bool and short-circuit evaluation
occur once. Adapters identify payload and command calls before invoking this module.
"""

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

_CONDITION = re.compile(r"(if|else if) \((.*)\) \{")
_NAMES = re.compile(r"\bv\d+\b")
_DEFINITION = re.compile(r"(?:const )?(?:u?int\d+_t|unsigned|bool|event_t) (v\d+) = (.*);")
_ARITHMETIC = re.compile(r" (?:[-+*/%]|<<|>>|&|\||\^) ")


@dataclass
class Guard:
    """Static branch site in one emitted function."""

    condition: str
    loops: tuple[int, ...]
    then_commands: list[int] = field(default_factory=list)
    else_commands: list[int] = field(default_factory=list)
    has_payload: bool = False

    @property
    def kind(self) -> str:
        """Classify the two arms together, including statements in nested blocks."""
        if self.then_commands or self.else_commands:
            return "mixed" if self.has_payload else "sync_only"
        return "payload_only" if self.has_payload else "control_only"


@dataclass
class GuardInventory:
    """Source lines for guard, command and shared arithmetic sites."""

    guards: dict[int, Guard] = field(default_factory=dict)
    commands: dict[int, str] = field(default_factory=dict)
    loops: dict[int, str] = field(default_factory=dict)
    shared_arithmetic: dict[int, tuple[str, list[int]]] = field(default_factory=dict)


def _collect_sites(
    lines: list[tuple[int, str]], effects: dict[int, str]
) -> tuple[GuardInventory, dict[int, list[int]]]:
    sites = GuardInventory()
    # One entry per physical brace scope. An else-if adds a logical
    # conditional inside the previous false arm without an extra brace.
    stack: list[tuple[str, list[tuple[int, bool]]]] = []
    command_guards: dict[int, list[int]] = {}
    for number, line in lines:
        alternatives = []
        if line.startswith("}"):
            if not stack:
                raise ValueError(f"Unmatched closing brace at line {number}")
            kind, arms = stack.pop()
            line = line[1:].strip()
            if line.startswith("else"):
                if kind != "if" or not arms[-1][1]:
                    raise ValueError(f"Unmatched else arm at line {number}")
                alternatives = [*arms[:-1], (arms[-1][0], False)]
        if condition := _CONDITION.fullmatch(line):
            loops = tuple(entries[0][0] for kind, entries in stack if kind == "for")
            sites.guards[number] = Guard(condition[2], loops)
            stack.append(("if", [*alternatives, (number, True)]))
        elif line.startswith("for (") and line.endswith("{"):
            sites.loops[number] = line
            stack.append(("for", [(number, True)]))
        elif line == "else {" and alternatives:
            stack.append(("if", alternatives))
        elif line.endswith("{"):
            raise ValueError(f"Unsupported block in replay body at line {number}: {line}")

        if effect := effects.get(number):
            arms = [arm for kind, entries in stack if kind == "if" for arm in entries]
            if effect == "payload":
                for guard, _ in arms:
                    sites.guards[guard].has_payload = True
            else:
                sites.commands[number] = effect
                command_guards[number] = [guard for guard, _ in arms]
                for guard, taken in arms:
                    site = sites.guards[guard]
                    (site.then_commands if taken else site.else_commands).append(number)
    if stack:
        raise ValueError("Unclosed block in replay body")
    return sites, command_guards


def _shared_arithmetic(
    lines: list[tuple[int, str]], sites: GuardInventory, command_guards: dict[int, list[int]]
) -> dict[int, tuple[str, list[int]]]:
    """Trace source arithmetic through unique scalar definitions used by commands."""
    assignments: Counter[str] = Counter()
    for _, line in lines:
        assignments.update(re.findall(r"\b(v\d+)\s*(?:=(?!=)|\+=|-=|\*=|/=|%=|\+\+|--)", line))
    definitions = {}
    consumers: dict[int, set[int]] = defaultdict(set)
    for number, line in lines:
        if definition := _DEFINITION.fullmatch(line):
            if assignments[definition[1]] == 1:
                definitions[definition[1]] = number, definition[2]
        if number not in command_guards:
            continue
        sources = [sites.guards[g].condition for g in command_guards[number]]
        sources.append(line)
        # Variable names from distinct C++ lexical scopes are unique in PTOAS
        # output. Definitions with multiple assignments are deliberately omitted.
        pending = set(_NAMES.findall(" ".join(sources)))
        seen = set()
        while pending:
            name = pending.pop()
            if name in seen or name not in definitions:
                continue
            seen.add(name)
            definition_line, expression = definitions[name]
            consumers[definition_line].add(number)
            pending.update(_NAMES.findall(expression))
    return {
        n: (expression, sorted(consumers[n]))
        for n, expression in definitions.values()
        if _ARITHMETIC.search(expression) and len(consumers[n]) > 1
    }


def instrument_guards(
    lines: list[tuple[int, str]], effects: dict[int, str]
) -> tuple[list[str], GuardInventory]:
    """Wrap conditions and tag dynamic command and shared-arithmetic executions."""
    sites, command_guards = _collect_sites(lines, effects)
    sites.shared_arithmetic = _shared_arithmetic(lines, sites, command_guards)
    code = []
    for number, line in lines:
        if number in sites.guards:
            prefix, condition = line.split("if (", 1)
            line = f"{prefix}if (replay_guard({number}, static_cast<bool>({condition[:-3]}))) {{"
        if number in sites.commands:
            line = f'emit_replay_marker("command_site", {number}); {line}'
        if number in sites.shared_arithmetic:
            line = f'emit_replay_marker("shared_arithmetic", {number}); {line}'
        code.append(line)
    return code, sites


def describe_guards(sites: GuardInventory) -> dict:
    """Describe static sites even when the sampled worker never reaches them."""
    description = asdict(sites)
    description["guards"] = {n: {**asdict(guard), "kind": guard.kind} for n, guard in sites.guards.items()}
    return description


HOST_INSTRUMENTATION = """
void emit_replay_marker(const char* kind, int site) {
  std::cout << kind << ' ' << site << '\\n';
}
bool replay_guard(int site, bool taken) {
  std::cout << "guard " << site << ' ' << static_cast<int>(taken) << '\\n';
  return taken;
}
"""


def _cut_run(runs: list[list[int]], cut: int) -> None:
    """Append one cut using runs represented as [first, stride, count]."""
    if runs:
        current = runs[-1]
        first, stride, count = current
        if count == 1:
            current[1:] = [cut - first, 2]
            return
        if cut == first + stride * count:
            current[2] += 1
            return
    runs.append([cut, 0, 1])


def attribute_trace(trace: str, sites: GuardInventory, payload_kinds: set[str]) -> tuple[list[str], dict]:
    """Return the original event tape and this worker's exact attribution.

    Cuts count prior payload issues. In particular, several guards or commands
    can occupy the same cut. Each guard arm's cut runs retain that multiplicity.
    """
    tape = []
    guards = {n: {"false": [], "true": []} for n in sites.guards}
    commands = defaultdict(lambda: defaultdict(list))
    arithmetic: Counter[int] = Counter()
    totals: Counter[str] = Counter(dict.fromkeys(("sync_only", "mixed", "payload_only", "control_only"), 0))
    cut = 0
    command_site = None
    for line in trace.splitlines():
        parts = line.split()
        if not parts:
            raise ValueError("Empty event in emitted-C++ replay")
        kind = parts[0]
        if command_site is not None and kind not in (
            "set",
            "wait",
            "bar",
            "set_flag",
            "wait_flag",
            "barrier",
            "return_barrier",
        ):
            raise ValueError(f"Expected command after replay site {command_site}, received {line}")
        if kind == "guard":
            number, taken = map(int, parts[1:])
            if taken not in (0, 1):
                raise ValueError(f"Invalid branch outcome for guard {number}: {taken}")
            _cut_run(guards[number]["true" if taken else "false"], cut)
            totals[sites.guards[number].kind] += 1
        elif kind == "command_site":
            _, number = parts
            command_site = int(number)
            if command_site not in sites.commands:
                raise ValueError(f"Unknown replay command site {command_site}")
        elif kind == "shared_arithmetic":
            _, number = parts
            definition = int(number)
            if definition not in sites.shared_arithmetic:
                raise ValueError(f"Unknown replay arithmetic site {definition}")
            arithmetic[definition] += 1
        else:
            tape.append(line)
            if command_site is not None:
                _cut_run(commands[command_site][line], cut)
                command_site = None
            cut += kind in payload_kinds
    if command_site is not None:
        raise ValueError(f"Missing command event for replay site {command_site}")
    rows = {}
    for number, arms in sorted(guards.items()):
        taken = sum(run[2] for run in arms["true"])
        rows[number] = {
            "evaluations": taken + sum(run[2] for run in arms["false"]),
            "taken": taken,
            "payload_cut_runs": arms,
        }
    return tape, {
        "guard_sites": rows,
        "guard_evaluations": dict(totals),
        "command_sites": {n: dict(events) for n, events in sorted(commands.items())},
        "shared_arithmetic_evaluations": dict(sorted(arithmetic.items())),
        "payloads": cut,
    }
