# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Collect and rank Ascend950PR_9599 software camodel Vec-to-Mat routes."""

import argparse
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from evidence_archive import verify as verify_archive
from evidence_archive import write as write_archive
from oracle import make_buffers, write_buffers
from ranking import assess, case_key, freeze, score, transfer_contrasts

TRAIN = ((16, 16), (64, 16), (16, 64), (32, 32), (32, 128), (64, 64))
HOLDOUT = ((48, 16), (64, 32), (64, 128), (128, 64))
DTYPES = ("fp16", "bf16")
PROTOCOLS = ("explicit", "fifo")
ROUTES = ("direct", "plain", "padded")
MODES = ("full", "transfer", "repack", "baseline", "wrap")
NPROC = 2
SOC = "Ascend950PR_9599"
KIT = Path(__file__).resolve().parent
REPO = KIT.parents[2]
CYCLE = re.compile(r"\[info\] \[(\d+)\] \[TASK_(BEGIN|DONE)\].*\bstream_id:(\d+),\s*task_id:(\d+)\b")
SYMBOL = re.compile(r"^\s*[a-f0-9]+\s+<([^>]+)>:\s*$", re.MULTILINE | re.IGNORECASE)


def legal(cols: int) -> tuple[str, ...]:
    return ROUTES if cols == 16 else ROUTES[1:]


def cases(shapes: tuple, fanouts: tuple[int, ...]) -> list[tuple]:
    return [
        (rows, cols, dtype, fanout, protocol)
        for (rows, cols), dtype, fanout, protocol in itertools.product(shapes, DTYPES, fanouts, PROTOCOLS)
    ]


def plan(warm: int, samples: int) -> dict:
    return {
        "platform": SOC,
        "training": cases(TRAIN, (1, 4)),
        "holdout": cases(HOLDOUT, (1, 2, 4)),
        "direct": "16-column source and parent only",
        "routes": ROUTES,
        "protocols": PROTOCOLS,
        "processes_per_arm": NPROC,
        "wu_per_process": warm,
        "timed_per_process": samples,
        "same_binary_control": "plain_control",
        "physical_devices_used": 0,
    }


def parse_cycles(line_dump: str, launches: int) -> list[int]:
    active: tuple[int, tuple[str, str]] | None = None
    seen = set()
    cycles = []
    for clock, event, stream, task in CYCLE.findall(line_dump):
        # This camodel writes full_task_id only on BEGIN. The stream/task pair
        # appears on both endpoints and distinguishes host launch submissions.
        task_id = stream, task
        if event == "BEGIN" and active is None and task_id not in seen:
            active = int(clock), task_id
            seen.add(task_id)
        elif event == "DONE" and active and task_id == active[1] and int(clock) > active[0]:
            cycles.append(int(clock) - active[0])
            active = None
        else:
            raise ValueError("overlapping, duplicate, or unpaired camodel tasks")
    if active is not None:
        start, (stream, task) = active
        raise ValueError(
            f"unpaired TASK_BEGIN for stream {stream}, task {task} at cycle {start} "
            f"after {len(cycles)} completed pairs (expected {launches})"
        )
    if len(cycles) != launches:
        raise ValueError(f"expected {launches} camodel task pairs, found {len(cycles)}")
    return cycles


def check_launch(stdout: str, launches: int, mode: str, fanout: int, verify: bool) -> None:
    checks = {"EXACT guards and read-only inputs"}
    for index in {0, launches - 1}:
        checks.add(f"EXACT launch={index}")
        if mode in {"full", "transfer", "wrap"}:
            checks.add(f"EXACT launch={index} Mat destinations={fanout} physical={int(verify)}")
    if not checks.issubset(stdout.splitlines()):
        raise ValueError("launcher exactness or destination-count records missing")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict | list, exclusive: bool = False) -> None:
    with path.open("x" if exclusive else "w") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def run(
    cmd: list[str], log: Path, timeout: float, *, cwd: Path | None = None, env: dict | None = None
) -> None:
    with log.open("w") as stream:
        stream.write("$ " + shlex.join(cmd) + "\n")
        stream.flush()
        process = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            rc = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError(f"timeout: {log}") from None
    if rc:
        raise RuntimeError(f"exit {rc}: {log}")


def verify_sim_link(binary: Path, log: Path, timeout: float) -> None:
    run(["ldd", str(binary)], log, timeout)
    links = log.read_text()
    runtime_line = next((line for line in links.splitlines() if "libruntime_camodel" in line), "")
    if f"tools/simulator/{SOC}/" not in runtime_line or "not found" in links:
        raise ValueError("could not prove launcher resolves the software camodel runtime")
    for line in links.splitlines():
        if "libruntime.so" in line and f"tools/simulator/{SOC}/" not in line and "/stub/" not in line:
            raise ValueError(f"non-simulator device runtime: {line.strip()}")


def symbol_body(assembly: str, name: str) -> str:
    symbols = list(SYMBOL.finditer(assembly))
    bodies = {
        current.group(1): assembly[current.end() : other.start() if other else len(assembly)]
        for current, other in zip(symbols, [*symbols[1:], None])
    }
    # BiSheng can give a device entry local binding in split audit objects.
    # Select its complete symbol so a similarly named route cannot pass the gate.
    entries = [key for key in (name, name + "$local") if key in bodies]
    if len(entries) > 1:
        raise ValueError(f"disassembly has ambiguous device entry {name}")
    if not entries:
        raise ValueError(f"disassembly is missing device entry {name}")
    fragments = []
    todo = entries
    visited = set()
    while todo:
        symbol = todo.pop()
        if symbol in visited or symbol not in bodies:
            continue
        visited.add(symbol)
        body = bodies[symbol]
        if "<not available>" in body:
            raise ValueError(
                f"objdump did not decode instructions in {symbol}; a mnemonic audit is unavailable"
            )
        fragments.append(body)
        # BiSheng may outline Vector Functions. Look through both disassembled
        # branch targets and relocations in split, unlinked device objects.
        todo.extend(re.findall(r"<([^+>]+)(?:\+[^>]+)?>", body))
        todo.extend(re.findall(r"\bR_\w+\s+(\S+)", body))
    return "\n".join(fragments)


def audit(build: Path, cols: int, dma: str, vec: str, cube: str) -> dict:
    # The audit objects are compiled from the exact launcher source, once for
    # each core target. Retain raw disassembly for manual instruction review.
    objects = {core: (build / f"{core}.asm").read_text() for core in ("vec", "cube")}
    result = {}
    for protocol, route in itertools.product(PROTOCOLS, legal(cols)):
        entry = f"{protocol}_{route}"
        v = symbol_body(objects["vec"], entry)
        c = symbol_body(objects["cube"], entry)
        counts = {
            name: len(re.findall(pattern, body, re.IGNORECASE))
            for name, body, pattern in (
                ("handoff_on_vec", v, dma),
                ("handoff_on_cube", c, dma),
                ("repack_on_vec", v, vec),
                ("repack_on_cube", c, vec),
                ("matmul_on_vec", v, cube),
                ("matmul_on_cube", c, cube),
            )
        }
        passed = (
            counts["handoff_on_vec"] > 0
            and counts["handoff_on_cube"] == 0
            and (counts["repack_on_vec"] > 0) == (route != "direct")
            and counts["repack_on_cube"] == counts["matmul_on_vec"] == 0
            and counts["matmul_on_cube"] > 0
        )
        result[entry] = {"passed": passed, **counts}
    return result


class Campaign:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out = args.out.resolve()
        self.started = time.monotonic()
        self.measure_seconds = (args.budget_minutes - args.package_minutes) * 60
        self.deadline = self.started + self.measure_seconds
        self.builds: dict[tuple, Path | None] = {}
        self.audits: dict[tuple, dict] = {}
        self.gated: dict[tuple, bool] = {}
        self.records: list[dict] = []
        self.stages: dict[str, str] = {}

    def remaining(self, limit: float) -> float:
        return max(0.0, min(limit, self.deadline - time.monotonic()))

    def limit_stage(self, fraction: float) -> None:
        self.deadline = self.started + self.measure_seconds * fraction

    def preflight(self) -> None:
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out / "evidence").mkdir()
        write_json(self.out / "plan.json", plan(self.args.warm, self.args.samples))
        asc = Path(os.environ.get("ASCEND_HOME_PATH", ""))
        isa_pin = (REPO / "runtime/pto_isa.pin").read_text().strip()
        isa_sha = subprocess.check_output(
            ["git", "-C", str(self.args.pto_isa), "rev-parse", "HEAD"], text=True
        ).strip()
        run(
            ["git", "-C", str(self.args.pto_isa), "diff", "--quiet", "HEAD", "--", "include", "pkg_inc"],
            self.out / "evidence/isa-clean.log",
            self.remaining(30),
        )
        camodel = asc / "tools" / "simulator" / SOC
        objdump = self.args.objdump or str(asc / "tools/bisheng_compiler/bin/llvm-objdump")
        self.objdump = shutil.which(objdump)
        self.bisheng = shutil.which("bisheng")
        env = os.environ.get("LD_LIBRARY_PATH", "").split(":")
        if (
            isa_sha != isa_pin
            or not self.bisheng
            or not self.objdump
            or not shutil.which("cmake")
            or os.environ.get("CAMODEL_SOC_VERSION") != SOC
            or not (camodel / "camodel").is_dir()
            or str(camodel / "camodel") not in env
            or str(asc / "runtime/lib64/stub") not in env
        ):
            raise RuntimeError("need pinned PTO-ISA, BiSheng, llvm-objdump, cmake, and sourced sim_env.sh")
        head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        write_json(
            self.out / "evidence/pins.json",
            {
                "pypto_commit": head,
                "pto_isa_commit": isa_sha,
                "cann": str(asc.resolve()),
                "soc": SOC,
                "fixture_sha256": {p.name: sha(p) for p in KIT.iterdir() if p.is_file()},
                "instruction_patterns": {name: getattr(self.args, name) for name in ("dma", "vec", "cube")},
                "workers": self.args.workers,
                "budget_minutes": self.args.budget_minutes,
                "reserved_package_minutes": self.args.package_minutes,
                "warm": self.args.warm,
                "samples": self.args.samples,
                "control_processes_per_arm": NPROC,
            },
        )
        for name, command in (("bisheng", self.bisheng), ("objdump", self.objdump)):
            run([command, "--version"], self.out / f"evidence/{name}.log", self.remaining(30))

    def build(self, geometry: tuple) -> Path | None:
        if geometry in self.builds:
            return self.builds[geometry]
        rows, cols, dtype = geometry
        build = self.out / f"build/{rows}x{cols}-{dtype}"
        evidence = self.out / f"evidence/{build.name}"
        evidence.mkdir()
        self.builds[geometry] = None
        try:
            run(
                [
                    "cmake",
                    "-S",
                    str(KIT),
                    "-B",
                    str(build),
                    "-DCMAKE_BUILD_TYPE=Release",
                    f"-DCMAKE_CXX_COMPILER={self.bisheng}",
                    f"-DPTOISA={self.args.pto_isa}",
                    f"-DOBJDUMP={self.objdump}",
                    f"-DROWS={rows}",
                    f"-DCOLS={cols}",
                    f"-DBF16={int(dtype == 'bf16')}",
                ],
                evidence / "configure.log",
                self.remaining(90),
            )
            run(
                ["cmake", "--build", str(build), "--parallel", str(self.args.workers)],
                evidence / "build.log",
                self.remaining(420),
            )
            asm = {}
            for core in ("vec", "cube"):
                asm[core] = shutil.copyfile(build / f"{core}.asm", evidence / f"{core}.asm")
            verify_sim_link(build / "v2m", evidence / "link.log", self.remaining(30))
            assembly = audit(build, cols, self.args.dma, self.args.vec, self.args.cube)
            self.audits[geometry] = assembly
            write_json(evidence / "audit.json", assembly)
            write_json(
                evidence / "binary_sha256.json",
                {path.name: sha(path) for path in (build / "v2m", build / "libv2m_mixed.so", *asm.values())},
            )
            self.builds[geometry] = build
        except (RuntimeError, OSError, ValueError) as error:
            write_json(evidence / "failure.json", {"status": "unverified", "reason": str(error)})
        return self.builds[geometry]

    def launch(
        self,
        phase: str,
        case: tuple,
        label: str,
        mode: str,
        batch: int,
        order: int,
        *,
        verify: bool = False,
        corrupt_golden: bool = False,
    ) -> dict:
        rows, cols, dtype, fanout, protocol = case
        route = label.removesuffix("_control")
        geometry = rows, cols, dtype
        identifier = f"{rows}x{cols}-{dtype}-f{fanout}-{protocol}-{label}-{mode}-b{batch}"
        base = self.out / phase / identifier
        base.mkdir(parents=True)
        seed = int.from_bytes(hashlib.sha256(f"{phase}/{case}/{batch}".encode()).digest()[:8], "little")
        rec: dict = dict(
            rows=rows,
            cols=cols,
            dtype=dtype,
            fanout=fanout,
            protocol=protocol,
            route=route,
            mode=mode,
            label=label,
            phase=phase,
            batch=batch,
            order=order,
            verify=verify,
            seed=seed,
            status="unverified",
            receipt=str((base / "receipt.json").relative_to(self.out)),
        )
        try:
            build = self.build(geometry)
            if build is None:
                raise ValueError("build or simulator-link gate failed")
            if not self.audits[geometry][f"{protocol}_{route}"]["passed"]:
                raise ValueError("instruction/core gate failed")
            if not verify and not self.gated.get((*geometry, protocol, route)):
                raise ValueError("independent exact correctness gate failed or was not run")
            buffers = make_buffers(rows, cols, dtype, route, fanout, mode, verify, seed)
            if corrupt_golden:
                expected = buffers["out_expected"]
                buffers["out_expected"] = bytes([expected[0] ^ 1]) + expected[1:]
            write_buffers(base / "buffers", buffers)
            rec["buffers_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in buffers.items()}
            (base / "log/ub_log").mkdir(parents=True)
            (base / "camodel_log").mkdir()
            launches = 1 if verify else self.args.warm + self.args.samples
            args = [
                str(base / "buffers"),
                launches,
                ROUTES.index(route),
                int(protocol == "fifo"),
                fanout,
                MODES.index(mode),
                int(verify),
            ]
            env = {**os.environ, "CAMODEL_LOG_PATH": str(base / "camodel_log")}
            log = base / "launcher.log"
            rec["launcher_log"] = str(log.relative_to(self.out))
            try:
                run([str(build / "v2m"), *map(str, args)], log, self.remaining(210), cwd=base, env=env)
            except RuntimeError:
                expected_mismatch = "Cube output mismatch at payload-relative byte 0 expected 1 got 0"
                if not corrupt_golden or expected_mismatch not in log.read_text():
                    raise
                rec["status"] = "expected_failure"
            if corrupt_golden:
                if rec["status"] != "expected_failure":
                    raise ValueError("corrupted golden did not fail at expected byte")
                write_json(base / "receipt.json", rec)
                self.records.append(rec)
                return rec
            check_launch(log.read_text(), launches, mode, fanout, verify)
            dumps = sorted((base / "log_ca").glob("*task.dump"))
            if len(dumps) != 1:
                raise ValueError(f"expected one task dump in log_ca, found {len(dumps)}")
            cy = parse_cycles(dumps[0].read_text(), launches)
            rec.update(
                status="verified" if verify else "measured",
                cold=cy[0],
                cycles=cy,
                task_dump=str(dumps[0].relative_to(self.out)),
            )
            if mode in {"full", "transfer", "wrap"}:
                rec["transfers_per_task"] = fanout
                rec["exact_cube_destinations_per_checked_task"] = fanout
                rec["exact_physical_destinations_per_checked_task"] = fanout if verify else 0
            if not verify:
                rec["steady"] = cy[self.args.warm :]
                rec["steady_median"] = median(rec["steady"])
        except (RuntimeError, OSError, ValueError) as error:
            rec["reason"] = str(error)
        write_json(base / "receipt.json", rec)
        self.records.append(rec)
        if rec["status"] == "unverified":
            print(f"{phase}/{identifier}: {rec['reason']}", flush=True)
        return rec

    def gate(self, phase: str, table: list[tuple]) -> bool:
        unique_cases = sorted({(rows, cols, dtype, 4, protocol) for rows, cols, dtype, _, protocol in table})
        verified = bool(unique_cases)
        for case in unique_cases:
            if not self.remaining(1):
                return False
            rows, cols, dtype, _, protocol = case
            for n, route in enumerate(legal(cols)):
                ok = self.launch(phase, case, route, "full", 0, n, verify=True)["status"] == "verified"
                self.gated[rows, cols, dtype, protocol, route] = ok
                verified &= ok
        return verified

    def negative_oracle(self) -> None:
        case = 16, 16, "bf16", 1, "explicit"
        if self.remaining(1):
            rec = self.launch("negative", case, "direct", "full", 0, 0, verify=True, corrupt_golden=True)
            self.stages["negative_oracle"] = rec["status"]

    def fifo_wrap(self) -> None:
        if self.remaining(1):
            case = 16, 16, "bf16", 6, "fifo"
            rec = self.launch("fifo_wrap", case, "plain", "wrap", 0, 0, verify=True)
            self.stages["fifo_wrap"] = rec["status"]

    def timed(self, phase: str, table: list[tuple], modes: tuple[str, ...]) -> None:
        for n, case in enumerate(table):
            if not self.remaining(1):
                return
            routes = [*legal(case[1]), "plain_control"]
            rotation = n % len(routes)
            order = routes[rotation:] + routes[:rotation]
            for mode in modes:
                for batch, labels in enumerate((order, order[::-1])):
                    for position, label in enumerate(labels):
                        if not self.remaining(1):
                            return
                        self.launch(phase, case, label, mode, batch, position)

    def repack_components(self, shapes: tuple, phase: str) -> list[dict]:
        phases = list(itertools.product(shapes, DTYPES))
        for i, ((rows, cols), dtype) in enumerate(phases):
            if not self.remaining(1):
                break
            case = rows, cols, dtype, 1, "explicit"
            jobs = list(itertools.product(ROUTES[1:], ("repack", "baseline")))
            if i % 2:
                jobs.reverse()
            for batch, order in enumerate((jobs, jobs[::-1])):
                for position, (route, mode) in enumerate(order):
                    if not self.remaining(1):
                        break
                    self.launch(phase, case, route, mode, batch, position)
        grouped = defaultdict(list)
        for rec in self.records:
            if rec["phase"] == phase and rec["status"] == "measured":
                grouped[(*case_key(rec), rec["route"], rec["mode"])].append(rec["steady_median"])
        result = []
        for rows, cols, dtype, fanout, protocol, route, mode in sorted(grouped):
            if mode == "baseline":
                continue
            key = rows, cols, dtype, fanout, protocol, route
            repack, baseline = (grouped[(*key, arm)] for arm in ("repack", "baseline"))
            if len(repack) == len(baseline) == NPROC:
                result.append(
                    dict(
                        rows=rows,
                        cols=cols,
                        dtype=dtype,
                        route=route,
                        repack_median=median(repack),
                        baseline_median=median(baseline),
                        paired_deltas=[a - b for a, b in zip(repack, baseline)],
                    )
                )
        return result

    def report(self) -> None:
        lines = "\n".join(json.dumps(record, sort_keys=True) for record in self.records)
        (self.out / "ledger.jsonl").write_text(lines + "\n")
        write_json(
            self.out / "status.json",
            {
                "elapsed_minutes_before_packaging": (time.monotonic() - self.started) / 60,
                "statuses": dict(Counter(record["status"] for record in self.records)),
                "stages": self.stages,
                "physical_devices_used": 0,
            },
        )

    def receipt_evidence(self) -> tuple[dict[str, Path], dict[str, Path], dict[str, str]]:
        essential = {}
        optional = {}
        missing = {}
        root = self.out.name
        for record in self.records:
            for field in ("receipt", "launcher_log", "task_dump"):
                if relative := record.get(field):
                    name = f"{root}/{relative}"
                    path = self.out / relative
                    if not path.is_file():
                        missing[name] = f"missing {field} referenced by a ledger entry"
                    elif field == "receipt":
                        essential[name] = path
                    else:
                        optional[name] = path
        return essential, optional, missing

    def package(self) -> None:
        archive = self.out.with_name(self.out.name + ".tar.gz")
        root = self.out.name
        essential = {
            f"{root}/{name}": self.out / name for name in ("status.json", "ledger.jsonl", "plan.json")
        }
        for path in sorted(self.out.glob("*.json")):
            essential.setdefault(f"{root}/{path.name}", path)
        for path in sorted((self.out / "evidence").rglob("*.json")):
            essential[f"{root}/{path.relative_to(self.out).as_posix()}"] = path
        receipts, optional, missing = self.receipt_evidence()
        essential.update(receipts)
        for path in sorted(KIT.iterdir()):
            if path.is_file():
                essential[f"{root}/fixture/{path.name}"] = path
        handoff = REPO / "docs/en/dev/codegen/a5-vec-to-mat-calibration.md"
        if handoff.is_file():
            essential[f"{root}/handoff.md"] = handoff
        for directory in sorted(self.out.iterdir()):
            if directory.name not in {"build", "evidence"} and directory.is_dir():
                for pattern in ("*/launcher.log", "*/receipt.json", "*/log_ca/*task.dump"):
                    for path in sorted(directory.glob(pattern)):
                        name = f"{root}/{path.relative_to(self.out).as_posix()}"
                        if name not in essential:
                            optional.setdefault(name, path)
        for path in sorted((self.out / "evidence").rglob("*")):
            name = f"{root}/{path.relative_to(self.out).as_posix()}"
            if path.is_file() and name not in essential:
                optional[name] = path
        if self.remaining(1) == 0:
            print("Measurement deadline reached; packaging only.", flush=True)
        # Leave time for clean reread and publication after optional collection.
        verify_seconds = min(self.args.package_minutes * 15, 120)
        cutoff = self.started + self.args.budget_minutes * 60 - verify_seconds
        manifest = write_archive(archive, root, essential, optional, missing, cutoff)
        checksum = archive.with_suffix(".gz.sha256").read_text().split()[0]
        print(f"{archive}\nSHA256 {checksum}", flush=True)
        if manifest["omitted"]:
            count = len(manifest["omitted"])
            print(f"Partial evidence archive. See archive_manifest.json for {count} omissions.")

    def execute(self) -> None:
        self.preflight()
        train = cases(TRAIN, (1, 4))
        holdout = cases(HOLDOUT, (1, 2, 4))
        if self.args.gate_only:
            ordinary_ok = self.gate("gate", [row for row in train if row[:2] in {(16, 16), (32, 128)}])
            self.negative_oracle()
            self.fifo_wrap()
            if (
                not ordinary_ok
                or self.stages.get("negative_oracle") != "expected_failure"
                or self.stages.get("fifo_wrap") != "verified"
            ):
                raise RuntimeError(
                    "Gate incomplete: every route, the corruption oracle and FIFO wrap must pass"
                )
            self.stages["gate"] = "verified"
            return
        # Reserve time for testing frozen predictions, fresh confirmation, and
        # components even if a training case stalls. Unused time carries over.
        self.limit_stage(0.55)
        self.gate("gate_train", train)
        self.negative_oracle()
        self.fifo_wrap()
        training_repack = self.repack_components(TRAIN, "repack_train")
        self.timed("transfer_train", train, ("transfer",))
        transfer_train_rows = [row for row in self.records if row["phase"] == "transfer_train"]
        training_transfer = assess(transfer_train_rows, "transfer", NPROC)
        self.timed("train", train, ("full",))
        train_rows = [row for row in self.records if row["phase"] == "train"]
        ranked = assess(train_rows, "full", NPROC)
        self.stages["train"] = f"{len(ranked)}/{len(train)} fully measured route groups"
        write_json(self.out / "training_rank.json", ranked)
        write_json(self.out / "repack_training.json", training_repack)
        write_json(self.out / "transfer_training.json", training_transfer)
        frozen = freeze(training_repack, training_transfer, ranked + training_transfer, holdout)
        frozen["training_sha256"] = {
            name: sha(self.out / name)
            for name in ("training_rank.json", "repack_training.json", "transfer_training.json")
        }
        frozen["all_holdouts"] = holdout
        write_json(self.out / "frozen_predictions.json", frozen, exclusive=True)
        digest = sha(self.out / "frozen_predictions.json")
        self.stages["frozen"] = f"{len(frozen['predictions'])}/{len(holdout)} predicted route groups"
        self.limit_stage(0.78)
        self.gate("gate_holdout", holdout)
        self.timed("holdout", holdout, ("full",))
        observed_holdout = []
        for phase in ("holdout", "confirm"):
            table = [row for row in self.records if row["phase"] == phase]
            if phase == "confirm":
                self.limit_stage(0.95)
                # Reconfirm all complete first-pass holdout groups with a fresh
                # output directory, process, seed and opposite case order.
                confirmed = {
                    case_key(row)
                    for row in assess(
                        [rec for rec in self.records if rec["phase"] == "holdout"], "full", NPROC
                    )
                }
                self.timed(phase, [case for case in reversed(holdout) if case in confirmed], ("full",))
                table = [row for row in self.records if row["phase"] == phase]
            if sha(self.out / "frozen_predictions.json") != digest:
                raise RuntimeError("holdout predictions changed after freeze")
            rows = assess(table, "full", NPROC)
            self.stages[phase] = f"{len(rows)}/{len(holdout)} fully measured route groups"
            if phase == "holdout":
                observed_holdout = rows
            write_json(
                self.out / f"{phase}_rank.json",
                {"observed": rows, "scores": score(frozen, rows), "frozen_predictions_sha256": digest},
            )
        # Fresh confirmation must agree with the first holdout observation.
        confirmations = {case_key(row): row for row in rows}
        write_json(
            self.out / "confirmed_winners.json",
            [
                {
                    **row,
                    "confirmed": len(row["winners"]) == 1
                    and confirmations.get(case_key(row), {}).get("winners") == row["winners"],
                }
                for row in observed_holdout
            ],
        )
        self.limit_stage(1)
        write_json(self.out / "repack_holdout.json", self.repack_components(HOLDOUT, "repack_holdout"))
        self.timed("transfer_holdout", holdout, ("transfer",))
        transfer = assess(
            [row for row in self.records if row["phase"] == "transfer_holdout"], "transfer", NPROC
        )
        self.stages["transfer"] = (
            f"{len(training_transfer)}/{len(train)} training and "
            f"{len(transfer)}/{len(holdout)} holdout groups"
        )
        write_json(self.out / "transfer_holdout.json", transfer)
        write_json(self.out / "transfer_holdout_contrasts.json", transfer_contrasts(transfer))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--verify-archive", type=Path)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pto-isa", type=Path)
    parser.add_argument("--objdump")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-minutes", type=float, default=240)
    parser.add_argument("--package-minutes", type=float, default=30)
    parser.add_argument("--warm", type=int, default=2)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument(
        "--dma", default=r"\b(?:copy_ubuf_to_cbuf|mov[._](?:ub|ubuf)[._]to[._](?:cbuf|cb|l1|l1buf))\b"
    )
    parser.add_argument("--vec", default=r"\b(?:vlds|vsstb|vldas|vstus)\b")
    parser.add_argument("--cube", default=r"\b(?:mad(?:[._]\w+)?|mmad|matmul)\b")
    args = parser.parse_args()
    if args.verify_archive:
        sidecar = args.verify_archive.with_suffix(".gz.sha256")
        if sidecar.is_file():
            checksum = sidecar.read_text().split()
            if not checksum or checksum[0] != sha(args.verify_archive):
                raise ValueError(f"archive SHA-256 does not match {sidecar}")
        manifest = verify_archive(args.verify_archive)
        print(
            f"{manifest['state']} evidence inventory: "
            f"{len(manifest['included'])} verified, {len(manifest['omitted'])} omitted"
        )
        return 0
    if args.plan:
        print(json.dumps(plan(args.warm, args.samples), indent=2))
        return 0
    if (
        args.out is None
        or args.pto_isa is None
        or not 0 < args.package_minutes < args.budget_minutes <= 240
        or min(args.warm, args.samples, args.workers) < 1
    ):
        parser.error(
            "supply a fresh --out, --pto-isa, positive workers/warm/samples and a budget within 240 minutes"
        )
    args.pto_isa = args.pto_isa.resolve()
    campaign = Campaign(args)
    if campaign.out.exists() or campaign.out.with_name(campaign.out.name + ".tar.gz").exists():
        parser.error("output directory and archive must be fresh")
    try:
        campaign.execute()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        campaign.stages["fatal"] = str(error)
    if campaign.out.is_dir():
        campaign.report()
        campaign.package()
    if "fatal" in campaign.stages:
        print(campaign.stages["fatal"], flush=True)
    return int(
        "fatal" in campaign.stages or not any(rec["status"] != "unverified" for rec in campaign.records)
    )


if __name__ == "__main__":
    raise SystemExit(main())
