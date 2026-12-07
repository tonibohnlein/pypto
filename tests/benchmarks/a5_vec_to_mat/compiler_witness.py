# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run PyPTO-generated explicit or mixed Vec-to-Mat witnesses on the A5 camodel."""

import argparse
import importlib
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

from oracle import make_buffers, words, write_buffers
from sweep import KIT, REPO, SOC, check_launch, parse_cycles, run, sha, verify_sim_link, write_json

ROWS = COLS = 16
ROUTE_OPTION = {"direct": "direct", "plain": "plain", "padded": "row-plus-one"}
DEVICE_FUNCTION = re.compile(r"AICORE\s+(?:inline\s+)?void\s+(\w+_(aic|aiv))\s*\(([^)]*)\)\s*\{")


def emit(
    output: Path,
    *,
    rows: int = ROWS,
    cols: int = COLS,
    dtype: str = "bf16",
    solver: Path | None = None,
    forced: str | None = None,
    protocol: str = "mixed-fifo",
) -> None:
    # Only the candidate-compilation subprocess needs the PyPTO extension.
    pl = importlib.import_module("pypto.language")
    run_config = importlib.import_module("pypto.runtime").RunConfig
    elem = pl.BF16 if dtype == "bf16" else pl.FP16
    if protocol == "aiv-insert":
        if solver is None or forced is None:
            raise ValueError("explicit witnesses need --solver and --force-route")
        token = dtype.upper()
        layout = "blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512"
        tile_type = (
            f'pl.Tile[[{rows}, {cols}], pl.{token}, pl.MemRef("calib_l1", slots=2)[1], '
            f"pl.Mem.Mat, pl.TileView({layout})]"
        )
        program = pl.parse_program(
            f"""
@pl.program
class Probe:
    @pl.function(type=pl.FunctionType.AIV)
    def explicit_insert(self, input: pl.Tensor[[{rows}, {cols}], pl.{token}]):
        src = pl.tile.load(input, [0, 0], [{rows}, {cols}], target_memory=pl.Mem.Vec)
        dst: {tile_type} = pl.tile.create([{rows}, {cols}], dtype=pl.{token}, target_memory=pl.Mem.Mat)
        inserted: {tile_type} = pl.tile.assemble(dst, src, [0, 0])
"""
        )
        force_and_emit(program, output, solver, forced, protocol, cols)
        return

    @pl.jit.incore
    def handoff(
        source: pl.Tensor[[rows, cols], elem],  # pyright: ignore[reportInvalidTypeForm]
        rhs: pl.Tensor[[cols, cols], elem],  # pyright: ignore[reportInvalidTypeForm]
        out: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],  # pyright: ignore[reportInvalidTypeForm]
    ):
        left = pl.tile.load(source, [0, 0], [rows, cols], target_memory=pl.Mem.Vec)
        # A real Vec op forces the AIV side before the Mat FIFO handoff.
        left = pl.tile.adds(left, 0.0)
        shared = pl.tile.move(left, target_memory=pl.Mem.Mat)
        right = pl.tile.load(rhs, [0, 0], [cols, cols], target_memory=pl.Mem.Mat)
        result = pl.tile.matmul(shared, right)
        return pl.tile.store(result, [0, 0], out)

    @pl.jit(auto_scope=False)
    def entry(
        source: pl.Tensor[[rows, cols], elem],  # pyright: ignore[reportInvalidTypeForm]
        rhs: pl.Tensor[[cols, cols], elem],  # pyright: ignore[reportInvalidTypeForm]
        out: pl.Out[pl.Tensor[[rows, cols], pl.FP32]],  # pyright: ignore[reportInvalidTypeForm]
    ):
        return handoff(source, rhs, out)

    if forced is None:
        entry.compile(
            config=run_config(
                platform="a5",
                strategy=importlib.import_module("pypto.ir").OptimizationStrategy.AutoLayout,
                codegen_only=True,
                save_kernels=True,
                save_kernels_dir=str(output),
            )
        )
        return
    if solver is None:
        raise ValueError("forced witnesses require the solver benchmark executable")
    force_and_emit(entry.specialize(), output, solver, forced, protocol, cols)


def force_and_emit(program, output: Path, solver: Path, route: str, protocol: str, cols: int) -> None:
    backend = importlib.import_module("pypto.backend")
    ir = importlib.import_module("pypto.ir")
    core = importlib.import_module("pypto.pypto_core")
    passes = core.passes
    core_ir = core.ir
    pto_backend = importlib.import_module("pypto.backend.pto_backend")
    roundtrip = importlib.import_module("pypto.ir.instruments").make_roundtrip_instrument()
    target = backend.BackendType.Ascend950
    backend.set_backend_type(target)

    with passes.PassContext([roundtrip], _backend=backend.get_backend_instance(target)):
        # Split the actual production pipeline at the native AutoLayout pass.
        prefix, suffix = passes.PassPipeline(), passes.PassPipeline()
        boundary = False
        for step in ir.PassManager.get_strategy(ir.OptimizationStrategy.AutoLayout).passes:
            if step.get_name() == "AutoLayout":
                boundary = True
            elif boundary:
                suffix.add_pass(step)
            else:
                prefix.add_pass(step)
        if not boundary:
            raise ValueError("AutoLayout boundary was not found in the selected pipeline")

        output.mkdir(parents=True)
        before = output / "before_auto_layout.msgpack"
        after = output / "after_auto_layout.msgpack"
        before.write_bytes(core_ir.serialize(prefix.run(program)))
        command = [str(solver), "force-vec-to-mat", str(before), str(after), protocol, ROUTE_OPTION[route]]
        result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
        force_log = result.stdout + result.stderr
        (output / "force.log").write_text("$ " + shlex.join(command) + "\n" + force_log)
        if route == "direct" and cols != 16:
            if (
                result.returncode != 2
                or "Forced Vec-to-Mat layout is unavailable" not in force_log
                or after.exists()
            ):
                raise ValueError("one-panel route was not rejected before wide-parent writeback")
            write_json(output / "expected_rejection.json", {"rc": result.returncode, "route": route})
            return
        result.check_returncode()
        lowered = suffix.run(core_ir.deserialize(after.read_bytes()))
        files = pto_backend.generate(lowered, str(output))
        for name, text in files.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)


def inspect_pto(text: str, rows: int = ROWS, cols: int = COLS, dtype: str = "bf16") -> str:
    push = [line for line in text.splitlines() if "pto.tpush_to_aic(" in line]
    pop = [line for line in text.splitlines() if "pto.tpop_from_aiv" in line]
    skip = f"expected one unsplit {dtype} {rows}x{cols} Vec-to-Mat FIFO push/pop in one module"
    pto_dtype = "bf16" if dtype == "bf16" else "f16"
    if len(push) != 1 or len(pop) != 1:
        raise ValueError(skip)
    for line, space in ((push[0], "vec"), (pop[0], "mat")):
        if not all(
            token in line
            for token in (f"loc={space}", f"dtype={pto_dtype}", f"rows={rows}", f"cols={cols}", "split = 0")
        ):
            raise ValueError(skip)
    if "blayout=col_major, slayout=row_major" not in pop[0] or "pto.tfree_from_aiv" not in text:
        raise ValueError("generated consumer did not pop Mat NZ and release its FIFO tile")
    if "blayout=row_major, slayout=none_box" in push[0]:
        return "direct"
    if "blayout=col_major, slayout=row_major" in push[0]:
        return "padded" if "compact=2" in push[0] else "plain"
    raise ValueError("unsupported emitted Vec layout")


def stage(artifact: Path, work: Path, rows: int = ROWS, cols: int = COLS, dtype: str = "bf16") -> dict:
    # Match a PTO module and the corresponding untouched mixed TU. Both final
    # core files can contain both halves; one copy suffices before kernel_entry.
    element = "bfloat16_t" if dtype == "bf16" else "half"
    for pto in sorted(artifact.rglob("*.pto")):
        if "pto.tpush_to_aic(" not in pto.read_text():
            continue
        text = pto.read_text()
        route = inspect_pto(text, rows, cols, dtype)
        for cpp in sorted(artifact.rglob("*.cpp")):
            source = cpp.read_text()
            source = source.split("// --- Kernel entry point ---", 1)[0]
            definitions = DEVICE_FUNCTION.findall(source)
            if len(definitions) != 2 or {core for _, core, _ in definitions} != {"aic", "aiv"}:
                continue
            names = {}
            for name, core, parameters in definitions:
                arguments = parameters.split(",")
                if len(arguments) != 3:
                    raise ValueError(f"generated {core} witness ABI does not have three operands")
                for argument, kind in zip(arguments, (element, element, "float")):
                    if re.search(rf"\b{kind}\s*\*", argument) is None:
                        raise ValueError(f"unexpected {core} witness ABI parameter {argument.strip()}")
                if f"func.func @{name}(" not in text:
                    break
                names[core] = name
            if not {"aic", "aiv"}.issubset(names):
                continue
            if not all(re.search(rf"\b{op}\s*[<(]", source) for op in ("TPUSH", "TPOP", "TFREE", "TMATMUL")):
                raise ValueError("generated C++ lacks the native FIFO or Cube instructions")
            (work / "generated_probe.inc").write_text(source)
            (work / "generated_names.inc").write_text(
                f"#define WITNESS_AIC {names['aic']}\n#define WITNESS_AIV {names['aiv']}\n"
            )
            return {
                "route": route,
                "pto": str(pto),
                "cpp": str(cpp),
                "pto_sha256": sha(pto),
                "cpp_sha256": sha(cpp),
            }
    raise ValueError("no matching three-pointer split C++ witness in PyPTO output")


def stage_explicit(artifact: Path, work: Path, rows: int, cols: int, dtype: str) -> dict:
    pto = artifact / "ptoas/explicit_insert.pto"
    cpp = artifact / "ptoas/explicit_insert.cpp"
    text = pto.read_text()
    cpp_source = cpp.read_text().split("// --- Kernel entry point ---", 1)[0]
    inserts = [line for line in text.splitlines() if "pto.tinsert " in line]
    if len(inserts) != 1 or "pto.kernel_kind<vector>" not in text:
        raise ValueError("expected one generated explicit Vec-to-Mat insert on AIV")
    src, dst = inserts[0].split("outs(", 1)
    token = "bf16" if dtype == "bf16" else "f16"
    for descriptor, space in ((src, "vec"), (dst, "mat")):
        if not all(
            term in descriptor for term in (f"loc={space}", f"dtype={token}", f"rows={rows}", f"cols={cols}")
        ):
            raise ValueError("generated explicit insert descriptors do not match the fixture")
    if "blayout=col_major, slayout=row_major" not in dst or "TINSERT(" not in cpp_source:
        raise ValueError("generated explicit insert did not target Mat NZ")
    target = re.search(r"(%\w+)\s*:", dst)
    alloc = (
        re.search(rf"{re.escape(target[1])} = pto.alloc_tile.*?addr\s*=\s*(%\w+)", text) if target else None
    )
    address = re.search(rf"{re.escape(alloc[1])} = arith.constant (\d+) : i64", text) if alloc else None
    if not address or int(address[1]) < 512 or int(address[1]) % 512:
        raise ValueError("generated destination lacks an aligned physical address with room for L1 guards")
    route = "direct"
    if "blayout=col_major, slayout=row_major" in src:
        route = "padded" if "compact=2" in src else "plain"
        if "TMOV(" not in cpp_source:
            raise ValueError("generated explicit repack is missing")
    elif "blayout=row_major, slayout=none_box" not in src:
        raise ValueError("unexpected explicit producer layout")
    element = "bfloat16_t" if dtype == "bf16" else "half"
    if not re.search(rf"AICORE\s+void\s+explicit_insert\s*\(__gm__\s+{element}\s*\*[^,()]*\)", cpp_source):
        raise ValueError("generated explicit witness has an unexpected ABI")
    (work / "generated_probe.inc").write_text(cpp_source)
    (work / "generated_names.inc").write_text("#define WITNESS_AIV explicit_insert\n")
    return {
        "route": route,
        "pto": str(pto),
        "cpp": str(cpp),
        "pto_sha256": sha(pto),
        "cpp_sha256": sha(cpp),
        "mat_address": int(address[1]),
    }


def outputs(
    rows: int = ROWS, cols: int = COLS, dtype: str = "bf16", verify: bool = False
) -> dict[str, bytes]:
    # A cyclic column permutation is exact, and catches transposed Mat order
    # or swapping the two BF16 ABI operands. Identity would miss the latter.
    data = make_buffers(rows, cols, dtype, "plain", 1, "full", verify, 0xA5)
    one = 0x3F80 if dtype == "bf16" else 0x3C00
    data["identity"] = words(
        [one if row == (col + 3) % cols else 0 for row in range(cols) for col in range(cols)]
    )
    source_floats = struct.unpack(f"<{rows * cols}f", data["out_expected"])
    data["out_expected"] = struct.pack(
        f"<{rows * cols}f",
        *(source_floats[row * cols + (col + 3) % cols] for row in range(rows) for col in range(cols)),
    )
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pto-isa", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-minutes", type=int, default=30)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--cols", type=int, default=COLS)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="bf16")
    parser.add_argument("--solver", type=Path)
    parser.add_argument("--force-route", choices=ROUTE_OPTION)
    parser.add_argument("--protocol", choices=("aiv-insert", "mixed-fifo"), default="mixed-fifo")
    parser.add_argument("--emit-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.out.resolve()
    if (
        min(args.rows, args.cols) < 16
        or max(args.rows, args.cols) > 128
        or args.rows % 16
        or args.cols % 16
        or args.rows * args.cols > 8192
    ):
        parser.error("witness shapes must be whole panels between 16 and 128")
    if args.protocol == "aiv-insert" and args.force_route is None:
        parser.error("explicit generated witnesses require --force-route")
    if args.force_route is not None and args.solver is None:
        parser.error("--force-route needs --solver")
    if args.emit_only:
        emit(
            output,
            rows=args.rows,
            cols=args.cols,
            dtype=args.dtype,
            solver=args.solver,
            forced=args.force_route,
            protocol=args.protocol,
        )
        return 0
    if args.pto_isa is None or args.workers < 1 or not 1 <= args.budget_minutes <= 240:
        parser.error("supply --pto-isa, a positive worker count and a 1–240 minute budget")
    output.mkdir(parents=True)
    started = time.monotonic()
    deadline = started + args.budget_minutes * 60

    def left() -> float:
        return max(0, deadline - time.monotonic())

    record = {
        "status": "unverified",
        "physical_devices_used": 0,
        "simulation": SOC,
        "kind": "PyPTO-generated",
        "protocol": args.protocol,
        "force_route": args.force_route,
        "rows": args.rows,
        "cols": args.cols,
        "dtype": args.dtype,
    }
    try:
        isa = args.pto_isa.resolve()
        pin = subprocess.check_output(["git", "-C", str(isa), "rev-parse", "HEAD"], text=True).strip()
        bisheng = shutil.which("bisheng")
        if pin != (REPO / "runtime/pto_isa.pin").read_text().strip():
            raise ValueError("PTO-ISA must match the candidate runtime/pto_isa.pin")
        cam = Path(os.environ.get("ASCEND_HOME_PATH", "")) / "tools" / "simulator" / SOC / "camodel"
        if not bisheng or os.environ.get("CAMODEL_SOC_VERSION") != SOC or not cam.is_dir():
            raise ValueError("source the matching CANN environment and sim_env.sh")
        run(
            ["git", "-C", str(isa), "diff", "--quiet", "HEAD", "--", "include", "pkg_inc"],
            output / "isa-clean.log",
            left(),
        )
        cmd = [
            sys.executable,
            "-B",
            __file__,
            "--out",
            str(output / "pypto"),
            "--emit-only",
            "--rows",
            str(args.rows),
            "--cols",
            str(args.cols),
            "--dtype",
            args.dtype,
            "--protocol",
            args.protocol,
        ]
        if args.force_route:
            cmd.extend(["--solver", str(args.solver.resolve()), "--force-route", args.force_route])
        run(cmd, output / "compile_pypto.log", left())
        if (output / "pypto/expected_rejection.json").is_file():
            record.update(status="expected_rejection", pto_isa_commit=pin)
            write_json(output / "receipt.json", record)
            print(output / "receipt.json")
            return 0
        explicit = args.protocol == "aiv-insert"
        inspect = stage_explicit if explicit else stage
        record.update(inspect(output / "pypto", output, args.rows, args.cols, args.dtype))
        if args.force_route is not None and args.force_route != record["route"]:
            raise ValueError(f"forced {args.force_route} but emitted {record['route']}")
        build = output / "build"
        run(
            [
                "cmake",
                "-S",
                str(KIT),
                "-B",
                str(build),
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_CXX_COMPILER={bisheng}",
                f"-DPTOISA={isa}",
                f"-DROWS={args.rows}",
                f"-DCOLS={args.cols}",
                f"-DBF16={int(args.dtype == 'bf16')}",
                f"-DGENERATED_{'EXPLICIT_' if explicit else ''}WITNESS={output}",
                f"-DGENERATED_MAT_BASE={record.get('mat_address', 512)}",
            ],
            output / "configure.log",
            left(),
        )
        run(["cmake", "--build", str(build), "--parallel", str(args.workers)], output / "build.log", left())
        verify_sim_link(build / "v2m", output / "link.log", left())
        write_buffers(output / "buffers", outputs(args.rows, args.cols, args.dtype, explicit))
        (output / "log/ub_log").mkdir(parents=True)
        (output / "camodel_log").mkdir()
        env = {**os.environ, "CAMODEL_LOG_PATH": str(output / "camodel_log")}
        launch_log = output / "launcher.log"
        run(
            [
                str(build / "v2m"),
                str(output / "buffers"),
                "1",
                "1",
                str(int(not explicit)),
                "1",
                "0",
                str(int(explicit)),
            ],
            launch_log,
            left(),
            cwd=output,
            env=env,
        )
        check_launch(launch_log.read_text(), 1, "full", 1, explicit)
        dumps = list((output / "log_ca").glob("*task.dump"))
        if len(dumps) != 1:
            raise ValueError("generated witness requires one simulator task dump")
        record.update(
            status="verified",
            pto_isa_commit=pin,
            cycles=parse_cycles(dumps[0].read_text(), 1),
            sha256={path.name: sha(path) for path in (build / "v2m", build / "libv2m_mixed.so")},
        )
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        record["reason"] = str(error)
    record["elapsed_seconds"] = time.monotonic() - started
    write_json(output / "receipt.json", record)
    print(output / "receipt.json")
    return int(record["status"] != "verified")


if __name__ == "__main__":
    raise SystemExit(main())
