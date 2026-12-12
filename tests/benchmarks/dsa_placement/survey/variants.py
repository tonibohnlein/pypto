import hashlib
import json
import re
import runpy
import shutil
from pathlib import Path

from pypto.runtime.debug.pto_rebuild import rebuild_kernel_cpp_from_pto
from pypto.runtime.device_runner import _compile_and_assemble
from simpler.callable_identity import _chip_callable_bytes
from simpler.task_interface import ChipCallable

choices = json.loads(Path("selected.json").read_text())
manifest = {}
for family, row in choices.items():
    for arm in ["base", "move"]:
        key = f"{family}-{arm}"
        path = Path(key).resolve()
        shutil.copytree(family, path, dirs_exist_ok=True)
        if arm == "move":
            name, tile = row["kernel"], row["tile"]
            p = path / "ptoas" / f"{name}.pto"
            p.write_bytes((Path("screen") / f"{row['family']}-{name}-{tile}" / p.name).read_bytes())
            if family == "bias":
                source, count = re.subn(
                    r"(%2 = pto.alloc_tile addr = )%c3264_i64", r"\1%survey_addr", p.read_text()
                )
                assert count == 1
                p.write_text(source)
            assert rebuild_kernel_cpp_from_pto(path)
        cc, runtime, config = _compile_and_assemble(path, "a2a3", save_prebuilt=True)
        so = (
            next((path / "orchestration").glob("*.so")).read_bytes()
            if list((path / "orchestration").glob("*.so"))
            else next((path / "prebuilt").glob("orchestration.bin")).read_bytes()
        )
        if arm == "base":
            common = so
        kk = runpy.run_path(str(path / "kernel_config.py"))["KERNELS"]
        cc = ChipCallable.build(
            signature=[cc.sig(i) for i in range(cc.sig_count)],
            func_name=cc.func_name,
            binary=common,
            children=[(cc.child_func_id(i), cc.child(i)) for i in range(cc.child_count)],
        )
        data = _chip_callable_bytes(cc)
        (path / "frozen.chip").write_bytes(data)
        kernels = {}
        for i, k in enumerate(kk):
            child = cc.child(i)
            blob = _chip_callable_bytes(child)[-child.binary_size :]
            cpp = Path(k["source"]).read_text()
            kernels[k["name"]] = [
                hashlib.sha256(blob).hexdigest(),
                *[
                    len(re.findall(r"\b" + op + r"\s*\(", cpp))
                    for op in ("set_flag", "wait_flag", "pipe_barrier")
                ],
            ]
        manifest[key] = dict(
            sha256=hashlib.sha256(data).hexdigest(), kernels=kernels, runtime=runtime, config=config
        )
        print(key, kernels, flush=True)
        Path("images.json").write_text(json.dumps(manifest, indent=2))
