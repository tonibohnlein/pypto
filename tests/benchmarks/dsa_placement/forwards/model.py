import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

import golden
import torch
from golden import runner
from pypto import pypto_core
from pypto.ir.pass_manager import PassManager
from pypto.pypto_core import passes
from pypto.runtime.device_runner import _compile_and_assemble
from simpler.callable_identity import _chip_callable_bytes

torch.manual_seed(17)
assert Path(pypto_core.__file__).resolve().is_relative_to(Path(os.environ["PYPTO_DIR"]))
planner = {"stock": passes.MemoryPlanner.PYPTO, "dsa": passes.MemoryPlanner.DSA_RP}[os.environ["FORWARD_ARM"]]
normalize = runner.normalize_config


def explicit(cfg):
    value = normalize(cfg)
    assert value.platform == "a2a3", value.platform
    value.memory_planner = planner
    return value


runner.normalize_config = golden.normalize_config = explicit
original = PassManager._check_planner_consistency


def audit(self):
    original(self)
    assert passes.PassContext.current().get_memory_planner() == planner
    with open("planner.log", "a") as f:
        print(os.getpid(), str(planner), file=f)


PassManager._check_planner_consistency = audit
if os.environ.get("CORPUS_ARTIFACT"):
    import identity  # noqa: F401 - installs registration digest checks
old = golden.run


def record(*args, **kwargs):
    source_path = os.environ.get("CORPUS_ARTIFACT")
    if os.environ.get("CORPUS_PREP"):
        kwargs["compile_only"] = True
        kwargs["runtime_dir"] = None
        result = old(*args, **kwargs)
        assert result.passed, result.error
        assert Path("planner.log").is_file()

        artifact = Path(result.work_dir).resolve()
        configs = list((artifact / "next_levels").glob("*/kernel_config.py"))
        if not configs:
            configs = [artifact / "kernel_config.py"]
        signatures = {}
        for config in configs:
            cc, _, _ = _compile_and_assemble(config.parent, "a2a3", save_prebuilt=True)
            name = "chip" if config.parent == artifact else config.parent.name
            signatures[name] = hashlib.sha256(_chip_callable_bytes(cc)).hexdigest()
        Path("packets.json").write_text(json.dumps(signatures))
        Path("artifact.txt").write_text(str(artifact))
        raise SystemExit(0)
    if source_path:
        kwargs["runtime_dir"] = Path(source_path).read_text().strip()
    res = old(*args, **kwargs)
    stats = res.bench
    samples = list(stats.per_round("effective")) if stats else []
    doc = dict(
        ok=res.passed,
        error=res.error,
        golden=kwargs.get("golden_fn") is not None,
        samples_us=samples,
        artifact=str(res.work_dir),
        host_us=list(stats.per_round("host")) if stats else [],
        union_us=list(stats.per_round("union")) if stats else [],
        card=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        args=sys.argv,
    )
    with open("results.jsonl", "a") as f:
        print(json.dumps(doc), file=f)
    if source_path and res.passed:
        assert samples and len(samples) == int(os.environ["PYPTO_BENCH_ROUNDS"])
        raise SystemExit(0)
    return res


golden.run = record
source = Path(os.environ["MODEL_SRC"]) / "models" / sys.argv[1] / (sys.argv[2] + ".py")
sys.argv = [str(source), *sys.argv[3:]]
sys.path.insert(0, str(source.parent))
if "--direct-q14" in sys.argv:
    source = Path(os.environ["CORPUS"]) / "q14_direct.py"
runpy.run_path(str(source), run_name="__main__")
