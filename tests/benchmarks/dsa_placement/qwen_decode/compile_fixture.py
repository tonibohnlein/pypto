import hashlib
import json
import os
import sys
from pathlib import Path

import decode_fwd
import pypto
import torch
from golden import ScalarSpec
from pypto.ir.pass_manager import PassManager
from pypto.pypto_core import passes
from pypto.runtime import RunConfig
from pypto.runtime.distributed_runner import _assemble_chip_callables
from simpler.callable_identity import _chip_callable_bytes

arm = sys.argv[1]
root = Path(os.environ["EXP"])
assert Path(pypto.__file__).resolve().is_relative_to(Path(os.environ["PYPTO_DIR"]))
print("imports", pypto.__file__, pypto.pypto_core.__file__, decode_fwd.__file__)
events = []
original = PassManager._check_planner_consistency


def audit(self):
    original(self)
    planner = passes.PassContext.current().get_memory_planner()
    assert planner == passes.MemoryPlanner.DSA_RP
    events.append(str(planner))


PassManager._check_planner_consistency = audit
kv, states = decode_fwd.smoke_pools(16, 2, 4)
kernel = decode_fwd.build_l3_kernel(16, max_pages=4, kv_rows=kv, state_count=states, groups=2, active_rows=0)
specs = decode_fwd.build_tensor_specs(16, 2, 4, 320, seed=17)
cfg = RunConfig(
    platform="a2a3",
    memory_planner=passes.MemoryPlanner.DSA_RP,
    save_kernels=True,
    save_kernels_dir=str(root / arm),
)
args = [s.to_python() if isinstance(s, ScalarSpec) else torch.empty(s.shape, dtype=s.dtype) for s in specs]
compiled = kernel.compile(*args, config=cfg)
assert events, "no pass pipeline observed"
chips, runtime_name, sdma = _assemble_chip_callables(compiled)
images = {k: hashlib.sha256(_chip_callable_bytes(v)).hexdigest() for k, v in chips.items()}
for name, chip in chips.items():
    (root / f"{arm}-{name}.chip").write_bytes(_chip_callable_bytes(chip))
contracts = {name: sorted(indices) for name, indices in chips.host_tensor_indices.items()}
(root / f"{arm}.json").write_text(
    json.dumps(
        dict(
            output=str(compiled.output_dir),
            images=images,
            planners=events,
            runtime=runtime_name,
            sdma=sdma,
            contracts=contracts,
        ),
        indent=2,
    )
)
print("built", arm, compiled.output_dir, images)
