from pathlib import Path

import torch
from cases import cases
from pypto.ir.pass_manager import PassManager
from pypto.pypto_core.passes import MemoryPlanner, PassContext
from pypto.runtime import RunConfig

original = PassManager._check_planner_consistency


def audit(self):
    original(self)
    assert PassContext.current().get_memory_planner() == MemoryPlanner.PYPTO
    print("effective", name, "PYPTO", flush=True)


PassManager._check_planner_consistency = audit
for name, (fn, specs, _) in cases.items():
    fn.compile(
        *[
            (
                s.to_python()
                if hasattr(s, "to_python")
                else torch.empty(s.upload_shape or s.shape, dtype=s.dtype)
            )
            for s in specs()
        ],
        config=RunConfig(
            platform="a2a3",
            memory_planner=MemoryPlanner.PYPTO,
            save_kernels=True,
            save_kernels_dir=str(Path(name).resolve()),
        ),
    )
