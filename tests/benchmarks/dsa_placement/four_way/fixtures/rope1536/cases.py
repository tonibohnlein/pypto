import importlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

library = Path(os.environ["MODEL_SRC"])
q = "qwen3_8_27b"
d = "deepseek_v4_flash_lowlat"
registry = {
    "conv": (q, "short_conv", "build_kernel", "build_tensor_specs", (256,), "golden_gdn_short_conv"),
    "grms": (
        q,
        "gated_rmsnorm",
        "build_fanned_kernel",
        "build_tensor_specs",
        (16,),
        "golden_gdn_gated_rmsnorm",
    ),
    "swiglu": (
        q,
        "swiglu_quant",
        "qwen3_swiglu_quant_test",
        "build_tensor_specs",
        (16,),
        "golden_qwen3_swiglu_quant",
    ),
    "qknorm": (
        q,
        "qk_norm_gate",
        "gdn_qk_norm_gate_test",
        "build_tensor_specs",
        (256,),
        "golden_gdn_qk_norm_gate",
    ),
    "hcpre": (d, "hc_pre", "hc_pre_test", "build_tensor_specs", (16, 1), "golden_hc_pre"),
    "drms": (d, "rmsnorm", "rms_norm_test", "build_tensor_specs", (16, 1), "golden_rms_norm_test"),
}
registry.update(
    {
        "rope": (
            q,
            "qk_rmsnorm_rope",
            "qwen3_qk_rmsnorm_rope_test",
            "build_tensor_specs",
            (32,),
            "golden_qwen3_qk_rmsnorm_rope",
        ),
        "kkt": (
            q,
            "scaled_dot_kkt",
            "gdn_scaled_dot_kkt_test",
            "build_tensor_specs",
            (128,),
            "golden_gdn_scaled_dot_kkt",
        ),
        "wy": (q, "wy_fast", "gdn_wy_fast_test", "build_tensor_specs", (128,), "golden_gdn_wy_fast"),
    }
)
registry["hcmix"] = registry["hcpre"]
registry["ropeboth"] = registry["rope"]
for name in ("ropein", "ropeout", "ropefull"):
    registry[name] = registry["rope"]
case = os.environ["CASE"]
fam, module, k, s, args, g = registry[case]
sys.path.insert(0, str(library / "models" / fam))
if case == "ropefull":
    args = (1536,)
m = importlib.import_module(module)
assert Path(m.__file__).resolve().is_relative_to(library)
fn = getattr(m, k)
if k.startswith("build_"):
    fn = fn(*args)
if g:

    def specs():
        return getattr(m, s)(*args)

    golden = getattr(m, g)
    if case.startswith("rope"):
        golden = golden()
else:

    class Captured(Exception):
        pass

    record = {}

    def capture(fn, specs, **kw):
        record.update(specs=specs, golden=kw["golden_fn"])
        raise Captured()

    with patch("golden.run", capture):
        try:
            m.validate(compile_only=True)
        except Captured:
            pass

    def specs():
        return record["specs"]

    golden = record["golden"]
cases = {case: (fn, specs, golden)}
