import importlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

library = Path(os.environ["MODEL_SRC"])
registry = {
    "pack": (
        "deepseek_v4_1_flash_w8a8",
        "input_pack",
        "l2_input_pack",
        "build_tensor_specs",
        (16, 256),
        "golden_pack_x_hc",
    ),
    "lowpost": (
        "deepseek_v4_flash_lowlat",
        "hc_post",
        "hc_post_test",
        "build_tensor_specs",
        (16, 1),
        "golden_hc_post",
    ),
    "mtphead": (
        "deepseek_v4_flash_mtp",
        "hc_head",
        "hc_head_test",
        "build_tensor_specs",
        (),
        "golden_hc_head",
    ),
    "route": ("glm5_3_flash", "gate", "moe_gate_test", "build_tensor_specs", (16,), "golden_moe_gate"),
    "greedy": (
        "qwen3_14b",
        "greedy_sample",
        "greedy_sample_fwd",
        "build_tensor_specs",
        (),
        "golden_greedy_sample",
    ),
    "attnquant": (
        "qwen3_8_27b",
        "attn_gate_quant",
        "build_fanned_kernel",
        "build_tensor_specs",
        (16,),
        "golden_qwen3_attn_gate_quant",
    ),
    "quantx": (
        "qwen3_8_27b",
        "quant_x",
        "build_fanned_kernel",
        "build_tensor_specs",
        (16,),
        "golden_gdn_quant_x",
    ),
    "dshead": (
        "deepseek_v4_flash_dspark",
        "hc_head",
        "hc_head_test",
        "build_tensor_specs",
        (),
        "golden_hc_head",
    ),
    "reject": (
        "deepseek_v4_1_flash",
        "sample",
        "rejection_sample_test",
        "build_rejection_specs",
        (),
        "golden_rejection_sample",
    ),
    "markov": ("deepseek_v4_1_flash_w8a8", "dspark_markov", "markov_stage", "validate", (), None),
}
registry.update(
    {
        "dsproj": (
            "deepseek_v4_flash_dspark",
            "qkv_proj_rope",
            "qkv_proj_rope_test",
            "build_tensor_specs",
            (16, 1),
            "golden_qkv_proj_rope",
        ),
        "llproj": (
            "deepseek_v4_flash_lowlat",
            "qkv_proj_rope",
            "qkv_proj_rope_test",
            "build_tensor_specs",
            (16, 1),
            "golden_qkv_proj_rope_test",
        ),
        "dense": (
            "glm5_3_flash",
            "dense_mlp",
            "dense_mlp_test",
            "build_tensor_specs",
            (16,),
            "golden_dense_mlp_fn",
        ),
    }
)
case = os.environ["CASE"]
fam, module, k, s, args, g = registry[case]
sys.path.insert(0, str(library / "models" / fam))
m = importlib.import_module(module)
assert Path(m.__file__).resolve().is_relative_to(library)
fn = getattr(m, k)
if k.startswith("build_"):
    fn = fn(*args)
if g:

    def specs():
        return getattr(m, s)(*args)

    golden = getattr(m, g)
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
