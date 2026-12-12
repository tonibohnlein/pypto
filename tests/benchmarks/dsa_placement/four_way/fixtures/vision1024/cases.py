import importlib
import os
import sys
from pathlib import Path

import pypto.language as pl
import torch
from golden import TensorSpec

src = Path(os.environ["MODEL_SRC"]) / "models" / "deepseek_v4_1_flash"
sys.path.insert(0, str(src))
vision = importlib.import_module("vision")
vision_norm = vision.vision_norm

assert Path(vision.__file__).resolve().parent == src


@pl.jit(auto_scope=False)
def vision_norm_only(
    x: pl.Tensor[[256, 1024], pl.BF16],
    weight: pl.Tensor[[1024], pl.FP32],
    output: pl.Out[pl.Tensor[[256, 1024], pl.BF16]],
):
    vision_norm(x, weight, output)


def specs():
    return [
        TensorSpec("x", [256, 1024], torch.bfloat16, init_value=lambda: torch.randn(256, 1024).bfloat16()),
        TensorSpec("weight", [1024], torch.float32, init_value=lambda: 1 + torch.randn(1024) * 0.1),
        TensorSpec("output", [256, 1024], torch.bfloat16),
    ]


def golden(v):
    v["output"].copy_(vision._golden_norm(v["x"], v["weight"]))


cases = {os.environ["CASE"]: (vision_norm_only, specs, golden)}
