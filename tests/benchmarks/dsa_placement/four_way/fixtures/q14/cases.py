import torch
from fixture import kernel
from golden import TensorSpec
from prefill_fwd import (
    EPS,
    HEAD_DIM,
    HIDDEN,
    KV_HIDDEN,
    NUM_KV_HEADS,
    Q_HEAD_BATCH,
    Q_HEAD_PAD,
    Q_PER_KV,
    TOK_TILE,
    TOTAL_Q_GROUPS,
)


def specs():
    def t(n, shape, dtype, fn):
        return TensorSpec(n, shape, dtype, init_value=fn)

    f = torch.float32
    b = torch.bfloat16

    def rand(shape):
        return lambda: torch.randn(*shape)

    def weights():
        return 1 + torch.randn(1, HEAD_DIM) * 0.1

    angles = torch.arange(TOK_TILE)[:, None] * torch.arange(HEAD_DIM)[None, :] * 0.001
    return [
        t("inv", [TOK_TILE, 1], f, lambda: 0.5 + torch.rand(TOK_TILE, 1)),
        *[
            t(n, [TOK_TILE, w], f, rand((TOK_TILE, w)))
            for n, w in [("q", HIDDEN), ("k", KV_HIDDEN), ("v", KV_HIDDEN)]
        ],
        t("qw", [1, HEAD_DIM], f, weights),
        t("kw", [1, HEAD_DIM], f, weights),
        t("cos", [TOK_TILE, HEAD_DIM], f, lambda: angles.cos()),
        t("sin", [TOK_TILE, HEAD_DIM], f, lambda: angles.sin()),
        t("slots", [TOK_TILE], torch.int32, lambda: 2 * torch.randperm(TOK_TILE, dtype=torch.int32)),
        TensorSpec("qo", [TOK_TILE * TOTAL_Q_GROUPS * Q_HEAD_PAD, HEAD_DIM], b),
        *[
            t(n, [2 * TOK_TILE, KV_HIDDEN], b, lambda: torch.full((2 * TOK_TILE, KV_HIDDEN), -7, dtype=b))
            for n in ("kc", "vc")
        ],
    ]


def golden(v):
    def normrot(x, w):
        x = (x * v["inv"]).view(TOK_TILE, -1, HEAD_DIM)
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * w
        lo, hi = y.chunk(2, -1)
        c, d = v["cos"].unsqueeze(1).chunk(2, -1)
        s, u = v["sin"].unsqueeze(1).chunk(2, -1)
        return torch.cat([lo * c - hi * s, hi * d + lo * u], -1)

    q = normrot(v["q"], v["qw"])
    k = normrot(v["k"], v["kw"])
    o = v["qo"].view(TOK_TILE, TOTAL_Q_GROUPS, Q_HEAD_PAD, HEAD_DIM)
    o.zero_()
    o[:, :, :Q_HEAD_BATCH] = q.view(TOK_TILE, NUM_KV_HEADS, Q_PER_KV, HEAD_DIM)[:, :, :Q_HEAD_BATCH]
    ids = v["slots"].long()
    v["kc"][ids] = k.flatten(1).bfloat16()
    v["vc"][ids] = (v["v"] * v["inv"]).bfloat16()


cases = {"q14": (kernel, specs, golden)}
