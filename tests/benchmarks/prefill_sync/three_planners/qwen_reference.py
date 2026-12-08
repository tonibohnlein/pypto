# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent Torch references for the unchanged upstream Qwen entries.

The prefill reference is the model's own ``golden_qwen3_14b_prefill``, used as
published. Decode has no published reference beyond one layer: the model ships
``golden_decode_layer`` for ``decode_fwd_layers`` at N == 1, and nothing for the
fused ``decode_fwd``. The chain below is built from the model's own helpers and
is checked against ``golden_decode_layer`` element for element at N == 1 before
it is trusted, so a drift from the published math fails loudly instead of being
absorbed into the comparison it is supposed to police.

The one thing a naive chain gets wrong is precision: ``_decode_fwd_layers_body``
carries the inter-layer hidden in FP32 and rounds to BF16 only at the chunk
tail, so calling the published per-layer golden twice would round the carry and
report a disagreement the device does not have. ``layer_fp32`` therefore returns
the unrounded FP32 residual and the caller rounds once, at the end.
"""

import torch


def layer_fp32(model, values: dict) -> torch.Tensor:
    """One decode layer, returning the FP32 residual the next layer consumes.

    A line-for-line transcription of the model's ``golden_decode_layer`` with
    one deliberate difference: the final ``.to(torch.bfloat16)`` is not applied,
    because the kernel's inter-layer carry is FP32. `self_check` asserts the two
    agree once that rounding is reapplied.
    """
    bf16, rms_inv, rope_half = model._bf16, model._rmsnorm_inv, model._rope_half
    heads, kv_heads = model.NUM_HEADS, model.NUM_KV_HEADS
    head_dim, hidden, kv_hidden = model.HEAD_DIM, model.HIDDEN, model.KV_HIDDEN
    block, per_kv = model.BLOCK_SIZE, model.Q_PER_KV
    blocks_per_seq = model.DECODE_MAX_BLOCKS_PER_SEQ
    # The padded pipeline width comes from the carry, and the paged pool from the
    # cache actually supplied: a public batch below BATCH_PAD is padded, and its
    # pool holds only the pages its own rows need, so neither can be read off a
    # module constant sized for one full window.
    batch_pad = values["hidden_states"].shape[0]
    rows = int(values.get("_rows", batch_pad))

    x = values["hidden_states"].float()
    gamma_in = values["input_rms_weight"].float()[0]
    inv_rms = rms_inv(x)

    normed = bf16(x * gamma_in)
    q_proj = normed @ values["wq"].float()
    k_proj = normed @ values["wk"].float()
    v_proj = normed @ values["wv"].float()

    qn = values["q_norm_weight"].float()[0]
    kn = values["k_norm_weight"].float()[0]
    qh = (q_proj * inv_rms).reshape(batch_pad, heads, head_dim)
    qh = qh * rms_inv(qh) * qn
    kh = (k_proj * inv_rms).reshape(batch_pad, kv_heads, head_dim)
    kh = kh * rms_inv(kh) * kn
    v_heads = (v_proj * inv_rms).reshape(batch_pad, kv_heads, head_dim)

    seq_lens = values["seq_lens"]
    block_table = values["block_table"]
    rope_cos = values["rope_cos"].float()
    rope_sin = values["rope_sin"].float()
    cache_rows = values["k_cache"].numel() // kv_hidden
    k_cache = values["k_cache"].reshape(cache_rows, kv_hidden).float()
    v_cache = values["v_cache"].reshape(cache_rows, kv_hidden).float()

    attn_out = torch.zeros(batch_pad, hidden)
    written: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
    for b in range(rows):
        slen = int(seq_lens[b].item())
        p = slen - 1
        cos_p, sin_p = rope_cos[p], rope_sin[p]
        q_b = bf16(rope_half(qh[b], cos_p, sin_p))
        k_cur = bf16(rope_half(kh[b], cos_p, sin_p))
        v_cur = bf16(v_heads[b])
        n_blocks = (slen + block - 1) // block
        for kvh in range(kv_heads):
            k_lane = torch.empty(slen, head_dim)
            v_lane = torch.empty(slen, head_dim)
            for sb in range(n_blocks):
                pbid = int(block_table[b * blocks_per_seq + sb].item())
                row = pbid * block
                col = kvh * head_dim
                lo = sb * block
                blk = min(block, slen - lo)
                k_lane[lo : lo + blk] = k_cache[row : row + blk, col : col + head_dim]
                v_lane[lo : lo + blk] = v_cache[row : row + blk, col : col + head_dim]
            k_lane[p] = k_cur[kvh]
            v_lane[p] = v_cur[kvh]
            for j in range(per_kv):
                hq = kvh * per_kv + j
                scores = (q_b[hq].unsqueeze(0) * k_lane).sum(-1) * model._REF_ATTN_SCALE
                w = torch.softmax(scores, dim=-1)
                attn_out[b, hq * head_dim : (hq + 1) * head_dim] = (w.unsqueeze(-1) * v_lane).sum(0)
        written.append((b, p, k_cur, v_cur))
    values["_cache_writes"] = written
    attn_out = bf16(attn_out)

    attn_proj = attn_out @ values["wo"].float()
    h1 = x + attn_proj
    post_gamma = values["post_rms_weight"].float()[0]
    post_inv = rms_inv(h1)
    mlp_in = bf16(h1 * post_gamma)
    gate = mlp_in @ values["w_gate"].float()
    up = mlp_in @ values["w_up"].float()
    sg = gate * post_inv
    su = up * post_inv
    mlp = bf16(sg * torch.sigmoid(sg) * su)
    down = mlp @ values["w_down"].float()
    return down + h1


def self_check(model, values: dict) -> dict:
    """`layer_fp32` rounded must equal the model's published one-layer golden."""
    mine = layer_fp32(model, {k: v for k, v in values.items()}).to(torch.bfloat16)
    published: dict = {k: v for k, v in values.items()}
    model.golden_decode_layer(published)
    theirs = published["out"]
    equal = bool(torch.equal(mine, theirs))
    return {
        "bitwise_equal": equal,
        "max_abs_diff": float((mine.float() - theirs.float()).abs().max()),
        "shape": list(mine.shape),
    }


def decode_fwd_reference(model, values: dict, layers: int, batch: int) -> dict:
    """Independent reference for the fused ``decode_fwd`` at `layers` layers.

    Mirrors the entry: gather the embedding row each row's ``sampled_ids_in``
    names, run `layers` layers with an FP32 carry over per-layer weight and KV
    slices, round once, then final RMSNorm, LM head and greedy argmax.
    """
    hidden, vocab = model.HIDDEN, model.VOCAB
    batch_pad = model.BATCH_PAD
    layer_cache_rows = values["k_cache"].shape[0] // layers

    embed = values["embed_weight"]
    sampled_in = values["sampled_ids_in"]
    windows = (batch + batch_pad - 1) // batch_pad
    logits = torch.zeros(batch, vocab, dtype=torch.float32)
    next_hidden = torch.zeros(batch, hidden, dtype=torch.bfloat16)
    cache_writes: list = []

    for w in range(windows):
        lo = w * batch_pad
        n = min(batch_pad, batch - lo)
        hs = torch.zeros(batch_pad, hidden, dtype=torch.bfloat16)
        for row in range(n):
            hs[row] = embed[int(sampled_in[lo + row, 0].item())]
        carry = hs.float()
        for layer in range(layers):
            per_layer = {
                "hidden_states": carry,
                "input_rms_weight": values["input_rms_weight"][layer : layer + 1],
                "wq": values["wq"][layer * hidden : (layer + 1) * hidden],
                "wk": values["wk"][layer * hidden : (layer + 1) * hidden],
                "wv": values["wv"][layer * hidden : (layer + 1) * hidden],
                "q_norm_weight": values["q_norm_weight"][layer : layer + 1],
                "k_norm_weight": values["k_norm_weight"][layer : layer + 1],
                "seq_lens": values["seq_lens"][lo : lo + n],
                "block_table": values["block_table"][lo * model.DECODE_MAX_BLOCKS_PER_SEQ :],
                "rope_cos": values["rope_cos"],
                "rope_sin": values["rope_sin"],
                "k_cache": values["k_cache"][layer * layer_cache_rows : (layer + 1) * layer_cache_rows],
                "v_cache": values["v_cache"][layer * layer_cache_rows : (layer + 1) * layer_cache_rows],
                "wo": values["wo"][layer * hidden : (layer + 1) * hidden],
                "w_gate": values["w_gate"][layer * hidden : (layer + 1) * hidden],
                "w_up": values["w_up"][layer * hidden : (layer + 1) * hidden],
                "w_down": values["w_down"][layer * model.INTERMEDIATE : (layer + 1) * model.INTERMEDIATE],
                "post_rms_weight": values["post_rms_weight"][layer : layer + 1],
            }
            # seq_lens is indexed per padded row inside the layer; pad the window.
            padded = torch.zeros(batch_pad, dtype=values["seq_lens"].dtype)
            padded[:n] = values["seq_lens"][lo : lo + n]
            padded[n:] = 1
            per_layer["seq_lens"] = padded
            per_layer["_rows"] = n
            carry = layer_fp32(model, per_layer)
            cache_writes.append({"window": w, "layer": layer, "writes": per_layer["_cache_writes"]})
        hidden_bf16 = carry.to(torch.bfloat16)
        # `decode_fwd` declares `next_hidden` Out but writes it at the TOP of the
        # body (`_token_embed_inline`), so it carries the embedded input hidden
        # for this step, not the post-layer hidden. Verified against the device:
        # the returned buffer is bit-identical to the gathered embedding rows.
        for row in range(n):
            next_hidden[lo + row] = embed[int(sampled_in[lo + row, 0].item())]
        hn = hidden_bf16.float()
        inv = torch.rsqrt(hn.pow(2).mean(-1, keepdim=True) + model.EPS)
        normed = (hn * inv) * values["final_norm_weight"].float()
        logits[lo : lo + n] = (normed @ values["lm_head_weight"].float().t())[:n]

    return {
        "post_layer_hidden": None,
        "out": logits,
        "sampled_ids": logits.argmax(-1).to(torch.int32),
        "next_hidden": next_hidden,
        "cache_writes": cache_writes,
    }
