# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.

"""Compare the pinned Qwen component golden with a post-append metadata lookup on CPU.

Run with the qualification library root and its models/qwen3_14b on PYTHONPATH.
"""

import torch
from test_paged_attention_pypto import (
    BLOCK_SIZE,
    HEAD_DIM,
    NUM_HEADS,
    DynamicCase,
    golden_attention,
    make_fixture,
)


def probe(metadata: str, cache: str, overlap: bool) -> None:
    case = DynamicCase("overlap", (2,), capacity=2, physical_pages=2, page_mapping="reverse")
    values = make_fixture(case)
    assert values["block_table"].tolist() == [1]
    values["out"] = torch.zeros(1, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    values["inv_rms_states"].fill_(1)
    values["q_proj"].zero_()  # Uniform softmax: output is the mean of the selected rows.
    values["k_proj"].fill_(1)
    values["k_norm_w"].fill_(1)
    values["rope_cos"].fill_(1)
    values["rope_sin"].zero_()
    values["v_proj"].fill_(4)
    values["value_cache"][:BLOCK_SIZE].fill_(10)
    values["value_cache"][BLOCK_SIZE:].fill_(20)

    # Two BF16 lanes occupy one aligned int32 word in the actual appended row.
    # A page changes 1 -> 0, or a length changes 2 -> 1. Both lookups stay valid.
    replacement = 0 if metadata == "block_table" else 1
    lane_values = torch.tensor([replacement], dtype=torch.int32).view(torch.bfloat16)
    producer = values["k_norm_w"] if cache == "key_cache" else values["v_proj"][0]
    producer.view(-1)[:2] = lane_values.float()
    slot = values["slot_mapping"].item()
    word = values[cache][slot, :2].view(torch.int32)
    word.copy_(values[metadata])
    if overlap:
        values[metadata] = word
    assert (values[metadata].data_ptr() == word.data_ptr()) == overlap

    golden_attention(values, case)
    assert word.item() == replacement
    page = values["block_table"].item()
    length = values["seq_lens"].item()
    # Use channel 2, outside the metadata word. With Q = 0 the post-append
    # attention for this channel is exactly the mean of the live physical rows.
    start = page * BLOCK_SIZE
    live = values["value_cache"][start : start + length, 2].float().mean().item()
    reference = values["out"][0, 0, 2].item()
    assert reference == 12  # Entry page 1, rows containing 20 and 4.
    assert live == ((10 if metadata == "block_table" else 20) if overlap else reference)
    print(f"{metadata:11} {cache:11} overlap={overlap}  golden={reference:g}  live={live:g}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in ("block_table", "seq_lens"):
        for target in ("key_cache", "value_cache"):
            for shared in (False, True):
                probe(name, target, shared)
