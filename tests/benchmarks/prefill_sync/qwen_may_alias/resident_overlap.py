# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.

"""Build an int32 metadata view into a Qwen cache row for the 910B2 overlap check."""

import torch
from pypto.runtime import DeviceTensor


def seed_row(cache: torch.Tensor, metadata: torch.Tensor, slot: int, kv_heads: int) -> int:
    """Seed the first KV head of an appended layer-zero slot in BOTH reference and test inputs."""
    if cache.device.type != "cpu" or cache.dtype != torch.bfloat16 or cache.ndim != 2:
        raise ValueError("Expected a flat CPU BF16 cache with one head per row")
    if metadata.device.type != "cpu" or metadata.dtype != torch.int32 or metadata.ndim != 1:
        raise ValueError("Expected a CPU int32 metadata vector")
    if not cache.is_contiguous() or not metadata.is_contiguous() or not metadata.numel():
        raise ValueError("Expected contiguous cache and nonempty contiguous metadata")
    row = slot * kv_heads
    if slot < 0 or kv_heads <= 0 or row >= len(cache) or metadata.nbytes > cache[row].nbytes:
        raise ValueError("Metadata must fit within one physical head row")
    offset = row * cache[row].nbytes
    if offset % 4:
        raise ValueError("Unaligned metadata offset")
    cache[row].view(torch.uint8)[: metadata.nbytes].copy_(metadata.view(torch.uint8))
    return offset


def resident_alias(owner: DeviceTensor, metadata: torch.Tensor, offset: int) -> DeviceTensor:
    """Borrow the worker allocation while preserving its buffer identity on the wire."""
    if owner.buffer is None or owner.byte_offset or owner.dtype != torch.bfloat16:
        raise ValueError("Expected a complete worker-owned BF16 allocation")
    if metadata.dtype != torch.int32 or metadata.ndim != 1 or not metadata.numel():
        raise ValueError("Expected a nonempty int32 vector")
    if offset < 0 or (owner.data_ptr + offset) % 4 or offset + metadata.nbytes > owner.nbytes:
        raise ValueError("Invalid metadata byte range")
    return DeviceTensor(
        owner.data_ptr + offset, metadata.shape, metadata.dtype, buffer=owner.buffer, byte_offset=offset
    )
