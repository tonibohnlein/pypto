# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check caller-side storage before staging can hide overlapping tensor views."""

from collections.abc import Sequence
from typing import Any, NamedTuple

import torch

from .device_tensor import DeviceTensor
from .tensor_arg import _require_device_tensor_owner

_MAX_ADDRESS = (1 << 64) - 1


class _ByteRange(NamedTuple):
    worker_id: int | None
    begin: int
    end: int


def _host_byte_range(tensor: torch.Tensor) -> _ByteRange:
    if tensor.device.type != "cpu" or tensor.layout != torch.strided:
        raise ValueError("expected a CPU strided tensor")
    geometry = tuple(zip(tensor.shape, tensor.stride(), strict=True))
    if not geometry or any(size <= 0 or stride <= 0 for size, stride in geometry):
        raise ValueError("expected nonempty tensor geometry with positive strides")
    storage = tensor.untyped_storage()
    base = storage.data_ptr()
    offset = tensor.storage_offset()
    item_size = tensor.element_size()
    # Python integers keep the computation exact. Check both backing bounds
    # and the address width consumed by the runtime before using either end.
    extent = 1 + sum((size - 1) * stride for size, stride in geometry)
    end = (offset + extent) * item_size
    if offset < 0 or item_size <= 0 or base <= 0 or end > storage.nbytes() or base + end > _MAX_ADDRESS:
        raise ValueError("tensor byte range exceeds its storage or the runtime address width")
    return _ByteRange(None, base + offset * item_size, base + end)


def _argument_range(arg: object, worker: Any) -> _ByteRange:
    if isinstance(arg, torch.Tensor):
        return _host_byte_range(arg)
    if not isinstance(arg, DeviceTensor):
        raise TypeError("expected a tensor argument")
    _require_device_tensor_owner(worker, arg)
    worker_id = getattr(arg.buffer, "owner_worker_id", None)
    capacity = getattr(arg.buffer, "nbytes", None)
    if type(worker_id) is not int or worker_id < 0 or type(capacity) is not int:
        raise ValueError("resident tensor requires an identified worker and a bounded backing")
    nbytes = arg.nbytes
    if nbytes <= 0 or arg.byte_offset + nbytes > capacity or arg.data_ptr + nbytes > _MAX_ADDRESS:
        raise ValueError("tensor byte range exceeds its backing or the runtime address width")
    return _ByteRange(worker_id, arg.data_ptr, arg.data_ptr + nbytes)


def require_gm_disjoint_arguments(
    args: Sequence[object], positions: Sequence[int], worker: Any = None
) -> None:
    """Check selected ranges before staging, in the full formal argument order."""
    if len(positions) % 2:
        raise ValueError("gm_disjoint_pairs requires consecutive formal index pairs")
    for first, second in zip(positions[::2], positions[1::2], strict=True):
        if (
            type(first) is not int
            or type(second) is not int
            or first == second
            or not 0 <= first < len(args)
            or not 0 <= second < len(args)
        ):
            raise ValueError("gm_disjoint_pairs contains invalid invocation positions")
        try:
            lhs = _argument_range(args[first], worker)
            rhs = _argument_range(args[second], worker)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(f"gm_disjoint_pairs cannot verify formals {first} and {second}: {exc}") from exc
        if lhs.worker_id is not None and rhs.worker_id is not None and lhs.worker_id != rhs.worker_id:
            raise ValueError(f"gm_disjoint_pairs formals {first} and {second} belong to different workers")
        # H2D can bring distinct host/device ranges into one address space. The
        # generated native entry checks both after the destination bind.
        if lhs.worker_id == rhs.worker_id and lhs.begin < rhs.end and rhs.begin < lhs.end:
            raise ValueError(f"gm_disjoint_pairs formals {first} and {second} have overlapping byte ranges")
