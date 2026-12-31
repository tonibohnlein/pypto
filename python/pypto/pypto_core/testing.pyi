# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
Type stubs for pypto.testing submodule

Internal testing utilities (do not use in production)
"""

from typing import Literal, NoReturn, TypedDict

from .ir import (
    BufferAccess,
    BufferResultBehavior,
    Call,
    Expr,
    Function,
    MemorySpace,
    OpIRStage,
    Submit,
    Type,
    Var,
)

def validate_buffer_op_contract(
    stage: OpIRStage,
    arity: int | None,
    args: list[Expr],
    result_type: Type,
    effects: list[tuple[int, bool, BufferAccess, BufferAccess]],
    results: list[tuple[int, BufferResultBehavior, int | None]],
    internal_only: bool = True,
) -> None:
    """Check a local registration and call without mutating the global registry.

    Effect entries give argument index, non-memory classification, data access,
    and metadata access. Result entries give result index, ownership behavior,
    and optional alias source argument. ``arity=None`` omits the declaration.
    """

def validate_op_type_registration(
    stage: OpIRStage, internal_only: bool, typing_modes: list[Literal["deduced", "explicit"]]
) -> None:
    """Check ordered typing-mode declarations without changing the global registry."""

def validate_buffer_call(call: Call) -> None:
    """Validate a stored Buffer call without changing its arguments or result type."""

class _DsaSlotEffects(TypedDict):
    is_result: bool
    index: int
    role: Literal["unknown", "payload", "workspace", "descriptor", "session"]
    read: Literal["unknown", "never", "always"] | tuple[Expr, bool]
    write: Literal["unknown", "never", "always"] | tuple[Expr, bool]

class _DsaOperationSite(TypedDict):
    site: int
    operation: Call | Submit
    result: Var | None
    result_bindings: dict[int, Var | None]
    aliases: dict[int, int]
    pipe: int | None
    may_have_unlisted_effects: bool
    ordering: Literal["unknown", "none", "explicit"]
    slots: list[_DsaSlotEffects]

class _DsaPhysicalAccess(TypedDict):
    site: int
    is_result: bool
    index: int
    direction: Literal["read", "write"]
    space: MemorySpace | None
    base: Var | None
    runs: list[tuple[int, int, int, int]] | None

class _DsaIndexedAccess(_DsaPhysicalAccess):
    interval: int | None

class _DsaPendingRun(TypedDict):
    pending: dict[int, bytes]
    over_budget: bool
    elapsed_us: int
    state_bytes: int
    reachable_sites: int
    updates: int
    merges: int
    direct: int
    barriers: int
    waits: int
    unsupported_ordering: int

class _DsaExecutionReport(TypedDict):
    opaque_edges: int
    unlisted_sites: int
    submits: int
    intervals: list[tuple[int, int]]
    excluded: list[tuple[int, int]]
    accesses: list[_DsaIndexedAccess]
    issues: _DsaPendingRun
    direct: _DsaPendingRun
    synchronized: _DsaPendingRun

def _collect_dsa_pending_accesses(function: Function) -> _DsaExecutionReport:
    """Compare pre-issue sets by site. Bit i (little-endian) indexes accesses[i]."""

class DsaReusePenaltyEdge(TypedDict):
    """One internal pre-solver DSA-RP recognizer result."""

    first_interval: int
    second_interval: int
    first_name: str
    second_name: str
    cost: int

def raise_value_error(message: str) -> NoReturn:
    """Raise a ValueError from C++ for testing error handling"""

def raise_type_error(message: str) -> NoReturn:
    """Raise a TypeError from C++ for testing error handling"""

def raise_runtime_error(message: str) -> NoReturn:
    """Raise a RuntimeError from C++ for testing error handling"""

def raise_not_implemented_error(message: str) -> NoReturn:
    """Raise a NotImplementedError from C++ for testing error handling"""

def raise_index_error(message: str) -> NoReturn:
    """Raise an IndexError from C++ for testing error handling"""

def raise_generic_error(message: str) -> NoReturn:
    """Raise a generic Error from C++ for testing error handling"""

def raise_assertion_error(message: str) -> NoReturn:
    """Raise an AssertionError from C++ for testing purposes"""

def raise_internal_error(message: str) -> NoReturn:
    """Raise an InternalError from C++ for testing error handling"""

def raise_internal_error_with_span(message: str, filename: str, line: int, col: int) -> NoReturn:
    """Raise an InternalError with IR source span for testing"""

def rethrow_with_message(kind: str, original: str, replacement: str) -> NoReturn:
    """Raise `kind` and rethrow it via Error::RethrowWithMessage for testing"""

def _collect_dsa_operation_sites(function: Function) -> list[_DsaOperationSite]:
    """Return DSA-RP operation effects before allocation lookup."""

def _collect_dsa_physical_accesses(function: Function) -> list[_DsaPhysicalAccess]:
    """Return exact (offset, count, pitch, width) runs per direction, or None for unknown bytes."""

def recognize_dsa_reuse_penalties(function: Function) -> list[DsaReusePenaltyEdge]:
    """Return recognized DSA-RP edges without running placement."""

def try_infer_pipe(call: Call) -> int | None:
    """Return the exact backend pipe for a Call, or None."""

def get_execution_memory_access_evidence(op_name: str) -> Literal["unknown", "functional", "no_access"]:
    """Return an operation's execution-memory-access evidence."""

def get_declared_core_affinity(op_name: str) -> Literal["cube", "vector", "shared", "mixed"] | None:
    """Return an operation's explicitly declared core affinity, or None.

    ``None`` means the op declares no affinity, so ``ClassifyCallAffinity``
    derives it from the call itself (memory spec, operand tiles, result tile).
    """

def is_no_duplicate_op(op_name: str) -> bool:
    """Return whether an operation must not run on a second core.

    A no-duplicate op changes what the program means when it is replicated onto
    the other lane of a mixed kernel — ``pld.system.notify`` can release a peer
    from the cube lane before the vector lane's TPUT has landed the data.
    Orthogonal to core affinity, which decides placement. Read by
    ``LowerAutoVectorSplit``'s ``pl.split_aiv`` region placement stamp.
    """

def classify_call_affinity(call: Call) -> Literal["cube", "vector", "shared", "mixed"]:
    """Return the core affinity ``ClassifyCallAffinity`` derives for a Call.

    Unlike :func:`get_declared_core_affinity` this is the *effective* placement:
    it runs the full classification chain (declared affinity, the dynamic
    special cases, output memory spec, first tile argument, result tile
    memory), so the answer depends on how far the call has been lowered.
    """
