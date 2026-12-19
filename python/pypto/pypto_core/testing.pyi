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

from .ir import BufferAccess, BufferResultBehavior, Call, Expr, Function, OpIRStage, Program, Type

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

class _DsaWindowPenalty(TypedDict, total=False):
    # (first_begin, first_end, second_begin, second_end), in bytes.
    windows: list[tuple[int, int, int, int]]

class DsaReusePenaltyEdge(_DsaWindowPenalty):
    """One internal pre-solver DSA-RP recognizer result."""

    first_interval: int
    second_interval: int
    first_name: str
    second_name: str
    cost: int

class DsaAllocationInterval(TypedDict):
    """One allocation's lifetime and operation-boundary reuse eligibility."""

    name: str
    size: int
    def_point: int
    last_use_point: int
    read_before_write_input: bool

class DsaAllocationPlan(TypedDict):
    """Internal compiler allocation facts before DSA placement."""

    intervals: list[DsaAllocationInterval]
    separations: list[tuple[str, str, list[str]]]
    same_base_or_disjoint: list[tuple[str, str]]

def get_dsa_allocation_plan(function: Function) -> DsaAllocationPlan:
    """Return DSA lifetimes, hard separations, and in-place relations without placement."""

DsaSolveStatus = Literal["feasible", "no_fit", "search_exhausted", "invalid_problem"]

class DsaPlacementAttempt(TypedDict):
    status: DsaSolveStatus
    diagnostics: list[str]

class DsaPlacementBuffer(TypedDict):
    name: str
    size: int
    alignment: int
    pool: str
    lifetime: tuple[int, int]

class DsaPlacementPool(TypedDict):
    capacity: int
    reserved_ranges: list[tuple[int, int]]

class DsaPlacementSeparation(TypedDict):
    intervals: tuple[int, int]
    reasons: list[Literal["pipeline_stage", "target_hazard", "semantic_no_alias", "declared_allocation"]]
    effective: bool

class DsaPipelineRelaxation(TypedDict):
    intervals: tuple[int, int]
    weight: int
    reason: Literal["pipeline_stage", "guarded_scratch_handoff"]

class DsaPipelineTurnover(TypedDict):
    terminal_interval: int
    initial_interval: int
    crossed_loop: int
    group: int
    stages: tuple[int, int]
    guard_value: bool
    terminal_site: tuple[int, int, int]
    initial_site: tuple[int, int, int]

class DsaPlacementPenalty(TypedDict):
    first_interval: int
    second_interval: int
    weight: int
    windows: list[tuple[int, int, int, int]]
    strict_weight: int | None
    strict_origin: (
        Literal[
            "legacy",
            "explicit_nd_store",
            "operand_roles",
            "directional_whole",
            "directional_windows",
            "matrix_operand_refill",
            "mat_transfer_refill",
            "mat_stream_overlap",
            "guarded_acc_store",
            "dynamic_store",
            "accumulator_fix",
        ]
        | None
    )
    contribution: int | None

class DsaAddressPreference(TypedDict):
    boundary: int
    opposite_sides: list[tuple[int, int]]
    consumer_guards: list[tuple[int, int]]
    avoid_overlap: list[tuple[int, int]]

class DsaPlacementObjective(TypedDict):
    separated_bytes: int
    address_overlaps: int
    reuse_cost: int
    total_peak: int
    max_peak: int
    peak_by_pool: dict[str, int]

class DsaRecognitionWork(TypedDict):
    access_occurrences: int
    frontier_dominance_comparisons: int
    candidate_pairs: int
    endpoint_tests: int
    guard_nodes: int
    execution_scenarios: int
    fence_probes: int
    directional_terminal_states: int
    directional_byte_probes: int
    directional_visit_pairs: int
    directional_fence_queries: int
    directional_intervening_probes: int
    directional_budget_fallbacks: int
    bounded_analysis_fallbacks: int

class DsaPlacementReport(TypedDict):
    """Production DSA-RP decision, using interval IDs from the pre-allocation function."""

    status: DsaSolveStatus | Literal["skipped", "empty", "capacity_precheck_failed"]
    skip_reason: Literal["not_incore", "ptoas_delegation", "other_planner"] | None
    capacity_error: str | None
    strict_attempt: DsaPlacementAttempt | None
    relaxed_attempt: DsaPlacementAttempt | None
    address_preference: DsaAddressPreference | None
    buffers: dict[int, DsaPlacementBuffer]
    pools: dict[str, DsaPlacementPool]
    separations: list[DsaPlacementSeparation]
    same_base_or_disjoint: list[tuple[int, int]]
    eligible_pipeline_pairs: list[tuple[int, int]]
    relaxations: list[DsaPipelineRelaxation]
    pipeline_turnovers: list[DsaPipelineTurnover]
    active_pipeline_pairs: int | None
    penalties: list[DsaPlacementPenalty]
    selected_offsets: dict[int, int] | None
    objective: DsaPlacementObjective | None
    recognition_work: DsaRecognitionWork

class DsaAllocationDecision(TypedDict):
    placement: DsaPlacementReport
    production_edges: list[DsaReusePenaltyEdge] | None

def get_dsa_allocation_decision(function: Function, program: Program | None = None) -> DsaAllocationDecision:
    """Observe the active DSA-RP allocator without changing the supplied pre-allocation IR.

    Run in a DSA_RP PassContext. The owning program supplies the same caller evidence as
    AllocateMemoryAddr. Inspect the placement status for skipped functions or failed solves.
    """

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

def get_dsa_target_hazard_pairs(function: Function) -> list[tuple[str, str]]:
    """Return hard target-hazard allocation pairs without running placement."""

def recognize_dsa_reuse_penalties(
    function: Function, reference_enumeration: bool = False, program: Program | None = None
) -> list[DsaReusePenaltyEdge]:
    """Return recognized DSA-RP edges without running placement.

    Args:
        function: Function to analyze
        program: Optional owning program for caller-proven GM storage disjointness.
        reference_enumeration: Enumerate every allocation pair instead of the
            compiler's indexed sweep. Both apply the same promotion policy, so
            tests use this to pin one strategy against the other.
    """

class DsaByteRows(TypedDict):
    """Half-open byte rows relative to the allocation base."""

    offset: int
    rows: int
    pitch: int
    width: int

class DsaPhysicalFootprint(TypedDict):
    """Logical rows and physical read or write bounds when an operand executes."""

    logical_valid_rows: DsaByteRows | None
    must: DsaByteRows | None
    may: DsaByteRows | None
    reason: str

class DsaOperandAccess(TypedDict):
    interval: int
    statement: int
    span: str
    op: str
    position: str
    index: int
    expression: int
    phase: Literal["read", "write"]
    view: str
    base: str
    effect: str
    operand_role: str
    legacy_reason: str
    issue_pipe: str
    resource: str
    footprint: Literal["none", "exact", "upper_bound", "unknown"]
    byte_offset: int | None
    byte_size: int | None
    memref_byte_offset: int | None
    memref_byte_size: int
    first_write_coverage: str
    accumulator_mode: Literal["initialize", "accumulate", "conditional"] | None
    accumulator_first_generation: Literal["initialize", "accumulate", "unknown", "none"] | None
    local_source_completion: Literal["unknown_remote_release"] | None
    accumulator_later_generations: Literal["initialize", "accumulate", "mixed", "unknown", "none"] | None
    dtype: str
    shape: list[int | None]
    valid_shape: list[int | None]
    branches: list[tuple[int, bool]]
    loops: list[int]
    store_proof: str
    row_pitch_bytes: int | None
    partition_shape: list[int | None]
    physical_footprint: DsaPhysicalFootprint | None

class DsaHandoffWitness(TypedDict):
    old_access: int
    new_access: int
    crossed_loop: int | None
    reason: str
    local_intersection: str
    indexed_order: str
    value_dependency: str
    gm_alias: str
    gm_disjoint_parameters: list[tuple[int, int]]
    shadow_windows: list[tuple[int, int, int, int]]
    issue_blocking_node: int | None
    issue_blocking_interval: int | None
    completion: str
    gm_base: str
    explicit_store_rule: str
    execution_path: str
    first_definition: str
    last_access: str
    directional_policy: str
    old_byte_offset: int | None
    old_byte_size: int | None
    new_byte_offset: int | None
    new_byte_size: int | None

class DsaDirectionExplanation(TypedDict):
    old_interval: int
    new_interval: int
    loop_carried: bool
    reason: str
    witnesses: list[DsaHandoffWitness]
    witnesses_truncated: bool

class DsaIndexDependency(TypedDict):
    writer_access: int
    source_read_access: int
    consumer_interval: int
    consumer_statement: int
    consumer_expression: int
    consumer_operand: Literal[1]
    cast_container_statement: int | None
    cast_container_expression: int | None
    scope: str
    payload_freshness: Literal["not_proved"]

class DsaActivation(TypedDict):
    """Accepted operand sites and optional old/new byte ranges for one pair charge."""

    old_access: int
    new_access: int
    iteration: Literal["forward", "later_visit", "next_iteration"]
    crossed_loop: int | None
    window_group: int
    window: tuple[int, int, int, int] | None

class DsaPairExplanation(TypedDict):
    target: str
    buffer_ir_selected: bool
    dynamic_store_decisions: dict[str, int]
    visited_by_enumerator: bool
    enumeration_reason: str
    pair_gate: str
    activations: list[DsaActivation]
    edge_origin: Literal[
        "none",
        "legacy",
        "explicit_nd_store",
        "operand_roles",
        "directional_whole",
        "directional_windows",
        "matrix_operand_refill",
        "mat_transfer_refill",
        "mat_stream_overlap",
        "guarded_acc_store",
        "dynamic_store",
        "accumulator_fix",
    ]
    separations: list[str]
    production_edges: list[DsaReusePenaltyEdge]
    accesses: list[DsaOperandAccess]
    legacy_directions: list[DsaDirectionExplanation]
    explicit_store_directions: list[DsaDirectionExplanation]
    operand_role_direction: DsaDirectionExplanation | None
    directional_proofs: list[DsaDirectionExplanation]
    gm_dependencies: list[DsaHandoffWitness]
    accumulator_handoffs: list[DsaHandoffWitness]
    vector_exposures: list[DsaHandoffWitness]
    index_dependency_status: str
    index_dependencies: list[DsaIndexDependency]

def explain_dsa_reuse_penalties_batch(
    function: Function,
    pairs: list[tuple[int, int]],
    reference_enumeration: bool = False,
    program: Program | None = None,
) -> list[DsaPairExplanation]:
    """Explain pairs in request order. Treat the shared production_edges list as read-only."""
    ...

def explain_dsa_reuse_penalties(
    function: Function,
    first_interval: int,
    second_interval: int,
    reference_enumeration: bool = False,
    program: Program | None = None,
) -> DsaPairExplanation:
    """Explain one pair of pre-allocation interval IDs without running placement.

    Supply the owning pre-allocation program to check FIX destination/load source parameter pairs
    across its call sites. Without callers the GM alias result stays conservative.

    ``index_dependencies`` reports a bounded SSA path from a tile writer through
    a scalar ``tile.read`` and optional casts to another tile read's index.
    Its scope is conditional on execution and does not prove payload freshness.
    A no-match status applies only to this supported form.

    ``old_access`` and ``new_access`` index ``accesses``. ``legacy_directions`` shows
    the original frontier decisions. ``explicit_store_directions`` includes the added store
    evidence and each witness's eligibility under the explicit store rule.
    The operand-role direction shows the forward handoff from proved Tile operand roles.
    The directional proofs describe scope, first definition and terminal ownership
    of exact byte segments, including reverse loop handoffs when feasible.
    ``vector_exposures`` reports unpriced operand-local evidence for forward refills,
    competing store overwrites and same-pipe reuse. Execution may be conditional.
    Pass the owning program to rule out repeats using known launch widths.
    ``edge_origin`` identifies which rule emitted the requested pair's edge.
    ``mat_stream_overlap`` prices inferred whole-root overlap and has no dynamic activations.
    Footprints are relative to the corresponding allocation base. Indexed
    ordering and a GM value dependency do not establish async completion.
    The optional ``physical_footprint`` holds diagnostic store-read, fill-write or accumulator-write
    bounds. ``accumulator_handoffs`` pairs a terminal boxed FIX read with an initializing
    MAD and reports completion evidence separately from hypothetical equal-base overlap.
    A missing bound is unknown. A bound with zero rows is empty.
    """

class DsaLoopPlacementAccess(DsaOperandAccess):
    root_base: int
    translated_must: list[tuple[int, int]] | None
    translated_may: list[tuple[int, int]] | None

class DsaLoopPlacementWitness(TypedDict):
    store_access: int
    write_access: int
    phase: Literal["forward", "carried"]
    execution_condition: str
    overlap: Literal["guaranteed", "possible", "disjoint", "unresolved"]
    raw_must: list[tuple[int, int]] | None
    raw_may: list[tuple[int, int]] | None
    first_must: list[tuple[int, int]] | None
    first_may: list[tuple[int, int]] | None
    first_overwrite: Literal["guaranteed", "possible", "disjoint", "excluded", "unresolved"]
    completion: str
    reason: str

class DsaLoopPlacementLoop(TypedDict):
    id: int
    span: str
    induction: str
    start: str
    stop: str
    step: str
    trip_count: int | None
    forward_condition: str
    carried_condition: str
    carried_status: str

class DsaLoopPlacementExplanation(TypedDict):
    validation: Literal["valid", "invalid", "not_evaluated"]
    validation_errors: list[str]
    peak_vec_bytes: int | None
    complete: bool
    reason: str
    loop: DsaLoopPlacementLoop | None
    accesses: list[DsaLoopPlacementAccess]
    witnesses: list[DsaLoopPlacementWitness]
    local_data_flow: list[tuple[int, int]]

def explain_dsa_loop_placement(function: Function, offsets: dict[int, int]) -> DsaLoopPlacementExplanation:
    """Validate absolute bases keyed by pre-allocation DSA interval ID and explain store reuse.

    Witnesses index ``accesses`` and carry their execution condition. All spans
    are half-open. ``None`` represents an unknown bound, while ``[]`` is empty.
    ``complete`` is false if any required proof is incomplete or hits a budget.
    The analysis concerns physical reuse. ``local_data_flow`` separately records
    pairs of fill and store access indices with SSA value dependence.
    """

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
