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

from typing import Any, Literal, NoReturn, TypedDict

from .codegen import GMPipeLayoutEvidence as GMPipeLayoutEvidence
from .ir import (
    BufferAccess,
    BufferResultBehavior,
    Call,
    EvalStmt,
    Expr,
    ForStmt,
    Function,
    FunctionType,
    IfStmt,
    MemorySpace,
    OpIRStage,
    PipeType,
    Program,
    SeqStmts,
    Stmt,
    Type,
)
from .passes import EventfulSyncChild, NativeSyncChild

def inspect_peer_fifo_protocols(program: Program) -> dict[str, str]:
    """Inspect authored FIFO protocols independently of single-core AutoSync."""

def test_authored_round_trip_plan(program: Program, empty_exclusive_banks: set[int]) -> dict[str, Function]:
    """Replay the paired endpoint planner under hypothetical clean, exclusive FFTS banks."""

def analyze_peer_transport_effects(function: Function) -> dict[str, Any]:
    """Local native group flag offsets, tile storage and transfer pipes in statement order."""

def normalize_buffer_active_domains(function: Function) -> dict[str, Any]:
    """Inspect the existing prefix candidate/work without whole Buffer admission.

    ``candidate`` is the retained immutable input on refusal; ``changed`` names
    only normalization, and ``work`` counts source occurrences and distinct DAG
    identities. A changed candidate still requires ordinary Buffer admission.
    """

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

class SyncSchedulePolicy:
    """Finite compiler growth caps; forced modes bypass profitability only."""

    def __init__(
        self,
        mode: str = "auto",
        max_extra_payload_sites: int = 4096,
        max_extra_control_nodes: int = 65536,
        no_clone: bool = True,
        boundary_motion: bool = True,
        *,
        keep_allocated_events: bool = False,
        max_loop_extra_payload_sites: int = 28,
        max_loop_extra_control_nodes: int = 2048,
    ) -> None: ...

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

class FiniteSyncBoundary(TypedDict):
    """Original occurrence indices; None inside an available boundary proves absence."""

    first_writer: int | None
    last_writer: int | None
    first_readers: list[int | None]
    last_readers: list[int | None]

class FiniteSyncResult(TypedDict):
    """Numerical demand analysis; no executable or allocation guarantee."""

    exact_accesses: bool
    generators: list[tuple[int, int]]
    demands: list[tuple[int, int]]
    starts: list[list[int]]
    completions: list[list[int]]
    queries: list[bool]
    boundaries: list[FiniteSyncBoundary | None]
    work: dict[str, int]

def audit_cached_gm_reads(program: Program, readers: set[str]) -> list[dict[str, str]]:
    """Inspect may-alias cached reads at named CHIP submissions or their mixed Groups."""
    ...

def check_regional_groupings(
    program: Program,
    name: str,
    activation: int,
    pipes: list[PipeType],
    selectors: list[list[tuple[int, bool, bool]]],
    positive_order: set[tuple[int, bool, int, bool]],
) -> tuple[list[bool], list[bool]]:
    """Query both sequence groupings with a bounded third provider in the shared byte partition."""
    ...

def analyze_finite_sync(
    occurrences: list[tuple[PipeType, bool, list[int], list[int]]],
    covered_cells: list[int],
    exact_accesses: bool,
    prerequisites: list[tuple[int, int]],
    native_order: list[tuple[int, int]],
    queries: list[tuple[int, bool, int, bool]],
    boundary_cells: list[int],
) -> FiniteSyncResult:
    """Analyze resolved occurrences over provider-certified physical classes.

    Each occurrence is (pipe, present, reads, writes). Queries are
    (source, source_is_completion, target, target_is_completion), strictly
    ordered. An unavailable storage query returns None, never empty selectors.
    False exact_accesses denotes a sound conservative model; returned covers
    are minimum for that model. This helper does not import PyPTO IR effects.
    """

class LogicalSyncRealization(TypedDict):
    """Original payloads with logical tokens; no hardware lowering guarantee."""

    function: Function
    record_sites: int
    wait_sites: int
    guarded_wait_sites: int
    carried_tokens: int
    name_scan_visits: int
    name_scan_nodes: int
    guarantee: str

class PhysicalSyncFamily(TypedDict):
    """Original occurrence frame and cyclic ID list of one demand family."""

    source: tuple[int, int, int]
    target: tuple[int, int, int]
    count: int
    ids: list[int]

class PhysicalSyncRealization(TypedDict):
    """Qualified physical commands; native invocation premises remain explicit."""

    schedule_name_scans: int
    schedule_name_visits: int
    # Choices carry standalone model_scope and retained region-qualified labels.
    # Parent gaps certify subsequent sharing. Growth debits apply to the whole body.
    schedule: dict[str, Any]
    schedule_policy: dict[str, Any]

    function: Function
    families: list[PhysicalSyncFamily]
    site_counts_scope: str
    set_sites: int
    wait_sites: int
    barrier_sites: int
    guard_sites: int
    if_sites: int
    case_sites: dict[str, int]
    constructed_guard_sites: int
    shared_guard_sites: int
    shared_composed_guard_sites: int
    control_statement_visits: int
    closed_prefix_suffix_visits: int
    reuse_queries: int
    reserved_lanes: int
    native_reserved_ids: list[tuple[PipeType, PipeType, int]]
    fixed_recolor_proposals: int
    fixed_recolor_proof_work: int
    fixed_recolor_merges: list[tuple[PipeType, PipeType, int, int]]
    fixed_recolor_guards_removed: int
    terminal_completion_op: str
    finite_minimum: bool
    guarantee: str
    native_mode: str

def check_sync_assignment_contract(function: Function, change: str = "none") -> dict[str, Any]:
    """Test assignment storage identity and synchronous-context rejection."""
    ...

class CompactSyncAnalysis:
    """Retained research analysis with opt-in logical and qualified physical realization."""

    def describe(self) -> dict[str, Any]:
        """Return retained geometry, occurrence mapping, families and work counts."""
        ...

    def expand_retained_demands(
        self, max_payloads: int
    ) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
        """Audit actual retained records within an explicit payload budget; no new analysis."""
        ...

    def export_scoped_demands(self) -> dict[str, Any] | None:
        """Return cached original-frame Cartesian demand families, or unavailable."""
        ...

    def realize(self) -> LogicalSyncRealization:
        """Insert logical record/wait commands from this retained result."""
        ...

    def realize_physical(
        self,
        target: str,
        eligible_ids: list[int] | None = None,
        *,
        schedule_policy: SyncSchedulePolicy = SyncSchedulePolicy(),
    ) -> PhysicalSyncRealization:
        """Test logical insertion and actual-token lowering with eligible directional IDs.

        Optional IDs restrict the catalog. Refuse unsupported realization,
        unproved compact allocation or proved finite fixed-plan scarcity.
        Uses the production logical insertion, optimization and lowering services.
        SET, WAIT, local barrier and total if sites describe the emitted function.
        Guard sites use construction accounting, and `case_sites` reports the
        corresponding command and guard counts before final sharing.
        """
        ...

    def precedes(
        self,
        source: tuple[int, int, int],
        source_completion: bool,
        target: tuple[int, int, int],
        target_completion: bool,
    ) -> bool:
        """Query segment/visit/site event order."""
        ...

    def boundary(
        self,
        storage: int,
        row: int,
        column: int,
        parameters: dict[int, int] = {},
        block_index: int | None = None,
    ) -> dict[str, Any] | None:
        """Return modeled point selectors; None is unavailable, not absence."""
        ...

    def boundary_slot(
        self,
        storage: int,
        slot: int,
        row: int,
        column: int,
        parameters: dict[int, int] = {},
        block_index: int | None = None,
    ) -> dict[str, Any] | None:
        """Query an explicit physical slot; unavailable differs from proven absence."""
        ...

def sync_parameter_bounds_profile(program: Program) -> dict[str, Any]:
    """Inspect proved ranges and expression/range visits per binding environment."""
    ...

def sync_parameter_bounds(program: Program) -> dict[str, dict[int, tuple[int, int]]]:
    """Inspect inclusive ranges joined at all callers through an acyclic call graph."""
    ...

def sync_invocation_evidence(program: Program) -> dict[str, Any]:
    """Inspect formal bounds, launch-index hulls and static call-graph traversal work.

    Missing entries are unproved. Launch indices are not formal ABI parameters.
    Recursive components and their descendants remain unavailable.
    """
    ...

def inspect_eventful_sync_child(child: EventfulSyncChild) -> CompactSyncAnalysis:
    """Inspect actual retained immutable mathematics without recognition or reanalysis."""
    ...

def analyze_placed_sync(
    function: Function,
    disjoint_gm: bool,
    target: str = "a2a3",
    parameter_bounds: dict[int, tuple[int, int]] = {},
    composition_order: str = "balanced",
    block_bounds: tuple[int, int] | None = None,
) -> CompactSyncAnalysis:
    """Analyze placed Buffer IR with explicit GM aliases and a named hardware contract.

    Nested regions retain original frames, matching production token insertion.
    """
    ...

def export_native_sync_child(
    mathematics: CompactSyncAnalysis, scope: ForStmt, target: str = "a2a3"
) -> dict[str, Any]:
    """Export or explicitly refuse an existing numerical child; never reanalyze a detached body."""
    ...

def compare_retained_sync_child_slices(
    owner: Function, sequence: SeqStmts, begin: int, end: int, pure_definitions: list[int]
) -> dict[str, Any]:
    """Compare indexed retained-child slices with the recursive suffix-scan reference."""
    ...

def query_child_region_byte(
    function: Function,
    child_index: int,
    space: MemorySpace,
    address: int,
    write: bool,
    source: PipeType,
    pending: int,
    storage_owner: Function | None = None,
    length: int = 1,
) -> dict[str, Any]:
    """Query a retained child's exact and enclosing proofs with one physical byte."""
    ...

def query_placed_region_bytes(
    function: Function,
    scope: ForStmt | None,
    space: MemorySpace,
    address: int,
    length: int,
    write: bool,
    isolated: set[int] = set(),
    contexts: list[tuple[list[tuple[ForStmt, int | None]], int | None]] = [],
    events: list[tuple[Stmt, list[tuple[ForStmt, int | None]], bool]] = [],
    child_index: int | None = None,
    child: EventfulSyncChild | None = None,
) -> dict[str, Any]:
    """Query original placed cuts using structured, finite Vec, or retained compact providers."""
    ...

def analyze_conservative_sync(
    function: Function,
    target: str = "a2a3",
    *,
    children: list[NativeSyncChild] = [],
    retain_incoming_diagnostics: bool = True,
    automatic_children: bool = False,
) -> dict[str, Any]:
    """Qualify structured no-KILL effects/readiness without insertion.

    Incoming history snapshots are an optional diagnostic export. When disabled,
    incoming fields are unavailable (None), rather than exact empty histories.
    required_source_pipes retains baseline storage obligations. source_pipes is
    the ordered union of selected sources across visits. entry_only_source_pipes
    runs once before a nonempty loop. backedge_only_source_pipes runs before
    the payload on later visits. empty_entry_source_pipes runs on every visit
    and captures an empty prefix on the first. The remaining sources run at
    the payload cut. An optional post_destination receives this pipe's
    completion immediately after the payload. Retained children report the
    static entry uses, guaranteed incoming deliveries, possible skipped visits,
    outgoing storage effects and protected directional rearm services.
    """
    ...

def insert_conservative_prefixes(
    function: Function, target: str = "a2a3", *, children: list[NativeSyncChild] = [], refine: bool = False
) -> Function:
    """Explicit research request for conservative logical prefix protocols; production dispatch unchanged."""
    ...

def describe_buffer_sync_operation(call: Call, core: FunctionType, target: str = "a2a3") -> dict[str, Any]:
    """Inspect validated static payload effects, retaining original operand expressions.

    Includes selected native implicit byte enclosures with separate precision.
    This neither proves geometry/readiness nor performs loop occurrence analysis.
    Unsupported native variants and malformed registrations/IR remain failures.
    """
    ...

def describe_placed_sync_input(
    function: Function,
    disjoint_gm: bool,
    target: str = "a2a3",
    parameter_bounds: dict[int, tuple[int, int]] = {},
    block_bounds: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Inspect accesses and optional exact byte intervals without constructing demands.

    A missing physical_intervals entry denotes unavailable interval geometry,
    not absence. interval_access_visits counts static qualification work.
    An analyzed region also reports interval tree work separately from atom tests.
    collective_witnesses counts certified crossing points, not a complete cell partition.
    """
    ...

class SyncInvocationAnalysis:
    def realize_physical(
        self,
        target: str,
        eligible_ids: list[int] | None = None,
        *,
        schedule_policy: SyncSchedulePolicy = SyncSchedulePolicy(),
    ) -> dict[str, Any]:
        """Test invocation insertion and actual-token lowering through production services."""
        ...
    def select_case(self, block_index: int, parameters: dict[int, int]) -> CompactSyncAnalysis | None:
        """Return retained mathematics only for an admitted fully bound invocation."""
        ...
    def describe(self) -> dict[str, Any]:
        """Inspect exhaustive disjoint cases and construction work."""
        ...

class ExactSyncChainDemand(TypedDict):
    source: EvalStmt
    target: EvalStmt
    source_pipe: PipeType
    target_pipe: PipeType
    distance: int
    conflicting_bytes: tuple[int, int]

class ExactSyncChainAnalysis(TypedDict):
    loop: ForStmt
    activation: IfStmt | None
    demands: list[ExactSyncChainDemand]

class ExactStructuredChainAdjacency(TypedDict):
    target: Stmt
    source_pipe: PipeType
    target_pipe: PipeType
    source_bytes: tuple[int, int]
    source_writes: bool
    conflicting_bytes: tuple[int, int]

class ExactStructuredSyncChainAnalysis(TypedDict):
    adjacencies: list[ExactStructuredChainAdjacency]
    demands: list[ExactStructuredChainAdjacency]

class RegionalSequenceCell(TypedDict):
    interval: tuple[MemorySpace, int, int]
    first_writer: int | None
    last_writer: int | None

class RegionalSequenceCase(TypedDict):
    predicate_mask: int
    finite_occurrences: int
    cells: list[RegionalSequenceCell]
    order: list[str]

class RegionalSequenceAnalysis(TypedDict):
    providers: tuple[str, str]
    partition_cells: int
    cases: list[RegionalSequenceCase]

class OrdinarySyncAttempt(TypedDict):
    candidate: str
    stage: str
    reason: str
    logical: Function | None
    mathematics: (
        CompactSyncAnalysis
        | SyncInvocationAnalysis
        | ExactSyncChainAnalysis
        | ExactStructuredSyncChainAnalysis
        | RegionalSequenceAnalysis
        | None
    )

class _OptionalOrdinarySyncReport(TypedDict, total=False):
    regional_reader_limitation: str
    schedule: dict[str, Any]
    loop_return: LoopReturnQualification

class OrdinarySyncReport(_OptionalOrdinarySyncReport):
    function: Function | None
    attempts: list[OrdinarySyncAttempt]

def audit_ordinary_sync(
    program: Program,
    function_name: str,
    *,
    bind_physical: bool = False,
    eligible_ids: list[int] | None = None,
    regional_prefixes_with_workspace: bool | None = None,
    schedule_policy: SyncSchedulePolicy | None = None,
    region_events: list[tuple[Stmt, list[tuple[ForStmt, int | None]], bool]] = [],
    loop_return_trial: bool = False,
) -> OrdinarySyncReport:
    """Audit the normal driver or bind only the regional prefixes candidate.

    Pass a boolean to require or omit the row-broadcast workspace for that
    comparison. A forced candidate or an explicit schedule policy requires `bind_physical=True`.
    """
    ...

def analyze_sync_invocation(
    function: Function,
    disjoint_gm: bool,
    target: str,
    parameter_bounds: dict[int, tuple[int, int]],
    block_bounds: tuple[int, int],
    *,
    launch_count: int | None = None,
) -> SyncInvocationAnalysis:
    """Construct qualified cases over the entire supplied launch contract."""
    ...

def inspect_scoped_token_families(
    function: Function,
    target: str = "a2a3",
    parameter_bounds: dict[int, tuple[int, int]] = {},
    block_bounds: tuple[int, int] | None = None,
    *,
    prepare: bool = False,
) -> dict[str, Any]:
    """Inspect actual token families using payload qualification; no access recovery or allocation."""
    ...

class ScopedPublicationSchedule:
    @property
    def publications(self) -> int: ...
    def certify(self, order: ScopedTokenOrder, budget: int) -> dict[str, Any]: ...

class ScopedTokenOrder:
    def realize_legacy(
        self,
        eligible_ids: list[int] | None = None,
        recolor: bool = True,
        native_reserved_ids: list[tuple[PipeType, PipeType, int]] = [],
    ) -> dict[str, Any]: ...
    def verify_fixed_bank(self, raw_uses: list[int], work: int = 32768) -> tuple[bool, int]: ...
    def publication_schedule(self, source: PipeType, target: PipeType) -> ScopedPublicationSchedule: ...
    def palette(self, source: PipeType, target: PipeType, budget: int) -> dict[str, Any]: ...
    @property
    def region_frames(self) -> list[list[ForStmt]]: ...
    def prove_transition(
        self,
        consumer: tuple[int, int, int],
        producer: tuple[int, int, int],
        axes: list[tuple[ForStmt, int, int, int, int, int]],
    ) -> bool: ...
    def validate_token_owner(self, function: Function) -> None:
        """Reject token IR other than the immutable owner used by this protocol."""
        ...

    @property
    def witness_attempts(self) -> int: ...
    @property
    def candidate_visits(self) -> int: ...
    @property
    def binary_probes(self) -> int: ...
    @property
    def summary_nodes(self) -> int: ...
    @property
    def interface_entries(self) -> int: ...
    def precedes(
        self,
        source: tuple[int, int, int],
        source_completion: bool,
        target: tuple[int, int, int],
        target_completion: bool,
    ) -> bool: ...
    def uniform(self, family: int) -> bool: ...
    def reuse(self, family: int) -> bool: ...
    def barrier(self, family: int) -> bool: ...
    def realize(self, target: str = "a2a3", eligible_ids: list[int] | None = None) -> Function: ...

def analyze_scoped_token_order(
    function: Function,
    target: str = "a2a3",
    parameter_bounds: dict[int, tuple[int, int]] = {},
    block_bounds: tuple[int, int] | None = None,
) -> ScopedTokenOrder: ...
def check_generated_logical_sync(function: Function) -> None:
    """Test the production compiler-error boundary for insertion-owned logical IR."""
    ...

class _OptionalSyncScheduleLoweringResult(TypedDict, total=False):
    loop_return: LoopReturnQualification

class SyncScheduleLoweringResult(_OptionalSyncScheduleLoweringResult):
    function: Function
    set_sites: int
    wait_sites: int
    barrier_sites: int
    if_sites: int
    physical_cases: list[dict[str, Any]]
    # Choices carry standalone model_scope and parent_gaps certify subsequent
    # sharing. The emitted site counts describe the final shared body.
    schedule: dict[str, Any]
    schedule_policy: dict[str, Any]

def freeze_finite_sync_plan(
    function: Function, target: str = "a2a3", *, eligible_ids: list[int] | None = None
) -> bytes:
    """Serialize a verified finite physical plan before emission."""
    ...

def emit_finite_sync_plan(
    function: Function, plan: bytes, target: str = "a2a3", *, eligible_ids: list[int] | None = None
) -> Function:
    """Verify and emit a portable finite plan without reallocating."""
    ...

def corrupt_finite_sync_plan(function: Function, plan: bytes, mutation: str, target: str = "a2a3") -> bytes:
    """Create a malformed serialized plan for verifier regression tests."""
    ...

def freeze_closed_prefix_sync_plan(
    function: Function,
    target: str = "a2a3",
    *,
    eligible_ids: list[int] | None = None,
    parameter_bounds: dict[int, tuple[int, int]] = {},
    block_bounds: tuple[int, int] | None = None,
    complete_invocation: bool = False,
) -> bytes:
    """Freeze a qualified childless original-cut overlay before emission."""
    ...

def emit_closed_prefix_sync_plan(
    function: Function,
    plan: bytes,
    target: str = "a2a3",
    *,
    eligible_ids: list[int] | None = None,
    parameter_bounds: dict[int, tuple[int, int]] = {},
    block_bounds: tuple[int, int] | None = None,
    complete_invocation: bool = False,
) -> Function:
    """Rebind checked commands. The caller owns any promised terminal drain."""
    ...

def edit_closed_prefix_sync_plan(
    plan: bytes,
    source: PipeType,
    target: PipeType,
    old_id: int,
    new_id: int | None = None,
) -> bytes:
    """Replace the requested directional ID or remove its first consuming wait."""
    ...

def edit_reader_sync_plan(plan: bytes, field: str, index: int, replacement: int | None = None) -> bytes:
    """Replace or remove the indexed reader cut or event ID in a test archive."""
    ...

def check_retained_recipe_banks(recipe: Stmt, claims: list[tuple[PipeType, PipeType, int]]) -> None:
    """Check a bound retained recipe's literal directional bank claims."""
    ...

def freeze_guarded_sync_plan(function: Function, target: str = "a2a3") -> tuple[bytes, Function]:
    """Freeze a bounded guarded schedule and return its emitted function."""
    ...

def emit_guarded_sync_plan(
    function: Function, plan: bytes, target: str = "a2a3", *, eligible_ids: list[int] | None = None
) -> Function:
    """Verify a guarded plan and bind its original without reallocation."""
    ...

def lower_sync_schedule(
    function: Function,
    target: str = "a2a3",
    parameter_bounds: dict[int, tuple[int, int]] = {},
    block_bounds: tuple[int, int] | None = None,
    *,
    schedule_policy: SyncSchedulePolicy = SyncSchedulePolicy(),
    eligible_ids: list[int] | None = None,
    launch_count: int | None = None,
    complete_invocation: bool = False,
    native_reserved_ids: list[tuple[PipeType, PipeType, int]] = [],
    loop_return_trial: bool = False,
) -> SyncScheduleLoweringResult:
    """Run production token lowering with supplied invocation evidence and imported native reservations."""
    ...

def share_sync_command_guards(commands: Stmt) -> Stmt:
    """Test emitter-only pure coordinate-guarded physical commands, with no definitions or payloads."""
    ...

def encode_bound_sync_guards(
    function: Function,
    *,
    coalesce_disjoint_flags: bool = False,
    parameter_bounds: dict[int, tuple[int, int]] = {},
) -> Function:
    """Test the final guard encoding for already bound, literal physical commands."""
    ...

class LoopReturnQualification(TypedDict):
    function: Function
    selected: bool
    reason: str
    invocations: tuple[int, int, int]
    candidates: list[tuple[str, str]]
    scope: str

def qualify_loop_return_schedule(
    owner: Function,
    *,
    parameter_bounds: dict[int, tuple[int, int]] = ...,
    eligible_ids: list[int] | None = ...,
    reserved: list[tuple[PipeType, PipeType, int]] = ...,
    block_bounds: tuple[int, int] | None = None,
    launch_count: int | None = None,
) -> LoopReturnQualification:
    """Check a loop-return trial by finite replay or induction over qualified runtime visits."""
    ...

def verify_fixed_sync_encoding(
    incumbent: Function,
    candidate: Function,
    *,
    parameter_bounds: dict[int, tuple[int, int]] = {},
    allow_loop_phases: bool = False,
) -> bool:
    """Check the candidate's literal command stream against the certified original cuts."""
    ...

def retains_authored_peer_prefix(prefix: list[Stmt], body: list[Stmt], entry: int) -> bool:
    """Check SSA definitions at an original authored entry cut."""
    ...

def proves_region_prefix_completion(source: PipeType, pending: int, issue: PipeType, acquired: int) -> bool:
    """Test the physical pipe mask boundary of a region entry prefix."""
    ...

def inspect_sync_scalar_plan(commands: Stmt) -> dict[str, int]:
    """Inspect immutable scalar-plan reuse and its static scalar costs."""
    ...

def materialize_sync_command_values(owner: Function, commands: Stmt) -> Stmt:
    """Test sharing of pure emitter-owned predicates inside their original command scope."""
    ...

def emit_sync_command_cases(
    block: Expr, possible: list[tuple[int, int]], cases: list[tuple[int, int, Stmt]]
) -> Stmt:
    """Test command cases against a supplied possible cut domain; unknown requires the full domain."""
    ...

def emit_sync_boundary_commands(
    owner: Function,
    cuts: list[tuple[Call, Stmt, Stmt]],
    enabled: bool = True,
    validate_scope: bool = False,
    phase_growth_limit: int | None = None,
    payload_growth_limit: int | None = None,
) -> dict[str, Any]:
    """Test command cuts with optional scope checks and bounded guard factoring."""
    ...

class SyncInvocationGroups(TypedDict):
    groups: list[list[tuple[int, int]]]
    descriptor_nodes: int
    comparisons: int

def inspect_sync_invocation_groups(
    owner: Function, cases: list[tuple[int, int, Stmt]]
) -> SyncInvocationGroups:
    """Inspect structural groups only; no profitability, coverage or protocol certification."""
    ...
